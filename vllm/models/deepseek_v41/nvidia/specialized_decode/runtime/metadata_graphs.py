# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA graphs of the attention metadata builds of FULL decode steps.

A FULL CUDA graph replays the forward only: before every replay the runner
still builds the attention metadata on the host, which refreshes the persistent
buffers the graph reads. For small decode batches that build costs about as
much as the replay. `AttnMetadataCudaGraphs` records, during CUDA graph
capture, the build of every uniform decode batch shape that a FULL decode graph
serves, and replays it on the steps of that shape, returning the metadata
objects captured with it. A step of a shape without a recording builds its
metadata eagerly.

The specialized decode and SM12x record the builds of the FlashInfer backends;
SM80 and SM90 record those of their own SWA and indexer backends and of the
stock FlashMLA and indexer builders they keep
(`DeepseekV41MetadataGraphModelState`).
"""

from collections.abc import Callable, Sequence
from functools import cache
from typing import Any

import torch

from vllm.compilation.cudagraph_pool import capture_pool
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.config.compilation import (
    decode_cudagraph_capture_max_tokens,
    decode_cudagraph_capture_shapes,
)
from vllm.logger import init_logger
from vllm.models.deepseek_v41.boundary_cache import (
    DeepseekV4BoundaryCacheMetadataBuilder,
)
from vllm.models.deepseek_v41.compressor import CompressorMetadataBuilder
from vllm.models.deepseek_v41.nvidia.flashinfer_sparse import (
    DeepseekSparseSWAFlashInferMetadataBuilder,
    DeepseekV4FlashInferSparseMLAMetadataBuilder,
)
from vllm.models.deepseek_v41.sparse_mla import DeepseekV4FlashMLAMetadataBuilder
from vllm.platforms import current_platform
from vllm.utils.torch_utils import current_stream
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadataBuilder
from vllm.v1.attention.backends.mla.sparse_indexer import (
    DeepseekV41SparseIndexerMetadataBuilder,
)
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.utils import AttentionGroup

logger = init_logger(__name__)


@cache
def _recordable_builders() -> frozenset[type]:
    """Builders whose build() of a uniform decode batch launches only
    capture-safe work (no device-to-host reads, no pageable host-to-device
    copies) into persistent buffers, with host arguments set by the batch shape.

    The SM80 and SM90 builders are imported here, not at module load: their
    modules load CuTe DSL kernels, which need `cuda.bindings` and `cutlass`.
    """
    from ..ampere.attention import AmpereSWAMetadataBuilder
    from ..ampere.indexer_metadata import AmpereIndexerMetadataBuilder
    from ..hopper.attention import HopperSWAMetadataBuilder
    from ..hopper.indexer_metadata import HopperIndexerMetadataBuilder

    return frozenset(
        {
            AmpereIndexerMetadataBuilder,
            AmpereSWAMetadataBuilder,
            CompressorMetadataBuilder,
            DeepseekSparseSWAFlashInferMetadataBuilder,
            DeepseekV32IndexerMetadataBuilder,
            DeepseekV41SparseIndexerMetadataBuilder,
            DeepseekV4BoundaryCacheMetadataBuilder,
            DeepseekV4FlashInferSparseMLAMetadataBuilder,
            DeepseekV4FlashMLAMetadataBuilder,
            HopperIndexerMetadataBuilder,
            HopperSWAMetadataBuilder,
        }
    )


# Recordable builders that only read their block table: on a table that other
# builders clamp in place, they build on branches of their own once those have.
_BLOCK_TABLE_READERS = frozenset({DeepseekV41SparseIndexerMetadataBuilder})

GraphKey = tuple[int, int, int, int]
# A metadata build branch: (KV-cache group index, attention group) pairs.
Branch = list[tuple[int, AttentionGroup]]
# Builds the metadata of the attention groups it is given.
BuildFn = Callable[[list[list[AttentionGroup]]], dict[str, Any]]


class AttnMetadataCudaGraphs:
    """Records attention metadata builds by graph key during CUDA graph
    capture, and replays them.

    Each key is built once eagerly, warming lazy allocations, kernel
    compilation and per-stream library state, then recorded with the metadata
    it returns. The graphs write the builders' buffers at their capture-time
    addresses: every capture releases and records them again.
    """

    def __init__(self, vllm_config: VllmConfig, decode_query_len: int) -> None:
        self._vllm_config = vllm_config
        self._decode_query_len = decode_query_len
        self._graphs: dict[GraphKey, tuple[torch.cuda.CUDAGraph, dict[str, Any]]] = {}
        self._side_streams: list[torch.cuda.Stream] = []
        self._recordable: bool | None = None

    @staticmethod
    def key(input_batch: InputBatch, cudagraph_mode: CUDAGraphMode) -> GraphKey | None:
        """The graph key of a step whose metadata build can be recorded, or None.

        Only FULL steps of uniform decodes qualify; their key fixes every host
        value the build reads. That includes the prefill rows that run as
        decodes (a prompt's last token over loaded KV, as when a P/D decode
        admits a request): they replay the same FULL graph, so their metadata
        is a decode's. Under adaptive verification (`max_query_len` set) the
        device splits the drafts, so the host query lengths are only bounds.
        """
        if (
            cudagraph_mode != CUDAGraphMode.FULL
            or not input_batch.decode_graph_eligible
            or input_batch.max_query_len is not None
        ):
            return None
        query_lens = input_batch.num_scheduled_tokens[: input_batch.num_reqs]
        if not (query_lens == query_lens[0]).all():
            return None
        return (
            input_batch.num_reqs,
            input_batch.num_reqs_after_padding,
            input_batch.num_tokens,
            input_batch.num_tokens_after_padding,
        )

    def capture_keys(self) -> list[GraphKey]:
        """The keys of the decode steps the FULL decode graphs serve, largest
        first.

        The graphs are the ones `CudaGraphManager` captures, and a step runs
        the smallest graph that holds its requests. Covers every uniform decode
        query length from `get_decode_cudagraph_query_lens` (including narrower
        dynamic speculative decoding tiers) and uniform 1-token steps dispatched
        to varlen decode FULL graphs.
        """
        config = self._vllm_config.compilation_config
        query_len = self._decode_query_len
        query_lens = self._vllm_config.get_decode_cudagraph_query_lens(query_len)
        shapes = decode_cudagraph_capture_shapes(
            config.decode_cudagraph_capture_request_sizes or (),
            query_lens,
            decode_cudagraph_capture_max_tokens(config),
        )
        reqs_by_query_len: dict[int, list[int]] = {}
        for padded, q in shapes:
            reqs_by_query_len.setdefault(q, []).append(padded)
        keys: list[GraphKey] = []
        seen: set[GraphKey] = set()
        for q, graph_reqs in reqs_by_query_len.items():
            num_reqs = 1
            for padded in graph_reqs:
                for n in range(num_reqs, padded + 1):
                    key = (n, padded, n * q, padded * q)
                    if key not in seen:
                        seen.add(key)
                        keys.append(key)
                num_reqs = padded + 1
        # Uniform q=1 decode steps (e.g. non-spec decode or P/D 1-token prefill
        # admission) dispatch to varlen FULL decode graphs when 1 is not in
        # `query_lens`.
        if (
            shapes
            and query_len > 1
            and 1 not in reqs_by_query_len
            and getattr(config, "max_decode_cudagraph_capture_requests", None)
            is not None
        ):
            get_varlen_sizes = getattr(
                self._vllm_config, "get_varlen_decode_cudagraph_token_sizes", None
            )
            if callable(get_varlen_sizes):
                max_num_seqs = self._vllm_config.scheduler_config.max_num_seqs
                varlen_sizes = get_varlen_sizes(query_len)
                num_reqs = 1
                for padded_tokens in varlen_sizes:
                    if num_reqs > max_num_seqs:
                        break
                    padded_reqs = min(padded_tokens, max_num_seqs)
                    for n in range(num_reqs, padded_reqs + 1):
                        key = (n, padded_reqs, n, padded_tokens)
                        if key not in seen:
                            seen.add(key)
                            keys.append(key)
                    num_reqs = padded_reqs + 1
        keys.sort(key=lambda k: (k[3], k[1], k[0]), reverse=True)
        return keys

    def can_record(self, attn_groups: list[list[AttentionGroup]]) -> bool:
        """Whether every metadata builder of `attn_groups` is recordable."""
        if self._recordable is None:
            self._recordable = all(
                type(group.get_metadata_builder()) in _recordable_builders()
                for groups in attn_groups
                for group in groups
            )
        return self._recordable

    def capture(
        self,
        key: GraphKey,
        attn_groups: list[list[AttentionGroup]],
        block_tables: Sequence[torch.Tensor],
        build_fn: BuildFn,
    ) -> dict[str, Any]:
        """Record the build of `key` in the global CUDA graph pool, which the
        FULL forward graphs and memory profiling use; returns its metadata."""
        self._forked_build(attn_groups, block_tables, build_fn)
        graph = torch.cuda.CUDAGraph()
        with (
            capture_pool(
                current_platform.get_global_graph_pool(), self._vllm_config
            ) as pool,
            torch.cuda.graph(graph, pool),
        ):
            attn_metadata = self._forked_build(attn_groups, block_tables, build_fn)
        self._graphs[key] = (graph, attn_metadata)
        return attn_metadata

    def replay(self, key: GraphKey) -> dict[str, Any] | None:
        """Replay the build of `key` and return its metadata, or None if the
        key was not recorded."""
        entry = self._graphs.get(key)
        if entry is None:
            logger.warning_once(
                "DeepSeek-V4.1: a FULL decode step has no recorded "
                "attention-metadata build; building it eagerly."
            )
            return None
        graph, attn_metadata = entry
        graph.replay()
        return attn_metadata

    def _forked_build(
        self,
        attn_groups: list[list[AttentionGroup]],
        block_tables: Sequence[torch.Tensor],
        build_fn: BuildFn,
    ) -> dict[str, Any]:
        """Build the attention groups as concurrent branches on side streams.

        The groups share only read-only inputs, with two exceptions. The sparse
        MLA and compressor builders clamp their block table in place, so the
        groups of one block table storage build on one branch, in serial order;
        the groups that only read the table (`_BLOCK_TABLE_READERS`) then
        build on branches of their own, each started after that branch. And
        the first group that needs the token-to-request map builds it into its
        own buffer, which later groups reuse. Each branch builds its own map;
        the serial build's producer is also the first of its branch to need
        one, so it fills the buffer that the FULL forward graphs read.
        """
        tables: dict[int, tuple[Branch, Branch]] = {}
        for i, groups in enumerate(attn_groups):
            if groups:
                storage = block_tables[i].untyped_storage().data_ptr()
                writers, readers = tables.setdefault(storage, ([], []))
                for group in groups:
                    reads = type(group.get_metadata_builder()) in _BLOCK_TABLE_READERS
                    (readers if reads else writers).append((i, group))
        from vllm.v1.attention.backends.mla.sparse_swa import (
            DeepseekSparseSWAMetadataBuilder,
            d15_batch_swa_metadata_enabled,
            d15_enter_shared_token_to_req,
            d15_exit_shared_token_to_req,
            d15_freeze_shared_token_to_req,
            d15_has_shared_token_to_req,
        )

        # D15-HeavyOpt #10-C: coalesce all pure-SWA branches (15 streams!) into
        # ONE batched main-stream build while strictly preserving the capture-
        # time canonical `token_to_req_indices` buffer identity:
        #   1. Run branches (and `swa_coalesced` at its serial position) on
        #      `main_stream` in exact serial order ONLY until the serial-first
        #      producer populates its OWN persistent `token_to_req_indices`
        #      buffer (the exact address baked into FULL decode CUDA graphs
        #      during `for_cudagraph_capture=True`) and publishes it to TLS.
        #   2. Freeze TLS to read-only so no side stream can publish to sibling
        #      side streams without synchronization.
        #   3. Fork remaining non-SWA branches onto side streams (each waiting
        #      on `main_stream` or its remaining writer) while running
        #      `swa_coalesced` on `main_stream` concurrently, all reusing the
        #      single canonical `token_to_req_indices` buffer.
        batch_swa = d15_batch_swa_metadata_enabled()
        swa_coalesced: Branch = []
        branches: list[tuple[Branch, int | None]] = []
        for writers, readers in tables.values():
            if (
                batch_swa
                and writers
                and not readers
                and all(
                    isinstance(
                        g.get_metadata_builder(), DeepseekSparseSWAMetadataBuilder
                    )
                    for _, g in writers
                )
            ):
                swa_coalesced.extend(writers)
                continue
            after = None
            if writers:
                after = len(branches)
                branches.append((writers, None))
            branches += [([reader], after) for reader in readers]

        if not batch_swa:
            if len(branches) < 2:
                return build_fn(attn_groups)
            # Reused, so a warm-up creates per-stream state (e.g. DeepGEMM's) on
            # the streams its capture records.
            while len(self._side_streams) < len(branches):
                self._side_streams.append(torch.cuda.Stream())
            main_stream = current_stream()
            built: dict[str, Any] = {}
            for stream, (branch, after) in zip(self._side_streams, branches):
                stream.wait_stream(
                    main_stream if after is None else self._side_streams[after]
                )
                with torch.cuda.stream(stream):
                    built.update(
                        build_fn(
                            [
                                [group for j, group in branch if j == i]
                                for i in range(len(attn_groups))
                            ]
                        )
                    )
            for stream in self._side_streams[: len(branches)]:
                main_stream.wait_stream(stream)
        elif not swa_coalesced and len(branches) < 2:
            return build_fn(attn_groups)
        else:
            def _slice_groups(branch: Branch) -> list[list[AttentionGroup]]:
                return [
                    [group for j, group in branch if j == i]
                    for i in range(len(attn_groups))
                ]

            main_stream = current_stream()
            built = {}
            prev_shared_t2r = d15_enter_shared_token_to_req()
            try:
                ran_branches: set[int] = set()
                ran_swa = False

                serial_items: list[tuple[int, int, str, int]] = []
                for idx, (branch, _after) in enumerate(branches):
                    first_kv = min(j for j, _ in branch)
                    serial_items.append((first_kv, idx, "branch", idx))
                if swa_coalesced:
                    swa_first_kv = min(j for j, _ in swa_coalesced)
                    serial_items.append((swa_first_kv, -1, "swa", -1))
                serial_items.sort()

                for _, _, kind, idx in serial_items:
                    if d15_has_shared_token_to_req():
                        break
                    if kind == "swa":
                        built.update(build_fn(_slice_groups(swa_coalesced)))
                        ran_swa = True
                    else:
                        branch, after = branches[idx]
                        if after is not None and after not in ran_branches:
                            continue
                        built.update(build_fn(_slice_groups(branch)))
                        ran_branches.add(idx)

                d15_freeze_shared_token_to_req()

                rem_branches: list[tuple[Branch, int | None]] = []
                old_to_new: dict[int, int] = {}
                for old_idx, (branch, after) in enumerate(branches):
                    if old_idx in ran_branches:
                        continue
                    new_after = (
                        None
                        if after is None or after in ran_branches
                        else old_to_new[after]
                    )
                    old_to_new[old_idx] = len(rem_branches)
                    rem_branches.append((branch, new_after))

                need_swa = bool(swa_coalesced) and not ran_swa

                if not rem_branches:
                    if need_swa:
                        built.update(build_fn(_slice_groups(swa_coalesced)))
                elif len(rem_branches) == 1 and not need_swa:
                    branch, _ = rem_branches[0]
                    built.update(build_fn(_slice_groups(branch)))
                else:
                    # Reused, so a warm-up creates per-stream state (e.g.
                    # DeepGEMM's) on the streams its capture records.
                    while len(self._side_streams) < len(rem_branches):
                        self._side_streams.append(torch.cuda.Stream())
                    for stream, (branch, after) in zip(
                        self._side_streams, rem_branches
                    ):
                        stream.wait_stream(
                            main_stream
                            if after is None
                            else self._side_streams[after]
                        )
                        with torch.cuda.stream(stream):
                            built.update(build_fn(_slice_groups(branch)))
                    if need_swa:
                        built.update(build_fn(_slice_groups(swa_coalesced)))
                    for stream in self._side_streams[: len(rem_branches)]:
                        main_stream.wait_stream(stream)
            finally:
                d15_exit_shared_token_to_req(prev_shared_t2r)
        # The serial build's layer order.
        return {
            name: built[name]
            for groups in attn_groups
            for group in groups
            for name in group.layer_names
        }

    def release(self) -> None:
        """Drop the recorded builds."""
        self._graphs.clear()
        self._recordable = None
