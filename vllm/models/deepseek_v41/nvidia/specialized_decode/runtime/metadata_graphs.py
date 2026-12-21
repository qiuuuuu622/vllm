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

import vllm.envs as envs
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

# Uniform key: (num_reqs, num_reqs_padded, num_tokens, num_tokens_padded).
# Varlen key: (0, num_reqs_padded, num_tokens, num_tokens_padded, max_query_len).
# Pure-decode varlen metadata builds read only padded dimensions, actual token
# count (`query_start_loc_cpu[-1]`), and `max_query_len` on host; per-request
# boundaries come from device `query_start_loc`.
GraphKey = tuple[int, int, int, int] | tuple[int, int, int, int, int]
# A metadata build branch: (KV-cache group index, attention group) pairs.
Branch = list[tuple[int, AttentionGroup]]
# Builds the metadata of the attention groups it is given.
BuildFn = Callable[[list[list[AttentionGroup]]], dict[str, Any]]


def is_varlen_graph_key(key: GraphKey) -> bool:
    return len(key) == 5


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
        self._recordable_varlen: bool | None = None

    @staticmethod
    def key(input_batch: InputBatch, cudagraph_mode: CUDAGraphMode) -> GraphKey | None:
        """The graph key of a step whose metadata build can be recorded, or None.

        FULL steps of decode-eligible batches qualify (including P/D decode
        admission rows that run as decodes). Uniform batches take a 4-tuple
        `(num_reqs, num_reqs_padded, num_tokens, num_tokens_padded)`. Varlen
        batches (adaptive verification with `max_query_len` set, or mixed
        decode query lengths) take a 5-tuple
        `(0, num_reqs_padded, num_tokens, num_tokens_padded, max_query_len)`,
        independent of unpadded `num_reqs` because device `query_start_loc`
        supplies per-request boundaries.
        """
        if (
            cudagraph_mode != CUDAGraphMode.FULL
            or not input_batch.decode_graph_eligible
            or input_batch.num_reqs <= 0
            or input_batch.num_tokens <= 0
        ):
            return None
        query_lens = input_batch.num_scheduled_tokens[: input_batch.num_reqs]
        if input_batch.max_query_len is None and (query_lens == query_lens[0]).all():
            return (
                input_batch.num_reqs,
                input_batch.num_reqs_after_padding,
                input_batch.num_tokens,
                input_batch.num_tokens_after_padding,
            )
        max_query_len = (
            input_batch.max_query_len
            if input_batch.max_query_len is not None
            else int(query_lens.max())
        )
        if (
            max_query_len <= 0
            or input_batch.num_reqs_after_padding <= 0
            or input_batch.num_tokens > input_batch.num_tokens_after_padding
            or input_batch.num_tokens
            >= input_batch.num_reqs_after_padding * max_query_len
        ):
            return None
        return (
            0,
            input_batch.num_reqs_after_padding,
            input_batch.num_tokens,
            input_batch.num_tokens_after_padding,
            max_query_len,
        )

    def capture_keys(self, *, include_varlen: bool = True) -> list[GraphKey]:
        """The keys of the decode steps the FULL decode graphs serve, largest
        first.

        The graphs are the ones `CudaGraphManager` captures. Under `DP == 1`, a
        step runs the smallest graph that holds its requests. Under `DP > 1`,
        `sync_cudagraph_and_dp_padding` pads every rank to the cluster-wide max
        request/token count (and drops `uniform_token_count` to `None` whenever
        any rank disagrees on uniform `q` or mixes query lengths, dispatching
        uniform ranks onto varlen FULL decode graphs), so every cross-bucket
        `(n <= padded)` uniform key and uniform-rank varlen key is included up
        to `VLLM_DSV41_METADATA_GRAPH_MAX_DP_KEYS` (default 4096).
        """
        config = self._vllm_config.compilation_config
        query_len = self._decode_query_len
        query_lens = self._vllm_config.get_decode_cudagraph_query_lens(query_len)
        min_query_reqs = (
            self._vllm_config.get_decode_cudagraph_min_query_reqs(query_len)
            if getattr(config, "decode_cudagraph_ladder_tiers_only", False) is True
            and len(query_lens) > 1
            else None
        )
        shapes = decode_cudagraph_capture_shapes(
            config.decode_cudagraph_capture_request_sizes or (),
            query_lens,
            decode_cudagraph_capture_max_tokens(config),
            min_query_reqs=min_query_reqs,
        )
        reqs_by_query_len: dict[int, list[int]] = {}
        for padded, q in shapes:
            reqs_by_query_len.setdefault(q, []).append(padded)

        dp_size = int(
            getattr(
                getattr(self._vllm_config, "parallel_config", None),
                "data_parallel_size",
                1,
            )
            or 1
        )
        max_dp_keys = max(0, envs.VLLM_DSV41_METADATA_GRAPH_MAX_DP_KEYS)

        keys: list[GraphKey] = []
        seen: set[GraphKey] = set()

        def _add_key(key: GraphKey, *, bounded: bool = False) -> bool:
            if key in seen:
                return True
            if bounded and max_dp_keys > 0 and len(keys) >= max_dp_keys:
                return False
            seen.add(key)
            keys.append(key)
            return True

        # 1. Exact smallest-bucket uniform decode keys (required for all DP).
        for q, graph_reqs in reqs_by_query_len.items():
            num_reqs = 1
            for padded in graph_reqs:
                for n in range(num_reqs, padded + 1):
                    _add_key((n, padded, n * q, padded * q))
                num_reqs = padded + 1

        # Resolve varlen FULL decode graph sizes when varlen decode is enabled.
        max_num_seqs = self._vllm_config.scheduler_config.max_num_seqs
        varlen_sizes: list[int] = []
        if (
            shapes
            and query_len > 1
            and getattr(config, "max_decode_cudagraph_capture_requests", None)
            is not None
        ):
            get_varlen_sizes = getattr(
                self._vllm_config, "get_varlen_decode_cudagraph_token_sizes", None
            )
            if callable(get_varlen_sizes):
                varlen_sizes = list(get_varlen_sizes(query_len))

        # 2. Smallest-bucket varlen FULL decode keys for uniform steps that have
        # no uniform graph (e.g. q=1 admission or intermediate q, or n above a
        # uniform graph's token cap).
        if varlen_sizes:
            all_uniform_qs = list(range(1, query_len + 1))
            for q in all_uniform_qs:
                max_uniform_n = (
                    max(reqs_by_query_len[q]) if q in reqs_by_query_len else 0
                )
                start_n = max_uniform_n + 1
                if start_n > max_num_seqs:
                    continue
                for n in range(start_n, max_num_seqs + 1):
                    tok = n * q
                    for padded_tokens in varlen_sizes:
                        padded_reqs = min(padded_tokens, max_num_seqs)
                        if padded_reqs >= n and padded_tokens >= tok:
                            _add_key((n, padded_reqs, tok, padded_tokens))
                            break

        # 2b. Full-bucket varlen FULL decode keys (one per varlen bucket covers
        # every active request count for adaptive verification and mixed decode
        # steps that fill their bucket).
        if include_varlen and varlen_sizes:
            for padded_tokens in varlen_sizes:
                padded_reqs = min(padded_tokens, max_num_seqs)
                if padded_tokens < padded_reqs * query_len:
                    _add_key((0, padded_reqs, padded_tokens, padded_tokens, query_len))

        # 3. DP > 1 cross-bucket padding: another DP rank can push this rank
        # into any larger uniform bucket `(padded, padded*q)` or into any varlen
        # FULL decode bucket `(padded_reqs, padded_tokens)` when ranks disagree
        # on uniform `q` (e.g. a rank admits a q=1 request or mixes drafts).
        if dp_size > 1:
            # 3a. Cross-bucket uniform decode keys: 1 <= n <= padded.
            for q, graph_reqs in reqs_by_query_len.items():
                for padded in graph_reqs:
                    for n in range(1, padded + 1):
                        if not _add_key((n, padded, n * q, padded * q), bounded=True):
                            break
            # 3b. Cross-bucket varlen FULL decode keys for uniform ranks:
            # prioritize primary query lengths (captured uniform `q`s and `q=1`).
            if varlen_sizes:
                primary_qs = sorted({1, *reqs_by_query_len.keys()})
                extra_qs = [q for q in range(2, query_len + 1) if q not in primary_qs]
                for q in primary_qs:
                    for padded_tokens in varlen_sizes:
                        padded_reqs = min(padded_tokens, max_num_seqs)
                        max_n = min(padded_reqs, padded_tokens // q)
                        for n in range(1, max_n + 1):
                            if not _add_key(
                                (n, padded_reqs, n * q, padded_tokens), bounded=True
                            ):
                                break
                # 3c. Adjacent-bucket varlen keys (num_tokens in
                # (prev_bucket, padded_tokens)) cover mixed-length and partial
                # adaptive-verification batches under the key budget.
                if include_varlen:
                    prev_bucket = 0
                    for padded_tokens in varlen_sizes:
                        padded_reqs = min(padded_tokens, max_num_seqs)
                        hi = min(padded_tokens - 1, padded_reqs * query_len - 1)
                        for tok in range(hi, prev_bucket, -1):
                            if not _add_key(
                                (0, padded_reqs, tok, padded_tokens, query_len),
                                bounded=True,
                            ):
                                break
                        prev_bucket = padded_tokens
                for q in extra_qs:
                    for padded_tokens in varlen_sizes:
                        padded_reqs = min(padded_tokens, max_num_seqs)
                        max_n = min(padded_reqs, padded_tokens // q)
                        for n in range(1, max_n + 1):
                            if not _add_key(
                                (n, padded_reqs, n * q, padded_tokens), bounded=True
                            ):
                                break
        elif include_varlen and varlen_sizes:
            # DP == 1: cover adjacent-bucket varlen token counts within budget.
            prev_bucket = 0
            for padded_tokens in varlen_sizes:
                padded_reqs = min(padded_tokens, max_num_seqs)
                hi = min(padded_tokens - 1, padded_reqs * query_len - 1)
                for tok in range(hi, prev_bucket, -1):
                    if not _add_key(
                        (0, padded_reqs, tok, padded_tokens, query_len),
                        bounded=True,
                    ):
                        break
                prev_bucket = padded_tokens

        keys.sort(key=lambda k: (k[3], k[1], k[0], k[2]), reverse=True)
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

    def can_record_varlen(self, attn_groups: list[list[AttentionGroup]]) -> bool:
        """Whether every metadata builder of `attn_groups` is safe for varlen
        decode metadata recording (uses device per-request boundaries without
        requiring uniform host query lengths)."""
        if not self.can_record(attn_groups):
            return False
        if self._recordable_varlen is None:
            from ..ampere.indexer_metadata import AmpereIndexerMetadataBuilder

            def _varlen_safe(builder: Any) -> bool:
                if isinstance(
                    builder, DeepseekV32IndexerMetadataBuilder
                ) and not isinstance(builder, AmpereIndexerMetadataBuilder):
                    return bool(
                        getattr(builder, "use_flattening", False)
                        or getattr(builder, "supports_varlen", False)
                    )
                return True

            self._recordable_varlen = all(
                _varlen_safe(group.get_metadata_builder())
                for groups in attn_groups
                for group in groups
            )
        return self._recordable_varlen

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
                "attention-metadata build (key=%s, recorded=%d); "
                "building it eagerly.",
                key,
                len(self._graphs),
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
            batch_swa_metadata_enabled,
            enter_shared_token_to_req,
            exit_shared_token_to_req,
            freeze_shared_token_to_req,
            has_shared_token_to_req,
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
        batch_swa = batch_swa_metadata_enabled()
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
            prev_shared_t2r = enter_shared_token_to_req()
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
                    if has_shared_token_to_req():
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

                freeze_shared_token_to_req()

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
                            main_stream if after is None else self._side_streams[after]
                        )
                        with torch.cuda.stream(stream):
                            built.update(build_fn(_slice_groups(branch)))
                    if need_swa:
                        built.update(build_fn(_slice_groups(swa_coalesced)))
                    for stream in self._side_streams[: len(rem_branches)]:
                        main_stream.wait_stream(stream)
            finally:
                exit_shared_token_to_req(prev_shared_t2r)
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
        self._recordable_varlen = None
