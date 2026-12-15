# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Microbatching (DBO) helpers for the V2 GPU model runner."""

import contextlib
import functools
import math
import threading
import weakref
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np
import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm.config import CUDAGraphMode, VllmConfig, get_layers_from_vllm_config
from vllm.distributed import get_dcp_group, get_tp_group, parallel_state
from vllm.distributed.device_communicators.nvlink_fabric import has_cross_node_nvlink
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.forward_context import (
    DPMetadata,
    ForwardContext,
    create_forward_context,
    override_forward_context,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.cuda_green_ctx import (
    CommComputeGreenCtx,
    maybe_create_comm_compute_green_ctx,
    should_enforce_rdma_legacy_floor,
)
from vllm.utils.torch_utils import current_stream
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.cp_utils import prepare_dcp_local_seq_lens
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.ubatch_utils import (
    UBatchSlice,
    UBatchSlices,
    create_sm_control_context,
    maybe_create_ubatch_slices,
)
from vllm.v1.worker.ubatching import (
    dbo_comm_stream_priority,
    make_ubatch_contexts,
)
from vllm.v1.worker.utils import AttentionGroup

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.dp_utils import DPSyncState

logger = init_logger(__name__)


# A request-boundary split leaves each microbatch at least this share of the
# tokens; a lopsided split has nothing to overlap and runs as one batch.
_MIN_UBATCH_TOKEN_SHARE = 0.25
# A request boundary this balanced is taken over a split inside a request.
_BALANCED_UBATCH_TOKEN_SHARE = 0.45
# Under DCP, splitting inside a single request duplicates its prefix KV gather
# across both microbatches; below this many scheduled tokens in the straddling
# request (e.g. 64K+4096 -> 2048/ubatch), the extra gather outweighs overlap.
_DCP_INTRA_REQ_MIN_TOKENS = 8192


def request_boundary_split(num_scheduled_tokens: np.ndarray) -> int | None:
    """Token index of the request boundary nearest the batch midpoint.

    None when no boundary leaves both halves `_MIN_UBATCH_TOKEN_SHARE` of the
    tokens, including single-request batches.
    """
    cu_num_tokens = np.cumsum(num_scheduled_tokens)
    if len(cu_num_tokens) < 2:
        return None
    total = int(cu_num_tokens[-1])
    boundaries = cu_num_tokens[:-1]
    split = int(boundaries[np.abs(boundaries - total / 2).argmin()])
    if min(split, total - split) < _MIN_UBATCH_TOKEN_SHARE * total:
        return None
    return split


def recurrent_split_point(
    num_scheduled_tokens: np.ndarray,
    num_computed_tokens: np.ndarray,
    splittable: np.ndarray,
    alignment: int | None,
    spans: Sequence[Sequence[tuple[int, int]]] | None = None,
    *,
    checkpoints: Mapping[int, Mapping[int, tuple[int, int]]] | None = None,
    min_intra_req_tokens: int = 0,
) -> int | None:
    """Token index where a single DP rank splits a batch with recurrent layers.

    The request boundary nearest the midpoint when it leaves each microbatch
    `_BALANCED_UBATCH_TOKEN_SHARE` of the tokens. Otherwise the more balanced
    of that boundary and a position inside the prefill holding the midpoint
    where its sequence reaches a multiple of `alignment` (the Mamba block size
    in align mode): the later microbatch continues that request from the state
    the earlier one stores at that position, as a chunked prefill continues
    across steps. `splittable` marks the requests that may be divided this way.
    `spans[i]` holds request i's bidirectional ranges (inclusive positions,
    e.g. image tokens): a split never separates two positions of one range,
    since the earlier microbatch would attend to KV the later one writes.
    `checkpoints` are the batch's Mamba prefill checkpoints, as in
    `InputBatch.mamba_prefill_checkpoints`: a split never lands on one, since
    kernels export a checkpoint only strictly inside a microbatch's query.
    `min_intra_req_tokens` gates splitting inside a straddling request without
    blocking request-boundary splits.
    """
    split = request_boundary_split(num_scheduled_tokens)
    if alignment is None:
        return split
    cu_num_tokens = np.cumsum(num_scheduled_tokens)
    total = int(cu_num_tokens[-1])
    mid = total / 2
    if split is not None and min(split, total - split) >= (
        _BALANCED_UBATCH_TOKEN_SHARE * total
    ):
        return split
    inner = _split_inside_request(
        num_scheduled_tokens,
        num_computed_tokens,
        splittable,
        alignment,
        spans,
        checkpoints,
        min_req_tokens=min_intra_req_tokens,
    )
    if inner is None or (split is not None and abs(split - mid) <= abs(inner - mid)):
        return split
    return inner


def _split_inside_request(
    num_scheduled_tokens: np.ndarray,
    num_computed_tokens: np.ndarray,
    splittable: np.ndarray,
    alignment: int,
    spans: Sequence[Sequence[tuple[int, int]]] | None,
    checkpoints: Mapping[int, Mapping[int, tuple[int, int]]] | None,
    *,
    min_req_tokens: int = 0,
) -> int | None:
    """The aligned position nearest the midpoint inside the request holding
    it (`recurrent_split_point`), or None."""
    cu_num_tokens = np.cumsum(num_scheduled_tokens)
    total = int(cu_num_tokens[-1])
    mid = total / 2
    req = int(np.searchsorted(cu_num_tokens, mid))
    if (
        req >= len(cu_num_tokens)
        or not splittable[req]
        or int(num_scheduled_tokens[req]) < min_req_tokens
    ):
        return None
    start = total - int(num_scheduled_tokens[req:].sum())
    computed = int(num_computed_tokens[req])
    first = (computed // alignment + 1) * alignment
    # Before the chunk's last block boundary, so the later part holds the
    # prompt's prefix-cache checkpoint.
    last = (computed + int(num_scheduled_tokens[req])) // alignment * alignment
    positions = np.arange(first, last, alignment)
    if spans is not None:
        for lo, hi in spans[req]:
            positions = positions[(positions <= lo) | (positions > hi)]
    if checkpoints:
        offsets = [ckpts[req][0] for ckpts in checkpoints.values() if req in ckpts]
        positions = positions[~np.isin(positions - computed, offsets)]
    if positions.size == 0:
        return None
    candidates = positions - computed + start
    split = int(candidates[np.abs(candidates - mid).argmin()])
    if min(split, total - split) < _MIN_UBATCH_TOKEN_SHARE * total:
        return None
    return split


def prefill_split_alignment(vllm_config: VllmConfig) -> int | None:
    """Sequence-position modulus where a single-DP-rank prefill may split
    between microbatches, or None to split on request boundaries only.

    Pure-attention causal models carry no per-request recurrent state, so any
    position works. Recurrent (Mamba / linear-attention) layers without prefix
    caching keep one running state slot per request, so any position works;
    with prefix caching, every recurrent layer must share the running slot
    across split microbatches (`shares_split_prefill_slot`) and the split falls
    on a block boundary.

    Under DCP, aligning to a full interleave cycle (`dcp_size * cp_interleave`)
    gives every DCP rank an equal KV shard in the leading microbatch and avoids
    partial-group gather padding.
    """
    parallel_config = vllm_config.parallel_config
    model_config = vllm_config.model_config
    cache_config = vllm_config.cache_config
    if (
        parallel_config.pipeline_parallel_size > 1
        or getattr(parallel_config, "prefill_context_parallel_size", 1) > 1
        or model_config.enable_prompt_embeds
        or model_config.is_encoder_decoder
        or model_config.is_diffusion
        or model_config.runner_type != "generate"
        or not getattr(getattr(model_config, "hf_text_config", None), "is_causal", True)
    ):
        return None

    from vllm.model_executor.layers.mamba.abstract import MambaBase

    layers = get_layers_from_vllm_config(vllm_config, cast(type[Any], MambaBase))
    if layers:
        if not cache_config.enable_prefix_caching:
            alignment = 1
        elif all(
            getattr(layer, "shares_split_prefill_slot", False)
            for layer in layers.values()
        ):
            alignment = cache_config.block_size
        else:
            return None
    else:
        alignment = 1

    dcp_size = parallel_config.decode_context_parallel_size
    if dcp_size > 1:
        alignment = math.lcm(
            alignment, dcp_size * parallel_config.cp_kv_cache_interleave_size
        )
    return alignment


def splittable_prefills(
    is_prefilling: np.ndarray, prefill_runs_as_decode: np.ndarray | None
) -> np.ndarray:
    """Requests a microbatch boundary may cut: prompts that run as prefills."""
    if prefill_runs_as_decode is None:
        return is_prefilling
    return is_prefilling & ~prefill_runs_as_decode


class UBatchState(NamedTuple):
    """Per-microbatch inputs for one dual-batch-overlap step."""

    slices: UBatchSlices
    forward_contexts: list[ForwardContext]
    # Per microbatch: tokens of its first request that earlier ones run.
    continued_tokens: list[int]


def create_ubatch_slices(
    input_batch: InputBatch,
    num_ubatches: int,
    uniform_token_count: int | None = None,
    *,
    split_point: int | None = None,
) -> UBatchSlices:
    """Split a DP-padded batch into the slices its microbatches run on.

    Splitting at the midpoint of the DP-padded token count leaves the trailing
    microbatch anywhere from full to entirely inside the padding. Clamping its
    request slice onto the last request leaves it holding that request with
    zero query tokens -- the shape a straddling request already takes -- so it
    stays well-formed with no work to do, like a dummy run.

    A uniform batch of multi-token queries (spec decode verification) is split
    on a request boundary instead, so each microbatch stays a uniform decode.
    `uniform_token_count` must be agreed across DP ranks.

    A single DP rank can supply a `split_point` where request state can pass
    from one microbatch to the next.
    """
    if split_point is not None:
        assert num_ubatches == 2 and 0 < split_point < input_batch.num_tokens
    elif uniform_token_count is not None and uniform_token_count > 1:
        num_tokens = input_batch.num_tokens_after_padding
        reqs_per_ubatch = num_tokens // (uniform_token_count * num_ubatches)
        if reqs_per_ubatch > 0:
            split_point = reqs_per_ubatch * uniform_token_count
    _, ubatch_slices = maybe_create_ubatch_slices(
        True,
        input_batch.num_scheduled_tokens,
        input_batch.num_tokens_after_padding,
        input_batch.num_reqs_after_padding,
        num_ubatches,
        split_point=split_point,
    )
    assert ubatch_slices is not None
    return [
        UBatchSlice(
            slice(
                min(s.request_slice.start, input_batch.num_reqs - 1),
                min(s.request_slice.stop, input_batch.num_reqs_after_padding),
            ),
            s.token_slice,
        )
        for s in ubatch_slices
    ]


def continued_tokens(
    num_scheduled_tokens: np.ndarray, ubatch_slices: UBatchSlices
) -> list[int]:
    """Per microbatch, the tokens of its first request that earlier
    microbatches run."""
    starts = np.concatenate(([0], np.cumsum(num_scheduled_tokens)))
    return [
        max(0, s.token_slice.start - int(starts[s.request_slice.start]))
        for s in ubatch_slices
    ]


def _slice_input_batch(
    input_batch: InputBatch,
    ubatch_slice: UBatchSlice,
    query_start_loc_buf: torch.Tensor,
    seq_lens_buf: torch.Tensor,
    dcp_local_seq_lens_buf: torch.Tensor | None = None,
    *,
    dcp_size: int = 1,
    dcp_rank: int = 0,
    cp_interleave: int = 1,
) -> InputBatch:
    """Build the sub-`InputBatch` a single microbatch runs on.

    A request straddling the boundary appears in both microbatches, its query
    truncated to the tokens each one owns.

    Query offsets and sequence lengths (including DCP-local lengths) are
    written to the caller's persistent buffers after truncation. Other GPU
    inputs are views of the full batch's buffers.

    The sub-batch describes the forward pass only. Sampling runs once over the
    merged batch, so `logits_indices`, `cu_num_logits` and the other draft-token
    fields are carried over unchanged and must not be read off a sub-batch.
    Per-request draft counts are sliced: hybrid attention metadata reads them.
    """
    assert not ubatch_slice.is_empty(), f"Ubatch slice {ubatch_slice} is empty"

    req_start = ubatch_slice.request_slice.start
    req_stop = ubatch_slice.request_slice.stop
    tok_start = ubatch_slice.token_slice.start
    tok_stop = ubatch_slice.token_slice.stop

    num_reqs_padded = req_stop - req_start
    num_tokens_padded = tok_stop - tok_start
    # The trailing microbatch may extend past the real batch into CUDA graph
    # padding; the unpadded counts stop at the last real request/token.
    num_reqs = max(0, min(req_stop, input_batch.num_reqs) - req_start)
    num_tokens = max(0, min(tok_stop, input_batch.num_tokens) - tok_start)

    query_start_loc = _slice_query_start_loc(
        input_batch.query_start_loc,
        query_start_loc_buf[: num_reqs_padded + 1],
        req_start,
        req_stop,
        tok_start,
        num_tokens_padded,
    )
    query_start_loc_np = np.clip(
        input_batch.query_start_loc_np[req_start : req_stop + 1] - tok_start,
        0,
        num_tokens_padded,
    ).astype(np.int32)

    seq_lens = _slice_seq_lens(
        input_batch.seq_lens,
        seq_lens_buf[:num_reqs_padded],
        input_batch.query_start_loc,
        req_start,
        req_stop,
        tok_stop,
    )
    # Same truncation as `_slice_seq_lens`, on the host-side upper bound.
    seq_lens_cpu_upper_bound = input_batch.seq_lens_cpu_upper_bound[
        req_start:req_stop
    ].clone()
    tokens_truncated = max(0, int(input_batch.query_start_loc_np[req_stop]) - tok_stop)
    if tokens_truncated:
        seq_lens_cpu_upper_bound[-1] -= tokens_truncated

    # Query lengths of the truncated requests, so consumers that derive
    # max_query_len from this array see the microbatch's own lengths.
    num_scheduled_tokens = np.diff(query_start_loc_np)[:num_reqs]

    # A request continued from the previous microbatch has computed the tokens
    # that microbatch ran.
    num_computed_tokens_np = input_batch.num_computed_tokens_np[req_start:req_stop]
    num_computed_prefill_tokens_np = input_batch.num_computed_prefill_tokens_np[
        req_start:req_stop
    ]
    prefill_len_np = input_batch.prefill_len_np[req_start:req_stop]
    is_prefilling_np = input_batch.is_prefilling_np[req_start:req_stop]
    has_prefill = input_batch.has_prefill
    first_req_len = (
        int(input_batch.query_start_loc_np[req_start + 1])
        - int(input_batch.query_start_loc_np[req_start])
        if num_reqs
        else 0
    )
    tokens_before = (
        min(
            max(0, tok_start - int(input_batch.query_start_loc_np[req_start])),
            first_req_len,
        )
        if num_reqs
        else 0
    )
    if tokens_before and num_reqs:
        num_computed_tokens_np = num_computed_tokens_np.copy()
        num_computed_tokens_np[0] += tokens_before
        num_computed_prefill_tokens_np = num_computed_prefill_tokens_np.copy()
        num_computed_prefill_tokens_np[0] = min(
            num_computed_prefill_tokens_np[0] + tokens_before, prefill_len_np[0]
        )
        is_prefilling_np = num_computed_prefill_tokens_np < prefill_len_np
        has_prefill = bool(is_prefilling_np[:num_reqs].any())

    dcp_local_seq_lens = None
    if dcp_size > 1:
        assert dcp_local_seq_lens_buf is not None
        dcp_local_seq_lens = prepare_dcp_local_seq_lens(
            dcp_local_seq_lens_buf,
            seq_lens,
            num_reqs,
            dcp_size,
            dcp_rank,
            cp_interleave,
            num_reqs_padded=num_reqs_padded,
        )

    return replace(
        input_batch,
        req_ids=input_batch.req_ids[req_start : min(req_stop, input_batch.num_reqs)],
        num_reqs=num_reqs,
        num_reqs_after_padding=num_reqs_padded,
        idx_mapping=input_batch.idx_mapping[req_start:req_stop],
        idx_mapping_np=input_batch.idx_mapping_np[req_start:req_stop],
        num_scheduled_tokens=num_scheduled_tokens,
        num_tokens=num_tokens,
        num_tokens_after_padding=num_tokens_padded,
        query_start_loc=query_start_loc,
        query_start_loc_np=query_start_loc_np,
        seq_lens=seq_lens,
        seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
        dcp_local_seq_lens=dcp_local_seq_lens,
        num_computed_tokens_np=num_computed_tokens_np,
        prefill_len_np=prefill_len_np,
        num_computed_prefill_tokens_np=num_computed_prefill_tokens_np,
        is_prefilling_np=is_prefilling_np,
        has_prefill=has_prefill,
        prefill_runs_as_decode_np=(
            None
            if input_batch.prefill_runs_as_decode_np is None
            else input_batch.prefill_runs_as_decode_np[req_start:req_stop]
        ),
        input_ids=input_batch.input_ids[tok_start:tok_stop],
        positions=input_batch.positions[tok_start:tok_stop],
        is_padding=input_batch.is_padding[tok_start:tok_stop],
        prompt_lens=(
            None
            if input_batch.prompt_lens is None
            else input_batch.prompt_lens[req_start:req_stop]
        ),
        max_seq_len_np=None,
        fast_prefill=None,
        num_draft_tokens_per_req=(
            None
            if input_batch.num_draft_tokens_per_req is None
            else input_batch.num_draft_tokens_per_req[
                req_start : min(req_stop, input_batch.num_reqs)
            ]
        ),
        mamba_prefill_checkpoints=_slice_prefill_checkpoints(
            input_batch.mamba_prefill_checkpoints,
            req_start,
            tokens_before,
            num_scheduled_tokens,
        ),
        req_offset=input_batch.req_offset + req_start,
        first_req_tokens_before=tokens_before,
        last_req_tokens_after=tokens_truncated if num_reqs else 0,
    )


def _slice_prefill_checkpoints(
    checkpoints: Mapping[int, Mapping[int, tuple[int, int]]] | None,
    req_start: int,
    tokens_before: int,
    query_lens: np.ndarray,
) -> dict[int, dict[int, tuple[int, int]]] | None:
    """A microbatch's Mamba prefill checkpoints, keyed by its own rows, at
    offsets into its part of each query. A split request's checkpoint goes to
    the part it falls strictly inside (`recurrent_split_point`)."""
    if not checkpoints:
        return None
    sliced: dict[int, dict[int, tuple[int, int]]] = {}
    for group_id, group_ckpts in checkpoints.items():
        rows: dict[int, tuple[int, int]] = {}
        for row, (offset, block_id) in group_ckpts.items():
            row -= req_start
            if row == 0:
                offset -= tokens_before
            if 0 <= row < len(query_lens) and 0 < offset < query_lens[row]:
                rows[row] = (offset, block_id)
        if rows:
            sliced[group_id] = rows
    return sliced or None


def _slice_query_start_loc(
    query_start_loc: torch.Tensor,
    out: torch.Tensor,
    req_start: int,
    req_stop: int,
    tok_start: int,
    num_tokens_padded: int,
) -> torch.Tensor:
    """Rebase query_start_loc onto the microbatch's token range.

    The clamp truncates the requests straddling either boundary to the tokens
    this microbatch owns.
    """
    torch.sub(query_start_loc[req_start : req_stop + 1], tok_start, out=out)
    return out.clamp_(0, num_tokens_padded)


def _slice_seq_lens(
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    query_start_loc: torch.Tensor,
    req_start: int,
    req_stop: int,
    tok_stop: int,
) -> torch.Tensor:
    """Slice seq_lens, shortening the request truncated at the boundary.

    Only tokens past the end of this microbatch are missing; tokens it owns in
    an *earlier* microbatch are computed before this one reads them, so they
    still count. Deriving the truncation from this microbatch's own query
    lengths would subtract them twice. It is computed from tensors, not Python
    ints, so this stays valid inside a CUDA graph.
    """
    out.copy_(seq_lens[req_start:req_stop])
    last = req_stop - req_start - 1
    out[last] -= (query_start_loc[req_stop] - tok_stop).clamp_(min=0)
    return out


def slice_model_inputs(
    model_inputs: dict[str, Any],
    ubatch_slice: UBatchSlice,
    request_inputs: tuple[str, ...] = (),
    request_history_inputs: tuple[str, ...] = (),
    *,
    continued_tokens: int = 0,
) -> dict[str, Any]:
    """Narrow the model's per-token inputs, and the `request_inputs` indexed
    by request, to one microbatch.

    `continued_tokens` of the microbatch's first request run in earlier
    microbatches: its `request_history_inputs` row then ends at the
    microbatch's first token instead of the chunk's."""
    token_slice = ubatch_slice.token_slice
    sliced = dict(model_inputs)
    for key in request_inputs:
        value = model_inputs.get(key)
        if value is not None:
            sliced[key] = value[ubatch_slice.request_slice]
    if continued_tokens and request_history_inputs:
        input_ids = model_inputs["input_ids"]
        assert input_ids is not None
        start = token_slice.start
        for key in request_history_inputs:
            window = sliced.get(key)
            if window is not None:
                depth = window.shape[1]
                available = min(depth, continued_tokens)
                previous = input_ids[start - available : start].flip(0)
                first = torch.cat((previous, window[0, : depth - available]))
                sliced[key] = torch.cat((first.unsqueeze(0), window[1:]))
    for key in ("input_ids", "inputs_embeds"):
        value = model_inputs.get(key)
        if value is not None:
            sliced[key] = value[token_slice]

    positions = model_inputs["positions"]
    # M-RoPE carries a leading section dim.
    sliced["positions"] = (
        positions[:, token_slice] if positions.ndim == 2 else positions[token_slice]
    )

    intermediate_tensors = model_inputs.get("intermediate_tensors")
    if intermediate_tensors is not None:
        sliced["intermediate_tensors"] = intermediate_tensors[token_slice]
    return sliced


def merge_ubatch_outputs(outputs: list[Any]) -> Any:
    """Reassemble the full-batch model output from the per-microbatch ones.

    Models return hidden states, a tuple of those plus a list of auxiliary
    hidden states (EAGLE3, DFlash, DSpark), or IntermediateTensors on non-final
    pipeline ranks.
    """
    first = outputs[0]
    if isinstance(first, IntermediateTensors):
        return IntermediateTensors(
            {
                key: torch.cat([out.tensors[key] for out in outputs], dim=0)
                for key in first.tensors
            }
        )
    if isinstance(first, tuple):
        return tuple(merge_ubatch_outputs(list(parts)) for parts in zip(*outputs))
    if isinstance(first, list):
        return [merge_ubatch_outputs(list(parts)) for parts in zip(*outputs)]
    if first is None:
        return None
    return torch.cat(outputs, dim=0)


def _should_serialize_dbo_comm(tp_group: Any, device: torch.device) -> bool:
    """Whether DBO collectives must serialize onto the shared comm stream.

    On shared-bus interconnects (e.g. PCIe without NVLink), concurrent
    collectives from peer microbatches contend for the same bus and copy
    engines. Fully-connected NVLink/XGMI domains keep independent streams.

    Without an active PCIe transport this probes the topology with
    collectives on the TP CPU group. Errors propagate: a rank that skipped
    the remaining collectives would leave its peers blocked in them."""
    world_size = getattr(tp_group, "world_size", 1)
    if world_size <= 1:
        return False
    tp_comm = getattr(tp_group, "device_communicator", None)
    pcie = getattr(tp_comm, "pcie", None)
    if pcie is not None and getattr(pcie, "enabled", False):
        return True
    cpu_group = getattr(tp_group, "cpu_group", None)
    if not (current_platform.is_cuda() and device.type == "cuda" and cpu_group):
        return False
    if not all(in_the_same_node_as(cpu_group, source_rank=0)):
        return not has_cross_node_nvlink(cpu_group)
    dev_idx = (
        device.index
        if device.index is not None
        else torch.accelerator.current_device_index()
    )
    phys = current_platform.visible_device_id_to_physical_device_id(dev_idx)
    ids: list[int] = [0] * world_size
    dist.all_gather_object(ids, phys, group=cpu_group)
    return not current_platform.is_fully_connected(ids)


@dataclass(slots=True)
class _UBatchJob:
    ubatch_context: Any
    inputs: dict[str, Any]
    model: Any
    compute_stream: Any
    for_capture: bool
    outputs: dict[int, Any]
    errors: dict[int, BaseException]


class _UBatchWorker:
    """Persistent thread that executes one microbatch slot across steps."""

    def __init__(
        self,
        worker_id: int,
        device: torch.device,
        dtype: Any,
        comm_stream: Any,
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.comm_stream = comm_stream
        self._start_event = threading.Event()
        self._done_event = threading.Event()
        self._done_event.set()
        self._stop = False
        self.failed = False
        self._job: _UBatchJob | None = None
        self.thread = threading.Thread(
            target=self._run_loop,
            name=f"ubatch-worker-{worker_id}",
            daemon=True,
        )
        self.thread.start()

    @property
    def is_alive(self) -> bool:
        return not self.failed and self.thread.is_alive()

    @property
    def is_busy(self) -> bool:
        return not self._done_event.is_set()

    def submit(self, job: _UBatchJob) -> None:
        self._done_event.clear()
        self._job = job
        self._start_event.set()

    def wait_done(self) -> None:
        self._done_event.wait()

    def stop(self) -> None:
        self._stop = True
        self._start_event.set()

    def join(self) -> None:
        if self.thread is not threading.current_thread():
            self.thread.join()

    @torch.inference_mode()
    def _run_loop(self) -> None:
        device_initialized = self.device.type == "cpu"
        while True:
            self._start_event.wait()
            self._start_event.clear()
            if self._stop:
                return
            job = self._job
            if job is None:
                continue
            ubatch_context = job.ubatch_context
            entered = False
            try:
                if not device_initialized:
                    # Persistent threads bind to the worker's device once.
                    torch.accelerator.set_device_index(self.device.index)
                    device_initialized = True
                if job.for_capture:
                    # Allocate cuBLAS workspaces before capture.
                    for stream in (job.compute_stream, self.comm_stream):
                        with torch.cuda.stream(stream):
                            torch.cuda.current_blas_handle()
                            if current_platform.is_rocm():
                                # hipBLASLt handles are per thread and stream and
                                # only a GEMM creates one; creating it in capture
                                # fails.
                                x = torch.zeros(
                                    1, 1, dtype=self.dtype, device=self.device
                                )
                                torch.mm(x, x)
                with ubatch_context:
                    entered = True
                    job.outputs[ubatch_context.id] = job.model(**job.inputs)
            except BaseException as e:  # noqa: BLE001
                # Recorded so finish() can report which microbatch broke.
                # Note the siblings are not told to unwind: microbatches hand
                # control to each other, so one that dies mid-forward leaves
                # the others parked on a handoff that never comes and the step
                # hangs. Fixing it means changing the handoff protocol in
                # ubatching.py.
                job.errors[ubatch_context.id] = e
                # The sibling may wait on a hand-off forever: log before finish().
                logger.exception("Microbatch %d failed", ubatch_context.id)
                self.failed = True
                if not entered:
                    with contextlib.suppress(Exception):
                        ubatch_context.ready_barrier.abort()
            finally:
                self._job = None
                job = None
                ubatch_context = None
                self._done_event.set()
            if self.failed:
                return


def _shutdown_workers(workers: list[_UBatchWorker | None]) -> None:
    live = [w for w in workers if w is not None]
    workers.clear()
    for worker in live:
        worker.stop()
    for worker in live:
        worker.join()


class UBatchRunner:
    """Runs the model on two or more microbatches that overlap each other.

    Each microbatch gets a thread and its own forward context. Only one thread
    holds the GPU at a time; they hand off to each other at the communication
    points inside the model (see `vllm.v1.worker.ubatching`), so one
    microbatch's expert all-to-all overlaps the other's compute.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        model_state: ModelState,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        max_num_reqs: int,
    ):
        self.vllm_config = vllm_config
        self.parallel_config = vllm_config.parallel_config
        self.num_ubatches = self.parallel_config.num_ubatches
        self.dcp_size = self.parallel_config.decode_context_parallel_size
        self.dcp_rank = get_dcp_group().rank_in_group if self.dcp_size > 1 else 0
        self.cp_interleave = self.parallel_config.cp_kv_cache_interleave_size
        self.device = device
        self.model_state = model_state
        self.attn_groups = attn_groups
        self.kv_cache_config = kv_cache_config
        # `query_start_loc` and `seq_lens` are rebased onto each microbatch's
        # own token range, so they cannot be views of the full batch's buffers.
        # Allocating up front keeps their addresses stable across replays.
        self.ubatch_query_start_loc = [
            torch.zeros(max_num_reqs + 1, dtype=torch.int32, device=device)
            for _ in range(self.num_ubatches)
        ]
        self.ubatch_seq_lens = [
            torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
            for _ in range(self.num_ubatches)
        ]
        self.ubatch_dcp_local_seq_lens = [
            torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
            if self.dcp_size > 1
            else None
            for _ in range(self.num_ubatches)
        ]
        model_cfg = getattr(vllm_config, "model_config", None)
        hf_text_cfg = getattr(model_cfg, "hf_text_config", None)
        num_experts = (
            getattr(hf_text_cfg, "num_experts", None)
            or getattr(hf_text_cfg, "n_routed_experts", None)
            if getattr(model_cfg, "is_moe", False) and hf_text_cfg is not None
            else None
        )
        all2all_backend = getattr(self.parallel_config, "all2all_backend", None)
        self.green_ctx: CommComputeGreenCtx | None = (
            maybe_create_comm_compute_green_ctx(
                device,
                all2all_backend=all2all_backend,
                num_experts=num_experts,
                rdma_legacy_mode=(
                    all2all_backend == "flashinfer_rdma"
                    and should_enforce_rdma_legacy_floor()
                ),
                comm_priority=dbo_comm_stream_priority(),
            )
        )
        # Only bind capture_stream to the partitioned compute Green Context
        # when captured graphs actually overlap on comm_stream. FlashInfer RDMA
        # runs non-overlapping recv_hook capture, so keeping capture_stream on
        # a full-SM stream avoids any permanent SM tax on captured graphs and
        # capture warmups.
        self._use_green_ctx_for_capture = self.green_ctx is not None and not (
            all2all_backend == "flashinfer_rdma"
            and self.parallel_config.dbo_schedule != "all-reduce-overlap"
        )
        if self.green_ctx is not None:
            self.comm_stream = self.green_ctx.comm_stream
            self.compute_stream: torch.cuda.Stream | None = (
                self.green_ctx.compute_stream
            )
            self.capture_stream = (
                self.green_ctx.compute_stream
                if self._use_green_ctx_for_capture
                else torch.cuda.Stream(device=device)
            )
        else:
            self.comm_stream = torch.cuda.Stream(
                device=device, priority=dbo_comm_stream_priority()
            )
            # Threads and graph capture must use the same compute stream.
            self.capture_stream = torch.cuda.Stream(device=device)
            self.compute_stream = None
        # The microbatch threads plus the thread that starts them.
        self.ready_barrier = threading.Barrier(self.num_ubatches + 1)
        self.serialize_dbo_comm = False
        if self.parallel_config.dbo_schedule == "all-reduce-overlap":
            tp_group = get_tp_group()
            self.serialize_dbo_comm = _should_serialize_dbo_comm(tp_group, self.device)
            # The TP and DCP collectives run on the comm stream; on shared-bus
            # topologies (e.g. PCIe), TP-scoped auxiliary groups (token-parallel
            # `_TPC`, `_ETP`) serialize onto it too. Collective: every rank
            # binds in the same order.
            groups_to_bind = [tp_group]
            if self.dcp_size > 1:
                groups_to_bind.append(get_dcp_group())
            if self.serialize_dbo_comm:
                tp_ranks = list(tp_group.ranks)
                for extra_group in (parallel_state._TPC, parallel_state._ETP):
                    if extra_group is not None and list(extra_group.ranks) == tp_ranks:
                        groups_to_bind.append(extra_group)
                logger.info_once(
                    "DBO shared-bus topology detected: serializing all "
                    "collectives onto the shared DBO comm stream."
                )
            bound_comms: set[int] = set()
            for group in groups_to_bind:
                pynccl_comm = getattr(group.device_communicator, "pynccl_comm", None)
                if pynccl_comm is not None and id(pynccl_comm) not in bound_comms:
                    pynccl_comm.bind_stream(self.comm_stream)
                    bound_comms.add(id(pynccl_comm))
        self._pending_finish: Callable[[], Any] | None = None
        self._workers: list[_UBatchWorker | None] = []
        self._finalizer = weakref.finalize(self, _shutdown_workers, self._workers)
        self.sm_control = (
            create_sm_control_context(
                self.parallel_config,
                comm_sms_override=self.green_ctx.comm_sms,
                compute_sms_override=self.green_ctx.compute_sms,
            )
            if self.green_ctx is not None
            else create_sm_control_context(self.parallel_config)
        )
        streams_to_prepare: list[torch.cuda.Stream] = [
            current_stream(),
            self.capture_stream,
        ]
        if (
            self.compute_stream is not None
            and self.compute_stream is not self.capture_stream
        ):
            streams_to_prepare.append(self.compute_stream)
        streams_to_prepare.append(self.comm_stream)
        current_platform.prepare_ubatch_streams(
            self.device,
            tuple(streams_to_prepare),
            self.num_ubatches,
        )

    @functools.cached_property
    def prefill_split_alignment(self) -> int | None:
        """Sequence-position modulus for splitting a prefill between microbatches."""
        return prefill_split_alignment(self.vllm_config)

    @functools.cached_property
    def prefill_split_min_req_tokens(self) -> int:
        """Minimum scheduled tokens in a request before splitting inside it."""
        return _DCP_INTRA_REQ_MIN_TOKENS if self.dcp_size > 1 else 0

    def _use_sm_control(
        self, *, for_capture: bool, cg_mode: CUDAGraphMode | None = None
    ) -> bool:
        """Whether microbatches run under `self.sm_control`.

        Matches `begin_capturable_run`: when `green_ctx` is disabled for
        capture (e.g. non-overlapping FlashInfer RDMA), captured graphs and
        their FULL replays run on the full GPU instead of the partitioned
        compute Green Context, so metadata must be planned for the full GPU
        too. Eager microbatches always run under `self.sm_control`.
        """
        green_ctx = getattr(self, "green_ctx", None)
        if green_ctx is None or getattr(self, "_use_green_ctx_for_capture", False):
            return True
        return not for_capture and cg_mode != CUDAGraphMode.FULL

    def prepare(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        batch_desc: "BatchExecutionDescriptor",
        dp_sync_state: "DPSyncState | None" = None,
        for_capture: bool = False,
        *,
        split_point: int | None = None,
    ) -> UBatchState:
        """Split the batch into the microbatches the step will run on.

        Attention metadata is built per microbatch and carried in the forward
        contexts the threads install, not in the caller's.

        FULL uses padded sizes; `for_capture` refreshes metadata from dummy
        block tables. Eager steps split by the DP-agreed uniform token count in
        `dp_sync_state` (see `create_ubatch_slices`); FULL replays the split
        its graph captured with.
        """
        cg_mode = batch_desc.cg_mode
        uniform_token_count = (
            batch_desc.uniform_token_count
            if cg_mode == CUDAGraphMode.FULL or dp_sync_state is None
            else dp_sync_state.uniform_token_count
        )
        ubatch_slices = create_ubatch_slices(
            input_batch,
            self.num_ubatches,
            uniform_token_count,
            split_point=split_point,
        )

        attn_metadata = []
        slot_mappings_by_layer = []
        is_padding = []
        sm_control_ctx = (
            self.sm_control
            if self._use_sm_control(for_capture=for_capture, cg_mode=cg_mode)
            else contextlib.nullcontext()
        )
        for i, ubatch_slice in enumerate(ubatch_slices):
            ubatch = _slice_input_batch(
                input_batch,
                ubatch_slice,
                self.ubatch_query_start_loc[i],
                self.ubatch_seq_lens[i],
                self.ubatch_dcp_local_seq_lens[i],
                dcp_size=self.dcp_size,
                dcp_rank=self.dcp_rank,
                cp_interleave=self.cp_interleave,
            )
            ubatch_slot_mappings = slot_mappings[:, ubatch_slice.token_slice]
            ubatch_block_tables = tuple(
                block_table[ubatch_slice.request_slice] for block_table in block_tables
            )
            # Builders that plan DeepGEMM work must see the microbatch's SM count.
            with sm_control_ctx:
                attn_metadata.append(
                    self.model_state.prepare_attn(
                        ubatch,
                        cg_mode,
                        ubatch_block_tables,
                        ubatch_slot_mappings,
                        self.attn_groups,
                        self.kv_cache_config,
                        ubatch_idx=i,
                        for_capture=for_capture,
                    )
                )
            slot_mappings_by_layer.append(
                build_slot_mappings_by_layer(ubatch_slot_mappings, self.kv_cache_config)
            )
            is_padding.append(ubatch.is_padding)

        return UBatchState(
            slices=ubatch_slices,
            forward_contexts=self._make_forward_contexts(
                ubatch_slices, attn_metadata, slot_mappings_by_layer, is_padding
            ),
            continued_tokens=continued_tokens(
                input_batch.num_scheduled_tokens, ubatch_slices
            ),
        )

    def _make_forward_contexts(
        self,
        ubatch_slices: UBatchSlices,
        attn_metadata: list[dict[str, Any]],
        slot_mappings_by_layer: list[dict[str, torch.Tensor]],
        is_padding: list[torch.Tensor | None],
    ) -> list[ForwardContext]:
        """Build one forward context per microbatch.

        The expert all-to-all runs once per microbatch, so each context's DP
        metadata carries that microbatch's token count. Microbatching pads every
        DP rank alike, so each rank can assume that count for the others too.
        """
        dp_size = self.parallel_config.data_parallel_size
        forward_contexts = []
        for i, ubatch_slice in enumerate(ubatch_slices):
            num_tokens = ubatch_slice.num_tokens
            num_tokens_across_dp = torch.full(
                (dp_size,), num_tokens, dtype=torch.int32, device="cpu"
            )
            forward_contexts.append(
                create_forward_context(
                    attn_metadata[i],
                    self.vllm_config,
                    dp_metadata=DPMetadata.make(
                        self.parallel_config, num_tokens, num_tokens_across_dp
                    )
                    if dp_size > 1
                    else None,
                    cudagraph_runtime_mode=CUDAGraphMode.NONE,
                    # A model picking a path per step sees the whole split.
                    ubatch_slices=ubatch_slices,
                    slot_mapping=slot_mappings_by_layer[i],
                    is_padding=is_padding[i],
                )
            )
        return forward_contexts

    def run(
        self,
        model: Any,
        model_inputs: dict[str, Any],
        ubatch_state: UBatchState,
    ) -> Any:
        finish = self.begin_capturable_run(model, model_inputs, ubatch_state)
        return finish()

    def _ensure_workers(self) -> list[_UBatchWorker]:
        workers = self._workers
        if len(workers) != self.num_ubatches:
            _shutdown_workers(workers)
            workers.extend([None] * self.num_ubatches)
        dtype = self.vllm_config.model_config.dtype
        resolved: list[_UBatchWorker] = []
        for i in range(self.num_ubatches):
            worker = workers[i]
            if worker is None or not worker.is_alive:
                if worker is not None:
                    worker.stop()
                    worker.join()
                worker = _UBatchWorker(i, self.device, dtype, self.comm_stream)
                workers[i] = worker
            resolved.append(worker)
        return resolved

    def _reset_barrier_if_broken(self) -> None:
        if self.ready_barrier.broken:
            self.ready_barrier.reset()

    def begin_capturable_run(
        self,
        model: Any,
        model_inputs: dict[str, Any],
        ubatch_state: UBatchState,
        for_capture: bool = False,
    ) -> Callable[[], Any]:
        """Dispatch microbatch workers and return a callback to run and wait.

        For capture, park workers outside the graph and call the callback inside.
        `for_capture` selects the capture stream and initializes cuBLAS workspaces
        before capture.

        Call the callback exactly once on this thread, or call `abort_pending_run`
        on failure to release parked workers.
        """
        ubatch_slices = ubatch_state.slices
        assert len(ubatch_slices) == len(ubatch_state.forward_contexts)
        assert len(ubatch_slices) == self.num_ubatches

        self._reset_barrier_if_broken()
        workers = self._ensure_workers()

        caller_stream = current_stream()
        use_green_ctx = self.green_ctx is not None and (
            self._use_green_ctx_for_capture if for_capture else True
        )
        use_green_eager = not for_capture and use_green_ctx
        if for_capture:
            compute_stream = self.capture_stream
        elif use_green_ctx and self.compute_stream is not None:
            compute_stream = self.compute_stream
            compute_stream.wait_stream(caller_stream)
        else:
            compute_stream = caller_stream
        ubatch_contexts = make_ubatch_contexts(
            num_micro_batches=self.num_ubatches,
            comm_stream=self.comm_stream,
            compute_stream=compute_stream,
            forward_contexts=ubatch_state.forward_contexts,
            ready_barrier=self.ready_barrier,
            schedule=self.parallel_config.dbo_schedule,
            token_offsets=[s.token_slice.start for s in ubatch_slices],
            serialize_comm=self.serialize_dbo_comm,
            green_ctx_active=use_green_ctx,
        )

        outputs: dict[int, Any] = {}
        errors: dict[int, BaseException] = {}

        sliced_inputs = [
            slice_model_inputs(
                model_inputs,
                ubatch_slice,
                self.model_state.request_inputs,
                self.model_state.request_history_inputs,
                continued_tokens=continued_tokens,
            )
            for ubatch_slice, continued_tokens in zip(
                ubatch_slices, ubatch_state.continued_tokens
            )
        ]

        # Workers own the forward context; keep it cleared and reserve SMs only
        # while an overlapped DBO window is active.
        stack = ExitStack()
        stack.enter_context(override_forward_context(None))
        if use_green_ctx or self.green_ctx is None:
            stack.enter_context(self.sm_control)

        try:
            for worker, ubatch_context, inputs in zip(
                workers, ubatch_contexts, sliced_inputs
            ):
                worker.submit(
                    _UBatchJob(
                        ubatch_context=ubatch_context,
                        inputs=inputs,
                        model=model,
                        compute_stream=compute_stream,
                        for_capture=for_capture,
                        outputs=outputs,
                        errors=errors,
                    )
                )

            # Park all workers before the caller starts capture.
            self.ready_barrier.wait()
        except BaseException as exc:
            with contextlib.suppress(Exception):
                self.ready_barrier.abort()
            for ctx in ubatch_contexts:
                ctx.cpu_wait_event.set()
            for worker in workers:
                if worker.is_busy:
                    worker.wait_done()
                if worker.failed:
                    worker.join()
            self._reset_barrier_if_broken()
            stack.close()
            if isinstance(exc, threading.BrokenBarrierError) and errors:
                failed = next(iter(errors))
                raise RuntimeError(
                    f"Microbatch {failed} of {self.num_ubatches} failed"
                ) from errors[failed]
            raise

        def finish() -> Any:
            try:
                ubatch_contexts[0].cpu_wait_event.set()
                for worker in workers:
                    worker.wait_done()
                    if worker.failed:
                        worker.join()
            finally:
                if use_green_eager:
                    caller_stream.wait_stream(compute_stream)
                    caller_stream.wait_stream(self.comm_stream)
                self._pending_finish = None
                self._reset_barrier_if_broken()
                stack.close()

            if errors:
                failed = next(iter(errors))
                raise RuntimeError(
                    f"Microbatch {failed} of {self.num_ubatches} failed"
                ) from errors[failed]
            return merge_ubatch_outputs([outputs[i] for i in range(self.num_ubatches)])

        self._pending_finish = finish
        return finish

    def abort_pending_run(self) -> None:
        """Release and wait for parked workers after a failed capture."""
        if self._pending_finish is None:
            return
        try:
            self._pending_finish()
        except Exception:
            logger.exception("Failed to join microbatch threads after an abort")
        finally:
            self._pending_finish = None

    def close(self) -> None:
        """Stop and join persistent microbatch worker threads."""
        self.abort_pending_run()
        _shutdown_workers(self._workers)

    shutdown = close


def maybe_build_ubatch_runner(
    vllm_config: VllmConfig,
    device: torch.device,
    model_state: ModelState,
    attn_groups: list[list[AttentionGroup]],
    kv_cache_config: KVCacheConfig,
    max_num_reqs: int,
) -> UBatchRunner | None:
    """Build the microbatch runner, or None when DBO is not in use.

    With more than one DP rank, the DP handshake agrees on each split. With one
    DP rank, only `all-reduce-overlap` splits, as a local decision.
    """
    parallel_config = vllm_config.parallel_config
    if not parallel_config.use_ubatching:
        return None
    if (
        parallel_config.data_parallel_size <= 1
        and parallel_config.dbo_schedule == "dispatch-combine-overlap"
    ):
        return None

    logger.info_once("Dual batch overlap is enabled.")
    return UBatchRunner(
        vllm_config, device, model_state, attn_groups, kv_cache_config, max_num_reqs
    )
