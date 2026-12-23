# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM120 single-kernel lossless BF16 PCIe-IPC ReduceScatter / AllReduce fused
with Kimi-K3.1 `H = 7168` AttnRes, RMSNorm, and MXFP8 / packed-MXFP8 emission.

Replaces separate `sp_reduce_scatter` / `tensor_model_parallel_all_reduce` +
2-pass Split-D AttnRes launches across all 186 residual sites per Decode step
on SM120 intra-node TP2/TP4/TP8 (`1 <= rows <= 256`, `0 <= num_blocks <= 8`)
with a single register-resident CUDA C++ kernel over a lossless BF16 wire.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, overload

import torch

import vllm.envs as envs
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import in_cudagraph_capture_or_warmup
from vllm.logger import init_logger
from vllm.models.common.ops.sequence_parallel import sp_reduce_scatter
from vllm.platforms import current_platform
from vllm.v1.worker.ubatching import dbo_enabled

if TYPE_CHECKING:
    from typing import Literal

    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )

logger = init_logger(__name__)

SM120_IPC_ATTN_RES_HIDDEN = 7168
SM120_IPC_ATTN_RES_MAX_ROWS = 256
SM120_IPC_ATTN_RES_MAX_BLOCKS = 8
SM120_IPC_ATTN_RES_MAX_CTAS = 64
SUPPORTED_TP_SIZES = (2, 4, 8)
_PACK_ALIGN_BYTES = 16

_WORKSPACES: dict[tuple[str, int], Any] = {}
_DISABLED_KEYS: set[tuple[str, int]] = set()


@dataclass(frozen=True, slots=True)
class DeferredCollectiveDelta:
    """Unreduced TP collective output (`[W * rows, 7168]` for SP ReduceScatter
    or `[rows, 7168]` for non-SP AllReduce) paired with an optional already-
    reduced `[rows, 7168]` local term (e.g. `KimiMoE` routed output) for
    single-kernel consumption by the next AttnRes site."""

    collective_input: torch.Tensor
    rows: int
    delta_local: torch.Tensor | None = None
    is_all_reduce: bool = False


def sm120_ipc_attn_res_enabled() -> bool:
    return bool(envs.VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE) and not bool(
        envs.VLLM_BATCH_INVARIANT
    )


def sp_pad_for_reduce_scatter(
    x: torch.Tensor, tp_size: int | None = None
) -> torch.Tensor:
    """Pad dim-0 of `[M, 7168]` up to a multiple of `tp_size` identically to
    `sp_reduce_scatter`."""
    assert x.ndim == 2
    if tp_size is None:
        tp_size = get_tensor_model_parallel_world_size()
    sp_pad = (-int(x.shape[0])) % int(tp_size)
    if sp_pad > 0:
        x = torch.nn.functional.pad(x, (0, 0, 0, sp_pad))
    return x.contiguous()


def materialize_deferred_collective_delta(
    delta: torch.Tensor | DeferredCollectiveDelta | None,
) -> torch.Tensor | None:
    """Execute the unfused BF16 collective (+ optional `delta_local` add) when
    a consumer declines fusion (e.g. DSpark `aux_hidden_state_layers` capture,
    PP stage boundary, or out-of-envelope shapes)."""
    if delta is None or isinstance(delta, torch.Tensor):
        return delta
    if delta.is_all_reduce:
        reduced = tensor_model_parallel_all_reduce(delta.collective_input.contiguous())
    else:
        reduced = sp_reduce_scatter(delta.collective_input.contiguous())
    if delta.delta_local is not None:
        reduced = reduced + delta.delta_local
    return reduced


def _workspace_key(tp_group: Any) -> tuple[str, int] | None:
    if tp_group is None:
        return None
    world_size = int(getattr(tp_group, "world_size", 1))
    if world_size not in SUPPORTED_TP_SIZES:
        return None
    comm = getattr(tp_group, "device_communicator", None)
    unique_name = (
        getattr(tp_group, "unique_name", "")
        or getattr(comm, "unique_name", "")
        or f"tp_{id(tp_group)}"
    )
    dev = getattr(comm, "device", None)
    if isinstance(dev, torch.device) and dev.index is not None:
        dev_idx = int(dev.index)
    elif torch.cuda.is_available():
        dev_idx = int(torch.accelerator.current_device_index())
    else:
        dev_idx = 0
    return (str(unique_name), dev_idx)


def warmup_sm120_pcie_ipc_attn_res(
    tp_group: Any,
    *,
    max_rows: int = SM120_IPC_ATTN_RES_MAX_ROWS,
) -> Any | None:
    """Eagerly compile and bind the SM120 PCIe-IPC fused AttnRes workspace
    outside CUDA Graph warmup/capture when `VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE=1`."""
    if not sm120_ipc_attn_res_enabled():
        return None
    if not (current_platform.is_cuda() and current_platform.is_device_capability(120)):
        return None
    key = _workspace_key(tp_group)
    if key is None or key in _DISABLED_KEYS:
        return None
    ws = _WORKSPACES.get(key)
    if ws is not None:
        return ws
    cpu_group = getattr(tp_group, "cpu_group", None)
    if cpu_group is None:
        return None
    try:
        from flashinfer.comm.pcie_ipc_attn_res import PcieIpcAttnResWorkspace

        ws = PcieIpcAttnResWorkspace(
            cpu_group,
            max_rows=int(max_rows),
            max_blocks=SM120_IPC_ATTN_RES_MAX_CTAS,
        )
        _WORKSPACES[key] = ws
        logger.info_once(
            "Initialized SM120 PCIe-IPC fused BF16 RS/AR + AttnRes workspace "
            "(group=%s, world_size=%d, max_rows=%d, ordered_4plus4=%s).",
            key[0],
            ws.world_size,
            ws.max_rows,
            ws.ordered_4plus4,
        )
        return ws
    except Exception as exc:  # noqa: BLE001
        _DISABLED_KEYS.add(key)
        logger.warning_once(
            "Disabling SM120 PCIe-IPC fused AttnRes on group %s: %s",
            key[0],
            exc,
        )
        return None


def get_sm120_pcie_ipc_attn_res_workspace(tp_group: Any | None = None) -> Any | None:
    """Return the active SM120 PCIe-IPC fused AttnRes workspace, or `None`.

    Once warmed before CUDA Graph capture, lookup is 100% deterministic across
    eager, CUDA Graph warmup, capture, and replay (zero stream-capture checks).
    If called cold without prior warmup, lazy creation is gated by
    `in_cudagraph_capture_or_warmup()` so warmup and capture never diverge.
    """
    if not sm120_ipc_attn_res_enabled():
        return None
    if not (current_platform.is_cuda() and current_platform.is_device_capability(120)):
        return None
    if dbo_enabled("all-reduce-overlap") or torch.compiler.is_compiling():
        return None
    group = get_tp_group() if tp_group is None else tp_group
    key = _workspace_key(group)
    if key is None or key in _DISABLED_KEYS:
        return None
    ws = _WORKSPACES.get(key)
    if ws is not None:
        return ws
    if in_cudagraph_capture_or_warmup():
        return None
    return warmup_sm120_pcie_ipc_attn_res(group)


@contextmanager
def sm120_pcie_ipc_attn_res_capture(
    unique_name: str, device: torch.device | int | None = None
):
    """Rebind cached SM120 PCIe-IPC fused AttnRes workspaces around CUDA Graph
    capture streams (`CudaCommunicator.flashinfer_pcie_ipc_capture`)."""
    workspaces = [
        ws
        for (group_name, _dev_idx), ws in _WORKSPACES.items()
        if ws is not None and (not unique_name or group_name == unique_name)
    ]
    if not workspaces:
        yield
        return
    dev = torch.device(device) if device is not None else workspaces[0].device
    torch.accelerator.synchronize(dev)
    for ws in workspaces:
        ws.rebind_stream()
    try:
        yield
    finally:
        torch.accelerator.synchronize(dev)
        for ws in workspaces:
            ws.rebind_stream()


def close_sm120_pcie_ipc_attn_res_workspaces(group_name: str | None = None) -> None:
    """Destroy and evict cached SM120 PCIe-IPC fused AttnRes workspaces."""
    matching_keys = [
        key for key in list(_WORKSPACES) if group_name in (None, "", key[0])
    ]
    for key in matching_keys:
        ws = _WORKSPACES.pop(key, None)
        if ws is not None:
            ws.destroy()
    for key in [
        key for key in list(_DISABLED_KEYS) if group_name in (None, "", key[0])
    ]:
        _DISABLED_KEYS.discard(key)


def _is_aligned_row_bf16(t: torch.Tensor, rows: int) -> bool:
    return (
        t.is_cuda
        and t.dtype == torch.bfloat16
        and t.ndim == 2
        and int(t.shape[0]) == rows
        and int(t.shape[1]) == SM120_IPC_ATTN_RES_HIDDEN
        and int(t.stride(1)) == 1
        and int(t.stride(0)) % 8 == 0
        and (int(t.data_ptr()) % _PACK_ALIGN_BYTES == 0)
    )


def can_defer_collective_to_attn_res(
    collective_input: torch.Tensor,
    rows: int,
    *,
    is_all_reduce: bool,
    tp_group: Any | None = None,
) -> bool:
    """Deterministic CUDA-Graph-safe check before deferring an `o_proj`
    `sp_reduce_scatter` or `all_reduce` into `DeferredCollectiveDelta`."""
    if not (0 < rows <= SM120_IPC_ATTN_RES_MAX_ROWS):
        return False
    if not (
        collective_input.is_cuda
        and collective_input.dtype == torch.bfloat16
        and collective_input.ndim == 2
        and int(collective_input.shape[1]) == SM120_IPC_ATTN_RES_HIDDEN
    ):
        return False
    ws = get_sm120_pcie_ipc_attn_res_workspace(tp_group)
    if ws is None or not ws.supports_rows(rows):
        return False
    in_rows = int(collective_input.shape[0])
    if is_all_reduce:
        return in_rows == rows
    world_size = int(ws.world_size)
    return in_rows > 0 and ((in_rows + world_size - 1) // world_size) == rows


def can_defer_o_proj_all_reduce(
    self_attn: Any, probe_rows_tensor: torch.Tensor
) -> bool:
    """Whether non-SP `self_attn.o_proj` can defer its internal AllReduce."""
    o_proj = getattr(self_attn, "o_proj", None)
    if (
        o_proj is None
        or not bool(getattr(o_proj, "reduce_results", False))
        or int(getattr(o_proj, "tp_size", 1)) not in SUPPORTED_TP_SIZES
        or getattr(self_attn, "gemm_rs_ar", None) is not None
    ):
        return False
    return can_defer_collective_to_attn_res(
        probe_rows_tensor,
        int(probe_rows_tensor.shape[0]),
        is_all_reduce=True,
    )


def can_defer_mlp_output_collective(
    mlp: Any,
    rows: int,
    *,
    use_sequence_parallel: bool,
) -> bool:
    """Whether dense `KimiMLP` can defer its output `sp_reduce_scatter` /
    `all_reduce` into the following AttnRes site."""
    if not (0 < rows <= SM120_IPC_ATTN_RES_MAX_ROWS):
        return False
    if getattr(mlp, "gemm_rs_ar", None) is not None:
        return False
    if use_sequence_parallel:
        if not bool(getattr(mlp, "shard_sequence_parallel", False)):
            return False
    else:
        down_proj = getattr(mlp, "down_proj", None)
        if (
            bool(getattr(mlp, "shard_sequence_parallel", False))
            or not bool(getattr(down_proj, "reduce_results", False))
            or int(getattr(down_proj, "tp_size", 1)) not in SUPPORTED_TP_SIZES
        ):
            return False
    ws = get_sm120_pcie_ipc_attn_res_workspace()
    return ws is not None and ws.supports_rows(rows)


def can_defer_moe_output_collective(moe: Any, rows: int) -> bool:
    """Whether `KimiMoE` can defer its `shared_experts` `sp_reduce_scatter` (or
    non-SP TP `all_reduce`) and pair it with `routed` local shard for fused
    single-kernel consumption at the next AttnRes site."""
    if not (0 < rows <= SM120_IPC_ATTN_RES_MAX_ROWS):
        return False
    if bool(getattr(moe, "use_mega_moe", False)):
        return False
    shared_experts = getattr(moe, "shared_experts", None)
    experts = getattr(moe, "experts", None)
    if (
        shared_experts is None
        or experts is None
        or getattr(shared_experts, "gemm_rs_ar", None) is not None
    ):
        return False
    moe_cfg = getattr(experts, "moe_config", None)
    if bool(getattr(moe_cfg, "skip_final_all_reduce", False)):
        return False
    if bool(getattr(moe, "use_sequence_parallel", False)):
        if not bool(getattr(shared_experts, "shard_sequence_parallel", False)):
            return False
    elif int(getattr(moe, "tp_size", 1)) not in SUPPORTED_TP_SIZES:
        return False
    ws = get_sm120_pcie_ipc_attn_res_workspace()
    return ws is not None and ws.supports_rows(rows)


def _prepare_fused_launch_inputs(
    prefix_sum: torch.Tensor,
    deferred: DeferredCollectiveDelta,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor | None,
    num_blocks: int,
    block_write_idx: int,
) -> tuple[Any, torch.Tensor] | None:
    rows = int(prefix_sum.shape[0])
    if (
        rows <= 0
        or rows != int(deferred.rows)
        or rows > SM120_IPC_ATTN_RES_MAX_ROWS
        or not _is_aligned_row_bf16(prefix_sum, rows)
    ):
        return None
    if deferred.delta_local is not None and not _is_aligned_row_bf16(
        deferred.delta_local, rows
    ):
        return None
    if not (
        blocks.is_cuda
        and blocks.dtype == torch.bfloat16
        and blocks.ndim == 3
        and int(blocks.shape[2]) == SM120_IPC_ATTN_RES_HIDDEN
        and int(blocks.stride(2)) == 1
        and int(blocks.stride(1)) % 8 == 0
        and int(blocks.stride(0)) % 8 == 0
        and (int(blocks.data_ptr()) % _PACK_ALIGN_BYTES == 0)
        and 0 <= num_blocks <= SM120_IPC_ATTN_RES_MAX_BLOCKS
        and num_blocks <= int(blocks.shape[1])
        and not (0 <= block_write_idx < num_blocks)
        and (block_write_idx == -1 or 0 <= block_write_idx < int(blocks.shape[1]))
        and ((num_blocks == 0 and block_write_idx < 0) or int(blocks.shape[0]) >= rows)
    ):
        return None
    for w in (norm_weight, qk_weight, output_norm_weight):
        if w is not None and not (
            w.is_cuda
            and w.dtype == torch.bfloat16
            and w.is_contiguous()
            and int(w.numel()) == SM120_IPC_ATTN_RES_HIDDEN
            and (int(w.data_ptr()) % _PACK_ALIGN_BYTES == 0)
        ):
            return None
    ws = get_sm120_pcie_ipc_attn_res_workspace()
    if ws is None or not ws.supports_rows(rows):
        return None
    coll_in = deferred.collective_input
    if not coll_in.is_contiguous():
        coll_in = coll_in.contiguous()
    expected_in_rows = rows if deferred.is_all_reduce else rows * int(ws.world_size)
    if (
        not coll_in.is_cuda
        or coll_in.dtype != torch.bfloat16
        or coll_in.ndim != 2
        or int(coll_in.shape[0]) != expected_in_rows
        or int(coll_in.shape[1]) != SM120_IPC_ATTN_RES_HIDDEN
        or (int(coll_in.data_ptr()) % _PACK_ALIGN_BYTES != 0)
    ):
        return None
    return ws, coll_in


def fused_collective_attn_res(
    prefix_sum: torch.Tensor,
    deferred: DeferredCollectiveDelta,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor | None,
    num_blocks: int,
    block_write_idx: int,
    eps: float = 1e-6,
    output_norm_eps: float = 1e-6,
    *,
    replace_prefix: bool = False,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run single-kernel fused BF16 ReduceScatter/AllReduce + AttnRes and return
    `(bf16_output, updated_prefix_sum)`."""
    prepared = _prepare_fused_launch_inputs(
        prefix_sum,
        deferred,
        blocks,
        norm_weight,
        qk_weight,
        output_norm_weight,
        num_blocks,
        block_write_idx,
    )
    if prepared is None:
        from vllm.models.kimi_k3.nvidia.ops.attn_res import attn_res

        materialized = materialize_deferred_collective_delta(deferred)
        assert materialized is not None
        new_prefix = materialized if replace_prefix else prefix_sum
        delta_arg = None if replace_prefix else materialized
        bf16_out = attn_res(
            new_prefix,
            delta_arg,
            blocks,
            norm_weight,
            qk_weight,
            output_norm_weight,
            num_blocks=num_blocks,
            block_write_idx=block_write_idx,
            eps=eps,
            output_norm_eps=output_norm_eps,
            out=out,
        )
        return bf16_out, new_prefix

    from flashinfer.comm.pcie_ipc_attn_res import (
        PcieIpcAttnResCollectiveKind,
        PcieIpcAttnResQuantMode,
    )

    ws, coll_in = prepared
    output = prefix_sum.new_empty(prefix_sum.shape) if out is None else out
    prefix_in = None if replace_prefix else prefix_sum
    new_prefix = torch.empty_like(prefix_sum) if replace_prefix else prefix_sum
    kind = (
        PcieIpcAttnResCollectiveKind.ALL_REDUCE
        if deferred.is_all_reduce
        else PcieIpcAttnResCollectiveKind.REDUCE_SCATTER
    )
    ws.launch(
        collective_kind=kind,
        collective_input=coll_in,
        prefix_in=prefix_in,
        prefix_out=new_prefix,
        delta_local=deferred.delta_local,
        blocks=blocks,
        norm_weight=norm_weight,
        qk_weight=qk_weight,
        output_norm_weight=output_norm_weight,
        bf16_out=output,
        num_blocks=num_blocks,
        block_write_idx=block_write_idx,
        eps=eps,
        output_norm_eps=output_norm_eps,
        quant_mode=PcieIpcAttnResQuantMode.NONE,
    )
    return output, new_prefix


@overload
def fused_collective_attn_res_with_mxfp8(
    prefix_sum: torch.Tensor,
    deferred: DeferredCollectiveDelta,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor | None,
    num_blocks: int,
    block_write_idx: int,
    eps: float = ...,
    output_norm_eps: float = ...,
    *,
    replace_prefix: bool = ...,
    emit_humming_scales: Literal[False] = ...,
) -> tuple[torch.Tensor, QuantizedActivation, torch.Tensor]: ...


@overload
def fused_collective_attn_res_with_mxfp8(
    prefix_sum: torch.Tensor,
    deferred: DeferredCollectiveDelta,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor | None,
    num_blocks: int,
    block_write_idx: int,
    eps: float = ...,
    output_norm_eps: float = ...,
    *,
    replace_prefix: bool = ...,
    emit_humming_scales: Literal[True],
) -> tuple[
    torch.Tensor,
    QuantizedActivation,
    QuantizedActivation | None,
    torch.Tensor,
]: ...


def fused_collective_attn_res_with_mxfp8(
    prefix_sum: torch.Tensor,
    deferred: DeferredCollectiveDelta,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor | None,
    num_blocks: int,
    block_write_idx: int,
    eps: float = 1e-6,
    output_norm_eps: float = 1e-6,
    *,
    replace_prefix: bool = False,
    emit_humming_scales: bool = False,
):
    """Run single-kernel fused BF16 ReduceScatter/AllReduce + AttnRes +
    `F8_128x4` swizzled MXFP8 (and optional Humming `[rows, 56]` `int32` scales)."""
    prepared = _prepare_fused_launch_inputs(
        prefix_sum,
        deferred,
        blocks,
        norm_weight,
        qk_weight,
        output_norm_weight,
        num_blocks,
        block_write_idx,
    )
    if prepared is None:
        from vllm.models.kimi_k3.nvidia.ops.attn_res import attn_res_with_mxfp8

        materialized = materialize_deferred_collective_delta(deferred)
        assert materialized is not None
        new_prefix = materialized if replace_prefix else prefix_sum
        delta_arg = None if replace_prefix else materialized
        if emit_humming_scales:
            out_bf16, qa, hum_qa = attn_res_with_mxfp8(
                new_prefix,
                delta_arg,
                blocks,
                norm_weight,
                qk_weight,
                output_norm_weight,
                num_blocks=num_blocks,
                block_write_idx=block_write_idx,
                eps=eps,
                output_norm_eps=output_norm_eps,
                emit_humming_scales=True,
            )
            return out_bf16, qa, hum_qa, new_prefix
        out_bf16, qa = attn_res_with_mxfp8(
            new_prefix,
            delta_arg,
            blocks,
            norm_weight,
            qk_weight,
            output_norm_weight,
            num_blocks=num_blocks,
            block_write_idx=block_write_idx,
            eps=eps,
            output_norm_eps=output_norm_eps,
        )
        return out_bf16, qa, new_prefix

    from flashinfer.comm.pcie_ipc_attn_res import (
        PcieIpcAttnResCollectiveKind,
        PcieIpcAttnResQuantMode,
    )

    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
        MXFP8_VALUE_DTYPE,
        _resolve_m16_pad,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    ws, coll_in = prepared
    num_tokens, hidden_size = int(prefix_sum.shape[0]), int(prefix_sum.shape[1])
    output = prefix_sum.new_empty(prefix_sum.shape)
    prefix_in = None if replace_prefix else prefix_sum
    new_prefix = torch.empty_like(prefix_sum) if replace_prefix else prefix_sum

    m_pad = _resolve_m16_pad(num_tokens)
    m_tiles = (m_pad + 127) // 128 if m_pad > 0 else 0
    k_tiles = hidden_size // 128
    codes_full = torch.empty(
        (m_pad, hidden_size),
        dtype=MXFP8_VALUE_DTYPE,
        device=prefix_sum.device,
    )
    scales_u8 = torch.empty(
        (m_tiles * k_tiles * 512,),
        dtype=torch.uint8,
        device=prefix_sum.device,
    )
    linear_scales_i32 = (
        torch.empty(
            (num_tokens, k_tiles),
            dtype=torch.int32,
            device=prefix_sum.device,
        )
        if emit_humming_scales
        else None
    )
    kind = (
        PcieIpcAttnResCollectiveKind.ALL_REDUCE
        if deferred.is_all_reduce
        else PcieIpcAttnResCollectiveKind.REDUCE_SCATTER
    )
    qmode = (
        PcieIpcAttnResQuantMode.DUAL_MXFP8
        if emit_humming_scales
        else PcieIpcAttnResQuantMode.SWIZZLED_MXFP8
    )
    ws.launch(
        collective_kind=kind,
        collective_input=coll_in,
        prefix_in=prefix_in,
        prefix_out=new_prefix,
        delta_local=deferred.delta_local,
        blocks=blocks,
        norm_weight=norm_weight,
        qk_weight=qk_weight,
        output_norm_weight=output_norm_weight,
        bf16_out=output,
        num_blocks=num_blocks,
        block_write_idx=block_write_idx,
        eps=eps,
        output_norm_eps=output_norm_eps,
        quant_mode=qmode,
        m_pad=m_pad,
        mxfp8_codes=codes_full,
        mxfp8_scales_swizzled=scales_u8,
        mxfp8_scales_linear=linear_scales_i32,
    )

    if m_pad > num_tokens:
        from vllm.model_executor.kernels.linear.mxfp8.b12x import (
            _attach_m16_padded_2d,
        )

        codes = codes_full[:num_tokens]
        _attach_m16_padded_2d(codes, codes_full, scales_clean=True)
    else:
        codes = codes_full

    quant_act = QuantizedActivation(
        data=codes,
        scale=scales_u8,
        orig_dtype=output.dtype,
        orig_shape=torch.Size((num_tokens, hidden_size)),
        quant_key=kMxfp8Dynamic,
    )
    if emit_humming_scales:
        assert linear_scales_i32 is not None
        humming_quant_act = QuantizedActivation(
            data=codes,
            scale=linear_scales_i32,
            orig_dtype=output.dtype,
            orig_shape=torch.Size((num_tokens, hidden_size)),
            quant_key=kMxfp8Dynamic,
        )
        return output, quant_act, humming_quant_act, new_prefix
    return output, quant_act, new_prefix


def fused_collective_attn_res_packed_mxfp8(
    prefix_sum: torch.Tensor,
    deferred: DeferredCollectiveDelta,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor | None,
    num_blocks: int,
    block_write_idx: int,
    eps: float = 1e-6,
    output_norm_eps: float = 1e-6,
    *,
    extra_bf16_cols: int = 0,
    emit_bf16_out: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run single-kernel fused BF16 ReduceScatter/AllReduce + AttnRes + packed
    `int32` MXFP8 wire emission (`[rows, packed_i32_cols]`) for `SP_AG_MXFP8`."""
    prepared = _prepare_fused_launch_inputs(
        prefix_sum,
        deferred,
        blocks,
        norm_weight,
        qk_weight,
        output_norm_weight,
        num_blocks,
        block_write_idx,
    )
    if prepared is None:
        from vllm.models.kimi_k3.nvidia.ops.attn_res import attn_res_packed_mxfp8

        materialized = materialize_deferred_collective_delta(deferred)
        return attn_res_packed_mxfp8(
            prefix_sum,
            materialized,
            blocks,
            norm_weight,
            qk_weight,
            output_norm_weight,
            num_blocks=num_blocks,
            block_write_idx=block_write_idx,
            eps=eps,
            output_norm_eps=output_norm_eps,
            extra_bf16_cols=extra_bf16_cols,
            emit_bf16_out=emit_bf16_out,
        )

    from flashinfer.comm.pcie_ipc_attn_res import (
        PcieIpcAttnResCollectiveKind,
        PcieIpcAttnResQuantMode,
    )

    from vllm.models.kimi_k3.nvidia.ops.sp_ag_mxfp8 import packed_mxfp8_row_bytes

    ws, coll_in = prepared
    num_tokens, hidden_size = int(prefix_sum.shape[0]), int(prefix_sum.shape[1])
    row_bytes = packed_mxfp8_row_bytes(hidden_size, extra_bf16_cols)
    packed_i32 = torch.empty(
        (num_tokens, row_bytes // 4), dtype=torch.int32, device=prefix_sum.device
    )
    bf16_out = prefix_sum.new_empty(prefix_sum.shape) if emit_bf16_out else None
    kind = (
        PcieIpcAttnResCollectiveKind.ALL_REDUCE
        if deferred.is_all_reduce
        else PcieIpcAttnResCollectiveKind.REDUCE_SCATTER
    )
    ws.launch(
        collective_kind=kind,
        collective_input=coll_in,
        prefix_in=prefix_sum,
        prefix_out=prefix_sum,
        delta_local=deferred.delta_local,
        blocks=blocks,
        norm_weight=norm_weight,
        qk_weight=qk_weight,
        output_norm_weight=output_norm_weight,
        bf16_out=bf16_out,
        num_blocks=num_blocks,
        block_write_idx=block_write_idx,
        eps=eps,
        output_norm_eps=output_norm_eps,
        quant_mode=PcieIpcAttnResQuantMode.PACKED_MXFP8,
        mxfp8_codes=packed_i32,
    )
    return packed_i32, bf16_out
