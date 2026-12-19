# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eager flat-ring PCIe DMA ring-hop CE<->SM overlap for Kimi-K3.1 SP attention.

Pipelines:
1. KDA layers (69/93):
   - ``AG || (in_proj_qkvgfab + f_b_proj)`` with optional direct
     ``FP4 -> F8_128x4 swizzled MXFP8`` transcode (zero intermediate BF16 HBM
     round-trip).
   - ``(rms_norm_gated_mxfp8_swizzled + o_proj) || RS`` using a 3-slot cyclic
     buffer instead of materializing all ``tp_size`` shards at once.
2. DSA layers (24/93, wrapper path):
   - ``AG || (wkv_index + quantize_mxfp8 + fused_qkv_a_proj + g_proj)`` while
     each decoded BF16 rank chunk is still L2-resident.
   - ``(gate_sigmoid_mul_mxfp8_swizzled + o_proj) || RS``.
3. Sequence-parallel ``embed_tokens``:
   - Replaces ``VocabParallelEmbedding`` all-reduce + ``sp_shard`` with
     ``forward_unreduced`` + lossless BF16 ``reduce_scatter`` (halving wire
     traffic with 0-ULP bit-exact embeddings).
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch

from vllm import envs
from vllm.distributed import (
    get_tp_group,
    tensor_model_parallel_reduce_scatter,
)
from vllm.distributed.device_communicators.pcie_transport import (
    TransportContext,
    dma_ring_wins,
)
from vllm.forward_context import in_cudagraph_capture_or_warmup
from vllm.model_executor.kernels.linear.decode_gemv import SM12X_DECODE_GEMV
from vllm.model_executor.kernels.linear.mxfp8.b12x import (
    _CUBLAS_MXFP8_MIN_M,
    _attach_m16_padded_out,
    apply_cublas_mxfp8_packed_linear_out,
    run_b12x_mxfp8_prequantized_out,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
    gate_sigmoid_mul_mxfp8_swizzled,
    quantize_mxfp8_rows_swizzled_activation,
    quantize_mxfp8_rows_swizzled_with_linear,
    rms_norm_gated_mxfp8_swizzled,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.model_executor.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)
from vllm.models.common.ops.sequence_parallel import sp_reduce_scatter
from vllm.v1.worker.ubatching import dbo_enabled

if TYPE_CHECKING:
    from vllm.distributed.device_communicators.pcie_dma_ring import PcieDmaRing

_MIN_STREAMED_SHARD_ROWS = 1024
_EMBED_LOSSLESS_RS_MIN_ROWS_PER_RANK = 128
_DSA_L2_STRIPE_MAX_ROWS = 4096
_MXFP8_VALUE_DTYPE = torch.float8_e4m3fn
_WS_ALIGN = 256
_RING_HOP_TAIL_KEY = "kimi_k3_ring_hop_proj_tail"
_RING_HOP_ACTIVE_DEVICES: set[int] = set()


def _round_up_align(nbytes: int) -> int:
    return ((nbytes + _WS_ALIGN - 1) // _WS_ALIGN) * _WS_ALIGN


def _specs_total_bytes(specs: Sequence[tuple[tuple[int, ...], torch.dtype]]) -> int:
    return sum(
        _round_up_align(math.prod(shape) * dtype.itemsize) for shape, dtype in specs
    )


def _streamed_rs_num_slots(ring: Any) -> int:
    """Cyclic slot count for `reduce_scatter_ring_streamed` `slot_bufs`.

    Unidirectional ring pipelines 3 slots; bidirectional 4+3 ring needs 4 slots
    to keep both opposing arms overlapped without stalling chunk production.
    """
    rt = getattr(ring, "runtime", None)
    bidir = getattr(rt, "bidir_ring_enabled", None)
    if bidir is None:
        bidir = getattr(rt, "_bidir_ring_enabled", None)
    if bidir is None:
        bidir = os.getenv("B12X_PCIE_DMA_BIDIR_RING", "0").strip().lower() not in (
            "",
            "0",
            "false",
            "no",
            "off",
            "auto",
        )
    return min(4 if bidir else 3, ring.world_size)


def _get_workspace_manager(device: torch.device) -> Any | None:
    """Return the active `WorkspaceManager` for `device`, or `None` when
    uninitialized/unavailable (e.g. standalone unit tests or CPU mocks)."""
    try:
        from vllm.v1.worker.workspace import (
            current_workspace_manager,
            is_workspace_manager_initialized,
        )
    except Exception:
        return None
    if not is_workspace_manager_initialized():
        return None
    ws = current_workspace_manager()
    if getattr(ws, "_device", None) != device:
        return None
    return ws


def _workspace_current_bytes(ws: Any) -> int:
    ws_id = ws._get_workspace_id()
    return int(ws._workspace_size_bytes(ws._current_workspaces[ws_id]))


def _alloc_tail_slab(
    device: torch.device,
    specs: Sequence[tuple[tuple[int, ...], torch.dtype]],
    *,
    min_head_bytes: int,
    allow_ws: bool,
) -> tuple[list[torch.Tensor], int]:
    """Slice layer-spanning projection buffers from the tail of `WorkspaceManager`
    while guaranteeing `min_head_bytes` of disjoint head space `[0, head)` so
    subsequent `get_simultaneous(...)` calls (AG comm scratch, FlashKDA/conv1d,
    RS `slot_bufs`) can never reallocate or alias the tail views.

    Falls back to standalone `torch.empty` allocations whenever the workspace is
    unavailable or locked below `min_head_bytes + tail_bytes`.
    """
    tail_bytes = _specs_total_bytes(specs)
    if allow_ws and tail_bytes > 0:
        ws = _get_workspace_manager(device)
        if ws is not None:
            needed_total = _round_up_align(min_head_bytes) + tail_bytes
            cur_bytes = _workspace_current_bytes(ws)
            if cur_bytes < needed_total and not ws.is_locked():
                ws._ensure_workspace_size(needed_total)
                cur_bytes = _workspace_current_bytes(ws)
            if cur_bytes >= needed_total:
                raw, _ = ws.get_retained(_RING_HOP_TAIL_KEY, (tail_bytes,), torch.uint8)
                views: list[torch.Tensor] = []
                offset = 0
                for shape, dtype in specs:
                    nbytes = math.prod(shape) * dtype.itemsize
                    views.append(
                        raw[offset : offset + nbytes].view(dtype).reshape(shape)
                    )
                    offset += _round_up_align(nbytes)
                return views, tail_bytes
    return [torch.empty(shape, dtype=dtype, device=device) for shape, dtype in specs], 0


def _alloc_head_simultaneous(
    device: torch.device,
    specs: Sequence[tuple[tuple[int, ...], torch.dtype]],
    *,
    tail_reserved_bytes: int,
    allow_ws: bool,
) -> list[torch.Tensor]:
    """Borrow transient leaf comm scratch (non-cyclic 2D AG staging / RS `slot_bufs`)
    from the head of `WorkspaceManager` without ever growing while a tail slab
    is live or tripping a locked-workspace assertion."""
    head_bytes = _specs_total_bytes(specs)
    if allow_ws and head_bytes > 0:
        ws = _get_workspace_manager(device)
        if ws is not None:
            cur_bytes = _workspace_current_bytes(ws)
            if tail_reserved_bytes > 0:
                fits = cur_bytes >= head_bytes + tail_reserved_bytes
            else:
                fits = (not ws.is_locked()) or (cur_bytes >= head_bytes)
            if fits:
                return ws.get_simultaneous(*specs)
    return [torch.empty(shape, dtype=dtype, device=device) for shape, dtype in specs]


def _dsa_mla_uses_workspace(mla: Any) -> bool:
    """Return True if the MLA backend inside `mla(...)` may call
    `WorkspaceManager.get_simultaneous(...)`.

    SM120 `FlashInferMLASparseSM120Impl` uses its own `_fi_sparse_workspace` and
    never touches `WorkspaceManager`, so DSA projection buffers can safely live
    in the `WorkspaceManager` tail slab. Any other backend conservatively keeps
    standalone projection allocations.
    """
    impl = getattr(getattr(mla, "mla_attn", None), "impl", None)
    return type(impl).__name__ != "FlashInferMLASparseSM120Impl" or bool(
        getattr(impl, "supports_dense_mha_prefill", False)
    )


def _get_tp_comm_and_ring() -> tuple[Any | None, PcieDmaRing | None]:
    if dbo_enabled():
        return None, None
    comm = get_tp_group().device_communicator
    if comm is None:
        return None, None
    ring = getattr(comm, "pcie_dma_ring", None)
    if ring is None or getattr(ring, "disabled", True):
        return comm, None
    return comm, ring


def _router_allows_dma(
    comm: Any | None,
    ring: PcieDmaRing,
    full_bytes: int,
    op: str,
) -> bool:
    """Respect the calibrated `PcieCollectiveRouter` curve using only
    collective-identical size/curve metadata (never rank-local pointers)."""
    if comm is None:
        return True
    router = getattr(comm, "pcie", None)
    if router is None:
        return True
    curves = getattr(ring, "curves", None)
    curve = curves.get(op) if isinstance(curves, dict) else None
    if curve is None:
        return True
    return bool(
        dma_ring_wins(
            full_bytes,
            ring.sharded_min_bytes,
            curve,
            TransportContext.SM_FREE,
        )
    )


def _ensure_dma_aligned(x: torch.Tensor) -> torch.Tensor:
    if not x.is_contiguous():
        x = x.contiguous()
    if (x.data_ptr() % 16) != 0:
        x = x.clone()
    return x


def _ring_hop_m16_zerocopy_enabled() -> bool:
    return bool(getattr(envs, "VLLM_KIMI_K3_RING_HOP_M16_ZEROCOPY", False))


def _embed_streamed_rs_enabled() -> bool:
    return bool(getattr(envs, "VLLM_KIMI_K3_EMBED_STREAMED_RS", False))


def _maybe_attach_slot_m16_out(slot_buf: torch.Tensor, token_rows: int) -> torch.Tensor:
    """Return ``slot_buf[:token_rows]``, attaching an M16-padded output backing
    view when ``token_rows`` is unaligned and fits within ``slot_buf``."""
    out_view = slot_buf[:token_rows]
    if token_rows > 0 and (token_rows % 16) != 0:
        m_pad = (token_rows + 15) & ~15
        if m_pad <= int(slot_buf.shape[0]):
            _attach_m16_padded_out(out_view, slot_buf[:m_pad])
    return out_view


def _linear_prequant_or_copy(
    linear: torch.nn.Module,
    x: QuantizedActivation,
    out: torch.Tensor,
) -> None:
    if not run_b12x_mxfp8_prequantized_out(linear, x, out):
        out.copy_(linear(x)[0])


def _linear_bf16_or_copy(
    linear: torch.nn.Module,
    x: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Write BF16 MXFP8 linear directly into ``out`` without triggering a
    2-GEMM unaligned-M tail split."""
    m = int(x.shape[0])
    can_single_gemm = (m % 16) == 0 or getattr(out, "_m16_padded_out", None) is not None
    if (
        can_single_gemm
        and getattr(linear, "bias", None) is None
        and not getattr(linear, "reduce_results", False)
        and not getattr(linear, "gather_output", False)
        and apply_cublas_mxfp8_packed_linear_out(linear, x, out)
    ):
        return
    out.copy_(linear(x)[0])


def _rs_chunk_token_rows(
    chunk_idx: int, shard_rows: int, num_tokens: int
) -> tuple[int, int]:
    """Token rows ``[r0, r1)`` of reduce-scatter chunk ``chunk_idx``.

    ``sp_shard`` pads a batch to a multiple of the TP size, so the last chunk
    ends in up to ``world_size - 1`` padding rows that the attention core does
    not produce.
    """
    r0 = chunk_idx * shard_rows
    return r0, min(r0 + shard_rows, num_tokens)


def _zero_sp_padding_rows(slot_buf: torch.Tensor, token_rows: int) -> None:
    """Zero the padding rows of a reduce-scatter slot, as ``sp_reduce_scatter``
    pads its input with zeros."""
    if token_rows < slot_buf.shape[0]:
        slot_buf[token_rows:].zero_()


def _stream_kda_ag_proj(
    attn: Any,
    hidden_states: torch.Tensor,
    ring: PcieDmaRing,
    shard_rows: int,
    gathered_rows: int,
    *,
    use_mxfp8_direct: bool,
    projected_qkvgfab: torch.Tensor,
    g1_flat: torch.Tensor,
    tail_reserved_bytes: int,
    allow_ws: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = hidden_states.device
    dtype = hidden_states.dtype
    f_a_start = 4 * attn.local_projection_size
    f_a_end = f_a_start + attn.head_dim

    fb_layer = attn.f_b_proj
    fb_w_t: torch.Tensor | None = None
    if (
        isinstance(getattr(fb_layer, "quant_method", None), UnquantizedLinearMethod)
        and getattr(fb_layer, "bias", None) is None
        and not getattr(fb_layer, "gather_output", False)
        and getattr(fb_layer, "weight", None) is not None
        and fb_layer.weight.dtype == dtype
    ):
        fb_w_t = fb_layer.weight.t()

    if use_mxfp8_direct:
        scale_bytes_per_shard = (shard_rows // 128) * (attn.hidden_size // 128) * 512
        ag_specs = (
            ((gathered_rows, attn.hidden_size), _MXFP8_VALUE_DTYPE),
            ((ring.world_size, scale_bytes_per_shard), torch.uint8),
        )
        mxfp8_codes, mxfp8_scales = _alloc_head_simultaneous(
            device,
            ag_specs,
            tail_reserved_bytes=tail_reserved_bytes,
            allow_ws=allow_ws,
        )

        def _on_kda_mxfp8_chunk(
            owner: int, codes_chunk: torch.Tensor, scales_chunk: torch.Tensor
        ) -> None:
            r0 = owner * shard_rows
            r1 = r0 + shard_rows
            q_act = QuantizedActivation(
                data=codes_chunk,
                scale=scales_chunk,
                orig_dtype=dtype,
                orig_shape=torch.Size((shard_rows, attn.hidden_size)),
                quant_key=kMxfp8Dynamic,
            )
            out_slice = projected_qkvgfab[r0:r1]
            _linear_prequant_or_copy(attn.in_proj_qkvgfab, q_act, out_slice)
            f_a_slice = out_slice[:, f_a_start:f_a_end]
            if fb_w_t is not None:
                torch.mm(f_a_slice, fb_w_t, out=g1_flat[r0:r1])
            else:
                g1_flat[r0:r1].copy_(fb_layer(f_a_slice)[0])

        ring.all_gather_ring_streamed(
            hidden_states,
            on_chunk_ready=_on_kda_mxfp8_chunk,
            mxfp8_codes=mxfp8_codes,
            mxfp8_scales=mxfp8_scales,
        )
    else:
        (ag_buf,) = _alloc_head_simultaneous(
            device,
            (((gathered_rows, attn.hidden_size), dtype),),
            tail_reserved_bytes=tail_reserved_bytes,
            allow_ws=allow_ws,
        )

        use_m16_zerocopy = _ring_hop_m16_zerocopy_enabled()

        def _on_kda_bf16_chunk(owner: int, x_chunk: torch.Tensor) -> None:
            r0 = owner * shard_rows
            r1 = r0 + shard_rows
            out_slice = projected_qkvgfab[r0:r1]
            if use_m16_zerocopy:
                _linear_bf16_or_copy(attn.in_proj_qkvgfab, x_chunk, out_slice)
            else:
                out_slice.copy_(attn.in_proj_qkvgfab(x_chunk)[0])
            f_a_slice = out_slice[:, f_a_start:f_a_end]
            if fb_w_t is not None:
                torch.mm(f_a_slice, fb_w_t, out=g1_flat[r0:r1])
            else:
                g1_flat[r0:r1].copy_(fb_layer(f_a_slice)[0])

        ring.all_gather_ring_streamed(
            hidden_states,
            on_chunk_ready=_on_kda_bf16_chunk,
            out=ag_buf,
        )
    return projected_qkvgfab, g1_flat


def _run_kda_ring_hop(
    attn: Any,
    hidden_states: torch.Tensor,
    comm: Any | None,
    ring: PcieDmaRing,
    shard_rows: int,
    num_tokens: int,
    *,
    allow_ws: bool = True,
) -> torch.Tensor | None:
    if getattr(attn, "gemm_rs_ar", None) is not None:
        return None
    if getattr(attn.o_proj, "reduce_results", True):
        return None
    gathered_rows = shard_rows * ring.world_size

    use_mxfp8_direct = bool(
        getattr(attn, "_can_fuse_in_proj_mxfp8", False)
        and envs.VLLM_PREFILL_QUANT_FUSION
        and ring.can_stream_ring_hop_ag(
            hidden_states,
            mxfp8_direct=True,
            min_shard_rows=_MIN_STREAMED_SHARD_ROWS,
        )
    )
    if not use_mxfp8_direct and not ring.can_stream_ring_hop_ag(
        hidden_states,
        mxfp8_direct=False,
        min_shard_rows=_MIN_STREAMED_SHARD_ROWS,
    ):
        return None

    full_bytes = gathered_rows * attn.hidden_size * 2
    can_stream_rs = _router_allows_dma(
        comm, ring, full_bytes, "reduce_scatter"
    ) and ring.can_stream_ring_hop_rs(
        shard_rows,
        attn.hidden_size,
        dtype=hidden_states.dtype,
        device=hidden_states.device,
        min_shard_rows=_MIN_STREAMED_SHARD_ROWS,
    )

    device = hidden_states.device
    dtype = hidden_states.dtype
    in_proj_width = (
        4 * attn.local_projection_size
        + attn.head_dim
        + attn.local_num_heads
        + attn.in_proj_padding
    )
    use_prealloc_core = bool(
        getattr(attn, "_supports_preallocated_core_attn_out", False)
    )
    # The all-gather fills every gathered row; the core produces token rows.
    tail_specs: list[tuple[tuple[int, ...], torch.dtype]] = [
        ((gathered_rows, in_proj_width), dtype),
        ((gathered_rows, attn.local_projection_size), dtype),
    ]
    if use_prealloc_core:
        tail_specs.append(((1, num_tokens, attn.local_num_heads, attn.head_dim), dtype))

    # Size head reservation to cover AG comm scratch, KDA core workspace, and RS
    # cyclic slot_bufs so none of them can reallocate or alias the tail slab.
    triton_ckpt_spec = getattr(attn, "_triton_checkpoint_spec", None)
    core_specs = (
        getattr(attn, "_flashkda_buffer_specs", None)
        or getattr(attn, "_flashinfer_buffer_specs", None)
        or ((triton_ckpt_spec,) if triton_ckpt_spec is not None else ())
    )
    core_head_bytes = _specs_total_bytes(core_specs)
    if use_mxfp8_direct:
        scale_bytes_per_shard = (shard_rows // 128) * (attn.hidden_size // 128) * 512
        ag_head_bytes = _specs_total_bytes(
            (
                ((gathered_rows, attn.hidden_size), _MXFP8_VALUE_DTYPE),
                ((ring.world_size, scale_bytes_per_shard), torch.uint8),
            )
        )
    else:
        ag_head_bytes = _specs_total_bytes(
            (((gathered_rows, attn.hidden_size), dtype),)
        )
    rs_num_slots = _streamed_rs_num_slots(ring)
    rs_head_bytes = (
        _specs_total_bytes((((rs_num_slots, shard_rows, attn.hidden_size), dtype),))
        if can_stream_rs
        else 0
    )
    tail_views, tail_bytes = _alloc_tail_slab(
        device,
        tail_specs,
        min_head_bytes=max(ag_head_bytes, core_head_bytes, rs_head_bytes),
        allow_ws=allow_ws,
    )
    projected_qkvgfab = tail_views[0]
    g1_flat = tail_views[1]
    prealloc_core_out = tail_views[2] if use_prealloc_core else None

    projected_qkvgfab, g1_flat = _stream_kda_ag_proj(
        attn,
        hidden_states,
        ring,
        shard_rows,
        gathered_rows,
        use_mxfp8_direct=use_mxfp8_direct,
        projected_qkvgfab=projected_qkvgfab,
        g1_flat=g1_flat,
        tail_reserved_bytes=tail_bytes,
        allow_ws=allow_ws,
    )

    fuse_o_norm_mxfp8 = bool(
        getattr(attn, "_can_fuse_o_norm_o_proj_mxfp8", False)
        and envs.VLLM_PREFILL_QUANT_FUSION
        and shard_rows > SM12X_DECODE_GEMV.max_rows
    )
    # The core runs on the batch's tokens only, as the standard path slices
    # the SP padding off the gathered hidden states before attention.
    if prealloc_core_out is not None:
        core_attn_out, g2, skipped_o_norm_tokens = attn.forward_preprojected_core(
            projected_qkvgfab[:num_tokens],
            g1_flat[:num_tokens],
            skip_o_norm=fuse_o_norm_mxfp8,
            core_attn_out=prealloc_core_out,
        )
    else:
        core_attn_out, g2, skipped_o_norm_tokens = attn.forward_preprojected_core(
            projected_qkvgfab[:num_tokens],
            g1_flat[:num_tokens],
            skip_o_norm=fuse_o_norm_mxfp8,
        )
    del g1_flat

    if not can_stream_rs:
        if skipped_o_norm_tokens is not None:
            assert attn.o_norm.weight is not None
            o_in = rms_norm_gated_mxfp8_swizzled(
                core_attn_out[0],
                g2,
                attn.o_norm.weight,
                attn.o_norm.eps,
                activation=attn.o_norm.activation,
                num_valid_tokens=skipped_o_norm_tokens,
            )
            full_out = attn.o_proj(o_in)[0]
        else:
            full_out = attn.o_proj(
                core_attn_out.reshape(num_tokens, attn.local_projection_size)
            )[0]
        return sp_reduce_scatter(full_out)

    # `rs_out` outlives this call into AttnRes/MoE so it is always standalone;
    # `slot_bufs` is strictly transient inside `reduce_scatter_ring_streamed`.
    rs_out = torch.empty((shard_rows, attn.hidden_size), dtype=dtype, device=device)
    (rs_slot_bufs,) = _alloc_head_simultaneous(
        device,
        (((rs_num_slots, shard_rows, attn.hidden_size), dtype),),
        tail_reserved_bytes=tail_bytes,
        allow_ws=allow_ws,
    )
    use_m16_zerocopy = _ring_hop_m16_zerocopy_enabled()
    if skipped_o_norm_tokens is not None:
        assert attn.o_norm.weight is not None
        core_3d = core_attn_out[0]

        def _produce_kda_fused_chunk(chunk_idx: int, slot_buf: torch.Tensor) -> None:
            r0, r1 = _rs_chunk_token_rows(chunk_idx, shard_rows, num_tokens)
            token_rows = r1 - r0
            valid_in_chunk = max(0, min(token_rows, skipped_o_norm_tokens - r0))
            if use_m16_zerocopy:
                o_in = rms_norm_gated_mxfp8_swizzled(
                    core_3d[r0:r1],
                    g2[r0:r1],
                    attn.o_norm.weight,
                    attn.o_norm.eps,
                    activation=attn.o_norm.activation,
                    num_valid_tokens=valid_in_chunk,
                    min_pad_tokens=_CUBLAS_MXFP8_MIN_M,
                )
                out_view = _maybe_attach_slot_m16_out(slot_buf, token_rows)
            else:
                o_in = rms_norm_gated_mxfp8_swizzled(
                    core_3d[r0:r1],
                    g2[r0:r1],
                    attn.o_norm.weight,
                    attn.o_norm.eps,
                    activation=attn.o_norm.activation,
                    num_valid_tokens=valid_in_chunk,
                )
                out_view = slot_buf[:token_rows]
            _linear_prequant_or_copy(attn.o_proj, o_in, out_view)
            _zero_sp_padding_rows(slot_buf, token_rows)

        return ring.reduce_scatter_ring_streamed(
            rs_out,
            produce_chunk=_produce_kda_fused_chunk,
            slot_bufs=rs_slot_bufs,
        )

    core_2d = core_attn_out.reshape(num_tokens, attn.local_projection_size)

    def _produce_kda_bf16_chunk(chunk_idx: int, slot_buf: torch.Tensor) -> None:
        r0, r1 = _rs_chunk_token_rows(chunk_idx, shard_rows, num_tokens)
        token_rows = r1 - r0
        if use_m16_zerocopy:
            out_view = _maybe_attach_slot_m16_out(slot_buf, token_rows)
            _linear_bf16_or_copy(attn.o_proj, core_2d[r0:r1], out_view)
        else:
            slot_buf[:token_rows].copy_(attn.o_proj(core_2d[r0:r1])[0])
        _zero_sp_padding_rows(slot_buf, token_rows)

    return ring.reduce_scatter_ring_streamed(
        rs_out,
        produce_chunk=_produce_kda_bf16_chunk,
        slot_bufs=rs_slot_bufs,
    )


def _stream_dsa_ag_proj(
    attn: Any,
    mla: Any,
    hidden_states: torch.Tensor,
    ring: PcieDmaRing,
    shard_rows: int,
    gathered_rows: int,
    *,
    can_stream_rs: bool,
    allow_ws: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, int]:
    device = hidden_states.device
    dtype = hidden_states.dtype
    has_g_proj = mla.g_proj is not None
    use_shared_mxfp8 = bool(
        (
            getattr(mla, "_can_share_qkv_g_mxfp8_input", False)
            or getattr(mla, "_can_fuse_wkv_index_mxfp8_input", False)
        )
        and envs.VLLM_PREFILL_QUANT_FUSION
        and attn.hidden_size % 128 == 0
    )
    share_g_mxfp8 = bool(
        use_shared_mxfp8
        and getattr(mla, "_can_share_qkv_g_mxfp8_input", False)
        and has_g_proj
    )
    fuse_wkv = bool(
        use_shared_mxfp8
        and getattr(mla, "_can_fuse_wkv_index_mxfp8_input", False)
        and mla.indexer is not None
        and mla.is_sparse
        and not mla.skip_topk
    )

    qkv_lora_dim = mla.q_lora_rank + mla.kv_lora_rank + mla.qk_rope_head_dim
    gate_dim = (
        int(
            getattr(
                mla.g_proj,
                "output_size_per_partition",
                mla.num_heads * mla.v_head_dim,
            )
        )
        if has_g_proj
        else 0
    )
    wkv_weight: torch.Tensor | None = None
    wkv_w_t: torch.Tensor | None = None
    wkv_dim = 0
    if fuse_wkv:
        wkv_weight = mla.indexer.wkv_index.weight
        wkv_w_t = wkv_weight.t()
        wkv_dim = int(wkv_weight.shape[0])

    all_hidden_precomputed = bool(
        envs.VLLM_KIMI_K3_DSA_AG_DIRECT_MXFP8
        and use_shared_mxfp8
        and (not has_g_proj or share_g_mxfp8)
        and (
            not (mla.indexer is not None and mla.is_sparse and not mla.skip_topk)
            or fuse_wkv
        )
    )
    supports_dual = bool(
        all_hidden_precomputed
        and getattr(ring, "supports_streamed_ag_mxfp8_bf16_dual", lambda: False)()
    )
    use_dual = bool(
        all_hidden_precomputed
        and fuse_wkv
        and wkv_w_t is not None
        and supports_dual
        and ring.can_stream_ring_hop_ag(
            hidden_states,
            mxfp8_direct=True,
            mxfp8_bf16_dual=True,
            min_shard_rows=_MIN_STREAMED_SHARD_ROWS,
        )
    )
    use_mxfp8_only = bool(
        all_hidden_precomputed
        and not fuse_wkv
        and ring.can_stream_ring_hop_ag(
            hidden_states,
            mxfp8_direct=True,
            min_shard_rows=_MIN_STREAMED_SHARD_ROWS,
        )
    )

    scale_bytes_per_shard = (shard_rows // 128) * (attn.hidden_size // 128) * 512
    dual_ag_specs = (
        ((gathered_rows, attn.hidden_size), _MXFP8_VALUE_DTYPE),
        ((ring.world_size, scale_bytes_per_shard), torch.uint8),
        ((gathered_rows, attn.hidden_size), dtype),
    )
    mxfp8_only_ag_specs = (
        ((gathered_rows, attn.hidden_size), _MXFP8_VALUE_DTYPE),
        ((ring.world_size, scale_bytes_per_shard), torch.uint8),
    )
    ag_head_bytes = 0
    if use_dual:
        ag_head_bytes = _specs_total_bytes(dual_ag_specs)
    elif use_mxfp8_only:
        ag_head_bytes = _specs_total_bytes(mxfp8_only_ag_specs)
    rs_num_slots = _streamed_rs_num_slots(ring)
    rs_head_bytes = (
        _specs_total_bytes((((rs_num_slots, shard_rows, attn.hidden_size), dtype),))
        if can_stream_rs
        else 0
    )

    tail_specs: list[tuple[tuple[int, ...], torch.dtype]] = [
        ((gathered_rows, qkv_lora_dim), dtype)
    ]
    if has_g_proj:
        tail_specs.append(((gathered_rows, gate_dim), dtype))
    if fuse_wkv:
        tail_specs.append(((gathered_rows, wkv_dim), dtype))
    allow_dsa_tail = allow_ws and not _dsa_mla_uses_workspace(mla)
    tail_views, tail_bytes = _alloc_tail_slab(
        device,
        tail_specs,
        min_head_bytes=max(ag_head_bytes, rs_head_bytes),
        allow_ws=allow_dsa_tail,
    )
    view_idx = 0
    qkv_lora = tail_views[view_idx]
    view_idx += 1
    gate_out: torch.Tensor | None = None
    if has_g_proj:
        gate_out = tail_views[view_idx]
        view_idx += 1
    wkv_out: torch.Tensor | None = None
    if fuse_wkv:
        wkv_out = tail_views[view_idx]

    if use_dual:
        assert wkv_w_t is not None and wkv_out is not None
        # Single-pass FP4 -> (Swizzled-MXFP8 + BF16) dual streamed AG with
        # non-cyclic 2D staging (strictly one-way ring_stream -> compute_stream
        # DAG): eliminates per-hop quantize_mxfp8_rows_swizzled_activation
        # launches and 4-piece separate BF16 decodes while keeping wkv_index
        # 0-ULP BF16 and reusing WorkspaceManager head disjoint from tail.
        mxfp8_codes, mxfp8_scales, bf16_buf = _alloc_head_simultaneous(
            device,
            dual_ag_specs,
            tail_reserved_bytes=tail_bytes,
            allow_ws=allow_ws,
        )

        def _on_dsa_dual_mxfp8_bf16_chunk(
            owner: int,
            codes_chunk: torch.Tensor,
            scales_chunk: torch.Tensor,
            bf16_chunk: torch.Tensor,
        ) -> None:
            r0 = owner * shard_rows
            r1 = r0 + shard_rows
            torch.mm(bf16_chunk, wkv_w_t, out=wkv_out[r0:r1])
            qkv_in = QuantizedActivation(
                data=codes_chunk,
                scale=scales_chunk,
                orig_dtype=dtype,
                orig_shape=torch.Size((shard_rows, attn.hidden_size)),
                quant_key=kMxfp8Dynamic,
            )
            _linear_prequant_or_copy(mla.fused_qkv_a_proj, qkv_in, qkv_lora[r0:r1])
            if share_g_mxfp8 and gate_out is not None:
                _linear_prequant_or_copy(mla.g_proj, qkv_in, gate_out[r0:r1])

        ring.all_gather_ring_streamed(
            hidden_states,
            on_chunk_ready=_on_dsa_dual_mxfp8_bf16_chunk,
            mxfp8_codes=mxfp8_codes,
            mxfp8_scales=mxfp8_scales,
            bf16_out=bf16_buf,
        )
        # qkv_lora, gate_out (if g_proj), and wkv_out (if sparse indexer)
        # are all precomputed; MLA / indexer only read hidden_states shape
        # and device metadata.
        hidden_proxy = hidden_states.new_zeros((1, 1)).expand(
            gathered_rows, attn.hidden_size
        )
        return hidden_proxy, qkv_lora, gate_out, wkv_out, tail_bytes

    if use_mxfp8_only:
        mxfp8_codes, mxfp8_scales = _alloc_head_simultaneous(
            device,
            mxfp8_only_ag_specs,
            tail_reserved_bytes=tail_bytes,
            allow_ws=allow_ws,
        )

        def _on_dsa_mxfp8_only_chunk(
            owner: int,
            codes_chunk: torch.Tensor,
            scales_chunk: torch.Tensor,
        ) -> None:
            r0 = owner * shard_rows
            r1 = r0 + shard_rows
            qkv_in = QuantizedActivation(
                data=codes_chunk,
                scale=scales_chunk,
                orig_dtype=dtype,
                orig_shape=torch.Size((shard_rows, attn.hidden_size)),
                quant_key=kMxfp8Dynamic,
            )
            _linear_prequant_or_copy(mla.fused_qkv_a_proj, qkv_in, qkv_lora[r0:r1])
            if share_g_mxfp8 and gate_out is not None:
                _linear_prequant_or_copy(mla.g_proj, qkv_in, gate_out[r0:r1])

        ring.all_gather_ring_streamed(
            hidden_states,
            on_chunk_ready=_on_dsa_mxfp8_only_chunk,
            mxfp8_codes=mxfp8_codes,
            mxfp8_scales=mxfp8_scales,
        )
        hidden_proxy = hidden_states.new_zeros((1, 1)).expand(
            gathered_rows, attn.hidden_size
        )
        return hidden_proxy, qkv_lora, gate_out, wkv_out, tail_bytes

    # Fallback path passes `ag_buf` into `mla(...)`, so keep it standalone.
    ag_buf = torch.empty((gathered_rows, attn.hidden_size), dtype=dtype, device=device)

    use_m16_zerocopy = _ring_hop_m16_zerocopy_enabled()

    def _on_dsa_bf16_chunk(owner: int, x_chunk: torch.Tensor) -> None:
        r0 = owner * shard_rows
        r1 = r0 + shard_rows
        if use_shared_mxfp8:
            if wkv_w_t is not None and wkv_out is not None:
                if shard_rows > _DSA_L2_STRIPE_MAX_ROWS and wkv_weight is not None:
                    qkv_in, wkv_chunk = quantize_mxfp8_rows_swizzled_with_linear(
                        x_chunk, wkv_weight
                    )
                    wkv_out[r0:r1].copy_(wkv_chunk)
                else:
                    torch.mm(x_chunk, wkv_w_t, out=wkv_out[r0:r1])
                    if use_m16_zerocopy:
                        qkv_in = quantize_mxfp8_rows_swizzled_activation(
                            x_chunk, min_pad_tokens=_CUBLAS_MXFP8_MIN_M
                        )
                    else:
                        qkv_in = quantize_mxfp8_rows_swizzled_activation(x_chunk)
            elif use_m16_zerocopy:
                qkv_in = quantize_mxfp8_rows_swizzled_activation(
                    x_chunk, min_pad_tokens=_CUBLAS_MXFP8_MIN_M
                )
            else:
                qkv_in = quantize_mxfp8_rows_swizzled_activation(x_chunk)
            _linear_prequant_or_copy(mla.fused_qkv_a_proj, qkv_in, qkv_lora[r0:r1])
            if share_g_mxfp8 and gate_out is not None:
                _linear_prequant_or_copy(mla.g_proj, qkv_in, gate_out[r0:r1])
            elif gate_out is not None:
                gate_out[r0:r1].copy_(mla.g_proj(x_chunk)[0])
        else:
            qkv_lora[r0:r1].copy_(mla.fused_qkv_a_proj(x_chunk)[0])
            if gate_out is not None:
                gate_out[r0:r1].copy_(mla.g_proj(x_chunk)[0])

    ring.all_gather_ring_streamed(
        hidden_states,
        on_chunk_ready=_on_dsa_bf16_chunk,
        out=ag_buf,
    )
    return ag_buf, qkv_lora, gate_out, wkv_out, tail_bytes


def _run_dsa_ring_hop(
    attn: Any,
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    comm: Any | None,
    ring: PcieDmaRing,
    shard_rows: int,
    num_tokens: int,
    *,
    allow_ws: bool = True,
) -> torch.Tensor | None:
    if getattr(attn, "_packed", None) is not None:
        return None
    mla = getattr(attn, "mla_attn", None)
    if (
        mla is None
        or mla.q_lora_rank is None
        or mla.fused_qkv_a_proj is None
        or getattr(mla.o_proj, "reduce_results", True)
    ):
        return None
    if not ring.can_stream_ring_hop_ag(
        hidden_states,
        mxfp8_direct=False,
        min_shard_rows=_MIN_STREAMED_SHARD_ROWS,
    ):
        return None

    gathered_rows = shard_rows * ring.world_size
    full_bytes = gathered_rows * attn.hidden_size * 2
    can_stream_rs = _router_allows_dma(
        comm, ring, full_bytes, "reduce_scatter"
    ) and ring.can_stream_ring_hop_rs(
        shard_rows,
        attn.hidden_size,
        dtype=hidden_states.dtype,
        device=hidden_states.device,
        min_shard_rows=_MIN_STREAMED_SHARD_ROWS,
    )

    device = hidden_states.device
    dtype = hidden_states.dtype
    ag_buf, qkv_lora, gate_out, wkv_out, tail_bytes = _stream_dsa_ag_proj(
        attn,
        mla,
        hidden_states,
        ring,
        shard_rows,
        gathered_rows,
        can_stream_rs=can_stream_rs,
        allow_ws=allow_ws,
    )
    # MLA runs on the batch's tokens only, as the standard path slices the SP
    # padding off the gathered hidden states before attention.
    ag_buf = ag_buf[:num_tokens]
    qkv_lora = qkv_lora[:num_tokens]
    if gate_out is not None:
        gate_out = gate_out[:num_tokens]
    if wkv_out is not None:
        wkv_out = wkv_out[:num_tokens]

    if not can_stream_rs:
        full_out = mla(
            positions,
            ag_buf,
            precomputed_qkv_lora=qkv_lora,
            precomputed_gate=gate_out,
            precomputed_wkv=wkv_out,
        )
        del ag_buf, qkv_lora, gate_out, wkv_out
        return sp_reduce_scatter(full_out)

    attn_out, gate = mla(
        positions,
        ag_buf,
        skip_o_proj=True,
        precomputed_qkv_lora=qkv_lora,
        precomputed_gate=gate_out,
        precomputed_wkv=wkv_out,
        return_gate_with_skip_o_proj=True,
    )
    del ag_buf, qkv_lora, wkv_out

    use_fused_gate_mxfp8 = bool(
        gate is not None
        and getattr(mla, "_can_fuse_gate_o_proj_mxfp8", False)
        and envs.VLLM_PREFILL_QUANT_FUSION
        and shard_rows > SM12X_DECODE_GEMV.max_rows
        and attn_out.is_cuda
        and gate.is_cuda
        and attn_out.dtype == torch.bfloat16
        and gate.dtype == torch.bfloat16
        and attn_out.ndim == 2
        and gate.shape == attn_out.shape
        and attn_out.stride(1) == 1
        and gate.stride(1) == 1
        and attn_out.shape[1] % 128 == 0
    )

    # `rs_out` outlives this call into AttnRes/MoE; `rs_slot_bufs` is transient.
    rs_out = torch.empty((shard_rows, attn.hidden_size), dtype=dtype, device=device)
    rs_num_slots = _streamed_rs_num_slots(ring)
    (rs_slot_bufs,) = _alloc_head_simultaneous(
        device,
        (((rs_num_slots, shard_rows, attn.hidden_size), dtype),),
        tail_reserved_bytes=tail_bytes,
        allow_ws=allow_ws,
    )
    use_m16_zerocopy = _ring_hop_m16_zerocopy_enabled()
    if use_fused_gate_mxfp8:
        assert gate is not None

        def _produce_dsa_fused_chunk(chunk_idx: int, slot_buf: torch.Tensor) -> None:
            r0, r1 = _rs_chunk_token_rows(chunk_idx, shard_rows, num_tokens)
            token_rows = r1 - r0
            if use_m16_zerocopy:
                o_in = gate_sigmoid_mul_mxfp8_swizzled(
                    attn_out[r0:r1],
                    gate[r0:r1],
                    min_pad_tokens=_CUBLAS_MXFP8_MIN_M,
                )
                out_view = _maybe_attach_slot_m16_out(slot_buf, token_rows)
            else:
                o_in = gate_sigmoid_mul_mxfp8_swizzled(attn_out[r0:r1], gate[r0:r1])
                out_view = slot_buf[:token_rows]
            _linear_prequant_or_copy(mla.o_proj, o_in, out_view)
            _zero_sp_padding_rows(slot_buf, token_rows)

        return ring.reduce_scatter_ring_streamed(
            rs_out,
            produce_chunk=_produce_dsa_fused_chunk,
            slot_bufs=rs_slot_bufs,
        )

    def _produce_dsa_bf16_chunk(chunk_idx: int, slot_buf: torch.Tensor) -> None:
        r0, r1 = _rs_chunk_token_rows(chunk_idx, shard_rows, num_tokens)
        token_rows = r1 - r0
        chunk = (
            attn_out[r0:r1] * gate[r0:r1].sigmoid()
            if gate is not None
            else attn_out[r0:r1]
        )
        if use_m16_zerocopy:
            out_view = _maybe_attach_slot_m16_out(slot_buf, token_rows)
            _linear_bf16_or_copy(mla.o_proj, chunk, out_view)
        else:
            slot_buf[:token_rows].copy_(mla.o_proj(chunk)[0])
        _zero_sp_padding_rows(slot_buf, token_rows)

    return ring.reduce_scatter_ring_streamed(
        rs_out,
        produce_chunk=_produce_dsa_bf16_chunk,
        slot_bufs=rs_slot_bufs,
    )


def try_run_ring_hop_attention(
    layer: Any,
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor | None:
    """Run ring-hop streamed ``AG || in_proj`` and ``(o_norm + o_proj) || RS``
    for an eligible sequence-parallel Kimi-K3 KDA or DSA attention layer.

    Returns the sequence-sharded attention output, or ``None`` when any
    precondition fails so the caller transparently runs the standard path.
    """
    if (
        not envs.VLLM_KIMI_K3_RING_HOP_OVERLAP
        or envs.VLLM_BATCH_INVARIANT
        or torch.compiler.is_compiling()
        or not getattr(layer, "use_sequence_parallel", False)
        or not hidden_states.is_cuda
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.ndim != 2
        or in_cudagraph_capture_or_warmup()
    ):
        return None

    comm, ring = _get_tp_comm_and_ring()
    if ring is None or ring.world_size <= 1:
        return None

    shard_rows = int(hidden_states.shape[0])
    hidden_size = int(hidden_states.shape[1])
    num_tokens = int(positions.shape[0])
    gathered_rows = shard_rows * ring.world_size
    # `sp_shard` pads the batch to a multiple of the TP size, so the gathered
    # rows exceed the batch's tokens by up to `world_size - 1` padding rows.
    if (
        shard_rows < _MIN_STREAMED_SHARD_ROWS
        or not 0 <= gathered_rows - num_tokens < ring.world_size
    ):
        return None

    full_bytes = gathered_rows * hidden_size * 2
    if not _router_allows_dma(comm, ring, full_bytes, "all_gather"):
        return None

    # Normalize layout/alignment locally instead of branching on rank-local
    # storage properties, keeping collective backend selection lockstep.
    hidden_states = _ensure_dma_aligned(hidden_states)

    attn = layer.self_attn
    from vllm.models.kimi_k3.nvidia.dsa import KimiK3DSAAttention
    from vllm.models.kimi_k3.nvidia.kda import KimiK3DeltaAttention

    dev_idx = (
        hidden_states.device.index if hidden_states.device.index is not None else -1
    )
    reentered = dev_idx in _RING_HOP_ACTIVE_DEVICES
    allow_ws = not reentered
    if not reentered:
        _RING_HOP_ACTIVE_DEVICES.add(dev_idx)
    try:
        if isinstance(attn, KimiK3DeltaAttention):
            return _run_kda_ring_hop(
                attn,
                hidden_states,
                comm,
                ring,
                shard_rows,
                num_tokens,
                allow_ws=allow_ws,
            )
        if isinstance(attn, KimiK3DSAAttention):
            return _run_dsa_ring_hop(
                attn,
                hidden_states,
                positions,
                comm,
                ring,
                shard_rows,
                num_tokens,
                allow_ws=allow_ws,
            )
        return None
    finally:
        if not reentered:
            _RING_HOP_ACTIVE_DEVICES.discard(dev_idx)


def _can_use_fused_embed_into(
    embed_tokens: Any,
    input_ids: torch.Tensor,
) -> bool:
    return bool(
        getattr(embed_tokens, "use_fused_embedding", False)
        and getattr(embed_tokens, "shard_indices", None) is not None
        and input_ids.dtype in (torch.int32, torch.int64)
        and embed_tokens.weight.ndim == 2
        and embed_tokens.weight.is_contiguous()
        and hasattr(torch.ops, "_C")
        and hasattr(torch.ops._C, "vocab_parallel_embedding")
    )


def _embed_lookup_unreduced_into(
    embed_tokens: Any,
    ids: torch.Tensor,
    out: torch.Tensor,
    *,
    use_fused_into: bool,
) -> None:
    if use_fused_into:
        si = embed_tokens.shard_indices
        torch.ops._C.vocab_parallel_embedding(
            out,
            ids,
            embed_tokens.weight,
            si.org_vocab_start_index,
            si.org_vocab_end_index,
            si.num_org_vocab_padding,
            si.added_vocab_start_index,
            si.added_vocab_end_index,
        )
        return
    out.copy_(embed_tokens.forward_unreduced(ids))


def sp_embed_tokens_lossless_rs(
    embed_tokens: torch.nn.Module,
    input_ids: torch.Tensor,
) -> torch.Tensor | None:
    """Compute SP-sharded token embeddings via lossless BF16 reduce-scatter.

    Replaces ``VocabParallelEmbedding`` all-reduce + ``sp_shard`` on large
    prefill batches when ``VLLM_KIMI_K3_RING_HOP_OVERLAP=1``, halving wire
    bytes with 0-ULP bit-exact BF16 output. Never falls back into a lossy
    compressed PCIe DMA reduce-scatter.

    When ``VLLM_KIMI_K3_EMBED_STREAMED_RS=1`` is also set, streams chunked
    embedding lookups directly into L2-hot ``WorkspaceManager`` cyclic
    ``slot_bufs`` overlapped with ``reduce_scatter_ring_streamed(...,
    compressed=False)``, avoiding the full-batch standalone allocation and
    SP-padding ``F.pad`` D2D copy.
    """
    if (
        not envs.VLLM_KIMI_K3_RING_HOP_OVERLAP
        or envs.VLLM_BATCH_INVARIANT
        or not isinstance(embed_tokens, VocabParallelEmbedding)
        or embed_tokens.tp_size <= 1
        or not embed_tokens.reduce_results
        or embed_tokens.parallel_group is not None
        or input_ids.ndim != 1
        or input_ids.shape[0]
        < embed_tokens.tp_size * _EMBED_LOSSLESS_RS_MIN_ROWS_PER_RANK
        or not input_ids.is_cuda
        or embed_tokens.weight.dtype != torch.bfloat16
        or dbo_enabled()
        or torch.compiler.is_compiling()
        or in_cudagraph_capture_or_warmup()
    ):
        return None

    comm, ring = _get_tp_comm_and_ring()
    tp_size = embed_tokens.tp_size
    router = getattr(comm, "pcie", None) if comm is not None else None
    has_pcie_router = bool(
        ring is not None or (router is not None and getattr(router, "enabled", False))
    )

    num_tokens = int(input_ids.shape[0])
    padded_rows = ((num_tokens + tp_size - 1) // tp_size) * tp_size
    sp_pad = padded_rows - num_tokens

    if has_pcie_router:
        if (
            ring is None
            or ring.world_size != tp_size
            or not ring.supports_lossless_reduce_scatter()
        ):
            # Never fall through to tensor_model_parallel_reduce_scatter when a
            # PCIe collective router is active: it could re-route into lossy
            # compressed DMA reduce-scatter (e.g. fp4_ring).
            return None
        full_bytes = padded_rows * int(embed_tokens.weight.shape[1]) * 2
        if not _router_allows_dma(comm, ring, full_bytes, "reduce_scatter"):
            return None

    embed_streamed = _embed_streamed_rs_enabled()
    if (
        embed_streamed
        and has_pcie_router
        and ring is not None
        and embed_tokens.weight.ndim == 2
    ):
        shard_rows = padded_rows // tp_size
        hidden_size = int(embed_tokens.weight.shape[1])
        embed_dim = int(getattr(embed_tokens, "embedding_dim", hidden_size))
        if (
            hidden_size > 0
            and hidden_size == embed_dim
            and ring.can_stream_ring_hop_rs(
                shard_rows,
                hidden_size,
                dtype=embed_tokens.weight.dtype,
                device=input_ids.device,
                min_shard_rows=_EMBED_LOSSLESS_RS_MIN_ROWS_PER_RANK,
                compressed=False,
            )
        ):
            ids = input_ids.contiguous()
            use_fused_into = _can_use_fused_embed_into(embed_tokens, ids)
            rs_out = _ensure_dma_aligned(
                torch.empty(
                    (shard_rows, hidden_size),
                    dtype=embed_tokens.weight.dtype,
                    device=input_ids.device,
                )
            )
            rs_num_slots = _streamed_rs_num_slots(ring)
            (rs_slot_bufs,) = _alloc_head_simultaneous(
                input_ids.device,
                (((rs_num_slots, shard_rows, hidden_size), embed_tokens.weight.dtype),),
                tail_reserved_bytes=0,
                allow_ws=True,
            )

            def _produce_embed_chunk(chunk_idx: int, slot_buf: torch.Tensor) -> None:
                r0, r1 = _rs_chunk_token_rows(chunk_idx, shard_rows, num_tokens)
                token_rows = r1 - r0
                if token_rows > 0:
                    _embed_lookup_unreduced_into(
                        embed_tokens,
                        ids[r0:r1],
                        slot_buf[:token_rows],
                        use_fused_into=use_fused_into,
                    )
                _zero_sp_padding_rows(slot_buf, token_rows)

            return ring.reduce_scatter_ring_streamed(
                rs_out,
                produce_chunk=_produce_embed_chunk,
                slot_bufs=rs_slot_bufs,
                compressed=False,
            )

    if (
        embed_streamed
        and sp_pad > 0
        and _can_use_fused_embed_into(embed_tokens, input_ids)
        and int(embed_tokens.weight.shape[1])
        == int(getattr(embed_tokens, "embedding_dim", embed_tokens.weight.shape[1]))
    ):
        hidden_size = int(embed_tokens.weight.shape[1])
        unreduced = torch.empty(
            (padded_rows, hidden_size),
            dtype=embed_tokens.weight.dtype,
            device=input_ids.device,
        )
        _embed_lookup_unreduced_into(
            embed_tokens,
            input_ids.contiguous(),
            unreduced[:num_tokens],
            use_fused_into=True,
        )
        unreduced[num_tokens:].zero_()
    else:
        unreduced = embed_tokens.forward_unreduced(input_ids)
        if (
            unreduced.ndim != 2
            or unreduced.dtype != torch.bfloat16
            or not unreduced.is_cuda
        ):
            return None

        if sp_pad > 0:
            unreduced = torch.nn.functional.pad(unreduced, (0, 0, 0, sp_pad))

    if has_pcie_router:
        assert ring is not None
        unreduced = _ensure_dma_aligned(unreduced)
        if not ring.supports_sharded(
            unreduced, unreduced.numel(), min_bytes=ring.sharded_min_bytes
        ):
            return None
        return ring.reduce_scatter(unreduced, compressed=False)
    return tensor_model_parallel_reduce_scatter(unreduced, 0)
