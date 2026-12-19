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
from vllm.model_executor.kernels.linear.decode_gemv import SM12X_DECODE_GEMV
from vllm.model_executor.kernels.linear.mxfp8.b12x import (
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


def _linear_prequant_or_copy(
    linear: torch.nn.Module,
    x: QuantizedActivation,
    out: torch.Tensor,
) -> None:
    if not run_b12x_mxfp8_prequantized_out(linear, x, out):
        out.copy_(linear(x)[0])


def _stream_kda_ag_proj(
    attn: Any,
    hidden_states: torch.Tensor,
    ring: PcieDmaRing,
    shard_rows: int,
    full_num_tokens: int,
    *,
    use_mxfp8_direct: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = hidden_states.device
    dtype = hidden_states.dtype
    in_proj_width = (
        4 * attn.local_projection_size
        + attn.head_dim
        + attn.local_num_heads
        + attn.in_proj_padding
    )
    projected_qkvgfab = torch.empty(
        (full_num_tokens, in_proj_width), dtype=dtype, device=device
    )
    g1_flat = torch.empty(
        (full_num_tokens, attn.local_projection_size), dtype=dtype, device=device
    )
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
        use_cyclic_mxfp8 = bool(
            envs.VLLM_KIMI_K3_DSA_AG_DIRECT_MXFP8
            and ring.world_size >= 2
            and getattr(ring, "supports_streamed_ag_cyclic_mxfp8", lambda: False)()
        )
        if use_cyclic_mxfp8:
            num_slots = min(3, ring.world_size)
            mxfp8_codes = torch.empty(
                (num_slots, shard_rows, attn.hidden_size),
                dtype=_MXFP8_VALUE_DTYPE,
                device=device,
            )
            mxfp8_scales = torch.empty(
                (num_slots, scale_bytes_per_shard),
                dtype=torch.uint8,
                device=device,
            )
        else:
            mxfp8_codes = torch.empty(
                (full_num_tokens, attn.hidden_size),
                dtype=_MXFP8_VALUE_DTYPE,
                device=device,
            )
            mxfp8_scales = torch.empty(
                (ring.world_size, scale_bytes_per_shard),
                dtype=torch.uint8,
                device=device,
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
        ag_buf = torch.empty(
            (full_num_tokens, attn.hidden_size), dtype=dtype, device=device
        )

        def _on_kda_bf16_chunk(owner: int, x_chunk: torch.Tensor) -> None:
            r0 = owner * shard_rows
            r1 = r0 + shard_rows
            out_slice = projected_qkvgfab[r0:r1]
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
    full_num_tokens: int,
) -> torch.Tensor | None:
    if getattr(attn, "gemm_rs_ar", None) is not None:
        return None
    if getattr(attn.o_proj, "reduce_results", True):
        return None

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

    full_bytes = full_num_tokens * attn.hidden_size * 2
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
    projected_qkvgfab, g1_flat = _stream_kda_ag_proj(
        attn,
        hidden_states,
        ring,
        shard_rows,
        full_num_tokens,
        use_mxfp8_direct=use_mxfp8_direct,
    )

    fuse_o_norm_mxfp8 = bool(
        getattr(attn, "_can_fuse_o_norm_o_proj_mxfp8", False)
        and envs.VLLM_PREFILL_QUANT_FUSION
        and shard_rows > SM12X_DECODE_GEMV.max_rows
    )
    core_attn_out, g2, skipped_o_norm_tokens = attn.forward_preprojected_core(
        projected_qkvgfab,
        g1_flat,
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
                core_attn_out.reshape(full_num_tokens, attn.local_projection_size)
            )[0]
        return sp_reduce_scatter(full_out)

    rs_out = torch.empty((shard_rows, attn.hidden_size), dtype=dtype, device=device)
    if skipped_o_norm_tokens is not None:
        assert attn.o_norm.weight is not None
        core_3d = core_attn_out[0]

        def _produce_kda_fused_chunk(chunk_idx: int, slot_buf: torch.Tensor) -> None:
            r0 = chunk_idx * shard_rows
            r1 = r0 + shard_rows
            valid_in_chunk = max(0, min(shard_rows, skipped_o_norm_tokens - r0))
            o_in = rms_norm_gated_mxfp8_swizzled(
                core_3d[r0:r1],
                g2[r0:r1],
                attn.o_norm.weight,
                attn.o_norm.eps,
                activation=attn.o_norm.activation,
                num_valid_tokens=valid_in_chunk,
            )
            _linear_prequant_or_copy(attn.o_proj, o_in, slot_buf)

        return ring.reduce_scatter_ring_streamed(
            rs_out, produce_chunk=_produce_kda_fused_chunk
        )

    core_2d = core_attn_out.reshape(full_num_tokens, attn.local_projection_size)

    def _produce_kda_bf16_chunk(chunk_idx: int, slot_buf: torch.Tensor) -> None:
        r0 = chunk_idx * shard_rows
        r1 = r0 + shard_rows
        slot_buf.copy_(attn.o_proj(core_2d[r0:r1])[0])

    return ring.reduce_scatter_ring_streamed(
        rs_out, produce_chunk=_produce_kda_bf16_chunk
    )


def _stream_dsa_ag_proj(
    attn: Any,
    mla: Any,
    hidden_states: torch.Tensor,
    ring: PcieDmaRing,
    shard_rows: int,
    full_num_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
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
    qkv_lora = torch.empty((full_num_tokens, qkv_lora_dim), dtype=dtype, device=device)
    gate_out: torch.Tensor | None = None
    if has_g_proj:
        gate_dim = int(
            getattr(
                mla.g_proj,
                "output_size_per_partition",
                mla.num_heads * mla.v_head_dim,
            )
        )
        gate_out = torch.empty((full_num_tokens, gate_dim), dtype=dtype, device=device)

    wkv_out: torch.Tensor | None = None
    wkv_weight: torch.Tensor | None = None
    wkv_w_t: torch.Tensor | None = None
    if fuse_wkv:
        wkv_weight = mla.indexer.wkv_index.weight
        wkv_w_t = wkv_weight.t()
        wkv_out = torch.empty(
            (full_num_tokens, int(wkv_weight.shape[0])), dtype=dtype, device=device
        )

    all_hidden_precomputed = bool(
        envs.VLLM_KIMI_K3_DSA_AG_DIRECT_MXFP8
        and use_shared_mxfp8
        and (not has_g_proj or share_g_mxfp8)
        and (
            not (mla.indexer is not None and mla.is_sparse and not mla.skip_topk)
            or fuse_wkv
        )
    )
    if all_hidden_precomputed:
        supports_dual = bool(
            getattr(ring, "supports_streamed_ag_mxfp8_bf16_dual", lambda: False)()
        )
        if (
            fuse_wkv
            and wkv_w_t is not None
            and wkv_out is not None
            and supports_dual
            and ring.can_stream_ring_hop_ag(
                hidden_states,
                mxfp8_direct=True,
                mxfp8_bf16_dual=True,
                min_shard_rows=_MIN_STREAMED_SHARD_ROWS,
            )
        ):
            # Single-pass FP4 -> (Swizzled-MXFP8 + 3-slot L2-hot BF16) dual
            # streamed AG: eliminates full 117 MB ag_buf materialization,
            # per-hop quantize_mxfp8_rows_swizzled_activation launches, and
            # 4-piece separate BF16 decodes while keeping wkv_index 0-ULP BF16.
            num_slots = min(3, ring.world_size)
            scale_bytes_per_shard = (
                (shard_rows // 128) * (attn.hidden_size // 128) * 512
            )
            mxfp8_codes = torch.empty(
                (num_slots, shard_rows, attn.hidden_size),
                dtype=_MXFP8_VALUE_DTYPE,
                device=device,
            )
            mxfp8_scales = torch.empty(
                (num_slots, scale_bytes_per_shard),
                dtype=torch.uint8,
                device=device,
            )
            bf16_slots = torch.empty(
                (num_slots, shard_rows, attn.hidden_size),
                dtype=dtype,
                device=device,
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
                bf16_out=bf16_slots,
            )
            # qkv_lora, gate_out (if g_proj), and wkv_out (if sparse indexer)
            # are all precomputed; MLA / indexer only read hidden_states shape
            # and device metadata.
            hidden_proxy = hidden_states.new_zeros((1, 1)).expand(
                full_num_tokens, attn.hidden_size
            )
            return hidden_proxy, qkv_lora, gate_out, wkv_out

        if not fuse_wkv and ring.can_stream_ring_hop_ag(
            hidden_states,
            mxfp8_direct=True,
            min_shard_rows=_MIN_STREAMED_SHARD_ROWS,
        ):
            scale_bytes_per_shard = (
                (shard_rows // 128) * (attn.hidden_size // 128) * 512
            )
            use_cyclic_mxfp8 = bool(
                ring.world_size >= 2
                and getattr(ring, "supports_streamed_ag_cyclic_mxfp8", lambda: False)()
            )
            if use_cyclic_mxfp8:
                num_slots = min(3, ring.world_size)
                mxfp8_codes = torch.empty(
                    (num_slots, shard_rows, attn.hidden_size),
                    dtype=_MXFP8_VALUE_DTYPE,
                    device=device,
                )
                mxfp8_scales = torch.empty(
                    (num_slots, scale_bytes_per_shard),
                    dtype=torch.uint8,
                    device=device,
                )
            else:
                mxfp8_codes = torch.empty(
                    (full_num_tokens, attn.hidden_size),
                    dtype=_MXFP8_VALUE_DTYPE,
                    device=device,
                )
                mxfp8_scales = torch.empty(
                    (ring.world_size, scale_bytes_per_shard),
                    dtype=torch.uint8,
                    device=device,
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
                full_num_tokens, attn.hidden_size
            )
            return hidden_proxy, qkv_lora, gate_out, wkv_out

    ag_buf = torch.empty(
        (full_num_tokens, attn.hidden_size), dtype=dtype, device=device
    )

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
                    qkv_in = quantize_mxfp8_rows_swizzled_activation(x_chunk)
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
    return ag_buf, qkv_lora, gate_out, wkv_out


def _run_dsa_ring_hop(
    attn: Any,
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    comm: Any | None,
    ring: PcieDmaRing,
    shard_rows: int,
    full_num_tokens: int,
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

    full_bytes = full_num_tokens * attn.hidden_size * 2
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
    ag_buf, qkv_lora, gate_out, wkv_out = _stream_dsa_ag_proj(
        attn, mla, hidden_states, ring, shard_rows, full_num_tokens
    )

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

    rs_out = torch.empty((shard_rows, attn.hidden_size), dtype=dtype, device=device)
    if use_fused_gate_mxfp8:
        assert gate is not None

        def _produce_dsa_fused_chunk(chunk_idx: int, slot_buf: torch.Tensor) -> None:
            r0 = chunk_idx * shard_rows
            r1 = r0 + shard_rows
            o_in = gate_sigmoid_mul_mxfp8_swizzled(attn_out[r0:r1], gate[r0:r1])
            _linear_prequant_or_copy(mla.o_proj, o_in, slot_buf)

        return ring.reduce_scatter_ring_streamed(
            rs_out, produce_chunk=_produce_dsa_fused_chunk
        )

    def _produce_dsa_bf16_chunk(chunk_idx: int, slot_buf: torch.Tensor) -> None:
        r0 = chunk_idx * shard_rows
        r1 = r0 + shard_rows
        chunk = (
            attn_out[r0:r1] * gate[r0:r1].sigmoid()
            if gate is not None
            else attn_out[r0:r1]
        )
        slot_buf.copy_(mla.o_proj(chunk)[0])

    return ring.reduce_scatter_ring_streamed(
        rs_out, produce_chunk=_produce_dsa_bf16_chunk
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
        or torch.cuda.is_current_stream_capturing()
    ):
        return None

    comm, ring = _get_tp_comm_and_ring()
    if ring is None or ring.world_size <= 1:
        return None

    shard_rows = int(hidden_states.shape[0])
    hidden_size = int(hidden_states.shape[1])
    full_num_tokens = int(positions.shape[0])
    if (
        shard_rows < _MIN_STREAMED_SHARD_ROWS
        or full_num_tokens != shard_rows * ring.world_size
    ):
        return None

    full_bytes = full_num_tokens * hidden_size * 2
    if not _router_allows_dma(comm, ring, full_bytes, "all_gather"):
        return None

    # Normalize layout/alignment locally instead of branching on rank-local
    # storage properties, keeping collective backend selection lockstep.
    hidden_states = _ensure_dma_aligned(hidden_states)

    attn = layer.self_attn
    from vllm.models.kimi_k3.nvidia.dsa import KimiK3DSAAttention
    from vllm.models.kimi_k3.nvidia.kda import KimiK3DeltaAttention

    if isinstance(attn, KimiK3DeltaAttention):
        return _run_kda_ring_hop(
            attn, hidden_states, comm, ring, shard_rows, full_num_tokens
        )
    if isinstance(attn, KimiK3DSAAttention):
        return _run_dsa_ring_hop(
            attn, hidden_states, positions, comm, ring, shard_rows, full_num_tokens
        )
    return None


def sp_embed_tokens_lossless_rs(
    embed_tokens: torch.nn.Module,
    input_ids: torch.Tensor,
) -> torch.Tensor | None:
    """Compute SP-sharded token embeddings via lossless BF16 reduce-scatter.

    Replaces ``VocabParallelEmbedding`` all-reduce + ``sp_shard`` on large
    prefill batches when ``VLLM_KIMI_K3_RING_HOP_OVERLAP=1``, halving wire
    bytes with 0-ULP bit-exact BF16 output. Never falls back into a lossy
    compressed PCIe DMA reduce-scatter.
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
        or torch.cuda.is_current_stream_capturing()
    ):
        return None

    comm, ring = _get_tp_comm_and_ring()
    tp_size = embed_tokens.tp_size
    router = getattr(comm, "pcie", None) if comm is not None else None
    has_pcie_router = bool(
        ring is not None or (router is not None and getattr(router, "enabled", False))
    )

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
        padded_rows = (
            (int(input_ids.shape[0]) + tp_size - 1) // tp_size
        ) * tp_size
        full_bytes = padded_rows * int(embed_tokens.weight.shape[1]) * 2
        if not _router_allows_dma(comm, ring, full_bytes, "reduce_scatter"):
            return None

    unreduced = embed_tokens.forward_unreduced(input_ids)
    if (
        unreduced.ndim != 2
        or unreduced.dtype != torch.bfloat16
        or not unreduced.is_cuda
    ):
        return None

    sp_pad = (-unreduced.shape[0]) % tp_size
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
