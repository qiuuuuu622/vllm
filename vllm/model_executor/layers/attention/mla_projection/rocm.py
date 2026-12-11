# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BF16 W_UK / W_UV of `MLAAttention` on ROCm: the gfx950 Triton BMMs and the
block-diagonal `W_UK_T_cat`."""

from typing import TYPE_CHECKING, cast

import torch

from vllm.model_executor.layers.attention.mla_projection.base import MLAProjection
from vllm.model_executor.utils import refill_derived
from vllm.platforms import current_platform
from vllm.v1.attention.ops.rocm_mla_bmm import (
    maybe_rocm_mla_bmm,
    maybe_rocm_mla_wuk_bmm_cat_pe,
    maybe_rocm_mla_wuv_bmm,
)
from vllm.v1.kv_cache_interface import is_quantized_kv_cache

if TYPE_CHECKING:
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention

# On ROCm, folding the RoPE identity into a block-diagonal W_UK_T_cat =
# diag(W_UK_T, I_R) computes [q_nope @ W_UK_T | q_pe] in one BMM launch,
# eliminating the strided q_pe copy kernel before DCP query gather / FP8 quant.
# Cold-cache MI350X benchmarks show a 13.5%-38.1% speedup through B=2048 and
# a compute crossover at B=4096.
_ROCM_MLA_BMM_CAT_MAX_TOKENS = 2048


def mla_bmm(
    lhs: torch.Tensor,
    weight: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """`(N, B, K) @ (N, K, V) -> (N, B, V)` via the gfx950 Triton BMM or
    `torch.bmm`."""
    if not torch.compiler.is_compiling():
        rocm_out = maybe_rocm_mla_bmm(lhs, weight, out=out)
        if rocm_out is not None:
            return rocm_out
    return torch.bmm(lhs, weight) if out is None else torch.bmm(lhs, weight, out=out)


class RocmBf16Projection(MLAProjection):
    """BF16 W_UK / W_UV on ROCm. The gfx950 Triton kernels take the W_UK
    absorption with the RoPE concat, the W_UV up-projection with the
    sigmoid output gate and the plain BMMs where they apply; the absorption
    concatenating in place multiplies the block-diagonal `W_UK_T_cat`."""

    @staticmethod
    def applies(layer: "MLAAttention") -> bool:
        return current_platform.is_rocm() and not (
            layer.is_aiter_triton_fp4_bmm_enabled
            or layer.is_aiter_triton_fp8_bmm_enabled
            or layer.is_amx_bmm_enabled
        )

    def after_weights(self, layer: "MLAAttention") -> None:
        _refill_w_uk_t_cat(layer, cast(torch.Tensor, layer.W_UK_T))

    def absorb_query(
        self,
        layer: "MLAAttention",
        mqa_q: torch.Tensor,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        qrep_decode: bool,
        gather_query: bool,
        out_buf: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        # The gfx950 BMM stands in for every torch.bmm of the absorption.
        return self._absorb(
            layer, mqa_q, q_nope, q_pe, qrep_decode, gather_query, out_buf
        )

    def _bmm(self, lhs: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> None:
        mla_bmm(lhs, weight, out=out)

    def _absorb_concat(
        self,
        layer: "MLAAttention",
        mqa_q: torch.Tensor,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        w_uk_t: torch.Tensor,
        qrep_decode: bool,
        q_cat: torch.Tensor,
    ) -> None:
        if not qrep_decode and maybe_rocm_mla_wuk_bmm_cat_pe(mqa_q, w_uk_t, q_cat):
            return
        N, B, P = q_nope.shape
        w_uk_t_cat = None if qrep_decode else layer.W_UK_T_cat
        if (
            w_uk_t_cat is not None
            and B <= _ROCM_MLA_BMM_CAT_MAX_TOKENS
            and mqa_q.shape == (B, N, P + q_pe.shape[-1])
            and mqa_q.dtype == w_uk_t_cat.dtype
            and mqa_q.stride(-1) == 1
        ):
            mla_bmm(mqa_q.transpose(0, 1), w_uk_t_cat, out=q_cat.transpose(0, 1))
            return
        super()._absorb_concat(layer, mqa_q, q_nope, q_pe, w_uk_t, qrep_decode, q_cat)

    def gated_v_up_proj(
        self,
        layer: "MLAAttention",
        x: torch.Tensor,
        out: torch.Tensor,
        output_gate: torch.Tensor | None,
    ) -> bool:
        return output_gate is not None and maybe_rocm_mla_wuv_bmm(
            x, cast(torch.Tensor, layer.W_UV), out, output_gate=output_gate
        )


def _build_w_uk_t_cat(w_uk_t: torch.Tensor, qk_rope_head_dim: int) -> torch.Tensor:
    """Build block-diagonal (N, P + R, L + R) = diag(W_UK_T, I_R) in hipBLASLt's
    K-contiguous permuted layout `(L + R, N, P + R).permute(1, 2, 0)`."""
    num_heads, nope_dim, lora_rank = w_uk_t.shape
    buf = w_uk_t.new_zeros(
        (lora_rank + qk_rope_head_dim, num_heads, nope_dim + qk_rope_head_dim)
    )
    buf[:lora_rank, :, :nope_dim].copy_(w_uk_t.permute(2, 0, 1))
    buf[lora_rank:, :, nope_dim:].copy_(
        torch.eye(qk_rope_head_dim, dtype=w_uk_t.dtype, device=w_uk_t.device).unsqueeze(
            1
        )
    )
    return buf.permute(1, 2, 0)


def _refill_w_uk_t_cat(layer: "MLAAttention", w_uk_t: torch.Tensor) -> None:
    """Build `W_UK_T_cat` when the absorption concatenates in place."""
    need_cat = layer.impl.dcp_world_size > 1 or (
        is_quantized_kv_cache(layer.kv_cache_dtype)
        and layer.impl.supports_quant_query_input
    )
    if (
        current_platform.is_rocm()
        and need_cat
        and layer.qk_rope_head_dim > 0
        and layer.q_pad_num_heads is None
        and not layer.dcp_q_replicate
        and w_uk_t.dtype in (torch.bfloat16, torch.float16)
        and w_uk_t.device.type != "meta"
    ):
        refill_derived(
            layer, "W_UK_T_cat", _build_w_uk_t_cat(w_uk_t, layer.qk_rope_head_dim)
        )
    else:
        refill_derived(layer, "W_UK_T_cat", None)
