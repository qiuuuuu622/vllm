# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM120 opt-in grouped MXFP8 BMM projection for MLA `W_UK_T` and `W_UV`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.mla_projection.base import (
    MLAProjection,
    _concat_for_dcp,
    _concat_for_quant,
)
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention

logger = init_logger(__name__)

_SM120_MLA_BMM_MXFP8_MIN_M = 1024
_GROUPED_ALIGN = 128


def _pack_batched_bf16_to_mxfp8(weight_n_in_out: torch.Tensor) -> Any:
    """Quantize and pack `(N, K, Out)` BF16 BMM weight into a grouped SM120
    MXFP8 weight (`PackedGroupedMxfp8Weight`) for `[T, N, K] -> [T, N, Out]`."""
    from vllm.model_executor.kernels.linear.mxfp8.b12x_bmm import (
        pack_grouped_mxfp8_weight,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )

    n_groups, in_dim, out_dim = map(int, weight_n_in_out.shape)
    # pack_grouped_mxfp8_weight expects `[G * Out, K]` where group `g` stores
    # `[Out, K]` so `x[t, g, :] @ W_g^T` matches `x[t, g, :] @ weight[g]`.
    w_2d = weight_n_in_out.detach().transpose(1, 2).contiguous().view(
        n_groups * out_dim, in_dim
    )
    w_fp8, w_scale = mxfp8_e4m3_quantize(w_2d)
    return pack_grouped_mxfp8_weight(w_fp8, w_scale, num_groups=n_groups)


class Sm120Mxfp8Projection(MLAProjection):
    """Opt-in SM120 grouped MXFP8 BMM for large-batch MLA `W_UK_T` and `W_UV`.

    Gated on `VLLM_KIMI_K3_MLA_BMM_MXFP8=1` (default OFF). Keeps the BF16
    `W_UK_T` / `W_UV` tensors intact so small-batch decode, CUDA-graph capture,
    and padded/replicated paths stay on stock BF16 `torch.bmm`.
    """

    def __init__(self) -> None:
        self._packed_w_uk: Any = None
        self._packed_w_uv: Any = None

    @staticmethod
    def applies(layer: MLAAttention) -> bool:
        if (
            not envs.VLLM_KIMI_K3_MLA_BMM_MXFP8
            or not current_platform.is_cuda()
            or not current_platform.is_device_capability_family(120)
            or layer.num_heads < 2
            or layer.qk_nope_head_dim % _GROUPED_ALIGN != 0
            or layer.kv_lora_rank % _GROUPED_ALIGN != 0
            or layer.v_head_dim % _GROUPED_ALIGN != 0
        ):
            return False
        from vllm.model_executor.kernels.linear.mxfp8.b12x_bmm import (
            is_grouped_b12x_mxfp8_supported,
        )

        return is_grouped_b12x_mxfp8_supported()

    def after_weights(self, layer: MLAAttention) -> None:
        self._packed_w_uk = None
        self._packed_w_uv = None
        w_uk_t = getattr(layer, "W_UK_T", None)
        w_uv = getattr(layer, "W_UV", None)
        if not (
            isinstance(w_uk_t, torch.Tensor)
            and isinstance(w_uv, torch.Tensor)
            and w_uk_t.is_cuda
            and w_uv.is_cuda
            and w_uk_t.ndim == 3
            and w_uv.ndim == 3
            and w_uk_t.dtype == torch.bfloat16
            and w_uv.dtype == torch.bfloat16
        ):
            return
        self._packed_w_uk = _pack_batched_bf16_to_mxfp8(w_uk_t)
        self._packed_w_uv = _pack_batched_bf16_to_mxfp8(w_uv)
        logger.info_once(
            "Enabled SM120 grouped MXFP8 MLA BMM (W_UK_T=%s, W_UV=%s, min_m=%d).",
            tuple(w_uk_t.shape),
            tuple(w_uv.shape),
            _SM120_MLA_BMM_MXFP8_MIN_M,
        )

    def _can_run(self, x: torch.Tensor, packed: Any) -> bool:
        return (
            packed is not None
            and envs.VLLM_KIMI_K3_MLA_BMM_MXFP8
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.shape[0] >= _SM120_MLA_BMM_MXFP8_MIN_M
            and not torch.compiler.is_compiling()
            and not torch.cuda.is_current_stream_capturing()
            and not envs.VLLM_BATCH_INVARIANT
        )

    def absorb_query(
        self,
        layer: MLAAttention,
        mqa_q: torch.Tensor,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        qrep_decode: bool,
        gather_query: bool,
        out_buf: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if (
            qrep_decode
            or layer.q_pad_num_heads is not None
            or not self._can_run(mqa_q, self._packed_w_uk)
        ):
            return super().absorb_query(
                layer, mqa_q, q_nope, q_pe, qrep_decode, gather_query, out_buf
            )
        from vllm.model_executor.kernels.linear.mxfp8.b12x_bmm import (
            try_cublas_grouped_mxfp8_bmm,
        )

        B, N, _ = mqa_q.shape
        P = layer.qk_nope_head_dim
        L = layer.kv_lora_rank
        R = q_pe.shape[-1]
        q_nope_bnp = mqa_q[..., :P]
        if R > 0 and (
            out_buf is not None
            or _concat_for_quant(layer)
            or _concat_for_dcp(layer, gather_query)
        ):
            res = try_cublas_grouped_mxfp8_bmm(self._packed_w_uk, q_nope_bnp)
            if res is None:
                return super().absorb_query(
                    layer, mqa_q, q_nope, q_pe, qrep_decode, gather_query, out_buf
                )
            q_cat = out_buf if out_buf is not None else mqa_q.new_empty((B, N, L + R))
            q_cat[..., :L].copy_(res)
            q_cat[..., L:].copy_(q_pe)
            return q_cat, q_pe[..., :0]
        ql_nope = try_cublas_grouped_mxfp8_bmm(
            self._packed_w_uk, q_nope_bnp, out=out_buf
        )
        if ql_nope is None:
            return super().absorb_query(
                layer, mqa_q, q_nope, q_pe, qrep_decode, gather_query, out_buf
            )
        return ql_nope, q_pe

    def v_up_proj(
        self,
        layer: MLAAttention,
        x_bnl: torch.Tensor,
        out: torch.Tensor,
    ) -> bool:
        if not self._can_run(x_bnl, self._packed_w_uv):
            return False
        from vllm.model_executor.kernels.linear.mxfp8.b12x_bmm import (
            try_cublas_grouped_mxfp8_bmm,
        )

        return (
            try_cublas_grouped_mxfp8_bmm(self._packed_w_uv, x_bnl, out=out) is not None
        )
