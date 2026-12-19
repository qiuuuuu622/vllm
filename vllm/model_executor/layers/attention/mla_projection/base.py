# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`MLAProjection`: the fork's steps on the W_UK / W_UV path of `MLAAttention`."""

from typing import TYPE_CHECKING, cast

import torch

from vllm.distributed.parallel_state import get_dcp_group
from vllm.model_executor.layers.attention.attention import (
    set_default_quant_scales,
    should_load_quant_weights,
)
from vllm.model_executor.layers.quantization import resolve_quant_method
from vllm.model_executor.utils import is_weights_pre_processed, replace_parameter
from vllm.v1.attention.backend import MLAAttentionImpl
from vllm.v1.kv_cache_interface import is_quantized_kv_cache

if TYPE_CHECKING:
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention


class MLAProjection:
    """Steps the fork adds to the stock W_UK / W_UV code of `MLAAttention`.

    The layer calls them at the edges of its weight processing, query
    absorption and V up-projection; a neutral result (False, None) keeps the
    stock code. This default adopts weights pre-processed by another worker,
    applies the backend's latent rotation and, ahead of a DCP query gather
    or into a caller's buffer, absorbs the BF16 query with its RoPE part
    concatenated in place. Subclasses add platform kernels; a model takes
    over DCP decode steps by wrapping the selected projection through
    `projection_factory`.
    """

    @staticmethod
    def applies(layer: "MLAAttention") -> bool:
        """Whether the registry picks this projection for `layer`."""
        return True

    # Weights

    def restore_weights(self, layer: "MLAAttention") -> bool:
        """Adopt the pre-processed `W_UK_T` / `W_UV` of the IPC weight cache
        and derive the rest from them; False builds the weights from
        `kv_b_proj`."""
        if not (
            is_weights_pre_processed()
            and hasattr(layer, "W_UK_T")
            and hasattr(layer, "W_UV")
            and not layer.W_UK_T.is_meta
            and not layer.W_UV.is_meta
        ):
            return False
        w_uk_t = cast(torch.Tensor, layer.W_UK_T)
        w_uv = cast(torch.Tensor, layer.W_UV)
        dcp_manager = layer.dcp_manager
        if layer.dcp_q_replicate and layer.W_UK_T_dcp_qrep is None:
            replace_parameter(
                layer,
                "W_UK_T_dcp_qrep",
                get_dcp_group().all_gather(w_uk_t.contiguous(), dim=0),
            )
        if (
            dcp_manager is not None
            and dcp_manager.v_up_proj_combine is not None
            and layer.W_UV_dcp is None
        ):
            replace_parameter(
                layer, "W_UV_dcp", get_dcp_group().all_gather(w_uv.contiguous(), dim=0)
            )
        self.after_weights(layer)
        quant_method = (
            resolve_quant_method(layer.quant_config, layer, prefix=layer.layer_name)
            if layer.quant_config
            else None
        )
        if not should_load_quant_weights(quant_method):
            set_default_quant_scales(layer, register_buffer=False)
        return True

    def rotate_latent(
        self, layer: "MLAAttention", w_uk: torch.Tensor, w_uv: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotate `w_uk` [L, N, P] and `w_uv` [L, N, V] by the backend's latent
        rotation R: scores and outputs see the cached latent through them,
        so rotating both keeps q.k and the value projection unchanged for
        latents cached as kv @ R."""
        rotation = cast(MLAAttentionImpl, layer.impl).latent_rotation(w_uk.device)
        if rotation is None:
            return w_uk, w_uv
        return (
            torch.einsum("lnp,lm->mnp", w_uk.float(), rotation).to(w_uk.dtype),
            torch.einsum("lnv,lm->mnv", w_uv.float(), rotation).to(w_uv.dtype),
        )

    def after_weights(self, layer: "MLAAttention") -> None:
        """Derive tensors from the layer's built or restored weights."""

    # Query: (B, N, P + R) -> (B, N, L + R)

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
        """Absorb W_UK into the BF16 query `q_nope` (N, B, P) where the fork
        departs from the stock BMM: into `out_buf`, or with the RoPE part
        concatenated in place ahead of the DCP query gather. Returns the
        token-major latent query and the RoPE part still to append, or None
        for the stock path."""
        if layer.q_pad_num_heads is not None or not (
            out_buf is not None
            or (q_pe.shape[-1] > 0 and _concat_for_dcp(layer, gather_query))
        ):
            return None
        return self._absorb(
            layer, mqa_q, q_nope, q_pe, qrep_decode, gather_query, out_buf
        )

    def _absorb(
        self,
        layer: "MLAAttention",
        mqa_q: torch.Tensor,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        qrep_decode: bool,
        gather_query: bool,
        out_buf: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N, B, _ = q_nope.shape
        w_uk_t = layer.W_UK_T_dcp_qrep if qrep_decode else layer.W_UK_T
        assert w_uk_t is not None
        L = w_uk_t.shape[-1]
        if layer.q_pad_num_heads is not None:
            ql_nope = q_nope.new_empty((layer.q_pad_num_heads, B, L))
            ql_nope.resize_((N, B, L))
            # Multiply (N, B, P) x (N, P, L) -> (N, B, L)
            self._bmm(q_nope, w_uk_t, ql_nope)
            # Convert from (N, B, L) to (B, N, L)
            return ql_nope.transpose(0, 1), q_pe
        R = q_pe.shape[-1]
        if R > 0 and (
            out_buf is not None
            or _concat_for_quant(layer)
            or _concat_for_dcp(layer, gather_query)
        ):
            # Concatenate in place: the BMM writes the NoPE columns of the
            # token-major (B, N, L + R) query and the RoPE part lands beside
            # it, avoiding a full (L + R) torch.cat copy.
            q_cat = out_buf if out_buf is not None else q_nope.new_empty((B, N, L + R))
            self._absorb_concat(layer, mqa_q, q_nope, q_pe, w_uk_t, qrep_decode, q_cat)
            return q_cat, q_pe[..., :0]
        ql_nope = out_buf if out_buf is not None else q_nope.new_empty((B, N, L))
        self._bmm(q_nope, w_uk_t, ql_nope.transpose(0, 1))
        return ql_nope, q_pe

    def _bmm(self, lhs: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> None:
        torch.bmm(lhs, weight, out=out)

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
        L = w_uk_t.shape[-1]
        self._bmm(q_nope, w_uk_t, q_cat[..., :L].transpose(0, 1))
        q_cat[..., L:].copy_(q_pe)

    # Output: (B, N, L) -> (B, N, V)

    def gated_v_up_proj(
        self,
        layer: "MLAAttention",
        x: torch.Tensor,
        out: torch.Tensor,
        output_gate: torch.Tensor | None,
    ) -> bool:
        """`out` (B, N, V) = sigmoid(`output_gate`) * (`x` (N, B, L) @ W_UV) in
        one kernel; False leaves the stock up-projection to run."""
        return False

    def v_up_proj(
        self,
        layer: "MLAAttention",
        x_bnl: torch.Tensor,
        out: torch.Tensor,
    ) -> bool:
        """Token-major `out` (B, N, V) = `x_bnl` (B, N, L) @ W_UV; False leaves
        the stock BMM up-projection to run."""
        return False

    # DCP decode a model's kernels take over

    def kv_cache_written(self) -> bool:
        """Whether this pass's KV records are already in the cache."""
        return False

    def take_decode_query(self, num_tokens: int) -> torch.Tensor | None:
        """A gathered latent query (rows, heads, L + R) computed ahead of the
        layer for this pass, consumed by the call."""
        return None

    def v_up_proj_combine(
        self,
        layer: "MLAAttention",
        attn_out: torch.Tensor,
        lse: torch.Tensor,
        out: torch.Tensor,
        seq_lens: torch.Tensor | None,
        query_start_loc: torch.Tensor,
    ) -> bool:
        """DCP LSE combine fused with W_UV into `out` (B, N * V) of a decode
        step; False leaves the step to the stock combine."""
        return False


def concat_query(mqa_q: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Append the RoPE part to the latent query; without one (a NoPE model,
    a query concatenated in place) the query needs no copy."""
    ql_nope, q_pe = mqa_q
    return ql_nope.contiguous() if q_pe.shape[-1] == 0 else torch.cat(mqa_q, dim=-1)


def _concat_for_quant(layer: "MLAAttention") -> bool:
    # The backend quantizes the concatenated query to FP8.
    return (
        is_quantized_kv_cache(layer.kv_cache_dtype)
        and layer.impl.supports_quant_query_input
    )


def _concat_for_dcp(layer: "MLAAttention", gather_query: bool) -> bool:
    # `MLAAttention._prepare_mqa_query` concatenates the query to DCP-gather it.
    impl = layer.impl
    return (
        gather_query
        and impl.dcp_world_size > 1
        and (not layer.use_pcp or impl.dcp_world_size > impl.pcp_world_size)
    )
