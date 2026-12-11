# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""amd_kernels on the MLA side of a Kimi-K3.1 DSA layer (see `akr_dsa`)."""

from typing import TYPE_CHECKING, Any

import torch

from vllm.model_executor.layers.attention.mla_projection import (
    MLAProjection,
    MLAProjectionFactory,
    select_mla_projection,
)
from vllm.models.kimi_k3.amd import akr_dsa

if TYPE_CHECKING:
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention
    from vllm.models.kimi_k3.amd.dsa import _MSState


class AkrProjection(MLAProjection):
    """The layer's own projection, plus the amd_kernels DCP decode: the KV
    records the PROLOGUE inserted, the latent query QGATHER gathered and the
    COMBINE kernel (LSE combine + W_UV + reduce-scatter + the aux-stream
    gate). Holds the per-layer AKR state: the multi-stream hand-offs and the
    transposed W_UV of all heads."""

    def __init__(
        self,
        base: MLAProjection,
        wrapper: Any,
        ms_state: "_MSState | None",
    ) -> None:
        self.base = base
        # The DSA MLA wrapper: the kernels' weights are built from its linears.
        self.wrapper = wrapper
        self.ms_state = ms_state
        self.w_uv_t: torch.Tensor | None = None

    def restore_weights(self, layer: "MLAAttention") -> bool:
        return self.base.restore_weights(layer)

    def rotate_latent(
        self, layer: "MLAAttention", w_uk: torch.Tensor, w_uv: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.base.rotate_latent(layer, w_uk, w_uv)

    def after_weights(self, layer: "MLAAttention") -> None:
        self.base.after_weights(layer)
        if not any(akr_dsa.on(name) for name in akr_dsa.SWITCHES):
            return
        lw = akr_dsa.build_weights(self.wrapper)
        self.wrapper.akr_w = lw
        self.w_uv_t = lw.w_uv_t
        akr_dsa.warm_up(self.wrapper, lw)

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
        return self.base.absorb_query(
            layer, mqa_q, q_nope, q_pe, qrep_decode, gather_query, out_buf
        )

    def gated_v_up_proj(
        self,
        layer: "MLAAttention",
        x: torch.Tensor,
        out: torch.Tensor,
        output_gate: torch.Tensor | None,
    ) -> bool:
        return self.base.gated_v_up_proj(layer, x, out, output_gate)

    def kv_cache_written(self) -> bool:
        # amd_kernels prologue already inserted this pass's KV records
        return self.ms_state is not None and self.ms_state.skip_kv_update

    def take_decode_query(self, num_tokens: int) -> torch.Tensor | None:
        st = self.ms_state
        if st is None or st.q_lat is None:
            return None
        q_lat = st.q_lat[:num_tokens]
        st.q_lat = None
        return q_lat

    def v_up_proj_combine(
        self,
        layer: "MLAAttention",
        attn_out: torch.Tensor,
        lse: torch.Tensor,
        out: torch.Tensor,
        seq_lens: torch.Tensor | None,
        query_start_loc: torch.Tensor,
    ) -> bool:
        out3d = out.view(-1, layer.num_heads, layer.v_head_dim)
        return akr_dsa.combine(
            self.w_uv_t, self.ms_state, attn_out, lse, out3d, seq_lens, query_start_loc
        )


def akr_projection_factory(
    wrapper: Any, ms_state: "_MSState | None"
) -> MLAProjectionFactory:
    """`projection_factory` of a Kimi-K3.1 DSA MLA layer: wraps the layer's
    registered projection and hands the ROCm sparse MLA backend its DSA
    decode inputs."""

    def make(layer: "MLAAttention") -> MLAProjection:
        # The backend module probes the ROCm device on import.
        from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
            ROCMAiterMLASparseImpl,
        )

        if isinstance(layer.impl, ROCMAiterMLASparseImpl):
            layer.impl.bind_dsa_decode(ms_state, akr_dsa)
        return AkrProjection(select_mla_projection(layer), wrapper, ms_state)

    return make
