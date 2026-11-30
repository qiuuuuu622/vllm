# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash's model runner state: the hybrid (KDA + MLA) state, plus the
lifecycle of the specialized decode when `decode_backend=latency_specialized`
selects it."""

from typing import Any

import torch

from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState


def _install_native_deferred_recoverssm(state: Any, language_model: Any) -> None:
    """Install deferred RecoverSSM on GLM-5.3-Flash when native CUDA
    `fused_kda_decode` serves FP32 KDA checkpoints without `specialized_decode`."""
    if state.recoverssm is None or language_model.specialized_decode is not None:
        return
    layers = getattr(getattr(language_model, "model", None), "layers", None)
    if not layers:
        return
    kda_attns = []
    for decoder in layers:
        attn = getattr(decoder, "self_attn", None)
        if attn is None:
            continue
        records = getattr(attn, "recoverssm_records", None)
        if records is None or getattr(attn, "recoverssm_backend", None) != "triton":
            continue
        if (
            getattr(attn, "kda_decode_backend", None) != "native"
            or attn.get_state_dtype()[1] != torch.float32
        ):
            return
        kda_attns.append(attn)
    if not kda_attns:
        return
    from vllm.models.kimi_k3.nvidia.specialized_decode.recoverssm.context import (
        allocate_records,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.recoverssm.state import (
        install_model_state,
    )

    for attn in kda_attns:
        records = attn.recoverssm_records
        rows, heads, window, head_dim = records.correction.shape
        attn.recoverssm_records = allocate_records(
            rows,
            heads,
            window,
            head_dim,
            records.key_gate.dtype,
            records.key_gate.device,
        )
        attn.deferred_recoverssm = True
    install_model_state(state)


class Glm5NextModelState(MambaHybridModelState):
    """Builds the specialized decode once the weights are loaded, and prepares it
    for every bound KV cache (the profiling cache, then the real one)."""

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        if hasattr(model, "get_language_model"):
            model = model.get_language_model()
        self.language_model = model
        if model.specialized_decode_config is not None:
            model.build_specialized_decode()
        else:
            _install_native_deferred_recoverssm(self, model)

    def initialize_kv_cache(self, kv_cache_config, block_tables):
        super().initialize_kv_cache(kv_cache_config, block_tables)
        decode = self.language_model.specialized_decode
        if decode is not None:
            decode.prepare_kv()
