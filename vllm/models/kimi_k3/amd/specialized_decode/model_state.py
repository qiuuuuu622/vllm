# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3's model runner state on ROCm: the hybrid (KDA + MLA) state, plus the
lifecycle of the specialized decode when `decode_backend=latency_specialized`
selects it."""

from typing import Any

from vllm.models.kimi_k3.amd.kda_recoverssm import (
    ROCmDeferredRecoverSSMState,
    model_uses_deferred_recoverssm,
)
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState


class KimiK3ModelState(MambaHybridModelState):
    """Builds the specialized decode once the weights are loaded, and prepares it
    for every bound KV cache (the CUDA-graph memory-profiling cache, then the real
    one). Also upgrades RecoverSSM state to deferred replay when ROCm KDA layers
    have fused deferred RecoverSSM active."""

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        if hasattr(model, "get_language_model"):
            model = model.get_language_model()
        self.language_model = model
        if self.recoverssm is not None and model_uses_deferred_recoverssm(model):
            self.recoverssm = ROCmDeferredRecoverSSMState(
                self.max_num_reqs, self.device
            )
        if model.specialized_decode_config is not None:
            model.build_specialized_decode()

    def add_request(self, req_index: int, new_req_data: Any) -> None:
        super().add_request(req_index, new_req_data)
        if isinstance(self.recoverssm, ROCmDeferredRecoverSSMState):
            self.recoverssm.add_request(req_index)

    def prepare_attn(
        self,
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata=None,
    ) -> dict[str, Any]:
        if isinstance(self.recoverssm, ROCmDeferredRecoverSSMState):
            self.recoverssm.bind(
                attn_groups, None if for_capture else input_batch.idx_mapping
            )
        return super().prepare_attn(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture=for_capture,
            ubatch_idx=ubatch_idx,
            model_specific_attn_metadata=model_specific_attn_metadata,
        )

    def initialize_kv_cache(self, kv_cache_config, block_tables):
        super().initialize_kv_cache(kv_cache_config, block_tables)
        decode = self.language_model.specialized_decode
        if decode is not None:
            decode.prepare_kv()
