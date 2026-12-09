# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3's model runner state on ROCm: the hybrid (KDA + MLA) state, plus the
lifecycle of the specialized decode when `decode_backend=latency_specialized`
selects it."""

from typing import Any

import numpy as np
import torch

from vllm.models.kimi_k3.amd.kda_recoverssm import (
    ROCmDeferredRecoverSSMState,
    compute_pre_step_precopy_mask,
    model_uses_deferred_recoverssm,
)
from vllm.triton_utils import triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.mamba_utils import preprocess_mamba_align_fused_kernel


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

    def _recoverssm_spec_mask_np(self, input_batch) -> np.ndarray:
        """Boolean mask over active rows ``[0, input_batch.num_reqs)`` that run
        through RecoverSSM speculative decode (matching
        ``MambaHybridModelState.prepare_attn``)."""
        is_prefilling_np = input_batch.is_prefilling_np
        if input_batch.prefill_runs_as_decode_np is not None:
            is_prefilling_np = is_prefilling_np & ~input_batch.prefill_runs_as_decode_np
        return (
            ~is_prefilling_np
            & (input_batch.num_scheduled_tokens > 0)
            & (input_batch.num_scheduled_tokens <= self.num_speculative_tokens + 1)
        )

    def _aligned_state_seq_lens(
        self,
        input_batch,
        num_reqs: int,
        *,
        for_capture: bool,
    ) -> torch.Tensor:
        seq_lens = super()._aligned_state_seq_lens(
            input_batch, num_reqs, for_capture=for_capture
        )
        if for_capture or self.recoverssm is None or input_batch.num_reqs == 0:
            return seq_lens
        is_spec_np = self._recoverssm_spec_mask_np(input_batch)
        if not bool(is_spec_np.any()):
            return seq_lens
        q_lens = (
            input_batch.query_start_loc[1 : num_reqs + 1]
            - input_batch.query_start_loc[:num_reqs]
        )
        pre_step_seq_lens = (seq_lens[:num_reqs] - q_lens).clamp(min=0) + 1
        if bool(is_spec_np.all()):
            # Padded trailing rows have seq_len==0 and q_len==0 -> 1 -> slot 0,
            # matching (0 - 1) // B clamped to 0 without an extra H2D mask copy.
            return pre_step_seq_lens
        mask_np = np.zeros(num_reqs, dtype=np.bool_)
        mask_np[: input_batch.num_reqs] = is_spec_np
        spec_mask_gpu = async_tensor_h2d(mask_np, device=seq_lens.device)
        return torch.where(spec_mask_gpu, pre_step_seq_lens, seq_lens[:num_reqs])

    def preprocess_state(
        self,
        input_batch,
        block_tables,
        kv_cache_config,
        num_computed_tokens: torch.Tensor,
    ) -> None:
        """Under ROCm RecoverSSM + prefix caching, verify rows run in their
        pre-step block ``num_computed // block_size`` (matching
        ``_aligned_state_seq_lens`` and ``KimiK3ROCmKDAMetadataBuilder``), so
        precopy is only needed when a request starts on an exact committed
        block boundary (``c_gpu % B == 0``) or on non-spec prefill rows."""
        if not self.prefix_caching or self.recoverssm is None:
            super().preprocess_state(
                input_batch, block_tables, kv_cache_config, num_computed_tokens
            )
            return
        num_reqs = input_batch.num_reqs
        if num_reqs == 0:
            return
        ctx = self._mamba_ctx
        assert ctx is not None

        is_recoverssm_spec_np = self._recoverssm_spec_mask_np(input_batch)
        all_pre_step = bool(is_recoverssm_spec_np.all())
        any_pre_step = all_pre_step or bool(is_recoverssm_spec_np.any())
        pre_step_mask_gpu = (
            async_tensor_h2d(is_recoverssm_spec_np, device=self.device)
            if any_pre_step and not all_pre_step
            else None
        )

        block = 256
        grid = (triton.cdiv(num_reqs, block),)
        preprocess_mamba_align_fused_kernel[grid](
            input_batch.idx_mapping,
            self._mamba_state_idx_gpu,
            num_computed_tokens,
            input_batch.query_start_loc,
            self.num_accepted_tokens_gpu,
            self._mamba_src_col_gpu,
            self._mamba_src_off_gpu,
            num_reqs,
            BLOCK_SIZE=block,
            MAMBA_BLOCK_SIZE=ctx.block_size,
            ALL_PRE_STEP_SLOT=all_pre_step,
            HAS_PRE_STEP_SLOT_MASK=pre_step_mask_gpu is not None,
            pre_step_slot_mask_ptr=pre_step_mask_gpu,
        )

        max_in_flight_steps = max(
            getattr(getattr(self, "vllm_config", None), "max_concurrent_batches", 2)
            - 1,
            0,
        )
        pre_step_cand = compute_pre_step_precopy_mask(
            input_batch.num_computed_tokens_np[:num_reqs],
            ctx.block_size,
            self.num_speculative_tokens,
            max_in_flight_steps=max_in_flight_steps,
        )
        cand_mask = (~is_recoverssm_spec_np) | pre_step_cand
        if not bool(cand_mask.any()):
            return
        if bool(cand_mask.all()):
            ctx.run_fused_precopy(
                num_reqs,
                self._mamba_state_idx_gpu,
                self._mamba_src_col_gpu,
                self._mamba_src_off_gpu,
                input_batch.idx_mapping,
            )
            return
        cand_idx_mapping = async_tensor_h2d(
            input_batch.idx_mapping_np[cand_mask],
            device=self.device,
            dtype=input_batch.idx_mapping.dtype,
        )
        ctx.run_fused_precopy(
            int(cand_mask.sum()),
            self._mamba_state_idx_gpu,
            self._mamba_src_col_gpu,
            self._mamba_src_off_gpu,
            cand_idx_mapping,
        )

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
