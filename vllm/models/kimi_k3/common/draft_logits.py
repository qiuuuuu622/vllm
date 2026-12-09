# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The logits of the K3 DSpark MLA draft (`nvidia.dspark_mla`): a strategy the
draft model takes at construction, chosen per platform, so the model holds no
platform branch."""

from typing import Any

import torch


class DraftLogits:
    """The stock draft logits: the target's shared lm_head through the draft's
    LogitsProcessor."""

    def bind(self, model: Any) -> None:
        """Prepare the draft model `model`; called by its constructor."""

    def __call__(self, model: Any, hidden_states: torch.Tensor) -> torch.Tensor:
        return model.logits_processor(model.lm_head, hidden_states)


class AmdKernelsDraftLogits(DraftLogits):
    """ROCm: the amd_kernels lm_head GEMM and all-gather exchange
    (`amd.akr_draft.compute_logits`) once the speculator's set-up
    (`amd.akr_draft.setup`) turns it on through the model's `_akr_lmhead` flag;
    the stock logits otherwise and for calls the exchange does not serve."""

    def bind(self, model: Any) -> None:
        model._akr_lmhead = False

    def __call__(self, model: Any, hidden_states: torch.Tensor) -> torch.Tensor:
        if model._akr_lmhead:
            from vllm.models.kimi_k3.amd import akr_draft

            logits = akr_draft.compute_logits(model, hidden_states)
            if logits is not None:
                return logits
        return super().__call__(model, hidden_states)


def platform_draft_logits() -> DraftLogits:
    """The draft logits strategy of the current platform."""
    from vllm.platforms import current_platform

    return AmdKernelsDraftLogits() if current_platform.is_rocm() else DraftLogits()
