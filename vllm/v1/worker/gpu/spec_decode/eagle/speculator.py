# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch.nn as nn

from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
    build_eagle_draft_vllm_config,
    load_eagle_model,
)
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)


class EagleSpeculator(TargetDependentARSpeculator):
    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        self._draft_vllm_config = build_eagle_draft_vllm_config(self.vllm_config)
        return load_eagle_model(
            target_model,
            self.vllm_config,
            draft_vllm_config=self._draft_vllm_config,
        )
