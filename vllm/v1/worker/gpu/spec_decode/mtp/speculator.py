# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import torch.nn as nn

from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadataBuilder
from vllm.v1.worker.gpu.cp_utils import prepare_dcp_local_seq_lens
from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
    build_eagle_draft_vllm_config,
    load_eagle_model,
)
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)
from vllm.v1.worker.utils import groups_with_metadata_builders


class MTPSpeculator(TargetDependentARSpeculator):
    share_mtp_topk_indices: bool = False

    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        self._draft_vllm_config = build_eagle_draft_vllm_config(self.vllm_config)
        draft_model = load_eagle_model(
            target_model,
            self.vllm_config,
            draft_vllm_config=self._draft_vllm_config,
        )
        if hasattr(draft_model.model, "set_prefill_rows"):
            # bind before capture; replay reads the indices updated in place
            # by prepare_prefill_inputs, including rejected and padded rows.
            draft_model.model.set_prefill_rows(self.last_token_indices)
        spec_config = self.vllm_config.speculative_config
        draft_hf_config = (
            spec_config.draft_model_config.hf_config
            if spec_config is not None
            else None
        )
        # Detect index_share_for_mtp_iteration. When True, the proposer
        # toggles skip_topk so step 0 computes MTP's own indices and
        # steps 1+ reuse them.
        self.share_mtp_topk_indices = (
            self.vllm_config.parallel_config.prefill_context_parallel_size == 1
            and getattr(draft_hf_config, "index_share_for_mtp_iteration", False)
            and hasattr(draft_model.model, "set_skip_topk")
            and hasattr(draft_model.model, "compact_topk_indices")
        )
        return draft_model

    def on_prefill_begin(self, num_reqs: int) -> None:
        # Step 0 computes its own top-k. Unconditional, so a step that died
        # midway cannot leave reuse mode on.
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(False)

    def on_prefill_end(self, num_reqs: int) -> None:
        # Step 0 (prefill) wrote topk indices for every query token in the
        # multi-token batch. Compact them down to each request's last token so
        # steps 1+ can reuse them from the shared buffer.
        if self.share_mtp_topk_indices and self.last_num_proposed_tokens > 1:
            self.model.model.compact_topk_indices(self.last_token_indices[:num_reqs])

    def on_multi_step_decode_begin(self, num_reqs: int) -> None:
        # Switch to reuse mode so draft steps 1+ skip the indexer op and read
        # the indices that step 0 wrote into the shared buffer.
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(True)

    def on_multi_step_decode_end(self, num_reqs: int) -> None:
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(False)

    def _skip_indexer_group(self, group: Any) -> bool:
        return (
            self.share_mtp_topk_indices
            and bool(group.metadata_builders)
            and isinstance(
                group.get_metadata_builder(), DeepseekV32IndexerMetadataBuilder
            )
        )

    def _map_kernel_block_tables(self) -> None:
        for groups in self.attn_groups:
            for group in groups:
                if self._skip_indexer_group(group):
                    continue
                group.map_to_kernel_block_table(
                    self.block_tables.input_block_tables[group.kv_cache_group_id]
                )

    def _update_draft_decode_metadata(
        self, attn_metadata: dict[str, Any], num_reqs: int
    ) -> None:
        if not self.share_mtp_topk_indices:
            super()._update_draft_decode_metadata(attn_metadata, num_reqs)
            return
        if self.block_tables.cp_size > 1:
            prepare_dcp_local_seq_lens(
                self.input_buffers.dcp_local_seq_lens,
                self.input_buffers.seq_lens,
                num_reqs,
                self.block_tables.cp_size,
                self.block_tables.cp_rank,
                self.block_tables.cp_interleave,
            )
        for groups in self.attn_groups:
            for group in groups_with_metadata_builders(groups):
                if self._skip_indexer_group(group):
                    continue
                group.update_draft_decode_metadata(attn_metadata)
