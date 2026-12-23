# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ModelRunner integration for Pure-TP vocab-sharded verify."""

from typing import TYPE_CHECKING, Any

import numpy as np
import torch

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed.communication_op import tensor_model_parallel_all_gather
from vllm.distributed.parallel_state import get_tp_group
from vllm.v1.core.sched.output import GrammarOutput
from vllm.v1.worker.gpu.input_batch import InputBatch, get_num_sampled_and_rejected
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
    RejectionSampler,
    gather_draft_sampled,
)
from vllm.v1.worker.gpu.spec_decode.vocab_shard_topp import (
    TPVocabShardCollective,
    VocabShardCollective,
)
from vllm.v1.worker.gpu.spec_decode.vocab_shard_verify import (
    VocabShardLayout,
    resolve_vocab_shard_layout,
    vocab_sharded_rejection_sample,
    vocab_sharded_sample,
)

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.sample.sampler import Sampler


def resolve_dspark_vocab_shard_layout(
    vllm_config: VllmConfig,
    target_model: Any,
    speculator: Any | None,
    *,
    vocab_size: int | None = None,
    tp_rank: int | None = None,
    tp_size: int | None = None,
) -> VocabShardLayout | None:
    """Return shared `VocabShardLayout` when `VLLM_DSPARK_VOCAB_SHARDED_VERIFY=1` applies."""
    if not envs.VLLM_DSPARK_VOCAB_SHARDED_VERIFY:
        return None
    if vllm_config.parallel_config.prefill_context_parallel_size != 1:
        return None
    if getattr(vllm_config, "watermark_config", None) is not None:
        return None
    if tp_rank is None or tp_size is None:
        tp_group = get_tp_group()
        tp_rank = tp_group.rank_in_group
        tp_size = tp_group.world_size
    if tp_size <= 1:
        return None
    if vocab_size is None:
        vocab_size = int(vllm_config.model_config.get_vocab_size())

    target_layout = resolve_vocab_shard_layout(
        target_model, vocab_size, tp_rank, tp_size
    )
    if target_layout is None:
        return None

    if speculator is None:
        return target_layout

    # If a DraftModelSpeculator with draft_logits is active, verify its draft
    # model shares the exact same vocab shard geometry and supports vocab-sharded
    # sequential Markov drafting (or uses greedy one-hot drafting).
    use_draft_logits = bool(getattr(speculator, "use_draft_logits", False))
    if not use_draft_logits:
        return target_layout

    draft_model = getattr(speculator, "model", None)
    if draft_model is None:
        return None
    if getattr(speculator, "_d2t_scatter_index", None) is not None:
        return None
    if getattr(speculator, "_draft_topk", None) is not None:
        return None
    if getattr(speculator, "use_acceptance_estimator", False):
        return None
    if getattr(speculator, "draft_watermarker", None) is not None:
        return None
    if hasattr(draft_model, "sample_sequential") or hasattr(
        draft_model, "apply_output_logit_transform"
    ):
        return None
    markov_w2_fn = getattr(draft_model, "markov_bias_weight", None)
    if markov_w2_fn is None or markov_w2_fn() is None:
        return None
    draft_layout = resolve_vocab_shard_layout(draft_model, vocab_size, tp_rank, tp_size)
    if draft_layout != target_layout:
        return None
    return target_layout


def vocab_sharded_verify_enabled(
    vllm_config: VllmConfig,
    target_model: Any,
    speculator: Any | None = None,
) -> bool:
    """Whether Pure-TP vocab-sharded verification is active for this engine."""
    return (
        resolve_dspark_vocab_shard_layout(vllm_config, target_model, speculator)
        is not None
    )


class VocabShardedVerifier:
    """Coordinates vocab-sharded verify/sampling with lossless full-vocab fallback."""

    def __init__(
        self,
        layout: VocabShardLayout,
        collective: VocabShardCollective | None = None,
    ) -> None:
        self.layout = layout
        self.collective: VocabShardCollective = (
            TPVocabShardCollective() if collective is None else collective
        )

    def can_verify_step(
        self,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
        masked_token_ids: torch.Tensor | None,
        sampler: "Sampler",
        rejection_sampler: RejectionSampler | None,
    ) -> bool:
        """Zero-sync host check for whether this step can stay vocab-sharded."""
        if grammar_output is not None or masked_token_ids is not None:
            return False
        if (
            sampler.compute_nans
            or sampler.return_sampling_mask
            or sampler.trace_replay_state is not None
            or len(sampler.logits_processors) != 3
        ):
            return False
        idx_np = input_batch.idx_mapping_np
        if sampler.get_logprobs_dims(idx_np) is not None:
            return False
        logit_bias_state: Any
        penalties_state: Any
        bad_words_state: Any
        logit_bias_state, penalties_state, bad_words_state = sampler.logits_processors
        if (
            np.any(penalties_state.use_penalty[idx_np])
            or np.any(logit_bias_state.use_logit_bias[idx_np])
            or np.any(bad_words_state.num_bad_words.np[idx_np] > 0)
            or (
                sampler.thinking_budget_state.enabled
                and np.any(sampler.thinking_budget_state.use_thinking_budget[idx_np])
            )
        ):
            return False
        states = sampler.sampling_states
        if np.any(states.min_p.np[idx_np] != 0.0) or np.any(
            states.top_k.np[idx_np] != self.layout.vocab_size
        ):
            return False
        return not (
            input_batch.num_draft_tokens > 0
            and rejection_sampler is not None
            and (
                rejection_sampler.watermark_key is not None
                or rejection_sampler.fly_window_size > 0
                or getattr(rejection_sampler, "typical_kappa", 0.0) > 1.0
                or rejection_sampler.synthetic_conditional_rates is not None
            )
        )

    def _gather_full_logits(self, local_logits: torch.Tensor) -> torch.Tensor:
        gathered = tensor_model_parallel_all_gather(local_logits.contiguous(), dim=-1)
        return gathered[..., : self.layout.vocab_size]

    def _materialize_full_draft_logits(
        self,
        draft_logits: DraftLogitsCache | None,
        input_batch: InputBatch,
    ) -> DraftLogitsCache | None:
        if draft_logits is None or not draft_logits.is_vocab_sharded:
            return draft_logits
        req_slots = input_batch.idx_mapping.to(torch.int64)
        local_rows = draft_logits.values.index_select(0, req_slots).contiguous()
        full_rows = tensor_model_parallel_all_gather(local_rows, dim=-1)[
            ..., : self.layout.vocab_size
        ]
        # Build a lightweight batch-indexed view for full-vocab RejectionSampler.
        view = object.__new__(DraftLogitsCache)
        view.values = full_rows
        row_mapping = torch.full(
            (draft_logits.values.shape[0],),
            -1,
            dtype=torch.int32,
            device=full_rows.device,
        )
        row_mapping.index_copy_(
            0,
            req_slots,
            torch.arange(
                req_slots.shape[0], dtype=torch.int32, device=full_rows.device
            ),
        )
        view.row_mapping = row_mapping
        view.inverse_row_mapping = req_slots.to(torch.int32)
        view.is_vocab_sharded = False
        view.vocab_start = 0
        view.valid_vocab_width = self.layout.vocab_size
        return view

    def sample(
        self,
        model: Any,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
        masked_token_ids: torch.Tensor | None,
        structured_outputs_worker: Any,
        sampler: "Sampler",
        rejection_sampler: RejectionSampler | None,
        draft_logits: DraftLogitsCache | None,
    ) -> SamplerOutput:
        """Run vocab-sharded sampling/verification, or lossless full-vocab fallback."""
        sample_hidden_states = hidden_states[input_batch.logits_indices]
        local_logits = model.compute_logits_local(sample_hidden_states)

        if not self.can_verify_step(
            input_batch, grammar_output, masked_token_ids, sampler, rejection_sampler
        ):
            logits = self._gather_full_logits(local_logits)
            if masked_token_ids is not None:
                logits.index_fill_(-1, masked_token_ids, float("-inf"))
            if grammar_output is not None and logits.shape[0] > 0:
                structured_outputs_worker.apply_grammar_bitmask(
                    logits,
                    input_batch,
                    grammar_output.structured_output_request_ids,
                    grammar_output.grammar_bitmask,
                )
            if input_batch.num_draft_tokens == 0 or rejection_sampler is None:
                return sampler(logits, input_batch)
            full_draft = self._materialize_full_draft_logits(draft_logits, input_batch)
            return rejection_sampler(logits, input_batch, full_draft)

        states = sampler.sampling_states
        idx_np = input_batch.idx_mapping_np
        need_top_p = bool(
            np.any(
                (states.temperature.np[idx_np] != 0.0) & (states.top_p.np[idx_np] < 1.0)
            )
        )
        if input_batch.num_draft_tokens == 0 or rejection_sampler is None:
            pos = input_batch.positions[input_batch.logits_indices]
            sampled_1d, _ = vocab_sharded_sample(
                local_logits=local_logits,
                idx_mapping=input_batch.idx_mapping,
                pos=pos,
                temperature=states.temperature.gpu,
                seeds=states.seeds.gpu,
                layout=self.layout,
                collective=self.collective,
                top_p=states.top_p.gpu if need_top_p else None,
                use_fp64=sampler.use_fp64_gumbel,
                need_top_p=need_top_p,
                sync_free_top_p=True,
            )
            num_sampled, num_rejected = get_num_sampled_and_rejected(
                input_batch.seq_lens.new_ones(input_batch.num_reqs),
                input_batch.seq_lens,
                input_batch.cu_num_logits,
                input_batch.idx_mapping,
                sampler.req_states.prefill_len.gpu,
            )
            return SamplerOutput(
                sampled_token_ids=sampled_1d.view(-1, 1),
                logprobs_tensors=None,
                num_nans=None,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
            )

        draft_sampled, pos = gather_draft_sampled(
            input_batch.input_ids,
            input_batch.positions,
            input_batch.logits_indices,
            input_batch.expanded_idx_mapping,
            input_batch.expanded_local_pos,
            sampler.req_states.prefill_len.gpu,
        )
        res = vocab_sharded_rejection_sample(
            local_target_logits=local_logits,
            draft_logits_cache=draft_logits,
            draft_sampled=draft_sampled,
            cu_num_logits=input_batch.cu_num_logits,
            pos=pos,
            idx_mapping=input_batch.idx_mapping,
            expanded_idx_mapping=input_batch.expanded_idx_mapping,
            expanded_local_pos=input_batch.expanded_local_pos,
            temperature=states.temperature.gpu,
            seeds=states.seeds.gpu,
            num_speculative_steps=rejection_sampler.num_speculative_steps,
            layout=self.layout,
            collective=self.collective,
            top_p=states.top_p.gpu if need_top_p else None,
            draft_temperature=states.draft_temperature.gpu,
            use_block_verification=rejection_sampler.use_block_verification,
            use_fp64=sampler.use_fp64_gumbel,
            need_top_p=need_top_p,
            sync_free_top_p=True,
        )
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            res.num_sampled,
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            sampler.req_states.prefill_len.gpu,
        )
        return SamplerOutput(
            sampled_token_ids=res.sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )
