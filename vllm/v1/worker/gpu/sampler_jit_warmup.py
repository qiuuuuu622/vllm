# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Startup warmup for vocab-sharded Top-P and speculative sampler Triton kernels."""

from __future__ import annotations

from typing import Any

import torch


class _LoopbackVocabShardCollective:
    """Single-rank zero-communication collective matching `VocabShardCollective`.

    Replicates the local rank's tensor across `tp_size` synthetic shards so
    vocab-sharded Top-P and speculative rejection Triton kernels compile locally
    on every rank without issuing NCCL collectives during warmup.
    """

    def __init__(self, tp_rank: int, tp_size: int) -> None:
        self.tp_rank = tp_rank
        self.tp_size = max(1, tp_size)

    def all_gather(self, tensor: torch.Tensor) -> torch.Tensor:
        expanded = tensor.contiguous().unsqueeze(0)
        return expanded.expand(self.tp_size, *tensor.shape).clone()

    def all_reduce_sum(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.contiguous() * float(self.tp_size)


def warm_vocab_sharded_and_stochastic_samplers(model_runner: Any) -> int:
    """Compile stochastic Top-P, Gumbel, and vocab-sharded rejection kernels."""
    if (
        not getattr(model_runner, "is_last_pp_rank", False)
        or getattr(model_runner, "is_pooling_model", False)
        or getattr(model_runner, "sampler", None) is None
    ):
        return 0
    model_cfg = getattr(model_runner, "model_config", None)
    if model_cfg is None or not hasattr(model_cfg, "get_vocab_size"):
        return 0

    device = model_runner.device
    vocab_size = int(model_cfg.get_vocab_size())
    model_dtype = getattr(model_cfg, "dtype", torch.bfloat16)
    if not isinstance(model_dtype, torch.dtype):
        return 0
    use_fp64 = bool(getattr(model_runner.sampler, "use_fp64_gumbel", False))
    compiled = 0

    # 1. Warm FP32 + model_dtype gumbel_sample (temp on/off).
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

    rows = 2
    idx_map = torch.arange(rows, dtype=torch.int64, device=device)
    pos = torch.arange(rows, dtype=torch.int64, device=device)
    temp = torch.full((rows,), 0.6, dtype=torch.float32, device=device)
    seeds = torch.zeros((rows,), dtype=torch.int64, device=device)
    dtypes = (
        (torch.float32, model_dtype)
        if model_dtype in (torch.bfloat16, torch.float16)
        else (torch.float32,)
    )
    for dt in dtypes:
        logits = torch.zeros((rows, vocab_size), dtype=dt, device=device)
        for apply_temp in (True, False):
            gumbel_sample(
                logits,
                idx_map,
                temp,
                seeds,
                pos,
                apply_temperature=apply_temp,
                is_drafting=False,
                use_fp64=use_fp64,
            )
            compiled += 1

    # 2. Warm FP32 + model_dtype full-vocab rejection_sample across
    #    SKIP_MASKED_BLOCKS=False/True.
    spec_cfg = getattr(model_runner, "speculative_config", None)
    rs = getattr(model_runner, "rejection_sampler", None)
    num_spec = int(getattr(rs, "num_speculative_steps", 0) or 0) if rs else 0
    if (
        spec_cfg is not None
        and not getattr(spec_cfg, "prefill_context_kv_only", False)
        and rs is not None
        and getattr(rs, "watermark_key", None) is None
        and num_spec > 0
    ):
        from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
            rejection_sample,
        )

        q_len = num_spec + 1
        n_reqs = 2
        n_logits = n_reqs * q_len
        cu = torch.arange(0, n_logits + 1, q_len, dtype=torch.int32, device=device)
        r_pos = torch.arange(n_logits, dtype=torch.int64, device=device)
        r_idx = torch.arange(n_reqs, dtype=torch.int64, device=device)
        exp_idx = r_idx.repeat_interleave(q_len)
        exp_pos = torch.arange(q_len, dtype=torch.int32, device=device).repeat(n_reqs)
        draft_toks = torch.zeros(n_logits, dtype=torch.int32, device=device)
        r_temp = torch.full((n_reqs,), 0.6, dtype=torch.float32, device=device)
        d_temp = torch.ones((n_reqs,), dtype=torch.float32, device=device)
        r_seeds = torch.zeros((n_reqs,), dtype=torch.int64, device=device)

        raw_dl = getattr(
            getattr(model_runner, "speculator", None), "draft_logits", None
        )
        dl_variants: list[Any] = [None]
        if raw_dl is not None:
            fake_dl = object.__new__(DraftLogitsCache)
            fake_dl.values = torch.zeros(
                (n_reqs, num_spec, vocab_size), dtype=model_dtype, device=device
            )
            fake_dl.row_mapping = None
            fake_dl.inverse_row_mapping = None
            fake_dl.is_vocab_sharded = False
            fake_dl.vocab_start = 0
            fake_dl.valid_vocab_width = vocab_size
            dl_variants.append(fake_dl)

        for dt in dtypes:
            t_logits = torch.zeros((n_logits, vocab_size), dtype=dt, device=device)
            for dl_arg in dl_variants:
                for skip_masked in (False, True):
                    rejection_sample(
                        t_logits,
                        dl_arg,
                        draft_toks,
                        cu,
                        r_pos,
                        r_idx,
                        exp_idx,
                        exp_pos,
                        r_temp,
                        r_seeds,
                        num_spec,
                        draft_temperature=d_temp,
                        use_fp64=use_fp64,
                        use_block_verification=bool(rs.use_block_verification),
                        fly_window_size=int(rs.fly_window_size),
                        fly_entropy_threshold=float(rs.fly_entropy_threshold),
                        fly_entropy_top_k=int(rs.fly_entropy_top_k),
                        skip_masked_vocab_blocks=skip_masked,
                        apply_target_temp=(dt != torch.float32),
                        typical_kappa=float(getattr(rs, "typical_kappa", 0.0)),
                    )
                    compiled += 1

    # 3. Warm Pure-TP vocab-sharded Top-P + speculative rejection/resample/Markov
    #    kernels (`_split_row_stats_*`, `_split_row_masked_mass_*`,
    #    `_sharded_cum_log_p_kernel`, `_sharded_block_residual_mass_kernel`,
    #    `_sharded_rejection_accept_kernel`, `_sharded_resample_gumbel_kernel`,
    #    `_sharded_block_argmax_reduce_kernel`, `_sharded_markov_step_kernel`).
    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
    from vllm.v1.worker.gpu.spec_decode.vocab_shard_verify import (
        VocabShardLayout,
        vocab_sharded_markov_step_sample,
        vocab_sharded_rejection_sample,
        vocab_sharded_sample,
    )

    verifier = getattr(model_runner, "vocab_sharded_verifier", None)
    vllm_cfg = getattr(model_runner, "vllm_config", None)
    par_cfg = getattr(vllm_cfg, "parallel_config", None)
    tp_size = max(1, int(getattr(par_cfg, "tensor_parallel_size", 1) or 1))
    layout = getattr(verifier, "layout", None)
    if layout is None and tp_size > 1:
        shard_w = (vocab_size + tp_size - 1) // tp_size
        layout = VocabShardLayout(
            tp_rank=0,
            tp_size=tp_size,
            vocab_size=vocab_size,
            shard_width=shard_w,
            vocab_start=0,
            valid_width=min(shard_w, vocab_size),
        )
    if layout is not None and layout.valid_width > 0:
        coll = _LoopbackVocabShardCollective(layout.tp_rank, layout.tp_size)
        k_steps = max(1, num_spec)
        q_len = k_steps + 1
        max_seqs = max(2, int(getattr(model_runner, "max_num_reqs", 16) or 16))
        batch_probes = sorted(
            {1, min(2, max_seqs), min(16, max_seqs), min(64, max_seqs)}
        )
        for b_reqs in batch_probes:
            n_rows = b_reqs * q_len
            # Flat zero logits guarantee Tier-1 cannot certify strict `>` above
            # floor, exercising Tier-2 `_split_row_masked_mass_*` as well.
            sh_logits = torch.zeros(
                (n_rows, layout.shard_width), dtype=model_dtype, device=device
            )
            b_idx = torch.arange(b_reqs, dtype=torch.int64, device=device)
            b_pos = torch.arange(b_reqs, dtype=torch.int64, device=device)
            b_temp = torch.full((b_reqs,), 0.6, dtype=torch.float32, device=device)
            b_topp = torch.full((b_reqs,), 0.9, dtype=torch.float32, device=device)
            b_seeds = torch.zeros((b_reqs,), dtype=torch.int64, device=device)

            vocab_sharded_sample(
                local_logits=sh_logits[:b_reqs],
                idx_mapping=b_idx,
                pos=b_pos,
                temperature=b_temp,
                seeds=b_seeds,
                layout=layout,
                collective=coll,
                top_p=b_topp,
                use_fp64=use_fp64,
                need_top_p=True,
                sync_free_top_p=True,
            )
            compiled += 1

            cu = torch.arange(0, n_rows + 1, q_len, dtype=torch.int32, device=device)
            exp_idx = b_idx.repeat_interleave(q_len)
            exp_pos = torch.arange(q_len, dtype=torch.int32, device=device).repeat(
                b_reqs
            )
            d_toks = torch.zeros(n_rows, dtype=torch.int32, device=device)
            sh_dl = object.__new__(DraftLogitsCache)
            sh_dl.values = torch.zeros(
                (b_reqs, k_steps, layout.shard_width), dtype=model_dtype, device=device
            )
            sh_dl.row_mapping = None
            sh_dl.inverse_row_mapping = None
            sh_dl.is_vocab_sharded = True
            sh_dl.vocab_start = layout.vocab_start
            sh_dl.valid_vocab_width = layout.valid_width

            for dl_cache in (sh_dl, None):
                for need_tp in (True, False):
                    vocab_sharded_rejection_sample(
                        local_target_logits=sh_logits,
                        draft_logits_cache=dl_cache,
                        draft_sampled=d_toks,
                        cu_num_logits=cu,
                        pos=torch.arange(n_rows, dtype=torch.int64, device=device),
                        idx_mapping=b_idx,
                        expanded_idx_mapping=exp_idx,
                        expanded_local_pos=exp_pos,
                        temperature=b_temp,
                        seeds=b_seeds,
                        num_speculative_steps=k_steps,
                        layout=layout,
                        collective=coll,
                        top_p=b_topp if need_tp else None,
                        draft_temperature=torch.ones_like(b_temp),
                        use_block_verification=True,
                        use_fp64=use_fp64,
                        need_top_p=need_tp,
                        sync_free_top_p=True,
                    )
                    compiled += 1

            bias_sh = torch.zeros(
                (b_reqs, layout.valid_width), dtype=model_dtype, device=device
            )
            for cache_arg in (sh_dl, None):
                vocab_sharded_markov_step_sample(
                    base_logits_shard=sh_logits[:b_reqs],
                    bias_shard=bias_sh,
                    idx_map=b_idx,
                    sample_pos=b_pos + 1,
                    step=0,
                    temperature=b_temp,
                    seeds=b_seeds,
                    draft_logits_cache=cache_arg,
                    layout=layout,
                    collective=coll,
                    use_fp64=use_fp64,
                )
                compiled += 1

    return compiled
