# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Vocab-sharded fused DSpark Markov sampling launcher and workspace.

Fuses this TP rank's `markov_w2` low-rank projection directly into the local
draft-logit update, cache write, and Gumbel-max (or greedy argmax) reduction.
Each draft step exchanges only an O(num_reqs) `(score_bits, global_token_id)`
pair across TP ranks and folds the next step's `markov_w1` embedding lookup
and confidence-head embedding recording into the global select kernel.
"""

import struct

import torch

from vllm.triton_utils import triton
from vllm.v1.worker.gpu.sample import vocab_shard

from .vocab_sharded_markov_kernels import (
    _fill_empty_shard_cache_kernel,
    _markov_init_embed_kernel,
    _vocab_sharded_markov_gemm_kernel,
    _vocab_sharded_markov_gemv_kernel,
    _vocab_sharded_markov_pack_kernel,
    _vocab_sharded_markov_select_kernel,
)

_VT = 64
_RB = 16
_SMALL_BATCH_MAX_REQS = 8
_MAX_BLOCKS = 512
_K_CHUNK_MAX = 64
_FILL_BLOCK = 1024
_NEG_INF_I32 = struct.unpack("<i", struct.pack("<f", float("-inf")))[0]
_NEG_INF_I64 = struct.unpack("<q", struct.pack("<d", float("-inf")))[0]


def choose_vocab_block(shard_width: int) -> int:
    """Choose vocab block width (multiple of `_VT`) keeping block count <= 512."""
    if shard_width <= 0:
        return _VT
    raw = triton.cdiv(shard_width, _MAX_BLOCKS)
    return max(_VT, triton.next_power_of_2(raw))


class VocabShardedMarkovWorkspace:
    """Persistent scratch and launcher for vocab-sharded fused Markov sampling."""

    def __init__(self, max_num_reqs: int, *, use_fp64: bool = False) -> None:
        self.max_num_reqs = max_num_reqs
        val_dtype = torch.float64 if use_fp64 else torch.float32
        pack_dtype = torch.int64 if use_fp64 else torch.int32
        self.block_max = torch.empty(max_num_reqs, _MAX_BLOCKS, dtype=val_dtype)
        self.block_arg = torch.empty(max_num_reqs, _MAX_BLOCKS, dtype=torch.int64)
        self.packed = torch.empty(max_num_reqs, 2, dtype=pack_dtype)

    def materialize(self, device: torch.device) -> None:
        for attr in ("block_max", "block_arg", "packed"):
            tensor = getattr(self, attr)
            if tensor.is_meta:
                setattr(self, attr, torch.empty_like(tensor, device=device))

    def _ensure_scratch(
        self,
        num_reqs: int,
        num_blocks: int,
        device: torch.device,
        use_fp64: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        val_dtype = torch.float64 if use_fp64 else torch.float32
        pack_dtype = torch.int64 if use_fp64 else torch.int32
        if (
            self.block_max.device != device
            or self.block_max.dtype != val_dtype
            or self.block_max.shape[0] < num_reqs
            or self.block_max.shape[1] < num_blocks
        ):
            rows = max(self.max_num_reqs, num_reqs)
            cols = max(_MAX_BLOCKS, num_blocks)
            self.block_max = torch.empty(rows, cols, dtype=val_dtype, device=device)
            self.block_arg = torch.empty(rows, cols, dtype=torch.int64, device=device)
            self.packed = torch.empty(rows, 2, dtype=pack_dtype, device=device)
        return self.block_max, self.block_arg, self.packed

    def can_run(self, spec, num_reqs: int) -> bool:
        info = getattr(spec, "vocab_shard_info", None)
        if info is None or num_reqs < 0:
            return False
        model = spec.model
        if (
            spec.acceptance_estimator is not None
            or spec.draft_watermarker is not None
            or spec._d2t_scatter_index is not None
            or hasattr(model, "apply_output_logit_transform")
            or getattr(model, "has_recurrent_markov_head", False)
        ):
            return False
        head = getattr(getattr(model, "model", None), "markov_head", None)
        if head is None:
            return False
        w1 = head.markov_w1.weight
        w2 = spec._markov_head()
        if w2 is None:
            return False
        if (
            w1.dtype != torch.bfloat16
            or w2.dtype != torch.bfloat16
            or w1.ndim != 2
            or w2.ndim != 2
            or w1.shape[1] != w2.shape[1]
            or w1.stride(-1) != 1
            or w2.stride(-1) != 1
            or w2.shape[0] < info.vocab_start + info.valid_width
        ):
            return False
        return spec.draft_logits is None or spec.draft_logits.row_mapping is None

    def _launch_step_kernel(
        self,
        *,
        use_gemm: bool,
        markov_embed: torch.Tensor,
        w2_shard: torch.Tensor,
        base_step: torch.Tensor,
        base_stride: int,
        cache: torch.Tensor | None,
        cache_s0: int,
        cache_s1: int,
        spec,
        block_max: torch.Tensor,
        block_arg: torch.Tensor,
        step: int,
        num_reqs: int,
        valid_width: int,
        shard_width: int,
        vocab_start: int,
        n_spec: int,
        rank: int,
        rank_pow2: int,
        vb: int,
        num_blocks: int,
        k_chunk: int,
        has_cache: bool,
        use_fp64: bool,
    ) -> None:
        common = (
            markov_embed,
            markov_embed.stride(0),
            w2_shard,
            w2_shard.stride(0),
            base_step,
            base_stride,
            cache,
            cache_s0,
            cache_s1,
            spec.sample_idx_mapping if has_cache else None,
            spec.sample_pos if has_cache else None,
            spec.temperature if has_cache else None,
            spec.seeds if has_cache else None,
            block_max,
            block_max.stride(0),
            block_arg,
            block_arg.stride(0),
            step,
            num_reqs,
            valid_width,
            shard_width,
            vocab_start,
        )
        if use_gemm:
            _vocab_sharded_markov_gemm_kernel[(triton.cdiv(num_reqs, _RB), num_blocks)](
                *common,
                NUM_STEPS=n_spec,
                RANK=rank,
                VB=vb,
                VT=_VT,
                RB=_RB,
                K_CHUNK=k_chunk,
                HAS_CACHE=has_cache,
                USE_FP64=use_fp64,
                USE_FP32_DOT=not base_step.is_cuda,
                num_warps=4,
                num_stages=2,
            )
            return
        _vocab_sharded_markov_gemv_kernel[(num_blocks,)](
            *common,
            NUM_STEPS=n_spec,
            RANK=rank,
            RANK_POW2=rank_pow2,
            VB=vb,
            VT=_VT,
            K_CHUNK=k_chunk,
            HAS_CACHE=has_cache,
            USE_FP64=use_fp64,
            num_warps=4,
        )

    def run(
        self,
        spec,
        num_reqs: int,
        head_hidden: torch.Tensor,
        markov_embed: torch.Tensor,
        step_embeds_buf: torch.Tensor,
    ) -> bool:
        if num_reqs == 0:
            return True
        if not self.can_run(spec, num_reqs):
            return False
        info = spec.vocab_shard_info
        assert info is not None
        model = spec.model
        n_spec = getattr(spec, "num_draft_steps", spec.num_speculative_steps)
        num_sample = num_reqs * n_spec
        sample_hidden = head_hidden[spec.sample_indices[:num_sample]]
        base_logits = spec.compute_draft_logits_local(sample_hidden, 0)
        if base_logits.stride(-1) != 1:
            base_logits = base_logits.contiguous()
        has_cache = spec.draft_logits is not None
        if base_logits.dtype not in (torch.bfloat16, torch.float32) or (
            has_cache and base_logits.dtype != spec.draft_logits.values.dtype
        ):
            return False
        shard_width, valid_width = info.shard_width, info.valid_width
        if base_logits.shape[-1] != shard_width:
            return False
        base_3d = base_logits.view(num_reqs, n_spec, shard_width)

        w1 = model.model.markov_head.markov_w1.weight
        w2 = spec._markov_head()
        assert w2 is not None
        rank = w1.shape[1]
        rank_pow2 = triton.next_power_of_2(rank)
        k_chunk = min(_K_CHUNK_MAX, rank_pow2)
        use_fp64 = bool(has_cache and getattr(spec, "use_fp64_gumbel", False))
        vb = choose_vocab_block(shard_width)
        num_blocks = triton.cdiv(shard_width, vb) if shard_width > 0 else 1
        padded_blocks = triton.next_power_of_2(num_blocks)
        padded_tp = triton.next_power_of_2(info.tp_size)

        device = base_logits.device
        if markov_embed.device != device or markov_embed.shape[0] < num_reqs:
            return False
        block_max, block_arg, packed_buf = self._ensure_scratch(
            num_reqs, num_blocks, device, use_fp64
        )
        use_conf = bool(spec.use_confidence_head)
        if use_conf and (
            step_embeds_buf.device != device
            or step_embeds_buf.shape[0] < num_reqs
            or step_embeds_buf.shape[1] < n_spec
        ):
            return False
        step_embeds = step_embeds_buf[:num_reqs, :n_spec] if use_conf else None

        _markov_init_embed_kernel[(num_reqs,)](
            spec.input_buffers.input_ids,
            spec._anchor_idx,
            w1,
            w1.stride(0),
            markov_embed,
            markov_embed.stride(0),
            markov_embed if step_embeds is None else step_embeds,
            0 if step_embeds is None else step_embeds.stride(0),
            RANK=rank,
            RANK_POW2=rank_pow2,
            STEP_EMBEDS=use_conf,
            num_warps=4,
        )

        cache = spec.draft_logits.values if has_cache else None
        cache_s0 = cache.stride(0) if cache is not None else 0
        cache_s1 = cache.stride(1) if cache is not None else 0
        w2_shard = (
            w2[info.vocab_start : info.vocab_start + valid_width]
            if valid_width > 0
            else None
        )
        use_gemm = num_reqs > _SMALL_BATCH_MAX_REQS and rank >= 16 and rank % 16 == 0
        packed_view = packed_buf[:num_reqs]
        neg_inf_bits = _NEG_INF_I64 if use_fp64 else _NEG_INF_I32

        for step in range(n_spec):
            if valid_width > 0:
                assert w2_shard is not None
                self._launch_step_kernel(
                    use_gemm=use_gemm,
                    markov_embed=markov_embed,
                    w2_shard=w2_shard,
                    base_step=base_3d[:, step],
                    base_stride=base_3d.stride(0),
                    cache=cache,
                    cache_s0=cache_s0,
                    cache_s1=cache_s1,
                    spec=spec,
                    block_max=block_max,
                    block_arg=block_arg,
                    step=step,
                    num_reqs=num_reqs,
                    valid_width=valid_width,
                    shard_width=shard_width,
                    vocab_start=info.vocab_start,
                    n_spec=n_spec,
                    rank=rank,
                    rank_pow2=rank_pow2,
                    vb=vb,
                    num_blocks=num_blocks,
                    k_chunk=k_chunk,
                    has_cache=has_cache,
                    use_fp64=use_fp64,
                )
                _vocab_sharded_markov_pack_kernel[(num_reqs,)](
                    block_max,
                    block_max.stride(0),
                    block_arg,
                    block_arg.stride(0),
                    packed_view,
                    num_blocks,
                    PADDED_NUM_BLOCKS=padded_blocks,
                    USE_FP64=use_fp64,
                    NAN_WINS=has_cache,
                    num_warps=1,
                )
            else:
                if cache is not None and shard_width > 0:
                    _fill_empty_shard_cache_kernel[
                        (num_reqs, triton.cdiv(shard_width, _FILL_BLOCK))
                    ](
                        cache,
                        cache_s0,
                        cache_s1,
                        spec.sample_idx_mapping,
                        step,
                        shard_width,
                        NUM_STEPS=n_spec,
                        BLOCK=_FILL_BLOCK,
                        num_warps=4,
                    )
                packed_view[:, 0].fill_(neg_inf_bits)
                packed_view[:, 1].fill_(info.vocab_start)

            gathered = (
                vocab_shard.all_gather_rank_major(packed_view)
                if info.tp_size > 1
                else packed_view.unsqueeze(0)
            )
            _vocab_sharded_markov_select_kernel[(num_reqs,)](
                gathered,
                gathered.stride(0),
                gathered.stride(1),
                spec.draft_tokens,
                spec.draft_tokens.stride(0),
                w1,
                w1.stride(0),
                markov_embed,
                markov_embed.stride(0),
                markov_embed if step_embeds is None else step_embeds,
                0 if step_embeds is None else step_embeds.stride(0),
                0 if step_embeds is None else step_embeds.stride(1),
                step,
                info.tp_size,
                NUM_STEPS=n_spec,
                RANK=rank,
                RANK_POW2=rank_pow2,
                PADDED_TP=padded_tp,
                USE_FP64=use_fp64,
                NAN_WINS=has_cache,
                STEP_EMBEDS=use_conf,
                num_warps=1,
            )

        if step_embeds is not None:
            spec.draft_token_confidence_probs[:num_reqs, :n_spec] = spec._confidence(
                sample_hidden,
                step_embeds,
                spec.draft_tokens[:num_reqs, :n_spec].shape,
            )
        return True
