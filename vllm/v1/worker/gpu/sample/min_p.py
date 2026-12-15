# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _min_p_kernel(
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    min_p_ptr,
    temperature_ptr,
    vocab_size,
    HAS_TEMP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # VLLM_BF16_SAMPLER: FP32 compute, exact in-place BF16/FP32 masking.
    token_idx = tl.program_id(0).to(tl.int64)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx)
    min_p = tl.load(min_p_ptr + req_state_idx).to(tl.float32)
    if min_p == 0.0:
        return

    scale_t = 1.0
    if HAS_TEMP:
        raw_t = tl.load(temperature_ptr + req_state_idx).to(tl.float32)
        scale_t = tl.where((raw_t != 0.0) & (raw_t != 1.0), raw_t, 1.0)

    max_val = float("-inf")
    for i in range(0, vocab_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < vocab_size
        logits = tl.load(
            logits_ptr + token_idx * logits_stride + block,
            mask=mask,
            other=float("-inf"),
        ).to(tl.float32)
        max_val = tl.max(tl.maximum(logits, max_val))
    max_val = max_val.to(tl.float32)

    threshold = max_val + scale_t * tl.log(min_p)
    neg_inf = tl.full([BLOCK_SIZE], float("-inf"), logits_ptr.dtype.element_ty)
    for i in range(0, vocab_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < vocab_size
        logits_raw = tl.load(
            logits_ptr + token_idx * logits_stride + block,
            mask=mask,
            other=float("-inf"),
        )
        logits_f32 = logits_raw.to(tl.float32)
        out = tl.where(logits_f32 < threshold, neg_inf, logits_raw)
        tl.store(logits_ptr + token_idx * logits_stride + block, out, mask=mask)


def apply_min_p(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    min_p: torch.Tensor,
    temperature: torch.Tensor | None = None,
) -> None:
    num_tokens, vocab_size = logits.shape
    BLOCK_SIZE = 1024
    _min_p_kernel[(num_tokens,)](
        logits,
        logits.stride(0),
        expanded_idx_mapping,
        min_p,
        temperature,
        vocab_size,
        HAS_TEMP=temperature is not None,
        BLOCK_SIZE=BLOCK_SIZE,
    )
