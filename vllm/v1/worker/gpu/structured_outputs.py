# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import numpy as np
import torch

from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import PIN_MEMORY, async_tensor_h2d
from vllm.v1.worker.gpu.input_batch import InputBatch

# Overridden on CPU in vllm/v1/worker/cpu/shm.py.
GRAMMAR_BITMASK_BLOCK_SIZE = 8192


class StructuredOutputsWorker:
    def __init__(
        self,
        max_num_logits: int,
        vocab_size: int,
        device: torch.device,
        mask_stride: int,
    ):
        self.logits_indices = torch.zeros(
            max_num_logits, dtype=torch.int32, device=device
        )
        self.grammar_bitmask = torch.zeros(
            (max_num_logits, cdiv(vocab_size, 32)), dtype=torch.int32, device=device
        )
        self.device = device
        self.copy_stream = torch.cuda.Stream()
        self.mask_stride = mask_stride

    def apply_grammar_bitmask(
        self,
        logits: torch.Tensor,
        input_batch: InputBatch,
        grammar_req_ids: list[str],
        grammar_bitmask: np.ndarray,
        vocab_start: int = 0,
    ) -> None:
        if not grammar_req_ids:
            return

        vocab_size = logits.shape[-1]
        start_word = vocab_start // 32
        bit_offset = vocab_start % 32
        end_word = min(grammar_bitmask.shape[1], cdiv(vocab_start + vocab_size, 32))
        num_words = end_word - start_word
        if start_word > 0 or end_word < grammar_bitmask.shape[1]:
            src_bitmask = np.ascontiguousarray(grammar_bitmask[:, start_word:end_word])
        else:
            src_bitmask = grammar_bitmask

        # Asynchronously copy the bitmask to GPU.
        with torch.cuda.stream(self.copy_stream):
            bitmask = async_tensor_h2d(
                src_bitmask,
                out=self.grammar_bitmask[: src_bitmask.shape[0], :num_words],
            )

        # Each grammar request owns `mask_stride` bitmask rows. Key them by
        # (request, position); the kernel skips positions beyond the device
        # cu_num_logits, which adaptive verification may trim.
        req_id_to_idx = {req_id: i for i, req_id in enumerate(input_batch.req_ids)}
        mapping = [
            req_id_to_idx[req_id] * self.mask_stride + position
            for req_id in grammar_req_ids
            for position in range(self.mask_stride)
        ]

        # Asynchronously copy the mapping to GPU.
        with torch.cuda.stream(self.copy_stream):
            logits_indices = torch.tensor(
                mapping, dtype=torch.int32, device="cpu", pin_memory=PIN_MEMORY
            )
            logits_indices = self.logits_indices[: len(mapping)].copy_(
                logits_indices, non_blocking=True
            )

        # Ensure all async copies are complete before launching the kernel.
        current_stream = torch.cuda.current_stream()
        current_stream.wait_stream(self.copy_stream)

        num_masks = bitmask.shape[0]
        assert num_masks == len(mapping)
        BLOCK_SIZE = GRAMMAR_BITMASK_BLOCK_SIZE
        grid = (num_masks, triton.cdiv(vocab_size, BLOCK_SIZE))
        _apply_grammar_bitmask_kernel[grid](
            logits,
            logits.stride(0),
            logits_indices,
            input_batch.cu_num_logits,
            bitmask,
            bitmask.stride(0),
            num_words,
            vocab_size,
            MASK_STRIDE=self.mask_stride,
            BLOCK_SIZE=BLOCK_SIZE,
            BIT_OFFSET=bit_offset,
        )

        # Ensure the copy stream waits for the device tensors to finish being used
        # before it re-uses or deallocates them
        self.copy_stream.wait_stream(current_stream)


# Adapted from
# https://github.com/mlc-ai/xgrammar/blob/main/python/xgrammar/kernels/apply_token_bitmask_inplace_triton.py
@triton.jit
def _apply_grammar_bitmask_kernel(
    logits_ptr,
    logits_stride,
    logits_indices_ptr,
    cu_num_logits_ptr,
    bitmask_ptr,
    bitmask_stride,
    num_bitmask_words,
    vocab_size,
    MASK_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BIT_OFFSET: tl.constexpr = 0,
):
    bitmask_idx = tl.program_id(0)
    mapping_idx = tl.load(logits_indices_ptr + bitmask_idx)
    req_idx = mapping_idx // MASK_STRIDE
    position_idx = mapping_idx % MASK_STRIDE
    logits_idx = tl.load(cu_num_logits_ptr + req_idx)
    num_req_logits = tl.load(cu_num_logits_ptr + req_idx + 1) - logits_idx
    logits_idx += position_idx
    position_is_active = position_idx < num_req_logits

    block_id = tl.program_id(1)
    block_offset = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if BIT_OFFSET == 0:
        bitmask_offset = (block_id * BLOCK_SIZE) // 32 + tl.arange(0, BLOCK_SIZE // 32)
        packed_bitmask = tl.load(
            bitmask_ptr + bitmask_idx * bitmask_stride + bitmask_offset,
            mask=bitmask_offset < num_bitmask_words,
            other=-1,
        )
        bitmask = ((packed_bitmask[:, None] >> (tl.arange(0, 32)[None, :])) & 1) == 0
        bitmask = bitmask.reshape(BLOCK_SIZE)
    else:
        rel_bit = block_offset + BIT_OFFSET
        word_idx = rel_bit >> 5
        bit_idx = rel_bit & 31
        packed = tl.load(
            bitmask_ptr + bitmask_idx * bitmask_stride + word_idx,
            mask=(block_offset < vocab_size) & (word_idx < num_bitmask_words),
            other=-1,
        )
        bitmask = ((packed >> bit_idx) & 1) == 0

    tl.store(
        logits_ptr + logits_idx * logits_stride + block_offset,
        -float("inf"),
        mask=position_is_active & bitmask & (block_offset < vocab_size),
    )
