# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused Triton staging kernel for FlashInfer NCCL-EP low-latency routing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    LaunchSpec,
    TritonWarmupTensor,
    VllmTritonJitKernel,
)
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton

_DEFAULT_BLOCK_SIZE = 512
# 512 / (8 * 32) = 2 elems/thread aligns int64 v2.b64 and fp32 v2.b32 stores
# with zero shared-memory layout conversion or bar.sync.
_DEFAULT_NUM_WARPS = 8


def _resolve_top_k(vllm_config: Any) -> int:
    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None:
        return 0
    getter = getattr(model_config, "get_num_experts_per_tok", None)
    if callable(getter):
        top_k = getter()
        if top_k:
            return int(top_k)
    for cfg in (
        getattr(model_config, "hf_text_config", None),
        getattr(model_config, "hf_config", None),
        model_config,
    ):
        if cfg is None:
            continue
        for attr in (
            "num_experts_per_tok",
            "experts_per_token",
            "num_experts_per_token",
        ):
            val = getattr(cfg, attr, None)
            if val:
                return int(val)
    return 0


class StageEpLlRoutingKernel(VllmTritonJitKernel["StageEpLlRoutingKernel.CompileKey"]):
    """Fuse topk_ids (-> int64, pad -1) and topk_weights (-> fp32, pad 0.0) staging."""

    @dataclass(frozen=True, slots=True)
    class CompileKey:
        ids_dtype: torch.dtype
        weights_dtype: torch.dtype
        top_k: int
        block_size: int
        launch_pdl: bool

    @staticmethod
    @triton.jit(
        do_not_specialize=[
            "num_tokens",
            "dst_tokens",
            "src_ids_stride0",
            "src_ids_stride1",
            "src_weights_stride0",
            "src_weights_stride1",
        ],
        do_not_specialize_on_alignment=[
            "src_ids",
            "src_weights",
        ],
    )
    def kernel(
        src_ids,
        src_weights,
        dst_ids,
        dst_weights,
        num_tokens,
        dst_tokens,
        src_ids_stride0,
        src_ids_stride1,
        src_weights_stride0,
        src_weights_stride1,
        TOP_K: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        launch_pdl: tl.constexpr,
    ):
        pid = tl.program_id(0)
        idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        row = idx // TOP_K
        col = idx % TOP_K
        in_dst = row < dst_tokens
        in_src = row < num_tokens

        row_i64 = row.to(tl.int64)
        col_i64 = col.to(tl.int64)
        src_ids_ptrs = src_ids + row_i64 * src_ids_stride0 + col_i64 * src_ids_stride1
        src_weights_ptrs = (
            src_weights + row_i64 * src_weights_stride0 + col_i64 * src_weights_stride1
        )
        dst_off = idx.to(tl.int64)

        if launch_pdl:
            tl.extra.cuda.gdc_wait()

        ids = tl.load(src_ids_ptrs, mask=in_src, other=-1).to(tl.int64)
        weights = tl.load(src_weights_ptrs, mask=in_src, other=0.0).to(tl.float32)

        tl.store(dst_ids + dst_off, ids, mask=in_dst)
        tl.store(dst_weights + dst_off, weights, mask=in_dst)

        if launch_pdl:
            tl.extra.cuda.gdc_launch_dependents()

    def dispatch(
        self,
        *,
        ids_dtype: torch.dtype,
        weights_dtype: torch.dtype,
        top_k: int,
        block_size: int = _DEFAULT_BLOCK_SIZE,
        launch_pdl: bool = False,
    ) -> CompileKey:
        return self.CompileKey(
            ids_dtype=ids_dtype,
            weights_dtype=weights_dtype,
            top_k=top_k,
            block_size=block_size,
            launch_pdl=launch_pdl,
        )

    def get_warmup_keys(
        self,
        vllm_config: Any | None = None,
        *,
        top_k: int | None = None,
    ) -> list[CompileKey]:
        resolved_top_k = top_k if top_k is not None else _resolve_top_k(vllm_config)
        if resolved_top_k <= 0:
            return []
        return self._trace_dispatch(self.dispatch)(
            ids_dtype=(torch.int32, torch.int64),
            weights_dtype=(torch.float32,),
            top_k=resolved_top_k,
            block_size=_DEFAULT_BLOCK_SIZE,
            launch_pdl=current_platform.is_arch_support_pdl(),
        )

    def warmup_inputs(self, key: CompileKey) -> dict[str, Any]:
        return dict(
            src_ids=TritonWarmupTensor(key.ids_dtype, shape=(1, key.top_k)),
            src_weights=TritonWarmupTensor(key.weights_dtype, shape=(1, key.top_k)),
            dst_ids=TritonWarmupTensor(torch.int64, shape=(1, key.top_k)),
            dst_weights=TritonWarmupTensor(torch.float32, shape=(1, key.top_k)),
            num_tokens=1,
            dst_tokens=1,
            top_k=key.top_k,
            block_size=key.block_size,
            launch_pdl=key.launch_pdl,
        )

    @kernel_launcher
    def __call__(
        self,
        src_ids: torch.Tensor,
        src_weights: torch.Tensor,
        dst_ids: torch.Tensor,
        dst_weights: torch.Tensor,
        *,
        num_tokens: int,
        dst_tokens: int,
        top_k: int,
        block_size: int = _DEFAULT_BLOCK_SIZE,
        launch_pdl: bool = False,
    ) -> LaunchSpec:
        total = dst_tokens * top_k
        grid = (triton.cdiv(total, block_size),) if total > 0 else None
        return grid, dict(
            TOP_K=top_k,
            BLOCK_SIZE=block_size,
            launch_pdl=launch_pdl,
            num_warps=_DEFAULT_NUM_WARPS,
        )


_STAGE_EP_LL_ROUTING_KERNEL = StageEpLlRoutingKernel()


def stage_ep_ll_routing(
    src_ids: torch.Tensor,
    src_weights: torch.Tensor,
    dst_ids: torch.Tensor,
    dst_weights: torch.Tensor,
    *,
    launch_pdl: bool | None = None,
) -> None:
    """Stage routing tensors into contiguous persistent NCCL-EP LL buffers.

    Converts `src_ids` to `int64` (padding tail rows `[num_tokens:dst_tokens]`
    with `-1`) and `src_weights` to `float32` (padding tail rows with `0.0`)
    in a single fused kernel on CUDA, with an exact CPU fallback.
    """
    assert src_ids.ndim == 2 and src_weights.shape == src_ids.shape
    assert dst_ids.ndim == 2 and dst_weights.shape == dst_ids.shape
    assert dst_ids.shape[1] == src_ids.shape[1]
    assert dst_ids.dtype == torch.int64 and dst_ids.is_contiguous()
    assert dst_weights.dtype == torch.float32 and dst_weights.is_contiguous()

    num_tokens, top_k = src_ids.shape
    dst_tokens = dst_ids.shape[0]
    assert num_tokens <= dst_tokens

    if dst_tokens == 0 or top_k == 0:
        return

    if not (
        HAS_TRITON
        and src_ids.is_cuda
        and src_weights.is_cuda
        and dst_ids.is_cuda
        and dst_weights.is_cuda
    ):
        if num_tokens > 0:
            dst_ids[:num_tokens].copy_(src_ids)
            dst_weights[:num_tokens].copy_(src_weights)
        if num_tokens < dst_tokens:
            dst_ids[num_tokens:].fill_(-1)
            dst_weights[num_tokens:].zero_()
        return

    if launch_pdl is None:
        launch_pdl = current_platform.is_arch_support_pdl()
    _STAGE_EP_LL_ROUTING_KERNEL(
        src_ids,
        src_weights,
        dst_ids,
        dst_weights,
        num_tokens=num_tokens,
        dst_tokens=dst_tokens,
        top_k=top_k,
        block_size=_DEFAULT_BLOCK_SIZE,
        launch_pdl=launch_pdl,
    )
