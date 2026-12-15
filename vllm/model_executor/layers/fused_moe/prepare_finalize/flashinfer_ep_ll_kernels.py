# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused Triton staging kernel for FlashInfer NCCL-EP low-latency routing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from vllm import envs
from vllm.distributed.eplb.eplb_state import EplbLayerState
from vllm.distributed.eplb.node_locality import map_logical_to_physical_cpu
from vllm.model_executor.layers.fused_moe.eplb_triton import (
    REPLICA_ROUTING_ATOMIC_RR,
    REPLICA_ROUTING_LEGACY,
    eplb_map_and_record,
    parse_replica_routing_mode,
)
from vllm.model_executor.warmup.jit_warmup import kernel_launcher, zip_inputs
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    LaunchSpec,
    TritonWarmupTensor,
    VllmTritonJitKernel,
)
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.v1.worker.ubatching import dbo_current_ubatch_id

_DEFAULT_BLOCK_SIZE = 512
_EPLB_BLOCK_SIZE = 256
# 512 / (8 * 32) = 2 elems/thread aligns int64 v2.b64 and fp32 v2.b32 stores on
# the plain path; 256 / (8 * 32) = 1 elem/thread matches `tl.atomic_add`'s
# layout on the EPLB path so both compile with zero shared memory or bar.sync.
_DEFAULT_NUM_WARPS = 8
# floor(2^32 / phi), matching `eplb_triton.eplb_map_and_record`.
_KNUTH_MULTIPLIER = 2654435769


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


def _resolve_enable_eplb(vllm_config: Any) -> bool:
    parallel_config = getattr(vllm_config, "parallel_config", None)
    return bool(getattr(parallel_config, "enable_eplb", False))


def _eplb_kernel_args(
    eplb_state: EplbLayerState | None,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
]:
    """Replica-map and load-recording kernel args; inert without EPLB."""
    if eplb_state is None or eplb_state.logical_to_physical_map is None:
        return (
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            0,
            0,
            0,
            0,
            0,
            0,
            REPLICA_ROUTING_LEGACY,
        )
    mapping = eplb_state.logical_to_physical_map
    replicas = eplb_state.logical_replica_count
    load = eplb_state.expert_load_view
    record = eplb_state.should_record_tensor
    unpadded = eplb_state.num_unpadded_tokens_tensors
    assert replicas is not None and load is not None and record is not None
    assert mapping.ndim == 2 and mapping.stride(1) == 1
    assert replicas.ndim == 1 and replicas.is_contiguous()
    assert load.ndim == 1 and load.is_contiguous()
    local_mapping = eplb_state.local_logical_to_physical_map
    local_replicas = eplb_state.local_replica_count
    if local_mapping is not None:
        assert local_replicas is not None
        assert local_mapping.ndim == 2 and local_mapping.stride(1) == 1
        assert local_replicas.ndim == 1 and local_replicas.is_contiguous()
        local_map_stride = local_mapping.stride(0)
        local_spillover_pct = max(0, min(100, int(eplb_state.local_spillover_pct)))
    else:
        local_replicas = None
        local_map_stride = 0
        local_spillover_pct = 0
    routing_mode = parse_replica_routing_mode(eplb_state.replica_routing_mode)
    ep_rank = int(eplb_state.ep_rank)
    rr_cursor = (
        eplb_state.replica_rr_cursor
        if routing_mode == REPLICA_ROUTING_ATOMIC_RR
        else None
    )
    if rr_cursor is not None:
        assert rr_cursor.ndim == 1 and rr_cursor.is_contiguous()
        assert rr_cursor.dtype == torch.int32
        assert rr_cursor.shape[0] == mapping.shape[0]
    unpadded_tensor = (
        unpadded[dbo_current_ubatch_id()] if unpadded is not None else None
    )
    return (
        mapping,
        replicas,
        load,
        record,
        unpadded_tensor,
        local_mapping,
        local_replicas,
        rr_cursor,
        mapping.shape[0],
        mapping.stride(0),
        load.numel(),
        local_map_stride,
        local_spillover_pct,
        ep_rank,
        routing_mode,
    )


def _eplb_map_and_record_cpu(
    logical_ids: torch.Tensor,
    logical_to_physical: torch.Tensor,
    replica_count: torch.Tensor,
    expert_load: torch.Tensor,
    record_enabled: torch.Tensor,
    num_unpadded_tokens: torch.Tensor | None,
    local_logical_to_physical: torch.Tensor | None = None,
    local_replica_count: torch.Tensor | None = None,
    local_spillover_pct: int = 0,
    ep_rank: int = 0,
    rr_cursor: torch.Tensor | None = None,
    routing_mode: int = REPLICA_ROUTING_LEGACY,
) -> torch.Tensor:
    """Exact CPU reference matching `eplb_triton.eplb_map_and_record`."""
    return map_logical_to_physical_cpu(
        logical_ids=logical_ids,
        logical_to_physical=logical_to_physical,
        replica_count=replica_count,
        expert_load=expert_load,
        record_enabled=record_enabled,
        num_unpadded_tokens=num_unpadded_tokens,
        local_logical_to_physical=local_logical_to_physical,
        local_replica_count=local_replica_count,
        local_spillover_pct=local_spillover_pct,
        ep_rank=ep_rank,
        rr_cursor=rr_cursor,
        routing_mode=routing_mode,
    )


class StageEpLlRoutingKernel(VllmTritonJitKernel["StageEpLlRoutingKernel.CompileKey"]):
    """Fuse topk_ids (-> int64, optional EPLB map/record, pad -1) and weights."""

    @dataclass(frozen=True, slots=True)
    class CompileKey:
        ids_dtype: torch.dtype
        weights_dtype: torch.dtype
        top_k: int
        block_size: int
        launch_pdl: bool
        enable_eplb: bool = False
        enable_local_eplb: bool = False
        local_spillover_pct: int = 0
        replica_routing_mode: int = REPLICA_ROUTING_LEGACY

    @staticmethod
    @triton.jit(
        do_not_specialize=[
            "num_tokens",
            "dst_tokens",
            "src_ids_stride0",
            "src_ids_stride1",
            "src_weights_stride0",
            "src_weights_stride1",
            "num_logical",
            "map_stride",
            "num_physical",
            "local_map_stride",
            "ep_rank",
        ],
        do_not_specialize_on_alignment=[
            "src_ids",
            "src_weights",
            "logical_to_physical",
            "replica_count",
            "expert_load",
            "record_enabled",
            "num_unpadded_tokens",
            "local_logical_to_physical",
            "local_replica_count",
            "rr_cursor",
        ],
    )
    def kernel(
        src_ids,
        src_weights,
        dst_ids,
        dst_weights,
        logical_to_physical,
        replica_count,
        expert_load,
        record_enabled,
        num_unpadded_tokens,
        num_tokens,
        dst_tokens,
        src_ids_stride0,
        src_ids_stride1,
        src_weights_stride0,
        src_weights_stride1,
        num_logical,
        map_stride,
        num_physical,
        TOP_K: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        launch_pdl: tl.constexpr,
        local_logical_to_physical=None,
        local_replica_count=None,
        local_map_stride=0,
        LOCAL_SPILLOVER_PCT: tl.constexpr = 0,
        ep_rank=0,
        rr_cursor=None,
        REPLICA_ROUTING_MODE: tl.constexpr = 0,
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

        if logical_to_physical is not None:
            ids = eplb_map_and_record(
                ids,
                row,
                in_src,
                logical_to_physical,
                replica_count,
                num_logical,
                map_stride,
                expert_load,
                num_physical,
                record_enabled,
                num_unpadded_tokens,
                local_logical_to_physical,
                local_replica_count,
                local_map_stride,
                LOCAL_SPILLOVER_PCT,
                ep_rank,
                rr_cursor,
                REPLICA_ROUTING_MODE,
            ).to(tl.int64)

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
        enable_eplb: bool = False,
        enable_local_eplb: bool = False,
        local_spillover_pct: int = 0,
        replica_routing_mode: int = REPLICA_ROUTING_LEGACY,
    ) -> CompileKey:
        return self.CompileKey(
            ids_dtype=ids_dtype,
            weights_dtype=weights_dtype,
            top_k=top_k,
            block_size=block_size,
            launch_pdl=launch_pdl,
            enable_eplb=enable_eplb,
            enable_local_eplb=enable_local_eplb,
            local_spillover_pct=local_spillover_pct,
            replica_routing_mode=replica_routing_mode,
        )

    def get_warmup_keys(
        self,
        vllm_config: Any | None = None,
        *,
        top_k: int | None = None,
        enable_eplb: bool | None = None,
    ) -> list[CompileKey]:
        resolved_top_k = top_k if top_k is not None else _resolve_top_k(vllm_config)
        if resolved_top_k <= 0:
            return []
        resolved_eplb = (
            enable_eplb
            if enable_eplb is not None
            else _resolve_enable_eplb(vllm_config)
        )
        routing_mode = parse_replica_routing_mode(envs.VLLM_EPLB_REPLICA_ROUTING)
        mode_entries: list[dict[str, Any]] = [
            {
                "enable_eplb": False,
                "enable_local_eplb": False,
                "local_spillover_pct": 0,
                "replica_routing_mode": REPLICA_ROUTING_LEGACY,
                "block_size": _DEFAULT_BLOCK_SIZE,
            }
        ]
        if resolved_eplb:
            mode_entries.append(
                {
                    "enable_eplb": True,
                    "enable_local_eplb": False,
                    "local_spillover_pct": 0,
                    "replica_routing_mode": routing_mode,
                    "block_size": _EPLB_BLOCK_SIZE,
                }
            )
            if envs.VLLM_EPLB_NODE_LOCALITY:
                spill_pct = envs.VLLM_EPLB_NODE_LOCALITY_SPILLOVER_PCT
                mode_entries.append(
                    {
                        "enable_eplb": True,
                        "enable_local_eplb": True,
                        "local_spillover_pct": spill_pct,
                        "replica_routing_mode": routing_mode,
                        "block_size": _EPLB_BLOCK_SIZE,
                    }
                )
        modes = zip_inputs(*mode_entries)
        return self._trace_dispatch(self.dispatch)(
            modes,
            ids_dtype=(torch.int32, torch.int64),
            weights_dtype=(torch.float32,),
            top_k=resolved_top_k,
            launch_pdl=current_platform.is_arch_support_pdl(),
        )

    def warmup_inputs(self, key: CompileKey) -> dict[str, Any]:
        inputs: dict[str, Any] = dict(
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
        if key.enable_eplb:
            inputs.update(
                logical_to_physical=TritonWarmupTensor(torch.int64, shape=(1, 1)),
                replica_count=TritonWarmupTensor(torch.int64, shape=(1,)),
                expert_load=TritonWarmupTensor(torch.int32, shape=(1,)),
                record_enabled=TritonWarmupTensor(torch.bool, shape=()),
                num_unpadded_tokens=TritonWarmupTensor(torch.int32, shape=()),
                num_logical=1,
                map_stride=1,
                num_physical=1,
                ep_rank=0,
                replica_routing_mode=key.replica_routing_mode,
            )
            if key.replica_routing_mode == REPLICA_ROUTING_ATOMIC_RR:
                inputs["rr_cursor"] = TritonWarmupTensor(torch.int32, shape=(1,))
            if key.enable_local_eplb:
                inputs.update(
                    local_logical_to_physical=TritonWarmupTensor(
                        torch.int64, shape=(1, 1)
                    ),
                    local_replica_count=TritonWarmupTensor(torch.int64, shape=(1,)),
                    local_map_stride=1,
                    local_spillover_pct=key.local_spillover_pct,
                )
        return inputs

    @kernel_launcher
    def __call__(
        self,
        src_ids: torch.Tensor,
        src_weights: torch.Tensor,
        dst_ids: torch.Tensor,
        dst_weights: torch.Tensor,
        logical_to_physical: torch.Tensor | None = None,
        replica_count: torch.Tensor | None = None,
        expert_load: torch.Tensor | None = None,
        record_enabled: torch.Tensor | None = None,
        num_unpadded_tokens: torch.Tensor | None = None,
        local_logical_to_physical: torch.Tensor | None = None,
        local_replica_count: torch.Tensor | None = None,
        rr_cursor: torch.Tensor | None = None,
        *,
        num_tokens: int,
        dst_tokens: int,
        num_logical: int = 0,
        map_stride: int = 0,
        num_physical: int = 0,
        local_map_stride: int = 0,
        local_spillover_pct: int = 0,
        ep_rank: int = 0,
        replica_routing_mode: int = REPLICA_ROUTING_LEGACY,
        top_k: int,
        block_size: int = _DEFAULT_BLOCK_SIZE,
        launch_pdl: bool = False,
    ) -> LaunchSpec:
        total = dst_tokens * top_k
        grid = (triton.cdiv(total, block_size),) if total > 0 else None
        return grid, dict(
            TOP_K=top_k,
            BLOCK_SIZE=block_size,
            LOCAL_SPILLOVER_PCT=local_spillover_pct,
            REPLICA_ROUTING_MODE=replica_routing_mode,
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
    eplb_state: EplbLayerState | None = None,
    launch_pdl: bool | None = None,
) -> None:
    """Stage routing tensors into contiguous persistent NCCL-EP LL buffers.

    Converts `src_ids` to `int64` (padding tail rows `[num_tokens:dst_tokens]`
    with `-1`) and `src_weights` to `float32` (padding tail rows with `0.0`)
    in a single fused kernel on CUDA, with an exact CPU fallback. When
    `eplb_state` is provided, maps logical ids to physical replicas and records
    unpadded expert load in the same launch.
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

    (
        logical_to_physical,
        replica_count,
        expert_load,
        record_enabled,
        num_unpadded_tokens,
        local_logical_to_physical,
        local_replica_count,
        rr_cursor,
        num_logical,
        map_stride,
        num_physical,
        local_map_stride,
        local_spillover_pct,
        ep_rank,
        replica_routing_mode,
    ) = _eplb_kernel_args(eplb_state)

    if not (
        HAS_TRITON
        and src_ids.is_cuda
        and src_weights.is_cuda
        and dst_ids.is_cuda
        and dst_weights.is_cuda
    ):
        if num_tokens > 0:
            if logical_to_physical is not None:
                assert (
                    replica_count is not None
                    and expert_load is not None
                    and record_enabled is not None
                )
                dst_ids[:num_tokens].copy_(
                    _eplb_map_and_record_cpu(
                        src_ids,
                        logical_to_physical,
                        replica_count,
                        expert_load,
                        record_enabled,
                        num_unpadded_tokens,
                        local_logical_to_physical=local_logical_to_physical,
                        local_replica_count=local_replica_count,
                        local_spillover_pct=local_spillover_pct,
                        ep_rank=ep_rank,
                        rr_cursor=rr_cursor,
                        routing_mode=replica_routing_mode,
                    )
                )
            else:
                dst_ids[:num_tokens].copy_(src_ids)
            dst_weights[:num_tokens].copy_(src_weights)
        if num_tokens < dst_tokens:
            dst_ids[num_tokens:].fill_(-1)
            dst_weights[num_tokens:].zero_()
        return

    if launch_pdl is None:
        launch_pdl = current_platform.is_arch_support_pdl()
    block_size = (
        _EPLB_BLOCK_SIZE if logical_to_physical is not None else _DEFAULT_BLOCK_SIZE
    )
    _STAGE_EP_LL_ROUTING_KERNEL(
        src_ids,
        src_weights,
        dst_ids,
        dst_weights,
        logical_to_physical,
        replica_count,
        expert_load,
        record_enabled,
        num_unpadded_tokens,
        local_logical_to_physical,
        local_replica_count,
        rr_cursor,
        num_tokens=num_tokens,
        dst_tokens=dst_tokens,
        num_logical=num_logical,
        map_stride=map_stride,
        num_physical=num_physical,
        local_map_stride=local_map_stride,
        local_spillover_pct=local_spillover_pct,
        ep_rank=ep_rank,
        replica_routing_mode=replica_routing_mode,
        top_k=top_k,
        block_size=block_size,
        launch_pdl=launch_pdl,
    )
