# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared sizing helpers for SimpleCPUOffloadConnector."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig


def num_offload_blocks(
    kv_cache_config: KVCacheConfig, capacity_bytes: int, bytes_per_block: int
) -> int:
    """How many blocks of the pipeline stage with the largest blocks fit in
    `capacity_bytes`; without `pipeline_stages`, blocks of `bytes_per_block`."""
    largest = max(
        (stage.bytes_per_block for stage in kv_cache_config.pipeline_stages),
        default=bytes_per_block,
    )
    return max(1, capacity_bytes // largest)


def gpu_total_bytes(gpu_config: KVCacheConfig) -> int:
    assert len(gpu_config.kv_cache_tensors) > 0
    # Every KVCacheTensor describes placement within the same backing allocation,
    # so its size is the total GPU KV cache size.
    return gpu_config.kv_cache_tensors[0].size


def pool_gpu_total_bytes(gpu_config: KVCacheConfig, *, ssm_state_pool: bool) -> int:
    """Total GPU backing allocation size for either the primary or SSM pool."""
    for tensor in gpu_config.kv_cache_tensors:
        if tensor.ssm_state_pool == ssm_state_pool:
            return tensor.size
    return 0


def resolve_decoupled_offload_blocks(
    gpu_config: KVCacheConfig,
    capacity_bytes: int,
    num_cpu_blocks: int | None = None,
) -> tuple[int, int]:
    """Split `capacity_bytes` between primary KV and decoupled SSM offload pools.

    Returns `(primary_num_cpu_blocks, ssm_num_cpu_blocks)` identically on both
    scheduler and worker.
    """
    assert gpu_config.has_decoupled_ssm_pool
    assert gpu_config.ssm_num_blocks is not None and gpu_config.ssm_num_blocks > 0

    primary_gpu_bytes = pool_gpu_total_bytes(gpu_config, ssm_state_pool=False)
    ssm_gpu_bytes = pool_gpu_total_bytes(gpu_config, ssm_state_pool=True)
    assert primary_gpu_bytes > 0 and ssm_gpu_bytes > 0

    primary_bpb = primary_gpu_bytes // gpu_config.num_blocks
    ssm_bpb = ssm_gpu_bytes // gpu_config.ssm_num_blocks
    assert primary_bpb > 0 and ssm_bpb > 0

    if num_cpu_blocks is not None:
        max_primary = max(0, (capacity_bytes - ssm_bpb) // primary_bpb)
        if type(num_cpu_blocks) is not int or not 0 < num_cpu_blocks <= max_primary:
            raise ValueError(
                f"num_cpu_blocks={num_cpu_blocks!r} must be between 1 and "
                f"local offload capacity {max_primary}"
            )
        remaining = capacity_bytes - num_cpu_blocks * primary_bpb
        return num_cpu_blocks, max(1, remaining // ssm_bpb)

    total_gpu_bytes = primary_gpu_bytes + ssm_gpu_bytes
    ssm_budget = (capacity_bytes * ssm_gpu_bytes) // total_gpu_bytes
    max_ssm_blocks = max(1, (capacity_bytes - primary_bpb) // ssm_bpb)
    ssm_blocks = min(max_ssm_blocks, max(2, ssm_budget // ssm_bpb))
    primary_budget = max(primary_bpb, capacity_bytes - ssm_blocks * ssm_bpb)
    primary_blocks = max(1, primary_budget // primary_bpb)
    return primary_blocks, ssm_blocks
