# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.distributed.device_communicators.int8_ring_all_reduce import Int8RingAllReduce
from vllm.platforms import current_platform
from vllm.utils.torch_utils import current_stream


def _native_worker(rank: int, rendezvous: str, captured: bool) -> None:
    device = torch.device("cuda", rank)
    torch.accelerator.set_device_index(device)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=120),
        device_id=device,
    )
    comm = Int8RingAllReduce(
        dist.group.WORLD,
        device,
        min_bytes=16 << 20,
        max_bytes=32 << 20,
        replay_numels=(8192 * 1024,),
    )
    try:
        assert not comm.disabled
        source = torch.full((8192, 1024), rank + 1, dtype=torch.bfloat16, device=device)
        caller = torch.cuda.Stream(device=device)
        caller.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(caller):
            eager = comm.all_reduce(source)
            caller.synchronize()
            graph = torch.cuda.CUDAGraph()
            capture = (
                torch.cuda.graph(graph, stream=caller) if captured else nullcontext()
            )
            with capture:
                output = comm.all_reduce(source, use_eager_replay=False)
                actual_stream = torch.cuda.current_stream(device).cuda_stream
                cached_stream = current_stream().cuda_stream
            if captured:
                graph.replay()
            caller.synchronize()
            torch.testing.assert_close(output, eager, rtol=0, atol=0)
            torch.testing.assert_close(
                output, torch.full_like(output, 3), rtol=0, atol=0
            )
            assert cached_stream == actual_stream
    finally:
        comm.destroy()
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.accelerator.device_count() < 2
    or not current_platform.is_device_capability_family(120),
    reason="Requires two SM120/SM121 GPUs with FlashInfer B12X DMA",
)
@pytest.mark.parametrize("captured", [False, True])
def test_dma_native_preserves_cached_caller_stream(tmp_path, captured):
    """Native DMA preserves the stream used by subsequent PyNccl ops."""
    mp.spawn(_native_worker, args=(str(tmp_path / "rendezvous"), captured), nprocs=2)
