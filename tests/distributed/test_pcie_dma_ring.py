# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gzip
import json
from contextlib import nullcontext
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.distributed.device_communicators.pcie_dma_ring import PcieDmaRing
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
    comm = PcieDmaRing(
        dist.group.WORLD,
        device,
        all_reduce_min_bytes=16 << 20,
        sharded_min_bytes=0,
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


def _sharded_worker(rank: int, rendezvous: str) -> None:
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
    comm = PcieDmaRing(
        dist.group.WORLD,
        device,
        all_reduce_min_bytes=0,
        sharded_min_bytes=1 << 20,
        max_bytes=32 << 20,
        shard_numels=(1024 * 1024,),
    )
    try:
        assert not comm.disabled
        generator = torch.Generator(device=device).manual_seed(rank)
        full = torch.randn(
            2048, 1024, generator=generator, dtype=torch.bfloat16, device=device
        )
        assert not comm.should_use(full)
        assert comm.should_use_sharded(full, full.numel())
        expected = torch.empty_like(full[:1024])
        dist.reduce_scatter_tensor(expected, full)
        torch.testing.assert_close(comm.reduce_scatter(full), expected, rtol=0, atol=0)
        shard = full[:1024].contiguous()
        gathered = torch.empty_like(full)
        dist.all_gather_into_tensor(gathered, shard)
        torch.testing.assert_close(comm.all_gather(shard), gathered, rtol=0, atol=0)
        # Gathers only move bytes: packed KV rows ride the ring as BF16 words.
        rows = torch.randint(
            0, 256, (2048, 656), generator=generator, dtype=torch.uint8, device=device
        )
        words = rows.reshape(-1).view(torch.bfloat16)
        out = torch.empty(2 * rows.numel(), dtype=torch.uint8, device=device)
        assert comm.should_use_sharded(words, 2 * words.numel())
        comm.all_gather(words, out=out.view(torch.bfloat16))
        expected_rows = torch.empty_like(out)
        dist.all_gather_into_tensor(expected_rows, rows.reshape(-1))
        assert torch.equal(out, expected_rows)
        # An all-reduce as the ring's two phases equals NCCL's reduce-scatter
        # followed by its all-gather.
        shard = comm.reduce_scatter(full)
        reduced = comm.all_gather(shard)
        nccl_shard = torch.empty_like(shard)
        dist.reduce_scatter_tensor(nccl_shard, full)
        nccl_reduced = torch.empty_like(full)
        dist.all_gather_into_tensor(nccl_reduced, nccl_shard)
        torch.testing.assert_close(reduced, nccl_reduced, rtol=0, atol=0)
    finally:
        comm.destroy()
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.accelerator.device_count() < 2
    or not current_platform.is_device_capability_family(120),
    reason="Requires two SM120/SM121 GPUs with FlashInfer B12X DMA",
)
def test_sharded_collectives_without_int8_all_reduce(tmp_path):
    """BF16 reduce-scatter and all-gather match NCCL with INT8 all-reduce off."""
    mp.spawn(_sharded_worker, args=(str(tmp_path / "rendezvous"),), nprocs=2)


@pytest.mark.skipif(
    torch.accelerator.device_count() < 2
    or not current_platform.is_device_capability_family(120),
    reason="Requires two SM120/SM121 GPUs with FlashInfer B12X DMA",
)
@pytest.mark.parametrize("captured", [False, True])
def test_dma_native_preserves_cached_caller_stream(tmp_path, captured):
    """Native DMA preserves the stream used by subsequent PyNccl ops."""
    mp.spawn(_native_worker, args=(str(tmp_path / "rendezvous"), captured), nprocs=2)


@pytest.mark.skipif(
    torch.accelerator.device_count() < 2
    or not current_platform.is_device_capability_family(120),
    reason="Requires two SM120/SM121 GPUs with FlashInfer B12X DMA",
)
def test_sequential_prefill_replays_only_exact_small_buckets(
    vllm_runner, monkeypatch, tmp_path
):
    """Small exact buckets replay; neighboring lengths retain native reduction order."""
    from vllm import SamplingParams

    monkeypatch.setenv("VLLM_ALLREDUCE_INT8_MIN_MB", "1")
    params = SamplingParams(temperature=0, max_tokens=1, ignore_eos=True)
    with vllm_runner(
        "facebook/opt-125m",
        dtype="bfloat16",
        tensor_parallel_size=2,
        disable_custom_all_reduce=True,
        enable_flashinfer_autotune=False,
        gpu_memory_utilization=0.1,
        max_model_len=2048,
        max_num_batched_tokens=2048,
        max_num_seqs=1,
        enable_prefix_caching=False,
        enforce_eager=True,
        profiler_config={
            "profiler": "torch",
            "torch_profiler_dir": str(tmp_path),
            "torch_profiler_with_stack": False,
            "ignore_frontend": True,
        },
    ) as runner:
        for tokens in (1024, 1025):
            prompt = {"prompt_token_ids": [42] * tokens}
            expected = runner.llm.generate(prompt, params, use_tqdm=False)
            runner.llm.start_profile(f"dma-small-{tokens}", max_iterations=8)
            try:
                actual = runner.llm.generate(prompt, params, use_tqdm=False)
            finally:
                runner.llm.stop_profile()
            assert actual[0].outputs[0].token_ids == expected[0].outputs[0].token_ids

    for tokens in (1024, 1025):
        traces = list(tmp_path.rglob(f"*dma-small-{tokens}*.json.gz"))
        assert len(traces) == 2
        for trace in traces:
            with gzip.open(trace, "rt") as source:
                events = json.load(source)["traceEvents"]
            dma = [
                event
                for event in events
                if event.get("cat") == "kernel"
                and "dma_kernels" in event.get("name", "")
            ]
            assert dma, f"{trace.name}: prefill did not exercise DMA"
            assert all(
                bool(event["args"].get("graph id")) == (tokens == 1024) for event in dma
            ), f"{trace.name}: unexpected native/replay dispatch"
