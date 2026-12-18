# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import time
from collections.abc import Callable, Sized
from concurrent.futures import Future
from multiprocessing import Lock
from typing import Any

import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm.platforms import current_platform
from vllm.utils.network_utils import (
    aiter_requires_tcp_store,
    get_distributed_init_method,
    get_file_store_init_method,
    get_ip,
    get_open_port,
)
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.executor.abstract import Executor
from vllm.v1.executor.vllm_net_devices import set_worker_net_device
from vllm.v1.outputs import AsyncModelRunnerOutput, DraftTokenIds, ModelRunnerOutput
from vllm.v1.serial_utils import run_method
from vllm.v1.worker.worker_base import WorkerWrapperBase

# Default microsecond sleep between cudaEventQuery polls in
# `_PollingAsyncOutputFuture.wait_briefly()` when
# `VLLM_ASYNC_OUTPUT_POLL_SLEEP_US` is unset (< 0).
_DEFAULT_UNIPROC_POLL_SLEEP_US = 50


def _yield_cpu() -> None:
    if hasattr(os, "sched_yield"):
        os.sched_yield()
    else:
        time.sleep(0)


def _supports_async_poll(output: AsyncModelRunnerOutput) -> bool:
    inner = getattr(output, "_output", None)
    if isinstance(inner, AsyncModelRunnerOutput):
        return _supports_async_poll(inner)
    return callable(getattr(output, "is_ready", None))


class AsyncOutputFuture(Future):
    def __init__(self, async_output: AsyncModelRunnerOutput, single_value: bool):
        self.async_output = async_output
        self.single_value = single_value
        super().__init__()

    def _resolve(self) -> None:
        if not super().done():
            try:
                output = self.async_output.get_output()
                self.set_result(output if self.single_value else [output])
            except Exception as e:
                self.set_exception(e)

    def result(self, timeout=None):
        if timeout is not None:
            raise RuntimeError("timeout not implemented")

        self._resolve()
        return super().result()


class _PollingAsyncOutputFuture(AsyncOutputFuture):
    """Non-blocking polling variant of `AsyncOutputFuture` for `EngineCoreProc`.

    Exposes `poll()` and `wait_briefly(pending, deadline)` so
    `EngineCoreProc._handle_inputs_while_waiting()` can ingest incoming
    ADD/ABORT requests concurrently while the GPU executes prior steps, and
    settle outputs once `cudaEventQuery` reports completion without entering a
    blocking `cudaEventSynchronize` call.
    """

    def __init__(
        self,
        async_output: AsyncModelRunnerOutput,
        single_value: bool,
        poll_sleep_us: int,
    ):
        super().__init__(async_output, single_value)
        self._poll_sleep_s = poll_sleep_us * 1e-6 if poll_sleep_us > 0 else 0.0

    def poll(self) -> bool:
        if super().done():
            return True
        try:
            if not self.async_output.is_ready():  # type: ignore[attr-defined]
                return False
        except Exception:
            # Surface device errors via get_output() in _resolve().
            pass
        self._resolve()
        return True

    def wait_briefly(self, pending: Sized, deadline: float) -> None:
        monotonic = time.monotonic
        sleep_s = self._poll_sleep_s
        is_ready = self.async_output.is_ready  # type: ignore[attr-defined]
        while not pending and monotonic() < deadline:
            try:
                if is_ready():
                    return
            except Exception:
                return
            if sleep_s > 0.0:
                remaining = deadline - monotonic()
                if remaining <= 0.0:
                    return
                time.sleep(min(sleep_s, remaining))
            else:
                _yield_cpu()


class UniProcExecutor(Executor):
    def _init_executor(self) -> None:
        """Initialize the worker and load the model."""
        self.driver_worker = WorkerWrapperBase(rpc_rank=0)
        distributed_init_method, rank, local_rank = self._distributed_args()
        kwargs = dict(
            vllm_config=self.vllm_config,
            local_rank=local_rank,
            rank=rank,
            distributed_init_method=distributed_init_method,
            is_driver_worker=True,
            shared_worker_lock=Lock(),
        )

        # Set net device env vars for the worker if VLLM_GPU_NIC_PCIE_MAPPING is set
        set_worker_net_device(local_rank, self.vllm_config)

        self.driver_worker.init_worker(all_kwargs=[kwargs])
        self.driver_worker.init_device()

        if envs.VLLM_ELASTIC_EP_SCALE_UP_LAUNCH:
            self.driver_worker.elastic_ep_execute("load_model")
        else:
            self.driver_worker.load_model()
        current_platform.update_block_size_for_backend(self.vllm_config)

    def _distributed_args(self) -> tuple[str, int, int]:
        """Return (distributed_init_method, rank, local_rank)."""
        if aiter_requires_tcp_store():
            distributed_init_method = get_distributed_init_method(
                get_ip(), get_open_port()
            )
        else:
            distributed_init_method = get_file_store_init_method()
        # set local rank as the device index if specified
        device_info = self.vllm_config.device_config.device.__str__().split(":")
        local_rank = int(device_info[1]) if len(device_info) > 1 else 0
        return distributed_init_method, 0, local_rank

    def collective_rpc(  # type: ignore[override]
        self,
        method: str | Callable,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        non_block: bool = False,
        single_value: bool = False,
    ) -> Any:
        if kwargs is None:
            kwargs = {}

        if not non_block:
            result = run_method(self.driver_worker, method, args, kwargs)
            if isinstance(result, AsyncModelRunnerOutput):
                result = result.get_output()
            return result if single_value else [result]

        try:
            result = run_method(self.driver_worker, method, args, kwargs)
            if isinstance(result, AsyncModelRunnerOutput):
                if envs.VLLM_UNIPROC_ASYNC_OUTPUT_POLL and _supports_async_poll(result):
                    poll_sleep_us = envs.VLLM_ASYNC_OUTPUT_POLL_SLEEP_US
                    if poll_sleep_us < 0:
                        poll_sleep_us = _DEFAULT_UNIPROC_POLL_SLEEP_US
                    return _PollingAsyncOutputFuture(
                        result, single_value, poll_sleep_us
                    )
                return AsyncOutputFuture(result, single_value)
            future = Future[Any]()
            future.set_result(result if single_value else [result])
        except Exception as e:
            future = Future[Any]()
            future.set_exception(e)
        return future

    def execute_model(  # type: ignore[override]
        self, scheduler_output: SchedulerOutput, non_block: bool = False
    ) -> ModelRunnerOutput | None | Future[ModelRunnerOutput | None]:
        output = self.collective_rpc(
            "execute_model",
            args=(scheduler_output,),
            non_block=non_block,
            single_value=True,
        )
        # In non-blocking mode, surface any exception as early as possible.
        if non_block and output.done():
            # Raise the exception in-line if the task failed.
            output.result()
        return output

    def sample_tokens(  # type: ignore[override]
        self, grammar_output: GrammarOutput | None, non_block: bool = False
    ) -> ModelRunnerOutput | None | Future[ModelRunnerOutput | None]:
        return self.collective_rpc(
            "sample_tokens",
            args=(grammar_output,),
            non_block=non_block,
            single_value=True,
        )

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        return self.collective_rpc("take_draft_token_ids", single_value=True)

    def check_health(self) -> None:
        # UniProcExecutor will always be healthy as long as
        # it's running.
        return

    def shutdown(self) -> None:
        if worker := self.driver_worker:
            worker.shutdown()

    @classmethod
    def supports_async_scheduling(cls) -> bool:
        return True


class ExecutorWithExternalLauncher(UniProcExecutor):
    """An executor that uses external launchers to launch engines,
    specially designed for torchrun-compatible launchers, for
    offline inference with tensor parallelism.

    see https://github.com/vllm-project/vllm/issues/11400 for
    the motivation, and examples/features/torchrun/torchrun_example_offline.py
    for the usage example.

    The key idea: although it is tensor-parallel inference, we only
    create one worker per executor, users will launch multiple
    engines with torchrun-compatible launchers, and all these engines
    work together to process the same prompts. When scheduling is
    deterministic, all the engines will generate the same outputs,
    and they don't need to synchronize the states with each other.
    """

    def _init_executor(self) -> None:
        """Initialize the worker and load the model."""
        assert not envs.VLLM_ENABLE_V1_MULTIPROCESSING, (
            "To get deterministic execution, "
            "please set VLLM_ENABLE_V1_MULTIPROCESSING=0"
        )
        super()._init_executor()

    def _distributed_args(self) -> tuple[str, int, int]:
        # engines are launched in torchrun-compatible launchers
        # so we can use the env:// method.
        # required env vars:
        # - RANK
        # - LOCAL_RANK
        # - MASTER_ADDR
        # - MASTER_PORT
        distributed_init_method = "env://"
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        return distributed_init_method, rank, local_rank

    def determine_available_memory(self) -> list[int]:  # in bytes
        # we need to get the min across all ranks.
        memory = super().determine_available_memory()
        from vllm.distributed.parallel_state import get_world_group

        cpu_group = get_world_group().cpu_group
        memory_tensor = torch.tensor([memory], device="cpu", dtype=torch.int64)
        dist.all_reduce(memory_tensor, group=cpu_group, op=dist.ReduceOp.MIN)
        return [memory_tensor.item()]

    def shutdown(self) -> None:
        super().shutdown()
        # Release vLLM's communicators (TP/PP/DP/EP groups) now, as
        # MultiprocExecutor's workers do. Left alive, they are torn down by
        # static destructors at interpreter exit, where newer RCCL aborts the
        # process ("terminate called without an active exception"). The world
        # group and the default process group may belong to the launcher, so
        # they stay.
        from vllm.distributed.parallel_state import destroy_model_parallel

        destroy_model_parallel()
