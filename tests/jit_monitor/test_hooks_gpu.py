# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""JIT monitor tests with real GPU compilers and hooks."""

from unittest import mock

import pytest

from vllm.utils import jit_monitor

try:
    import torch

    _HAS_CUDA = torch.cuda.is_available()
except ImportError:
    _HAS_CUDA = False

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

pytestmark = pytest.mark.skipif(
    not (_HAS_CUDA and _HAS_TRITON),
    reason="Requires CUDA GPU and Triton",
)


if _HAS_TRITON:

    @triton.jit
    def _add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.load(y_ptr + offs, mask=mask)
        tl.store(out_ptr + offs, x + y, mask=mask)


def _run_add_kernel(n: int, block: int = 256, offset: int = 0) -> None:
    """Launch `_add_kernel` with vectors of length *n*."""
    x = torch.randn(n + offset, device="cuda")[offset:]  # affect alignment
    y = torch.randn(n, device="cuda")
    out = torch.empty(n, device="cuda")
    grid = ((n + block - 1) // block,)
    _add_kernel[grid](x, y, out, n, BLOCK=block)
    torch.accelerator.synchronize()


def test_no_warning_on_cached_shape():
    _run_add_kernel(1024)

    jit_monitor.activate()
    with mock.patch.object(jit_monitor.logger, "warning_once") as w:
        _run_add_kernel(1024)
    w.assert_not_called()


def test_warning_on_new_constexpr():
    _run_add_kernel(1024, block=256)

    jit_monitor.activate()
    with mock.patch.object(jit_monitor.logger, "warning_once") as w:
        # Different BLOCK (a tl.constexpr) forces recompilation.
        _run_add_kernel(1024, block=512)
    w.assert_called()
    msg = w.call_args[0][0] % w.call_args[0][1:]
    assert "_add_kernel" in msg


def test_verbose_warning_on_each_new_pointer_alignment():
    _run_add_kernel(1024)

    jit_monitor.activate(verbose=True)
    with (
        mock.patch.object(jit_monitor.logger, "warning") as w,
        mock.patch.object(jit_monitor.logger, "warning_once") as w_once,
    ):
        _run_add_kernel(1024, offset=1)
    assert w.called
    w_once.assert_not_called()


@pytest.mark.parametrize("opt_level", [None, 2])
def test_cutedsl_monitor_preserves_cache_options(monkeypatch, opt_level):
    """Cache provenance stays stable across monitor activation."""
    import cutlass.cute as cute
    from cutlass.base_dsl.compiler import CompileCallable

    compiler = CompileCallable()
    monkeypatch.setattr(cute, "compile", compiler)
    jit_monitor.activate()
    if opt_level is not None:
        option = cute.OptLevel(opt_level)
        compiler = compiler[option]
        monitored = cute.compile[option]
    else:
        monitored = cute.compile

    assert [
        option.serialize() for option in monitored._compile_options.options.values()
    ] == [option.serialize() for option in compiler._compile_options.options.values()]


def _worker_cutedsl_cache_options(worker):
    import cutlass.cute as cute

    assert jit_monitor.is_active()
    return tuple(
        option.serialize() for option in cute.compile._compile_options.options.values()
    )


def test_llm_cutedsl_cache_options_match_warmup(vllm_runner, monkeypatch):
    """Worker startup preserves the compiler's pre-monitor cache identity."""
    from cutlass.base_dsl.compiler import CompileCallable

    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    expected = tuple(
        option.serialize()
        for option in CompileCallable()._compile_options.options.values()
    )
    with vllm_runner(
        "facebook/opt-125m",
        max_model_len=32,
        max_num_seqs=1,
        max_num_batched_tokens=32,
        gpu_memory_utilization=0.1,
        kernel_config={"enable_jit_warmup": True},
        compilation_config={"mode": 0, "cudagraph_mode": "NONE"},
    ) as runner:
        assert runner.llm.collective_rpc(_worker_cutedsl_cache_options) == [expected]
