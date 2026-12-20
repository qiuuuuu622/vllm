# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline unit tests for B300 fastboot, CuTe AOT scoping, comm init, and EPLB CoW."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import os
import sys
import types
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.envs_compile_factors import COMPILE_FACTORS, NOT_COMPILE_FACTORS

# ---------------------------------------------------------------------------
# Helpers for importing CuTe modules without a CUDA GPU / cutlass installation
# ---------------------------------------------------------------------------


def _load_latent_moe_tail_with_stubs(monkeypatch: pytest.MonkeyPatch):
    """Import `allreduce_rmsnorm_reduce_scatter_early_exit` with lightweight
    CPU-only stubs for `cutlass` and `cuda.bindings.driver` when absent."""
    fake_tensors: list[dict] = []
    fake_streams: list[object] = []
    compiled_calls: list[tuple[object, tuple, dict]] = []

    class _FakeScalar:
        def __init__(self, value):
            self.value = value

        def __repr__(self) -> str:
            return f"{type(self).__name__}({self.value!r})"

    class _BFloat16(_FakeScalar):
        pass

    class _Float32(_FakeScalar):
        pass

    class _Int32(_FakeScalar):
        pass

    class _Int64(_FakeScalar):
        pass

    class _Uint16(_FakeScalar):
        pass

    class _Uint32(_FakeScalar):
        pass

    class _SymInt32:
        _counter = 0

        def __init__(self, divisibility: int = 1):
            type(self)._counter += 1
            self.uid = type(self)._counter
            self.divisibility = divisibility

    class _FakeTensor:
        def __init__(self, dtype, shape, stride_order, assumed_align):
            self.element_type = dtype
            self.shape = shape
            self.stride_order = stride_order
            self.assumed_align = assumed_align

    class _FakeStream:
        pass

    def _make_fake_compact_tensor(
        dtype, shape, *, stride_order=None, assumed_align=1
    ):
        t = _FakeTensor(dtype, shape, stride_order, assumed_align)
        fake_tensors.append(
            {
                "dtype": dtype,
                "shape": shape,
                "stride_order": stride_order,
                "assumed_align": assumed_align,
            }
        )
        return t

    def _make_fake_stream(*args, **kwargs):
        s = _FakeStream()
        fake_streams.append(s)
        return s

    def _compile(kernel, *args, **kwargs):
        compiled_calls.append((kernel, args, kwargs))
        return lambda *a, **k: None

    # Build minimal module hierarchy for `cutlass` and `cuda.bindings.driver`.
    cuda_mod = ModuleType("cuda")
    cuda_bindings = ModuleType("cuda.bindings")
    cuda_driver = ModuleType("cuda.bindings.driver")

    class _CUstream:
        def __init__(self, ptr):
            self.ptr = ptr

    cuda_driver.CUstream = _CUstream  # type: ignore[attr-defined]
    cuda_bindings.driver = cuda_driver  # type: ignore[attr-defined]
    cuda_mod.bindings = cuda_bindings  # type: ignore[attr-defined]

    class _Constexpr:
        def __class_getitem__(cls, item):
            return item

    cutlass_mod = ModuleType("cutlass")
    cutlass_mod.BFloat16 = _BFloat16  # type: ignore[attr-defined]
    cutlass_mod.Float32 = _Float32  # type: ignore[attr-defined]
    cutlass_mod.Int32 = _Int32  # type: ignore[attr-defined]
    cutlass_mod.Int64 = _Int64  # type: ignore[attr-defined]
    cutlass_mod.Uint16 = _Uint16  # type: ignore[attr-defined]
    cutlass_mod.Uint32 = _Uint32  # type: ignore[attr-defined]
    cutlass_mod.Constexpr = _Constexpr  # type: ignore[attr-defined]

    cute_mod = ModuleType("cutlass.cute")
    cute_mod.Tensor = object  # type: ignore[attr-defined]
    cute_mod.Pointer = object  # type: ignore[attr-defined]
    cute_mod.jit = lambda fn: fn  # type: ignore[attr-defined]
    cute_mod.kernel = lambda fn: fn  # type: ignore[attr-defined]
    cute_mod.sym_int32 = lambda divisibility=1: _SymInt32(divisibility)  # type: ignore[attr-defined]
    cute_mod.compile = _compile  # type: ignore[attr-defined]

    cute_runtime = ModuleType("cutlass.cute.runtime")
    cute_runtime.make_fake_compact_tensor = _make_fake_compact_tensor  # type: ignore[attr-defined]
    cute_runtime.make_fake_stream = _make_fake_stream  # type: ignore[attr-defined]
    cute_runtime.from_dlpack = lambda wrapper, assumed_align=16: SimpleNamespace(  # type: ignore[attr-defined]
        wrapper=wrapper,
        assumed_align=assumed_align,
        mark_compact_shape_dynamic=lambda **kw: SimpleNamespace(
            wrapper=wrapper, assumed_align=assumed_align, dynamic=kw
        ),
    )
    cute_mod.runtime = cute_runtime  # type: ignore[attr-defined]
    cutlass_mod.cute = cute_mod  # type: ignore[attr-defined]

    mlir_mod = ModuleType("cutlass._mlir")
    mlir_mod.ir = SimpleNamespace()  # type: ignore[attr-defined]
    mlir_dialects = ModuleType("cutlass._mlir.dialects")
    mlir_dialects.llvm = SimpleNamespace()  # type: ignore[attr-defined]
    mlir_dialects.vector = SimpleNamespace()  # type: ignore[attr-defined]
    cutlass_dsl = ModuleType("cutlass.cutlass_dsl")
    cutlass_dsl.T = SimpleNamespace()  # type: ignore[attr-defined]
    cutlass_dsl.dsl_user_op = lambda fn: fn  # type: ignore[attr-defined]

    for name, mod in (
        ("cuda", cuda_mod),
        ("cuda.bindings", cuda_bindings),
        ("cuda.bindings.driver", cuda_driver),
        ("cutlass", cutlass_mod),
        ("cutlass.cute", cute_mod),
        ("cutlass.cute.runtime", cute_runtime),
        ("cutlass._mlir", mlir_mod),
        ("cutlass._mlir.dialects", mlir_dialects),
        ("cutlass.cutlass_dsl", cutlass_dsl),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    # Stub lightweight moe_output so importing the CuTe module stays fast/offline.
    moe_out_mod = ModuleType("vllm.model_executor.layers.fused_moe.moe_output")
    moe_out_mod.UnfinalizedMoEOutput = type("UnfinalizedMoEOutput", (), {})  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, moe_out_mod.__name__, moe_out_mod)

    # Ensure fresh load against our stubs.
    prim_name = "vllm.models.common.ops.moe_tail_fusion.primitives"
    mod_name = (
        "vllm.models.kimi_k3.nvidia.ops.cute_dsl.latent_moe_tail."
        "allreduce_rmsnorm_reduce_scatter_early_exit"
    )
    monkeypatch.delitem(sys.modules, prim_name, raising=False)
    monkeypatch.delitem(sys.modules, mod_name, raising=False)

    repo_root = Path(__file__).resolve().parents[1]
    prim_spec = importlib.util.spec_from_file_location(
        prim_name,
        repo_root / "vllm/models/common/ops/moe_tail_fusion/primitives.py",
    )
    assert prim_spec and prim_spec.loader
    prim_mod = importlib.util.module_from_spec(prim_spec)
    monkeypatch.setitem(sys.modules, prim_name, prim_mod)
    prim_spec.loader.exec_module(prim_mod)

    mod_spec = importlib.util.spec_from_file_location(
        mod_name,
        repo_root
        / "vllm/models/kimi_k3/nvidia/ops/cute_dsl/latent_moe_tail/"
        "allreduce_rmsnorm_reduce_scatter_early_exit.py",
    )
    assert mod_spec and mod_spec.loader
    target_mod = importlib.util.module_from_spec(mod_spec)
    monkeypatch.setitem(sys.modules, mod_name, target_mod)
    mod_spec.loader.exec_module(target_mod)

    return target_mod, SimpleNamespace(
        fake_tensors=fake_tensors,
        fake_streams=fake_streams,
        compiled_calls=compiled_calls,
        FakeTensor=_FakeTensor,
        FakeStream=_FakeStream,
        SymInt32=_SymInt32,
        BFloat16=_BFloat16,
        Float32=_Float32,
        Int32=_Int32,
        Int64=_Int64,
        Uint32=_Uint32,
    )


# ---------------------------------------------------------------------------
# 1. latent_moe_tail: symbolic AOT compile, parallel init, 1-slab symm_mem
# ---------------------------------------------------------------------------


def test_latent_moe_tail_compile_uses_symbolic_fakes_and_matches_runtime_abi(
    monkeypatch: pytest.MonkeyPatch,
):
    mod, ctx = _load_latent_moe_tail_with_stubs(monkeypatch)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)

    # Create capacity-128 workspace descriptors on CPU (never passed live to cute.compile).
    max_cap = 128
    tp_size, latent_dim, hidden_dim, shard_dim = 8, 3584, 7168, 896
    latent_output = torch.empty((max_cap, latent_dim), dtype=torch.bfloat16)
    routed_ws = torch.empty(
        (3 * max_cap * tp_size * latent_dim // 2,), dtype=torch.float32
    )
    routed_flags = torch.zeros(9, dtype=torch.uint32)
    shared_output = torch.empty((max_cap, hidden_dim), dtype=torch.bfloat16)
    shared_ws = torch.empty(
        (3, max_cap, tp_size, shard_dim), dtype=torch.bfloat16
    )
    shared_flags = torch.zeros(12, dtype=torch.int32)
    shared_peer_ptrs = torch.zeros(tp_size, dtype=torch.int64)

    # Guard against any live torch.empty allocation inside compile_kernel / compile_wide_flat_kernel.
    orig_empty = torch.empty

    def _forbid_empty(*args, **kwargs):
        raise AssertionError("compile_kernel must not allocate live torch.empty tensors")

    monkeypatch.setattr(torch, "empty", _forbid_empty)
    try:
        # Simulate Boot 1 (multicast_ptr A, rms_eps 1e-6) and Boot 2 (multicast_ptr B, rms_eps 1e-5)
        # including a seven-CTA specialization (max_m=1, capacity=128).
        for boot_ptr, boot_eps in (
            (0x7F10_0000_0000, 1e-6),
            (0x7F90_1234_0000, 1e-5),
        ):
            mod._COMPILED.clear()
            mod.compile_kernel(
                rank=3,
                tp_size=tp_size,
                latent_dim=latent_dim,
                hidden_dim=hidden_dim,
                max_m=1,
                max_token_ctas=1,
                latent_output=latent_output,
                routed_workspace=routed_ws,
                routed_flags=routed_flags,
                routed_multicast_ptr=boot_ptr,
                shared_output=shared_output,
                shared_workspace=shared_ws,
                shared_flags=shared_flags,
                shared_peer_ptrs=shared_peer_ptrs,
                rms_eps=boot_eps,
                fp32_internal=False,
                top_k=16,
            )

        mod._WIDE_FLAT_COMPILED.clear()
        mod.compile_wide_flat_kernel(
            rank=3,
            tp_size=tp_size,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            max_m=max_cap,
            max_token_ctas=64,
            latent_output=latent_output,
            routed_workspace=routed_ws,
            routed_flags=routed_flags,
            routed_multicast_ptr=0x7FFF_0000_1000,
            shared_output=shared_output,
            shared_workspace=shared_ws,
            shared_flags=shared_flags,
            shared_peer_ptrs=shared_peer_ptrs,
            rms_eps=1e-6,
            fp32_internal=False,
        )
    finally:
        monkeypatch.setattr(torch, "empty", orig_empty)

    assert len(ctx.compiled_calls) == 3
    boot1_kernel, boot1_args, _ = ctx.compiled_calls[0]
    boot2_kernel, boot2_args, _ = ctx.compiled_calls[1]
    wf_kernel, wf_args, _ = ctx.compiled_calls[2]

    assert len(boot1_args) == 16
    assert len(wf_args) == 14
    assert boot1_kernel.rank == boot2_kernel.rank == 3

    # No live torch.Tensor or live multicast pointer ever reaches cute.compile.
    for args in (boot1_args, boot2_args, wf_args):
        assert not any(isinstance(a, torch.Tensor) for a in args)
        assert isinstance(args[5], ctx.Int64) and args[5].value == 0
        assert isinstance(args[12], ctx.Float32) and args[12].value == 0.0
        assert isinstance(args[13], ctx.FakeStream)

    # Check exact structural ABI match across Boot 1 vs Boot 2 (deterministic AOT key).
    def _sig(args):
        out = []
        for a in args:
            if isinstance(a, ctx.FakeTensor):
                shape = tuple(
                    "sym_i32" if isinstance(d, ctx.SymInt32) else d
                    for d in a.shape
                )
                out.append((a.element_type.__name__, shape, a.stride_order, a.assumed_align))
            elif isinstance(a, ctx.FakeStream):
                out.append("FakeStream")
            else:
                out.append((type(a).__name__, a.value))
        return out

    assert _sig(boot1_args) == _sig(boot2_args)

    # Verify static capacity shapes (128, not specialization max_m=1), row-major stride orders,
    # and independent SymInt32 objects across all 4 dynamic tensors.
    assert boot1_args[0].shape[1] == latent_dim and boot1_args[0].stride_order == (1, 0)
    assert boot1_args[1].shape == (latent_dim,) and boot1_args[1].stride_order == (0,)
    assert boot1_args[2].shape == (max_cap, latent_dim) and boot1_args[2].stride_order == (1, 0)
    assert boot1_args[3].shape == (3 * max_cap * tp_size * latent_dim,)
    assert boot1_args[4].element_type is ctx.Uint32 and boot1_args[4].shape == (9,)
    assert boot1_args[6].shape[1] == hidden_dim and boot1_args[6].stride_order == (1, 0)
    assert boot1_args[7].shape == (max_cap, hidden_dim) and boot1_args[7].stride_order == (1, 0)
    assert boot1_args[8].shape == (3, max_cap, tp_size, shard_dim)
    assert boot1_args[8].stride_order == (3, 2, 1, 0)
    assert boot1_args[9].element_type is ctx.Int32 and boot1_args[9].shape == (12,)
    assert boot1_args[10].element_type is ctx.Int64 and boot1_args[10].shape == (tp_size,)
    assert boot1_args[11].value == 1
    assert boot1_args[14].element_type is ctx.BFloat16 and boot1_args[14].shape[1] == 16
    assert boot1_args[15].element_type is ctx.Int32 and boot1_args[15].shape[1] == 16

    sym_uids = {
        boot1_args[idx].shape[0].uid for idx in (0, 6, 14, 15)
    }
    assert len(sym_uids) == 4, "Dynamic M dimensions must be independent SymInt32s"


def test_pooled_symmetric_workspaces_single_rendezvous_and_alignment(
    monkeypatch: pytest.MonkeyPatch,
):
    mod, _ = _load_latent_moe_tail_with_stubs(monkeypatch)
    rendezvous_calls: list[int] = []
    barrier_calls: list[object] = []
    peer_slabs = [torch.empty(1, dtype=torch.uint8) for _ in range(8)]

    class _FakeHandle:
        def __init__(self, slab: torch.Tensor, mc_ptr: int):
            self.buffer_size = slab.nbytes
            self.multicast_ptr = mc_ptr
            self._slab = slab

        def get_buffer(self, peer: int, shape, dtype):
            # Return distinct non-zero per-peer base addresses.
            return peer_slabs[peer]

    def _fake_empty(size, *, dtype, device):
        return torch.empty(size, dtype=dtype, device="cpu")

    def _fake_rendezvous(slab, group):
        rendezvous_calls.append(slab.nbytes)
        return _FakeHandle(slab, 0x7F00_1000_0000)

    monkeypatch.setattr(mod.symm_mem, "empty", _fake_empty)
    monkeypatch.setattr(mod.symm_mem, "rendezvous", _fake_rendezvous)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda _dev=None: None)
    monkeypatch.setattr(
        mod.dist,
        "barrier",
        lambda **kw: barrier_calls.append(kw),
    )

    pooled = mod.allocate_pooled_symmetric_workspaces(
        group=object(),
        tp_size=8,
        latent_dim=3584,
        hidden_dim=7168,
        max_m=16,
        device=torch.device("cpu"),
        include_mailbox=True,
    )

    assert len(rendezvous_calls) == 1
    assert len(barrier_calls) == 1
    assert pooled.mailbox is not None
    assert pooled.mailbox_multicast_ptr is not None

    # All 3 views are contiguous, properly typed, 4096-byte offset aligned,
    # non-overlapping, and initialized with the exact 0x80000000 Lamport sentinel.
    slab_base = pooled.slab.data_ptr()
    r_lo = pooled.routed_workspace.data_ptr()
    r_hi = r_lo + pooled.routed_workspace.nbytes
    s_lo = pooled.shared_workspace.data_ptr()
    s_hi = s_lo + pooled.shared_workspace.nbytes
    m_lo = pooled.mailbox.data_ptr()
    m_hi = m_lo + pooled.mailbox.nbytes

    assert r_lo - slab_base == 0
    assert (s_lo - slab_base) % 4096 == 0
    assert (m_lo - slab_base) % 4096 == 0
    assert r_hi <= s_lo and s_hi <= m_lo and m_hi <= slab_base + pooled.slab.nbytes

    assert pooled.routed_workspace.is_contiguous()
    assert pooled.shared_workspace.is_contiguous()
    assert pooled.mailbox.is_contiguous()
    assert pooled.shared_workspace.shape == (3, 16, 8, 896)
    assert pooled.mailbox.shape == (1, 16, 7168)

    assert torch.all(pooled.routed_workspace.view(torch.int32) == -0x80000000)
    assert torch.all(pooled.shared_workspace.view(torch.int32) == -0x80000000)
    assert torch.all(pooled.mailbox.view(torch.int32) == -0x80000000)

    assert pooled.routed_multicast_ptr == 0x7F00_1000_0000
    assert pooled.mailbox_multicast_ptr == 0x7F00_1000_0000 + (m_lo - slab_base)
    shared_offset = s_lo - slab_base
    expected_peers = [t.data_ptr() + shared_offset for t in peer_slabs]
    assert pooled.shared_peer_ptrs.tolist() == expected_peers

    # Null peer base pointer must still fail even with non-zero shared_offset.
    monkeypatch.setattr(
        _FakeHandle,
        "get_buffer",
        lambda self, peer, shape, dtype: SimpleNamespace(data_ptr=lambda: 0),
    )
    with pytest.raises(RuntimeError, match="shared LSA peer mapping"):
        mod.allocate_pooled_symmetric_workspaces(
            group=object(),
            tp_size=8,
            latent_dim=3584,
            hidden_dim=7168,
            max_m=16,
            device=torch.device("cpu"),
            include_mailbox=False,
        )


def test_collective_kernel_init_compiles_in_parallel_without_owner_barrier_loops(
    monkeypatch: pytest.MonkeyPatch,
):
    mod, ctx = _load_latent_moe_tail_with_stubs(monkeypatch)
    rendezvous_calls: list[int] = []
    barrier_calls: list[object] = []

    class _FakeHandle:
        def __init__(self, slab: torch.Tensor):
            self.buffer_size = slab.nbytes
            self.multicast_ptr = 0x7F00_2000_0000
            self._slab = slab

        def get_buffer(self, peer: int, shape, dtype):
            return self._slab

    orig_device = torch.device
    orig_empty = torch.empty
    orig_zeros = torch.zeros
    orig_tensor = torch.tensor

    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda _d=None: None)
    monkeypatch.setattr(
        torch.accelerator,
        "device_index",
        lambda _i: types.SimpleNamespace(__enter__=lambda s: None, __exit__=lambda *a: None),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (10, 3))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _d=None: SimpleNamespace(multi_processor_count=148),
    )
    monkeypatch.setattr(
        mod.torch,
        "device",
        lambda *args, **kw: orig_device("cpu"),
    )
    monkeypatch.setattr(
        mod.torch,
        "empty",
        lambda *args, **kw: orig_empty(*args, **{**kw, "device": "cpu"}),
    )
    monkeypatch.setattr(
        mod.torch,
        "zeros",
        lambda *args, **kw: orig_zeros(*args, **{**kw, "device": "cpu"}),
    )
    monkeypatch.setattr(
        mod.torch,
        "tensor",
        lambda *args, **kw: orig_tensor(*args, **{**kw, "device": "cpu"}),
    )
    monkeypatch.setattr(
        mod.symm_mem,
        "empty",
        lambda size, *, dtype, device: orig_empty(size, dtype=dtype, device="cpu"),
    )
    monkeypatch.setattr(
        mod.symm_mem,
        "rendezvous",
        lambda slab, group: (rendezvous_calls.append(slab.nbytes), _FakeHandle(slab))[1],
    )
    monkeypatch.setattr(
        mod.dist,
        "barrier",
        lambda **kw: barrier_calls.append(kw),
    )

    mod._COMPILED.clear()
    mod._WIDE_FLAT_COMPILED.clear()
    mod.CollectiveKernel(
        group=object(),
        rank=5,
        tp_size=8,
        latent_dim=3584,
        hidden_dim=7168,
        max_m=16,
        max_token_ctas=16,
        rms_eps=1e-6,
        fp32_internal=False,
        top_k=16,
    )

    # Standalone CollectiveKernel pools routed + shared into 1 rendezvous and
    # executes ONLY the 1 workspace-init barrier (zero per-rank compile barriers).
    assert len(rendezvous_calls) == 1
    assert len(barrier_calls) == 1
    # Compiled (1,1), (4,4), and (16,16) directly on rank 5 in parallel.
    assert len(ctx.compiled_calls) == 3


# ---------------------------------------------------------------------------
# 2. CuTe AOT cache nuclear invalidation fix
# ---------------------------------------------------------------------------


def test_cute_aot_ignores_unrelated_vllm_edits_and_busts_on_cute_edits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    import vllm.utils.cute_dsl_aot_cache as aot

    fake_vllm = tmp_path / "site" / "vllm"
    files = {
        "__init__.py": "",
        "entrypoints/openai/api_server.py": "PORT = 8000\n",
        "v1/core/sched/scheduler.py": "STEP = 1\n",
        "model_executor/model_loader/default_loader.py": "LOADER = 1\n",
        "distributed/device_communicators/cuda_communicator.py": "COMM = 1\n",
        "cute_utils/mbarrier.py": "BARRIER = 1\n",
        "utils/cute_dsl_aot_cache.py": "AOT = 1\n",
        "models/kimi_k3/nvidia/ops/cute_dsl/latent_moe_tail/lamport_copy.py": "COPY = 1\n",
        "models/deepseek_v41/nvidia/specialized_decode/ampere/gemv.py": "GEMV = 1\n",
        "v1/attention/backends/flash_attn.py": "FA = 1\n",
        "distributed/device_communicators/pcie_ipc_vocab_all_to_all.py": "IPC = 1\n",
    }
    past = 1_000_000
    for rel, content in files.items():
        path = fake_vllm / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        os.utime(path, (past, past))

    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.delenv("VLLM_CUTE_AOT_HASH_FULL_VLLM", raising=False)
    monkeypatch.setattr(aot, "_cache_dir", None)
    monkeypatch.setattr(aot, "_SOURCE_PACKAGES", ("vllm",))
    monkeypatch.setattr(aot, "_BINARY_PACKAGES", ())
    monkeypatch.setattr(aot, "_KEY_DISTRIBUTIONS", ())
    monkeypatch.setattr(aot, "_runtime_libraries", lambda: [])
    monkeypatch.setattr(
        aot,
        "_hashed_roots",
        lambda pkg: [str(fake_vllm)] if pkg == "vllm" else [],
    )

    baseline = aot._code_identity()

    # Editing unrelated vllm files must NOT bust the CuTe AOT cache.
    for idx, rel in enumerate(
        (
            "entrypoints/openai/api_server.py",
            "v1/core/sched/scheduler.py",
            "model_executor/model_loader/default_loader.py",
            "distributed/device_communicators/cuda_communicator.py",
        ),
        start=1,
    ):
        p = fake_vllm / rel
        p.write_text(f"# unrelated edit {idx}\n")
        os.utime(p, (past + idx * 10, past + idx * 10))
    assert aot._code_identity() == baseline

    # Editing any CuTe-DSL-relevant file MUST bust the CuTe AOT cache.
    prev = baseline
    for idx, rel in enumerate(
        (
            "cute_utils/mbarrier.py",
            "utils/cute_dsl_aot_cache.py",
            "models/kimi_k3/nvidia/ops/cute_dsl/latent_moe_tail/lamport_copy.py",
            "models/deepseek_v41/nvidia/specialized_decode/ampere/gemv.py",
            "v1/attention/backends/flash_attn.py",
            "distributed/device_communicators/pcie_ipc_vocab_all_to_all.py",
        ),
        start=10,
    ):
        p = fake_vllm / rel
        p.write_text(f"# cute edit {idx}\n")
        os.utime(p, (past + idx * 10, past + idx * 10))
        updated = aot._code_identity()
        assert updated != prev, f"Edit to {rel} failed to bust CuTe AOT cache"
        prev = updated

    # Escape hatch VLLM_CUTE_AOT_HASH_FULL_VLLM=1 restores full vllm hashing.
    monkeypatch.setenv("VLLM_CUTE_AOT_HASH_FULL_VLLM", "1")
    full_before = aot._code_identity()
    assert full_before != prev
    api_server = fake_vllm / "entrypoints/openai/api_server.py"
    api_server.write_text("PORT = 9000\n")
    os.utime(api_server, (past + 500, past + 500))
    assert aot._code_identity() != full_before


def test_cute_aot_unlisted_vllm_module_falls_back_to_per_file_hash(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    import vllm.utils.cute_dsl_aot_cache as aot

    fake_vllm = tmp_path / "vllm"
    covered_path = fake_vllm / "cute_utils" / "mbarrier.py"
    unlisted_path = fake_vllm / "entrypoints" / "ad_hoc_kernel.py"
    covered_path.parent.mkdir(parents=True)
    unlisted_path.parent.mkdir(parents=True)
    covered_path.write_text("X = 1\n")
    unlisted_path.write_text("Y = 1\n")

    monkeypatch.delenv("VLLM_CUTE_AOT_HASH_FULL_VLLM", raising=False)
    monkeypatch.setattr(
        aot,
        "_hashed_roots",
        lambda pkg: [str(fake_vllm)] if pkg == "vllm" else [],
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.cute_utils.mbarrier",
        SimpleNamespace(__file__=str(covered_path)),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.entrypoints.ad_hoc_kernel",
        SimpleNamespace(__file__=str(unlisted_path)),
    )
    aot._module_identity.cache_clear()
    try:
        # Covered CuTe file relies on global _code_identity (no per-file digest).
        assert aot._module_identity("vllm.cute_utils.mbarrier") == (
            "vllm.cute_utils.mbarrier"
        )
        # Unlisted file outside CuTe scope automatically appends its content digest.
        id_v1 = aot._module_identity("vllm.entrypoints.ad_hoc_kernel")
        assert id_v1.startswith("vllm.entrypoints.ad_hoc_kernel@")
        unlisted_path.write_text("Y = 2\n")
        aot._module_identity.cache_clear()
        id_v2 = aot._module_identity("vllm.entrypoints.ad_hoc_kernel")
        assert id_v2 != id_v1

        # With VLLM_CUTE_AOT_HASH_FULL_VLLM=1, even unlisted files are covered.
        monkeypatch.setenv("VLLM_CUTE_AOT_HASH_FULL_VLLM", "1")
        assert aot._module_identity("vllm.entrypoints.ad_hoc_kernel") == (
            "vllm.entrypoints.ad_hoc_kernel"
        )
    finally:
        aot._module_identity.cache_clear()


def test_cute_aot_narrowed_scope_covers_all_real_cutlass_files_in_repo():
    import vllm.utils.cute_dsl_aot_cache as aot

    vllm_root = Path(__file__).resolve().parents[1] / "vllm"
    missed: list[str] = []
    for path in sorted(vllm_root.rglob("*.py")):
        rel = path.relative_to(vllm_root).as_posix()
        if rel == "utils/jit_monitor.py" or aot._is_vllm_cute_relpath(rel):
            continue
        source = path.read_text(errors="replace")
        if "cutlass" not in source:
            continue
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Import)
                and any(alias.name.split(".")[0] == "cutlass" for alias in node.names)
            ) or (
                isinstance(node, ast.ImportFrom)
                and node.level == 0
                and node.module
                and node.module.split(".")[0] == "cutlass"
            ):
                missed.append(rel)
                break
    assert not missed, f"Unlisted cutlass-importing files: {missed}"


# ---------------------------------------------------------------------------
# 3. Communicator init audit & speedups
# ---------------------------------------------------------------------------


def test_symm_mem_batch_invariant_short_circuits_before_rendezvous(
    monkeypatch: pytest.MonkeyPatch,
):
    from vllm.distributed.device_communicators import symm_mem

    fake_symm = MagicMock()
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setattr(symm_mem, "symm_mem_available", True)
    monkeypatch.setattr(symm_mem, "torch_symm_mem", fake_symm)

    comm = symm_mem.SymmMemCommunicator(object(), "cuda:0")
    assert comm.disabled is True
    fake_symm.empty.assert_not_called()
    fake_symm.rendezvous.assert_not_called()


@pytest.mark.parametrize(
    ("env_overrides", "expect_symm_mem_init"),
    [
        ({"VLLM_ALLREDUCE_USE_SYMM_MEM": "0"}, False),
        ({"VLLM_ALLREDUCE_USE_SYMM_MEM": "1", "VLLM_BATCH_INVARIANT": "1"}, False),
    ],
)
def test_cuda_communicator_skips_symm_mem_when_disabled_or_batch_invariant(
    monkeypatch: pytest.MonkeyPatch,
    env_overrides: dict[str, str],
    expect_symm_mem_init: bool,
):
    from vllm.distributed import parallel_state as ps
    from vllm.distributed.device_communicators import (
        cuda_communicator as cc,
        flashinfer_all_reduce as fi_ar,
        pynccl,
        symm_mem,
    )
    from vllm.distributed.device_communicators.base_device_communicator import (
        DeviceCommunicatorBase,
    )

    monkeypatch.delenv("VLLM_ALLREDUCE_USE_SYMM_MEM", raising=False)
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    monkeypatch.setenv("VLLM_ALLREDUCE_USE_FLASHINFER", "0")
    monkeypatch.setenv("VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC", "0")
    for k, v in env_overrides.items():
        monkeypatch.setenv(k, v)

    def _fake_base_init(
        self,
        cpu_group,
        device=None,
        device_group=None,
        unique_name="",
        global_ranks=None,
        global_world_size=None,
        use_all2all=False,
    ):
        self.cpu_group = cpu_group
        self.device = device or torch.device("cpu")
        self.device_group = device_group
        self.unique_name = unique_name
        self.rank = 0
        self.world_size = 8
        self.global_rank = 0
        self.global_world_size = 8
        self.ranks = list(range(8))
        self.use_all2all = use_all2all

    symm_cls = MagicMock()
    monkeypatch.setattr(DeviceCommunicatorBase, "__init__", _fake_base_init)
    monkeypatch.setattr(cc, "get_current_vllm_config_or_none", lambda: None)
    monkeypatch.setattr(cc, "_resolve_ag_rs_pcie_dma_min_bytes", lambda: 0)
    monkeypatch.setattr(cc, "is_symmetric_memory_enabled", lambda: False)
    monkeypatch.setattr(cc.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(cc.current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(ps, "_ENABLE_CUSTOM_ALL_REDUCE", False)
    monkeypatch.setattr(fi_ar, "fi_allreduce_supported", lambda _ws: False)
    monkeypatch.setattr(symm_mem, "symm_mem_all_reduce_supported", lambda _ws: True)
    monkeypatch.setattr(symm_mem, "SymmMemCommunicator", symm_cls)
    monkeypatch.setattr(
        pynccl,
        "PyNcclCommunicator",
        lambda group, device: SimpleNamespace(disabled=True),
    )

    comm = cc.CudaCommunicator(
        cpu_group=object(),
        device=torch.device("cpu"),
        unique_name="tp:0",
    )
    assert comm.use_torch_symm_mem is expect_symm_mem_init
    assert comm.symm_mem_comm is None
    symm_cls.assert_not_called()


def test_skip_p2p_check_bypasses_subprocess_probe(monkeypatch: pytest.MonkeyPatch):
    from vllm.distributed.device_communicators import custom_all_reduce as car

    monkeypatch.setenv("VLLM_SKIP_P2P_CHECK", "1")
    monkeypatch.setattr(
        car,
        "gpu_p2p_access_check",
        lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError("gpu_p2p_access_check must not run when VLLM_SKIP_P2P_CHECK=1")
        ),
    )
    seen_pairs: list[tuple[int, int]] = []
    monkeypatch.setattr(
        car.current_platform,
        "logical_device_id_to_visible_device_id",
        lambda idx: idx,
    )
    monkeypatch.setattr(
        torch.cuda,
        "can_device_access_peer",
        lambda a, b: (seen_pairs.append((a, b)), True)[1],
    )
    assert car._can_p2p(rank=0, world_size=8) is True
    assert seen_pairs == [(0, 1)]


@pytest.mark.parametrize(
    ("dp_size", "use_all2all", "eplb_comm", "expect_ep_is_tp", "expect_eplb_dev_comm"),
    [
        # Pure TP8 B300 with NIXL EPLB: EP aliases TP, EPLB skips PyNCCL.
        (1, False, "nixl", True, False),
        # Pure TP8 B300 with symm_mem EPLB: EP aliases TP, EPLB skips PyNCCL.
        (1, False, "symm_mem", True, False),
        # Pure TP8 B300 with pynccl EPLB: EP aliases TP, EPLB keeps PyNCCL.
        (1, False, "pynccl", True, True),
        # DP2 EP with all2all (e.g. PRO6000 RDMA): EP is distinct, NIXL EPLB skips PyNCCL.
        (2, True, "nixl", False, False),
    ],
)
def test_parallel_state_reuses_tp_for_ep_and_skips_unused_eplb_device_comm(
    monkeypatch: pytest.MonkeyPatch,
    dp_size: int,
    use_all2all: bool,
    eplb_comm: str,
    expect_ep_is_tp: bool,
    expect_eplb_dev_comm: bool,
):
    from vllm.distributed import parallel_state as ps

    created: dict[str, dict] = {}
    destroyed: list[str] = []

    class _FakeGroup:
        def __init__(self, group_ranks, name, use_device_communicator, use_all2all):
            self.group_ranks = group_ranks
            self.name = name
            self.rank_in_group = 0
            self.world_size = len(group_ranks[0])
            self.use_device_communicator = use_device_communicator
            self.use_all2all = use_all2all

        def destroy(self):
            destroyed.append(self.name)

    def _fake_init_group(
        group_ranks,
        local_rank,
        backend,
        use_message_queue_broadcaster=False,
        group_name=None,
        use_all2all=False,
        use_device_communicator=True,
    ):
        g = _FakeGroup(
            group_ranks, group_name, use_device_communicator, use_all2all
        )
        created[group_name] = {
            "group": g,
            "use_device_communicator": use_device_communicator,
            "use_all2all": use_all2all,
        }
        return g

    tp_size = 8
    world_size = dp_size * tp_size
    fake_config = SimpleNamespace(
        model_config=SimpleNamespace(is_moe=True, architecture="KimiK3ForCausalLM"),
        engram_config=None,
        parallel_config=SimpleNamespace(
            data_parallel_size=dp_size,
            enable_elastic_ep=False,
            use_all2all=use_all2all,
            enable_eplb=True,
            eplb_config=SimpleNamespace(rebalance=True, communicator=eplb_comm),
        ),
    )

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: world_size)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda _g: "nccl")
    monkeypatch.setattr(
        ps, "get_world_group", lambda: SimpleNamespace(local_rank=0, device_group=object())
    )
    monkeypatch.setattr(ps, "init_model_parallel_group", _fake_init_group)
    import vllm.config as vllm_cfg

    monkeypatch.setattr(vllm_cfg, "get_current_vllm_config", lambda: fake_config)

    # Reset parallel_state globals cleanly for the test.
    saved = {
        attr: getattr(ps, attr)
        for attr in ("_TP", "_TPC", "_ETP", "_ENGRAM_DP", "_DCP", "_PCP", "_PP", "_PP_SINGLE_STAGE", "_DP", "_EP", "_EPLB")
    }
    for attr in saved:
        setattr(ps, attr, None)
    try:
        ps.initialize_model_parallel(
            tensor_model_parallel_size=tp_size,
            pipeline_model_parallel_size=1,
            prefill_context_model_parallel_size=1,
            decode_context_model_parallel_size=1,
        )
        assert (ps._EP is ps._TP) is expect_ep_is_tp
        if expect_ep_is_tp:
            assert "ep" not in created
        else:
            assert "ep" in created and created["ep"]["use_all2all"] is True
        assert created["eplb"]["use_device_communicator"] is expect_eplb_dev_comm

        ps.destroy_model_parallel()
        assert destroyed.count("tp") == 1
        assert ("ep" in destroyed) is (not expect_ep_is_tp)
    finally:
        for attr, val in saved.items():
            setattr(ps, attr, val)


def test_nvml_is_fully_connected_caches_by_device_set(
    monkeypatch: pytest.MonkeyPatch,
):
    if (
        "vllm._C_stable_libtorch" not in sys.modules
        and importlib.util.find_spec("vllm._C_stable_libtorch") is None
    ):
        monkeypatch.setitem(
            sys.modules, "vllm._C_stable_libtorch", ModuleType("vllm._C_stable_libtorch")
        )
    from vllm.platforms import cuda as cuda_platform

    nvml_init_calls = 0
    p2p_calls = 0

    fake_pynvml = SimpleNamespace(
        NVML_P2P_CAPS_INDEX_NVLINK=0,
        NVML_P2P_STATUS_OK=0,
        NVMLError=RuntimeError,
        nvmlInit=lambda: _inc("init"),
        nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByIndex=lambda i: f"h{i}",
        nvmlDeviceGetP2PStatus=lambda h1, h2, cap: (_inc("p2p"), 0)[1],
    )

    def _inc(kind: str):
        nonlocal nvml_init_calls, p2p_calls
        if kind == "init":
            nvml_init_calls += 1
        else:
            p2p_calls += 1

    monkeypatch.setattr(cuda_platform, "pynvml", fake_pynvml)
    cuda_platform.NvmlCudaPlatform._is_fully_connected_cached.cache_clear()
    try:
        assert cuda_platform.NvmlCudaPlatform.is_fully_connected([0, 1, 2, 3]) is True
        assert cuda_platform.NvmlCudaPlatform.is_fully_connected([3, 2, 1, 0]) is True
        assert nvml_init_calls == 1
        assert p2p_calls == 6  # C(4, 2)
    finally:
        cuda_platform.NvmlCudaPlatform._is_fully_connected_cached.cache_clear()


# ---------------------------------------------------------------------------
# 4. Hybrid VMM-IPC + HBM D2D CoW for EPLB
# ---------------------------------------------------------------------------


def test_eplb_weight_cache_support_and_cache_key_fingerprinting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    import numpy as np

    from vllm.config import (
        AttentionConfig,
        CacheConfig,
        EPLBConfig,
        KernelConfig,
        ParallelConfig,
    )
    from vllm.config import parallel as parallel_cfg_mod
    from vllm.preload import daemon, protocol

    monkeypatch.setattr(protocol.current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(parallel_cfg_mod.current_platform, "supports_eplb", lambda: True)

    def _make_vllm_config(
        *,
        enable_eplb: bool,
        rebalance: bool = True,
        redundant: int = 8,
        initial_placement: str | None = None,
    ):
        model_config = SimpleNamespace(
            model=str(tmp_path),
            dtype=torch.bfloat16,
            quantization="modelopt_fp4",
            quantization_config=None,
            revision=None,
            hf_config=SimpleNamespace(architectures=["KimiK3ForCausalLM"]),
            hf_text_config=SimpleNamespace(),
            multimodal_config=None,
            is_moe=True,
        )
        eplb_cfg = EPLBConfig(
            num_redundant_experts=redundant if enable_eplb else 0,
            rebalance=rebalance,
            initial_placement=initial_placement if enable_eplb else None,
        )
        pc = ParallelConfig(
            tensor_parallel_size=8,
            enable_expert_parallel=enable_eplb,
            enable_eplb=enable_eplb,
            eplb_config=eplb_cfg,
        )
        return SimpleNamespace(
            model_config=model_config,
            parallel_config=pc,
            speculative_config=None,
            cache_config=CacheConfig(),
            engram_config=None,
            attention_config=AttentionConfig(),
            kernel_config=KernelConfig(),
        )

    # Default VLLM_IPC_CACHE_EPLB_COW=1 allows both daemon and loader with dynamic EPLB.
    monkeypatch.delenv("VLLM_IPC_CACHE_EPLB_COW", raising=False)
    cfg_dyn = _make_vllm_config(enable_eplb=True, rebalance=True, redundant=8)
    protocol.check_weight_cache_loader_support(cfg_dyn, cfg_dyn.model_config, is_draft=False)
    srv = daemon.WeightCacheDaemon(cfg_dyn, 0, 0, "unused", weight_cache_backend="vmm_ipc")
    # Daemon freezes its own runtime config to rebalance=False while keeping key accurate.
    assert srv.vllm_config.parallel_config.enable_eplb is True
    assert srv.vllm_config.parallel_config.eplb_config.rebalance is False
    assert srv.cache_key.enable_eplb is True
    assert srv.cache_key.num_redundant_experts == 8

    # Cache key distinguishes enable_eplb, num_redundant_experts, and initial placement.
    cfg_no_eplb = _make_vllm_config(enable_eplb=False, rebalance=False, redundant=0)
    srv_no_eplb = daemon.WeightCacheDaemon(cfg_no_eplb, 0, 0, "unused")
    assert set(srv.cache_key.mismatched_fields(srv_no_eplb.cache_key)) == {
        "enable_expert_parallel",
        "enable_eplb",
        "num_redundant_experts",
    }

    cfg_16 = _make_vllm_config(enable_eplb=True, rebalance=True, redundant=16)
    srv_16 = daemon.WeightCacheDaemon(cfg_16, 0, 0, "unused")
    assert srv.cache_key.mismatched_fields(srv_16.cache_key) == ["num_redundant_experts"]

    # Static placement (rebalance=False) matches the same daemon key as rebalance=True!
    cfg_static = _make_vllm_config(enable_eplb=True, rebalance=False, redundant=8)
    srv_static = daemon.WeightCacheDaemon(cfg_static, 0, 0, "unused")
    assert srv.cache_key.mismatched_fields(srv_static.cache_key) == []

    # Different initial_placement plan files produce distinct cache keys.
    plan_a = tmp_path / "plan_a.npz"
    plan_b = tmp_path / "plan_b.npz"
    np.savez(plan_a, phys2log=np.array([[0, 1, 2, 3]]), layer_ids=np.array([0]), world_size=2)
    np.savez(plan_b, phys2log=np.array([[3, 2, 1, 0]]), layer_ids=np.array([0]), world_size=2)
    srv_plan_a = daemon.WeightCacheDaemon(
        _make_vllm_config(enable_eplb=True, redundant=0, initial_placement=str(plan_a)),
        0,
        0,
        "unused",
    )
    srv_plan_b = daemon.WeightCacheDaemon(
        _make_vllm_config(enable_eplb=True, redundant=0, initial_placement=str(plan_b)),
        0,
        0,
        "unused",
    )
    assert srv_plan_a.cache_key.eplb_initial_placement_sha is not None
    assert srv_plan_a.cache_key.mismatched_fields(srv_plan_b.cache_key) == [
        "eplb_initial_placement_sha"
    ]

    # Disabling VLLM_IPC_CACHE_EPLB_COW rejects dynamic EPLB but still allows static EPLB.
    monkeypatch.setenv("VLLM_IPC_CACHE_EPLB_COW", "0")
    protocol.check_weight_cache_loader_support(cfg_static, cfg_static.model_config, is_draft=False)
    with pytest.raises(ValueError, match="VLLM_IPC_CACHE_EPLB_COW=1"):
        protocol.check_weight_cache_loader_support(cfg_dyn, cfg_dyn.model_config, is_draft=False)
    with pytest.raises(ValueError, match="VLLM_IPC_CACHE_EPLB_COW=1"):
        daemon.WeightCacheDaemon(cfg_dyn, 0, 0, "unused")


def test_hybrid_vmm_ipc_eplb_cow_clones_only_routed_experts_and_preserves_layouts():
    from vllm.model_executor.model_loader.ipc_weight_cache_loader import (
        _cow_clone_eplb_expert_weights,
        _shared_storage_ranges,
        _verify_no_shared_expert_weights,
    )
    from vllm.preload.ipc_backends.base import StorageRecord

    # Pack BOTH static and mutable routed-expert weights into ONE single shared slab
    # (exact memory model of VmmIPCBackend._ALIGNMENT = 512 packing).
    slab_bytes = 8192
    slab = torch.arange(slab_bytes, dtype=torch.uint8)
    slab_snapshot = slab.clone()
    storage = slab.untyped_storage()
    shared_ranges = _shared_storage_ranges(
        [StorageRecord(owner=slab, storage=storage, byte_offset=0)]
    )

    def _view(byte_offset: int, shape: tuple[int, ...], dtype: torch.dtype, stride=None):
        t = torch.empty(0, dtype=dtype)
        if stride is None:
            # Row-major contiguous stride
            s: list[int] = []
            acc = 1
            for dim in reversed(shape):
                s.append(acc)
                acc *= dim
            stride = tuple(reversed(s))
        t.set_(storage, byte_offset // dtype.itemsize, shape, stride)
        return t

    class _FakeMoELayer(nn.Module):
        def __init__(self):
            super().__init__()
            # Static weights inside the same VMM slab
            self.shared_experts = nn.Parameter(_view(512, (4, 16), torch.bfloat16), requires_grad=False)
            self.router = nn.Parameter(_view(1024, (4, 8), torch.bfloat16), requires_grad=False)
            self.w13_input_scale = nn.Parameter(_view(1536, (1,), torch.float32), requires_grad=False)

            # Mutable routed-expert weights + alias + non-contiguous transposed scale
            w13 = nn.Parameter(_view(2048, (4, 8, 8), torch.bfloat16), requires_grad=False)
            w13.is_shuffled = True  # custom attribute must survive CoW
            w13.runtime_name = "w13_weight"
            self.w13_weight = w13
            self.w13_weight_alias = w13  # tied/aliased parameter
            # Non-contiguous transposed scale: shape (4, 8, 4), stride (32, 1, 8)
            self.w13_weight_scale = nn.Parameter(
                _view(3072, (4, 8, 4), torch.float32, stride=(32, 1, 8)),
                requires_grad=False,
            )
            self.w2_weight = nn.Parameter(_view(4096, (4, 8, 8), torch.bfloat16), requires_grad=False)
            # Buffer alias pointing to same bytes as w2_weight
            self.register_buffer("w2_weight_u8_view", _view(4096, (4, 128), torch.uint8))

        def get_expert_weights(self):
            return [
                self.w13_weight.view(4, -1),
                torch.transpose(self.w13_weight_scale.data, 1, 2).view(4, -1),
                self.w2_weight.view(4, -1),
            ]

    class _FakeMoEModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn_qkv = nn.Parameter(_view(0, (8, 16), torch.bfloat16), requires_grad=False)
            self.moe_layer = _FakeMoELayer()
            self.lm_head = nn.Parameter(_view(5120, (8, 16), torch.bfloat16), requires_grad=False)
            self.moe_layers = [self.moe_layer]
            self.expert_weights = []
            self.num_moe_layers = 1
            self.num_expert_groups = 1
            self.num_logical_experts = 4
            self.num_physical_experts = 4
            self.num_local_physical_experts = 4
            self.num_routed_experts = 4
            self.num_shared_experts = 1
            self.num_redundant_experts = 0

        def set_eplb_state(self, *args, **kwargs):
            pass

        def update_physical_experts_metadata(self, *args, **kwargs):
            pass

    model = _FakeMoEModel()
    static_ptrs_before = {
        "attn_qkv": model.attn_qkv.data_ptr(),
        "shared_experts": model.moe_layer.shared_experts.data_ptr(),
        "router": model.moe_layer.router.data_ptr(),
        "w13_input_scale": model.moe_layer.w13_input_scale.data_ptr(),
        "lm_head": model.lm_head.data_ptr(),
    }
    w13_param_id = id(model.moe_layer.w13_weight)
    w13_expected = model.moe_layer.w13_weight.detach().clone()
    scale_expected = model.moe_layer.w13_weight_scale.detach().clone()
    w2_expected = model.moe_layer.w2_weight.detach().clone()

    # Before CoW, verification MUST fail because expert weights alias the shared slab.
    with pytest.raises(RuntimeError, match="still aliases a shared IPC/VMM"):
        _verify_no_shared_expert_weights(model, shared_ranges)

    # Run CoW clone!
    n_cloned, n_bytes = _cow_clone_eplb_expert_weights(model, shared_ranges)
    assert n_cloned == 4  # w13_weight (alias shares same Parameter), w13_weight_scale, w2_weight, w2_weight_u8_view
    assert n_bytes == 512 + 512 + 512  # exact routed-expert bytes only!

    # Post-CoW verification MUST succeed.
    _verify_no_shared_expert_weights(model, shared_ranges)

    # All static weights remain 0-copy shared at exact original pointers in the VMM slab!
    assert model.attn_qkv.data_ptr() == static_ptrs_before["attn_qkv"]
    assert model.moe_layer.shared_experts.data_ptr() == static_ptrs_before["shared_experts"]
    assert model.moe_layer.router.data_ptr() == static_ptrs_before["router"]
    assert model.moe_layer.w13_input_scale.data_ptr() == static_ptrs_before["w13_input_scale"]
    assert model.lm_head.data_ptr() == static_ptrs_before["lm_head"]
    assert model.attn_qkv.untyped_storage().data_ptr() == slab.data_ptr()
    assert model.lm_head.untyped_storage().data_ptr() == slab.data_ptr()

    # Routed expert weights moved to private storages, preserving exact values,
    # non-contiguous transposed stride, custom attrs, and intra-tensor aliasing!
    assert id(model.moe_layer.w13_weight) == w13_param_id
    assert model.moe_layer.w13_weight is model.moe_layer.w13_weight_alias
    assert getattr(model.moe_layer.w13_weight, "is_shuffled") is True
    assert getattr(model.moe_layer.w13_weight, "runtime_name") == "w13_weight"
    assert model.moe_layer.w13_weight.untyped_storage().data_ptr() != slab.data_ptr()
    assert model.moe_layer.w13_weight_scale.shape == (4, 8, 4)
    assert model.moe_layer.w13_weight_scale.stride() == (32, 1, 8)
    assert not model.moe_layer.w13_weight_scale.is_contiguous()
    # Compare raw bytes so bit patterns (including NaN bit patterns) are verified bit-for-bit.
    assert torch.equal(
        model.moe_layer.w13_weight.view(torch.uint8), w13_expected.view(torch.uint8)
    )
    assert torch.equal(
        model.moe_layer.w13_weight_scale.contiguous().view(torch.uint8),
        scale_expected.contiguous().view(torch.uint8),
    )
    assert torch.equal(
        model.moe_layer.w2_weight.view(torch.uint8), w2_expected.view(torch.uint8)
    )
    # w2_weight and w2_weight_u8_view still alias each other in private memory!
    assert (
        model.moe_layer.w2_weight.data_ptr()
        == model.moe_layer.w2_weight_u8_view.data_ptr()
    )

    # Simulate EPLB in-place mutation of every expert weight view: shared VMM slab
    # must remain 100% bit-for-bit untouched!
    for expert_view in model.moe_layer.get_expert_weights():
        expert_view.zero_()
    assert torch.equal(slab, slab_snapshot)
    assert torch.all(model.moe_layer.w2_weight_u8_view == 0)

    # Second CoW call is an idempotent no-op.
    assert _cow_clone_eplb_expert_weights(model, shared_ranges) == (0, 0)


def test_ipc_weight_cache_loader_build_model_eplb_cow_and_padded_views(
    monkeypatch: pytest.MonkeyPatch,
):
    from vllm.config import EPLBConfig, LoadConfig, ParallelConfig
    from vllm.config import parallel as parallel_cfg_mod
    from vllm.model_executor.model_loader import (
        ipc_weight_cache_loader as loader_mod,
        utils as loader_utils,
    )
    from vllm.preload.ipc_backends.base import StorageRecord
    from vllm.preload.protocol import WeightCacheState

    monkeypatch.setattr(parallel_cfg_mod.current_platform, "supports_eplb", lambda: True)

    # 8192-byte shared slab holding static weight + padded routed-expert scale.
    slab = torch.arange(8192, dtype=torch.uint8)
    slab_snapshot = slab.clone()
    storage = slab.untyped_storage()
    storage_rec = StorageRecord(owner=slab, storage=storage, byte_offset=0)
    manifest = {
        "storages": [{"nbytes": 8192, "device": "cpu"}],
        "tensors": {},
    }
    state = WeightCacheState(
        manifest=manifest,
        storages=[storage_rec],
        aliases={},
        attrs={},
    )

    def _make_model():
        def _view(byte_offset: int, shape: tuple[int, ...], dtype: torch.dtype):
            t = torch.empty(0, dtype=dtype)
            stride: list[int] = []
            acc = 1
            for d in reversed(shape):
                stride.append(acc)
                acc *= d
            t.set_(storage, byte_offset // dtype.itemsize, shape, tuple(reversed(stride)))
            return t

        class _PaddedScaleMoELayer(nn.Module):
            def __init__(self):
                super().__init__()
                self.static_gate = nn.Parameter(_view(0, (4, 8), torch.bfloat16), requires_grad=False)
                # Parameter covers 2 experts * 32 float32 = 256B at offset 1024,
                # while EPLB view spans padded stride 64 float32 (512B) at offset 1024.
                self.w13_scale = nn.Parameter(
                    torch.empty(0, dtype=torch.float32).set_(storage, 1024 // 4, (2, 32), (64, 1)),
                    requires_grad=False,
                )
                self.captured_ptr_during_postprocess: int | None = None

            def get_expert_weights(self):
                # Padded as_strided view reaching trailing padding bytes [1024, 1536).
                padded_view = torch.as_strided(
                    self.w13_scale.data, size=(2, 64), stride=(64, 1)
                )
                return [padded_view]

        class _Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.moe_layer = _PaddedScaleMoELayer()
                self.moe_layers = [self.moe_layer]
                self.expert_weights = []
                self.num_moe_layers = 1
                self.num_expert_groups = 1
                self.num_logical_experts = 2
                self.num_physical_experts = 2
                self.num_local_physical_experts = 2
                self.num_routed_experts = 2
                self.num_shared_experts = 0
                self.num_redundant_experts = 0

            def set_eplb_state(self, *args, **kwargs):
                pass

            def update_physical_experts_metadata(self, *args, **kwargs):
                pass

        return _Model()

    def _fake_build_model(
        vllm_config,
        model_config,
        prefix,
        tensors,
        manifest_arg,
        *,
        aliases,
        attrs,
        load_config,
        before_process_weights=None,
    ):
        model = _make_model()
        if before_process_weights is not None:
            before_process_weights(model)
        # Simulate process_weights_after_loading capturing expert weight device pointer.
        model.moe_layer.captured_ptr_during_postprocess = (
            model.moe_layer.w13_scale.data_ptr()
        )
        return model

    monkeypatch.setattr(
        loader_mod, "build_model_from_processed_weights", _fake_build_model
    )
    monkeypatch.setattr(loader_mod.IpcWeightCacheLoader, "_rebuild_storages", lambda self, s: {})
    monkeypatch.delenv("VLLM_IPC_CACHE_EPLB_COW", raising=False)

    loader = loader_mod.IpcWeightCacheLoader(LoadConfig(load_format="ipc_cache"))

    # Dynamic EPLB (rebalance=True): CoW runs BEFORE process_weights_after_loading,
    # clones full padded extent [1024, 1536), and leaves static weights shared.
    cfg_dyn = SimpleNamespace(
        parallel_config=ParallelConfig(
            tensor_parallel_size=8,
            enable_expert_parallel=True,
            enable_eplb=True,
            eplb_config=EPLBConfig(rebalance=True),
        )
    )
    model_dyn = loader._build_model(cfg_dyn, SimpleNamespace(), "", state)
    assert model_dyn.moe_layer.static_gate.untyped_storage().data_ptr() == slab.data_ptr()
    assert model_dyn.moe_layer.w13_scale.untyped_storage().data_ptr() != slab.data_ptr()
    # Captured pointer during process_weights_after_loading is already the private CoW buffer!
    assert (
        model_dyn.moe_layer.captured_ptr_during_postprocess
        == model_dyn.moe_layer.w13_scale.data_ptr()
    )
    # Zeroing the full padded EPLB view (including trailing padding) does NOT touch the shared slab!
    padded_view = model_dyn.moe_layer.get_expert_weights()[0]
    assert padded_view.shape == (2, 64)
    padded_view.zero_()
    assert torch.equal(slab, slab_snapshot)

    # Static EPLB (rebalance=False): NO CoW cloning; everything stays 0-copy shared.
    cfg_static = SimpleNamespace(
        parallel_config=ParallelConfig(
            tensor_parallel_size=8,
            enable_expert_parallel=True,
            enable_eplb=True,
            eplb_config=EPLBConfig(rebalance=False),
        )
    )
    model_static = loader._build_model(cfg_static, SimpleNamespace(), "", state)
    assert model_static.moe_layer.static_gate.untyped_storage().data_ptr() == slab.data_ptr()
    assert model_static.moe_layer.w13_scale.untyped_storage().data_ptr() == slab.data_ptr()


def test_new_env_vars_registered_in_not_compile_factors(
    monkeypatch: pytest.MonkeyPatch,
):
    for name in ("VLLM_CUTE_AOT_HASH_FULL_VLLM", "VLLM_IPC_CACHE_EPLB_COW"):
        assert name in envs.environment_variables
        assert name in NOT_COMPILE_FACTORS
        assert name not in COMPILE_FACTORS

    baseline = envs.compile_factors()
    monkeypatch.setenv("VLLM_CUTE_AOT_HASH_FULL_VLLM", "1")
    monkeypatch.setenv("VLLM_IPC_CACHE_EPLB_COW", "0")
    assert envs.compile_factors() == baseline
