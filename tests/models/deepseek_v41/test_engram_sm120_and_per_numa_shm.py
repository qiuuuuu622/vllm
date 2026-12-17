# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for SM120 Engram thresholds, defer floor, and per-NUMA /dev/shm."""

from __future__ import annotations

import ast
import ctypes
import dataclasses
import importlib.util
import logging
import mmap
import os
import platform
import sys
import tempfile
import threading
import types
import weakref
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import Any, BinaryIO, NamedTuple

import numpy as np
import pydantic
import pytest

_VLLM_ROOT = Path(__file__).resolve().parents[3]
_ENGRAM_PY = _VLLM_ROOT / "vllm/models/deepseek_v41/common/engram.py"
_MODEL_PY = _VLLM_ROOT / "vllm/models/deepseek_v41/nvidia/model.py"
_ENGRAM_CFG_PY = _VLLM_ROOT / "vllm/config/engram.py"


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, _VLLM_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_engram_config_cls():
    """Load `EngramConfig` directly (works with or without torch installed)."""
    try:
        from vllm.config.engram import EngramConfig

        return EngramConfig
    except Exception:
        pass

    src = _ENGRAM_CFG_PY.read_text()
    tree = ast.parse(src, filename=str(_ENGRAM_CFG_PY))
    # Strip the `from vllm.config.utils import ...` line and inject lightweight
    # pydantic dataclass equivalents matching vllm.config.utils.config.
    body = [
        node
        for node in tree.body
        if not (
            isinstance(node, ast.ImportFrom) and node.module == "vllm.config.utils"
        )
    ]
    mod_ast = ast.Module(body=body, type_ignores=[])
    ast.fix_missing_locations(mod_ast)

    def _config_decorator(cls):
        return pydantic.dataclasses.dataclass(cls)

    def _get_compile_factors(obj, excluded: set[str] | None = None):
        excluded = excluded or set()
        return {
            f.name: getattr(obj, f.name)
            for f in dataclasses.fields(obj)
            if f.name not in excluded
        }

    mod_name = "_test_engram_config_standalone"
    fake_mod = types.ModuleType(mod_name)
    ns = fake_mod.__dict__
    ns.update(
        {
            "__name__": mod_name,
            "__file__": str(_ENGRAM_CFG_PY),
            "CompileFactors": dict,
            "config": _config_decorator,
            "get_compile_factors": _get_compile_factors,
        }
    )
    sys.modules[mod_name] = fake_mod
    exec(compile(mod_ast, str(_ENGRAM_CFG_PY), "exec"), ns)
    return ns["EngramConfig"]


class _FakeTensor:
    """Minimal numpy-backed tensor stand-in for CPU-only macOS/CI hosts."""

    def __init__(self, arr: np.ndarray, *, pinned: bool = True) -> None:
        self._arr = arr
        self._pinned = pinned

    def is_pinned(self) -> bool:
        return self._pinned

    def data_ptr(self) -> int:
        return int(self._arr.ctypes.data)

    def numel(self) -> int:
        return int(self._arr.size)

    def __getitem__(self, item):
        return self._arr[item]

    def __setitem__(self, item, value) -> None:
        self._arr[item] = value


class _CollectiveWorld:
    """In-memory multi-thread collective bus enforcing strict lockstep barriers."""

    def __init__(self, world_size: int, timeout: float = 5.0) -> None:
        self.world_size = world_size
        self._timeout = timeout
        self._lock = threading.Lock()
        self._barrier = threading.Barrier(world_size, timeout=timeout)
        self._slots: list[Any] = [None] * world_size
        self._bcast_val: Any = None
        self.barrier_calls = 0

    def all_gather_object(self, rank: int, out_list: list[Any], obj: Any) -> None:
        with self._lock:
            self._slots[rank] = obj
        self._barrier.wait()
        with self._lock:
            snapshot = list(self._slots)
        self._barrier.wait()
        out_list[:] = snapshot

    def broadcast_object(self, rank: int, obj: Any, src: int = 0) -> Any:
        if rank == src:
            with self._lock:
                self._bcast_val = obj
        self._barrier.wait()
        with self._lock:
            val = self._bcast_val
        self._barrier.wait()
        return val

    def barrier(self) -> None:
        self._barrier.wait()
        with self._lock:
            self.barrier_calls += 1
        self._barrier.wait()


def _extract_engram_helpers(
    envs_mod: Any,
    *,
    shm_path: str = "/tmp",
    platform_obj: Any = None,
    torch_obj: Any = None,
    shm_shortfall_fn: Callable[[int], str | None] | None = None,
    bind_numa_fn: Callable[[int, int, int], None] | None = None,
    allow_any_numa_fn: Callable[[int, int], None] | None = None,
    collapse_slice_fn: Callable[[memoryview, int, int], None] | None = None,
    map_aligned_fn: Callable[[int, int], memoryview] | None = None,
    get_vllm_cfg_fn: Callable[[], Any] | None = None,
    engram_dp_group_fn: Callable[[], Any] | None = None,
    engram_dp_size_fn: Callable[[], int] | None = None,
    weight_loader_fn: Callable[[Any, Any], None] | None = None,
    local_numa_fn: Callable[[], int] | None = None,
    node_count_fn: Callable[[], int] | None = None,
) -> dict[str, Any]:
    """Compile and return selected definitions straight from `engram.py`."""
    wanted = {
        "_is_multinode_distributed",
        "_engram_lookup_thresholds",
        "_engram_lookup_launch_config",
        "describe_error",
        "gather_errors",
        "_parse_numa_maps_nodes",
        "_current_device_numa_node",
        "_format_numa_distribution",
        "_bind_numa_node",
        "_read_sysfs_pci_numa_node",
        "_local_gpu_numa_node",
        "_NumaGroupInfo",
        "_gather_group_numa_nodes",
        "_resolve_numa_group",
        "_use_per_numa_dp_shm",
        "_log_shared_huge_pages",
        "DPSharedEngramStorage",
        "can_share_engram_tables",
    }
    src = _ENGRAM_PY.read_text()
    tree = ast.parse(src, filename=str(_ENGRAM_PY))
    nodes = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted
    ]
    assert {n.name for n in nodes} == wanted
    mod_ast = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(mod_ast)

    def _default_map(fd: int, num_bytes: int) -> memoryview:
        mm = mmap.mmap(fd, num_bytes)
        return memoryview(mm)

    def _buffer_address(buf: memoryview) -> int:
        return ctypes.addressof(ctypes.c_char.from_buffer(buf))

    logger = logging.getLogger("test_engram_sm120_per_numa")
    logger.warning_once = logger.warning  # type: ignore[attr-defined]

    ns: dict[str, Any] = {
        "BinaryIO": BinaryIO,
        "Callable": Callable,
        "ExitStack": ExitStack,
        "GroupCoordinator": Any,
        "EngramLayout": Any,
        "NamedTuple": NamedTuple,
        "Path": Path,
        "SHM_PATH": shm_path,
        "buffer_address": _buffer_address,
        "collapse_slice": collapse_slice_fn or (lambda _m, _r, _w: None),
        "ctypes": ctypes,
        "current_platform": platform_obj,
        "envs": envs_mod,
        "get_accelerator_view_from_cpu_tensor": lambda t: t,
        "get_current_vllm_config_or_none": get_vllm_cfg_fn or (lambda: None),
        "get_engram_dp_group": engram_dp_group_fn or (lambda: None),
        "get_engram_dp_size": engram_dp_size_fn or (lambda: 1),
        "get_node_count": node_count_fn or (lambda: 1),
        "huge_page_mapped_bytes": lambda m: len(m),
        "logger": logger,
        "map_huge_page_aligned": map_aligned_fn or _default_map,
        "np": np,
        "os": os,
        "platform": platform,
        "sys": sys,
        "tempfile": tempfile,
        "triton": types.SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b),
        "torch": torch_obj,
        "weakref": weakref,
        "_allow_any_numa_node": allow_any_numa_fn or (lambda _a, _n: None),
        "_engram_head_shard_weight_loader": weight_loader_fn or (lambda _p, _w: None),
        "_shm_shortfall": shm_shortfall_fn or (lambda _n: None),
    }
    exec(compile(mod_ast, str(_ENGRAM_PY), "exec"), ns)
    if bind_numa_fn is not None:
        ns["_bind_numa_node"] = bind_numa_fn
    if local_numa_fn is not None:
        ns["_local_gpu_numa_node"] = local_numa_fn
    return ns


def test_engram_config_per_numa_validation_and_compile_factors():
    EngramConfig = _load_engram_config_cls()

    default_cfg = EngramConfig()
    assert default_cfg.dp_shared_memory_per_numa is False

    cfg = EngramConfig(cpu_offload=True, dp_shared_memory_per_numa=True)
    assert cfg.dp_shared_memory_per_numa is True

    cfg_explicit = EngramConfig(
        cpu_offload=True, dp_shared_memory=True, dp_shared_memory_per_numa=True
    )
    assert cfg_explicit.dp_shared_memory_per_numa is True
    assert "dp_shared_memory_per_numa" not in cfg_explicit.compile_factors()

    with pytest.raises(
        ValueError, match="dp_shared_memory_per_numa requires cpu_offload"
    ):
        EngramConfig(cpu_offload=False, dp_shared_memory_per_numa=True)

    with pytest.raises(
        ValueError, match="dp_shared_memory_per_numa requires dp_shared_memory=True"
    ):
        EngramConfig(
            cpu_offload=True, dp_shared_memory=False, dp_shared_memory_per_numa=True
        )

    with pytest.raises(ValueError, match="peer_group_size does not support"):
        EngramConfig(
            cpu_offload=True,
            dp_shared_memory_per_numa=True,
            peer_group_size=4,
            peer_group_store="/tmp/store",
        )

    flash_model = types.SimpleNamespace(
        architecture="HYV4FlashForCausalLM",
        hf_text_config=types.SimpleNamespace(engram_layer_ids=[1]),
    )
    with pytest.raises(
        ValueError, match="Flash Engram does not support dp_shared_memory_per_numa"
    ):
        EngramConfig(
            cpu_offload=True, dp_shared_memory_per_numa=True
        ).verify_model_config(flash_model)


def test_engram_new_envs_and_compile_factors(monkeypatch):
    envs_mod = _load_module("vllm_envs_engram_test", "vllm/envs.py")
    cf_mod = _load_module("vllm_cf_engram_test", "vllm/envs_compile_factors.py")

    for name in (
        "VLLM_ENGRAM_SORT_MIN_ROWS",
        "VLLM_ENGRAM_PREFETCH_BLOCK_R",
        "VLLM_ENGRAM_DEFER_MIN_TOKENS",
        "VLLM_D16_C_LAST_L2_PREFETCH",
    ):
        assert name in envs_mod.environment_variables
        assert name in cf_mod.COMPILE_FACTORS
        assert name not in cf_mod.NOT_COMPILE_FACTORS

    assert "VLLM_ENGRAM_DP_SHARED_MEMORY_PER_NUMA" in envs_mod.environment_variables
    assert "VLLM_ENGRAM_DP_SHARED_MEMORY_PER_NUMA" in cf_mod.NOT_COMPILE_FACTORS
    assert "VLLM_ENGRAM_DP_SHARED_MEMORY_PER_NUMA" not in cf_mod.COMPILE_FACTORS

    monkeypatch.delenv("VLLM_ENGRAM_SORT_MIN_ROWS", raising=False)
    monkeypatch.delenv("VLLM_ENGRAM_PREFETCH_BLOCK_R", raising=False)
    monkeypatch.delenv("VLLM_ENGRAM_DEFER_MIN_TOKENS", raising=False)
    monkeypatch.delenv("VLLM_D16_C_LAST_L2_PREFETCH", raising=False)
    monkeypatch.delenv("VLLM_ENGRAM_DP_SHARED_MEMORY_PER_NUMA", raising=False)
    assert envs_mod.VLLM_ENGRAM_SORT_MIN_ROWS is None
    assert envs_mod.VLLM_ENGRAM_PREFETCH_BLOCK_R is None
    assert envs_mod.VLLM_ENGRAM_DEFER_MIN_TOKENS == 512
    assert envs_mod.VLLM_D16_C_LAST_L2_PREFETCH is True
    assert envs_mod.VLLM_ENGRAM_DP_SHARED_MEMORY_PER_NUMA is False

    monkeypatch.setenv("VLLM_ENGRAM_SORT_MIN_ROWS", "8192")
    monkeypatch.setenv("VLLM_ENGRAM_PREFETCH_BLOCK_R", "16")
    monkeypatch.setenv("VLLM_ENGRAM_DEFER_MIN_TOKENS", "768")
    monkeypatch.setenv("VLLM_D16_C_LAST_L2_PREFETCH", "0")
    monkeypatch.setenv("VLLM_ENGRAM_DP_SHARED_MEMORY_PER_NUMA", "1")
    assert envs_mod.VLLM_ENGRAM_SORT_MIN_ROWS == 8192
    assert envs_mod.VLLM_ENGRAM_PREFETCH_BLOCK_R == 16
    assert envs_mod.VLLM_ENGRAM_DEFER_MIN_TOKENS == 768
    assert envs_mod.VLLM_D16_C_LAST_L2_PREFETCH is False
    assert envs_mod.VLLM_ENGRAM_DP_SHARED_MEMORY_PER_NUMA is True

    monkeypatch.setenv("VLLM_ENGRAM_SORT_MIN_ROWS", "-1")
    assert envs_mod.VLLM_ENGRAM_SORT_MIN_ROWS == -1


def test_sm120_sort_threshold_default_8192_and_env_override(monkeypatch):
    envs_mod = _load_module("vllm_envs_thresh_test", "vllm/envs.py")
    family = [120]
    fake_platform = types.SimpleNamespace(
        is_cuda=lambda: True,
        is_rocm=lambda: False,
        is_device_capability_family=lambda fam, *_args: fam == family[0],
    )
    ns = _extract_engram_helpers(envs_mod, platform_obj=fake_platform)
    thresholds = ns["_engram_lookup_thresholds"]
    dev = types.SimpleNamespace(index=0)

    monkeypatch.delenv("VLLM_ENGRAM_SORT_MIN_ROWS", raising=False)
    assert thresholds(dev) == (8192, None)

    # Override positive value
    monkeypatch.setenv("VLLM_ENGRAM_SORT_MIN_ROWS", "16384")
    assert thresholds(dev) == (16384, None)

    # Override 0 -> always sort
    monkeypatch.setenv("VLLM_ENGRAM_SORT_MIN_ROWS", "0")
    assert thresholds(dev) == (0, None)

    # Override negative -> disable sorting
    monkeypatch.setenv("VLLM_ENGRAM_SORT_MIN_ROWS", "-1")
    assert thresholds(dev) == (None, None)

    # GB200 preserves inline_min_tokens=4096 when overriding sort_min_rows
    family[0] = 100
    monkeypatch.delenv("VLLM_ENGRAM_SORT_MIN_ROWS", raising=False)
    assert thresholds(dev) == (36864, 4096)
    monkeypatch.setenv("VLLM_ENGRAM_SORT_MIN_ROWS", "4096")
    assert thresholds(dev) == (4096, 4096)


def test_can_defer_late_engram_threshold_512_and_2layer_slack(monkeypatch):
    """Verify `can_defer_late_engram` triggers at >= 512 and defers L14 to L12."""
    envs_mod = _load_module("vllm_envs_defer_test", "vllm/envs.py")
    monkeypatch.delenv("VLLM_ENGRAM_DEFER_MIN_TOKENS", raising=False)
    src = _MODEL_PY.read_text()
    tree = ast.parse(src, filename=str(_MODEL_PY))
    assign_nodes = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "can_defer_late_engram"
    ]
    assert len(assign_nodes) == 1
    expr = compile(ast.Expression(assign_nodes[0].value), str(_MODEL_PY), "eval")

    for num_tokens, expected in [(256, False), (511, False), (512, True), (1024, True)]:
        ns = {
            "decode_step": None,
            "dbo_enabled": lambda: False,
            "envs": envs_mod,
            "torch": types.SimpleNamespace(
                cuda=types.SimpleNamespace(
                    is_available=lambda: True,
                    is_current_stream_capturing=lambda: False,
                )
            ),
            "in_piecewise_cudagraph": lambda: False,
            "positions": types.SimpleNamespace(shape=(num_tokens,)),
        }
        assert eval(expr, ns) is expected

    # Verify Trace Fix 1B: defer_start_lid = max(self.start_layer + 2, lid - 2)
    defer_nodes = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "defer_start_lid"
    ]
    assert len(defer_nodes) == 1
    defer_expr = compile(ast.Expression(defer_nodes[0].value), str(_MODEL_PY), "eval")
    fake_self = types.SimpleNamespace(start_layer=0)
    assert eval(defer_expr, {"self": fake_self, "lid": 14}) == 12
    assert eval(defer_expr, {"self": fake_self, "lid": 3}) == 2
    assert eval(defer_expr, {"self": fake_self, "lid": 2}) == 2


def test_sm120_prefetch_block_r_32_warps_8_and_foreground_1x_sms(monkeypatch):
    """Verify Trace Fix 1A: SM120 background cpu_offload uses (8, 32, 8),
    supports VLLM_ENGRAM_PREFETCH_BLOCK_R override, and keeps foreground
    max_grid = num_sms (NOT 4*num_sms)."""
    envs_mod = _load_module("vllm_envs_launch_test", "vllm/envs.py")
    family = [120]
    fake_platform = types.SimpleNamespace(
        is_cuda=lambda: True,
        is_rocm=lambda: False,
        is_device_capability_family=lambda fam, *_args: fam == family[0],
    )
    ns = _extract_engram_helpers(envs_mod, platform_obj=fake_platform)
    launch_cfg = ns["_engram_lookup_launch_config"]

    monkeypatch.delenv("VLLM_ENGRAM_PREFETCH_MAX_CTAS", raising=False)
    monkeypatch.delenv("VLLM_ENGRAM_PREFETCH_BLOCK_R", raising=False)
    assert launch_cfg(
        rows=264960, num_sms=188, cpu_offload=True, background=True
    ) == (8, 32, 8)
    # Foreground stays 1x num_sms (188), never 4*num_sms
    assert launch_cfg(
        rows=264960, num_sms=188, cpu_offload=True, background=False
    ) == (188, 128, 8)

    # Env override to 16 restores (8, 16, 4)
    monkeypatch.setenv("VLLM_ENGRAM_PREFETCH_BLOCK_R", "16")
    assert launch_cfg(
        rows=264960, num_sms=188, cpu_offload=True, background=True
    ) == (8, 16, 4)

    # Non-SM120 (e.g. GB200) keeps block_r=16, num_warps=4 by default
    family[0] = 100
    monkeypatch.delenv("VLLM_ENGRAM_PREFETCH_BLOCK_R", raising=False)
    assert launch_cfg(
        rows=264960, num_sms=148, cpu_offload=True, background=True
    ) == (16, 16, 4)


def test_c_last_l2_prefetch_env_gate_and_mhc_can_defer_split_unlock(monkeypatch):
    """Verify VLLM_D16_C_LAST_L2_PREFETCH=0 skips launch and mhc.py unlocks
    can_defer_split for num_tokens <= 1536."""
    envs_mod = _load_module("vllm_envs_l2pf_test", "vllm/envs.py")
    src = _MODEL_PY.read_text()
    tree = ast.parse(src, filename=str(_MODEL_PY))
    fn = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_launch_c_last_l2_prefetch"
    )
    fn_src = ast.get_source_segment(src, fn)
    assert fn_src is not None
    assert "VLLM_D16_C_LAST_L2_PREFETCH" in fn_src
    assert "BreakableCUDAGraphCapture" in fn_src
    assert "in_piecewise_cudagraph" in fn_src

    import textwrap

    calls: list[str] = []

    class _FakePlatform:
        @staticmethod
        def is_cuda() -> bool:
            calls.append("is_cuda")
            return True

        @staticmethod
        def is_device_capability_family(_fam: int) -> bool:
            calls.append("fam")
            return True

    ns: dict[str, Any] = {"envs": envs_mod, "current_platform": _FakePlatform}
    exec(compile(textwrap.dedent(fn_src), str(_MODEL_PY), "exec"), ns)
    monkeypatch.setenv("VLLM_D16_C_LAST_L2_PREFETCH", "0")
    assert ns["_launch_c_last_l2_prefetch"](object(), 128) is None
    assert calls == []

    # Check mhc.py unlocks can_defer_split before chunk_threshold flush
    mhc_src = (_VLLM_ROOT / "vllm/models/deepseek_v41/nvidia/ops/mhc.py").read_text()
    assert "can_defer_split = (" in mhc_src
    assert "if num_tokens <= chunk_threshold and not can_defer_split:" in mhc_src


def test_read_sysfs_pci_numa_node_normalizes_bdf(tmp_path, monkeypatch):
    envs_mod = _load_module("vllm_envs_sysfs_test", "vllm/envs.py")
    ns = _extract_engram_helpers(envs_mod)
    read_sysfs = ns["_read_sysfs_pci_numa_node"]

    # Patch Path inside the helper namespace to redirect /sys/bus/pci/devices.
    real_path = Path

    class _FakePath:
        def __new__(cls, p: str):
            prefix = "/sys/bus/pci/devices/"
            if str(p).startswith(prefix):
                return real_path(tmp_path) / str(p)[len(prefix) :]
            return real_path(p)

    ns["Path"] = _FakePath
    (tmp_path / "0000:c1:00.0").mkdir(parents=True)
    (tmp_path / "0000:c1:00.0" / "numa_node").write_text("1\n")
    (tmp_path / "0000:01:00.0").mkdir(parents=True)
    (tmp_path / "0000:01:00.0" / "numa_node").write_text("-1\n")

    assert read_sysfs("0000:c1:00.0") == 1
    assert read_sysfs("00000000:C1:00.0") == 1
    assert read_sysfs("0000:01:00.0") is None
    assert read_sysfs("0000:ff:00.0") is None
    assert read_sysfs("") is None


def _make_fake_torch(
    world: _CollectiveWorld,
    rank_tls: threading.local,
    fail_reg_rank: int | None = None,
):
    def _all_gather_object(out_list, obj, group=None):
        del group
        world.all_gather_object(rank_tls.rank, out_list, obj)

    def _barrier(group=None):
        del group
        world.barrier()

    def _cuda_host_register(ptr: int, num_bytes: int, flags: int):
        del ptr, num_bytes, flags
        if fail_reg_rank is not None and rank_tls.rank == fail_reg_rank:
            return types.SimpleNamespace(value=1)
        return types.SimpleNamespace(value=0)

    def _cuda_host_unregister(ptr: int):
        del ptr
        return types.SimpleNamespace(value=0)

    return types.SimpleNamespace(
        distributed=types.SimpleNamespace(
            all_gather_object=_all_gather_object,
            barrier=_barrier,
        ),
        from_numpy=lambda arr: _FakeTensor(arr, pinned=True),
        cuda=types.SimpleNamespace(
            cudart=lambda: types.SimpleNamespace(
                cudaHostRegister=_cuda_host_register,
                cudaHostUnregister=_cuda_host_unregister,
            )
        ),
        accelerator=types.SimpleNamespace(
            is_available=lambda: False,
            current_device_index=lambda: 0,
        ),
    )


def test_per_numa_share_shm_file_8_ranks_2_sockets_and_load_weight(tmp_path):
    """8-rank dual-socket simulation: 2 /dev/shm files (_numa0, _numa1), per-NUMA
    mbind & collapse_slice, immediate unlink, and dual-leader load_weight."""
    envs_mod = _load_module("vllm_envs_8rank_test", "vllm/envs.py")
    numa_by_rank = [0, 0, 0, 0, 1, 1, 1, 1]
    world_size = len(numa_by_rank)
    world = _CollectiveWorld(world_size)
    rank_tls = threading.local()

    events_by_rank: dict[int, list[tuple[str, Any]]] = {
        r: [] for r in range(world_size)
    }
    created_names: list[str] = []
    allow_any_calls: list[int] = []
    write_ranks: list[int] = []
    lock = threading.Lock()

    orig_ntf = tempfile.NamedTemporaryFile

    def _tracked_ntf(*args, **kwargs):
        f = orig_ntf(*args, **kwargs)
        with lock:
            created_names.append(os.path.basename(f.name))
        return f

    def _bind_numa(addr: int, nbytes: int, node: int) -> None:
        del addr, nbytes
        events_by_rank[rank_tls.rank].append(("bind_numa", node))

    def _collapse_slice(buf: memoryview, r: int, ws: int) -> None:
        del buf
        events_by_rank[rank_tls.rank].append(("collapse", (r, ws)))

    def _allow_any(addr: int, nbytes: int) -> None:
        del addr, nbytes
        with lock:
            allow_any_calls.append(rank_tls.rank)

    def _weight_loader(param, loaded):
        with lock:
            write_ranks.append(rank_tls.rank)
        param[:] = loaded

    fake_torch = _make_fake_torch(world, rank_tls)
    ns = _extract_engram_helpers(
        envs_mod,
        shm_path=str(tmp_path),
        torch_obj=fake_torch,
        bind_numa_fn=_bind_numa,
        allow_any_numa_fn=_allow_any,
        collapse_slice_fn=_collapse_slice,
        weight_loader_fn=_weight_loader,
        local_numa_fn=lambda: numa_by_rank[rank_tls.rank],
    )
    ns["tempfile"] = types.SimpleNamespace(NamedTemporaryFile=_tracked_ntf)
    storage_cls = ns["DPSharedEngramStorage"]
    resolve_numa_group = ns["_resolve_numa_group"]

    num_bytes = 4096

    def _worker(rank: int):
        rank_tls.rank = rank
        group = types.SimpleNamespace(
            rank_in_group=rank,
            world_size=world_size,
            cpu_group="fake_cpu_group",
            broadcast_object=lambda obj, r=rank: world.broadcast_object(r, obj),
        )
        numa_info = resolve_numa_group(group)
        host, gpu, backing = storage_cls.share_shm_file(
            num_bytes, group, use_thp=True, per_numa=True, _numa_info=numa_info
        )
        # Simulate DPSharedEngramStorage.load_weight on an instance bound to this rank.
        inst = object.__new__(storage_cls)
        inst.group = group
        inst._is_writer = numa_info.rank_in_numa == 0
        payload = np.full(num_bytes, 10 + numa_info.numa_node, dtype=np.uint8)
        inst.load_weight(host, payload)
        observed = int(host[0])
        observed_last = int(host[num_bytes - 1])
        inode = os.fstat(backing.fileno()).st_ino
        return {
            "rank": rank,
            "numa_info": numa_info,
            "inode": inode,
            "observed": observed,
            "observed_last": observed_last,
            "host": host,
            "gpu": gpu,
            "backing": backing,
        }

    with ThreadPoolExecutor(max_workers=world_size) as pool:
        results = list(pool.map(_worker, range(world_size)))

    try:
        # 1. Exactly 2 backing files created, with _numa0 and _numa1 suffixes.
        assert len(created_names) == 2
        assert sorted(n.rsplit("_", 1)[1] for n in created_names) == ["numa0", "numa1"]
        assert all(n.startswith("vllm_engram_") for n in created_names)

        # 2. Both files unlinked immediately -> zero orphaned files in tmp_path.
        assert list(tmp_path.iterdir()) == []

        # 3. Ranks 0..3 share NUMA 0 inode; ranks 4..7 share distinct NUMA 1 inode.
        numa0_inodes = {results[r]["inode"] for r in range(4)}
        numa1_inodes = {results[r]["inode"] for r in range(4, 8)}
        assert len(numa0_inodes) == 1
        assert len(numa1_inodes) == 1
        assert numa0_inodes != numa1_inodes

        # 4. Cross-rank isolation: rank 0 write is visible to rank 3, NOT rank 4.
        results[0]["host"][123] = 77
        assert int(results[3]["host"][123]) == 77
        assert int(results[4]["host"][123]) == 11

        # 5. _bind_numa_node precedes collapse_slice with per-NUMA slice geometry,
        #    and _allow_any_numa_node is never called.
        assert allow_any_calls == []
        for r in range(world_size):
            expected_numa = numa_by_rank[r]
            expected_slice = (r % 4, 4)
            assert events_by_rank[r] == [
                ("bind_numa", expected_numa),
                ("collapse", expected_slice),
            ]

        # 6. load_weight wrote on BOTH NUMA leaders (rank 0 and rank 4) only,
        #    and every rank saw its NUMA copy populated.
        assert sorted(write_ranks) == [0, 4]
        for r in range(world_size):
            expected_val = 10 + numa_by_rank[r]
            assert results[r]["observed"] == expected_val
            assert results[r]["observed_last"] == expected_val
    finally:
        for res in results:
            res["backing"].close()


@pytest.mark.parametrize(
    "failure_mode",
    ["shortfall", "create_leader1", "mmap_rank6", "register_rank5"],
)
def test_per_numa_share_shm_file_failure_cleans_up_without_deadlock(
    tmp_path, failure_mode: str
):
    """Any failure on any rank or NUMA leader raises on all ranks and leaves
    zero orphaned /dev/shm files."""
    envs_mod = _load_module("vllm_envs_fail_test", "vllm/envs.py")
    numa_by_rank = [0, 0, 0, 0, 1, 1, 1, 1]
    world_size = len(numa_by_rank)
    world = _CollectiveWorld(world_size)
    rank_tls = threading.local()

    orig_ntf = tempfile.NamedTemporaryFile

    def _ntf(*args, **kwargs):
        if failure_mode == "create_leader1" and rank_tls.rank == 4:
            raise OSError("simulated ENOSPC on NUMA 1 leader")
        return orig_ntf(*args, **kwargs)

    def _map(fd: int, num_bytes: int) -> memoryview:
        if failure_mode == "mmap_rank6" and rank_tls.rank == 6:
            raise OSError("simulated mmap failure on rank 6")
        return memoryview(mmap.mmap(fd, num_bytes))

    fake_torch = _make_fake_torch(
        world,
        rank_tls,
        fail_reg_rank=5 if failure_mode == "register_rank5" else None,
    )
    ns = _extract_engram_helpers(
        envs_mod,
        shm_path=str(tmp_path),
        torch_obj=fake_torch,
        shm_shortfall_fn=(
            (lambda n: f"shortfall for {n} bytes")
            if failure_mode == "shortfall"
            else (lambda _n: None)
        ),
        bind_numa_fn=lambda _a, _n, _node: None,
        collapse_slice_fn=lambda _m, _r, _w: None,
        map_aligned_fn=_map,
        local_numa_fn=lambda: numa_by_rank[rank_tls.rank],
    )
    ns["tempfile"] = types.SimpleNamespace(NamedTemporaryFile=_ntf)
    storage_cls = ns["DPSharedEngramStorage"]

    def _worker(rank: int) -> str:
        rank_tls.rank = rank
        group = types.SimpleNamespace(
            rank_in_group=rank,
            world_size=world_size,
            cpu_group="fake_cpu_group",
            broadcast_object=lambda obj, r=rank: world.broadcast_object(r, obj),
        )
        try:
            storage_cls.share_shm_file(4096, group, use_thp=True, per_numa=True)
        except RuntimeError as exc:
            return str(exc)
        return ""

    with ThreadPoolExecutor(max_workers=world_size) as pool:
        errors = list(pool.map(_worker, range(world_size)))

    assert all(errors), f"Every rank must raise RuntimeError, got: {errors}"
    assert list(tmp_path.iterdir()) == []


def test_can_share_engram_tables_accounts_for_numa_copy_count():
    """`can_share_engram_tables` checks `num_bytes * num_numa_nodes` when
    per-NUMA /dev/shm is enabled."""
    envs_mod = _load_module("vllm_envs_can_share_test", "vllm/envs.py")
    numa_by_rank = [0, 0, 1, 1]
    world_size = len(numa_by_rank)
    world = _CollectiveWorld(world_size)
    rank_tls = threading.local()
    checked_sizes: list[int] = []

    def _shortfall(n: int) -> str | None:
        checked_sizes.append(n)
        return None if n <= 5000 else "too big"

    fake_torch = _make_fake_torch(world, rank_tls)
    layout = types.SimpleNamespace(num_embeddings=(100,), row_bytes=32, head_dim=32)

    def _run(per_numa: bool) -> list[bool]:
        checked_sizes.clear()

        def _worker(rank: int) -> bool:
            rank_tls.rank = rank
            group = types.SimpleNamespace(
                rank_in_group=rank,
                world_size=world_size,
                cpu_group="fake_cpu_group",
                broadcast_object=lambda obj, r=rank: world.broadcast_object(r, obj),
            )
            ns = _extract_engram_helpers(
                envs_mod,
                torch_obj=fake_torch,
                shm_shortfall_fn=_shortfall,
                engram_dp_group_fn=lambda g=group: g,
                engram_dp_size_fn=lambda: world_size,
                local_numa_fn=lambda: numa_by_rank[rank_tls.rank],
            )
            return ns["can_share_engram_tables"](
                layout, block_size=32, per_numa=per_numa
            )

        with ThreadPoolExecutor(max_workers=world_size) as pool:
            return list(pool.map(_worker, range(world_size)))

    # Table size = 100 * (32 + 1) = 3300 bytes: fits 1 copy (3300 <= 5000),
    # exceeds 2 copies (6600 > 5000).
    assert _run(per_numa=False) == [True] * world_size
    assert checked_sizes == [3300]

    assert _run(per_numa=True) == [False] * world_size
    assert checked_sizes == [6600]


def test_sm120_multinode_engram_gate_preserves_single_node_and_protects_ep24(
    monkeypatch,
):
    """Multi-node SM120 (node_count > 1) keeps block_r=16/warps=4, sort_min=32768,
    and HOIST_SCALES=False to avoid PCIe/RoCE contention, while single-node SM120
    (TP8/EP8/5P-EP4) retains block_r=32/warps=8, sort_min=8192, HOIST_SCALES=True."""
    envs_mod = _load_module("vllm_envs_multinode_test", "vllm/envs.py")
    fake_platform = types.SimpleNamespace(
        is_cuda=lambda: True,
        is_rocm=lambda: False,
        is_device_capability_family=lambda fam, *_args: fam == 120,
    )
    monkeypatch.delenv("VLLM_ENGRAM_SORT_MIN_ROWS", raising=False)
    monkeypatch.delenv("VLLM_ENGRAM_PREFETCH_MAX_CTAS", raising=False)
    monkeypatch.delenv("VLLM_ENGRAM_PREFETCH_BLOCK_R", raising=False)
    dev = types.SimpleNamespace(index=0)

    # Single-node (node_count=1) preserves 8f54d0e7 gains
    ns_single = _extract_engram_helpers(
        envs_mod, platform_obj=fake_platform, node_count_fn=lambda: 1
    )
    assert ns_single["_is_multinode_distributed"]() is False
    assert ns_single["_engram_lookup_thresholds"](dev) == (8192, None)
    assert ns_single["_engram_lookup_launch_config"](
        rows=264960, num_sms=188, cpu_offload=True, background=True
    ) == (8, 32, 8)

    # Multi-node (node_count=3, e.g. 3D EP24) gates back to conservative PCIe profile
    ns_multi = _extract_engram_helpers(
        envs_mod, platform_obj=fake_platform, node_count_fn=lambda: 3
    )
    assert ns_multi["_is_multinode_distributed"]() is True
    assert ns_multi["_engram_lookup_thresholds"](dev) == (32768, None)
    assert ns_multi["_engram_lookup_launch_config"](
        rows=264960, num_sms=188, cpu_offload=True, background=True
    ) == (8, 16, 4)

    # Explicit env overrides still take precedence on multi-node
    monkeypatch.setenv("VLLM_ENGRAM_SORT_MIN_ROWS", "8192")
    monkeypatch.setenv("VLLM_ENGRAM_PREFETCH_BLOCK_R", "32")
    assert ns_multi["_engram_lookup_thresholds"](dev) == (8192, None)
    assert ns_multi["_engram_lookup_launch_config"](
        rows=264960, num_sms=188, cpu_offload=True, background=True
    ) == (8, 32, 8)

    # Uninitialized distributed env safely falls back to single-node behavior
    def _uninit():
        raise AssertionError("distributed environment is not initialized")

    ns_uninit = _extract_engram_helpers(
        envs_mod, platform_obj=fake_platform, node_count_fn=_uninit
    )
    assert ns_uninit["_is_multinode_distributed"]() is False

    # Verify kernel accepts HOIST_SCALES constexpr and lookup() disables it on
    # multi-node cpu_offload.
    src = _ENGRAM_PY.read_text()
    assert "HOIST_SCALES: tl.constexpr = True" in src
    assert "HOIST_SCALES=not (self.cpu_offload and _is_multinode_distributed())" in src
