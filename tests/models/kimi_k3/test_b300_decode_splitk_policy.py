# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for B300 Kimi-K3.1 DecodeProjection Split-K policy,
exact dynamic SMEM sizing, and cuBLAS threshold overrides:

1. `VLLM_KIMI_K3_B300_PROJ_CUBLAS_MIN_ROWS` (opt-in split_k -> cublas cutoff).
2. `VLLM_KIMI_K3_B300_PROJ_SPLITK_EXACT_SMEM` (opt-in exact dynamic SMEM launch
   for PDL predecessor headroom and 2-CTA/SM residency).
3. `VLLM_KIMI_K3_B300_PROJ_SPLITK_POLICY` (opt-in `deep` / `splitk4` / `2cta`
   SplitKGemm tactic policies for M in 17..64).
"""

from __future__ import annotations

import ast
import dataclasses
import importlib
import importlib.util
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
GEMM_DIR = (
    REPO_ROOT / "vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/gemm"
)
POLICY_PY = GEMM_DIR / "policy.py"
SPLITK_PY = GEMM_DIR / "splitk.py"
PROJECTION_PY = GEMM_DIR / "projection.py"
DECODE_PY = GEMM_DIR / "decode.py"
PROVIDERS_PY = (
    REPO_ROOT / "vllm/models/kimi_k3/nvidia/specialized_decode/runtime/providers.py"
)
ENVS_PY = REPO_ROOT / "vllm/envs.py"
COMPILE_FACTORS_PY = REPO_ROOT / "vllm/envs_compile_factors.py"

_NEW_ENV_VARS = (
    "VLLM_KIMI_K3_B300_PROJ_CUBLAS_MIN_ROWS",
    "VLLM_KIMI_K3_B300_PROJ_SPLITK_EXACT_SMEM",
    "VLLM_KIMI_K3_B300_PROJ_SPLITK_POLICY",
)


def _load_module_from_path(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_core_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[types.ModuleType, types.ModuleType, types.ModuleType]:
    """Load `(vllm.envs, vllm.envs_compile_factors, gemm.policy)` without
    requiring `torch` (macOS CPU dev box) while reusing real imports when
    `torch` is installed (CI / GPU)."""
    try:
        import torch  # noqa: F401

        envs_mod = importlib.import_module("vllm.envs")
        ecf_mod = importlib.import_module("vllm.envs_compile_factors")
        pol_mod = importlib.import_module(
            "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm.policy"
        )
        return envs_mod, ecf_mod, pol_mod
    except ModuleNotFoundError:
        pass

    vllm_pkg = types.ModuleType("vllm")
    vllm_pkg.__path__ = [str(REPO_ROOT / "vllm")]
    monkeypatch.setitem(sys.modules, "vllm", vllm_pkg)

    envs_mod = _load_module_from_path("vllm.envs", ENVS_PY)
    monkeypatch.setitem(sys.modules, "vllm.envs", envs_mod)
    vllm_pkg.envs = envs_mod

    ecf_mod = _load_module_from_path("vllm.envs_compile_factors", COMPILE_FACTORS_PY)
    monkeypatch.setitem(sys.modules, "vllm.envs_compile_factors", ecf_mod)

    config_pkg = types.ModuleType("vllm.config")
    config_pkg.__path__ = []
    config_utils = types.ModuleType("vllm.config.utils")
    config_utils.normalize_value = lambda x: x
    config_pkg.utils = config_utils
    monkeypatch.setitem(sys.modules, "vllm.config", config_pkg)
    monkeypatch.setitem(sys.modules, "vllm.config.utils", config_utils)

    pol_mod = _load_module_from_path("_test_gemm_policy", POLICY_PY)
    monkeypatch.setitem(sys.modules, "_test_gemm_policy", pol_mod)
    return envs_mod, ecf_mod, pol_mod


def _load_splitk_and_decode_stack(
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, types.ModuleType]:
    """Load `policy`, `splitk`, `projection`, and `decode` with lightweight
    stubs for `torch`/`cutlass`/`cuda`/`flashinfer` so wiring tests run on CPU."""
    envs_mod, ecf_mod, _ = _load_core_modules(monkeypatch)

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.float16 = "float16"
    fake_torch.float32 = "float32"
    fake_torch.mm = lambda x, w, out=None: ("cublas_mm", x, w, out)

    class _FakeDevCtx:
        def __init__(self, idx):
            self.idx = idx

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    fake_torch.accelerator = types.SimpleNamespace(device_index=_FakeDevCtx)
    fake_torch.cuda = types.SimpleNamespace(
        get_device_properties=lambda dev: types.SimpleNamespace(
            multi_processor_count=148,
            shared_memory_per_multiprocessor=233472,
        )
    )

    fake_cuda = types.ModuleType("cuda")
    fake_cuda.__path__ = []
    fake_bindings = types.ModuleType("cuda.bindings")
    fake_bindings.__path__ = []
    fake_driver = types.ModuleType("cuda.bindings.driver")
    fake_driver.CUstream = object
    fake_driver.CUtensorMapDataType = types.SimpleNamespace(
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16=0,
        CU_TENSOR_MAP_DATA_TYPE_FLOAT16=1,
    )
    fake_driver.CUtensorMapSwizzle = types.SimpleNamespace(
        CU_TENSOR_MAP_SWIZZLE_128B=0
    )
    fake_driver.CUtensorMapL2promotion = types.SimpleNamespace(
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B=0
    )
    fake_cuda.bindings = fake_bindings
    fake_bindings.driver = fake_driver

    fake_cutlass = types.ModuleType("cutlass")
    fake_cutlass.__path__ = []
    fake_cutlass.Float32 = "f32"
    fake_cutlass.BFloat16 = "bf16"
    fake_cutlass.Int32 = int
    fake_cutlass.Int64 = int
    fake_cutlass.Constexpr = object
    fake_cutlass.memory = types.SimpleNamespace(
        get_smem_capacity_in_bytes=lambda arch=None: 232448
    )

    fake_cute = types.ModuleType("cutlass.cute")
    fake_cute.__path__ = []
    fake_cute.Tensor = object
    fake_cute.Layout = object
    fake_cute.TiledMma = object
    fake_cute.Int64 = int
    fake_cute.sym_int = lambda *a, **k: 0
    fake_cute.experimental = types.SimpleNamespace(
        jit=lambda fn: fn,
        kernel=lambda fn: fn,
        compile=lambda kernel, *args, **kwargs: types.SimpleNamespace(
            kernel=kernel, args=args, kwargs=kwargs
        ),
    )
    fake_cute_runtime = types.ModuleType("cutlass.cute.runtime")
    fake_cute_runtime.make_fake_stream = lambda: "fake_stream"
    fake_cute_runtime.make_fake_tensor = lambda *a, **k: "fake_tensor"
    fake_cute_nvgpu = types.ModuleType("cutlass.cute.nvgpu")
    fake_cute_nvgpu.tcgen05 = types.SimpleNamespace(
        CtaGroup=types.SimpleNamespace(ONE="ONE")
    )
    fake_cute.runtime = fake_cute_runtime
    fake_cute.nvgpu = fake_cute_nvgpu

    fake_utils = types.ModuleType("cutlass.utils")
    fake_utils.__path__ = []
    fake_bh = types.ModuleType("cutlass.utils.blackwell_helpers")
    fake_utils.blackwell_helpers = fake_bh

    fake_mlir = types.ModuleType("cutlass._mlir")
    fake_mlir.__path__ = []
    fake_dialects = types.ModuleType("cutlass._mlir.dialects")
    fake_dialects.llvm = types.SimpleNamespace()
    fake_mlir.dialects = fake_dialects

    fake_dsl = types.ModuleType("cutlass.cutlass_dsl")
    fake_dsl.dsl_user_op = lambda fn: fn

    fake_cutlass.cute = fake_cute
    fake_cutlass.utils = fake_utils
    fake_cutlass._mlir = fake_mlir
    fake_cutlass.cutlass_dsl = fake_dsl

    @dataclasses.dataclass(frozen=True)
    class _FakeSplitKTactic:
        mma_m: int
        mma_n: int
        split_k: int
        ab_stages: int

    fake_fi = types.ModuleType("flashinfer")
    fake_fi.__path__ = []
    fake_fi_gemm = types.ModuleType("flashinfer.gemm")
    fake_fi_gemm.__path__ = []
    fake_fi_kernels = types.ModuleType("flashinfer.gemm.kernels")
    fake_fi_kernels.__path__ = []
    fake_fi_splitk = types.ModuleType(
        "flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk"
    )
    fake_fi_splitk.OWNER_RANK = 0
    fake_fi_splitk.SplitKTactic = _FakeSplitKTactic
    fake_fi_splitk._store_shared_remote_v4 = lambda *a, **k: None

    # Create package hierarchy under an isolated namespace to avoid clobbering
    # real imports when running alongside GPU tests.
    root_pkg = "_test_sd"
    for pkg_name in (
        root_pkg,
        f"{root_pkg}.common",
        f"{root_pkg}.gemm",
    ):
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = []
        monkeypatch.setitem(sys.modules, pkg_name, pkg)

    fake_host = types.ModuleType(f"{root_pkg}.common.host")
    fake_host.architecture = lambda dev: "sm_103a"
    fake_host.tensor_maps = lambda specs, dev: types.SimpleNamespace(
        specs=specs, data_ptr=lambda: 0x1000
    )
    fake_host.to_cute = lambda t: types.SimpleNamespace(
        mark_layout_dynamic=lambda leading_dim=0: ("cute", t, leading_dim)
    )
    fake_host.stream = lambda dev: "fake_stream"

    @dataclasses.dataclass(frozen=True)
    class _FakeWarpTactic:
        output_tile: int
        token_tile: int
        k_tile: int
        stages: int
        b_loader_warps: int

    class _FakePreparedWarpSplitK:
        def __init__(self, weight, tactics):
            self.weight = weight
            self.tactics = dict(tactics)

        def run(self, x, out):
            return ("warp", x, out)

    fake_warp = types.ModuleType(f"{root_pkg}.gemm.warp_splitk")
    fake_warp._CTA_RESERVED_SMEM = 1024
    fake_warp.WarpSplitKTactic = _FakeWarpTactic
    fake_warp.PreparedWarpSplitK = _FakePreparedWarpSplitK
    fake_warp._smem_bytes = (
        lambda t: (t.output_tile + t.token_tile) * t.k_tile * 2 * t.stages
    )
    fake_warp.check_tactic = lambda t, n, k: None

    for name, mod in (
        ("torch", fake_torch),
        ("cuda", fake_cuda),
        ("cuda.bindings", fake_bindings),
        ("cuda.bindings.driver", fake_driver),
        ("cutlass", fake_cutlass),
        ("cutlass.cute", fake_cute),
        ("cutlass.cute.runtime", fake_cute_runtime),
        ("cutlass.cute.nvgpu", fake_cute_nvgpu),
        ("cutlass.utils", fake_utils),
        ("cutlass.utils.blackwell_helpers", fake_bh),
        ("cutlass._mlir", fake_mlir),
        ("cutlass._mlir.dialects", fake_dialects),
        ("cutlass.cutlass_dsl", fake_dsl),
        ("flashinfer", fake_fi),
        ("flashinfer.gemm", fake_fi_gemm),
        ("flashinfer.gemm.kernels", fake_fi_kernels),
        ("flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk", fake_fi_splitk),
        (f"{root_pkg}.common.host", fake_host),
        (f"{root_pkg}.gemm.warp_splitk", fake_warp),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    policy_mod = _load_module_from_path(f"{root_pkg}.gemm.policy", POLICY_PY)
    monkeypatch.setitem(sys.modules, f"{root_pkg}.gemm.policy", policy_mod)

    splitk_mod = _load_module_from_path(f"{root_pkg}.gemm.splitk", SPLITK_PY)
    monkeypatch.setitem(sys.modules, f"{root_pkg}.gemm.splitk", splitk_mod)

    proj_mod = _load_module_from_path(f"{root_pkg}.gemm.projection", PROJECTION_PY)
    monkeypatch.setitem(sys.modules, f"{root_pkg}.gemm.projection", proj_mod)

    decode_mod = _load_module_from_path(f"{root_pkg}.gemm.decode", DECODE_PY)
    monkeypatch.setitem(sys.modules, f"{root_pkg}.gemm.decode", decode_mod)

    return {
        "envs": envs_mod,
        "ecf": ecf_mod,
        "policy": policy_mod,
        "splitk": splitk_mod,
        "projection": proj_mod,
        "decode": decode_mod,
        "torch": fake_torch,
    }


class _FakeWeight:
    def __init__(self, n: int, k: int, dtype: str = "bfloat16", ptr: int = 0x1000):
        self.shape = (n, k)
        self.dtype = dtype
        self._stride = (k, 1)
        self._ptr = ptr
        self.device = types.SimpleNamespace(index=0)

    def dim(self) -> int:
        return 2

    def stride(self, dim: int | None = None):
        return self._stride if dim is None else self._stride[dim]

    def element_size(self) -> int:
        return 2

    def data_ptr(self) -> int:
        return self._ptr

    def as_strided(self, shape, stride):
        return ("strided", shape, stride)

    def t(self):
        return ("T", self.shape)


# ---------------------------------------------------------------------------
# 1. Env var defaults, parsing, and compile-factor registration
# ---------------------------------------------------------------------------


def test_env_vars_registered_and_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    envs_mod, ecf_mod, _ = _load_core_modules(monkeypatch)
    for var in _NEW_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
        assert var in envs_mod.environment_variables, var
        assert var in ecf_mod.COMPILE_FACTORS, var
        assert var not in ecf_mod.NOT_COMPILE_FACTORS, var

    assert envs_mod.VLLM_KIMI_K3_B300_PROJ_CUBLAS_MIN_ROWS == 0
    assert envs_mod.VLLM_KIMI_K3_B300_PROJ_SPLITK_EXACT_SMEM is False
    assert envs_mod.VLLM_KIMI_K3_B300_PROJ_SPLITK_POLICY == ""

    monkeypatch.setenv("VLLM_KIMI_K3_B300_PROJ_CUBLAS_MIN_ROWS", "-5")
    assert envs_mod.VLLM_KIMI_K3_B300_PROJ_CUBLAS_MIN_ROWS == 0

    monkeypatch.setenv("VLLM_KIMI_K3_B300_PROJ_CUBLAS_MIN_ROWS", "49")
    assert envs_mod.VLLM_KIMI_K3_B300_PROJ_CUBLAS_MIN_ROWS == 49

    monkeypatch.setenv("VLLM_KIMI_K3_B300_PROJ_SPLITK_EXACT_SMEM", "1")
    assert envs_mod.VLLM_KIMI_K3_B300_PROJ_SPLITK_EXACT_SMEM is True

    monkeypatch.setenv("VLLM_KIMI_K3_B300_PROJ_SPLITK_POLICY", "  SplitK4 ")
    assert envs_mod.VLLM_KIMI_K3_B300_PROJ_SPLITK_POLICY == "splitk4"

    factors = envs_mod.compile_factors()
    for var in _NEW_ENV_VARS:
        assert var in factors, var


# ---------------------------------------------------------------------------
# 2. SMEM layout, PDL headroom, residency, and tactic validation
# ---------------------------------------------------------------------------


def test_splitk_smem_bytes_and_residency(monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, pol = _load_core_modules(monkeypatch)

    # Stock KDA (64, 64, 1, 6): 96 + 96 KiB + barriers -> 193 KiB (34 KiB PDL free)
    kda_stock_smem = pol.splitk_smem_bytes(64, 64, 1, 6)
    assert kda_stock_smem == 193 * 1024
    assert pol.SM100_SMEM_CAPACITY_BYTES - kda_stock_smem >= 34 * 1024
    assert pol.splitk_max_residency(64, 64, 1, 6, exact_smem=True) == 1

    # Stock DSA (64, 64, 2, 5): 80 + 80 + 16 mailbox -> 177 KiB (50 KiB PDL free)
    dsa_stock_smem = pol.splitk_smem_bytes(64, 64, 2, 5)
    assert dsa_stock_smem == 177 * 1024
    assert pol.SM100_SMEM_CAPACITY_BYTES - dsa_stock_smem >= 50 * 1024

    # 2cta KDA M=50: (64, 56, 2, 3) -> 48 + 42 + 14 + barriers -> 105 KiB -> 2 CTAs/SM!
    kda_2cta = pol.splitk_smem_bytes(64, 56, 2, 3)
    assert kda_2cta == 105 * 1024
    assert kda_2cta <= pol.TWO_CTA_SAFE_SMEM_BUDGET
    assert 2 * (kda_2cta + pol.SM100_CTA_RESERVED_SMEM) <= pol.SM100_SM_SMEM_BYTES
    assert pol.splitk_max_residency(64, 56, 2, 3, exact_smem=True) == 2
    assert pol.splitk_max_residency(64, 56, 2, 3, exact_smem=False) == 1

    # 2cta DSA M=50: (64, 56, 4, 2) -> 32 + 28 + 42 + barriers -> 103 KiB -> 2 CTAs/SM!
    dsa_2cta = pol.splitk_smem_bytes(64, 56, 4, 2)
    assert dsa_2cta == 103 * 1024
    assert dsa_2cta <= pol.TWO_CTA_SAFE_SMEM_BUDGET
    assert pol.splitk_max_residency(64, 56, 4, 2, exact_smem=True) == 2

    # splitk4 M=50: (64, 56, 4, 6) -> 96 + 84 + 42 -> 223 KiB (exact 4 KiB PDL budget)
    sk4_m50 = pol.splitk_smem_bytes(64, 56, 4, 6)
    assert sk4_m50 == 223 * 1024
    assert sk4_m50 == pol.PDL_SAFE_SMEM_BUDGET


def test_validate_splitk_tactic_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, pol = _load_core_modules(monkeypatch)

    # Valid tactics
    pol.validate_splitk_tactic((64, 56, 4, 6), k=7168)
    pol.validate_splitk_tactic((64, 160, 2, 3), k=1536)
    pol.validate_splitk_tactic((128, 160, 1, 3), k=1536)

    # Invalid mma_m
    with pytest.raises(ValueError, match="mma_m"):
        pol.validate_splitk_tactic((32, 64, 1, 4), k=7168)

    # Non-8-aligned mma_n
    with pytest.raises(ValueError, match="multiple of 8"):
        pol.validate_splitk_tactic((64, 50, 1, 4), k=7168)

    # K not divisible by CTA_K * split_k (7168 / 128 = 56, not divisible by 3!)
    with pytest.raises(ValueError, match="not divisible"):
        pol.validate_splitk_tactic((64, 64, 3, 4), k=7168)

    # SMEM overflow ((64, 64, 4, 6) = 241 KiB > 227 KiB)
    with pytest.raises(ValueError, match="SMEM"):
        pol.validate_splitk_tactic((64, 64, 4, 6), k=7168)

    # Invalid split_k / ab_stages
    with pytest.raises(ValueError, match="split_k"):
        pol.validate_splitk_tactic((64, 64, 0, 4), k=7168)
    with pytest.raises(ValueError, match="ab_stages"):
        pol.validate_splitk_tactic((64, 64, 1, 0), k=7168)


# ---------------------------------------------------------------------------
# 3. Stock identity, NCU root-cause geometry, and opt-in policy transitions
# ---------------------------------------------------------------------------


def _reference_stock_policies(tp: int, rows: int, batches: list[int]):
    """Verbatim pre-MR `projection_policies` from `providers.py`."""
    policies = {}
    for batch in batches:
        n = next((b for b in (8, 16, 32) if batch <= b), 64)
        if rows == 6288 and (tp == 8 or n > 8):
            tactic = (64, 64, 1, 6) if n == 64 else (128, n, 2, 5 if n == 32 else 6)
        else:
            stages = {8: 8, 16: 10, 32: 8, 64: 6 if rows == 3216 else 5}[n]
            tactic = (64, n, 4 if n == 8 else 2, stages)
        policies[batch] = tactic
    return policies


@pytest.mark.parametrize(
    ("tp", "rows", "k"),
    [(8, 6288, 7168), (8, 3808, 7168), (16, 3216, 7168), (8, 4096, 1536)],
)
def test_default_policy_is_bit_identical_to_stock(
    monkeypatch: pytest.MonkeyPatch,
    tp: int,
    rows: int,
    k: int,
) -> None:
    _, _, pol = _load_core_modules(monkeypatch)
    monkeypatch.delenv("VLLM_KIMI_K3_B300_PROJ_SPLITK_POLICY", raising=False)
    batches = [1, 2, 5, 8, 9, 16, 17, 20, 32, 33, 40, 48, 50, 56, 64, 65, 160, 320]
    assert pol.resolve_projection_policies(tp, rows, batches, k=k) == (
        _reference_stock_policies(tp, rows, batches)
    )


def test_ncu_f627ee35_root_cause_and_opt_in_policies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, pol = _load_core_modules(monkeypatch)
    batches = [1, 8, 16, 20, 32, 40, 48, 50, 56, 64, 65, 160]

    # Stock NCU root cause at M=50:
    # KDA (6288, 7168) -> (64, 64, 1, 6) -> grid=(99, 1, 1) -> 49/148 SMs IDLE
    stock_kda = pol.resolve_projection_policies(8, 6288, batches, k=7168, policy="")
    assert stock_kda[50] == (64, 64, 1, 6)
    assert pol.splitk_grid_shape(6288, 50, *stock_kda[50][:3]) == (99, 1, 1)

    # DSA (3808, 7168) -> (64, 64, 2, 5) -> grid=(60, 2, 1) = 120 -> 28/148 SMs IDLE
    stock_dsa = pol.resolve_projection_policies(8, 3808, batches, k=7168, policy="")
    assert stock_dsa[50] == (64, 64, 2, 5)
    assert pol.splitk_grid_shape(3808, 50, *stock_dsa[50][:3]) == (60, 2, 1)

    # Mode "deep": keeps 1-wave grid, tightens mma_n=56, raises stages + PDL headroom
    deep_kda = pol.resolve_projection_policies(8, 6288, batches, k=7168, policy="deep")
    deep_dsa = pol.resolve_projection_policies(8, 3808, batches, k=7168, policy="deep")
    assert deep_kda[50] == (64, 56, 1, 7)
    assert deep_dsa[50] == (64, 56, 2, 6)
    assert deep_dsa[64] == (64, 64, 2, 6)  # bumped from stock 5 -> 6 stages
    for b in (20, 32, 40, 48, 50, 56, 64):
        assert pol.splitk_smem_bytes(*deep_kda[b]) <= pol.PDL_SAFE_SMEM_BUDGET
        assert pol.splitk_smem_bytes(*deep_dsa[b]) <= pol.PDL_SAFE_SMEM_BUDGET
    # <=16 and >64 stay stock
    for b in (1, 8, 16, 65, 160):
        assert deep_kda[b] == stock_kda[b]
        assert deep_dsa[b] == stock_dsa[b]

    # Mode "splitk4": KDA M=50 -> (64, 56, 4, 6) -> grid=(99, 4, 1) = 396 CTAs
    # 3 waves on 148 SMs: 89.2% SM eff (vs stock 66.9%), 42 vs 56 K-tile-waves
    sk4_kda = pol.resolve_projection_policies(
        8, 6288, batches, k=7168, policy="splitk4"
    )
    sk4_dsa = pol.resolve_projection_policies(
        8, 3808, batches, k=7168, policy="splitk4"
    )
    assert sk4_kda[50] == (64, 56, 4, 6)
    assert sk4_kda[64] == (64, 64, 4, 5)
    gx, gy, gz = pol.splitk_grid_shape(6288, 50, *sk4_kda[50][:3])
    assert (gx, gy, gz) == (99, 4, 1)
    assert gx * gy == 396
    assert (gx * gy) / (3 * pol.B300_SM_COUNT) > 0.89

    assert sk4_dsa[50] == (64, 56, 4, 6)
    assert pol.splitk_grid_shape(3808, 50, *sk4_dsa[50][:3]) == (60, 4, 1)
    for b in (20, 32, 40, 48, 50, 56, 64):
        assert pol.splitk_smem_bytes(*sk4_kda[b]) <= pol.PDL_SAFE_SMEM_BUDGET
        assert pol.splitk_smem_bytes(*sk4_dsa[b]) <= pol.PDL_SAFE_SMEM_BUDGET

    # Mode "2cta": exact-SMEM <= 112 KiB -> 2 CTAs/SM -> 1 wave across all 148 SMs!
    two_kda = pol.resolve_projection_policies(8, 6288, batches, k=7168, policy="2cta")
    two_dsa = pol.resolve_projection_policies(8, 3808, batches, k=7168, policy="2cta")
    assert two_kda[50] == (64, 56, 2, 3)
    kda_2cta_grid = pol.splitk_grid_shape(6288, 50, *two_kda[50][:3])
    assert kda_2cta_grid == (99, 2, 1)
    assert kda_2cta_grid[0] * kda_2cta_grid[1] <= 2 * pol.B300_SM_COUNT
    for b in (20, 32, 40, 48, 50, 56, 64):
        assert pol.splitk_smem_bytes(*two_kda[b]) <= pol.TWO_CTA_SAFE_SMEM_BUDGET
        assert pol.splitk_max_residency(*two_kda[b], exact_smem=True) == 2

    assert two_dsa[50] == (64, 56, 4, 2)
    dsa_2cta_grid = pol.splitk_grid_shape(3808, 50, *two_dsa[50][:3])
    assert dsa_2cta_grid == (60, 4, 1)
    assert dsa_2cta_grid[0] * dsa_2cta_grid[1] <= 2 * pol.B300_SM_COUNT
    for b in (20, 32, 40, 48, 50, 56):
        assert pol.splitk_smem_bytes(*two_dsa[b]) <= pol.TWO_CTA_SAFE_SMEM_BUDGET
        assert pol.splitk_max_residency(*two_dsa[b], exact_smem=True) == 2
    # DSA M=64: (64, 64, 4, 2) lacks 2-CTA margin, falls back cleanly to 1-CTA deep
    assert two_dsa[64] == (64, 64, 2, 6)
    assert pol.splitk_smem_bytes(*two_dsa[64]) <= pol.PDL_SAFE_SMEM_BUDGET


def test_policy_k_clamping_and_unknown_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, pol = _load_core_modules(monkeypatch)

    # K=1536 (12 K-tiles): split_k=4 -> k_tile_count=3, clamps stages to 3
    p_1536 = pol.resolve_projection_policies(
        8, 4096, [20, 50, 64], k=1536, policy="splitk4"
    )
    assert p_1536[20] == (64, 24, 4, 3)
    assert p_1536[50] == (64, 56, 4, 3)
    assert p_1536[64] == (64, 64, 4, 3)

    # K=256 (2 K-tiles): split_k=4 cannot divide 2, clamps cleanly to split_k=2
    p_256 = pol.resolve_projection_policies(8, 3808, [50], k=256, policy="splitk4")
    assert p_256[50][2] == 2
    pol.validate_splitk_tactic(p_256[50], k=256)

    # Unknown policy fails closed
    with pytest.raises(ValueError, match="VLLM_KIMI_K3_B300_PROJ_SPLITK_POLICY"):
        pol.resolve_projection_policies(8, 6288, [50], k=7168, policy="invalid_mode")


# ---------------------------------------------------------------------------
# 4. DecodeProjection, PreparedProjection, and SplitKGemm wiring
# ---------------------------------------------------------------------------


def test_decode_projection_cublas_threshold_and_exact_smem_wiring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mods = _load_splitk_and_decode_stack(monkeypatch)
    pol = mods["policy"]
    decode = mods["decode"]
    projection = mods["projection"]

    for var in _NEW_ENV_VARS:
        monkeypatch.delenv(var, raising=False)

    weight = _FakeWeight(6288, 7168)
    batches = [1, 8, 16, 17, 32, 33, 40, 48, 49, 50, 64, 65, 160]

    # Stock default: 1..16 warp, 17..64 split_k, 65+ cublas, exact_smem=False
    policies_stock = pol.resolve_projection_policies(8, 6288, batches, k=7168)
    dp_stock = decode.DecodeProjection(weight, batches, policies_stock)
    assert dp_stock.engine(1) == dp_stock.engine(16) == "warp"
    assert (
        dp_stock.engine(17) == dp_stock.engine(50) == dp_stock.engine(64) == "split_k"
    )
    assert dp_stock.engine(65) == dp_stock.engine(160) == "cublas"
    assert dp_stock.split is not None
    assert dp_stock.split.exact_smem is False
    assert dp_stock.split.kernels[50].kernel.exact_smem is False
    assert dp_stock.split.kernels[50].kernel.launch_smem_bytes == 232448

    # CUBLAS_MIN_ROWS=49: M=50 switches to cuBLAS, 17..48 stays split_k, 1..16 warp
    monkeypatch.setenv("VLLM_KIMI_K3_B300_PROJ_CUBLAS_MIN_ROWS", "49")
    dp_49 = decode.DecodeProjection(weight, batches, policies_stock)
    assert dp_49.engine(16) == "warp"
    assert dp_49.engine(17) == dp_49.engine(48) == "split_k"
    assert dp_49.engine(49) == dp_49.engine(50) == dp_49.engine(64) == "cublas"
    assert dp_49.split is not None
    assert 49 not in dp_49.split.kernels
    assert 50 not in dp_49.split.kernels

    # CUBLAS_MIN_ROWS=33: 17..32 split_k, 33+ cublas
    monkeypatch.setenv("VLLM_KIMI_K3_B300_PROJ_CUBLAS_MIN_ROWS", "33")
    dp_33 = decode.DecodeProjection(weight, batches, policies_stock)
    assert dp_33.engine(16) == "warp"
    assert dp_33.engine(32) == "split_k"
    assert dp_33.engine(33) == dp_33.engine(50) == "cublas"

    # CUBLAS_MIN_ROWS=17: 1..16 warp, 17+ cublas -> no PreparedProjection built
    monkeypatch.setenv("VLLM_KIMI_K3_B300_PROJ_CUBLAS_MIN_ROWS", "17")
    dp_17 = decode.DecodeProjection(weight, batches, policies_stock)
    assert dp_17.engine(16) == "warp"
    assert dp_17.engine(17) == dp_17.engine(50) == "cublas"
    assert dp_17.split is None

    # CUBLAS_MIN_ROWS=1: all cublas -> neither warp nor split built
    monkeypatch.setenv("VLLM_KIMI_K3_B300_PROJ_CUBLAS_MIN_ROWS", "1")
    dp_1 = decode.DecodeProjection(weight, batches, policies_stock)
    assert all(dp_1.engine(b) == "cublas" for b in batches)
    assert dp_1.warp is None and dp_1.split is None

    # Values > 65 clamp to stock 65 (never extends split_k past 64)
    monkeypatch.setenv("VLLM_KIMI_K3_B300_PROJ_CUBLAS_MIN_ROWS", "128")
    dp_clamped = decode.DecodeProjection(weight, batches, policies_stock)
    assert dp_clamped.engine(64) == "split_k"
    assert dp_clamped.engine(65) == "cublas"

    # Skinny still takes priority when provided
    skinny = types.SimpleNamespace(
        configs={1, 50}, run=lambda x, out: ("skinny", x, out)
    )
    monkeypatch.setenv("VLLM_KIMI_K3_B300_PROJ_CUBLAS_MIN_ROWS", "1")
    dp_skinny = decode.DecodeProjection(weight, batches, policies_stock, skinny=skinny)
    assert dp_skinny.engine(1) == dp_skinny.engine(50) == "skinny"
    assert dp_skinny.engine(64) == "cublas"

    # EXACT_SMEM=1 wires exact launch SMEM & distinct compile_projection cache entry
    monkeypatch.delenv("VLLM_KIMI_K3_B300_PROJ_CUBLAS_MIN_ROWS", raising=False)
    monkeypatch.setenv("VLLM_KIMI_K3_B300_PROJ_SPLITK_EXACT_SMEM", "1")
    dp_exact = decode.DecodeProjection(weight, batches, policies_stock)
    assert dp_exact.split is not None
    assert dp_exact.split.exact_smem is True
    assert dp_exact.split.kernels[50].kernel.exact_smem is True
    assert dp_exact.split.kernels[50].kernel.launch_smem_bytes == 193 * 1024
    assert dp_exact.split.kernels[50] is not dp_stock.split.kernels[50]

    # POLICY="2cta" automatically enables exact_smem=True even with EXACT_SMEM unset
    monkeypatch.delenv("VLLM_KIMI_K3_B300_PROJ_SPLITK_EXACT_SMEM", raising=False)
    monkeypatch.setenv("VLLM_KIMI_K3_B300_PROJ_SPLITK_POLICY", "2cta")
    policies_2cta = pol.resolve_projection_policies(8, 6288, batches, k=7168)
    dp_2cta = decode.DecodeProjection(weight, batches, policies_2cta)
    assert dp_2cta.split is not None
    assert dp_2cta.split.exact_smem is True
    assert dp_2cta.split.kernels[50].kernel.launch_smem_bytes == 105 * 1024

    # PreparedProjection fails closed when split_k does not divide K // 128
    with pytest.raises(ValueError, match="not divisible"):
        projection.PreparedProjection(weight, {50: (64, 64, 3, 4)})


# ---------------------------------------------------------------------------
# 5. AST invariants & #67 Rule #3 guard checks
# ---------------------------------------------------------------------------


def test_source_ast_invariants_and_no_bare_stream_capturing() -> None:
    """Verify valid Python AST, zero bare `is_current_stream_capturing()` calls
    (#67 Rule #3), zero dynamic `if` inside `@cute.experimental.jit`
    `SplitKGemm.__call__`, and compile-factor coverage for new env vars."""
    sources = {
        "policy.py": POLICY_PY.read_text(),
        "splitk.py": SPLITK_PY.read_text(),
        "projection.py": PROJECTION_PY.read_text(),
        "decode.py": DECODE_PY.read_text(),
        "providers.py": PROVIDERS_PY.read_text(),
    }

    for label, src in sources.items():
        ast.parse(src, filename=label)
        assert "is_current_stream_capturing" not in src, label

    # Verify SplitKGemm.__call__ has no dynamic If/IfExp (evaluated in __init__ instead)
    splitk_tree = ast.parse(sources["splitk.py"], filename="splitk.py")
    splitk_cls = next(
        n
        for n in splitk_tree.body
        if isinstance(n, ast.ClassDef) and n.name == "SplitKGemm"
    )
    call_fn = next(
        n
        for n in splitk_cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "__call__"
    )
    for node in ast.walk(call_fn):
        assert not isinstance(node, (ast.If, ast.IfExp)), (
            "SplitKGemm.__call__ must avoid dynamic if/IfExp under cute.jit"
        )

    # Verify providers.py passes k=weight.shape[1] to projection_policies
    assert "projection_policies(tp, pitch, batches, k=weight.shape[1])" in (
        sources["providers.py"]
    )
    # Verify all new env reads in policy.py are registered in envs_compile_factors.py
    cf_src = COMPILE_FACTORS_PY.read_text()
    for var in _NEW_ENV_VARS:
        assert f'"{var}"' in cf_src, var
