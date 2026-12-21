# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
"""D18 Target 3: SM120 CuTe-DSL Persistent TMA Turnstile Split-K BF16 Router GEMM.

Marker: D18_SM120_TMA_STREAMK_GATE_GEMM_V1

Computes `out[M, N] = x[M, K] @ weight[N, K]^T` in 100% pure BF16 with FP32
Tensor Core accumulation (`mma.sync.m16n8k16`) and direct FP32 or BF16 output
— eliminating `cuBLASLt`'s legacy SM80 `cutlass_80` fallback and separate
`splitKreduce_kernel` (`4.44 MB` DRAM round-trip, `5.57-5.76 us` = 36.5% of total
on `[288, 5120] x [5120, 384]`).

Backends controlled by `VLLM_SM120_GATE_GEMM`:
  - `"0"` / `"off"`: disabled (stock vLLM dispatch).
  - `"1"` / `"cute"` / `"streamk"` / `"tma"`: SM120 CuTe-DSL Persistent TMA
    Single-Launch Deterministic L2-Hot Turnstile Split-K (FP32 or BF16 output).
  - `"cublaslt"` / `"2"`: verified `cuBLASLt` pinned engine (`algo_id=21,
    tile_id=18, split_k=12, red=4, stages=15` for `M>64`, `tile_id=15, sk=12`
    for `M<=64`).
"""

from __future__ import annotations

import ctypes
import re
import statistics
import weakref
from dataclasses import dataclass
from typing import Any

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform

from ._ll_router_common import current_cuda_stream, is_cutedsl_available

logger = init_logger(__name__)

# D19_P1_D18_UNIFIED_GATES_V1
GATE_MIN_K = 512
GATE_MIN_N = 16
GATE_MAX_N = 1024
GATE_DEFAULT_MAX_DECODE_M = 384
GATE_ATOMIC_DEFAULT_MAX_DECODE_M = 768
GATE_DEFAULT_MIN_PREFILL_M = 3072
GATE_CUBLASLT_MAX_DECODE_M = 320
COUNTER_STRIDE_INTS = 64  # 256 B/tile: arr (+0 B) & done (+128 B) on distinct L2 lines
DEFAULT_MAX_TILES = 4096
DEFAULT_MAX_COUNTERS = DEFAULT_MAX_TILES * COUNTER_STRIDE_INTS
DEFAULT_PARTIALS_FLOATS = 4 * 1024 * 1024  # 16 MiB persistent L2-hot scratch
K0_LEAN_GREENCTX_SAFE_SMS = 156

# ---------------------------------------------------------------------------
# Env / Mode Parsing
# ---------------------------------------------------------------------------


def gate_mode() -> str:
    """Return normalized D18 gate mode (`off`/`cute`/`cublaslt`/`atomic`)."""
    raw = envs.VLLM_SM120_GATE_GEMM
    val = raw.strip().lower()
    if val in ("1", "true", "auto", "cute", "cutedsl", "streamk", "tma", "on"):
        return "cute"
    if val in ("2", "cublaslt", "lt"):
        return "cublaslt"
    if val in ("3", "atomic", "atomic_fp32", "d22"):
        return "atomic"
    return "off"


def gate_zero_elim_mode() -> str:
    """Return normalized in-kernel split-K zero-elimination mode for atomic gate GEMM.

    Modes:
      - `'off'` (default): separate PDL `_zero_k` launch before `Sm120Bf16GateKernel`.
      - `'prologue'`: deadlock-free first-arrival CAS prologue-zero inside
        `Sm120Bf16GateKernel` (safe for any SM count / 156-SM GreenCtx / multi-wave).
      - `'k0_lean'`: single-wave `split_idx == 0` prologue-zero (auto-downgrades to
        `'prologue'` when `total_work > min(sm_count, 156)`).
    """
    raw = envs.VLLM_SM120_GATE_GEMM_ZERO_ELIM.strip().lower()
    if raw in ("1", "on", "true", "yes", "auto", "prologue"):
        return "prologue"
    if raw in ("k0_lean", "k0", "2"):
        return "k0_lean"
    return "off"


def resolve_gate_zero_elim(
    eff_atomic: bool,
    *,
    n: int,
    total_work: int,
    sm_count: int,
    mode: str | None = None,
) -> str:
    """Resolve effective in-kernel zero-elimination mode for an atomic split-K call."""
    if not eff_atomic or (n % 4) != 0:
        return "off"
    req = gate_zero_elim_mode() if mode is None else mode
    if req == "off":
        return "off"
    if req == "k0_lean":
        safe_sms = (
            min(sm_count, K0_LEAN_GREENCTX_SAFE_SMS)
            if sm_count >= K0_LEAN_GREENCTX_SAFE_SMS
            else sm_count
        )
        if safe_sms > 0 and total_work <= safe_sms:
            return "k0_lean"
        return "prologue"
    return "prologue"


def _ll_bf16_cutoff(n: int, k: int) -> int:
    """Silicon-verified upper bound (exclusive) where LLBf16SplitK beats D18/mm."""
    if n >= 256 and k >= 4096:
        return 49
    if n <= 128 and k >= 4096:
        return 65
    return 1


def gate_min_m(n: int, k: int, *, atomic_mode: bool = False) -> int:
    """Minimum M routed to D18 (below this, `GateLinear` keeps `LLBf16SplitK` or `mm`)."""
    override = envs.VLLM_SM120_GATE_GEMM_MIN_M
    if override > 0:
        return override
    # D23 silicon-verified: deadlock-free atomic-FP32 split-K beats LLBf16SplitK
    # across M=1..48 on SM120 (E=384: 2.64-2.72 us vs 3.89-5.92 us; E=256: 1.89 us
    # vs 3.07-4.72 us; E=128: 0.84-1.59 us vs 1.96-3.74 us).
    if atomic_mode:
        return 1
    # On RTX PRO 6000 (SM120, CUDA 13.2):
    #   - Target N=384, K=5120: LLBf16SplitK wins for M<=48 (3.5-5.4 us), then
    #     degrades to 9.54 us at M=64 where D18 COOP runs in 6.64 us (-2.90 us).
    #   - Draft N=128, K=5120: LLBf16SplitK runs in 3.3-4.24 us for M<=64, and
    #     D18 COOP beats torch.mm across M>=65 (e.g. 5.98 us vs 7.21 us at M=288).
    return _ll_bf16_cutoff(n, k)


def gate_max_decode_m(*, atomic_mode: bool = False) -> int:
    """Upper Decode M bound for D18 CuTe-DSL Split-K (384 COOP / 768 atomic)."""
    if atomic_mode and not envs.is_set("VLLM_SM120_GATE_GEMM_MAX_DECODE_M"):
        return GATE_ATOMIC_DEFAULT_MAX_DECODE_M
    return max(0, envs.VLLM_SM120_GATE_GEMM_MAX_DECODE_M)


def gate_min_prefill_m() -> int:
    """Lower Prefill M bound for D18 CuTe-DSL Persistent TMA (default 3072)."""
    val = envs.VLLM_SM120_GATE_GEMM_MIN_PREFILL_M
    return max(1, val)


def gate_config_override() -> str:
    return envs.VLLM_SM120_GATE_GEMM_CONFIG.strip()


def cute_gate_shape_eligible(
    m: int,
    n: int,
    k: int,
    *,
    min_m: int | None = None,
    max_decode_m: int | None = None,
    min_prefill_m: int | None = None,
    has_config_override: bool | None = None,
) -> bool:
    """Whether `(M, N, K)` lies in a silicon-verified winning D18 CuTe-DSL band.

    Verified bands on SM120 (188 SMs):
      - Decode COOP Split-K: `M in [min_m, max_decode_m]` (default `49..384` for
        Target `N=384`, `65..384` for Draft `N=128`; single-wave `<=180` CTAs).
      - Prefill Persistent TMA (`split_k=1`): `N > 128` and `M >= 3072`.
    Bypasses Decode boundary replay (`M=448..2048`, e.g. `M=576..704`) where
    `GATE_64x64x64_W2x2_S4_SK2` regresses (`20.0 us` vs stock `10.2 us`).
    """
    eff_min_m = gate_min_m(n, k) if min_m is None else min_m
    if m < eff_min_m:
        return False
    has_ov = (
        bool(gate_config_override())
        if has_config_override is None
        else has_config_override
    )
    if has_ov:
        return True
    eff_max_dec = gate_max_decode_m() if max_decode_m is None else max_decode_m
    eff_min_pf = gate_min_prefill_m() if min_prefill_m is None else min_prefill_m
    return m <= eff_max_dec or (n > 128 and m >= eff_min_pf)


def gate_autotune_enabled() -> bool:
    return envs.VLLM_SM120_GATE_GEMM_AUTOTUNE


def gate_aux_enabled() -> bool:
    return envs.VLLM_SM120_GATE_GEMM_AUX


def _supports_sm120_gate_shape(k: int, n: int) -> bool:
    return (
        GATE_MIN_N <= n <= GATE_MAX_N
        and n % 16 == 0
        and k >= GATE_MIN_K
        and k % 64 == 0
    )


def supports_sm120_gate_gemm(k: int, n: int) -> bool:
    return (
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
        and _supports_sm120_gate_shape(k, n)
    )


# ---------------------------------------------------------------------------
# Verified cuBLASLt Pinned Engine (`VLLM_SM120_GATE_GEMM=cublaslt`)
# ---------------------------------------------------------------------------

_CUDA_R_32F = 0
_CUDA_R_16BF = 14
_CUBLAS_COMPUTE_32F = 68
_CUBLAS_OP_N = 0
_CUBLAS_OP_T = 1
_CUBLASLT_MATMUL_DESC_TRANSA = 3
_CUBLASLT_MATMUL_DESC_TRANSB = 4
_CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 1
_CUBLASLT_ALGO_CONFIG_ID = 0
_CUBLASLT_ALGO_CONFIG_TILE_ID = 1
_CUBLASLT_ALGO_CONFIG_SPLITK_NUM = 2
_CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME = 3
_CUBLASLT_ALGO_CONFIG_STAGES_ID = 6


class _CublasLtMatmulAlgo(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint64 * 8)]


class _CublasLtMatmulHeuristicResult(ctypes.Structure):
    _fields_ = [
        ("algo", _CublasLtMatmulAlgo),
        ("workspaceSize", ctypes.c_size_t),
        ("state", ctypes.c_int),
        ("wavesCount", ctypes.c_float),
        ("reserved", ctypes.c_int * 4),
    ]


@dataclass(slots=True)
class _CachedGateLtPlan:
    algo: _CublasLtMatmulAlgo
    workspace_size: int
    algo_id: int
    tile_id: int
    splitk: int
    red: int
    stages: int


class _CublasLtGateEngine:
    """Persistent per-device cuBLASLt engine for BF16xBF16 -> FP32/BF16 router GEMMs.

    Pins the SM120-verified `algo_id=21, tile_id=18 (128x64), split_k=12, red=4,
    stages=15` plan for `M > 64` (saving `-1.86 us` NCU / `-3.93 us` warm-L2 per
    layer) and `tile_id=15, split_k=12..16` for `M <= 64`. 100% CUDA Graph safe
    once cached before capture.
    """

    def __init__(self, device_index: int, workspace_mb: int = 16) -> None:
        self.device_index = device_index
        self.device = torch.device("cuda", device_index)
        self.workspace_bytes = workspace_mb * 1024 * 1024
        self._lib = self._load_lib()
        self._handle = ctypes.c_void_p()
        with torch.cuda.device(self.device):
            rc = self._lib.cublasLtCreate(ctypes.byref(self._handle))
            if rc != 0:
                raise RuntimeError(f"cublasLtCreate failed: rc={rc}")
            self._workspace = torch.empty(
                self.workspace_bytes, dtype=torch.uint8, device=self.device
            )
            self._workspaces: dict[int, torch.Tensor] = {}
        self._plans: dict[tuple[int, int, int, bool], _CachedGateLtPlan | None] = {}
        self._descs: dict[
            tuple[int, int, int, bool],
            tuple[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p],
        ] = {}
        self._alpha = ctypes.c_float(1.0)
        self._beta = ctypes.c_float(0.0)

    @staticmethod
    def _load_lib() -> ctypes.CDLL:
        last_err: Exception | None = None
        for name in ("libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"):
            try:
                lib = ctypes.CDLL(name)
                lib.cublasLtMatmul.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_void_p,
                ]
                lib.cublasLtMatmul.restype = ctypes.c_int
                return lib
            except OSError as exc:
                last_err = exc
        raise RuntimeError(f"Unable to load libcublasLt: {last_err}")

    def _get_descs(
        self, m: int, n: int, k: int, out_is_fp32: bool
    ) -> tuple[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]:
        key = (m, n, k, out_is_fp32)
        cached = self._descs.get(key)
        if cached is not None:
            return cached
        lib = self._lib
        op_desc = ctypes.c_void_p()
        assert (
            lib.cublasLtMatmulDescCreate(
                ctypes.byref(op_desc), _CUBLAS_COMPUTE_32F, _CUDA_R_32F
            )
            == 0
        )
        trans_a = ctypes.c_int32(_CUBLAS_OP_T)
        trans_b = ctypes.c_int32(_CUBLAS_OP_N)
        assert (
            lib.cublasLtMatmulDescSetAttribute(
                op_desc, _CUBLASLT_MATMUL_DESC_TRANSA, ctypes.byref(trans_a), 4
            )
            == 0
        )
        assert (
            lib.cublasLtMatmulDescSetAttribute(
                op_desc, _CUBLASLT_MATMUL_DESC_TRANSB, ctypes.byref(trans_b), 4
            )
            == 0
        )
        c_type = _CUDA_R_32F if out_is_fp32 else _CUDA_R_16BF
        a_desc = ctypes.c_void_p()
        b_desc = ctypes.c_void_p()
        c_desc = ctypes.c_void_p()
        assert (
            lib.cublasLtMatrixLayoutCreate(ctypes.byref(a_desc), _CUDA_R_16BF, k, n, k)
            == 0
        )
        assert (
            lib.cublasLtMatrixLayoutCreate(ctypes.byref(b_desc), _CUDA_R_16BF, k, m, k)
            == 0
        )
        assert (
            lib.cublasLtMatrixLayoutCreate(ctypes.byref(c_desc), c_type, n, m, n) == 0
        )
        entry = (op_desc, a_desc, b_desc, c_desc)
        self._descs[key] = entry
        return entry

    def _get_algo_i32(self, algo: _CublasLtMatmulAlgo, attr: int) -> int:
        val = ctypes.c_int32(-1)
        sz = ctypes.c_size_t(0)
        rc = self._lib.cublasLtMatmulAlgoConfigGetAttribute(
            ctypes.byref(algo), attr, ctypes.byref(val), 4, ctypes.byref(sz)
        )
        return int(val.value) if rc == 0 else -1

    def _try_explicit_algo(
        self,
        op_desc: ctypes.c_void_p,
        a_desc: ctypes.c_void_p,
        b_desc: ctypes.c_void_p,
        c_desc: ctypes.c_void_p,
        out_is_fp32: bool,
        *,
        algo_id: int,
        tile_id: int,
        splitk: int,
        red: int,
        stages: int,
    ) -> _CachedGateLtPlan | None:
        lib = self._lib
        c_type = _CUDA_R_32F if out_is_fp32 else _CUDA_R_16BF
        algo = _CublasLtMatmulAlgo()
        rc = lib.cublasLtMatmulAlgoInit(
            self._handle,
            ctypes.c_int(_CUBLAS_COMPUTE_32F),
            ctypes.c_int(_CUDA_R_32F),
            ctypes.c_int(_CUDA_R_16BF),
            ctypes.c_int(_CUDA_R_16BF),
            ctypes.c_int(c_type),
            ctypes.c_int(c_type),
            ctypes.c_int(algo_id),
            ctypes.byref(algo),
        )
        if rc != 0:
            return None
        for attr, val in (
            (_CUBLASLT_ALGO_CONFIG_TILE_ID, tile_id),
            (_CUBLASLT_ALGO_CONFIG_SPLITK_NUM, splitk),
            (_CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, red),
            (_CUBLASLT_ALGO_CONFIG_STAGES_ID, stages),
        ):
            v = ctypes.c_int32(val)
            if (
                lib.cublasLtMatmulAlgoConfigSetAttribute(
                    ctypes.byref(algo), attr, ctypes.byref(v), 4
                )
                != 0
            ):
                return None
        res = _CublasLtMatmulHeuristicResult()
        rc = lib.cublasLtMatmulAlgoCheck(
            self._handle,
            op_desc,
            a_desc,
            b_desc,
            c_desc,
            c_desc,
            ctypes.byref(algo),
            ctypes.byref(res),
        )
        if rc != 0 or res.state != 0 or res.workspaceSize > self.workspace_bytes:
            return None
        return _CachedGateLtPlan(
            algo=algo,
            workspace_size=int(res.workspaceSize),
            algo_id=algo_id,
            tile_id=tile_id,
            splitk=splitk,
            red=red,
            stages=stages,
        )

    def _workspace_for_stream(self, stream_ptr: int) -> torch.Tensor | None:
        ws = self._workspaces.get(stream_ptr)
        if ws is not None:
            return ws
        if not self._workspaces:
            self._workspaces[stream_ptr] = self._workspace
            return self._workspace
        if torch.cuda.is_current_stream_capturing():
            return None
        with torch.cuda.device(self.device):
            ws = torch.empty(
                self.workspace_bytes, dtype=torch.uint8, device=self.device
            )
        self._workspaces[stream_ptr] = ws
        return ws

    def _exec(
        self,
        op_desc: ctypes.c_void_p,
        a_desc: ctypes.c_void_p,
        b_desc: ctypes.c_void_p,
        c_desc: ctypes.c_void_p,
        algo: _CublasLtMatmulAlgo,
        ws_size: int,
        w_ptr: int,
        x_ptr: int,
        out_ptr: int,
        stream_ptr: int,
    ) -> int:
        ws = self._workspace_for_stream(stream_ptr) if ws_size > 0 else self._workspace
        if ws is None:
            return -1
        return int(
            self._lib.cublasLtMatmul(
                self._handle,
                op_desc,
                ctypes.byref(self._alpha),
                ctypes.c_void_p(w_ptr),
                a_desc,
                ctypes.c_void_p(x_ptr),
                b_desc,
                ctypes.byref(self._beta),
                ctypes.c_void_p(out_ptr),
                c_desc,
                ctypes.c_void_p(out_ptr),
                c_desc,
                ctypes.byref(algo),
                ctypes.c_void_p(ws.data_ptr()),
                ctypes.c_size_t(ws_size),
                ctypes.c_void_p(stream_ptr),
            )
        )

    def _select_plan(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        *,
        out_is_fp32: bool,
        autotune: bool,
        max_heuristics: int = 128,
    ) -> _CachedGateLtPlan | None:
        m, k = int(x.shape[0]), int(x.shape[1])
        n = int(w.shape[0])
        op_desc, a_desc, b_desc, c_desc = self._get_descs(m, n, k, out_is_fp32)
        lib = self._lib

        # Fast-path explicit verified pins before running heuristic sweep.
        if not autotune and k == 5120 and n == 384:
            if 64 < m <= GATE_CUBLASLT_MAX_DECODE_M:
                for stg in (15, 12, 10):
                    pinned = self._try_explicit_algo(
                        op_desc,
                        a_desc,
                        b_desc,
                        c_desc,
                        out_is_fp32,
                        algo_id=21,
                        tile_id=18,
                        splitk=12,
                        red=4,
                        stages=stg,
                    )
                    if pinned is not None:
                        return pinned
            elif m <= 64:
                for sk in (12, 16):
                    for stg in (15, 12, 10):
                        pinned = self._try_explicit_algo(
                            op_desc,
                            a_desc,
                            b_desc,
                            c_desc,
                            out_is_fp32,
                            algo_id=21,
                            tile_id=15,
                            splitk=sk,
                            red=4,
                            stages=stg,
                        )
                        if pinned is not None:
                            return pinned

        pref = ctypes.c_void_p()
        if lib.cublasLtMatmulPreferenceCreate(ctypes.byref(pref)) != 0:
            return None
        try:
            ws_u64 = ctypes.c_uint64(self.workspace_bytes)
            lib.cublasLtMatmulPreferenceSetAttribute(
                pref,
                _CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                ctypes.byref(ws_u64),
                8,
            )
            results = (_CublasLtMatmulHeuristicResult * max_heuristics)()
            returned = ctypes.c_int(0)
            rc = lib.cublasLtMatmulAlgoGetHeuristic(
                self._handle,
                op_desc,
                a_desc,
                b_desc,
                c_desc,
                c_desc,
                pref,
                max_heuristics,
                results,
                ctypes.byref(returned),
            )
            if rc != 0 or returned.value <= 0:
                return None

            candidates: list[_CachedGateLtPlan] = []
            for i in range(returned.value):
                r = results[i]
                if r.state != 0 or r.workspaceSize > self.workspace_bytes:
                    continue
                algo = _CublasLtMatmulAlgo()
                ctypes.memmove(
                    ctypes.byref(algo),
                    ctypes.byref(r.algo),
                    ctypes.sizeof(_CublasLtMatmulAlgo),
                )
                candidates.append(
                    _CachedGateLtPlan(
                        algo=algo,
                        workspace_size=int(r.workspaceSize),
                        algo_id=self._get_algo_i32(algo, _CUBLASLT_ALGO_CONFIG_ID),
                        tile_id=self._get_algo_i32(algo, _CUBLASLT_ALGO_CONFIG_TILE_ID),
                        splitk=self._get_algo_i32(
                            algo, _CUBLASLT_ALGO_CONFIG_SPLITK_NUM
                        ),
                        red=self._get_algo_i32(
                            algo, _CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME
                        ),
                        stages=self._get_algo_i32(
                            algo, _CUBLASLT_ALGO_CONFIG_STAGES_ID
                        ),
                    )
                )
            if not candidates:
                return None

            if not autotune:
                if 64 < m <= GATE_CUBLASLT_MAX_DECODE_M and n == 384:
                    for cand in candidates:
                        if cand.tile_id == 18 and cand.splitk == 12:
                            return cand
                return candidates[0]

            out_dtype = torch.float32 if out_is_fp32 else torch.bfloat16
            out_tmp = torch.empty((m, n), dtype=out_dtype, device=x.device)
            stream_ptr = torch.cuda.current_stream().cuda_stream
            best_plan: _CachedGateLtPlan | None = None
            best_us = float("inf")
            for cand in candidates[:24]:
                if (
                    self._exec(
                        op_desc,
                        a_desc,
                        b_desc,
                        c_desc,
                        cand.algo,
                        cand.workspace_size,
                        w.data_ptr(),
                        x.data_ptr(),
                        out_tmp.data_ptr(),
                        stream_ptr,
                    )
                    != 0
                ):
                    continue
                torch.cuda.synchronize()
                s_evs = [torch.cuda.Event(enable_timing=True) for _ in range(7)]
                e_evs = [torch.cuda.Event(enable_timing=True) for _ in range(7)]
                for j in range(7):
                    s_evs[j].record()
                    self._exec(
                        op_desc,
                        a_desc,
                        b_desc,
                        c_desc,
                        cand.algo,
                        cand.workspace_size,
                        w.data_ptr(),
                        x.data_ptr(),
                        out_tmp.data_ptr(),
                        stream_ptr,
                    )
                    e_evs[j].record()
                torch.cuda.synchronize()
                med_us = float(
                    statistics.median(
                        s.elapsed_time(e) * 1000.0 for s, e in zip(s_evs, e_evs)
                    )
                )
                if med_us < best_us:
                    best_us = med_us
                    best_plan = cand
            return best_plan or candidates[0]
        finally:
            lib.cublasLtMatmulPreferenceDestroy(pref)

    def matmul(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        *,
        out_is_fp32: bool = True,
        autotune: bool = False,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        m, k = int(x.shape[0]), int(x.shape[1])
        n = int(w.shape[0])
        key = (m, n, k, out_is_fp32)
        if key not in self._plans:
            if torch.cuda.is_current_stream_capturing():
                return None
            self._plans[key] = self._select_plan(
                x, w, out_is_fp32=out_is_fp32, autotune=autotune
            )
        plan = self._plans[key]
        if plan is None:
            return None
        op_desc, a_desc, b_desc, c_desc = self._get_descs(m, n, k, out_is_fp32)
        out_dtype = torch.float32 if out_is_fp32 else torch.bfloat16
        if out is None:
            out = torch.empty((m, n), dtype=out_dtype, device=x.device)
        rc = self._exec(
            op_desc,
            a_desc,
            b_desc,
            c_desc,
            plan.algo,
            plan.workspace_size,
            w.data_ptr(),
            x.data_ptr(),
            out.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )
        if rc != 0:
            return None
        return out


_cublaslt_gate_engines: dict[int, _CublasLtGateEngine | None] = {}


def _get_cublaslt_gate_engine(device_index: int) -> _CublasLtGateEngine | None:
    if device_index not in _cublaslt_gate_engines:
        try:
            _cublaslt_gate_engines[device_index] = _CublasLtGateEngine(device_index)
        except Exception as exc:
            logger.warning_once(
                "D18 cuBLASLt gate engine init failed (%s); falling back to torch.mm",
                exc,
            )
            _cublaslt_gate_engines[device_index] = None
    return _cublaslt_gate_engines[device_index]


def run_sm120_cublaslt_gate_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.float32,
    autotune: bool | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    if (
        x.ndim != 2
        or weight.ndim != 2
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or out_dtype not in (torch.float32, torch.bfloat16)
        or not x.is_cuda
        or not weight.is_cuda
        or not x.is_contiguous()
        or not weight.is_contiguous()
    ):
        return None
    eng = _get_cublaslt_gate_engine(x.device.index or 0)
    if eng is None:
        return None
    use_at = gate_autotune_enabled() if autotune is None else autotune
    return eng.matmul(
        x,
        weight,
        out_is_fp32=(out_dtype == torch.float32),
        autotune=use_at,
        out=out,
    )


# ---------------------------------------------------------------------------
# SM120 CuTe-DSL Persistent TMA Single-Launch Turnstile Split-K Pure-BF16 GEMM
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Sm120GateTileConfig:
    tile_m: int
    tile_n: int
    tile_k: int
    warp_m: int
    warp_n: int
    num_stages: int
    split_k: int = 1
    blocks_per_sm: int = 1
    evict_a_first: bool = False
    evict_b_first: bool = True
    unroll_k: bool = False
    autovec_epilogue: bool = True

    def __post_init__(self) -> None:
        if self.tile_k not in (32, 64):
            raise ValueError(f"tile_k must be 32 or 64, got {self.tile_k}")
        if self.tile_m % (self.warp_m * 16) != 0:
            raise ValueError(
                f"tile_m={self.tile_m} not divisible by warp_m*16={self.warp_m * 16}"
            )
        if self.tile_n % (self.warp_n * 16) != 0:
            raise ValueError(
                f"tile_n={self.tile_n} not divisible by warp_n*16={self.warp_n * 16}"
            )
        if self.num_stages < 2:
            raise ValueError(f"num_stages must be >= 2, got {self.num_stages}")
        if self.split_k < 1:
            raise ValueError(f"split_k must be >= 1, got {self.split_k}")
        acc_elems = (self.tile_m * self.tile_n) // (self.num_compute_warps * 32)
        if (self.tile_m * self.tile_n) % (self.num_compute_warps * 32 * 4) != 0:
            raise ValueError(
                f"acc_elems={acc_elems} per thread must be divisible by 4 for float4 partials"
            )
        if self.smem_bytes > 100 * 1024:
            raise ValueError(
                f"SMEM {self.smem_bytes} B exceeds SM120 100 KiB limit for {self.tag}"
            )

    @property
    def num_compute_warps(self) -> int:
        return self.warp_m * self.warp_n

    @property
    def num_compute_threads(self) -> int:
        return self.num_compute_warps * 32

    @property
    def producer_warp(self) -> int:
        return self.num_compute_warps

    @property
    def num_threads(self) -> int:
        return (self.num_compute_warps + 1) * 32

    @property
    def smem_bytes(self) -> int:
        # 1024 B alignment header (mbar + last flag) + sA + sB
        return 1024 + (self.tile_m + self.tile_n) * self.tile_k * 2 * self.num_stages

    @property
    def tag(self) -> str:
        ev = ""
        if self.evict_a_first:
            ev += "_eva"
        if not self.evict_b_first:
            ev += "_evb0"
        if self.blocks_per_sm > 1:
            ev += f"_b{self.blocks_per_sm}"
        if self.unroll_k:
            ev += "_uk"
        return (
            f"{self.tile_m}x{self.tile_n}x{self.tile_k}"
            f"_w{self.warp_m}x{self.warp_n}_s{self.num_stages}_sk{self.split_k}{ev}"
        )


# Curated SM120 pure-BF16 TMA Cooperative Split-K & Prefill configs (all balanced
# across SM120's 4 warp schedulers, 0/0 spills, exact <=1.0-wave Decode CTA counts).
#
# Target N=384, K=5120 SM120 silicon-verified winners (40L-CG WarmA+ColdW):
#   - M=49..64:   32x64x64_w2x2_s4_sk10_uk (120 CTAs -> 6.64 us vs LLBf16 9.54 / mm 6.90)
#   - M=65..96:   48x64x64_w1x4_s5_sk10_uk (120 CTAs -> 6.85 us vs mm 7.87)
#   - M=97..144:  48x64x64_w1x4_s5_sk8_uk  (144 CTAs -> 7.21 us vs mm 7.98)
#   - M=145..192: 64x64x64_w2x2_s4_sk8_uk  (144 CTAs -> 7.87 us vs mm 8.18)
#   - M=193..240: 80x64x64_w1x4_s4_sk10_uk (180 CTAs -> 8.59 us vs mm 10.69)
#   - M=241..288: 96x64x64_w2x2_s4_sk8_uk  (144 CTAs -> 9.44 us vs mm 11.54 / lt 9.99)
#   - M=289..320: 80x64x64_w1x4_s4_sk7_uk  (168 CTAs -> 10.33 us vs mm 11.92)
#   - M=321..384: 96x64x64_w2x2_s4_sk7_uk  (168 CTAs -> 11.20 us vs mm 11.87-12.05)
GATE_48x64x64_W1x4_S5_SK5 = Sm120GateTileConfig(48, 64, 64, 1, 4, 5, 5, 1, False, True)
GATE_48x64x32_W1x4_S6_SK5 = Sm120GateTileConfig(48, 64, 32, 1, 4, 6, 5, 1, False, True)
GATE_48x64x64_W1x4_S5_SK4 = Sm120GateTileConfig(48, 64, 64, 1, 4, 5, 4, 1, False, True)
GATE_48x64x64_W1x4_S5_SK6 = Sm120GateTileConfig(48, 64, 64, 1, 4, 5, 6, 1, False, True)
GATE_48x64x64_W1x4_S5_SK8 = Sm120GateTileConfig(
    48, 64, 64, 1, 4, 5, 8, 1, False, False, True
)
GATE_48x64x64_W1x4_S5_SK10 = Sm120GateTileConfig(
    48, 64, 64, 1, 4, 5, 10, 1, False, False, True
)
GATE_48x64x64_W1x4_S5_SK16 = Sm120GateTileConfig(
    48, 64, 64, 1, 4, 5, 16, 1, False, False, True
)
GATE_48x64x64_W1x4_S5_SK20 = Sm120GateTileConfig(
    48, 64, 64, 1, 4, 5, 20, 1, False, False, True
)
GATE_48x128x64_W1x4_S3_SK10 = Sm120GateTileConfig(
    48, 128, 64, 1, 4, 3, 10, 1, False, True
)
GATE_80x64x64_W1x4_S4_SK7 = Sm120GateTileConfig(
    80, 64, 64, 1, 4, 4, 7, 1, False, False, True
)
GATE_80x64x64_W1x4_S4_SK10 = Sm120GateTileConfig(
    80, 64, 64, 1, 4, 4, 10, 1, False, False, True
)
GATE_96x64x64_W2x2_S4_SK7 = Sm120GateTileConfig(
    96, 64, 64, 2, 2, 4, 7, 1, False, False, True
)
GATE_96x64x64_W2x2_S4_SK8 = Sm120GateTileConfig(
    96, 64, 64, 2, 2, 4, 8, 1, False, False, True
)
GATE_96x64x64_W2x2_S4_SK10 = Sm120GateTileConfig(
    96, 64, 64, 2, 2, 4, 10, 1, False, True
)
GATE_96x64x32_W2x2_S6_SK10 = Sm120GateTileConfig(
    96, 64, 32, 2, 2, 6, 10, 1, False, True
)
GATE_96x128x32_W2x4_S5_SK20 = Sm120GateTileConfig(
    96, 128, 32, 2, 4, 5, 20, 1, False, True
)
GATE_64x64x64_W2x2_S4_SK10 = Sm120GateTileConfig(
    64, 64, 64, 2, 2, 4, 10, 1, False, False, True
)
GATE_64x64x64_W2x2_S4_SK8 = Sm120GateTileConfig(
    64, 64, 64, 2, 2, 4, 8, 1, False, False, True
)
GATE_64x64x64_W2x2_S4_SK6 = Sm120GateTileConfig(64, 64, 64, 2, 2, 4, 6, 1, False, True)
GATE_64x64x64_W2x2_S4_SK5 = Sm120GateTileConfig(64, 64, 64, 2, 2, 4, 5, 1, False, True)
GATE_64x64x64_W2x2_S4_SK4 = Sm120GateTileConfig(64, 64, 64, 2, 2, 4, 4, 1, False, True)
GATE_64x64x64_W2x2_S4_SK2 = Sm120GateTileConfig(64, 64, 64, 2, 2, 4, 2, 1, False, True)
GATE_32x64x64_W2x2_S4_SK10 = Sm120GateTileConfig(
    32, 64, 64, 2, 2, 4, 10, 1, False, False, True
)
GATE_32x64x64_W2x2_S4_SK20 = Sm120GateTileConfig(
    32, 64, 64, 2, 2, 4, 20, 1, False, False, True
)
GATE_32x64x32_W2x2_S5_SK20 = Sm120GateTileConfig(
    32, 64, 32, 2, 2, 5, 20, 1, False, True
)
GATE_16x64x64_W1x4_S4_SK10 = Sm120GateTileConfig(
    16, 64, 64, 1, 4, 4, 10, 1, False, False, True
)
GATE_16x64x64_W1x4_S4_SK20 = Sm120GateTileConfig(
    16, 64, 64, 1, 4, 4, 20, 1, False, False, True
)
GATE_16x64x32_W1x4_S5_SK10 = Sm120GateTileConfig(
    16, 64, 32, 1, 4, 5, 10, 1, False, True
)
GATE_16x64x32_W1x4_S5_SK20 = Sm120GateTileConfig(
    16, 64, 32, 1, 4, 5, 20, 1, False, False, True
)
GATE_16x64x32_W1x4_S5_SK32 = Sm120GateTileConfig(
    16, 64, 32, 1, 4, 5, 32, 1, False, True
)
GATE_16x64x32_W1x4_S5_SK40 = Sm120GateTileConfig(
    16, 64, 32, 1, 4, 5, 40, 1, False, True
)
# D23 EP24 decode high-M atomic-FP32 winners (true 1-wave serialized cold-L2,
# 120-180 CTAs on 188 SMs; tile_n=128 halves A loads while keeping full SM occupancy):
#   E=384, K=5120: M=192 -> 7.68us (vs mm 8.15), M=256 -> 8.86us (vs 11.03),
#                  M=288 -> 9.59us (vs 11.44), M=384 -> 10.76us (vs 11.85),
#                  M=448 -> 11.74us (vs 12.90), M=512 -> 12.10us (vs 14.87),
#                  M=704 -> 14.60us (vs 15.81), M=768 -> 15.60us (vs 16.54).
GATE_64x128x64_W2x4_S3_SK10 = Sm120GateTileConfig(
    64, 128, 64, 2, 4, 3, 10, 1, False, True, True
)
GATE_64x128x64_W2x4_S3_SK8 = Sm120GateTileConfig(
    64, 128, 64, 2, 4, 3, 8, 1, False, True, True
)
GATE_64x128x64_W2x4_S3_SK5 = Sm120GateTileConfig(
    64, 128, 64, 2, 4, 3, 5, 1, False, True, True
)
GATE_64x128x64_W2x4_S3_SK4 = Sm120GateTileConfig(
    64, 128, 64, 2, 4, 3, 4, 1, False, True, True
)
GATE_64x128x64_W2x4_S3_SK2 = Sm120GateTileConfig(
    64, 128, 64, 2, 4, 3, 2, 1, False, True, True
)
GATE_96x128x32_W2x4_S5_SK4 = Sm120GateTileConfig(
    96, 128, 32, 2, 4, 5, 4, 1, False, True, True
)

# Prefill (M > 768): Persistent TMA with split_k=1, m_outer L2 swizzle (all n_tiles
# share each A row-tile concurrently -> 122 MB DRAM instead of 307 MB!) and
# evict_a_first=True so streaming A never evicts the 3.93 MiB weight B out of L2.
#   - M=4096  N=384: 96x128x32_w2x4_s6  -> 60.54 us warm (-7.37 us vs mm)
#   - M=8192  N=384: 96x192x32_w2x4_s5  -> 122.9 us cold / 98.6 us warm (-20.5 / -14.1 us)
#   - M=11151 N=384: 128x192x32_w2x4_s4 -> 152.6 us cold / 123.8 us warm (-31.7 / -11.9 us)
#   - M=16384 N=384: 96x128x32_w2x4_s6  -> 231.4 us cold / 205.5 us warm (-53.3 / -40.8 us)
GATE_PREFILL_96x128x32_W2x4_S6 = Sm120GateTileConfig(
    96, 128, 32, 2, 4, 6, 1, 1, True, False
)
GATE_PREFILL_96x192x32_W2x4_S5 = Sm120GateTileConfig(
    96, 192, 32, 2, 4, 5, 1, 1, True, False
)
GATE_PREFILL_128x192x32_W2x4_S4 = Sm120GateTileConfig(
    128, 192, 32, 2, 4, 4, 1, 1, True, False
)
GATE_PREFILL_128x128x32_W4x4_S5 = Sm120GateTileConfig(
    128, 128, 32, 4, 4, 5, 1, 1, True, False
)
GATE_PREFILL_64x128x64_W2x4_S4 = Sm120GateTileConfig(
    64, 128, 64, 2, 4, 4, 1, 1, True, False
)
GATE_PREFILL_64x64x64_W2x2_S4 = Sm120GateTileConfig(
    64, 64, 64, 2, 2, 4, 1, 1, True, False
)

_CFG_SPEC_RE = re.compile(
    r"^(?P<tm>\d+)x(?P<tn>\d+)x(?P<tk>\d+)"
    r"_w(?P<wm>\d+)x(?P<wn>\d+)"
    r"_s(?P<st>\d+)"
    r"(?:_sk(?P<sk>\d+))?"
    r"(?P<flags>(?:_[a-z0-9]+)*)$"
)


def parse_sm120_gate_config(spec: str) -> Sm120GateTileConfig:
    """Parse a tile override string like `96x64x64_w2x2_s4_sk10[_evb0][_eva][_b2][_uk]`."""
    m = _CFG_SPEC_RE.match(spec.strip().lower())
    if m is None:
        raise ValueError(f"Invalid D18 gate config spec: {spec!r}")
    flags = [f for f in m.group("flags").split("_") if f]
    ev_a = "eva" in flags
    ev_b = "evb0" not in flags
    uk = "uk" in flags
    bps = 1
    for f in flags:
        if f.startswith("b") and f[1:].isdigit():
            bps = int(f[1:])
    return Sm120GateTileConfig(
        tile_m=int(m.group("tm")),
        tile_n=int(m.group("tn")),
        tile_k=int(m.group("tk")),
        warp_m=int(m.group("wm")),
        warp_n=int(m.group("wn")),
        num_stages=int(m.group("st")),
        split_k=int(m.group("sk") or 1),
        blocks_per_sm=bps,
        evict_a_first=ev_a,
        evict_b_first=ev_b,
        unroll_k=uk,
    )


def _clamp_split_k_for_k(cfg: Sm120GateTileConfig, k: int) -> Sm120GateTileConfig:
    k_tiles = k // cfg.tile_k
    if k_tiles >= cfg.split_k:
        return cfg
    # Pick largest divisor of k_tiles <= k_tiles // 2 (or 1).
    sk = max(1, min(cfg.split_k, max(1, k_tiles // 2)))
    return Sm120GateTileConfig(
        tile_m=cfg.tile_m,
        tile_n=cfg.tile_n,
        tile_k=cfg.tile_k,
        warp_m=cfg.warp_m,
        warp_n=cfg.warp_n,
        num_stages=cfg.num_stages,
        split_k=sk,
        blocks_per_sm=cfg.blocks_per_sm,
        evict_a_first=cfg.evict_a_first,
        evict_b_first=cfg.evict_b_first,
        unroll_k=cfg.unroll_k,
        autovec_epilogue=cfg.autovec_epilogue,
    )


def select_sm120_gate_config(
    m: int, n: int, k: int, *, atomic_mode: bool = False
) -> Sm120GateTileConfig:
    """Pick the zero-pad, 1-wave SM120 TMA Turnstile Split-K tile for `(M, N, K)`."""
    override = envs.VLLM_SM120_GATE_GEMM_CONFIG.strip()
    if override:
        return _clamp_split_k_for_k(parse_sm120_gate_config(override), k)
    # D22 deadlock-free atomic-FP32 split-K winners on SM120 Target N=384, K=5120
    # (exact k_tiles=80 / sk=10 = 8 K-tiles/CTA, zero M-padding, <=180 CTAs):
    #   M=49..96  -> 32x64x64_w2x2_s4_sk10_uk (120-180 CTAs, 6.13-6.46 us vs 8.08-8.93 us)
    #   M=97..128 -> 64x64x64_w2x2_s4_sk10_uk (120 CTAs, 6.89 us vs 8.98 us)
    #   M=129..160-> 80x64x64_w1x4_s4_sk10_uk (120 CTAs, 7.63 us vs 8.97 us)
    #   M=161..192-> 64x64x64_w2x2_s4_sk10_uk (180 CTAs)
    if atomic_mode and n == 384 and k == 5120 and 1 <= m <= 192:
        if m <= 16:
            return GATE_16x64x64_W1x4_S4_SK20
        if m <= 96:
            return GATE_32x64x64_W2x2_S4_SK10
        if m <= 128:
            return GATE_64x64x64_W2x2_S4_SK10
        if m <= 160:
            return GATE_80x64x64_W1x4_S4_SK10
        return GATE_64x64x64_W2x2_S4_SK10
    if (
        atomic_mode
        and 256 <= n <= 512
        and n % 128 == 0
        and k >= 2048
        and 161 <= m <= 768
    ):
        if m <= 192:
            return _clamp_split_k_for_k(GATE_64x64x64_W2x2_S4_SK10, k)
        if m <= 256:
            return _clamp_split_k_for_k(GATE_64x128x64_W2x4_S3_SK10, k)
        if m <= 448 and n <= 384:
            return _clamp_split_k_for_k(GATE_64x128x64_W2x4_S3_SK8, k)
        return _clamp_split_k_for_k(GATE_64x128x64_W2x4_S3_SK5, k)

    # Draft DSpark (`N=128`) and narrow aux projections (`N <= 128`)
    if n <= 128:
        if m <= 32:
            cfg = GATE_16x64x32_W1x4_S5_SK20
        elif m <= 48:
            cfg = GATE_16x64x64_W1x4_S4_SK20
        elif m <= 128:
            # M=64 -> 4.65 us, M=96 -> 4.80 us (120 CTAs, 0% pad)
            cfg = GATE_32x64x64_W2x2_S4_SK20
        elif m <= 160:
            # M=144 -> 5.26 us (96 CTAs, 0% pad)
            cfg = GATE_48x64x64_W1x4_S5_SK16
        elif m <= 192:
            cfg = GATE_32x64x64_W2x2_S4_SK10
        elif m <= 336:
            # M=240 -> 5.90 us, M=288 -> 5.98 us (-1.23 us vs mm!), M=336 -> 6.34 us
            cfg = GATE_48x64x64_W1x4_S5_SK10
        elif m <= 384:
            # M=384 -> 6.65 us (120 CTAs, 0% pad)
            cfg = GATE_64x64x64_W2x2_S4_SK10
        elif m <= 768:
            cfg = GATE_64x64x64_W2x2_S4_SK4
        elif m <= 1536:
            cfg = GATE_64x64x64_W2x2_S4_SK2
        else:
            cfg = (
                GATE_PREFILL_64x128x64_W2x4_S4
                if n % 128 == 0
                else GATE_PREFILL_64x64x64_W2x2_S4
            )
        return _clamp_split_k_for_k(cfg, k)

    # Target `ffn.gate` (`N=384`, `n_tiles=6` for `tile_n=64`) and `128 < N <= 512`
    if n <= 512:
        if m <= 16:
            cfg = GATE_16x64x32_W1x4_S5_SK20
        elif m <= 32:
            cfg = GATE_32x64x64_W2x2_S4_SK10
        elif m <= 48:
            cfg = GATE_48x64x64_W1x4_S5_SK10
        elif m <= 64:
            # 2x6x10 = 120 CTAs -> 6.64 us/L (vs LLBf16 9.54 us / mm 6.90 us)
            cfg = GATE_32x64x64_W2x2_S4_SK10
        elif m <= 96:
            # 2x6x10 = 120 CTAs -> 6.85 us/L (vs mm 7.87 us)
            cfg = GATE_48x64x64_W1x4_S5_SK10
        elif m <= 144:
            # 3x6x8 = 144 CTAs -> 7.21 us/L (vs mm 7.98 us)
            cfg = GATE_48x64x64_W1x4_S5_SK8
        elif m <= 192:
            # 3x6x8 = 144 CTAs -> 7.87 us/L (vs mm 8.18 us)
            cfg = GATE_64x64x64_W2x2_S4_SK8
        elif m <= 240:
            # 3x6x10 = 180 CTAs -> 8.59 us/L (vs mm 10.69 us, lt 9.05 us!)
            cfg = GATE_80x64x64_W1x4_S4_SK10
        elif m <= 288:
            # Track 1A Decode sweet spot (M=270, 288): 3x6x8 = 144 CTAs, 0% pad,
            # K/SK=640 exact (10 k_tiles) -> 9.44 us/L (vs mm 11.54 us, lt 9.99 us!)
            cfg = GATE_96x64x64_W2x2_S4_SK8
        elif m <= 320:
            # M=312: 4x6x7 = 168 CTAs -> 10.33 us/L (vs mm 11.92 us!)
            cfg = GATE_80x64x64_W1x4_S4_SK7
        elif m <= 384:
            # M=336, 384: 4x6x7 = 168 CTAs -> 11.20 us/L (vs mm 11.87-12.05 us!)
            cfg = GATE_96x64x64_W2x2_S4_SK7
        elif m <= 768:
            cfg = GATE_64x64x64_W2x2_S4_SK2
        else:
            # Prefill (M>768): persistent TMA, split_k=1, m_outer L2 swizzle + evict_a_first
            if n % 192 == 0:
                if m <= 5120:
                    cfg = GATE_PREFILL_96x128x32_W2x4_S6
                elif m <= 9216:
                    cfg = GATE_PREFILL_96x192x32_W2x4_S5
                elif m <= 12288:
                    cfg = GATE_PREFILL_128x192x32_W2x4_S4
                else:
                    cfg = GATE_PREFILL_96x128x32_W2x4_S6
            elif n % 128 == 0:
                cfg = GATE_PREFILL_96x128x32_W2x4_S6
            else:
                cfg = GATE_PREFILL_64x64x64_W2x2_S4
        return _clamp_split_k_for_k(cfg, k)

    # Wide small-N (512 < N <= 1024)
    if m <= 64:
        cfg = GATE_32x64x64_W2x2_S4_SK10
    elif m <= 288:
        cfg = GATE_48x64x64_W1x4_S5_SK4
    elif m <= 512:
        cfg = GATE_64x64x64_W2x2_S4_SK2
    else:
        cfg = GATE_PREFILL_128x128x32_W4x4_S5
    return _clamp_split_k_for_k(cfg, k)


def _build_sm120_gate_kernel_cls():
    """Lazily define `Sm120Bf16GateKernel` so CPU-only imports stay fast."""
    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils.hopper_helpers as sm90_utils_basic
    from cuda.bindings.driver import CUstream
    from cutlass import Float32, Int32, Int64, Uint32, const_expr
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.nvgpu import cpasync, warp, warpgroup
    from cutlass.cutlass_dsl import T, dsl_user_op
    from cutlass.tensor_utils import LayoutEnum

    @dsl_user_op
    def _store_partials_v4(
        addr: Int64,
        v0: Float32,
        v1: Float32,
        v2: Float32,
        v3: Float32,
        *,
        loc=None,
        ip=None,
    ) -> None:
        llvm.inline_asm(
            None,
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Float32(v0).ir_value(loc=loc, ip=ip),
                Float32(v1).ir_value(loc=loc, ip=ip),
                Float32(v2).ir_value(loc=loc, ip=ip),
                Float32(v3).ir_value(loc=loc, ip=ip),
            ],
            "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
            "l,f,f,f,f",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _load_partials_v4(
        addr: Int64, *, loc=None, ip=None
    ) -> tuple[Float32, Float32, Float32, Float32]:
        loaded = llvm.inline_asm(
            llvm.StructType.get_literal([T.f32()] * 4),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];",
            "=f,=f,=f,=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return (
            Float32(llvm.extractvalue(T.f32(), loaded, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(T.f32(), loaded, [1], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(T.f32(), loaded, [2], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(T.f32(), loaded, [3], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _store_bf16x4(
        addr: Int64,
        v0: Float32,
        v1: Float32,
        v2: Float32,
        v3: Float32,
        *,
        loc=None,
        ip=None,
    ) -> None:
        llvm.inline_asm(
            None,
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Float32(v0).ir_value(loc=loc, ip=ip),
                Float32(v1).ir_value(loc=loc, ip=ip),
                Float32(v2).ir_value(loc=loc, ip=ip),
                Float32(v3).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .b32 b0, b1; cvt.rn.bf16x2.f32 b0, $2, $1; cvt.rn.bf16x2.f32 b1, $4, $3; st.global.v2.u32 [$0], {b0, b1}; }",
            "l,f,f,f,f",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _load_acquire_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            llvm.inline_asm(
                T.i32(),
                [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.acquire.gpu.global.u32 $0, [$1];",
                "=r,l",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _atomic_ticket_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            llvm.inline_asm(
                T.i32(),
                [
                    Int64(addr).ir_value(loc=loc, ip=ip),
                    Uint32(1).ir_value(loc=loc, ip=ip),
                ],
                "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
                "=r,l,r",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _store_u32(addr: Int64, value: Uint32, *, loc=None, ip=None) -> None:
        llvm.inline_asm(
            None,
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Uint32(value).ir_value(loc=loc, ip=ip),
            ],
            "st.global.u32 [$0], $1;",
            "l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _red_add_f32(addr: Int64, value: Float32, *, loc=None, ip=None) -> None:
        llvm.inline_asm(
            None,
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Float32(value).ir_value(loc=loc, ip=ip),
            ],
            "red.relaxed.gpu.global.add.f32 [$0], $1;",
            "l,f",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _store_zero_v4(addr: Int64, *, loc=None, ip=None) -> None:
        llvm.inline_asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "st.global.v4.u32 [$0], {0, 0, 0, 0};",
            "l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _atomic_cas_u32(
        addr: Int64, cmp_val: Uint32, new_val: Uint32, *, loc=None, ip=None
    ) -> Uint32:
        return Uint32(
            llvm.inline_asm(
                T.i32(),
                [
                    Int64(addr).ir_value(loc=loc, ip=ip),
                    Uint32(cmp_val).ir_value(loc=loc, ip=ip),
                    Uint32(new_val).ir_value(loc=loc, ip=ip),
                ],
                "atom.acq_rel.gpu.global.cas.b32 $0, [$1], $2, $3;",
                "=r,l,r,r",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _store_release_u32(addr: Int64, value: Uint32, *, loc=None, ip=None) -> None:
        llvm.inline_asm(
            None,
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Uint32(value).ir_value(loc=loc, ip=ip),
            ],
            "st.release.gpu.global.u32 [$0], $1;",
            "l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    # Python 3.14 `inspect.signature` fix (`from __future__ import annotations`):
    # expose lazy CuTe-DSL imports & PTX ops in module globals before compile().
    globals().update(
        {
            "cutlass": cutlass,
            "cute": cute,
            "pipeline": pipeline,
            "sm90_utils_basic": sm90_utils_basic,
            "CUstream": CUstream,
            "Float32": Float32,
            "Int32": Int32,
            "Int64": Int64,
            "Uint32": Uint32,
            "const_expr": const_expr,
            "cpasync": cpasync,
            "warp": warp,
            "warpgroup": warpgroup,
            "LayoutEnum": LayoutEnum,
            "llvm": llvm,
            "T": T,
            "dsl_user_op": dsl_user_op,
            "_store_partials_v4": _store_partials_v4,
            "_store_bf16x4": _store_bf16x4,
            "_load_partials_v4": _load_partials_v4,
            "_load_acquire_u32": _load_acquire_u32,
            "_atomic_ticket_u32": _atomic_ticket_u32,
            "_store_u32": _store_u32,
            "_red_add_f32": _red_add_f32,
            "_store_zero_v4": _store_zero_v4,
            "_atomic_cas_u32": _atomic_cas_u32,
            "_store_release_u32": _store_release_u32,
        }
    )

    def _assume_tma_aligned(tensor):
        row_stride = tensor.stride[0]
        if not isinstance(row_stride, int):
            row_stride = cute.assume(row_stride, divby=8)
        return cute.make_tensor(
            tensor.iterator, cute.make_layout(tensor.shape, stride=(row_stride, 1))
        )

    class Sm120Bf16GateKernel:
        """SM120 Persistent TMA + Cooperative / Turnstile Split-K BF16 GEMM.

        Computes `out[M, N] = x[M, K] @ weight[N, K]^T` directly on `[N, K]`
        row-major weights (0 extra weight VRAM, FP32 accumulation, FP32 or BF16
        output):
          - Single-wave Decode (`split_k > 1`, `use_coop=True`, `total_work <= SMs`):
            All `SK` CTAs of each output tile write row-major partials into L2-hot
            scratch, sync on 128B-padded per-tile arrival/done counters (two-phase
            self-reset, 0 memset launches, 100% CG-safe), then ALL `SK` CTAs
            cooperatively reduce `1/SK` of the tile in strict `0..SK-1` order
            (bit-exact deterministic, 100% SM utilization) and store coalesced
            `float4` / `bf16x4` directly to `output`.
          - Multi-wave fallback (`split_k > 1`, `use_coop=False`): non-blocking
            last-CTA turnstile (zero spin-wait, deadlock-free for any grid size).
          - Prefill (`split_k == 1`): `m_outer` L2-swizzled persistent TMA (all
            `n_tiles` share each `A` row-tile concurrently in L2) with direct output.
        """

        buffer_align_bytes = 1024

        def __init__(
            self,
            n: int,
            k: int,
            out_is_fp32: bool,
            cfg: Sm120GateTileConfig,
            use_coop: bool = False,
            use_atomic_fp32: bool = False,
            atomic_zero_elim_mode: str = "off",
        ) -> None:
            self.n = int(n)
            self.k = int(k)
            self.out_is_fp32 = bool(out_is_fp32)
            self.cfg = cfg
            self.use_atomic_fp32 = bool(
                use_atomic_fp32 and out_is_fp32 and cfg.split_k > 1
            )
            if atomic_zero_elim_mode not in ("off", "prologue", "k0_lean"):
                raise ValueError(
                    f"Unsupported atomic_zero_elim_mode: {atomic_zero_elim_mode!r}"
                )
            self.atomic_zero_elim_mode = (
                atomic_zero_elim_mode if self.use_atomic_fp32 else "off"
            )
            self.atomic_zero_elim = self.atomic_zero_elim_mode != "off"
            if self.atomic_zero_elim and (self.n % 4) != 0:
                raise ValueError(
                    f"atomic_zero_elim requires N % 4 == 0, got N={self.n}"
                )
            self.use_coop = bool(
                use_coop and cfg.split_k > 1 and not self.use_atomic_fp32
            )
            self.tile_m = cfg.tile_m
            self.tile_n = cfg.tile_n
            self.tile_k = cfg.tile_k
            self.warp_m = cfg.warp_m
            self.warp_n = cfg.warp_n
            self.num_compute_warps = cfg.num_compute_warps
            self.num_compute_threads = cfg.num_compute_threads
            self.producer_warp = cfg.producer_warp
            self.num_threads = cfg.num_threads
            self.num_stages = cfg.num_stages
            self.split_k = cfg.split_k
            self.blocks_per_sm = cfg.blocks_per_sm
            self.evict_a_first = cfg.evict_a_first
            self.evict_b_first = cfg.evict_b_first
            self.unroll_k = cfg.unroll_k
            self.autovec_epilogue = cfg.autovec_epilogue
            if self.k % self.tile_k != 0:
                raise ValueError(
                    f"K={self.k} must be divisible by tile_k={self.tile_k}"
                )
            self.k_tiles = self.k // self.tile_k
            if self.k_tiles < self.split_k:
                raise ValueError(
                    f"k_tiles={self.k_tiles} must be >= split_k={self.split_k}"
                )
            self.n_tiles = (self.n + self.tile_n - 1) // self.tile_n
            self.split_stride_bytes = self.tile_m * self.tile_n * 4
            self.tile_stride_bytes = self.split_k * self.split_stride_bytes
            self.chunk_stride_bytes = self.num_compute_threads * 16

        def _get_tiled_mma(self) -> cute.TiledMma:
            return cute.make_tiled_mma(
                warp.MmaF16BF16Op(cutlass.BFloat16, Float32, (16, 8, 16)),
                (self.warp_m, self.warp_n, 1),
                permutation_mnk=(self.warp_m * 16, self.warp_n * 16, 16),
            )

        def _get_smem_layouts(self):
            layout_atom = warpgroup.make_smem_layout_atom(
                sm90_utils_basic.get_smem_layout_atom(
                    LayoutEnum.ROW_MAJOR,
                    cutlass.BFloat16,
                    self.tile_k,
                ),
                cutlass.BFloat16,
            )
            sA_layout = cute.tile_to_shape(
                layout_atom,
                (self.tile_m, self.tile_k, self.num_stages),
                order=(0, 1, 2),
            )
            sB_layout = cute.tile_to_shape(
                layout_atom,
                (self.tile_n, self.tile_k, self.num_stages),
                order=(0, 1, 2),
            )
            return sA_layout, sB_layout

        def _get_shared_storage_cls(self, sA_layout, sB_layout):
            class SharedStorage:
                pass

            SharedStorage.__annotations__ = {
                "mbar_ptr": cute.struct.MemRange[
                    cutlass.Int64,
                    self.num_stages * 2,
                ],
                "last": cute.struct.MemRange[cutlass.Int32, 1],
                "sA": cute.struct.Align[
                    cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sA_layout)],
                    self.buffer_align_bytes,
                ],
                "sB": cute.struct.Align[
                    cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sB_layout)],
                    self.buffer_align_bytes,
                ],
            }
            return cute.struct(SharedStorage)

        @cute.jit
        def _zero_output_tile_v4(
            self, out_ptr, m_tile, n_tile, num_tokens, tidx
        ):
            """Coalesced 128-bit zeroing of FP32 `out[m_tile, n_tile]` tile."""
            n_v4 = self.tile_n // 4
            total_v4 = self.tile_m * n_v4
            iters_v4 = total_v4 // self.num_compute_threads
            full_m = (m_tile + Int32(1)) * Int32(self.tile_m) <= num_tokens
            full_n = (n_tile + Int32(1)) * Int32(self.tile_n) <= Int32(self.n)
            if full_m and full_n:
                for iv in cutlass.range_constexpr(iters_v4):
                    v_idx = tidx + Int32(iv * self.num_compute_threads)
                    lm = v_idx // Int32(n_v4)
                    ln4 = v_idx - lm * Int32(n_v4)
                    gm_row = m_tile * Int32(self.tile_m) + lm
                    gn_col = n_tile * Int32(self.tile_n) + ln4 * Int32(4)
                    addr = out_ptr + (
                        Int64(gm_row) * Int64(self.n) + Int64(gn_col)
                    ) * Int64(4)
                    _store_zero_v4(addr)
            else:
                for iv in cutlass.range_constexpr(iters_v4):
                    v_idx = tidx + Int32(iv * self.num_compute_threads)
                    lm = v_idx // Int32(n_v4)
                    ln4 = v_idx - lm * Int32(n_v4)
                    gm_row = m_tile * Int32(self.tile_m) + lm
                    gn_col = n_tile * Int32(self.tile_n) + ln4 * Int32(4)
                    if gm_row < num_tokens and gn_col < Int32(self.n):
                        addr = out_ptr + (
                            Int64(gm_row) * Int64(self.n) + Int64(gn_col)
                        ) * Int64(4)
                        _store_zero_v4(addr)

        @cute.jit
        def _atomic_add_output_f32(
            self, acc, out_ptr, coordinates, m_tile, n_tile, num_tokens
        ):
            full_m = (m_tile + Int32(1)) * Int32(self.tile_m) <= num_tokens
            full_n = (n_tile + Int32(1)) * Int32(self.tile_n) <= Int32(self.n)
            if full_m and full_n:
                for index in cutlass.range_constexpr(cute.size(acc)):
                    coord = coordinates[index]
                    token = m_tile * Int32(self.tile_m) + coord[0]
                    column = n_tile * Int32(self.tile_n) + coord[1]
                    addr = out_ptr + (
                        Int64(token) * Int64(self.n) + Int64(column)
                    ) * Int64(4)
                    _red_add_f32(addr, acc[index])
            else:
                for index in cutlass.range_constexpr(cute.size(acc)):
                    coord = coordinates[index]
                    token = m_tile * Int32(self.tile_m) + coord[0]
                    column = n_tile * Int32(self.tile_n) + coord[1]
                    if token < num_tokens and column < Int32(self.n):
                        addr = out_ptr + (
                            Int64(token) * Int64(self.n) + Int64(column)
                        ) * Int64(4)
                        _red_add_f32(addr, acc[index])

        @cute.jit
        def _write_output(
            self, acc, output, thr_mma, coordinates, m_tile, n_tile, num_tokens
        ):
            full_m = (m_tile + Int32(1)) * Int32(self.tile_m) <= num_tokens
            full_n = (n_tile + Int32(1)) * Int32(self.tile_n) <= Int32(self.n)
            if const_expr(self.autovec_epilogue):
                if full_m and full_n:
                    gC = cute.local_tile(
                        output,
                        (self.tile_m, self.tile_n),
                        (m_tile, n_tile),
                    )
                    tCgC = thr_mma.partition_C(gC)
                    if const_expr(self.out_is_fp32):
                        cute.autovec_copy(acc, tCgC)
                    else:
                        rC = cute.make_rmem_tensor_like(acc, cutlass.BFloat16)
                        rC.store(acc.load().to(cutlass.BFloat16))
                        cute.autovec_copy(rC, tCgC)
                else:
                    for index in cutlass.range_constexpr(cute.size(acc)):
                        coord = coordinates[index]
                        token = m_tile * Int32(self.tile_m) + coord[0]
                        column = n_tile * Int32(self.tile_n) + coord[1]
                        if token < num_tokens and column < Int32(self.n):
                            if const_expr(self.out_is_fp32):
                                output[Int64(token), Int64(column)] = acc[index]
                            else:
                                output[Int64(token), Int64(column)] = acc[index].to(
                                    cutlass.BFloat16
                                )
            else:
                for index in cutlass.range_constexpr(cute.size(acc)):
                    coord = coordinates[index]
                    token = m_tile * Int32(self.tile_m) + coord[0]
                    column = n_tile * Int32(self.tile_n) + coord[1]
                    if token < num_tokens and column < Int32(self.n):
                        if const_expr(self.out_is_fp32):
                            output[Int64(token), Int64(column)] = acc[index]
                        else:
                            output[Int64(token), Int64(column)] = acc[index].to(
                                cutlass.BFloat16
                            )

        @cute.jit
        def __call__(
            self,
            source: cute.Tensor,
            weight: cute.Tensor,
            output: cute.Tensor,
            partials_t: cute.Tensor,
            partials_ptr: Int64,
            out_ptr: Int64,
            counters_ptr: Int64,
            num_tokens: Int32,
            grid_m: Int32,
            num_ctas: Int32,
            stream: CUstream,
        ):
            if const_expr(source.element_type != cutlass.BFloat16):
                raise TypeError("source must be BFloat16")
            if const_expr(weight.element_type != cutlass.BFloat16):
                raise TypeError("weight must be BFloat16")
            if const_expr(self.out_is_fp32):
                if const_expr(output.element_type != cutlass.Float32):
                    raise TypeError("output must be Float32")
            else:
                if const_expr(output.element_type != cutlass.BFloat16):
                    raise TypeError("output must be BFloat16")

            sA_layout, sB_layout = self._get_smem_layouts()
            tiled_mma = self._get_tiled_mma()
            SharedStorage = self._get_shared_storage_cls(sA_layout, sB_layout)
            sA_tma_layout = cute.slice_(sA_layout, (None, None, 0))
            sB_tma_layout = cute.slice_(sB_layout, (None, None, 0))
            src_tma = _assume_tma_aligned(source)
            wgt_tma = _assume_tma_aligned(weight)
            tma_atom_A, tma_tensor_A = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                src_tma,
                sA_tma_layout,
                (self.tile_m, self.tile_k),
                num_multicast=1,
            )
            tma_atom_B, tma_tensor_B = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                wgt_tma,
                sB_tma_layout,
                (self.tile_n, self.tile_k),
                num_multicast=1,
            )
            self.kernel(
                tma_tensor_A,
                tma_tensor_B,
                output,
                partials_t,
                partials_ptr,
                out_ptr,
                counters_ptr,
                tma_atom_A,
                tma_atom_B,
                sA_layout,
                sB_layout,
                tiled_mma,
                SharedStorage,
                num_tokens,
                grid_m,
                num_ctas,
            ).launch(
                grid=(num_ctas, 1, 1),
                block=[self.num_threads, 1, 1],
                stream=stream,
                min_blocks_per_mp=self.blocks_per_sm,
                use_pdl=self.use_atomic_fp32,
            )

        @cute.kernel
        def kernel(
            self,
            source: cute.Tensor,
            weight: cute.Tensor,
            output: cute.Tensor,
            partials_t: cute.Tensor,
            partials_ptr: Int64,
            out_ptr: Int64,
            counters_ptr: Int64,
            tma_atom_A: cute.CopyAtom,
            tma_atom_B: cute.CopyAtom,
            sA_layout: cute.ComposedLayout,
            sB_layout: cute.ComposedLayout,
            tiled_mma: cute.TiledMma,
            SharedStorage: cutlass.Constexpr,
            num_tokens: Int32,
            grid_m: Int32,
            num_ctas: Int32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            cta_id, _, _ = cute.arch.block_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            total_tiles = grid_m * Int32(self.n_tiles)
            total_work = total_tiles * Int32(self.split_k)

            if warp_idx == 0:
                cpasync.prefetch_descriptor(tma_atom_A)
                cpasync.prefetch_descriptor(tma_atom_B)

            smem = cutlass.memory.SmemAllocator()
            storage = smem.allocate(SharedStorage)
            sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
            sB = storage.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
            last_flag = storage.last.get_tensor(cute.make_layout(1))

            tma_copy_bytes = (
                (self.tile_m + self.tile_n) * self.tile_k * cutlass.BFloat16.width // 8
            )
            load_pipeline = pipeline.PipelineTmaAsync.create(
                num_stages=self.num_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread,
                    self.num_compute_warps,
                ),
                tx_count=tma_copy_bytes,
                barrier_storage=storage.mbar_ptr.data_ptr(),
                cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            )
            cute.arch.sync_threads()

            gA = cute.local_tile(source, (self.tile_m, self.tile_k), (None, None))
            gB = cute.local_tile(weight, (self.tile_n, self.tile_k), (None, None))
            cta_layout = cute.make_layout(1)
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_A,
                0,
                cta_layout,
                cute.group_modes(sA, 0, 2),
                cute.group_modes(gA, 0, 2),
            )
            tBsB, tBgB = cpasync.tma_partition(
                tma_atom_B,
                0,
                cta_layout,
                cute.group_modes(sB, 0, 2),
                cute.group_modes(gB, 0, 2),
            )
            if const_expr(self.atomic_zero_elim):
                # Without a separate `_zero_k` barrier, wait once for the
                # predecessor grid (e.g. mHC PostCollapseV2 writing `x` or
                # reading a recycled `out` buffer, or a prior gate GEMM
                # resetting `counters_ptr`) before TMA loads or prologue zero.
                cute.arch.griddepcontrol_wait()

            if warp_idx < Int32(self.num_compute_warps):
                consumer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer,
                    self.num_stages,
                )
                thr_mma = tiled_mma.get_slice(tidx)
                tCsA = thr_mma.partition_A(sA)
                tCsB = thr_mma.partition_B(sB)
                tCrA = thr_mma.make_fragment_A(tCsA[None, None, None, 0])
                tCrB = thr_mma.make_fragment_B(tCsB[None, None, None, 0])
                acc_shape = thr_mma.partition_shape_C((self.tile_m, self.tile_n))
                acc = cute.make_rmem_tensor(acc_shape, Float32)
                smem_copy_atom = cute.make_copy_atom(
                    warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4),
                    cutlass.BFloat16,
                )
                smem_thr_copy_A = cute.make_tiled_copy_A(
                    smem_copy_atom, tiled_mma
                ).get_slice(tidx)
                smem_thr_copy_B = cute.make_tiled_copy_B(
                    smem_copy_atom, tiled_mma
                ).get_slice(tidx)
                tSsA = smem_thr_copy_A.partition_S(sA)
                tSsB = smem_thr_copy_B.partition_S(sB)
                tSrA = smem_thr_copy_A.retile(tCrA)
                tSrB = smem_thr_copy_B.retile(tCrB)
                coordinates = thr_mma.partition_C(
                    cute.make_identity_tensor((self.tile_m, self.tile_n))
                )
                k_blocks = cute.size(tCrA.shape[2])
                num_chunks = cute.size(acc) // 4

                work_idx = cta_id
                while work_idx < total_work:
                    if const_expr(self.split_k == 1):
                        # Prefill m_outer L2 swizzle: all n_tiles share the same
                        # A row-tile concurrently in L2 (cuts DRAM reads 2.5x!).
                        tile_idx = work_idx
                        split_idx = Int32(0)
                        m_tile = tile_idx // Int32(self.n_tiles)
                        n_tile = tile_idx - m_tile * Int32(self.n_tiles)
                    else:
                        # Split-outer, M-inner, N-middle L2 swizzle: CTAs sharing
                        # a K-slice stream the same A/B K-block in lockstep.
                        split_idx = work_idx // total_tiles
                        tile_idx = work_idx - split_idx * total_tiles
                        n_tile = tile_idx // grid_m
                        m_tile = tile_idx - n_tile * grid_m
                    acc.fill(0.0)
                    if const_expr(self.atomic_zero_elim):
                        # Overlap tile zeroing behind K-tile 0 cold-L2 TMA load
                        # while producer_warp is actively fetching sA/sB.
                        pz_arr_addr = counters_ptr + Int64(
                            tile_idx * Int32(COUNTER_STRIDE_INTS)
                        ) * Int64(4)
                        pz_done_addr = pz_arr_addr + Int64(128)
                        if const_expr(self.atomic_zero_elim_mode == "prologue"):
                            if tidx == Int32(0):
                                old_arr = _atomic_cas_u32(
                                    pz_arr_addr, Uint32(0), Uint32(1)
                                )
                                if old_arr == Uint32(0):
                                    last_flag[0] = Int32(1)
                                else:
                                    last_flag[0] = Int32(0)
                            cute.arch.barrier(
                                barrier_id=1,
                                number_of_threads=self.num_compute_threads,
                            )
                            if last_flag[0] == Int32(1):
                                self._zero_output_tile_v4(
                                    out_ptr, m_tile, n_tile, num_tokens, tidx
                                )
                                cute.arch.fence_acq_rel_gpu()
                                cute.arch.barrier(
                                    barrier_id=1,
                                    number_of_threads=self.num_compute_threads,
                                )
                                if tidx == Int32(0):
                                    _store_release_u32(pz_done_addr, Uint32(1))
                        elif const_expr(self.atomic_zero_elim_mode == "k0_lean"):  # noqa: SIM102
                            if split_idx == Int32(0):
                                self._zero_output_tile_v4(
                                    out_ptr, m_tile, n_tile, num_tokens, tidx
                                )
                                cute.arch.fence_acq_rel_gpu()
                                cute.arch.barrier(
                                    barrier_id=1,
                                    number_of_threads=self.num_compute_threads,
                                )
                                if tidx == Int32(0):
                                    _store_release_u32(pz_done_addr, Uint32(1))

                    # Cross-k_tile double-buffered SM120 mainloop (r_cur = k_blk & 1
                    # halves A/B fragment registers; gemm precedes consumer_wait to
                    # overlap the final k_blk's MMAs with next-stage TMA arrival).
                    load_pipeline.consumer_wait(consumer_state)
                    stage_idx = consumer_state.index
                    cute.copy(
                        smem_thr_copy_A,
                        tSsA[None, None, 0, stage_idx],
                        tSrA[None, None, 0],
                    )
                    cute.copy(
                        smem_thr_copy_B,
                        tSsB[None, None, 0, stage_idx],
                        tSrB[None, None, 0],
                    )

                    if const_expr(self.k_tiles % self.split_k == 0):
                        k_iters_c = self.k_tiles // self.split_k
                        if const_expr(k_iters_c > 1):
                            for _k_tile in cutlass.range(
                                k_iters_c - 1, unroll_full=self.unroll_k
                            ):
                                for k_blk in cutlass.range_constexpr(k_blocks):
                                    r_cur = k_blk & 1
                                    k_next = 0 if k_blk == k_blocks - 1 else k_blk + 1
                                    r_next = k_next & 1
                                    if const_expr(k_blk == k_blocks - 1):
                                        cute.arch.barrier(
                                            barrier_id=1,
                                            number_of_threads=self.num_compute_threads,
                                        )
                                        load_pipeline.consumer_release(consumer_state)
                                        cute.gemm(
                                            thr_mma,
                                            acc,
                                            tCrA[None, None, r_cur],
                                            tCrB[None, None, r_cur],
                                            acc,
                                        )
                                        consumer_state.advance()
                                        load_pipeline.consumer_wait(consumer_state)
                                        stage_idx = consumer_state.index
                                        cute.copy(
                                            smem_thr_copy_A,
                                            tSsA[None, None, 0, stage_idx],
                                            tSrA[None, None, 0],
                                        )
                                        cute.copy(
                                            smem_thr_copy_B,
                                            tSsB[None, None, 0, stage_idx],
                                            tSrB[None, None, 0],
                                        )
                                    else:
                                        cute.copy(
                                            smem_thr_copy_A,
                                            tSsA[None, None, k_next, stage_idx],
                                            tSrA[None, None, r_next],
                                        )
                                        cute.copy(
                                            smem_thr_copy_B,
                                            tSsB[None, None, k_next, stage_idx],
                                            tSrB[None, None, r_next],
                                        )
                                        cute.gemm(
                                            thr_mma,
                                            acc,
                                            tCrA[None, None, r_cur],
                                            tCrB[None, None, r_cur],
                                            acc,
                                        )
                    else:
                        k_start = (split_idx * Int32(self.k_tiles)) // Int32(
                            self.split_k
                        )
                        k_end = ((split_idx + Int32(1)) * Int32(self.k_tiles)) // Int32(
                            self.split_k
                        )
                        k_rem = k_end - k_start - Int32(1)
                        k_step = Int32(0)
                        while k_step < k_rem:
                            for k_blk in cutlass.range_constexpr(k_blocks):
                                r_cur = k_blk & 1
                                k_next = 0 if k_blk == k_blocks - 1 else k_blk + 1
                                r_next = k_next & 1
                                if const_expr(k_blk == k_blocks - 1):
                                    cute.arch.barrier(
                                        barrier_id=1,
                                        number_of_threads=self.num_compute_threads,
                                    )
                                    load_pipeline.consumer_release(consumer_state)
                                    cute.gemm(
                                        thr_mma,
                                        acc,
                                        tCrA[None, None, r_cur],
                                        tCrB[None, None, r_cur],
                                        acc,
                                    )
                                    consumer_state.advance()
                                    load_pipeline.consumer_wait(consumer_state)
                                    stage_idx = consumer_state.index
                                    cute.copy(
                                        smem_thr_copy_A,
                                        tSsA[None, None, 0, stage_idx],
                                        tSrA[None, None, 0],
                                    )
                                    cute.copy(
                                        smem_thr_copy_B,
                                        tSsB[None, None, 0, stage_idx],
                                        tSrB[None, None, 0],
                                    )
                                else:
                                    cute.copy(
                                        smem_thr_copy_A,
                                        tSsA[None, None, k_next, stage_idx],
                                        tSrA[None, None, r_next],
                                    )
                                    cute.copy(
                                        smem_thr_copy_B,
                                        tSsB[None, None, k_next, stage_idx],
                                        tSrB[None, None, r_next],
                                    )
                                    cute.gemm(
                                        thr_mma,
                                        acc,
                                        tCrA[None, None, r_cur],
                                        tCrB[None, None, r_cur],
                                        acc,
                                    )
                            k_step = k_step + Int32(1)

                    # Final k_tile of this split
                    stage_idx = consumer_state.index
                    for k_blk in cutlass.range_constexpr(k_blocks):
                        r_cur = k_blk & 1
                        if const_expr(k_blk == k_blocks - 1):
                            cute.arch.barrier(
                                barrier_id=1,
                                number_of_threads=self.num_compute_threads,
                            )
                            load_pipeline.consumer_release(consumer_state)
                            consumer_state.advance()
                        else:
                            r_next = (k_blk + 1) & 1
                            cute.copy(
                                smem_thr_copy_A,
                                tSsA[None, None, k_blk + 1, stage_idx],
                                tSrA[None, None, r_next],
                            )
                            cute.copy(
                                smem_thr_copy_B,
                                tSsB[None, None, k_blk + 1, stage_idx],
                                tSrB[None, None, r_next],
                            )
                        cute.gemm(
                            thr_mma,
                            acc,
                            tCrA[None, None, r_cur],
                            tCrB[None, None, r_cur],
                            acc,
                        )

                    # Epilogue:
                    #   1) split_k == 1: direct write (Prefill, 0 split-K overhead)
                    #   2) split_k > 1 and use_coop (1-wave co-resident): ALL SK CTAs
                    #      cooperatively reduce 1/SK of [tile_m, tile_n] in parallel!
                    #   3) split_k > 1 and not use_coop (multi-wave): non-blocking
                    #      last-CTA fast turnstile (deadlock-free for any grid size).
                    if const_expr(self.split_k == 1):
                        self._write_output(
                            acc,
                            output,
                            thr_mma,
                            coordinates,
                            m_tile,
                            n_tile,
                            num_tokens,
                        )
                    elif const_expr(self.use_atomic_fp32):
                        if const_expr(self.atomic_zero_elim):
                            ep_arr_addr = counters_ptr + Int64(
                                tile_idx * Int32(COUNTER_STRIDE_INTS)
                            ) * Int64(4)
                            ep_done_addr = ep_arr_addr + Int64(128)
                            if const_expr(self.atomic_zero_elim_mode == "prologue"):
                                if tidx == Int32(0):
                                    val = _load_acquire_u32(ep_done_addr)
                                    while val == Uint32(0):
                                        val = _load_acquire_u32(ep_done_addr)
                                    prev = _atomic_ticket_u32(ep_done_addr)
                                    if prev == Uint32(self.split_k):
                                        _store_u32(ep_arr_addr, Uint32(0))
                                        _store_u32(ep_done_addr, Uint32(0))
                                cute.arch.barrier(
                                    barrier_id=1,
                                    number_of_threads=self.num_compute_threads,
                                )
                            elif const_expr(self.atomic_zero_elim_mode == "k0_lean"):  # noqa: SIM102
                                if split_idx != Int32(0):
                                    if tidx == Int32(0):
                                        val = _load_acquire_u32(ep_done_addr)
                                        while val == Uint32(0):
                                            val = _load_acquire_u32(ep_done_addr)
                                        prev = _atomic_ticket_u32(ep_done_addr)
                                        if prev == Uint32(self.split_k - 1):
                                            _store_u32(ep_done_addr, Uint32(0))
                                    cute.arch.barrier(
                                        barrier_id=1,
                                        number_of_threads=self.num_compute_threads,
                                    )
                            if work_idx + num_ctas >= total_work and tidx == Int32(0):
                                cute.arch.griddepcontrol_launch_dependents()
                            self._atomic_add_output_f32(
                                acc, out_ptr, coordinates, m_tile, n_tile, num_tokens
                            )
                        else:
                            # Wait for PDL-overlapped zero kernel before atomic add!
                            cute.arch.griddepcontrol_wait()
                            if work_idx + num_ctas >= total_work and tidx == Int32(0):
                                cute.arch.griddepcontrol_launch_dependents()
                            self._atomic_add_output_f32(
                                acc, out_ptr, coordinates, m_tile, n_tile, num_tokens
                            )
                    elif const_expr(self.use_coop):
                        p_tile_idx = tile_idx * Int32(self.split_k) + split_idx
                        gP = cute.local_tile(
                            partials_t,
                            (self.tile_m, self.tile_n),
                            (p_tile_idx, Int32(0)),
                        )
                        cute.autovec_copy(acc, thr_mma.partition_C(gP))
                        cute.arch.fence_acq_rel_gpu()
                        cute.arch.barrier(
                            barrier_id=1,
                            number_of_threads=self.num_compute_threads,
                        )
                        arr_addr = counters_ptr + Int64(
                            tile_idx * Int32(COUNTER_STRIDE_INTS)
                        ) * Int64(4)
                        done_addr = arr_addr + Int64(128)
                        if tidx == Int32(0):
                            _atomic_ticket_u32(arr_addr)
                            val = _load_acquire_u32(arr_addr)
                            while val < Uint32(self.split_k):
                                val = _load_acquire_u32(arr_addr)
                            old_d = _atomic_ticket_u32(done_addr)
                            if old_d == Uint32(self.split_k - 1):
                                _store_u32(arr_addr, Uint32(0))
                                _store_u32(done_addr, Uint32(0))
                        cute.arch.barrier(
                            barrier_id=1,
                            number_of_threads=self.num_compute_threads,
                        )

                        total_v4 = (self.tile_m * self.tile_n) // 4
                        n_v4 = self.tile_n // 4
                        coop_threads = self.split_k * self.num_compute_threads
                        global_tid = split_idx * Int32(self.num_compute_threads) + tidx
                        tile_p_base = partials_ptr + Int64(tile_idx) * Int64(
                            self.tile_stride_bytes
                        )
                        full_m = (m_tile + Int32(1)) * Int32(self.tile_m) <= num_tokens
                        full_n = (n_tile + Int32(1)) * Int32(self.tile_n) <= Int32(
                            self.n
                        )
                        iters_v4 = (total_v4 + coop_threads - 1) // coop_threads
                        for iv in cutlass.range_constexpr(iters_v4):
                            v_idx = global_tid + Int32(iv * coop_threads)
                            if v_idx < Int32(total_v4):
                                v_base = tile_p_base + Int64(v_idx) * Int64(16)
                                b0_end = min(4, self.split_k)
                                batch0 = [
                                    _load_partials_v4(
                                        v_base + Int64(sp * self.split_stride_bytes)
                                    )
                                    for sp in range(b0_end)
                                ]
                                s0 = batch0[0][0]
                                s1 = batch0[0][1]
                                s2 = batch0[0][2]
                                s3 = batch0[0][3]
                                for j in cutlass.range_constexpr(1, b0_end):
                                    s0 = s0 + batch0[j][0]
                                    s1 = s1 + batch0[j][1]
                                    s2 = s2 + batch0[j][2]
                                    s3 = s3 + batch0[j][3]
                                for sp_base in cutlass.range_constexpr(
                                    4, self.split_k, 4
                                ):
                                    b_end = min(sp_base + 4, self.split_k)
                                    batch = [
                                        _load_partials_v4(
                                            v_base + Int64(sp * self.split_stride_bytes)
                                        )
                                        for sp in range(sp_base, b_end)
                                    ]
                                    for j in cutlass.range_constexpr(b_end - sp_base):
                                        s0 = s0 + batch[j][0]
                                        s1 = s1 + batch[j][1]
                                        s2 = s2 + batch[j][2]
                                        s3 = s3 + batch[j][3]
                                lm = v_idx // Int32(n_v4)
                                ln4 = v_idx - lm * Int32(n_v4)
                                gm_row = m_tile * Int32(self.tile_m) + lm
                                gn_col = n_tile * Int32(self.tile_n) + ln4 * Int32(4)
                                if full_m and full_n:
                                    if const_expr(self.out_is_fp32):
                                        out_addr = out_ptr + (
                                            Int64(gm_row) * Int64(self.n)
                                            + Int64(gn_col)
                                        ) * Int64(4)
                                        _store_partials_v4(out_addr, s0, s1, s2, s3)
                                    else:
                                        out_addr = out_ptr + (
                                            Int64(gm_row) * Int64(self.n)
                                            + Int64(gn_col)
                                        ) * Int64(2)
                                        _store_bf16x4(out_addr, s0, s1, s2, s3)
                                else:
                                    if gm_row < num_tokens and gn_col + Int32(
                                        3
                                    ) < Int32(self.n):
                                        if const_expr(self.out_is_fp32):
                                            out_addr = out_ptr + (
                                                Int64(gm_row) * Int64(self.n)
                                                + Int64(gn_col)
                                            ) * Int64(4)
                                            _store_partials_v4(out_addr, s0, s1, s2, s3)
                                        else:
                                            out_addr = out_ptr + (
                                                Int64(gm_row) * Int64(self.n)
                                                + Int64(gn_col)
                                            ) * Int64(2)
                                            _store_bf16x4(out_addr, s0, s1, s2, s3)
                                    elif gm_row < num_tokens:
                                        if const_expr(self.out_is_fp32):
                                            if gn_col + Int32(0) < Int32(self.n):
                                                output[
                                                    Int64(gm_row),
                                                    Int64(gn_col + Int32(0)),
                                                ] = s0
                                            if gn_col + Int32(1) < Int32(self.n):
                                                output[
                                                    Int64(gm_row),
                                                    Int64(gn_col + Int32(1)),
                                                ] = s1
                                            if gn_col + Int32(2) < Int32(self.n):
                                                output[
                                                    Int64(gm_row),
                                                    Int64(gn_col + Int32(2)),
                                                ] = s2
                                        else:
                                            if gn_col + Int32(0) < Int32(self.n):
                                                output[
                                                    Int64(gm_row),
                                                    Int64(gn_col + Int32(0)),
                                                ] = s0.to(cutlass.BFloat16)
                                            if gn_col + Int32(1) < Int32(self.n):
                                                output[
                                                    Int64(gm_row),
                                                    Int64(gn_col + Int32(1)),
                                                ] = s1.to(cutlass.BFloat16)
                                            if gn_col + Int32(2) < Int32(self.n):
                                                output[
                                                    Int64(gm_row),
                                                    Int64(gn_col + Int32(2)),
                                                ] = s2.to(cutlass.BFloat16)
                    else:
                        tile_base = (
                            partials_ptr
                            + Int64(tile_idx) * Int64(self.tile_stride_bytes)
                            + Int64(tidx) * Int64(16)
                        )
                        my_split_base = tile_base + Int64(split_idx) * Int64(
                            self.split_stride_bytes
                        )
                        for c in cutlass.range_constexpr(num_chunks):
                            _store_partials_v4(
                                my_split_base + Int64(c * self.chunk_stride_bytes),
                                acc[c * 4 + 0],
                                acc[c * 4 + 1],
                                acc[c * 4 + 2],
                                acc[c * 4 + 3],
                            )
                        cute.arch.fence_acq_rel_gpu()
                        cute.arch.barrier(
                            barrier_id=1,
                            number_of_threads=self.num_compute_threads,
                        )
                        counter_addr = counters_ptr + Int64(
                            tile_idx * Int32(COUNTER_STRIDE_INTS)
                        ) * Int64(4)
                        if tidx == Int32(0):
                            old = _atomic_ticket_u32(counter_addr)
                            if old == Uint32(self.split_k - 1):
                                _store_u32(counter_addr, Uint32(0))
                                last_flag[0] = Int32(1)
                            else:
                                last_flag[0] = Int32(0)
                        cute.arch.barrier(
                            barrier_id=1,
                            number_of_threads=self.num_compute_threads,
                        )
                        if last_flag[0] == Int32(1):
                            for c in cutlass.range_constexpr(num_chunks):
                                chunk_base = tile_base + Int64(
                                    c * self.chunk_stride_bytes
                                )
                                b0_end = min(4, self.split_k)
                                batch0 = [
                                    _load_partials_v4(
                                        chunk_base + Int64(sp * self.split_stride_bytes)
                                    )
                                    for sp in range(b0_end)
                                ]
                                s0 = batch0[0][0]
                                s1 = batch0[0][1]
                                s2 = batch0[0][2]
                                s3 = batch0[0][3]
                                for j in cutlass.range_constexpr(1, b0_end):
                                    s0 = s0 + batch0[j][0]
                                    s1 = s1 + batch0[j][1]
                                    s2 = s2 + batch0[j][2]
                                    s3 = s3 + batch0[j][3]
                                for sp_base in cutlass.range_constexpr(
                                    4, self.split_k, 4
                                ):
                                    b_end = min(sp_base + 4, self.split_k)
                                    batch = [
                                        _load_partials_v4(
                                            chunk_base
                                            + Int64(sp * self.split_stride_bytes)
                                        )
                                        for sp in range(sp_base, b_end)
                                    ]
                                    for j in cutlass.range_constexpr(b_end - sp_base):
                                        s0 = s0 + batch[j][0]
                                        s1 = s1 + batch[j][1]
                                        s2 = s2 + batch[j][2]
                                        s3 = s3 + batch[j][3]
                                acc[c * 4 + 0] = s0
                                acc[c * 4 + 1] = s1
                                acc[c * 4 + 2] = s2
                                acc[c * 4 + 3] = s3

                            self._write_output(
                                acc,
                                output,
                                thr_mma,
                                coordinates,
                                m_tile,
                                n_tile,
                                num_tokens,
                            )

                    work_idx = work_idx + num_ctas

            elif warp_idx == Int32(self.producer_warp):
                producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer,
                    self.num_stages,
                )
                work_idx = cta_id
                while work_idx < total_work:
                    if const_expr(self.split_k == 1):
                        tile_idx = work_idx
                        split_idx = Int32(0)
                        m_tile = tile_idx // Int32(self.n_tiles)
                        n_tile = tile_idx - m_tile * Int32(self.n_tiles)
                    else:
                        split_idx = work_idx // total_tiles
                        tile_idx = work_idx - split_idx * total_tiles
                        n_tile = tile_idx // grid_m
                        m_tile = tile_idx - n_tile * grid_m

                    if const_expr(self.k_tiles % self.split_k == 0):
                        k_iters_c = self.k_tiles // self.split_k
                        k_start = split_idx * Int32(k_iters_c)
                        for k_off in cutlass.range(
                            k_iters_c, unroll_full=self.unroll_k
                        ):
                            k_tile = k_start + k_off
                            load_pipeline.producer_acquire(producer_state)
                            if const_expr(self.evict_a_first):
                                cute.copy(
                                    tma_atom_A,
                                    tAgA[(None, m_tile, k_tile)],
                                    tAsA[(None, producer_state.index)],
                                    tma_bar_ptr=load_pipeline.producer_get_barrier(
                                        producer_state
                                    ),
                                    cache_policy=Int64(0x12F0000000000000),
                                )
                            else:
                                cute.copy(
                                    tma_atom_A,
                                    tAgA[(None, m_tile, k_tile)],
                                    tAsA[(None, producer_state.index)],
                                    tma_bar_ptr=load_pipeline.producer_get_barrier(
                                        producer_state
                                    ),
                                )
                            if const_expr(self.evict_b_first):
                                cute.copy(
                                    tma_atom_B,
                                    tBgB[(None, n_tile, k_tile)],
                                    tBsB[(None, producer_state.index)],
                                    tma_bar_ptr=load_pipeline.producer_get_barrier(
                                        producer_state
                                    ),
                                    cache_policy=Int64(0x12F0000000000000),
                                )
                            else:
                                cute.copy(
                                    tma_atom_B,
                                    tBgB[(None, n_tile, k_tile)],
                                    tBsB[(None, producer_state.index)],
                                    tma_bar_ptr=load_pipeline.producer_get_barrier(
                                        producer_state
                                    ),
                                )
                            load_pipeline.producer_commit(producer_state)
                            producer_state.advance()
                    else:
                        k_start = (split_idx * Int32(self.k_tiles)) // Int32(
                            self.split_k
                        )
                        k_end = ((split_idx + Int32(1)) * Int32(self.k_tiles)) // Int32(
                            self.split_k
                        )
                        k_tile = k_start
                        while k_tile < k_end:
                            load_pipeline.producer_acquire(producer_state)
                            if const_expr(self.evict_a_first):
                                cute.copy(
                                    tma_atom_A,
                                    tAgA[(None, m_tile, k_tile)],
                                    tAsA[(None, producer_state.index)],
                                    tma_bar_ptr=load_pipeline.producer_get_barrier(
                                        producer_state
                                    ),
                                    cache_policy=Int64(0x12F0000000000000),
                                )
                            else:
                                cute.copy(
                                    tma_atom_A,
                                    tAgA[(None, m_tile, k_tile)],
                                    tAsA[(None, producer_state.index)],
                                    tma_bar_ptr=load_pipeline.producer_get_barrier(
                                        producer_state
                                    ),
                                )
                            if const_expr(self.evict_b_first):
                                cute.copy(
                                    tma_atom_B,
                                    tBgB[(None, n_tile, k_tile)],
                                    tBsB[(None, producer_state.index)],
                                    tma_bar_ptr=load_pipeline.producer_get_barrier(
                                        producer_state
                                    ),
                                    cache_policy=Int64(0x12F0000000000000),
                                )
                            else:
                                cute.copy(
                                    tma_atom_B,
                                    tBgB[(None, n_tile, k_tile)],
                                    tBsB[(None, producer_state.index)],
                                    tma_bar_ptr=load_pipeline.producer_get_barrier(
                                        producer_state
                                    ),
                                )
                            load_pipeline.producer_commit(producer_state)
                            producer_state.advance()
                            k_tile = k_tile + Int32(1)

                    work_idx = work_idx + num_ctas
                load_pipeline.producer_tail(producer_state)

    return Sm120Bf16GateKernel


_cute_gate_kernel_cls: Any = None
_cute_gate_compiled_cache: dict[
    tuple[int, int, bool, Sm120GateTileConfig, bool, bool, str], Any
] = {}
_gate_registered_layers: list[tuple[weakref.ref[torch.nn.Module], bool]] = []
_gate_registered_shapes: set[tuple[int, int, int, bool]] = set()
_gate_warmup_provider_registered: bool = False
_sm_count_cache: dict[int, int] = {}
_gate_partials_cache: dict[tuple[int, int], torch.Tensor] = {}
_gate_counters_cache: dict[tuple[int, int], torch.Tensor] = {}


def _resolve_gate_warmup_max_tokens(default: int = 16384) -> int:
    try:
        from vllm.config import get_current_vllm_config_or_none

        cfg = get_current_vllm_config_or_none()
        sched = getattr(cfg, "scheduler_config", None) if cfg is not None else None
        batched = int(getattr(sched, "max_num_batched_tokens", 0) or 0)
        return max(default, batched)
    except Exception:
        return default


def _collect_registered_gate_targets() -> dict[
    tuple[int, int, int, bool], torch.Tensor | None
]:
    targets: dict[tuple[int, int, int, bool], torch.Tensor | None] = {}
    alive_refs: list[tuple[weakref.ref[torch.nn.Module], bool]] = []
    for ref, out_is_fp32 in _gate_registered_layers:
        layer = ref()
        if layer is None:
            continue
        alive_refs.append((ref, out_is_fp32))
        weight = getattr(layer, "weight", None)
        if (
            isinstance(weight, torch.Tensor)
            and weight.ndim == 2
            and weight.dtype == torch.bfloat16
        ):
            n_dim, k_dim = int(weight.shape[0]), int(weight.shape[1])
            is_aligned = weight.is_contiguous() and weight.data_ptr() % 16 == 0
            if weight.is_cuda and is_aligned:
                dev_idx = int(weight.device.index or 0)
                targets[(dev_idx, n_dim, k_dim, bool(out_is_fp32))] = weight
            elif weight.device.type == "meta" and torch.cuda.is_available():
                dev_idx = int(torch.accelerator.current_device_index() or 0)
                targets.setdefault((dev_idx, n_dim, k_dim, bool(out_is_fp32)), None)
    _gate_registered_layers[:] = alive_refs
    for shape_key in _gate_registered_shapes:
        if shape_key[0] >= 0 and shape_key not in targets:
            targets[shape_key] = None
    return targets


class _Sm120GateCuTeWarmupProvider:
    """Expose fine-grained `Sm120Bf16GateKernel` tiles to `cutedsl_warmup()`."""

    def get_cutedsl_warmup_compile_units(self) -> tuple[Any, ...]:
        mode = gate_mode()
        if mode not in ("atomic", "cute") or not is_cutedsl_available(
            "sm120_gate_gemm"
        ):
            return ()
        from functools import partial

        from vllm.model_executor.warmup.cutedsl_warmup import CuTeDSLCompileUnit

        max_tokens = _resolve_gate_warmup_max_tokens()
        targets = _collect_registered_gate_targets()
        units: list[CuTeDSLCompileUnit] = []
        for (dev_idx, n, k, out_is_fp32), weight in sorted(targets.items()):
            sm_cnt = _sm_count(dev_idx)
            specs = sm120_gate_compile_specs(
                n,
                k,
                mode=mode,
                out_is_fp32=out_is_fp32,
                max_tokens=max_tokens,
                sm_count=sm_cnt,
            )
            if any(
                eff_atomic and eff_zero_elim == "off"
                for _, _, _, eff_atomic, eff_zero_elim in specs
            ):
                units.append(
                    CuTeDSLCompileUnit(
                        name="Sm120Bf16GateZeroPdl",
                        key=("sm120_gate_zero_pdl", dev_idx),
                        compile=partial(ensure_zero_pdl_compiled, dev_idx),
                    )
                )
            for rep_m, cfg, use_coop, eff_atomic, eff_zero_elim in specs:
                units.append(
                    CuTeDSLCompileUnit(
                        name="Sm120Bf16GateKernel",
                        key=(
                            "sm120_bf16_gate",
                            n,
                            k,
                            out_is_fp32,
                            cfg.tag,
                            use_coop,
                            eff_atomic,
                            eff_zero_elim,
                        ),
                        compile=partial(
                            _warm_single_sm120_gate_spec,
                            dev_idx=dev_idx,
                            n=n,
                            k=k,
                            out_is_fp32=out_is_fp32,
                            weight=weight,
                            rep_m=rep_m,
                            cfg=cfg,
                            use_coop=use_coop,
                            eff_atomic=eff_atomic,
                            eff_zero_elim=eff_zero_elim,
                            sm_cnt=sm_cnt,
                        ),
                    )
                )
        return tuple(units)


_SM120_GATE_WARMUP_PROVIDER = _Sm120GateCuTeWarmupProvider()


def register_sm120_gate_layer(
    layer: torch.nn.Module, *, out_is_fp32: bool = True
) -> None:
    """Register a BF16 gate linear layer for startup tile warmup."""
    global _gate_warmup_provider_registered
    _gate_registered_layers.append((weakref.ref(layer), bool(out_is_fp32)))
    weight = getattr(layer, "weight", None)
    if (
        isinstance(weight, torch.Tensor)
        and weight.ndim == 2
        and weight.dtype == torch.bfloat16
        and weight.is_cuda
    ):
        dev_idx = int(weight.device.index or 0)
        _gate_registered_shapes.add(
            (dev_idx, int(weight.shape[0]), int(weight.shape[1]), bool(out_is_fp32))
        )
    if not _gate_warmup_provider_registered:
        try:
            from vllm.model_executor.warmup.cutedsl_warmup import (
                register_cutedsl_warmup_provider,
            )

            register_cutedsl_warmup_provider(_SM120_GATE_WARMUP_PROVIDER)
            _gate_warmup_provider_registered = True
        except Exception:
            pass


def sm120_gate_compile_specs(
    n: int,
    k: int,
    *,
    mode: str | None = None,
    out_is_fp32: bool = True,
    max_tokens: int = 16384,
    sm_count: int = 188,
    zero_elim_mode: str | None = None,
) -> list[tuple[int, Sm120GateTileConfig, bool, bool, str]]:
    """Return all reachable `(rep_m, cfg, use_coop, eff_atomic, eff_zero_elim)`."""
    eff_mode = gate_mode() if mode is None else mode
    if (
        eff_mode not in ("atomic", "cute")
        or max_tokens <= 0
        or not _supports_sm120_gate_shape(k, n)
    ):
        return []

    use_atomic_fp32 = bool(eff_mode == "atomic" and out_is_fp32)
    min_m = (
        gate_min_m(n, k, atomic_mode=True) if use_atomic_fp32 else gate_min_m(n, k)
    )
    max_decode_m = (
        gate_max_decode_m(atomic_mode=True)
        if use_atomic_fp32
        else gate_max_decode_m()
    )
    min_prefill_m = gate_min_prefill_m()

    decode_cap = min(max_tokens, max(2048, max_decode_m))
    candidates: list[int] = list(range(1, decode_cap + 1))
    for boundary in (
        min_prefill_m,
        max(min_prefill_m, 3072),
        4096,
        5120,
        5121,
        8192,
        9216,
        9217,
        11151,
        12288,
        12289,
        max_tokens,
    ):
        if decode_cap < boundary <= max_tokens:
            candidates.append(boundary)

    seen: dict[tuple[Sm120GateTileConfig, bool, bool, str], int] = {}
    for m in candidates:
        if not cute_gate_shape_eligible(
            m,
            n,
            k,
            min_m=min_m,
            max_decode_m=max_decode_m,
            min_prefill_m=min_prefill_m,
        ):
            continue
        cfg = select_sm120_gate_config(m, n, k, atomic_mode=use_atomic_fp32)
        if k % cfg.tile_k != 0 or (k // cfg.tile_k) < cfg.split_k:
            continue
        grid_m = (m + cfg.tile_m - 1) // cfg.tile_m
        n_tiles = (n + cfg.tile_n - 1) // cfg.tile_n
        total_work = grid_m * n_tiles * cfg.split_k
        eff_atomic = bool(use_atomic_fp32 and out_is_fp32 and cfg.split_k > 1)
        if eff_mode == "atomic":
            use_coop = False
        else:
            use_coop = bool(cfg.split_k > 1 and total_work <= sm_count)
        eff_zero_elim = resolve_gate_zero_elim(
            eff_atomic,
            n=n,
            total_work=total_work,
            sm_count=sm_count,
            mode=zero_elim_mode,
        )
        seen.setdefault((cfg, use_coop, eff_atomic, eff_zero_elim), m)

    return [
        (rep_m, cfg, use_coop, eff_atomic, eff_zero_elim)
        for (cfg, use_coop, eff_atomic, eff_zero_elim), rep_m in seen.items()
    ]


def sm120_gate_tile_configs(
    n: int,
    k: int,
    *,
    mode: str | None = None,
    out_is_fp32: bool = True,
    max_tokens: int = 16384,
    sm_count: int = 188,
) -> list[tuple[int, Sm120GateTileConfig, bool, bool]]:
    """Return all reachable `(rep_m, cfg, use_coop, eff_atomic)` up to `max_tokens`."""
    specs = sm120_gate_compile_specs(
        n,
        k,
        mode=mode,
        out_is_fp32=out_is_fp32,
        max_tokens=max_tokens,
        sm_count=sm_count,
    )
    seen: dict[tuple[Sm120GateTileConfig, bool, bool], int] = {}
    for rep_m, cfg, use_coop, eff_atomic, _ in specs:
        seen.setdefault((cfg, use_coop, eff_atomic), rep_m)
    return [
        (rep_m, cfg, use_coop, eff_atomic)
        for (cfg, use_coop, eff_atomic), rep_m in seen.items()
    ]


def _compile_sm120_cute_gate_kernel(
    *,
    n: int,
    k: int,
    out_is_fp32: bool,
    cfg: Sm120GateTileConfig,
    use_coop: bool,
    eff_atomic: bool,
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    partials_view: torch.Tensor,
    partials_ptr_val: int,
    counters_ptr_val: int,
    m: int,
    grid_m_py: int,
    num_ctas_py: int,
    atomic_zero_elim_mode: str = "off",
) -> Any:
    global _cute_gate_kernel_cls
    import cutlass.cute as cute
    from cutlass import Int32, Int64

    if _cute_gate_kernel_cls is None:
        _cute_gate_kernel_cls = _build_sm120_gate_kernel_cls()
    kernel_obj = _cute_gate_kernel_cls(
        n,
        k,
        out_is_fp32,
        cfg,
        use_coop=use_coop,
        use_atomic_fp32=eff_atomic,
        atomic_zero_elim_mode=atomic_zero_elim_mode,
    )
    # Pass canonical zero/unit dynamic scalars so `.cuteaot` cache keys are 100%
    # invariant to live GPU buffer addresses across process restarts.
    del partials_ptr_val, counters_ptr_val, m, grid_m_py, num_ctas_py
    compiled = cute.compile(
        kernel_obj,
        _to_cute_tensor(x, dynamic_m=True),
        _to_cute_tensor(weight, dynamic_m=False),
        _to_cute_tensor(out, dynamic_m=True),
        _to_cute_tensor(partials_view, dynamic_m=True),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(1),
        Int32(1),
        Int32(1),
        current_cuda_stream(),
    )
    return compiled


def _warm_single_sm120_gate_spec(
    *,
    dev_idx: int,
    n: int,
    k: int,
    out_is_fp32: bool,
    weight: torch.Tensor | None,
    rep_m: int,
    cfg: Sm120GateTileConfig,
    use_coop: bool,
    eff_atomic: bool,
    eff_zero_elim: str,
    sm_cnt: int,
) -> bool:
    cache_key = (n, k, out_is_fp32, cfg, use_coop, eff_atomic, eff_zero_elim)
    if cache_key in _cute_gate_compiled_cache:
        return False
    device = torch.device("cuda", dev_idx)
    out_dtype = torch.float32 if out_is_fp32 else torch.bfloat16
    with torch.accelerator.device_index(dev_idx):
        ws = ensure_gate_workspace(dev_idx)
        if ws is None:
            return False
        partials_t, counters_t = ws
        w_buf = (
            weight
            if weight is not None and weight.is_cuda
            else torch.empty((n, k), dtype=torch.bfloat16, device=device)
        )
        x_buf = torch.empty((3, k), dtype=torch.bfloat16, device=device)
        out_buf = torch.empty((3, n), dtype=out_dtype, device=device)
        grid_m_py = (rep_m + cfg.tile_m - 1) // cfg.tile_m
        n_tiles_py = (n + cfg.tile_n - 1) // cfg.tile_n
        total_work_py = grid_m_py * n_tiles_py * cfg.split_k
        num_ctas_py = min(total_work_py, sm_cnt * cfg.blocks_per_sm)
        dummy_floats = cfg.tile_m * cfg.tile_n
        partials_view = partials_t[:dummy_floats].view(cfg.tile_m, cfg.tile_n)
        partials_ptr = (
            partials_t.data_ptr() if cfg.split_k > 1 and not eff_atomic else 0
        )
        counters_ptr = (
            counters_t.data_ptr()
            if cfg.split_k > 1 and (not eff_atomic or eff_zero_elim != "off")
            else 0
        )
        _cute_gate_compiled_cache[cache_key] = _compile_sm120_cute_gate_kernel(
            n=n,
            k=k,
            out_is_fp32=out_is_fp32,
            cfg=cfg,
            use_coop=use_coop,
            eff_atomic=eff_atomic,
            atomic_zero_elim_mode=eff_zero_elim,
            x=x_buf,
            weight=w_buf,
            out=out_buf,
            partials_view=partials_view,
            partials_ptr_val=partials_ptr,
            counters_ptr_val=counters_ptr,
            m=rep_m,
            grid_m_py=grid_m_py,
            num_ctas_py=num_ctas_py,
        )
    return True


def precompile_sm120_gate_shape(
    *,
    n: int,
    k: int,
    max_tokens: int = 16384,
    out_is_fp32: bool = True,
    dev_idx: int = 0,
) -> int:
    """Single-GPU / canary precompile entrypoint for `(N, K)` SM120 gate tiles."""
    if not torch.cuda.is_available() or not is_cutedsl_available("sm120_gate_gemm"):
        return 0
    _gate_registered_shapes.add((dev_idx, int(n), int(k), bool(out_is_fp32)))
    return warm_sm120_gate_gemm(max_tokens=max_tokens)


def warm_sm120_gate_gemm(*, max_tokens: int = 16384) -> int:
    """Pre-compile every reachable `Sm120Bf16GateKernel` tile config without
    executing GPU work so live batches never trigger CuTe-DSL JIT compilation."""
    mode = gate_mode()
    if mode not in ("atomic", "cute") or not is_cutedsl_available("sm120_gate_gemm"):
        return 0

    targets = _collect_registered_gate_targets()
    try:
        from vllm.model_executor.warmup.scheduler import schedule_warmup_items_for_rank
    except Exception:
        schedule_warmup_items_for_rank = lambda seq, **_kw: list(seq)  # type: ignore[assignment]

    compiled = 0
    for (dev_idx, n, k, out_is_fp32), weight in targets.items():
        sm_cnt = _sm_count(dev_idx)
        configs = sm120_gate_compile_specs(
            n,
            k,
            mode=mode,
            out_is_fp32=out_is_fp32,
            max_tokens=max_tokens,
            sm_count=sm_cnt,
        )
        missing = [
            item
            for item in configs
            if (n, k, out_is_fp32, item[1], item[2], item[3], item[4])
            not in _cute_gate_compiled_cache
        ]
        if not missing:
            continue
        device = torch.device("cuda", dev_idx)
        out_dtype = torch.float32 if out_is_fp32 else torch.bfloat16
        with torch.accelerator.device_index(dev_idx):
            w_buf = (
                weight
                if weight is not None
                else torch.empty((n, k), dtype=torch.bfloat16, device=device)
            )
            # Dynamic M=3 (non-1, non-16-divisible) compiles the general dynamic-M
            # layout using negligible VRAM without launching on GPU.
            x_buf = torch.empty((3, k), dtype=torch.bfloat16, device=device)
            out_buf = torch.empty((3, n), dtype=out_dtype, device=device)
            ws = ensure_gate_workspace(dev_idx)
            if ws is None:
                continue
            partials_t, counters_t = ws
            if any(
                eff_atomic and eff_zero_elim == "off"
                for _, _, _, eff_atomic, eff_zero_elim in missing
            ):
                ensure_zero_pdl_compiled(dev_idx)
            for rep_m, cfg, use_coop, eff_atomic, eff_zero_elim in (
                schedule_warmup_items_for_rank(missing)
            ):
                cache_key = (
                    n,
                    k,
                    out_is_fp32,
                    cfg,
                    use_coop,
                    eff_atomic,
                    eff_zero_elim,
                )
                if cache_key in _cute_gate_compiled_cache:
                    continue
                grid_m_py = (rep_m + cfg.tile_m - 1) // cfg.tile_m
                n_tiles_py = (n + cfg.tile_n - 1) // cfg.tile_n
                total_work_py = grid_m_py * n_tiles_py * cfg.split_k
                num_ctas_py = min(total_work_py, sm_cnt * cfg.blocks_per_sm)
                dummy_floats = cfg.tile_m * cfg.tile_n
                partials_view = partials_t[:dummy_floats].view(cfg.tile_m, cfg.tile_n)
                partials_ptr = (
                    partials_t.data_ptr()
                    if cfg.split_k > 1 and not eff_atomic
                    else 0
                )
                counters_ptr = (
                    counters_t.data_ptr()
                    if cfg.split_k > 1 and (not eff_atomic or eff_zero_elim != "off")
                    else 0
                )
                _cute_gate_compiled_cache[cache_key] = _compile_sm120_cute_gate_kernel(
                    n=n,
                    k=k,
                    out_is_fp32=out_is_fp32,
                    cfg=cfg,
                    use_coop=use_coop,
                    eff_atomic=eff_atomic,
                    atomic_zero_elim_mode=eff_zero_elim,
                    x=x_buf,
                    weight=w_buf,
                    out=out_buf,
                    partials_view=partials_view,
                    partials_ptr_val=partials_ptr,
                    counters_ptr_val=counters_ptr,
                    m=rep_m,
                    grid_m_py=grid_m_py,
                    num_ctas_py=num_ctas_py,
                )
                compiled += 1
            del x_buf, out_buf
            if weight is None:
                del w_buf
    return compiled


def _gate_stream_key(device_index: int) -> tuple[int, int]:
    dev = torch.device("cuda", device_index)
    return (device_index, int(torch.cuda.current_stream(dev).cuda_stream))


def _sm_count(device_index: int) -> int:
    if device_index not in _sm_count_cache:
        _sm_count_cache[device_index] = int(
            torch.cuda.get_device_properties(device_index).multi_processor_count
        )
    return _sm_count_cache[device_index]


def ensure_gate_workspace(
    device_index: int,
    *,
    needed_partials_floats: int = DEFAULT_PARTIALS_FLOATS,
    needed_counters: int = DEFAULT_MAX_COUNTERS,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return persistent per-(device, stream) `(partials, counters)` tensors (CG-safe).

    Per-stream isolation guarantees concurrent aux-stream gate GEMMs (e.g.
    compressor + indexer weights under `VLLM_SM120_GATE_GEMM_AUX=1` /
    `VLLM_DSV41_OVERLAP_INDEXER_WQ_B=4`) never race on shared split-K counters or
    partial reduction buffers.

    Returns `None` if an allocation/resize is needed while a CUDA Graph is
    actively capturing.
    """
    dev = torch.device("cuda", device_index)
    key = _gate_stream_key(device_index)
    partials = _gate_partials_cache.get(key)
    counters = _gate_counters_cache.get(key)
    need_p = partials is None or partials.numel() < needed_partials_floats
    need_c = counters is None or counters.numel() < needed_counters
    if need_p or need_c:
        if torch.cuda.is_current_stream_capturing():
            return None
        with torch.cuda.device(dev):
            if need_p:
                alloc_floats = max(DEFAULT_PARTIALS_FLOATS, needed_partials_floats)
                partials = torch.empty(alloc_floats, dtype=torch.float32, device=dev)
                _gate_partials_cache[key] = partials
            if need_c:
                alloc_cnt = max(DEFAULT_MAX_COUNTERS, needed_counters)
                counters = torch.zeros(alloc_cnt, dtype=torch.int32, device=dev)
                _gate_counters_cache[key] = counters
    assert partials is not None and counters is not None
    return partials, counters


def get_gate_counters_tensor(device_index: int) -> torch.Tensor | None:
    return _gate_counters_cache.get(_gate_stream_key(device_index))


def _to_cute_tensor(t: torch.Tensor, *, dynamic_m: bool):
    import cutlass
    from cutlass.cute.runtime import from_dlpack

    ct = from_dlpack(t.detach(), assumed_align=16)
    elem_ty = cutlass.Float32 if t.dtype == torch.float32 else cutlass.BFloat16
    ct.element_type = elem_ty
    if dynamic_m:
        ct = ct.mark_layout_dynamic(leading_dim=1)
        ct.element_type = elem_ty
    return ct


_zero_pdl_compiled: dict[int, Any] = {}


def ensure_zero_pdl_compiled(device_index: int = 0) -> Any | None:
    """Compile and cache the PDL-safe output-zeroing kernel for `device_index`."""
    fn = _zero_pdl_compiled.get(device_index)
    if fn is not None:
        return fn
    if (
        not is_cutedsl_available("sm120_gate_gemm")
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.runtime import make_fake_stream
    from cutlass.cutlass_dsl import dsl_user_op

    # Python 3.14 `inspect.signature` (`from __future__ import annotations`):
    # ensure `cutlass` and `Int32` are in module globals before `cute.compile`.
    globals().setdefault("cutlass", cutlass)
    globals().setdefault("Int32", Int32)

    @dsl_user_op
    def _store_zero_v4(addr: cutlass.Int64, *, loc=None, ip=None) -> None:
        llvm.inline_asm(
            None,
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
            "st.global.v4.u32 [$0], {0, 0, 0, 0};",
            "l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @cute.kernel
    def _zero_k(base_addr: cutlass.Int64, nv4: Int32):
        # Wait for the predecessor grid (e.g. mHC writing `x` or reading a
        # caching-allocator-recycled buffer backing `out`) before zeroing `out`
        # or releasing the dependent Gate GEMM whose producer TMA-loads `x`.
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        stride = gdim * Int32(256)
        idx = bid * Int32(256) + tid
        while idx < nv4:
            _store_zero_v4(base_addr + cutlass.Int64(idx) * cutlass.Int64(16))
            idx = idx + stride

    @cute.jit
    def _zero_launch(base_addr: cutlass.Int64, n_vec4: Int32, ctas: Int32, stream):
        _zero_k(base_addr, n_vec4).launch(
            grid=(ctas, 1, 1), block=[256, 1, 1], stream=stream, use_pdl=True
        )

    with torch.cuda.device(device_index):
        fn = cute.compile(
            _zero_launch, cutlass.Int64(16), Int32(1), Int32(1), make_fake_stream()
        )
    _zero_pdl_compiled[device_index] = fn
    return fn


def _run_zero_out_pdl(out: torch.Tensor) -> None:
    """PDL-synchronized int4 zeroing kernel that waits for the predecessor grid
    before releasing Gate GEMM so TMA+MMA K-loop overlaps 100% with zeroing."""
    import cutlass
    from cutlass import Int32

    dev = out.device.index or 0
    fn = ensure_zero_pdl_compiled(dev)
    if fn is None:
        out.zero_()
        return

    numel = out.numel()
    if numel % 4 == 0:
        nv4 = numel // 4
        ctas = max(1, min(16, (nv4 + 255) // 256))
        fn(
            cutlass.Int64(out.data_ptr()),
            Int32(nv4),
            Int32(ctas),
            current_cuda_stream(),
        )
    else:
        out.zero_()


def run_sm120_cute_gate_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.float32,
    cfg: Sm120GateTileConfig | None = None,
    out: torch.Tensor | None = None,
    use_atomic_fp32: bool = False,
    use_coop_override: bool | None = None,
    zero_elim_override: str | None = None,
) -> torch.Tensor | None:
    """Execute SM120 CuTe-DSL Persistent TMA Cooperative / Turnstile Split-K BF16 GEMM.

    Returns `None` if CuTe-DSL is unavailable or constraints do not hold.
    """
    if not is_cutedsl_available("sm120_gate_gemm"):
        return None
    if (
        x.ndim != 2
        or weight.ndim != 2
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or out_dtype not in (torch.float32, torch.bfloat16)
        or not x.is_cuda
        or not weight.is_cuda
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or x.data_ptr() % 16 != 0
        or weight.data_ptr() % 16 != 0
    ):
        return None
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(weight.shape[0])
    if m == 0:
        return x.new_empty((0, n), dtype=out_dtype) if out is None else out
    if int(weight.shape[1]) != k:
        return None
    if cfg is None:
        cfg = select_sm120_gate_config(
            m, n, k, atomic_mode=bool(use_atomic_fp32 and out_dtype == torch.float32)
        )
    if k % cfg.tile_k != 0 or (k // cfg.tile_k) < cfg.split_k:
        return None
    if out is None:
        out = torch.empty((m, n), dtype=out_dtype, device=x.device)
    if out.dtype != out_dtype or not out.is_contiguous() or out.data_ptr() % 16 != 0:
        return None

    dev_idx = x.device.index or 0
    sm_cnt = _sm_count(dev_idx)
    grid_m_py = (m + cfg.tile_m - 1) // cfg.tile_m
    n_tiles_py = (n + cfg.tile_n - 1) // cfg.tile_n
    total_tiles_py = grid_m_py * n_tiles_py
    total_work_py = total_tiles_py * cfg.split_k
    max_ctas_py = sm_cnt * cfg.blocks_per_sm
    num_ctas_py = min(total_work_py, max_ctas_py)
    out_is_fp32 = out_dtype == torch.float32
    eff_atomic = bool(use_atomic_fp32 and out_is_fp32 and cfg.split_k > 1)
    if eff_atomic:
        use_coop = False
    elif use_coop_override is not None:
        use_coop = bool(use_coop_override and cfg.split_k > 1)
    else:
        use_coop = cfg.split_k > 1 and total_work_py <= sm_cnt
    eff_zero_elim = resolve_gate_zero_elim(
        eff_atomic,
        n=n,
        total_work=total_work_py,
        sm_count=sm_cnt,
        mode=zero_elim_override,
    )

    if cfg.split_k > 1 and not eff_atomic:
        needed_floats = total_work_py * cfg.tile_m * cfg.tile_n
        ws = ensure_gate_workspace(
            dev_idx,
            needed_partials_floats=needed_floats,
            needed_counters=total_tiles_py * COUNTER_STRIDE_INTS,
        )
        if ws is None:
            return None
        partials_t, counters_t = ws
        partials_view = partials_t[:needed_floats].view(
            total_work_py * cfg.tile_m, cfg.tile_n
        )
        partials_ptr_val = partials_t.data_ptr()
        counters_ptr_val = counters_t.data_ptr()
    else:
        dummy_floats = cfg.tile_m * cfg.tile_n
        need_counters = (
            total_tiles_py * COUNTER_STRIDE_INTS
            if eff_atomic and eff_zero_elim != "off"
            else COUNTER_STRIDE_INTS
        )
        ws = ensure_gate_workspace(
            dev_idx,
            needed_partials_floats=dummy_floats,
            needed_counters=need_counters,
        )
        if ws is None:
            return None
        partials_t, counters_t = ws
        partials_view = partials_t[:dummy_floats].view(cfg.tile_m, cfg.tile_n)
        partials_ptr_val = 0
        counters_ptr_val = (
            counters_t.data_ptr() if eff_atomic and eff_zero_elim != "off" else 0
        )

    from cutlass import Int32, Int64

    key = (n, k, out_is_fp32, cfg, use_coop, eff_atomic, eff_zero_elim)
    compiled = _cute_gate_compiled_cache.get(key)
    if compiled is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        compiled = _compile_sm120_cute_gate_kernel(
            n=n,
            k=k,
            out_is_fp32=out_is_fp32,
            cfg=cfg,
            use_coop=use_coop,
            eff_atomic=eff_atomic,
            atomic_zero_elim_mode=eff_zero_elim,
            x=x,
            weight=weight,
            out=out,
            partials_view=partials_view,
            partials_ptr_val=partials_ptr_val,
            counters_ptr_val=counters_ptr_val,
            m=m,
            grid_m_py=grid_m_py,
            num_ctas_py=num_ctas_py,
        )
        _cute_gate_compiled_cache[key] = compiled

    if eff_atomic and eff_zero_elim == "off":
        _run_zero_out_pdl(out)
    compiled(
        _to_cute_tensor(x, dynamic_m=True),
        _to_cute_tensor(weight, dynamic_m=False),
        _to_cute_tensor(out, dynamic_m=True),
        _to_cute_tensor(partials_view, dynamic_m=True),
        Int64(partials_ptr_val),
        Int64(out.data_ptr()),
        Int64(counters_ptr_val),
        Int32(m),
        Int32(grid_m_py),
        Int32(num_ctas_py),
        current_cuda_stream(),
    )
    return out


# ---------------------------------------------------------------------------
# Unified vLLM Dispatch Entry Point
# ---------------------------------------------------------------------------


def sm120_gate_gemm_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    out_is_fp32: bool = True,
    allow_ll_bf16: bool = False,
    mode: str | None = None,
) -> torch.Tensor:
    """Execute pure-BF16 SM120 gate/router projection (`FP32` or `BF16` output)."""
    out_dtype = torch.float32 if out_is_fp32 else x.dtype
    m = int(x.shape[0])
    n = int(weight.shape[0])
    k = int(weight.shape[1])
    if m == 0:
        return x.new_empty((0, n), dtype=out_dtype)
    if not x.is_contiguous():
        x = x.contiguous()

    eff_mode = gate_mode() if mode is None else mode
    if eff_mode == "atomic" and out_is_fp32:
        if cute_gate_shape_eligible(
            m,
            n,
            k,
            min_m=gate_min_m(n, k, atomic_mode=True),
            max_decode_m=gate_max_decode_m(atomic_mode=True),
        ):
            out = run_sm120_cute_gate_gemm(
                x,
                weight,
                out_dtype=out_dtype,
                use_atomic_fp32=True,
                use_coop_override=False,
            )
            if out is not None:
                return out

    # Preserve LLBf16SplitK strictly within its winning low-M cutoff (<=48 / <=64),
    # never routing M > 64 into ll_bf16_gemm when VLLM_SM120_GATE_GEMM_MIN_M > 64.
    if allow_ll_bf16 and m < _ll_bf16_cutoff(n, k):
        from .ll_bf16 import ll_bf16_gemm

        return ll_bf16_gemm(x, weight, output_dtype=out_dtype)

    if eff_mode == "cute":
        # Route strictly verified Decode COOP (M in [min_m, 384]) and Prefill TMA
        # (N > 128, M >= 3072); bypass Decode boundary M=385..3071 (e.g. M=704).
        if cute_gate_shape_eligible(m, n, k):
            out = run_sm120_cute_gate_gemm(x, weight, out_dtype=out_dtype)
            if out is not None:
                return out
    elif eff_mode == "cublaslt":
        if gate_min_m(n, k) <= m <= GATE_CUBLASLT_MAX_DECODE_M:
            out = run_sm120_cublaslt_gate_gemm(x, weight, out_dtype=out_dtype)
            if out is not None:
                return out
    elif eff_mode == "atomic":
        if cute_gate_shape_eligible(m, n, k):
            out = run_sm120_cute_gate_gemm(
                x,
                weight,
                out_dtype=out_dtype,
                use_atomic_fp32=False,
                use_coop_override=False,
            )
            if out is not None:
                return out

    # Clean pure-BF16 fallback (FP32 accumulation, zero quantization)
    if out_is_fp32:
        return torch.mm(x, weight.T, out_dtype=torch.float32)
    return torch.nn.functional.linear(x, weight)
