# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
"""D16 Pure-BF16 SM120 Target `lm_head` Acceleration (ZERO Quantization).

Marker: D16_SM120_PURE_BF16_LM_HEAD_V1

All computation strictly preserves pure BF16 inputs/weights/outputs with FP32
accumulation (`CUBLAS_COMPUTE_32F` / `MmaF16BF16Op(BF16, FP32)`). No weight or
activation quantization is ever performed.

Backends controlled by `VLLM_SM120_BF16_LMHEAD`:
  - `0`: disabled (stock vLLM dispatch).
  - `1`: pre-transposed contiguous NN weight `[K, N]` + cached cuBLASLt NN
         algo (falls back cleanly to `torch.mm(x, w_t)` during CG capture if
         uncached; delegates `2 <= M <= 16` to `LLBf16SplitK` when available).
  - `2`: SM120 CuTe-DSL Persistent TMA Pure-BF16 GEMM directly on `[N, K]`
         weight (0 extra VRAM, dynamic `M`, exact non-power-of-2 `tile_m=96`
         for `M=257..288` eliminating both `+33%..+42%` `cutlass_80` M-tile
         padding waste and the `11/188`-SM Wave-9 tail stall).
  - `3`: hybrid auto (`LLBf16SplitK` for `2 <= M <= 16`, tuned NN cuBLASLt
         for `M == 1` and `17 <= M <= 64`, SM120 CuTe-DSL Persistent TMA for
         `M > 64` with automatic fallback to NN cuBLASLt / `F.linear`).
"""

from __future__ import annotations

import ctypes
import functools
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

LM_HEAD_MIN_N = 8192
LM_HEAD_MIN_K = 2048
LL_BF16_MAX_M = 16
NN_ONLY_MAX_M = 64

# ---------------------------------------------------------------------------
# Pure-BF16 cuBLASLt NN/TN Runtime Engine (FP32 accumulation, CG-safe)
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
_CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING = 4
_CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION = 5
_CUBLASLT_ALGO_CONFIG_STAGES_ID = 6
_CUBLASLT_ALGO_CAP_TILE_IDS = 1
_CUBLASLT_ALGO_CAP_SPLITK_SUPPORT = 2
_CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK = 3
_CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT = 4
_CUBLASLT_ALGO_CAP_STAGES_IDS = 12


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
class _CachedCublasLtPlan:
    algo: _CublasLtMatmulAlgo
    workspace_size: int
    algo_id: int
    tile_id: int
    splitk: int
    stages: int


class _CublasLtBf16Engine:
    """Persistent per-device cuBLASLt handle + workspace + per-shape algo cache.

    100% CUDA Graph safe once a shape's plan is cached before capture.
    """

    def __init__(self, device_index: int, workspace_mb: int = 32) -> None:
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
        self._plans: dict[tuple[int, int, int, bool], _CachedCublasLtPlan | None] = {}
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
        self, m: int, n: int, k: int, transpose_b: bool
    ) -> tuple[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]:
        key = (m, n, k, transpose_b)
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
        trans_a = ctypes.c_int32(_CUBLAS_OP_T if transpose_b else _CUBLAS_OP_N)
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
        a_desc = ctypes.c_void_p()
        b_desc = ctypes.c_void_p()
        c_desc = ctypes.c_void_p()
        if transpose_b:
            assert (
                lib.cublasLtMatrixLayoutCreate(
                    ctypes.byref(a_desc), _CUDA_R_16BF, k, n, k
                )
                == 0
            )
        else:
            assert (
                lib.cublasLtMatrixLayoutCreate(
                    ctypes.byref(a_desc), _CUDA_R_16BF, n, k, n
                )
                == 0
            )
        assert (
            lib.cublasLtMatrixLayoutCreate(ctypes.byref(b_desc), _CUDA_R_16BF, k, m, k)
            == 0
        )
        assert (
            lib.cublasLtMatrixLayoutCreate(ctypes.byref(c_desc), _CUDA_R_16BF, n, m, n)
            == 0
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
                ctypes.c_void_p(self._workspace.data_ptr()),
                ctypes.c_size_t(ws_size),
                ctypes.c_void_p(stream_ptr),
            )
        )

    def _select_plan(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        *,
        transpose_b: bool,
        autotune: bool,
        max_heuristics: int = 32,
    ) -> _CachedCublasLtPlan | None:
        m, k = int(x.shape[0]), int(x.shape[1])
        n = int(w.shape[0] if transpose_b else w.shape[1])
        op_desc, a_desc, b_desc, c_desc = self._get_descs(m, n, k, transpose_b)
        lib = self._lib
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

            candidates: list[_CachedCublasLtPlan] = []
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
                    _CachedCublasLtPlan(
                        algo=algo,
                        workspace_size=int(r.workspaceSize),
                        algo_id=self._get_algo_i32(algo, _CUBLASLT_ALGO_CONFIG_ID),
                        tile_id=self._get_algo_i32(algo, _CUBLASLT_ALGO_CONFIG_TILE_ID),
                        splitk=self._get_algo_i32(
                            algo, _CUBLASLT_ALGO_CONFIG_SPLITK_NUM
                        ),
                        stages=self._get_algo_i32(
                            algo, _CUBLASLT_ALGO_CONFIG_STAGES_ID
                        ),
                    )
                )
            if not candidates:
                return None

            if not autotune:
                # On SM120 for M in (256, 320] (e.g. Track 1A M=270..288,
                # N=129280), heuristic rank 0 picks tile_id=24 (256x128 -> 3
                # M-tiles = 384 rows + 11-CTA Wave-9 stall), while tile_id=21
                # (256x64, splitk=1) saves ~130-165 us. Prefer tile_id=21 when
                # available in that cliff window; otherwise trust rank 0.
                if 256 < m <= 320 and n >= 65536:
                    for cand in candidates:
                        if cand.tile_id == 21 and cand.splitk == 1:
                            return cand
                return candidates[0]

            # Timed autotune across heuristic candidates (never called during CG).
            out_tmp = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            stream_ptr = torch.cuda.current_stream().cuda_stream
            best_plan: _CachedCublasLtPlan | None = None
            best_us = float("inf")
            for cand in candidates[:16]:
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
                s_evs = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
                e_evs = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
                for j in range(5):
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
        transpose_b: bool,
        autotune: bool = False,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        m, k = int(x.shape[0]), int(x.shape[1])
        n = int(w.shape[0] if transpose_b else w.shape[1])
        key = (m, n, k, transpose_b)
        if key not in self._plans:
            if torch.cuda.is_current_stream_capturing():
                return None
            self._plans[key] = self._select_plan(
                x, w, transpose_b=transpose_b, autotune=autotune
            )
        plan = self._plans[key]
        if plan is None:
            return None
        op_desc, a_desc, b_desc, c_desc = self._get_descs(m, n, k, transpose_b)
        if out is None:
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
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


_cublaslt_engines: dict[int, _CublasLtBf16Engine | None] = {}


def _get_cublaslt_engine(device_index: int) -> _CublasLtBf16Engine | None:
    if device_index not in _cublaslt_engines:
        try:
            _cublaslt_engines[device_index] = _CublasLtBf16Engine(device_index)
        except Exception as exc:
            logger.warning_once(
                "D16 cuBLASLt BF16 engine init failed (%s); falling back to torch.mm",
                exc,
            )
            _cublaslt_engines[device_index] = None
    return _cublaslt_engines[device_index]


# ---------------------------------------------------------------------------
# SM120 CuTe-DSL Persistent TMA Pure-BF16 GEMM (ZERO Quantization, 0 Extra VRAM)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Sm120Bf16TileConfig:
    tile_m: int
    tile_n: int
    tile_k: int
    warp_m: int
    warp_n: int
    num_stages: int
    blocks_per_sm: int = 1
    evict_b_first: bool = False
    autovec_epilogue: bool = True

    @property
    def num_compute_warps(self) -> int:
        return self.warp_m * self.warp_n

    @property
    def producer_warp(self) -> int:
        return self.num_compute_warps

    @property
    def num_threads(self) -> int:
        return (self.num_compute_warps + 1) * 32


# Curated SM120 pure-BF16 TMA tiles (software-pipelined `sm120_mma_tma.hpp`
# mainloop + `NamedBarrier` before `consumer_release` + `evict_first` on B):
#   - `144x128x32_w3x4_s5_ev`: ZERO M-pad & ZERO N-pad at M=288 (2x144=288,
#     129280/128=1010, 2.3% wave tail, 12 compute warps = 3/scheduler, 85 KiB).
#   - `96x192x32_w2x4_s5_ev`: 3x96=288, 8 compute warps = 2/scheduler, 90 KiB.
#   - `144x192x32_w3x4_s4_ev`: exact M-tile for M=144 (1x144), M=385..432
#     (3x144=432, e.g. B=68 M=408 -> -25% tiles vs 4x128), and M=513..576
#     (4x144=576, e.g. M=536/576 -> -20% tiles vs 5x128); 12 compute warps, 84 KiB.
#   - `96x128x32_w2x4_s6_ev`: exact for M=96, 192 (6 TMA stages, 84 KiB).
#   - `128x128x32_w4x4_s5_ev`: exact for M=240, 256 (16 compute warps, 80 KiB).
#   - `160x128x32_w2x4_s4_ev`: exact for M=312..320 (2x160=320, 72 KiB).
#   - `112x128x32_w1x8_s5_ev`: exact for M=336 (3x112=336, 8 warps, 75 KiB).
#   - `128x192x32_w4x3_s4_ev`: exact for M=384+ (12 compute warps, 80 KiB).
#   - `64x192x32_w2x4_s4_ev`: beats both TN and NN for M <= 64 (1 M-tile, 64 KiB).
TILE_144x128x32_W3x4_S5_EV = Sm120Bf16TileConfig(144, 128, 32, 3, 4, 5, 1, True, True)
TILE_96x192x32_W2x4_S5_EV = Sm120Bf16TileConfig(96, 192, 32, 2, 4, 5, 1, True, True)
TILE_144x192x32_W3x4_S4_EV = Sm120Bf16TileConfig(144, 192, 32, 3, 4, 4, 1, True, True)
TILE_96x128x32_W2x4_S6_EV = Sm120Bf16TileConfig(96, 128, 32, 2, 4, 6, 1, True, True)
TILE_128x128x32_W4x4_S5_EV = Sm120Bf16TileConfig(128, 128, 32, 4, 4, 5, 1, True, True)
TILE_160x128x32_W2x4_S4_EV = Sm120Bf16TileConfig(160, 128, 32, 2, 4, 4, 1, True, True)
TILE_112x128x32_W1x8_S5_EV = Sm120Bf16TileConfig(112, 128, 32, 1, 8, 5, 1, True, True)
TILE_128x192x32_W4x3_S4_EV = Sm120Bf16TileConfig(128, 192, 32, 4, 3, 4, 1, True, True)
TILE_64x192x32_W2x4_S4_EV = Sm120Bf16TileConfig(64, 192, 32, 2, 4, 4, 1, True, True)
TILE_96x128x64_S3 = Sm120Bf16TileConfig(96, 128, 64, 2, 4, 3, 1, True, True)
TILE_128x128x64_S3 = Sm120Bf16TileConfig(128, 128, 64, 4, 2, 3, 1, True, True)
TILE_64x128x64_S3_EVICT = Sm120Bf16TileConfig(64, 128, 64, 2, 2, 3, 1, True, True)


def select_sm120_bf16_tile(m: int, n: int, k: int) -> Sm120Bf16TileConfig:
    """Pick the lowest-waste pure-BF16 SM120 TMA tile for runtime row count M."""
    del k
    if m <= 64:
        return TILE_64x192x32_W2x4_S4_EV if n >= 192 else TILE_64x128x64_S3_EVICT
    if m <= 96:
        return TILE_96x128x32_W2x4_S6_EV
    if m <= 144:
        return TILE_144x192x32_W3x4_S4_EV if n >= 192 else TILE_144x128x32_W3x4_S5_EV
    if m <= 192:
        return TILE_96x128x32_W2x4_S6_EV
    if m <= 256:
        return TILE_128x128x32_W4x4_S5_EV
    if m <= 288:
        # Exact Track 1A sweet spot: M=270, 273, 288 -> 2 tiles of 144 = 288!
        return TILE_144x128x32_W3x4_S5_EV
    if m <= 320:
        # M=312 -> 2 tiles of 160 = 320 (2.6% pad vs 23% pad for tile_m=128)
        return TILE_160x128x32_W2x4_S4_EV
    if m <= 336:
        # M=336 -> 3 tiles of 112 = 336 (0% pad)
        return TILE_112x128x32_W1x8_S5_EV
    if 385 <= m <= 432 or 513 <= m <= 576:
        # M=408 -> 3x144=432 (vs 4x128=512, -25% tiles); M=536/576 -> 4x144=576
        # (vs 5x128=640, -20% tiles). Reuses the already-warmed 144x192 kernel.
        return (
            TILE_144x192x32_W3x4_S4_EV if n >= 192 else TILE_144x128x32_W3x4_S5_EV
        )
    return TILE_128x192x32_W4x3_S4_EV


def _build_sm120_bf16_kernel_cls():
    """Lazily define `Sm120Bf16LmHeadKernel` so importing this module on
    CPU-only / non-CuTe-DSL hosts stays fast and clean."""
    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils.hopper_helpers as sm90_utils_basic
    from cuda.bindings.driver import CUstream
    from cutlass import Float32, Int32, Int64, const_expr
    from cutlass.cute.nvgpu import cpasync, warp, warpgroup
    from cutlass.tensor_utils import LayoutEnum

    # Expose lazy imports in module globals so Python 3.14 `inspect.signature`
    # (`from __future__ import annotations`) can resolve `@cute.jit` / `@cute.kernel`
    # type annotations cleanly during `cute.compile(...)`.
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
            "const_expr": const_expr,
            "cpasync": cpasync,
            "warp": warp,
            "warpgroup": warpgroup,
            "LayoutEnum": LayoutEnum,
        }
    )

    def _assume_tma_aligned(tensor):
        row_stride = tensor.stride[0]
        if not isinstance(row_stride, int):
            row_stride = cute.assume(row_stride, divby=8)
        return cute.make_tensor(
            tensor.iterator, cute.make_layout(tensor.shape, stride=(row_stride, 1))
        )

    class Sm120Bf16LmHeadKernel:
        """SM120 Persistent TMA Pure-BF16 GEMM (`mma.sync.m16n8k16`, FP32 acc).

        Computes `out[M, N] = x[M, K] @ w[N, K]^T` directly on `[N, K]` row-major
        weights (0 extra VRAM), using persistent CTAs in M-inner / N-outer L2
        swizzle order so adjacent SMs share each weight tile in SM120's 128 MiB
        L2 cache while eliminating wave-tail stalls.
        """

        buffer_align_bytes = 1024

        def __init__(self, n: int, k: int, cfg: Sm120Bf16TileConfig) -> None:
            self.n = int(n)
            self.k = int(k)
            self.cfg = cfg
            self.tile_m = cfg.tile_m
            self.tile_n = cfg.tile_n
            self.tile_k = cfg.tile_k
            self.warp_m = cfg.warp_m
            self.warp_n = cfg.warp_n
            self.num_compute_warps = cfg.num_compute_warps
            self.producer_warp = cfg.producer_warp
            self.num_threads = cfg.num_threads
            self.num_stages = cfg.num_stages
            self.blocks_per_sm = cfg.blocks_per_sm
            self.evict_b_first = cfg.evict_b_first
            self.autovec_epilogue = cfg.autovec_epilogue
            if self.k % self.tile_k != 0:
                raise ValueError(
                    f"K={self.k} must be divisible by tile_k={self.tile_k}"
                )
            self.k_tiles = self.k // self.tile_k
            self.n_tiles = (self.n + self.tile_n - 1) // self.tile_n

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
        def __call__(
            self,
            source: cute.Tensor,
            weight: cute.Tensor,
            output: cute.Tensor,
            num_tokens: Int32,
            grid_m: Int32,
            num_ctas: Int32,
            stream: CUstream,
        ):
            if const_expr(source.element_type != cutlass.BFloat16):
                raise TypeError("source must be BFloat16")
            if const_expr(weight.element_type != cutlass.BFloat16):
                raise TypeError("weight must be BFloat16")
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
            )

        @cute.kernel
        def kernel(
            self,
            source: cute.Tensor,
            weight: cute.Tensor,
            output: cute.Tensor,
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

            if warp_idx == 0:
                cpasync.prefetch_descriptor(tma_atom_A)
                cpasync.prefetch_descriptor(tma_atom_B)

            smem = cutlass.memory.SmemAllocator()
            storage = smem.allocate(SharedStorage)
            sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
            sB = storage.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)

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

                tile_idx = cta_id
                while tile_idx < total_tiles:
                    # M-inner, N-outer L2 swizzle: adjacent SMs run all M-tiles
                    # of the same N-tile in lockstep to share weight B in L2.
                    n_tile = tile_idx // grid_m
                    m_tile = tile_idx - n_tile * grid_m
                    acc.fill(0.0)

                    # Software-pipelined SM120 mainloop (mirrors CUTLASS
                    # `sm120_mma_tma.hpp`): overlaps cross-k_tile `ldmatrix`
                    # and `NamedBarrier` + `consumer_release` with the final
                    # `mma.sync` of each k_tile, eliminating generic-to-async
                    # SMEM races on SM120 while keeping Tensor Cores >80% busy.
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

                    for _k_tile in cutlass.range(self.k_tiles - 1, unroll_full=False):
                        for k_blk in cutlass.range_constexpr(k_blocks):
                            k_next = 0 if k_blk == k_blocks - 1 else k_blk + 1
                            if const_expr(k_blk == k_blocks - 1):
                                cute.arch.barrier(
                                    barrier_id=1,
                                    number_of_threads=self.num_compute_warps * 32,
                                )
                                load_pipeline.consumer_release(consumer_state)
                                consumer_state.advance()
                                load_pipeline.consumer_wait(consumer_state)
                                stage_idx = consumer_state.index
                            cute.copy(
                                smem_thr_copy_A,
                                tSsA[None, None, k_next, stage_idx],
                                tSrA[None, None, k_next],
                            )
                            cute.copy(
                                smem_thr_copy_B,
                                tSsB[None, None, k_next, stage_idx],
                                tSrB[None, None, k_next],
                            )
                            cute.gemm(
                                thr_mma,
                                acc,
                                tCrA[None, None, k_blk],
                                tCrB[None, None, k_blk],
                                acc,
                            )

                    # Final k_tile
                    for k_blk in cutlass.range_constexpr(k_blocks):
                        if const_expr(k_blk == k_blocks - 1):
                            cute.arch.barrier(
                                barrier_id=1,
                                number_of_threads=self.num_compute_warps * 32,
                            )
                            load_pipeline.consumer_release(consumer_state)
                            consumer_state.advance()
                        else:
                            cute.copy(
                                smem_thr_copy_A,
                                tSsA[None, None, k_blk + 1, stage_idx],
                                tSrA[None, None, k_blk + 1],
                            )
                            cute.copy(
                                smem_thr_copy_B,
                                tSsB[None, None, k_blk + 1, stage_idx],
                                tSrB[None, None, k_blk + 1],
                            )
                        cute.gemm(
                            thr_mma,
                            acc,
                            tCrA[None, None, k_blk],
                            tCrB[None, None, k_blk],
                            acc,
                        )

                    full_m = (m_tile + Int32(1)) * Int32(self.tile_m) <= num_tokens
                    full_n = (n_tile + Int32(1)) * Int32(self.tile_n) <= Int32(self.n)
                    if const_expr(self.autovec_epilogue):
                        if full_m and full_n:
                            rC = cute.make_rmem_tensor_like(acc, cutlass.BFloat16)
                            rC.store(acc.load().to(cutlass.BFloat16))
                            gC = cute.local_tile(
                                output,
                                (self.tile_m, self.tile_n),
                                (m_tile, n_tile),
                            )
                            tCgC = thr_mma.partition_C(gC)
                            cute.autovec_copy(rC, tCgC)
                        else:
                            for index in cutlass.range_constexpr(cute.size(acc)):
                                coord = coordinates[index]
                                token = m_tile * Int32(self.tile_m) + coord[0]
                                column = n_tile * Int32(self.tile_n) + coord[1]
                                if token < num_tokens and column < Int32(self.n):
                                    output[Int64(token), Int64(column)] = acc[index].to(
                                        cutlass.BFloat16
                                    )
                    else:
                        for index in cutlass.range_constexpr(cute.size(acc)):
                            coord = coordinates[index]
                            token = m_tile * Int32(self.tile_m) + coord[0]
                            column = n_tile * Int32(self.tile_n) + coord[1]
                            if token < num_tokens and column < Int32(self.n):
                                output[Int64(token), Int64(column)] = acc[index].to(
                                    cutlass.BFloat16
                                )
                    tile_idx = tile_idx + num_ctas

            elif warp_idx == Int32(self.producer_warp):
                producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer,
                    self.num_stages,
                )
                tile_idx = cta_id
                while tile_idx < total_tiles:
                    n_tile = tile_idx // grid_m
                    m_tile = tile_idx - n_tile * grid_m
                    for k_tile in cutlass.range(self.k_tiles, unroll_full=False):
                        load_pipeline.producer_acquire(producer_state)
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
                    tile_idx = tile_idx + num_ctas
                load_pipeline.producer_tail(producer_state)

    return Sm120Bf16LmHeadKernel


_cute_kernel_cls: Any = None
_cute_compiled_cache: dict[tuple[int, int, Sm120Bf16TileConfig], Any] = {}
_sm_count_cache: dict[int, int] = {}
_lmhead_registered_layers: list[tuple[weakref.ref[torch.nn.Module], int]] = []
_lmhead_registered_shapes: set[tuple[int, int, int, int]] = set()


def bf16_lm_head_tile_configs(
    n: int, k: int, mode: int
) -> list[tuple[int, Sm120Bf16TileConfig]]:
    """Return deduplicated `(rep_m, Sm120Bf16TileConfig)` entries reachable by
    `bf16_lm_head_forward` for `(n, k, mode)`."""
    if mode not in (2, 3):
        return []
    rep_ms = (
        (32, 96, 144, 192, 256, 288, 320, 336, 384)
        if mode == 2
        else (96, 144, 192, 256, 288, 320, 336, 384)
    )
    configs: list[tuple[int, Sm120Bf16TileConfig]] = []
    seen: set[Sm120Bf16TileConfig] = set()
    for rep_m in rep_ms:
        cfg = select_sm120_bf16_tile(rep_m, n, k)
        if cfg in seen or k % cfg.tile_k != 0:
            continue
        seen.add(cfg)
        configs.append((rep_m, cfg))
    return configs


def register_bf16_lm_head_layer(layer: torch.nn.Module, mode: int) -> None:
    """Register a prepared LM head layer for startup CuTe-DSL tile warmup."""
    weight = getattr(layer, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        return
    n, k = int(weight.shape[0]), int(weight.shape[1])
    dev_idx = int(weight.device.index or 0) if weight.is_cuda else -1
    _lmhead_registered_shapes.add((dev_idx, n, k, int(mode)))
    for ref, existing_mode in _lmhead_registered_layers:
        if ref() is layer and existing_mode == mode:
            return
    _lmhead_registered_layers.append((weakref.ref(layer), int(mode)))


def warm_bf16_lm_head() -> int:
    """Pre-compile every reachable `Sm120Bf16LmHeadKernel` tile config so
    live decode steps never trigger CuTe-DSL JIT compilation."""
    if not envs.VLLM_SM120_BF16_LMHEAD_WARMUP:
        return 0
    if not is_cutedsl_available("sm120_bf16_lmhead"):
        return 0

    targets: dict[tuple[int, int, int, int], torch.Tensor | None] = {}
    alive_refs: list[tuple[weakref.ref[torch.nn.Module], int]] = []
    for ref, mode in _lmhead_registered_layers:
        layer = ref()
        if layer is None:
            continue
        alive_refs.append((ref, mode))
        weight = getattr(layer, "weight", None)
        if (
            isinstance(weight, torch.Tensor)
            and weight.ndim == 2
            and weight.dtype == torch.bfloat16
            and weight.is_cuda
            and weight.is_contiguous()
        ):
            key = (
                int(weight.device.index or 0),
                int(weight.shape[0]),
                int(weight.shape[1]),
                int(mode),
            )
            targets[key] = weight
    _lmhead_registered_layers[:] = alive_refs

    for shape_key in _lmhead_registered_shapes:
        if shape_key[0] >= 0 and shape_key not in targets:
            targets[shape_key] = None

    compiled = 0
    for (dev_idx, n, k, mode), weight in targets.items():
        configs = bf16_lm_head_tile_configs(n, k, mode)
        missing = [
            (rep_m, cfg)
            for rep_m, cfg in configs
            if (n, k, cfg) not in _cute_compiled_cache
        ]
        if not missing:
            continue
        device = torch.device("cuda", dev_idx)
        max_m = max(rep_m for rep_m, _ in missing)
        w_buf = (
            weight
            if weight is not None
            else torch.empty((n, k), dtype=torch.bfloat16, device=device)
        )
        x_buf = torch.zeros((max_m, k), dtype=torch.bfloat16, device=device)
        out_buf = torch.empty((max_m, n), dtype=torch.bfloat16, device=device)
        try:
            from vllm.model_executor.warmup.scheduler import (
                schedule_warmup_items_for_rank,
            )

            ordered_missing = schedule_warmup_items_for_rank(missing)
        except Exception:
            ordered_missing = missing
        for rep_m, cfg in ordered_missing:
            if (n, k, cfg) in _cute_compiled_cache:
                continue
            res = run_sm120_cute_bf16_lmhead(
                x_buf[:rep_m], w_buf, out=out_buf[:rep_m], cfg=cfg
            )
            if res is not None:
                compiled += 1
        del x_buf, out_buf
        if weight is None:
            del w_buf
    return compiled


def _sm_count(device_index: int) -> int:
    if device_index not in _sm_count_cache:
        _sm_count_cache[device_index] = int(
            torch.cuda.get_device_properties(device_index).multi_processor_count
        )
    return _sm_count_cache[device_index]


def _to_cute_bf16_tensor(t: torch.Tensor, *, dynamic_m: bool):
    import cutlass
    from cutlass.cute.runtime import from_dlpack

    ct = from_dlpack(t.detach(), assumed_align=16)
    ct.element_type = cutlass.BFloat16
    if dynamic_m:
        ct = ct.mark_layout_dynamic(leading_dim=1)
        ct.element_type = cutlass.BFloat16
    return ct


def run_sm120_cute_bf16_lmhead(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    cfg: Sm120Bf16TileConfig | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Execute SM120 CuTe-DSL Persistent TMA Pure-BF16 GEMM (`x @ weight.T`).

    Returns `None` if CuTe-DSL is unavailable or constraints do not hold.
    """
    global _cute_kernel_cls
    if not is_cutedsl_available("sm120_bf16_lmhead"):
        return None
    if (
        x.ndim != 2
        or weight.ndim != 2
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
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
        return x.new_empty((0, n)) if out is None else out
    if int(weight.shape[1]) != k:
        return None
    if cfg is None:
        cfg = select_sm120_bf16_tile(m, n, k)
    if k % cfg.tile_k != 0:
        return None
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if not out.is_contiguous() or out.data_ptr() % 16 != 0:
        return None

    import cutlass.cute as cute
    from cutlass import Int32

    key = (n, k, cfg)
    compiled = _cute_compiled_cache.get(key)
    if compiled is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        if _cute_kernel_cls is None:
            _cute_kernel_cls = _build_sm120_bf16_kernel_cls()
        kernel_obj = _cute_kernel_cls(n, k, cfg)
        grid_m_py = (m + cfg.tile_m - 1) // cfg.tile_m
        total_tiles_py = grid_m_py * ((n + cfg.tile_n - 1) // cfg.tile_n)
        max_ctas_py = _sm_count(x.device.index or 0) * cfg.blocks_per_sm
        num_ctas_py = min(total_tiles_py, max_ctas_py)
        compiled = cute.compile(
            kernel_obj,
            _to_cute_bf16_tensor(x, dynamic_m=True),
            _to_cute_bf16_tensor(weight, dynamic_m=False),
            _to_cute_bf16_tensor(out, dynamic_m=True),
            Int32(m),
            Int32(grid_m_py),
            Int32(num_ctas_py),
            current_cuda_stream(),
        )
        _cute_compiled_cache[key] = compiled

    grid_m_py = (m + cfg.tile_m - 1) // cfg.tile_m
    total_tiles_py = grid_m_py * ((n + cfg.tile_n - 1) // cfg.tile_n)
    max_ctas_py = _sm_count(x.device.index or 0) * cfg.blocks_per_sm
    num_ctas_py = min(total_tiles_py, max_ctas_py)
    compiled(
        _to_cute_bf16_tensor(x, dynamic_m=True),
        _to_cute_bf16_tensor(weight, dynamic_m=False),
        _to_cute_bf16_tensor(out, dynamic_m=True),
        Int32(m),
        Int32(grid_m_py),
        Int32(num_ctas_py),
        current_cuda_stream(),
    )
    return out


# ---------------------------------------------------------------------------
# Unified vLLM Dispatch Entry Points
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def lmhead_mode() -> int:
    val = envs.VLLM_SM120_BF16_LMHEAD
    return val if val in (0, 1, 2, 3) else 0


def lmhead_autotune_enabled() -> bool:
    return envs.VLLM_SM120_BF16_LMHEAD_AUTOTUNE


def supports_bf16_lm_head(k: int, n: int) -> bool:
    return (
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
        and n >= LM_HEAD_MIN_N
        and k >= LM_HEAD_MIN_K
        and k % 64 == 0
    )


def prepare_bf16_lm_head(layer: torch.nn.Module) -> bool:
    """Attach D16 pure-BF16 LM head state onto `layer` after weight loading."""
    mode = lmhead_mode()
    if mode == 0:
        return False
    weight = getattr(layer, "weight", None)
    if (
        not isinstance(weight, torch.Tensor)
        or weight.ndim != 2
        or weight.dtype != torch.bfloat16
        or not weight.is_cuda
        or getattr(layer, "bias", None) is not None
    ):
        return False
    n, k = int(weight.shape[0]), int(weight.shape[1])
    if not supports_bf16_lm_head(k, n):
        return False

    layer.use_bf16_lm_head = True
    layer._bf16_mode = mode
    # Modes 1 and 3 use pre-transposed contiguous NN weight [K, N].
    # Mode 2 (CuTe-DSL TMA) reads [N, K] directly with ZERO extra VRAM.
    if mode in (1, 3):
        w_t = weight.detach().t().contiguous()
        layer._weight_t = w_t
        replace_w = envs.VLLM_SM120_BF16_LMHEAD_REPLACE_WEIGHT
        if mode == 1 and replace_w:
            # Drop the [N, K] backing storage via a zero-copy transposed view;
            # weight.shape stays (N, K) and F.linear/torch.mm both hit NN.
            layer.weight = torch.nn.Parameter(w_t.t(), requires_grad=False)
            layer.use_ll_bf16_lm_head = False
    else:
        layer._weight_t = None

    register_bf16_lm_head_layer(layer, mode)
    logger.info_once(
        "D16 pure-BF16 SM120 lm_head enabled (mode=%d, shape=%dx%d, extra_nn=%s).",
        mode,
        n,
        k,
        layer._weight_t is not None,
    )
    return True


def bf16_lm_head_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_t: torch.Tensor | None = None,
    mode: int | None = None,
) -> torch.Tensor:
    """Execute pure-BF16 LM head projection with FP32 accumulation."""
    eff_mode = lmhead_mode() if mode is None else int(mode)
    m = int(x.shape[0])
    if m == 0:
        return x.new_empty((0, weight.shape[0]))
    if not x.is_contiguous():
        x = x.contiguous()

    # Keep SM120 LLBf16SplitK for 2 <= M <= 16 (already 95.33% DRAM%, 875 us).
    if 2 <= m <= LL_BF16_MAX_M and weight.is_contiguous():
        from .ll_bf16 import low_batch_bf16_lm_head

        out_ll = low_batch_bf16_lm_head(x, weight, x.dtype)
        if out_ll is not None:
            return out_ll

    # Mode 2 (always CuTe-DSL for M > 16) or Mode 3 (CuTe-DSL for M > 64)
    if (eff_mode == 2 and m > LL_BF16_MAX_M) or (eff_mode == 3 and m > NN_ONLY_MAX_M):
        if weight.is_contiguous():
            out_cute = run_sm120_cute_bf16_lmhead(x, weight)
            if out_cute is not None:
                return out_cute

    # Mode 1 / Mode 3 low-M / fallback: pre-transposed contiguous NN cuBLASLt
    if weight_t is not None and weight_t.is_contiguous():
        eng = _get_cublaslt_engine(x.device.index or 0)
        if eng is not None:
            out_lt = eng.matmul(
                x,
                weight_t,
                transpose_b=False,
                autotune=lmhead_autotune_enabled(),
            )
            if out_lt is not None:
                return out_lt
        return torch.mm(x, weight_t)

    # Pure-BF16 fallback (never quantizes)
    return torch.nn.functional.linear(x, weight)
