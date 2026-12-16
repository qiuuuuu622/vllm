# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-runnable unit tests for SM120 pure-BF16 LM head tile selection
(`M=408/536/576` -> `TILE_144x192`) and CUDA Graph logits buffer cap (128 MiB).
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_LMHEAD_PATH = (
    _REPO_ROOT / "vllm/model_executor/kernels/linear/cute_dsl/sm120_bf16_lmhead.py"
)
_CG_UTILS_PATH = _REPO_ROOT / "vllm/v1/worker/gpu/cudagraph_utils.py"


def _load_sm120_bf16_lmhead():
    """Import `sm120_bf16_lmhead` directly, installing minimal stubs on
    torch-free CPU hosts so pure tile-selection logic runs anywhere."""
    try:
        from vllm.model_executor.kernels.linear.cute_dsl import (
            sm120_bf16_lmhead as mod,
        )

        return mod
    except ModuleNotFoundError:
        pass

    saved: dict[str, types.ModuleType | None] = {}

    def _stub(name: str, **attrs) -> types.ModuleType:
        saved.setdefault(name, sys.modules.get(name))
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m
        return m

    _stub(
        "torch",
        Tensor=object,
        nn=types.SimpleNamespace(Module=object, Parameter=object),
        bfloat16="bf16",
        uint8="u8",
    )
    _stub("vllm")
    _stub(
        "vllm.envs",
        VLLM_SM120_BF16_LMHEAD=2,
        VLLM_SM120_BF16_LMHEAD_AUTOTUNE=False,
        VLLM_SM120_BF16_LMHEAD_WARMUP=True,
        VLLM_SM120_BF16_LMHEAD_REPLACE_WEIGHT=False,
    )
    _stub("vllm.logger", init_logger=lambda name: types.SimpleNamespace())
    _stub("vllm.platforms", current_platform=types.SimpleNamespace())
    pkg_name = "vllm.model_executor.kernels.linear.cute_dsl"
    _stub("vllm.model_executor")
    _stub("vllm.model_executor.kernels")
    _stub("vllm.model_executor.kernels.linear")
    pkg = _stub(pkg_name)
    pkg.__path__ = [str(_LMHEAD_PATH.parent)]
    _stub(
        f"{pkg_name}._ll_router_common",
        current_cuda_stream=lambda: None,
        is_cutedsl_available=lambda *a, **kw: False,
    )

    mod_name = f"{pkg_name}.sm120_bf16_lmhead"
    saved.setdefault(mod_name, sys.modules.get(mod_name))
    try:
        spec = importlib.util.spec_from_file_location(mod_name, _LMHEAD_PATH)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        for name, orig in saved.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig


_LMHEAD = _load_sm120_bf16_lmhead()


def _eval_int_expr(node: ast.AST) -> int:
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.LShift):
        return _eval_int_expr(node.left) << _eval_int_expr(node.right)
    raise ValueError(f"Unsupported constant expression: {ast.dump(node)}")


def _read_captured_logits_max_bytes() -> int:
    try:
        from vllm.v1.worker.gpu import cudagraph_utils

        return int(cudagraph_utils.CAPTURED_LOGITS_MAX_BYTES)
    except ModuleNotFoundError:
        tree = ast.parse(_CG_UTILS_PATH.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if (
                        isinstance(target, ast.Name)
                        and target.id == "CAPTURED_LOGITS_MAX_BYTES"
                    ):
                        return _eval_int_expr(node.value)
        raise AssertionError("CAPTURED_LOGITS_MAX_BYTES not found") from None


@pytest.mark.parametrize(
    ("m", "expected_tile"),
    [
        (32, _LMHEAD.TILE_64x192x32_W2x4_S4_EV),
        (64, _LMHEAD.TILE_64x192x32_W2x4_S4_EV),
        (96, _LMHEAD.TILE_96x128x32_W2x4_S6_EV),
        (144, _LMHEAD.TILE_144x192x32_W3x4_S4_EV),
        (192, _LMHEAD.TILE_96x128x32_W2x4_S6_EV),
        (256, _LMHEAD.TILE_128x128x32_W4x4_S5_EV),
        (288, _LMHEAD.TILE_144x128x32_W3x4_S5_EV),
        (320, _LMHEAD.TILE_160x128x32_W2x4_S4_EV),
        (336, _LMHEAD.TILE_112x128x32_W1x8_S5_EV),
        # [337..384]: 3x128=384 beats 3x144=432
        (337, _LMHEAD.TILE_128x192x32_W4x3_S4_EV),
        (384, _LMHEAD.TILE_128x192x32_W4x3_S4_EV),
        # [385..432]: 3x144=432 beats 4x128=512 (-25% tiles for B=68 M=408)
        (385, _LMHEAD.TILE_144x192x32_W3x4_S4_EV),
        (408, _LMHEAD.TILE_144x192x32_W3x4_S4_EV),
        (432, _LMHEAD.TILE_144x192x32_W3x4_S4_EV),
        # [433..512]: 4x128=512 beats 4x144=576
        (433, _LMHEAD.TILE_128x192x32_W4x3_S4_EV),
        (448, _LMHEAD.TILE_128x192x32_W4x3_S4_EV),
        (512, _LMHEAD.TILE_128x192x32_W4x3_S4_EV),
        # [513..576]: 4x144=576 beats 5x128=640 (-20% tiles for M=536/576)
        (513, _LMHEAD.TILE_144x192x32_W3x4_S4_EV),
        (536, _LMHEAD.TILE_144x192x32_W3x4_S4_EV),
        (576, _LMHEAD.TILE_144x192x32_W3x4_S4_EV),
        # [577+]: keep 128x192
        (577, _LMHEAD.TILE_128x192x32_W4x3_S4_EV),
        (640, _LMHEAD.TILE_128x192x32_W4x3_S4_EV),
        (1024, _LMHEAD.TILE_128x192x32_W4x3_S4_EV),
    ],
)
def test_select_sm120_bf16_tile_b68_and_boundary_windows(m: int, expected_tile) -> None:
    cfg = _LMHEAD.select_sm120_bf16_tile(m, n=129280, k=5120)
    assert cfg == expected_tile


def test_select_sm120_bf16_tile_narrow_n_fallback_and_hw_invariants() -> None:
    # For narrow N < 192, avoid oversizing tile_n=192 in the 144-row windows.
    for m in (408, 432, 536, 576):
        assert (
            _LMHEAD.select_sm120_bf16_tile(m, n=128, k=5120)
            == _LMHEAD.TILE_144x128x32_W3x4_S5_EV
        )

    # Every tile returned across M=1..1024 satisfies SM120 MMA divisibility,
    # thread count <= 1024, K=5120 divisibility, and SMEM <= 101376 B.
    sm120_max_smem = 101376
    sample_ms = (
        1,
        16,
        64,
        96,
        144,
        192,
        256,
        288,
        320,
        336,
        384,
        408,
        432,
        512,
        536,
        576,
        640,
    )
    for m in sample_ms:
        cfg = _LMHEAD.select_sm120_bf16_tile(m, n=129280, k=5120)
        assert cfg.tile_m % (cfg.warp_m * 16) == 0
        assert cfg.tile_n % (cfg.warp_n * 16) == 0
        assert cfg.tile_k % 16 == 0
        assert 5120 % cfg.tile_k == 0
        assert cfg.num_threads <= 1024
        smem_bytes = (cfg.tile_m + cfg.tile_n) * cfg.tile_k * cfg.num_stages * 2 + 2048
        assert smem_bytes <= sm120_max_smem, (cfg, smem_bytes)

    # TILE_144x192x32_W3x4_S4_EV is already pre-warmed by bf16_lm_head_tile_configs
    # for both mode 2 and mode 3 (zero new JIT compilations at M=408/536/576).
    for mode in (2, 3):
        warmed = {
            cfg for _, cfg in _LMHEAD.bf16_lm_head_tile_configs(129280, 5120, mode)
        }
        assert _LMHEAD.TILE_144x192x32_W3x4_S4_EV in warmed
        assert _LMHEAD.TILE_128x192x32_W4x3_S4_EV in warmed


def test_select_sm120_bf16_tile_strictly_reduces_tiles_at_408_and_536_576() -> None:
    n = 129280
    for m, expected_grid_m in ((408, 3), (536, 4), (576, 4)):
        cfg = _LMHEAD.select_sm120_bf16_tile(m, n=n, k=5120)
        assert cfg == _LMHEAD.TILE_144x192x32_W3x4_S4_EV
        grid_m_144 = (m + cfg.tile_m - 1) // cfg.tile_m
        grid_m_128 = (m + 127) // 128
        assert grid_m_144 == expected_grid_m
        assert grid_m_144 * cfg.tile_m >= m
        assert grid_m_144 < grid_m_128


def test_captured_logits_max_bytes_covers_b68_m408_bf16() -> None:
    cap_bytes = _read_captured_logits_max_bytes()
    assert cap_bytes == 128 << 20

    # DeepSeek-V4.1 vocab=129280, BF16 (2 bytes): 408 tokens ~= 100.6 MiB <= 128 MiB.
    row_bytes = 129280 * 2
    max_rows = cap_bytes // row_bytes
    assert max_rows == 519
    assert 408 * row_bytes <= cap_bytes
    assert max_rows >= 408
    assert max_rows >= 512
    assert max_rows < 536
