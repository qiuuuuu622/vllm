# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Track A C=36 optimizations:
1. `VLLM_PCIE_DMA_AR_CODEC` NVFP4 (`fp4`, `fp4_ring`, `fp4_a2a`) and mixed
   INT8+RHT/NVFP4 (`i8h_fp4`) codec resolution, cache signatures, and graceful
   FlashInfer fallback.
2. `VLLM_DSV41_PREFILL_MHC_FUSED_MAX_ROWS` (1024..2048, 128-aligned) enabling
   single-chunk 2-kernel `M=2048` fused prefill mHC while preserving default
   `1536` and KB VETO compliance on legacy `PostCollapse + DeepGEMM`.
"""

from __future__ import annotations

import importlib
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

import vllm.envs as envs
from vllm.distributed.device_communicators import pcie_dma_ring
from vllm.distributed.device_communicators.collectives.pcie import (
    PCIE_DMA_ALL_REDUCE_MIN_BYTES,
    PcieDmaAllReduce,
)
from vllm.distributed.device_communicators.pcie_transport import PcieCollectiveRouter
from vllm.envs_compile_factors import COMPILE_FACTORS


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("fp4", "fp4"),
        ("FP4", "fp4"),
        ("fp4_ring", "fp4_ring"),
        ("FP4_RING", "fp4_ring"),
        ("fp4_a2a", "fp4_a2a"),
        ("i8h_fp4", "i8h_fp4"),
        ("I8H_FP4", "i8h_fp4"),
    ],
)
def test_ar_fp4_codec_env_and_resolution(
    monkeypatch: pytest.MonkeyPatch, raw: str, expected: str
) -> None:
    monkeypatch.setenv("VLLM_PCIE_DMA_AR_CODEC", raw)
    assert envs.VLLM_PCIE_DMA_AR_CODEC.lower() == expected
    assert (
        pcie_dma_ring.resolve_pcie_dma_ar_codec(
            lossy_all_reduce=True,
            all_reduce_min_bytes=PCIE_DMA_ALL_REDUCE_MIN_BYTES,
            codec_override=raw,
        )
        == expected
    )
    # Lossless contract stays intact when lossy_all_reduce=False.
    assert (
        pcie_dma_ring.resolve_pcie_dma_ar_codec(
            lossy_all_reduce=False,
            all_reduce_min_bytes=PCIE_DMA_ALL_REDUCE_MIN_BYTES,
            codec_override=raw,
        )
        == "bf16"
    )


@pytest.mark.parametrize(
    ("requested", "rejected", "expected_ar"),
    [
        ("i8h_fp4", {"i8h_fp4"}, "i8h_ring"),
        ("i8h_fp4", {"i8h_fp4", "i8h_ring"}, "i8"),
        ("fp4_ring", {"fp4_ring"}, "i8h_ring"),
        ("fp4_a2a", {"fp4_a2a"}, "i8h_a2a"),
        ("fp4", {"fp4"}, "i8h"),
    ],
)
def test_ar_fp4_codec_graceful_fallback_on_older_flashinfer(
    requested: str, rejected: set[str], expected_ar: str
) -> None:
    ring = object.__new__(pcie_dma_ring.PcieDmaRing)
    ring.ar_codec = requested
    ring.rs_codec = ""
    tried: list[str | None] = []

    class _FakePcie:
        def DmaAllReduce(self, **kwargs: Any) -> SimpleNamespace:
            fp8 = kwargs.get("fp8")
            tried.append(fp8)
            if fp8 in rejected:
                raise ValueError(f"unrecognized PCIe DMA wire mode: {fp8!r}")
            return SimpleNamespace(wire_mode=fp8)

    rt = ring._init_dma_runtime(_FakePcie(), {"fp8": requested})
    assert rt.wire_mode == expected_ar
    assert ring.ar_codec == expected_ar
    assert tried[-1] == expected_ar


def test_ar_fp4_codecs_have_distinct_dispatch_signatures_and_backend_names() -> None:
    sigs: set[str] = set()
    for codec in ("i8h_ring", "i8h_fp4", "fp4", "fp4_ring", "fp4_a2a"):
        ring = object.__new__(pcie_dma_ring.PcieDmaRing)
        ring.disabled = False
        ring.curves = {}
        ring.world_size = 8
        ring.all_reduce_min_bytes = PCIE_DMA_ALL_REDUCE_MIN_BYTES
        ring.sharded_min_bytes = 0
        ring.ar_codec = codec
        ring.rs_codec = ""
        ring.max_numel = 16 << 20
        ring.runtime = SimpleNamespace(
            topology_mode="hierarchical",
            _hier_auto_max_wire_bytes=7 << 20,
            stream_memops_mode="full",
            _stream_memops_flush=False,
            _pieces_override=0,
        )
        sig = ring.dispatch_signature()
        assert f":ar={PCIE_DMA_ALL_REDUCE_MIN_BYTES}:{codec}:" in sig
        sigs.add(sig)
        backend = PcieDmaAllReduce(PcieCollectiveRouter(8, dma_ring=ring))
        assert backend.name == f"pcie_dma_{codec}"
    assert len(sigs) == 5


def test_prefill_mhc_fused_max_rows_env_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "VLLM_DSV41_PREFILL_MHC_FUSED_MAX_ROWS" in COMPILE_FACTORS

    monkeypatch.delenv("VLLM_DSV41_PREFILL_MHC_FUSED_MAX_ROWS", raising=False)
    assert envs.VLLM_DSV41_PREFILL_MHC_FUSED_MAX_ROWS == 1536

    for valid in (1024, 1152, 1280, 1408, 1536, 1664, 1792, 1920, 2048):
        monkeypatch.setenv("VLLM_DSV41_PREFILL_MHC_FUSED_MAX_ROWS", str(valid))
        actual = envs.VLLM_DSV41_PREFILL_MHC_FUSED_MAX_ROWS
        assert actual == valid

    for bad in ("512", "1500", "2176", "4096", "-128"):
        monkeypatch.setenv("VLLM_DSV41_PREFILL_MHC_FUSED_MAX_ROWS", bad)
        with pytest.raises(ValueError, match="VLLM_DSV41_PREFILL_MHC_FUSED_MAX_ROWS"):
            _ = envs.VLLM_DSV41_PREFILL_MHC_FUSED_MAX_ROWS


def _load_mhc_with_stub_ampere(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[ModuleType, Any]:
    from pathlib import Path

    from tests.models.deepseek_v41.nvidia.ampere_mhc_cpu import (
        load_ampere_mhc,
        mk_module,
    )

    repo_root = Path(__file__).resolve().parents[2]
    pkg_paths = {
        "vllm.models": repo_root / "vllm/models",
        "vllm.models.deepseek_v41": repo_root / "vllm/models/deepseek_v41",
        "vllm.models.deepseek_v41.nvidia": (
            repo_root / "vllm/models/deepseek_v41/nvidia"
        ),
        "vllm.models.deepseek_v41.nvidia.ops": (
            repo_root / "vllm/models/deepseek_v41/nvidia/ops"
        ),
        "vllm.models.deepseek_v41.nvidia.specialized_decode": (
            repo_root / "vllm/models/deepseek_v41/nvidia/specialized_decode"
        ),
    }
    for name, path in pkg_paths.items():
        if name not in sys.modules:
            pkg = mk_module(name)
            pkg.__path__ = [str(path)]
            monkeypatch.setitem(sys.modules, name, pkg)

    ampere_mhc = load_ampere_mhc(monkeypatch)
    for stub_name, attrs in (
        (
            "vllm.models.deepseek_v41.nvidia.ops.mega_mhc",
            {
                "can_use_mega_mhc": lambda *a, **k: False,
                "mhc_shifted_post_pre_deep_gemm": lambda *a, **k: None,
            },
        ),
        (
            "vllm.model_executor.kernels.mhc.warmup",
            {"compute_mhc_pre_num_splits": lambda *a, **k: 1},
        ),
        (
            "vllm.utils.deep_gemm",
            {
                "is_deep_gemm_supported": lambda: True,
                "tf32_hc_prenorm_gemm": lambda *a, **k: None,
            },
        ),
    ):
        if stub_name not in sys.modules:
            monkeypatch.setitem(sys.modules, stub_name, mk_module(stub_name, **attrs))

    mod_name = "vllm.models.deepseek_v41.nvidia.ops.mhc"
    had_mod = mod_name in sys.modules
    prev_mod = sys.modules.pop(mod_name, None)
    mhc = importlib.import_module(mod_name)
    sys.modules.pop(mod_name, None)
    if had_mod and prev_mod is not None:
        sys.modules[mod_name] = prev_mod
    monkeypatch.setitem(sys.modules, mod_name, mhc)
    return mhc, ampere_mhc


def _make_mhc_inputs(m: int, hidden: int = 512):
    return (
        torch.zeros((m, hidden), dtype=torch.bfloat16),
        torch.zeros((m, 4, hidden), dtype=torch.bfloat16),
        torch.zeros((m, 4, 1), dtype=torch.float32),
        torch.zeros((m, 4, 4), dtype=torch.float32),
        torch.zeros((24, 4 * hidden), dtype=torch.float32),
        torch.ones((3,), dtype=torch.float32),
        torch.zeros((24,), dtype=torch.float32),
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        torch.ones((m, 4), dtype=torch.float32),
        torch.ones((hidden,), dtype=torch.bfloat16),
        1e-6,
    )


def test_prefill_mhc_m2048_single_chunk_when_fused_max_rows_2048(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mhc, ampere_mhc = _load_mhc_with_stub_ampere(monkeypatch)
    monkeypatch.setenv("VLLM_DSV41_PREFILL_MHC_PRENORM", "1")
    monkeypatch.setenv("VLLM_DSV41_MHC_POST_V2_PREFETCH", "1")
    monkeypatch.setenv("VLLM_DSV41_MHC_INPLACE_RESIDUAL", "1")
    monkeypatch.setenv("VLLM_DSV41_FUSE_WAVE_COMBINE_MHC", "0")
    monkeypatch.setenv("VLLM_DSV41_PREFILL_MHC_MXFP8", "0")
    monkeypatch.setenv("VLLM_DSV41_PREFILL_MHC_BALANCED_CHUNK", "1")
    monkeypatch.setattr(ampere_mhc, "_prefill_mhc_prenorm_mode", lambda: "fused")
    monkeypatch.setattr(ampere_mhc, "_dbo_enabled", lambda: False)

    single_calls: list[int] = []
    range_calls: list[tuple[int, int, int]] = []

    def _fake_single(x_in, res_in, *args: Any, **kwargs: Any):
        single_calls.append(int(res_in.shape[0]))
        r, _, h = res_in.shape
        return (
            res_in,
            torch.zeros((r, 4, 1)),
            torch.zeros((r, 4, 4)),
            torch.zeros((r, h), dtype=torch.bfloat16),
            torch.zeros((r, 4)),
            torch.zeros((0, h), dtype=torch.bfloat16),
        )

    def _fake_range(*args: Any, **kwargs: Any) -> bool:
        range_calls.append((kwargs["r_start"], kwargs["r_end"], kwargs["chunk"]))
        return True

    monkeypatch.setattr(ampere_mhc, "mhc_post_pre_fused", _fake_single)
    monkeypatch.setattr(ampere_mhc, "mhc_post_pre_fused_range", _fake_range)

    # Default 1536: M=2048 splits into 2x1024 via mhc_post_pre_fused_range.
    monkeypatch.delenv("VLLM_DSV41_PREFILL_MHC_FUSED_MAX_ROWS", raising=False)
    mhc._sm12x_prefill_shifted_post_pre(*_make_mhc_inputs(2048))
    assert single_calls == []
    assert range_calls == [(0, 2048, 1024)]

    # Opt-in 2048: M=2048 runs directly as 1x2048 single fused launch!
    single_calls.clear()
    range_calls.clear()
    monkeypatch.setenv("VLLM_DSV41_PREFILL_MHC_FUSED_MAX_ROWS", "2048")
    mhc._sm12x_prefill_shifted_post_pre(*_make_mhc_inputs(2048))
    assert single_calls == [2048]
    assert range_calls == []

    # Opt-in 2048 + balanced chunk on M=4096 -> 2x2048 instead of 3x1408 / 4x1024.
    single_calls.clear()
    range_calls.clear()
    mhc._sm12x_prefill_shifted_post_pre(*_make_mhc_inputs(4096))
    assert single_calls == []
    assert range_calls == [(0, 4096, 2048)]

    # KB VETO compliance: when prenorm_mode="off", legacy PostCollapse+DeepGEMM
    # MUST keep chunk_threshold=1536 and chunk=1024 even with FUSED_MAX_ROWS=2048.
    seen_legacy_chunks: list[int] = []
    monkeypatch.setattr(ampere_mhc, "_prefill_mhc_prenorm_mode", lambda: "off")
    monkeypatch.setattr(
        mhc,
        "_sm12x_prefill_shifted_post_pre_chunk",
        lambda x_s, *a, **k: (
            seen_legacy_chunks.append(int(x_s.shape[0])) or None
        ),
    )
    mhc._sm12x_prefill_shifted_post_pre(*_make_mhc_inputs(2048))
    assert seen_legacy_chunks == [1024, 1024]
