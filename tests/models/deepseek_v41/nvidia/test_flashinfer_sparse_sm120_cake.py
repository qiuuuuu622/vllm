# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for SM120 FlashInfer Cake sparse-MLA integration on DSv4.1."""

from __future__ import annotations

import types
from typing import Any

import pytest
import torch

import vllm.envs as envs
from vllm.config.kernel import KernelConfig
from vllm.models.deepseek_v41 import attention as attn_mod
from vllm.models.deepseek_v41 import compressor as comp_mod
from vllm.models.deepseek_v41.attention import (
    DeepseekV4GlobalCacheWriter,
    _use_v41_footer_kv_layout,
)
from vllm.models.deepseek_v41.common.ops import (
    fused_compress_quant_cache as fcqc_mod,
)
from vllm.models.deepseek_v41.compressor import DeepseekCompressor
from vllm.models.deepseek_v41.nvidia import dspark as dspark_mod
from vllm.models.deepseek_v41.nvidia import flashinfer_sparse as fi_sparse_mod
from vllm.models.deepseek_v41.nvidia.flashinfer_sparse import (
    DeepseekV4FlashInferMLASparseBackend,
    DeepseekV4FlashInferSM120Attention,
    _sm120_kv_format,
)
from vllm.models.deepseek_v41.nvidia.pipeline import PipelineBoundary, PipelineRelay
from vllm.platforms.interface import DeviceCapability


def _make_cake_vllm_config(kernel: str = "cake") -> types.SimpleNamespace:
    return types.SimpleNamespace(
        kernel_config=KernelConfig(flashinfer_sparse_mla_kernel=kernel),  # type: ignore[arg-type]
    )


def _patch_platform(
    monkeypatch: pytest.MonkeyPatch, *, is_cuda: bool, cap_family: int
) -> None:
    monkeypatch.setattr(attn_mod.current_platform, "is_cuda", lambda: is_cuda)
    monkeypatch.setattr(
        attn_mod.current_platform,
        "is_device_capability_family",
        lambda fam: fam == cap_family,
    )


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
def test_kernel_config_accepts_cake() -> None:
    assert KernelConfig().flashinfer_sparse_mla_kernel == "auto"
    cfg = KernelConfig(flashinfer_sparse_mla_kernel="cake")
    assert cfg.flashinfer_sparse_mla_kernel == "cake"


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("kernel", "cap_family", "kv_dtype", "mxfp8_env", "expected"),
    [
        ("cake", 120, "nvfp4_ds_mla", False, True),
        ("cake", 120, "nvfp4_ds_mla", True, True),
        ("cake", 120, "fp8_ds_mla", True, True),
        ("cake", 120, "fp8_ds_mla", False, False),
        ("auto", 120, "nvfp4_ds_mla", True, False),
        ("trtllm", 120, "nvfp4_ds_mla", True, False),
        ("cake", 100, "nvfp4_ds_mla", True, False),
    ],
)
def test_use_v41_footer_kv_layout(
    kernel: str,
    cap_family: int,
    kv_dtype: str,
    mxfp8_env: bool,
    expected: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_platform(monkeypatch, is_cuda=True, cap_family=cap_family)
    monkeypatch.setattr(envs, "VLLM_DSV41_MXFP8_KV", mxfp8_env)
    cfg = _make_cake_vllm_config(kernel)
    assert _use_v41_footer_kv_layout(cfg, kv_dtype) is expected  # type: ignore[arg-type]
    assert _use_v41_footer_kv_layout(None, kv_dtype) is False


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
def test_sm120_kv_format_inline_and_footer() -> None:
    assert _sm120_kv_format(False, "nvfp4_ds_mla") == "fp8"
    assert _sm120_kv_format(False, "nvfp4_ds_mla", footer_scales=True) == "fp8"

    assert _sm120_kv_format(True, "nvfp4_ds_mla") == "fp8_dsv41_inline_fp4_ca"
    assert _sm120_kv_format(True, "fp8_ds_mla") == "fp8_dsv41_inline"
    assert _sm120_kv_format(True, None) == "fp8_dsv41_inline"

    assert (
        _sm120_kv_format(True, "nvfp4_ds_mla", footer_scales=True) == "fp8_dsv41_fp4_ca"
    )
    assert _sm120_kv_format(True, "fp8_ds_mla", footer_scales=True) == "fp8_dsv41"
    assert _sm120_kv_format(True, None, footer_scales=True) == "fp8_dsv41"


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
def test_supports_combination_cake_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm.utils.flashinfer as fi_utils

    monkeypatch.setattr(fi_utils, "has_flashinfer_sparse_mla_sm120", lambda: True)
    sm120 = DeviceCapability(12, 0)

    # Cake mode uses the footer fp8_dsv41_fp4_ca family and does NOT require
    # the inline format.
    monkeypatch.setattr(
        fi_sparse_mod,
        "get_current_vllm_config_or_none",
        lambda: _make_cake_vllm_config("cake"),
    )
    monkeypatch.setattr(fi_utils, "has_flashinfer_dsv41_inline_fp4_ca", lambda: False)
    monkeypatch.setattr(fi_utils, "has_flashinfer_dsv41_cake_mixed", lambda: True)
    assert (
        DeepseekV4FlashInferMLASparseBackend.supports_combination(
            512, torch.bfloat16, "nvfp4_ds_mla", 64, True, True, True, False, sm120
        )
        is None
    )

    monkeypatch.setattr(fi_utils, "has_flashinfer_dsv41_cake_mixed", lambda: False)
    err = DeepseekV4FlashInferMLASparseBackend.supports_combination(
        512, torch.bfloat16, "nvfp4_ds_mla", 64, True, True, True, False, sm120
    )
    assert err is not None and "cake" in err.lower()

    # Default "auto" mode still checks inline format availability.
    monkeypatch.setattr(
        fi_sparse_mod,
        "get_current_vllm_config_or_none",
        lambda: _make_cake_vllm_config("auto"),
    )
    err_auto = DeepseekV4FlashInferMLASparseBackend.supports_combination(
        512, torch.bfloat16, "nvfp4_ds_mla", 64, True, True, True, False, sm120
    )
    assert err_auto is not None and "fp8_dsv41_inline_fp4_ca" in err_auto


def _make_sm120_footer_attn(
    *,
    swa_only: bool,
    padded_heads: int = 64,
    compressed_row_bytes: int = 288,
    use_cake_decode: bool = True,
    cake_supported_heads: frozenset[int] = frozenset({8, 16, 32, 48, 64, 128}),
    packed_stride_extra_bytes: int = 0,
) -> tuple[DeepseekV4FlashInferSM120Attention, torch.Tensor, torch.Tensor | None]:
    attn = object.__new__(DeepseekV4FlashInferSM120Attention)
    page_size = 32
    # Simulate a packed hybrid block with a larger page stride when requested.
    swa_buf = torch.zeros(
        (4, page_size * 528 + packed_stride_extra_bytes), dtype=torch.uint8
    )
    swa_kv = swa_buf[:, : page_size * 528].view(4, page_size, 528)
    compressed_kv: torch.Tensor | None = None
    if not swa_only:
        comp_buf = torch.zeros(
            (4, page_size * compressed_row_bytes + packed_stride_extra_bytes),
            dtype=torch.uint8,
        )
        compressed_kv = comp_buf[:, : page_size * compressed_row_bytes].view(
            4, page_size, compressed_row_bytes
        )

    attn.compress_ratio = 0 if swa_only else 2
    attn.index_source_layer_id = 0
    attn.window_size = 128
    attn.padded_heads = padded_heads
    attn.head_dim = 512
    attn.kv_mxfp8 = True
    attn.kv_footer_scales = True
    attn.kv_cache_dtype = (
        "nvfp4_ds_mla" if compressed_row_bytes == 288 else "fp8_ds_mla"
    )
    attn.kv_cache_torch_dtype = torch.uint8
    attn.scale = 0.125
    attn.attn_sink = torch.linspace(0.1, 1.6, padded_heads, dtype=torch.float32)
    attn._kv_cache_format = _sm120_kv_format(
        True,
        None if swa_only else attn.kv_cache_dtype,
        footer_scales=True,
    )
    attn._cake_supported_heads = cake_supported_heads
    attn._use_cake_decode = use_cake_decode
    attn.swa_cache_layer = types.SimpleNamespace(
        prefix="model.layers.0.attn.swa_cache",
        kv_cache=swa_kv,
        index_rows=attn._uses_inline_row_indexing,
    )  # type: ignore[assignment]
    attn.topk_indices_buffer = (
        None if swa_only else torch.zeros((256, 32), dtype=torch.int32)
    )
    attn.is_kv_source = True
    attn.kv_cache = compressed_kv if compressed_kv is not None else torch.tensor([])
    return attn, swa_kv, compressed_kv


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("padded_heads", [8, 64])
@pytest.mark.parametrize("swa_only", [False, True])
def test_cake_decode_unchunked_and_logical_indices(
    padded_heads: int,
    swa_only: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When Cake is active, decode launches ONCE unchunked even when M > 64,
    passes backend='cake' + kv_cache_format='fp8_dsv41_fp4_ca' (including for
    SWA-only layers), and uses logical slot indexing (row_span=None,
    index_rows=False)."""
    num_tokens = 192
    attn, swa_kv, compressed_kv = _make_sm120_footer_attn(
        swa_only=swa_only,
        padded_heads=padded_heads,
        # Non-contiguous packed block stride verifies footer mode ignores
        # block_stride_rows.
        packed_stride_extra_bytes=3168,
    )
    assert attn._uses_inline_row_indexing is False
    assert attn.swa_cache_layer.index_rows is False

    workspace = torch.zeros(1024, dtype=torch.uint8)
    monkeypatch.setattr(
        DeepseekV4FlashInferSM120Attention,
        "_get_workspace",
        staticmethod(lambda _device: workspace),
    )
    # Chunk size is 64 for backend="sparse", but Cake must NOT chunk!
    monkeypatch.setattr(envs, "VLLM_SPARSE_MLA_SM120_DECODE_CHUNK", 64)

    q = torch.randn((num_tokens, padded_heads, 512), dtype=torch.bfloat16)
    output = torch.empty_like(q)
    swa_indices = torch.zeros((num_tokens, 128), dtype=torch.int32)
    swa_lens = torch.full((num_tokens,), 128, dtype=torch.int32)

    swa_metadata = types.SimpleNamespace(
        num_decodes=num_tokens,
        num_decode_tokens=num_tokens,
        decode_swa_indices=swa_indices,
        decode_swa_lens=swa_lens,
        is_valid_token=torch.ones(num_tokens, dtype=torch.bool),
        token_to_req_indices=torch.arange(num_tokens, dtype=torch.int32),
    )

    recorded_row_spans: list[int | None] = []

    def _fake_global_topk(*args: Any, row_span: int | None = None) -> tuple:
        recorded_row_spans.append(row_span)
        return (
            torch.zeros((num_tokens, 32), dtype=torch.int32),
            torch.full((num_tokens,), 32, dtype=torch.int32),
        )

    monkeypatch.setattr(
        fi_sparse_mod, "compute_global_topk_indices_and_lens", _fake_global_topk
    )

    attn_metadata = (
        None
        if swa_only
        else types.SimpleNamespace(
            block_table=torch.zeros((num_tokens, 4), dtype=torch.int32),
            block_size=64,
            decode_global_topk={},
        )
    )

    calls: list[dict[str, Any]] = []

    def _fake_decode(**kwargs: Any) -> torch.Tensor:
        calls.append(kwargs)
        return kwargs["out"]

    monkeypatch.setattr(
        fi_sparse_mod,
        "flashinfer_trtllm_batch_decode_sparse_mla_dsv4",
        _fake_decode,
    )

    attn._forward_decode(
        q=q,
        kv_cache=compressed_kv,
        swa_metadata=swa_metadata,  # type: ignore[arg-type]
        attn_metadata=attn_metadata,  # type: ignore[arg-type]
        swa_only=swa_only,
        output=output,
    )

    assert len(calls) == 1
    call = calls[0]
    assert call["query"].shape == (num_tokens, padded_heads, 512)
    assert call["backend"] == "cake"
    assert call["kv_cache_format"] == "fp8_dsv41_fp4_ca"
    assert call["swa_kv_cache"].data_ptr() == swa_kv.data_ptr()
    if swa_only:
        assert call["compressed_kv_cache"] is None
        assert call["extra_sparse_indices"] is None
        assert recorded_row_spans == []
    else:
        assert compressed_kv is not None
        assert call["compressed_kv_cache"].data_ptr() == compressed_kv.data_ptr()
        assert recorded_row_spans == [None]


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("reason", "kwargs"),
    [
        (
            "fp8_compressed_528b",
            {
                "swa_only": False,
                "padded_heads": 64,
                "compressed_row_bytes": 528,
                "use_cake_decode": True,
            },
        ),
        (
            "unsupported_heads",
            {
                "swa_only": False,
                "padded_heads": 32,
                "compressed_row_bytes": 288,
                "use_cake_decode": True,
                "cake_supported_heads": frozenset({8, 64}),
            },
        ),
        (
            "layer_disabled",
            {
                "swa_only": False,
                "padded_heads": 64,
                "compressed_row_bytes": 288,
                "use_cake_decode": False,
            },
        ),
    ],
)
def test_cake_decode_safe_fallback_to_sparse_footer(
    reason: str,
    kwargs: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsupported decode shapes/dtypes fall back to backend='sparse' with
    64-row chunking while keeping the footer kv_cache_format and logical indexing."""
    del reason
    num_tokens = 128
    attn, _, compressed_kv = _make_sm120_footer_attn(**kwargs)
    workspace = torch.zeros(1024, dtype=torch.uint8)
    monkeypatch.setattr(
        DeepseekV4FlashInferSM120Attention,
        "_get_workspace",
        staticmethod(lambda _device: workspace),
    )
    monkeypatch.setattr(envs, "VLLM_SPARSE_MLA_SM120_DECODE_CHUNK", 64)

    q = torch.randn((num_tokens, attn.padded_heads, 512), dtype=torch.bfloat16)
    output = torch.empty_like(q)
    swa_metadata = types.SimpleNamespace(
        num_decodes=num_tokens,
        num_decode_tokens=num_tokens,
        decode_swa_indices=torch.zeros((num_tokens, 128), dtype=torch.int32),
        decode_swa_lens=torch.full((num_tokens,), 128, dtype=torch.int32),
        is_valid_token=torch.ones(num_tokens, dtype=torch.bool),
        token_to_req_indices=torch.arange(num_tokens, dtype=torch.int32),
    )

    recorded_row_spans: list[int | None] = []

    def _fake_global_topk(*args: Any, row_span: int | None = None) -> tuple:
        recorded_row_spans.append(row_span)
        return (
            torch.zeros((num_tokens, 32), dtype=torch.int32),
            torch.full((num_tokens,), 32, dtype=torch.int32),
        )

    monkeypatch.setattr(
        fi_sparse_mod, "compute_global_topk_indices_and_lens", _fake_global_topk
    )
    attn_metadata = types.SimpleNamespace(
        block_table=torch.zeros((num_tokens, 4), dtype=torch.int32),
        block_size=64,
        decode_global_topk={},
    )

    calls: list[dict[str, Any]] = []

    def _fake_decode(**kw: Any) -> torch.Tensor:
        calls.append(kw)
        return kw["out"]

    monkeypatch.setattr(
        fi_sparse_mod,
        "flashinfer_trtllm_batch_decode_sparse_mla_dsv4",
        _fake_decode,
    )

    attn._forward_decode(
        q=q,
        kv_cache=compressed_kv,
        swa_metadata=swa_metadata,  # type: ignore[arg-type]
        attn_metadata=attn_metadata,  # type: ignore[arg-type]
        swa_only=False,
        output=output,
    )

    assert [c["query"].shape[0] for c in calls] == [64, 64]
    assert all(c["backend"] == "sparse" for c in calls)
    assert all(c["kv_cache_format"] == attn._kv_cache_format for c in calls)
    assert recorded_row_spans == [None]


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("swa_only", "expected_backend", "expected_format"),
    [
        (False, "cake", "fp8_dsv41_fp4_ca"),
        (True, "sparse", "fp8_dsv41"),
    ],
)
def test_footer_prefill_backend_routing_and_logical_indices(
    swa_only: bool,
    expected_backend: str,
    expected_format: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prefill in footer mode routes dual-cache compressed layers through
    backend='cake' (fp8_dsv41_fp4_ca), keeps SWA-only layers on
    backend='sparse' (fp8_dsv41), and uses logical slot indices (row_span=None)."""
    num_tokens = 16
    attn, swa_kv, compressed_kv = _make_sm120_footer_attn(
        swa_only=swa_only,
        padded_heads=8,
        packed_stride_extra_bytes=3168,
    )
    workspace = torch.zeros(1024, dtype=torch.uint8)
    monkeypatch.setattr(
        DeepseekV4FlashInferSM120Attention,
        "_get_workspace",
        staticmethod(lambda _device: workspace),
    )

    q = torch.randn((num_tokens, 8, 512), dtype=torch.bfloat16)
    output = torch.empty_like(q)
    swa_metadata = types.SimpleNamespace(
        num_decodes=0,
        num_prefills=1,
        num_decode_tokens=0,
        num_prefill_tokens=num_tokens,
        query_start_loc_cpu=torch.tensor([0, num_tokens], dtype=torch.int32),
        prefill_swa_indices=torch.zeros((num_tokens, 128), dtype=torch.int32),
        prefill_swa_lens=torch.full((num_tokens,), 128, dtype=torch.int32),
        is_valid_token=torch.ones(num_tokens, dtype=torch.bool),
        token_to_req_indices=torch.zeros(num_tokens, dtype=torch.int32),
    )

    recorded_row_spans: list[int | None] = []

    def _fake_global_topk(*args: Any, row_span: int | None = None) -> tuple:
        recorded_row_spans.append(row_span)
        return (
            torch.zeros((num_tokens, 32), dtype=torch.int32),
            torch.full((num_tokens,), 32, dtype=torch.int32),
        )

    monkeypatch.setattr(
        fi_sparse_mod, "compute_global_topk_indices_and_lens", _fake_global_topk
    )
    attn_metadata = (
        None
        if swa_only
        else types.SimpleNamespace(
            block_table=torch.zeros((1, 4), dtype=torch.int32),
            block_size=64,
            prefill_global_topk={},
        )
    )

    calls: list[dict[str, Any]] = []

    def _fake_decode(**kw: Any) -> torch.Tensor:
        calls.append(kw)
        return kw["out"]

    monkeypatch.setattr(
        fi_sparse_mod,
        "flashinfer_trtllm_batch_decode_sparse_mla_dsv4",
        _fake_decode,
    )

    attn._forward_prefill(
        q=q,
        compressed_k_cache=compressed_kv,
        swa_k_cache=swa_kv,
        output=output,
        attn_metadata=attn_metadata,  # type: ignore[arg-type]
        swa_metadata=swa_metadata,  # type: ignore[arg-type]
    )

    assert len(calls) == 1
    assert calls[0]["backend"] == expected_backend
    assert calls[0]["kv_cache_format"] == expected_format
    if not swa_only:
        assert recorded_row_spans == [None]


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("reason", "attn_kwargs", "swa_width", "extra_width", "non_contiguous"),
    [
        ("extra_exceeds_512", {"swa_only": False}, 128, 516, False),
        ("extra_unaligned", {"swa_only": False}, 128, 30, False),
        ("swa_exceeds_128", {"swa_only": False}, 132, 32, False),
        ("non_contiguous_indices", {"swa_only": False}, 128, 32, True),
        (
            "cake_disabled",
            {"swa_only": False, "use_cake_decode": False},
            128,
            32,
            False,
        ),
        (
            "fp8_compressed_528b",
            {"swa_only": False, "compressed_row_bytes": 528},
            128,
            32,
            False,
        ),
    ],
)
def test_cake_prefill_safe_fallback_to_sparse(
    reason: str,
    attn_kwargs: dict[str, Any],
    swa_width: int,
    extra_width: int,
    non_contiguous: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsupported prefill index widths, non-contiguous slices, or ineligible
    cache formats safely fall back to backend='sparse'."""
    del reason
    num_tokens = 16
    attn, swa_kv, compressed_kv = _make_sm120_footer_attn(
        padded_heads=64, **attn_kwargs
    )
    workspace = torch.zeros(1024, dtype=torch.uint8)
    monkeypatch.setattr(
        DeepseekV4FlashInferSM120Attention,
        "_get_workspace",
        staticmethod(lambda _device: workspace),
    )

    q = torch.randn((num_tokens, 64, 512), dtype=torch.bfloat16)
    output = torch.empty_like(q)
    swa_indices = torch.zeros((num_tokens, swa_width), dtype=torch.int32)
    if non_contiguous:
        swa_indices = torch.zeros((num_tokens, swa_width * 2), dtype=torch.int32)[
            :, ::2
        ]
    swa_metadata = types.SimpleNamespace(
        num_decodes=0,
        num_prefills=1,
        num_decode_tokens=0,
        num_prefill_tokens=num_tokens,
        query_start_loc_cpu=torch.tensor([0, num_tokens], dtype=torch.int32),
        prefill_swa_indices=swa_indices,
        prefill_swa_lens=torch.full((num_tokens,), swa_width, dtype=torch.int32),
        is_valid_token=torch.ones(num_tokens, dtype=torch.bool),
        token_to_req_indices=torch.zeros(num_tokens, dtype=torch.int32),
    )

    def _fake_global_topk(*args: Any, row_span: int | None = None) -> tuple:
        del args, row_span
        return (
            torch.zeros((num_tokens, extra_width), dtype=torch.int32),
            torch.full((num_tokens,), extra_width, dtype=torch.int32),
        )

    monkeypatch.setattr(
        fi_sparse_mod, "compute_global_topk_indices_and_lens", _fake_global_topk
    )
    attn_metadata = types.SimpleNamespace(
        block_table=torch.zeros((1, 4), dtype=torch.int32),
        block_size=64,
        prefill_global_topk={},
    )
    calls: list[dict[str, Any]] = []

    def _fake_decode(**kw: Any) -> torch.Tensor:
        calls.append(kw)
        return kw["out"]

    monkeypatch.setattr(
        fi_sparse_mod,
        "flashinfer_trtllm_batch_decode_sparse_mla_dsv4",
        _fake_decode,
    )

    attn._forward_prefill(
        q=q,
        compressed_k_cache=compressed_kv,
        swa_k_cache=swa_kv,
        output=output,
        attn_metadata=attn_metadata,  # type: ignore[arg-type]
        swa_metadata=swa_metadata,  # type: ignore[arg-type]
    )

    assert len(calls) == 1
    assert calls[0]["backend"] == "sparse"
    assert calls[0]["kv_cache_format"] == attn._kv_cache_format


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
def test_cudagraph_pre_capture_key_distinguishes_cake() -> None:
    cake_attn, _, _ = _make_sm120_footer_attn(swa_only=False, use_cake_decode=True)
    sparse_attn, _, _ = _make_sm120_footer_attn(swa_only=False, use_cake_decode=False)
    assert cake_attn.cudagraph_pre_capture_key() != (
        sparse_attn.cudagraph_pre_capture_key()
    )


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
def test_swa_and_dspark_writer_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    """SWA fused Q+KV insert, KV-only SWA insert, and DSpark context KV insert
    route to footer-scale Triton ops when kv_footer_scales=True."""
    fused_calls: list[tuple[Any, ...]] = []
    rope_calls: list[dict[str, Any]] = []
    cpp_calls: list[str] = []

    def _fake_fused(*args: Any) -> torch.Tensor:
        fused_calls.append(args)
        q_in = args[0]
        return torch.zeros((q_in.shape[0], args[6], 512), dtype=q_in.dtype)

    def _fake_rope(*args: Any, **kwargs: Any) -> None:
        rope_calls.append({"args": args, "kwargs": kwargs})

    monkeypatch.setattr(attn_mod, "fused_qrope_kv_mxfp8_footer_insert", _fake_fused)
    monkeypatch.setattr(attn_mod, "rope_quant_insert", _fake_rope)
    monkeypatch.setattr(dspark_mod, "rope_quant_insert", _fake_rope)
    monkeypatch.setattr(
        torch.ops._C,
        "fused_deepseek_v4_kv_rope_insert",
        lambda *a, **kw: cpp_calls.append("kv_rope_insert"),
        raising=False,
    )

    swa_kv = torch.zeros((2, 32, 528), dtype=torch.uint8)
    cos_sin = torch.zeros((64, 64), dtype=torch.float32)
    q = torch.zeros((4, 8, 512), dtype=torch.bfloat16)
    kv = torch.zeros((4, 512), dtype=torch.bfloat16)
    positions = torch.arange(4, dtype=torch.int64)
    slots = torch.arange(4, dtype=torch.int64)

    attn = object.__new__(DeepseekV4FlashInferSM120Attention)
    attn.kv_mxfp8 = True
    attn.kv_footer_scales = True
    attn.use_pcp = False
    attn.padded_heads = 16
    attn.n_local_heads = 8
    attn.eps = 1e-6
    attn._pads_q_by_copy = False
    attn._flashinfer_fp8_kv_scale = None
    attn.rotary_emb = types.SimpleNamespace(cos_sin_cache=cos_sin)  # type: ignore[assignment]
    attn.swa_cache_layer = types.SimpleNamespace(
        prefix="layer0.swa", kv_cache=swa_kv, block_size=32
    )  # type: ignore[assignment]

    swa_meta = types.SimpleNamespace(slot_mapping=slots, block_size=32)
    q_out = attn._fused_qnorm_rope_kv_insert(
        q,
        kv,
        positions,
        {"layer0.swa": swa_meta},  # type: ignore[dict-item]
    )
    assert q_out.shape == (4, 16, 512)
    assert len(fused_calls) == 1

    # PCP token-parallel branch inserts imported window rows with footer_scales=True.
    attn.use_pcp = True
    attn.cp_group = object()  # type: ignore[assignment]
    pcp_meta = types.SimpleNamespace(
        slot_mapping=slots,
        block_size=32,
        token_parallel_rows=(
            torch.arange(2, dtype=torch.int64),
            slots[:2],
            positions[:2],
        ),
        cache_slot_mapping=None,
        cache_positions=None,
    )
    q_pcp = attn._fused_qnorm_rope_kv_insert(
        q,
        kv,
        positions,
        {"layer0.swa": pcp_meta},  # type: ignore[dict-item]
        window_kv=kv[:2],
    )
    assert q_pcp.shape == (4, 16, 512)
    assert len(fused_calls) == 2
    assert len(rope_calls) == 1
    assert rope_calls[-1]["kwargs"] == {"footer_scales": True}

    # KV-only SWA insert helper (used by forward_kv and PCP paths)
    attn.use_pcp = False
    attn._insert_swa_kv(kv, swa_kv, slots, positions, cos_sin, 32, None)
    assert len(rope_calls) == 2
    assert rope_calls[-1]["kwargs"] == {"footer_scales": True}

    # DSpark context KV insert
    dspark_mod._insert_context_kv(attn, kv, positions, slots)
    assert len(rope_calls) == 3
    assert rope_calls[-1]["kwargs"] == {"footer_scales": True}
    assert cpp_calls == []

    # Inline fallback keeps C++ writer untouched
    attn.kv_footer_scales = False
    attn._insert_swa_kv(kv, swa_kv, slots, positions, cos_sin, 32, None)
    dspark_mod._insert_context_kv(attn, kv, positions, slots)
    assert cpp_calls == ["kv_rope_insert", "kv_rope_insert"]


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
def test_compressor_and_pipeline_relay_pass_footer_scales(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DeepseekCompressor (forward + insert_cache) and PipelineRelay propagate
    footer_scales to fused_save_compress_norm, rope_quant_insert, and
    copy_pipeline_cache_rows."""
    save_calls: list[dict[str, Any]] = []
    rope_calls: list[dict[str, Any]] = []
    relay_calls: list[dict[str, Any]] = []

    monkeypatch.setattr(
        comp_mod,
        "fused_save_compress_norm",
        lambda *a, **kw: save_calls.append(kw),
    )
    monkeypatch.setattr(
        comp_mod,
        "rope_quant_insert",
        lambda *a, **kw: rope_calls.append(kw),
    )
    monkeypatch.setattr(
        fcqc_mod,
        "copy_pipeline_cache_rows",
        lambda *a, **kw: relay_calls.append(kw),
    )

    comp = object.__new__(DeepseekCompressor)
    comp.akr = None
    comp.pcp_size = 1
    comp.pcp_rank = 0
    comp.state_cache = None
    comp.k_cache_prefix = "model.layers.2.attn"
    comp.head_dim = 512
    comp.compress_ratio = 1
    comp.rms_norm_eps = 1e-6
    comp.norm = types.SimpleNamespace(weight=torch.ones(512, dtype=torch.bfloat16))  # type: ignore[assignment]
    comp.footer_scales = True

    comp_cache = torch.zeros((2, 32, 288), dtype=torch.uint8)
    comp._static_forward_context = {
        "model.layers.2.attn": types.SimpleNamespace(kv_cache=comp_cache)
    }
    meta = {
        "model.layers.2.attn": types.SimpleNamespace(
            slot_mapping=torch.arange(4, dtype=torch.int64)
        )
    }
    monkeypatch.setattr(
        comp_mod,
        "get_forward_context",
        lambda: types.SimpleNamespace(attn_metadata=meta),
    )

    rotary = types.SimpleNamespace(
        cos_sin_cache=torch.zeros((16, 64), dtype=torch.float32)
    )
    comp.forward(
        torch.zeros((4, 512), dtype=torch.float32),
        torch.arange(4, dtype=torch.int64),
        rotary_emb=rotary,  # type: ignore[arg-type]
    )
    assert len(save_calls) == 1 and save_calls[0]["footer_scales"] is True
    assert len(rope_calls) == 1 and rope_calls[0]["footer_scales"] is True

    # PipelineRelay forwards footer_scales ONLY for pp_main_kv_*, NOT pp_index_k_*
    relay = object.__new__(PipelineRelay)
    relay.config = types.SimpleNamespace(
        compress_ratios=[1, 1, 1], index_topk=8, candidate_topk_blocks=0
    )
    relay.prefix = "model"
    relay.incoming = PipelineBoundary()
    relay.outgoing = PipelineBoundary(kv_source=2, indexer_k_source=2)
    relay.main_row_bytes = 288
    relay.index_row_bytes = 68
    relay.main_cache = None
    relay.main_footer_scales = False
    relay.configure(
        types.SimpleNamespace(compressed_bytes_per_token=288, kv_footer_scales=True),  # type: ignore[arg-type]
        types.SimpleNamespace(),  # type: ignore[arg-type]
    )
    assert relay.main_footer_scales is True

    index_cache = torch.zeros((2, 32, 68), dtype=torch.uint8)
    relay.context = {
        "model.layers.2.attn": types.SimpleNamespace(kv_cache=comp_cache),
        "model.layers.2.attn.indexer.k_cache": types.SimpleNamespace(
            kv_cache=index_cache
        ),
    }
    relay_meta = {
        "model.layers.2.attn": types.SimpleNamespace(
            slot_mapping=torch.arange(4, dtype=torch.int64)
        ),
        "model.layers.2.attn.indexer.k_cache": types.SimpleNamespace(
            slot_mapping=torch.arange(4, dtype=torch.int64)
        ),
    }
    from vllm.models.deepseek_v41.nvidia import pipeline as pipe_mod

    monkeypatch.setattr(
        pipe_mod,
        "get_forward_context",
        lambda: types.SimpleNamespace(attn_metadata=relay_meta),
    )
    relay.transfer(
        torch.arange(4, dtype=torch.int64),
        torch.zeros((4, 8), dtype=torch.int32),
        None,
    )
    assert [c["footer_scales"] for c in relay_calls] == [True, False]


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
def test_global_cache_writer_passes_footer_scales(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exact-YOCO boundary layer writer (DeepseekV4GlobalCacheWriter) must pass
    footer_scales=True to its compressor when SM120 Cake is enabled."""
    _patch_platform(monkeypatch, is_cuda=True, cap_family=120)
    captured_compressor_kwargs: dict[str, Any] = {}

    class _DummyCompressor(torch.nn.Module):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__()
            captured_compressor_kwargs.update(kwargs)

    class _DummyIndexerCache(torch.nn.Module):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__()
            self.prefix = kwargs["prefix"]

    class _DummyAttnCls:
        backend_cls = DeepseekV4FlashInferMLASparseBackend
        compressor_cls = _DummyCompressor
        use_fp8_ds_mla_layout = True

        @staticmethod
        def _indexer_cache_cls(_self: Any) -> type[_DummyIndexerCache]:
            return _DummyIndexerCache

    monkeypatch.setattr(
        attn_mod, "build_deepseek_v4_rope", lambda *a, **kw: torch.nn.Identity()
    )
    monkeypatch.setattr(attn_mod, "_indexer_uses_fp4", lambda _cfg: True)
    monkeypatch.setattr(
        attn_mod,
        "DeepseekV4IndexerKWriter",
        lambda *a, **kw: torch.nn.Identity(),
    )
    monkeypatch.setattr(torch.cuda, "Event", lambda: object())

    hf_config = types.SimpleNamespace(
        hidden_size=512,
        head_dim=512,
        qk_rope_head_dim=64,
        index_head_dim=128,
        max_position_embeddings=4096,
        compress_ratios=[1] * 21,
        rms_norm_eps=1e-6,
    )
    vllm_config = types.SimpleNamespace(
        model_config=types.SimpleNamespace(hf_config=hf_config),
        cache_config=types.SimpleNamespace(cache_dtype="nvfp4_ds_mla", block_size=64),
        compilation_config=types.SimpleNamespace(static_forward_context={}),
        kernel_config=KernelConfig(flashinfer_sparse_mla_kernel="cake"),
    )

    writer = DeepseekV4GlobalCacheWriter(
        vllm_config=vllm_config,  # type: ignore[arg-type]
        prefix="model.layers.20.attn",
        attn_cls=_DummyAttnCls,  # type: ignore[arg-type]
    )
    assert writer.kv_footer_scales is True
    assert captured_compressor_kwargs["footer_scales"] is True


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
def test_footer_triton_launch_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Triton wrappers pass FOOTER_SCALES / VALUE_BYTES / cache_stride
    correctly for both packed and contiguous footer caches."""
    launches: list[tuple[str, Any, dict[str, Any]]] = []

    class _FakeKernel:
        def __init__(self, name: str) -> None:
            self.name = name

        def __getitem__(self, grid: Any) -> Any:
            def _run(*args: Any, **kwargs: Any) -> None:
                launches.append((self.name, grid, kwargs))

            return _run

    monkeypatch.setattr(fcqc_mod.current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(
        fcqc_mod.triton,
        "next_power_of_2",
        lambda n: 1 << (n - 1).bit_length(),
        raising=False,
    )
    monkeypatch.setattr(
        fcqc_mod, "_rope_quant_insert_mxfp8_kernel", _FakeKernel("mxfp8")
    )
    monkeypatch.setattr(
        fcqc_mod, "_rope_quant_insert_nvfp4_kernel", _FakeKernel("nvfp4")
    )
    monkeypatch.setattr(
        fcqc_mod, "_copy_pipeline_cache_rows", _FakeKernel("copy_pipeline")
    )
    monkeypatch.setattr(
        fcqc_mod,
        "_fused_qrope_kv_mxfp8_footer_insert_kernel",
        _FakeKernel("fused_qrope"),
    )

    latent = torch.zeros((4, 512), dtype=torch.bfloat16)
    positions = torch.arange(4, dtype=torch.int64)
    slots = torch.arange(4, dtype=torch.int64)
    cos_sin = torch.zeros((16, 64), dtype=torch.float32)

    swa_cache = torch.zeros((2, 32, 528), dtype=torch.uint8)
    comp_cache = torch.zeros((2, 32, 288), dtype=torch.uint8)

    fcqc_mod.rope_quant_insert(
        latent, positions, cos_sin, swa_cache, slots, 1, footer_scales=True
    )
    fcqc_mod.rope_quant_insert(
        latent, positions, cos_sin, comp_cache, slots, 2, footer_scales=True
    )
    fcqc_mod.copy_pipeline_cache_rows(
        swa_cache,
        torch.zeros((4, 528), dtype=torch.uint8),
        positions,
        slots,
        1,
        scatter=False,
        footer_scales=True,
    )
    fcqc_mod.copy_pipeline_cache_rows(
        comp_cache,
        torch.zeros((4, 288), dtype=torch.uint8),
        positions,
        slots,
        2,
        scatter=True,
        footer_scales=True,
    )
    q_out = fcqc_mod.fused_qrope_kv_mxfp8_footer_insert(
        torch.zeros((4, 8, 512), dtype=torch.bfloat16),
        latent,
        swa_cache,
        slots[:0],
        positions,
        cos_sin,
        16,
    )
    assert q_out.shape == (4, 16, 512)

    assert [name for name, _, _ in launches] == [
        "mxfp8",
        "nvfp4",
        "copy_pipeline",
        "copy_pipeline",
        "fused_qrope",
    ]
    assert launches[0][2]["FOOTER_SCALES"] is True
    assert launches[1][2]["FOOTER_SCALES"] is True
    assert launches[2][2]["VALUE_BYTES"] == 512
    assert launches[3][2]["VALUE_BYTES"] == 256
    assert launches[4][1] == (4, 17)
    assert launches[4][2]["NUM_HEADS_Q"] == 8
    assert launches[4][2]["NUM_HEADS_Q_PADDED"] == 16
    assert launches[4][2]["CACHE_BLOCK"] == 32


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("num_heads_q", "expected_heads_per_cta", "expected_grid_y"),
    [
        (64, 8, 9),
        (10, 8, 3),
        (4, 4, 2),
    ],
)
def test_fused_qrope64_inplace_footer_dispatch(
    num_heads_q: int,
    expected_heads_per_cta: int,
    expected_grid_y: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unpadded `q_head_padded == num_heads_q` routes to the in-place 64-dim
    Q RoPE kernel without allocating `q_out`, while padded calls keep the
    out-of-place zero-padding kernel."""
    launches: list[tuple[str, Any, tuple[Any, ...], dict[str, Any]]] = []

    class _FakeKernel:
        def __init__(self, name: str) -> None:
            self.name = name

        def __getitem__(self, grid: Any) -> Any:
            def _run(*args: Any, **kwargs: Any) -> None:
                launches.append((self.name, grid, args, kwargs))

            return _run

    monkeypatch.setattr(fcqc_mod.current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(
        fcqc_mod,
        "_fused_qrope64_inplace_kv_mxfp8_footer_insert_kernel",
        _FakeKernel("inplace64"),
    )
    monkeypatch.setattr(
        fcqc_mod,
        "_fused_qrope_kv_mxfp8_footer_insert_kernel",
        _FakeKernel("out_of_place"),
    )

    num_tokens = 4
    q = torch.zeros((num_tokens, num_heads_q, 512), dtype=torch.bfloat16)
    kv = torch.zeros((num_tokens, 512), dtype=torch.bfloat16)
    positions = torch.arange(num_tokens, dtype=torch.int64)
    slots = torch.arange(2, dtype=torch.int64)
    cos_sin = torch.zeros((16, 64), dtype=torch.float32)
    swa_cache = torch.zeros((2, 32, 528), dtype=torch.uint8)

    q_out = fcqc_mod.fused_qrope_kv_mxfp8_footer_insert(
        q, kv, swa_cache, slots, positions, cos_sin, num_heads_q
    )
    assert q_out is q
    assert len(launches) == 1
    name, grid, args, kwargs = launches[0]
    assert name == "inplace64"
    assert grid == (num_tokens, expected_grid_y)
    assert args[0] is q
    assert args[6] == num_tokens
    assert args[7] == 2
    assert args[8] == cos_sin.stride(0)
    assert args[9] == swa_cache.stride(0)
    assert kwargs["NUM_HEADS_Q"] == num_heads_q
    assert kwargs["HEADS_PER_CTA"] == expected_heads_per_cta
    assert kwargs["CACHE_BLOCK"] == 32

    # Zero-token unpadded call returns `q` directly without launching a kernel.
    launches.clear()
    q_empty = torch.zeros((0, num_heads_q, 512), dtype=torch.bfloat16)
    q_empty_out = fcqc_mod.fused_qrope_kv_mxfp8_footer_insert(
        q_empty,
        kv[:0],
        swa_cache,
        slots[:0],
        positions[:0],
        cos_sin,
        num_heads_q,
    )
    assert q_empty_out is q_empty
    assert launches == []

    # Padded call still allocates and uses the out-of-place zero-pad kernel.
    q_pad_out = fcqc_mod.fused_qrope_kv_mxfp8_footer_insert(
        q, kv, swa_cache, slots, positions, cos_sin, num_heads_q + 4
    )
    assert q_pad_out is not q
    assert q_pad_out.shape == (num_tokens, num_heads_q + 4, 512)
    assert len(launches) == 1
    assert launches[0][0] == "out_of_place"
    assert launches[0][1] == (num_tokens, num_heads_q + 5)


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
def test_fused_qrope64_inplace_tail_rope_bit_exact() -> None:
    """In-place 64-dim tail rotation matches full 512-dim identity+RoPE
    bit-exactly while leaving the 448 NoPE dims untouched."""
    torch.manual_seed(0)
    num_tokens, num_heads_q = 5, 10
    q_orig = torch.randn((num_tokens, num_heads_q, 512), dtype=torch.bfloat16)
    angles = torch.randn((16, 32), dtype=torch.float32)
    cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1)
    positions = torch.tensor([0, 3, 7, 11, 15], dtype=torch.int64)

    # Full 512-dim out-of-place kernel formula.
    q_f32 = q_orig.float()
    even_full, odd_full = q_f32.reshape(num_tokens, num_heads_q, 256, 2).unbind(-1)
    pair = torch.arange(256) - 224
    c_full = torch.where(
        pair >= 0,
        cos_sin[positions][:, pair.clamp(min=0)][:, None, :],
        torch.ones(1, dtype=torch.float32),
    )
    s_full = torch.where(
        pair >= 0,
        cos_sin[positions][:, 32 + pair.clamp(min=0)][:, None, :],
        torch.zeros(1, dtype=torch.float32),
    )
    rot_even_full = torch.where(
        pair >= 0, even_full * c_full - odd_full * s_full, even_full
    )
    rot_odd_full = torch.where(
        pair >= 0, odd_full * c_full + even_full * s_full, odd_full
    )
    expected = (
        torch.stack((rot_even_full, rot_odd_full), dim=-1)
        .reshape(num_tokens, num_heads_q, 512)
        .to(torch.bfloat16)
    )

    # In-place 64-dim tail kernel formula.
    q_inplace = q_orig.clone()
    tail_f32 = q_inplace[:, :, 448:].float()
    even_t, odd_t = tail_f32.reshape(num_tokens, num_heads_q, 32, 2).unbind(-1)
    c_t = cos_sin[positions, :32][:, None, :]
    s_t = cos_sin[positions, 32:64][:, None, :]
    q_inplace[:, :, 448:] = (
        torch.stack((even_t * c_t - odd_t * s_t, odd_t * c_t + even_t * s_t), dim=-1)
        .reshape(num_tokens, num_heads_q, 64)
        .to(torch.bfloat16)
    )

    assert torch.equal(q_inplace[:, :, :448], q_orig[:, :, :448])
    assert torch.equal(q_inplace, expected)


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
def test_nixl_compatibility_hash_distinguishes_cake_footer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NIXL compatibility hash matches when both peers enable Cake footer KV
    and rejects inline vs footer peers (including Exact-YOCO P->D handoff)."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        compute_nixl_compatibility_hash,
    )

    monkeypatch.setenv("VLLM_DSV41_MXFP8_KV", "1")

    def _cfg(kernel: str) -> Any:
        return types.SimpleNamespace(
            model_config=types.SimpleNamespace(
                model="deepseek-v4.1-flash",
                dtype=torch.bfloat16,
                get_total_num_kv_heads=lambda: 1,
                get_head_size=lambda: 512,
                get_total_num_hidden_layers=lambda: 61,
            ),
            cache_config=types.SimpleNamespace(cache_dtype="nvfp4_ds_mla"),
            scheduler_config=types.SimpleNamespace(
                disable_hybrid_kv_cache_manager=False
            ),
            speculative_config=None,
            kv_transfer_config=None,
            kernel_config=KernelConfig(flashinfer_sparse_mla_kernel=kernel),  # type: ignore[arg-type]
        )

    inline_hash = compute_nixl_compatibility_hash(
        _cfg("auto"), "FLASHINFER_MLA_SPARSE_DSV41"
    )
    cake_hash_p = compute_nixl_compatibility_hash(
        _cfg("cake"), "FLASHINFER_MLA_SPARSE_DSV41"
    )
    cake_hash_d = compute_nixl_compatibility_hash(
        _cfg("cake"), "FLASHINFER_MLA_SPARSE_DSV41"
    )
    assert cake_hash_p == cake_hash_d
    assert cake_hash_p != inline_hash
