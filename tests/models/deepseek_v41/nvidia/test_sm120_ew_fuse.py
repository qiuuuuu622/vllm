# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for SM120 elementwise-chain elimination & prefill tax patches:
1. `VLLM_CAKE_FUSED_MXFP8_FAST_TAIL`: single-launch vectorized Triton MXFP8Rows
   tail zero+scale-127 fill & PIECEWISE redundant `init_padding` elimination.
2. `VLLM_DSV41_TP_PREFILL_MHC_FFN_MXFP8`: M > 1024 SM12x prefill TP8 mHC
   inplace_residual + fused FFN MXFP8 (`QUANT_HUMMING_COMPACT`) + `prepare()`
   `collapse_opt` warmup alignment.
3. `VLLM_DSV41_TP_FAST_ROUTING_FUSED_MAX_ROWS`: default-32 row ceiling curing
   the 1-CTA `FusedTopkAlign` SFU cliff at M=64..128.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tests.models.deepseek_v41.nvidia.ampere_mhc_cpu import load_ampere_mhc, mk_module

pytestmark = pytest.mark.cpu_test

_REPO_ROOT = Path(__file__).resolve().parents[4]


def _ensure_pkg_stubs(monkeypatch: pytest.MonkeyPatch, paths: dict[str, Path]) -> None:
    for name, path in paths.items():
        if name not in sys.modules:
            pkg = mk_module(name)
            pkg.__path__ = [str(path)]
            monkeypatch.setitem(sys.modules, name, pkg)


def _load_flashinfer_sparse(monkeypatch: pytest.MonkeyPatch):
    """Import `flashinfer_sparse` on CPU hosts lacking optional serving deps."""
    mod_name = "vllm.models.deepseek_v41.nvidia.flashinfer_sparse"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    try:
        return importlib.import_module(mod_name)
    except ImportError:
        pass

    _ensure_pkg_stubs(
        monkeypatch,
        {
            "vllm.model_executor": _REPO_ROOT / "vllm/model_executor",
            "vllm.model_executor.kernels": _REPO_ROOT / "vllm/model_executor/kernels",
            "vllm.model_executor.kernels.linear": (
                _REPO_ROOT / "vllm/model_executor/kernels/linear"
            ),
            "vllm.model_executor.kernels.linear.mxfp8": (
                _REPO_ROOT / "vllm/model_executor/kernels/linear/mxfp8"
            ),
            "vllm.models": _REPO_ROOT / "vllm/models",
            "vllm.models.deepseek_v4": _REPO_ROOT / "vllm/models/deepseek_v4",
            "vllm.models.deepseek_v4.nvidia": (
                _REPO_ROOT / "vllm/models/deepseek_v4/nvidia"
            ),
            "vllm.models.deepseek_v4.nvidia.ops": (
                _REPO_ROOT / "vllm/models/deepseek_v4/nvidia/ops"
            ),
            "vllm.models.deepseek_v41": _REPO_ROOT / "vllm/models/deepseek_v41",
            "vllm.models.deepseek_v41.common": (
                _REPO_ROOT / "vllm/models/deepseek_v41/common"
            ),
            "vllm.models.deepseek_v41.nvidia": (
                _REPO_ROOT / "vllm/models/deepseek_v41/nvidia"
            ),
            "vllm.models.deepseek_v41.nvidia.ops": (
                _REPO_ROOT / "vllm/models/deepseek_v41/nvidia/ops"
            ),
            "vllm.v1": _REPO_ROOT / "vllm/v1",
            "vllm.v1.attention": _REPO_ROOT / "vllm/v1/attention",
            "vllm.v1.attention.backends": _REPO_ROOT / "vllm/v1/attention/backends",
            "vllm.v1.attention.backends.mla": (
                _REPO_ROOT / "vllm/v1/attention/backends/mla"
            ),
            "vllm.v1.worker": _REPO_ROOT / "vllm/v1/worker",
        },
    )

    class _DummyBase:
        pass

    class _DummyCUDAGraphMode:
        NONE = "NONE"
        FULL = "FULL"
        PIECEWISE = "PIECEWISE"

    cfg_stub = mk_module(
        "vllm.config",
        CUDAGraphMode=_DummyCUDAGraphMode,
        VllmConfig=object,
        get_current_vllm_config_or_none=lambda: None,
    )
    cfg_stub.__path__ = [str(_REPO_ROOT / "vllm/config")]
    stubs = [
        cfg_stub,
        mk_module("vllm.config.cache", CacheDType=object),
        mk_module(
            "vllm.forward_context",
            get_forward_context=lambda: SimpleNamespace(
                attn_metadata=None, cudagraph_runtime_mode=_DummyCUDAGraphMode.NONE
            ),
            in_cudagraph_capture_warmup=lambda: False,
            in_piecewise_cudagraph_capture_warmup=lambda: False,
            is_forward_context_available=lambda: False,
        ),
        mk_module(
            "vllm.models.deepseek_v4.nvidia.flashinfer_sparse",
            _require_flashinfer_dsv4_workspace_bytes=lambda *a, **k: None,
            get_flashinfer_dsv4_workspace=lambda *a, **k: None,
            packed_block_span=lambda *a, **k: 0,
            pad_to_supported_q_heads=lambda h: h,
            required_sm120_sparse_topk=lambda *a, **k: 0,
            sm120_splitk_workspace_bytes=lambda *a, **k: 0,
        ),
        mk_module(
            "vllm.models.deepseek_v4.nvidia.ops.o_proj",
            compute_fp8_einsum_recipe=lambda *a, **k: ((1, 1, 32), False),
        ),
        mk_module(
            "vllm.models.deepseek_v41.attention",
            DeepseekV4Attention=_DummyBase,
        ),
        mk_module(
            "vllm.models.deepseek_v41.common.ops",
            build_flashinfer_mixed_sparse_indices=lambda *a, **k: None,
            compute_global_topk_indices_and_lens=lambda *a, **k: (None, None),
        ),
        mk_module(
            "vllm.models.deepseek_v41.nvidia.ops.o_proj",
            _can_consume_b12x_grouped_mxfp8_wo_a=lambda *a, **k: False,
            _can_consume_b12x_single_mxfp8_wo_a=lambda *a, **k: False,
            _can_fuse_b12x_wo_a_to_wo_b=lambda *a, **k: False,
            _is_b12x_mxfp8_rows=lambda obj: hasattr(obj, "values")
            and hasattr(obj, "scale_mma"),
            dsv41_o_proj=lambda *a, **k: None,
            register_dsv41_o_proj_warmup=lambda *a, **k: None,
        ),
        mk_module(
            "vllm.models.deepseek_v41.sparse_mla",
            DeepseekV4FlashMLAMetadata=object,
            DeepseekV4SparseMLABackend=_DummyBase,
            DeepseekV4SparseMLAMetadataBuilder=_DummyBase,
            DeepseekV41SparseSWAMetadataBuilder=_DummyBase,
        ),
        mk_module(
            "vllm.utils.b12x",
            get_b12x_wo_mxfp8=lambda: None,
        ),
        mk_module(
            "vllm.utils.flashinfer",
            flashinfer_trtllm_batch_decode_sparse_mla_dsv4=lambda *a, **k: None,
        ),
        mk_module(
            "vllm.v1.attention.backend",
            AttentionCGSupport=SimpleNamespace(
                ALWAYS=0,
                UNIFORM_BATCH=1,
                UNIFORM_SINGLE_TOKEN_DECODE=2,
                NEVER=3,
            ),
            CommonAttentionMetadata=object,
            MultipleOf=object,
            max_decode_query_len=lambda *a, **k: 1,
        ),
        mk_module(
            "vllm.v1.attention.backends.mla.sparse_swa",
            DeepseekSparseSWABackend=_DummyBase,
            DeepseekSparseSWAMetadata=object,
        ),
        mk_module(
            "vllm.v1.attention.backends.mla.sparse_utils",
            align_blocks_to_rows=lambda *a, **k: 0,
            block_stride_rows=lambda *a, **k: 0,
            sm120_decode_row_chunks=lambda n: (slice(0, n),),
        ),
        mk_module(
            "vllm.v1.kv_cache_interface",
            AttentionSpec=object,
            KVCacheSpec=object,
            MLAAttentionSpec=object,
        ),
        mk_module(
            "vllm.v1.worker.ubatching",
            dbo_token_rows=lambda x: x,
        ),
    ]
    for mod in stubs:
        if mod.__name__ not in sys.modules:
            monkeypatch.setitem(sys.modules, mod.__name__, mod)

    return importlib.import_module(mod_name)


def _load_mhc_mod(monkeypatch: pytest.MonkeyPatch):
    """Import `vllm.models.deepseek_v41.nvidia.ops.mhc` cleanly on CPU."""
    mod_name = "vllm.models.deepseek_v41.nvidia.ops.mhc"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    try:
        return importlib.import_module(mod_name)
    except ImportError:
        pass

    _ensure_pkg_stubs(
        monkeypatch,
        {
            "vllm.model_executor": _REPO_ROOT / "vllm/model_executor",
            "vllm.model_executor.kernels": _REPO_ROOT / "vllm/model_executor/kernels",
            "vllm.model_executor.kernels.mhc": (
                _REPO_ROOT / "vllm/model_executor/kernels/mhc"
            ),
            "vllm.model_executor.layers": _REPO_ROOT / "vllm/model_executor/layers",
            "vllm.model_executor.layers.fused_moe": (
                _REPO_ROOT / "vllm/model_executor/layers/fused_moe"
            ),
            "vllm.model_executor.layers.fused_moe.prepare_finalize": (
                _REPO_ROOT / "vllm/model_executor/layers/fused_moe/prepare_finalize"
            ),
            "vllm.models": _REPO_ROOT / "vllm/models",
            "vllm.models.deepseek_v41": _REPO_ROOT / "vllm/models/deepseek_v41",
            "vllm.models.deepseek_v41.nvidia": (
                _REPO_ROOT / "vllm/models/deepseek_v41/nvidia"
            ),
            "vllm.models.deepseek_v41.nvidia.ops": (
                _REPO_ROOT / "vllm/models/deepseek_v41/nvidia/ops"
            ),
        },
    )
    stubs = [
        mk_module("vllm.config", VllmConfig=object),
        mk_module(
            "vllm.distributed",
            get_tp_group=lambda: SimpleNamespace(all_reduce=lambda x: x),
        ),
        mk_module("vllm.forward_context", in_piecewise_cudagraph=lambda: False),
        mk_module(
            "vllm.model_executor.kernels.mhc.tilelang",
            mhc_fused_post_pre_delayed_tilelang=lambda *a, **k: None,
            mhc_post_tilelang=lambda *a, **k: None,
            mhc_pre_delayed_tilelang=lambda *a, **k: None,
        ),
        mk_module(
            "vllm.model_executor.layers.fused_moe.moe_output",
            MoEOutput=type("MoEOutput", (), {}),
            UnfinalizedMoEOutput=type("UnfinalizedMoEOutput", (), {}),
            finalize_moe_output=lambda x: x,
        ),
        mk_module(
            "vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma",
            flush_pending_chunk_combine=lambda: None,
            has_pending_chunk_combine=lambda: False,
            pop_pending_chunk_combine=lambda x: None,
            wait_pending_chunk_combine=lambda p: None,
        ),
        mk_module("vllm.utils.deep_gemm", is_deep_gemm_supported=lambda: False),
        mk_module("vllm.utils.import_utils", has_cutedsl=lambda: False),
        mk_module(
            "vllm.models.deepseek_v41.nvidia.ops.mega_mhc",
            can_use_mega_mhc=lambda *a, **k: False,
            mhc_shifted_post_pre_deep_gemm=lambda *a, **k: None,
        ),
    ]
    for mod in stubs:
        if mod.__name__ not in sys.modules:
            monkeypatch.setitem(sys.modules, mod.__name__, mod)

    return importlib.import_module(mod_name)


def test_new_env_vars_defaults_and_compile_factors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm.envs as envs
    from vllm.envs_compile_factors import COMPILE_FACTORS

    monkeypatch.delenv("VLLM_CAKE_FUSED_MXFP8_FAST_TAIL", raising=False)
    monkeypatch.delenv("VLLM_DSV41_TP_PREFILL_MHC_FFN_MXFP8", raising=False)
    monkeypatch.delenv("VLLM_DSV41_TP_FAST_ROUTING_FUSED_MAX_ROWS", raising=False)

    assert envs.VLLM_CAKE_FUSED_MXFP8_FAST_TAIL is False
    assert envs.VLLM_DSV41_TP_PREFILL_MHC_FFN_MXFP8 is False
    assert envs.VLLM_DSV41_TP_FAST_ROUTING_FUSED_MAX_ROWS == 32

    for raw, expected in (("0", False), ("false", False), ("1", True), ("true", True)):
        monkeypatch.setenv("VLLM_CAKE_FUSED_MXFP8_FAST_TAIL", raw)
        assert envs.VLLM_CAKE_FUSED_MXFP8_FAST_TAIL is expected
        monkeypatch.setenv("VLLM_DSV41_TP_PREFILL_MHC_FFN_MXFP8", raw)
        assert envs.VLLM_DSV41_TP_PREFILL_MHC_FFN_MXFP8 is expected

    for raw, expected in (("0", 0), ("32", 32), ("64", 64), ("128", 128), ("-5", 0)):
        monkeypatch.setenv("VLLM_DSV41_TP_FAST_ROUTING_FUSED_MAX_ROWS", raw)
        actual = envs.VLLM_DSV41_TP_FAST_ROUTING_FUSED_MAX_ROWS
        assert actual == expected

    assert "VLLM_CAKE_FUSED_MXFP8_FAST_TAIL" in COMPILE_FACTORS
    assert "VLLM_DSV41_TP_PREFILL_MHC_FFN_MXFP8" in COMPILE_FACTORS
    assert "VLLM_DSV41_TP_FAST_ROUTING_FUSED_MAX_ROWS" in COMPILE_FACTORS


def _simulate_fused_zero_tail_kernel_cpu(
    values_base: torch.Tensor,
    scale_phys_u8: torch.Tensor,
    start_row: int,
    end_row: int,
) -> None:
    """Bit-exact CPU simulation of `_fused_zero_mxfp8_rows_tail_kernel`."""
    num_groups, alloc_tokens, hidden = values_base.shape
    assert hidden == 4096
    m_tiles = scale_phys_u8.shape[1]
    k_tiles = scale_phys_u8.shape[2]
    assert k_tiles == 32
    tail_rows = end_row - start_row

    val_u32 = values_base.view(torch.uint8).view(torch.int32).reshape(-1)
    sf_u32 = scale_phys_u8.view(torch.int32).reshape(-1)
    row_words = 1024
    for pid in range(num_groups * tail_rows):
        g = pid // tail_rows
        r = start_row + (pid - g * tail_rows)
        val_base = (g * alloc_tokens + r) * row_words
        val_u32[val_base : val_base + row_words] = 0

        m_tile = r >> 7
        r4 = (r >> 5) & 3
        r32 = r & 31
        sf_base = (g * m_tiles + m_tile) * k_tiles
        for kt in range(k_tiles):
            sf_off = ((sf_base + kt) * 32 + r32) * 4 + r4
            sf_u32[sf_off] = 0x7F7F7F7F


@pytest.mark.parametrize(
    ("num_groups", "alloc_tokens", "start_row", "end_row"),
    [
        (1, 32, 0, 1),
        (1, 64, 17, 64),
        (8, 64, 54, 64),
        (8, 96, 54, 96),
        (8, 144, 0, 144),
        (8, 256, 127, 256),
        (8, 300, 127, 257),
        (8, 512, 384, 512),
        (8, 272, 259, 272),
    ],
)
def test_fused_zero_mxfp8_rows_tail_bit_exact_vs_reference(
    monkeypatch: pytest.MonkeyPatch,
    num_groups: int,
    alloc_tokens: int,
    start_row: int,
    end_row: int,
) -> None:
    fs = _load_flashinfer_sparse(monkeypatch)
    m_tiles = (alloc_tokens + 127) // 128

    g = torch.Generator().manual_seed(
        num_groups * 10000 + alloc_tokens * 100 + start_row
    )
    vals_init = torch.randint(
        1, 250, (num_groups, alloc_tokens, 4096), dtype=torch.uint8, generator=g
    )
    scales_init = torch.randint(
        1,
        120,
        (num_groups, m_tiles, 32, 32, 4, 4),
        dtype=torch.uint8,
        generator=g,
    )

    ref_vals = vals_init.clone().view(torch.float8_e4m3fn)
    ref_scales = scales_init.clone()
    ref_vals[:, start_row:end_row, :].zero_()
    fs._fill_swizzled_scale_tail_rows(ref_scales, start_row, end_row)

    got_vals = vals_init.clone().view(torch.float8_e4m3fn)
    got_scales = scales_init.clone()
    _simulate_fused_zero_tail_kernel_cpu(got_vals, got_scales, start_row, end_row)

    assert torch.equal(got_vals.view(torch.uint8), ref_vals.view(torch.uint8))
    assert torch.equal(got_scales, ref_scales)
    # Prefix rows [0, start_row) must remain completely untouched.
    if start_row > 0:
        assert torch.equal(
            got_vals.view(torch.uint8)[:, :start_row, :], vals_init[:, :start_row, :]
        )


def test_fused_zero_mxfp8_rows_tail_kernel_ast_and_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fs = _load_flashinfer_sparse(monkeypatch)

    # Verify kernel AST: int64 indexing and packed 0x7F7F7F7F store.
    fn = getattr(fs._fused_zero_mxfp8_rows_tail_kernel, "fn", None)
    if fn is None:
        fn = fs._fused_zero_mxfp8_rows_tail_kernel
    src = textwrap.dedent(inspect.getsource(fn))
    tree = ast.parse(src)
    assert "0x7F7F7F7F" in src or "2139062143" in src
    assert "tl.int64" in src
    assert isinstance(tree, ast.Module)

    # CPU tensors must cleanly return False (fallback to stock PyTorch).
    cpu_vals = torch.empty((2, 16, 4096), dtype=torch.float8_e4m3fn)
    cpu_scales = torch.empty((2, 1, 32, 32, 4, 4), dtype=torch.uint8)
    assert fs._fused_zero_mxfp8_rows_tail(cpu_vals, cpu_scales, 8, 16) is False
    # Empty range is a valid no-op returning True.
    assert fs._fused_zero_mxfp8_rows_tail(cpu_vals, cpu_scales, 16, 16) is True

    # Simulate CUDA tensors & verify capture-before-warmup safety guard.
    launched: list[tuple[Any, ...]] = []

    class _FakeTritonKernel:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                launched.append((grid, args, kwargs))

            return _launch

    class _FakeCudaTensor:
        def __init__(
            self,
            shape: tuple[int, ...],
            dtype: torch.dtype,
            *,
            contig: bool = True,
            ptr: int = 1024,
        ) -> None:
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.is_cuda = True
            self.device = SimpleNamespace(type="cuda", index=0)
            self._contig = contig
            self._ptr = ptr

        def element_size(self) -> int:
            return 1

        def is_contiguous(self) -> bool:
            return self._contig

        def data_ptr(self) -> int:
            return self._ptr

        def view(self, _dtype: torch.dtype):
            return self

    monkeypatch.setattr(fs, "_fused_zero_mxfp8_rows_tail_kernel", _FakeTritonKernel())
    monkeypatch.setattr(fs, "_FUSED_ZERO_TAIL_WARMED_DEVICES", set())
    fake_v = _FakeCudaTensor((8, 64, 4096), torch.float8_e4m3fn)
    fake_s = _FakeCudaTensor((8, 1, 32, 32, 4, 4), torch.uint8)

    # Capturing before warmup -> returns False without launching Triton JIT.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert fs._fused_zero_mxfp8_rows_tail(fake_v, fake_s, 54, 64) is False
    assert launched == []

    # Eager call -> launches kernel with grid=(8*10,) and records warmed device.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert fs._fused_zero_mxfp8_rows_tail(fake_v, fake_s, 54, 64) is True
    assert len(launched) == 1
    assert launched[0][0] == (80,)
    assert launched[0][1][2:6] == (64, 1, 54, 10)
    assert 0 in fs._FUSED_ZERO_TAIL_WARMED_DEVICES

    # Capturing AFTER warmup -> launches cleanly!
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert fs._fused_zero_mxfp8_rows_tail(fake_v, fake_s, 32, 64) is True
    assert len(launched) == 2
    assert launched[1][0] == (256,)


def test_alloc_attn_out_init_padding_and_zero_tail_gating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fs = _load_flashinfer_sparse(monkeypatch)

    # Check _alloc_attn_out passes init_padding=not fast_tail on mixed path.
    captured_init: list[bool] = []

    def fake_alloc(num_tokens, device, *, num_groups=8, init_padding=False):
        captured_init.append(init_padding)
        return "ALLOC_OK"

    monkeypatch.setattr(fs, "_alloc_mxfp8_rows", fake_alloc)
    dummy_layer = SimpleNamespace(
        prefix="model.layers.0.self_attn",
        n_local_heads=64,
        n_local_groups=8,
        _can_use_cake_fused_mxfp8_prefill=lambda *a, **k: False,
        _can_use_cake_fused_mxfp8_decode=lambda *a, **k: False,
        _can_use_cake_fused_mxfp8_mixed=lambda *a, **k: True,
    )
    hs = torch.empty((64, 5120), dtype=torch.bfloat16)

    monkeypatch.setenv("VLLM_CAKE_FUSED_MXFP8", "1")
    monkeypatch.setenv("VLLM_CAKE_FUSED_MXFP8_FAST_TAIL", "0")
    fs.DeepseekV4FlashInferSM120Attention._alloc_attn_out(dummy_layer, 64, hs)
    assert captured_init[-1] is True

    monkeypatch.setenv("VLLM_CAKE_FUSED_MXFP8_FAST_TAIL", "1")
    fs.DeepseekV4FlashInferSM120Attention._alloc_attn_out(dummy_layer, 64, hs)
    assert captured_init[-1] is False

    # Check _zero_mxfp8_rows_tail calls fused helper when enabled and stock when OFF.
    fused_calls: list[tuple[int, int]] = []
    monkeypatch.setattr(
        fs,
        "_fused_zero_mxfp8_rows_tail",
        lambda _v, _s, start, end: fused_calls.append((start, end)) or True,
    )
    vals_base = torch.ones((2, 64, 4096), dtype=torch.uint8).view(torch.float8_e4m3fn)
    scales_base = torch.ones((2, 1, 32, 32, 4, 4), dtype=torch.uint8)
    mxfp8_rows = SimpleNamespace(
        values=vals_base.as_strided((64, 4096, 2), (4096, 1, 64 * 4096)),
        scale_mma=scales_base.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
    )

    monkeypatch.setenv("VLLM_CAKE_FUSED_MXFP8_FAST_TAIL", "1")
    fs._zero_mxfp8_rows_tail(mxfp8_rows, 48, 64)
    assert fused_calls == [(48, 64)]

    # When OFF: falls back to exact stock zero_() + _fill_swizzled_scale_tail_rows.
    monkeypatch.setenv("VLLM_CAKE_FUSED_MXFP8_FAST_TAIL", "0")
    fs._zero_mxfp8_rows_tail(mxfp8_rows, 48, 64)
    assert len(fused_calls) == 1
    assert bool((vals_base.view(torch.uint8)[:, 48:64, :] == 0).all())
    assert bool((vals_base.view(torch.uint8)[:, :48, :] == 1).all())


@pytest.mark.parametrize(
    ("tp_mhc", "tp_prefill_mhc", "expect_fused"),
    [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (True, True, True),
    ],
)
def test_mhc_shifted_post_pre_prefill_tp_ffn_mxfp8_gating(
    monkeypatch: pytest.MonkeyPatch,
    tp_mhc: bool,
    tp_prefill_mhc: bool,
    expect_fused: bool,
) -> None:
    mhc = _load_mhc_mod(monkeypatch)

    monkeypatch.setenv("VLLM_DSV41_TP_MHC_FFN_MXFP8", "1" if tp_mhc else "0")
    monkeypatch.setenv(
        "VLLM_DSV41_TP_PREFILL_MHC_FFN_MXFP8", "1" if tp_prefill_mhc else "0"
    )
    monkeypatch.setenv("VLLM_DSV41_FUSED_AR_POST_COLLAPSE", "0")

    ar_called = []
    monkeypatch.setattr(
        mhc,
        "get_tp_group",
        lambda: SimpleNamespace(all_reduce=lambda x: (ar_called.append(1) or x)),
    )
    monkeypatch.setattr(mhc, "_ampere_mhc", lambda *a, **k: False)
    monkeypatch.setattr(mhc, "_split_projection", lambda *a, **k: False)
    monkeypatch.setattr(mhc, "can_use_mega_mhc", lambda *a, **k: False)
    monkeypatch.setattr(mhc, "_sm12x_prefill_mhc", lambda *a, **k: True)

    captured_kwargs: dict[str, Any] = {}

    def fake_prefill(*args, **kwargs):
        captured_kwargs.update(kwargs)
        return ("res", "post", "comb", "layer_in", "pre", "aux")

    monkeypatch.setattr(mhc, "_sm12x_prefill_shifted_post_pre", fake_prefill)

    m = 2048
    x = torch.empty((m, 64), dtype=torch.bfloat16)
    res = torch.empty((m, 4, 64), dtype=torch.bfloat16)
    post = torch.empty((m, 4, 1), dtype=torch.float32)
    comb = torch.empty((m, 4, 4), dtype=torch.float32)
    fn = torch.empty((24, 256), dtype=torch.float32)
    scale = torch.ones((3,), dtype=torch.float32)
    base = torch.zeros((24,), dtype=torch.float32)
    norm_w = torch.ones((64,), dtype=torch.bfloat16)
    mxfp8_out: list[Any] = []

    mhc.mhc_shifted_post_pre(
        x,
        res,
        post,
        comb,
        fn,
        scale,
        base,
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        norm_weight=norm_w,
        reduce_results=True,
        inplace_residual=True,
        mxfp8_mode=2,
        mxfp8_out=mxfp8_out,
    )

    assert len(ar_called) == 1
    assert captured_kwargs["inplace_residual"] is expect_fused
    assert captured_kwargs["mxfp8_mode"] == (2 if expect_fused else 0)
    assert (captured_kwargs["mxfp8_out"] is mxfp8_out) is expect_fused


@pytest.mark.parametrize("collapse_opt", [False, True])
def test_ampere_mhc_prepare_warms_collapse_opt_launchers(
    monkeypatch: pytest.MonkeyPatch,
    collapse_opt: bool,
) -> None:
    ampere_mhc = load_ampere_mhc(monkeypatch)

    monkeypatch.setenv("VLLM_DSV41_PREFILL_MHC_PRENORM", "fused")
    monkeypatch.setenv(
        "VLLM_DSV41_PREFILL_MHC_COLLAPSE_OPT", "1" if collapse_opt else "0"
    )
    monkeypatch.setenv("VLLM_DSV41_MHC_FUSE_MXFP8", "1")
    monkeypatch.setenv("VLLM_DSV41_FUSE_WAVE_COMBINE_MHC", "0")
    monkeypatch.setenv("VLLM_DSV41_MHC_POST_V2_PREFETCH", "0")
    monkeypatch.setenv("VLLM_DSV41_MHC_POST_V2_PREFETCH_FULL_M", "0")
    monkeypatch.setenv("VLLM_DSV41_MHC_POST_CUTE", "0")
    monkeypatch.setenv("VLLM_DSV41_FUSED_FINAL_MHC_NORM", "0")
    monkeypatch.setenv("VLLM_DSV41_MHC_COEFF_MMA", "0")

    monkeypatch.setattr(
        ampere_mhc,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: True,
            is_device_capability_family=lambda fam: fam == 120,
        ),
    )

    # Stub all prepare dependencies to record exact launcher args.
    for fn_name in (
        "_counters",
        "_select_first_stream",
        "_post_collapse_kernel",
        "_coefficients_mma_kernel",
        "_coefficients_kernel",
        "_stats_finish_kernel",
        "_prenorm_accum_buf",
        "_collapsed_scratch_buf",
        "_accum_buf_p2",
        "_counters_p2",
        "_coefficients_mma_p2_pdl_launcher",
    ):
        monkeypatch.setattr(ampere_mhc, fn_name, lambda *a, **k: None)
    monkeypatch.setattr(ampere_mhc, "_mma_slice", lambda *a, **k: 128)

    mma_calls: list[tuple[Any, ...]] = []
    collapse_calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(
        ampere_mhc,
        "_post_prenorm_fused_mma_launcher",
        lambda *a, **k: mma_calls.append(a),
    )
    monkeypatch.setattr(
        ampere_mhc,
        "_collapse_norm_stats_finish_launcher",
        lambda *a, **k: collapse_calls.append(a),
    )

    ampere_mhc.prepare(0, 5120)

    # Both PostPrenormFusedMma launchers and all 3 CollapseNormStatsFinish quant
    # modes must warm with the active collapse_opt flag!
    assert mma_calls == [
        (0, 5120, False, ampere_mhc.MMA_SLICE, True, collapse_opt),
        (0, 5120, True, ampere_mhc.MMA_SLICE, True, collapse_opt),
    ]
    assert collapse_calls == [
        (0, 5120, ampere_mhc.QUANT_NONE, collapse_opt),
        (0, 5120, ampere_mhc.QUANT_B12X_SWIZZLED, collapse_opt),
        (0, 5120, ampere_mhc.QUANT_HUMMING_COMPACT, collapse_opt),
    ]
