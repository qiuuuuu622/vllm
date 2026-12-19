# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The eager warmup before a CUDA graph capture takes the captured dispatch.

b12x prepares a GEMM plan on the first eager call of its shape and raises when
a plan is first used under capture. The SM120 eager-only MXFP8 fusions of the
Kimi-K3.1 attention (DSA shared `fused_qkv_a_proj`/`g_proj` input, KDA
`o_norm -> o_proj`) therefore stay off in the warmup, so the warmup launches
the BF16 GEMMs the decode graph records.
"""

from __future__ import annotations

from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

import vllm.forward_context as forward_context
from vllm.config import CUDAGraphMode
from vllm.forward_context import (
    cudagraph_capture_warmup,
    in_cudagraph_capture_or_warmup,
)
from vllm.model_executor.kernels.linear.decode_gemv import SM12X_DECODE_GEMV
from vllm.model_executor.layers.mla import MultiHeadLatentAttentionWrapper
from vllm.models.kimi_k3.nvidia import kda as nvidia_kda
from vllm.models.kimi_k3.nvidia.kda import KimiK3DeltaAttention
from vllm.models.kimi_k3.nvidia.model import KimiRoutedOutputTransform

_ACTIVATION = "vllm.model_executor.layers.quantization.utils.mxfp8_activation"
# The largest decode graph: 32 requests x (1 + 4 DSpark tokens); and a step
# the decode GEMV serves.
_ROWS = (160, SM12X_DECODE_GEMV.max_rows)
_MODES = ("eager", "warmup", "capture")


class _FakeCudaTensor(torch.Tensor):
    @property
    def is_cuda(self) -> bool:
        return True


class _Prequantized:
    def __init__(self, rows: int):
        self.rows = rows


class _FnModule(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self._fn = fn

    def forward(self, *args, **kwargs):
        return self._fn(*args, **kwargs)


def _cuda_zeros(*shape: int) -> torch.Tensor:
    return torch.zeros(shape, dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)


def _kind(x: object) -> str:
    return "mxfp8" if isinstance(x, _Prequantized) else "bf16"


def _rows(x: object) -> int:
    return x.rows if isinstance(x, _Prequantized) else x.shape[0]


def _in_mode(monkeypatch: pytest.MonkeyPatch, mode: str, fn, *args, **kwargs):
    """Run `fn` eagerly, in a FULL capture warmup, or as if under capture."""
    with ExitStack() as stack:
        if mode == "warmup":
            stack.enter_context(cudagraph_capture_warmup(CUDAGraphMode.FULL))
        elif mode == "capture":
            patch = stack.enter_context(monkeypatch.context())
            patch.setattr(
                forward_context,
                "current_platform",
                SimpleNamespace(is_current_stream_capturing=lambda: True),
            )
        return fn(*args, **kwargs)


def test_capture_or_warmup_covers_both_phases(monkeypatch):
    assert in_cudagraph_capture_or_warmup() is False
    for cg_mode in (CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE):
        with cudagraph_capture_warmup(cg_mode):
            assert in_cudagraph_capture_or_warmup() is True
    with pytest.raises(RuntimeError), cudagraph_capture_warmup(CUDAGraphMode.FULL):
        raise RuntimeError
    assert in_cudagraph_capture_or_warmup() is False
    assert _in_mode(monkeypatch, "capture", in_cudagraph_capture_or_warmup) is True
    assert in_cudagraph_capture_or_warmup() is False


def _mla_wrapper(seen: dict[str, list[str]]) -> MultiHeadLatentAttentionWrapper:
    q_lora_rank, kv_lora_rank, rope, heads, head_dim = 128, 128, 64, 2, 192
    wrapper = MultiHeadLatentAttentionWrapper.__new__(MultiHeadLatentAttentionWrapper)
    torch.nn.Module.__init__(wrapper)
    wrapper.q_lora_rank = q_lora_rank
    wrapper.kv_lora_rank = kv_lora_rank
    wrapper.qk_rope_head_dim = rope
    wrapper.qk_nope_head_dim = head_dim - rope
    wrapper.qk_head_dim = head_dim
    wrapper.v_head_dim = 128
    wrapper.num_heads = heads
    wrapper.rotary_emb = None
    wrapper.indexer = None
    wrapper.is_sparse = False
    wrapper.skip_topk = True
    wrapper.fuse_qkv_rmsnorm = False
    wrapper.dcp_q_replicate = False
    wrapper._can_share_qkv_g_mxfp8_input = True
    wrapper._can_fuse_wkv_index_mxfp8_input = False
    wrapper._can_fuse_gate_o_proj_mxfp8 = False

    def _linear(name: str, width: int) -> _FnModule:
        def run(x):
            seen[name].append(_kind(x))
            return _cuda_zeros(_rows(x), width), None

        return _FnModule(run)

    wrapper.fused_qkv_a_proj = _linear(
        "fused_qkv_a_proj", q_lora_rank + kv_lora_rank + rope
    )
    wrapper.g_proj = _linear("g_proj", heads * wrapper.v_head_dim)
    wrapper.q_b_proj = _FnModule(
        lambda x: (_cuda_zeros(x.shape[0], heads * head_dim), None)
    )
    wrapper.q_a_layernorm = _FnModule(lambda x: x)
    wrapper.kv_a_layernorm = _FnModule(lambda x: x)
    wrapper.mla_attn = _FnModule(
        lambda *args, output_shape, **kwargs: _cuda_zeros(*output_shape)
    )
    return wrapper


@pytest.mark.parametrize("rows", _ROWS)
def test_mla_shared_mxfp8_input_warmup_matches_capture(monkeypatch, rows):
    monkeypatch.setattr(
        f"{_ACTIVATION}.quantize_mxfp8_rows_swizzled_activation",
        lambda hidden_states: _Prequantized(hidden_states.shape[0]),
    )
    kinds = {}
    for mode in _MODES:
        seen: dict[str, list[str]] = {"fused_qkv_a_proj": [], "g_proj": []}
        wrapper = _mla_wrapper(seen)
        _in_mode(
            monkeypatch,
            mode,
            wrapper.forward,
            torch.arange(rows),
            _cuda_zeros(rows, 256),
            skip_o_proj=True,
            return_gate_with_skip_o_proj=True,
        )
        kinds[mode] = seen

    eager = "mxfp8" if rows > SM12X_DECODE_GEMV.max_rows else "bf16"
    assert kinds["eager"] == {"fused_qkv_a_proj": [eager], "g_proj": [eager]}
    assert kinds["capture"] == {"fused_qkv_a_proj": ["bf16"], "g_proj": ["bf16"]}
    assert kinds["warmup"] == kinds["capture"]


class _CudaEmptyTorch:
    """`torch` of the KDA module, whose `empty` returns CUDA-flagged tensors."""

    def __getattr__(self, name: str):
        return getattr(torch, name)

    @staticmethod
    def empty(*args, **kwargs) -> torch.Tensor:
        return torch.empty(*args, **kwargs).as_subclass(_FakeCudaTensor)


def _kda(seen: list[str]) -> KimiK3DeltaAttention:
    heads, head_dim = 2, 128
    kda = KimiK3DeltaAttention.__new__(KimiK3DeltaAttention)
    torch.nn.Module.__init__(kda)
    kda.hidden_size = 256
    kda.head_dim = head_dim
    kda.local_num_heads = heads
    kda.local_projection_size = heads * head_dim
    kda.in_proj_padding = 0
    kda._projection_events = None
    kda._projection_aux_stream = None
    kda._projection_overlap_max_tokens = 0
    kda._can_fuse_o_norm_o_proj_mxfp8 = True
    kda.gemm_rs_ar = None
    kda.o_norm = SimpleNamespace(
        weight=torch.ones(head_dim), eps=1e-6, activation="sigmoid"
    )
    width = 4 * kda.local_projection_size + head_dim + heads
    kda.in_proj_qkvgfab = _FnModule(lambda x: (_cuda_zeros(x.shape[0], width), None))
    kda.f_b_proj = _FnModule(
        lambda f_a: (_cuda_zeros(f_a.shape[0], kda.local_projection_size), None)
    )
    # The recurrence leaves o_norm to the fused MXFP8 kernel when asked to.
    kda._forward = lambda core_attn_out, skip_o_norm, **kwargs: (
        core_attn_out.shape[1] if skip_o_norm else None
    )
    kda.o_proj = _FnModule(lambda x: (seen.append(_kind(x)) or x, None))
    return kda


@pytest.mark.parametrize("rows", _ROWS)
def test_kda_o_norm_mxfp8_warmup_matches_capture(monkeypatch, rows):
    monkeypatch.setattr(nvidia_kda, "torch", _CudaEmptyTorch())
    monkeypatch.setattr(
        f"{_ACTIVATION}.rms_norm_gated_mxfp8_swizzled",
        lambda core_attn_out, *args, **kwargs: _Prequantized(core_attn_out.shape[0]),
    )
    kinds = {}
    for mode in _MODES:
        seen: list[str] = []
        kda = _kda(seen)
        _in_mode(
            monkeypatch,
            mode,
            kda.forward,
            _cuda_zeros(rows, kda.hidden_size),
            torch.arange(rows),
        )
        kinds[mode] = seen

    assert kinds["eager"] == ["mxfp8" if rows > SM12X_DECODE_GEMV.max_rows else "bf16"]
    assert kinds["capture"] == ["bf16"]
    assert kinds["warmup"] == kinds["capture"]


def _routed_output_transform(seen: list[str]) -> KimiRoutedOutputTransform:
    xform = KimiRoutedOutputTransform.__new__(KimiRoutedOutputTransform)
    torch.nn.Module.__init__(xform)
    xform._can_fuse_norm_mxfp8 = True
    xform._fused_norm_in_features = 256
    xform.norm = _FnModule(lambda x: x)
    xform.norm.weight = torch.ones(256, dtype=torch.bfloat16)
    xform.norm.variance_epsilon = 1e-6

    def _up_proj(x):
        seen.append(_kind(x))
        return _cuda_zeros(_rows(x), 512), None

    xform.up_proj = _FnModule(_up_proj)
    xform.up_proj.quant_method = object()
    return xform


@pytest.mark.parametrize("rows", _ROWS)
def test_routed_output_transform_norm_mxfp8_warmup_matches_capture(monkeypatch, rows):
    monkeypatch.setattr(
        f"{_ACTIVATION}.rms_norm_mxfp8_swizzled",
        lambda hidden_states, *args, **kwargs: _Prequantized(hidden_states.shape[0]),
    )
    kinds = {}
    for mode in _MODES:
        seen: list[str] = []
        xform = _routed_output_transform(seen)
        _in_mode(
            monkeypatch,
            mode,
            xform.forward,
            _cuda_zeros(rows, 256),
        )
        kinds[mode] = seen

    assert kinds["eager"] == ["mxfp8" if rows > SM12X_DECODE_GEMV.max_rows else "bf16"]
    assert kinds["capture"] == ["bf16"]
    assert kinds["warmup"] == kinds["capture"]
