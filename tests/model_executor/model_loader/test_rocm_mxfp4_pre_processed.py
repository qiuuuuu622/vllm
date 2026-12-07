# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for ROCm AITER_MXFP4_BF16 pre-processed weight IPC/snapshot support."""

import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    prepare_pre_processed_mxfp4_moe_layer,
)
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod


def _make_method(backend: Mxfp4MoeBackend) -> Mxfp4MoEMethod:
    method = object.__new__(Mxfp4MoEMethod)
    method.mxfp4_backend = backend
    return method


def test_aiter_mxfp4_bf16_pre_processed_support_gated_by_arch(monkeypatch) -> None:
    method = _make_method(Mxfp4MoeBackend.AITER_MXFP4_BF16)
    fake_rocm = SimpleNamespace(is_rocm=lambda: True)
    fake_cuda = SimpleNamespace(is_rocm=lambda: False)

    monkeypatch.setitem(
        sys.modules,
        "vllm.platforms.rocm",
        SimpleNamespace(on_gfx1250=lambda: False),
    )
    with patch(
        "vllm.model_executor.layers.quantization.mxfp4.current_platform", fake_rocm
    ):
        assert method.supports_pre_processed_weights is True

    monkeypatch.setitem(
        sys.modules,
        "vllm.platforms.rocm",
        SimpleNamespace(on_gfx1250=lambda: True),
    )
    with patch(
        "vllm.model_executor.layers.quantization.mxfp4.current_platform", fake_rocm
    ):
        assert method.supports_pre_processed_weights is False

    with patch(
        "vllm.model_executor.layers.quantization.mxfp4.current_platform", fake_cuda
    ):
        assert method.supports_pre_processed_weights is False


def test_prepare_pre_processed_aiter_mxfp4_restores_shuffle_flag(monkeypatch) -> None:
    monkeypatch.delenv("AITER_BF16_FP8_MOE_BOUND", raising=False)
    layer = torch.nn.Module()
    layer.w13_weight = torch.nn.Parameter(
        torch.zeros((2, 4, 4), dtype=torch.uint8), requires_grad=False
    )
    layer.w2_weight = torch.nn.Parameter(
        torch.zeros((2, 4, 4), dtype=torch.uint8), requires_grad=False
    )

    prepare_pre_processed_mxfp4_moe_layer(Mxfp4MoeBackend.AITER_MXFP4_BF16, layer)

    assert getattr(layer.w13_weight, "is_shuffled", False) is True
    assert getattr(layer.w2_weight, "is_shuffled", False) is True
    assert os.environ.get("AITER_BF16_FP8_MOE_BOUND") == "0"
