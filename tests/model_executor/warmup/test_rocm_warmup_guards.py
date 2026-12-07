# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for non-CUDA warmup guards (0rz/vllm#310)."""

from __future__ import annotations

import builtins
from types import SimpleNamespace
from unittest.mock import patch

from vllm.model_executor.kernels.attention.dsa.dcp_topk_pcie_calibration import (
    warmup_dcp_topk_pcie_sharded_policy,
)
from vllm.model_executor.kernels.linear import decode_gemv
from vllm.v1.attention.ops.dcp_comm_calibration import warmup_dcp_combine_policy


def _block_cuda_imports(monkeypatch):
    real_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "cutlass" or name.startswith("cutlass.") or name == "cuda" or name.startswith("cuda."):
            raise ModuleNotFoundError(f"Blocked CUDA-only import: {name}")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded_import)


def test_dcp_warmup_calibrations_skip_on_non_cuda(monkeypatch):
    _block_cuda_imports(monkeypatch)
    fake_platform = SimpleNamespace(is_cuda=lambda: False)
    worker = SimpleNamespace()
    with (
        patch("vllm.platforms.current_platform", fake_platform),
        patch("torch.cuda.is_available", return_value=True),
    ):
        warmup_dcp_topk_pcie_sharded_policy(worker)  # type: ignore[arg-type]
        warmup_dcp_combine_policy(worker)  # type: ignore[arg-type]


def test_warm_decode_gemv_rows_skips_on_empty_or_non_cuda(monkeypatch):
    _block_cuda_imports(monkeypatch)
    fake_platform = SimpleNamespace(is_cuda=lambda: False)
    with (
        patch.object(decode_gemv, "_GEMVS", []),
        patch("vllm.platforms.current_platform", fake_platform),
    ):
        assert decode_gemv.warm_decode_gemv_rows() == 0

    with (
        patch.object(decode_gemv, "_GEMVS", [lambda: None]),
        patch("vllm.platforms.current_platform", fake_platform),
    ):
        assert decode_gemv.warm_decode_gemv_rows() == 0
