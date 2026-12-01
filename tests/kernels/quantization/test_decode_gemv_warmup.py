# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Warmup compiles a decode GEMV form at every row count its policy takes:
steps outside CUDA graphs reach any of them."""

import weakref

import torch

from vllm.model_executor.kernels.linear import decode_gemv
from vllm.model_executor.kernels.linear.cute_dsl import fp8_gemv


def test_warm_rows_covers_every_row_count(monkeypatch):
    compiled = []
    monkeypatch.setattr(
        fp8_gemv,
        "prepare_fp8_gemv",
        lambda n, k, rows, device, config, *args, **kwargs: compiled.append(
            (n, k, rows, config, kwargs["gated"])
        ),
    )
    layer = torch.nn.Module()
    gemv = decode_gemv._DecodeGemv(
        blocks=torch.empty(576 // fp8_gemv.TILE_ROWS, 5120 // fp8_gemv.GROUP, 1),
        scales=torch.empty(1, dtype=torch.int32),
        counters=torch.empty(1, dtype=torch.int32),
        policy=decode_gemv.SM12X_DECODE_GEMV,
        fallback=lambda layer, x, bias: x,
        layer=weakref.ref(layer),
        index=0,
    )
    gemv.forms.add((None, False))
    monkeypatch.setattr(decode_gemv, "_GEMVS", [weakref.ref(gemv)])

    assert decode_gemv.warm_decode_gemv_rows() == 0

    max_rows = decode_gemv.SM12X_DECODE_GEMV.max_rows
    assert [rows for _, _, rows, _, _ in compiled] == list(range(1, max_rows + 1))
    assert {(n, k, gated) for n, k, _, _, gated in compiled} == {(576, 5120, False)}
    # Nine to twelve rows take two x tiles at the 12-row split.
    assert compiled[9][3] == fp8_gemv.GemvConfig(2, 4, 4)
