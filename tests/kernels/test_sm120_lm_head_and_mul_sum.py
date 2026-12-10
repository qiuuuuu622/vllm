# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-runnable unit tests for SM120 `ll_bf16` LM head dispatch and
`moe_fused_mul_sum` tiling/launch geometry (Refs #247)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.kernels.linear.cost_model import DeviceSpec
from vllm.model_executor.kernels.linear.cute_dsl import _ll_bf16_sm12x as sm12x
from vllm.model_executor.kernels.linear.cute_dsl import ll_bf16
from vllm.model_executor.layers import utils as layer_utils
from vllm.model_executor.layers.fused_moe import moe_fused_mul_sum as mfms


def _mock_sm120(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm import platforms

    monkeypatch.setattr(platforms.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        platforms.current_platform,
        "is_device_capability",
        lambda cap: False,
    )
    monkeypatch.setattr(
        platforms.current_platform,
        "is_device_capability_family",
        lambda family: family == 120,
    )
    monkeypatch.setattr(
        platforms.current_platform,
        "get_device_capability",
        lambda device_index=0: (12, 0),
    )
    # RTX PRO 6000: the cost model's device limits.
    device = DeviceSpec(188, 102400, 101376, 65536, 1536, 128 << 20, 1.792e12, 2.43e9)
    monkeypatch.setattr(sm12x, "device_spec", lambda index: device)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)


def test_ll_bf16_dispatch_sm120_lm_head_uses_splitk1_stages2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SM120 wide-N LM head (`K=5120, N=16160`) uses `dotprod` for M=1..4 and
    `splitk(1, 2)` for M=5..16 instead of `(2, 4)`."""
    _mock_sm120(monkeypatch)
    kernel = ll_bf16.LLBf16Gemm()

    for m in (1, 2, 4):
        key = kernel.dispatch(M=m, K=5120, N=16160, output_dtype=torch.bfloat16)
        assert key.backend == "dotprod"
        assert m == key.M
        assert key.K == 5120
        assert key.output_dtype == torch.bfloat16

    for m in (5, 6, 12, 16):
        key = kernel.dispatch(M=m, K=5120, N=16160, output_dtype=torch.bfloat16)
        assert key == kernel.CompileKey(
            backend="splitk",
            split_k=1,
            num_stages=2,
            output_dtype=torch.bfloat16,
        )

    # Narrow projections keep SM120's default (2, 4) split-K.
    narrow = kernel.dispatch(M=12, K=5120, N=1024, output_dtype=torch.bfloat16)
    assert narrow == kernel.CompileKey(
        backend="splitk",
        split_k=2,
        num_stages=4,
        output_dtype=torch.bfloat16,
    )


def test_supports_sm12x_ll_bf16_lm_head_predicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_sm120(monkeypatch)
    monkeypatch.setattr(ll_bf16, "is_available", lambda: True)
    ll_bf16._low_batch_supported.cache_clear()
    try:
        assert ll_bf16.supports_sm12x_ll_bf16_lm_head(5120, 16160)
        assert ll_bf16.supports_sm12x_ll_bf16_lm_head(5120, 32320)
        # Markov head (K=256) and narrow layers are excluded.
        assert not ll_bf16.supports_sm12x_ll_bf16_lm_head(256, 16160)
        assert not ll_bf16.supports_sm12x_ll_bf16_lm_head(5120, 1024)
        # Unaligned K or N excluded.
        assert not ll_bf16.supports_sm12x_ll_bf16_lm_head(5120, 16168)
        assert not ll_bf16.supports_sm12x_ll_bf16_lm_head(2176, 16160)
    finally:
        ll_bf16._low_batch_supported.cache_clear()


def test_maybe_use_ll_bf16_lm_head_marks_layer_and_registers_warmup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_sm120(monkeypatch)
    monkeypatch.setattr(ll_bf16, "is_available", lambda: True)
    ll_bf16._low_batch_supported.cache_clear()
    orig_shapes = set(ll_bf16._low_batch_shapes)
    orig_dtypes = {k: set(v) for k, v in ll_bf16._low_batch_shape_dtypes.items()}
    try:
        ll_bf16._low_batch_shapes.clear()
        ll_bf16._low_batch_shape_dtypes.clear()

        layer = SimpleNamespace(
            weight=torch.empty((16160, 5120), dtype=torch.bfloat16),
            bias=None,
        )
        layer_utils.maybe_use_ll_bf16_lm_head(layer)  # type: ignore[arg-type]

        assert getattr(layer, "use_ll_bf16_lm_head", False) is True
        warmup = ll_bf16.low_batch_warmup_shapes_by_dtype()
        assert (5120, 16160) in warmup.get(torch.bfloat16, ())
        assert (5120, 16160) not in warmup.get(torch.float32, ())

        # Non-BF16 or biased layers are not marked.
        fp16_layer = SimpleNamespace(
            weight=torch.empty((16160, 5120), dtype=torch.float16),
            bias=None,
        )
        layer_utils.maybe_use_ll_bf16_lm_head(fp16_layer)  # type: ignore[arg-type]
        assert not getattr(fp16_layer, "use_ll_bf16_lm_head", False)
    finally:
        ll_bf16._low_batch_shapes.clear()
        ll_bf16._low_batch_shapes.update(orig_shapes)
        ll_bf16._low_batch_shape_dtypes.clear()
        ll_bf16._low_batch_shape_dtypes.update(orig_dtypes)
        ll_bf16._low_batch_supported.cache_clear()


def test_low_batch_bf16_lm_head_m_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`low_batch_bf16_lm_head` requires `2 <= M <= SM12X_LM_HEAD_MAX_M`,
    returning `None` for `M=1` (preserving faster cuBLAS) and `M > 16`."""
    _mock_sm120(monkeypatch)
    monkeypatch.setattr(ll_bf16, "is_available", lambda: True)
    ll_bf16._low_batch_supported.cache_clear()

    dispatched: list[int] = []

    def fake_ll_bf16_gemm(
        x: torch.Tensor,
        w: torch.Tensor,
        output_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        dispatched.append(x.shape[0])
        return torch.zeros((x.shape[0], w.shape[0]), dtype=output_dtype)

    monkeypatch.setattr(ll_bf16, "ll_bf16_gemm", fake_ll_bf16_gemm)

    def fake_cuda_tensor(shape: tuple[int, int]) -> SimpleNamespace:
        return SimpleNamespace(
            shape=shape,
            dtype=torch.bfloat16,
            is_cuda=True,
            dim=lambda: len(shape),
            is_contiguous=lambda: True,
            data_ptr=lambda: 64,
        )

    w = fake_cuda_tensor((16160, 5120))
    try:
        for m in (0, 1, ll_bf16.SM12X_LM_HEAD_MAX_M + 1):
            x = fake_cuda_tensor((m, 5120))
            assert ll_bf16.low_batch_bf16_lm_head(x, w, torch.bfloat16) is None  # type: ignore[arg-type]
        assert dispatched == []

        for m in (2, 4, 12, ll_bf16.SM12X_LM_HEAD_MAX_M):
            x = fake_cuda_tensor((m, 5120))
            out = ll_bf16.low_batch_bf16_lm_head(x, w, torch.bfloat16)  # type: ignore[arg-type]
            assert out is not None
            assert out.shape == (m, 16160)
        assert dispatched == [2, 4, 12, ll_bf16.SM12X_LM_HEAD_MAX_M]
    finally:
        ll_bf16._low_batch_supported.cache_clear()


def test_cuda_ll_bf16_lm_head_impl_dispatches_and_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    routed: list[tuple[int, int, int, torch.dtype]] = []
    linear_calls: list[int] = []

    def fake_low_batch_lm_head(x, weight, output_dtype=torch.bfloat16):
        if 2 <= x.shape[0] <= ll_bf16.SM12X_LM_HEAD_MAX_M:
            routed.append((x.shape[0], weight.shape[0], x.shape[1], output_dtype))
            return torch.zeros((x.shape[0], weight.shape[0]), dtype=output_dtype)
        return None

    def fake_linear(
        x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None = None
    ) -> torch.Tensor:
        linear_calls.append(x.shape[0])
        return torch.zeros((x.shape[0], w.shape[0]), dtype=x.dtype)

    monkeypatch.setattr(ll_bf16, "low_batch_bf16_lm_head", fake_low_batch_lm_head)
    monkeypatch.setattr(torch.nn.functional, "linear", fake_linear)

    w = torch.empty((16160, 5120), dtype=torch.bfloat16)
    # M=1 falls back to torch.nn.functional.linear (cuBLAS is faster at M=1).
    out1 = layer_utils.cuda_ll_bf16_lm_head_impl(
        torch.empty((1, 5120), dtype=torch.bfloat16), w
    )
    assert out1.shape == (1, 16160)
    assert routed == []
    assert linear_calls == [1]

    out12 = layer_utils.cuda_ll_bf16_lm_head_impl(
        torch.empty((12, 5120), dtype=torch.bfloat16), w
    )
    assert out12.shape == (12, 16160)
    assert routed == [(12, 16160, 5120, torch.bfloat16)]
    assert linear_calls == [1]

    # M=17 > SM12X_LM_HEAD_MAX_M falls back to torch.nn.functional.linear.
    out17 = layer_utils.cuda_ll_bf16_lm_head_impl(
        torch.empty((17, 5120), dtype=torch.bfloat16), w
    )
    assert out17.shape == (17, 16160)
    assert linear_calls == [1, 17]


@pytest.mark.parametrize(
    ("hidden_size", "elem_size", "expected"),
    [
        (5120, 2, (1024, 4, 1)),  # DSv4.1: 5 exact full tiles, 0 dead warps
        (7168, 2, (1024, 4, 1)),  # 7 exact full tiles
        (3072, 2, (1024, 4, 1)),  # 3 exact full tiles
        (6144, 2, (2048, 8, 1)),  # 3 exact full tiles
        (2560, 2, (512, 4, 1)),  # 5 exact full tiles
        (4096, 2, (4096, 16, 1)),  # exact power-of-two keeps 4096
        (4097, 2, (4096, 16, 1)),  # odd width keeps 4096
        (512, 2, (512, 2, 1)),  # small hidden
        (5120, 4, (256, 4, 1)),  # FP32 keeps 256
    ],
)
def test_moe_fused_mul_sum_heuristic_config_sm120(
    monkeypatch: pytest.MonkeyPatch,
    hidden_size: int,
    elem_size: int,
    expected: tuple[int, int, int],
) -> None:
    _mock_sm120(monkeypatch)
    assert mfms._heuristic_config(hidden_size, elem_size) == expected


def test_moe_fused_mul_sum_flattened_tiled_grid_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `moe_fused_mul_sum` launches `(num_out_rows * n_tiles,)` with
    exact tile parameters for H=5120 and RS row-padded output."""
    _mock_sm120(monkeypatch)
    launched: list[tuple[tuple[int, ...], tuple[object, ...], dict[str, object]]] = []

    class FakeKernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launched.append((grid, args, kwargs))

            return launch

    monkeypatch.setattr(mfms, "moe_fused_mul_sum_kernel", FakeKernel())

    num_tokens, top_k, hidden_size = 21, 6, 5120
    padded_rows = 24
    inputs = torch.empty((num_tokens, top_k, hidden_size), dtype=torch.bfloat16)
    weights = torch.empty((num_tokens, top_k), dtype=torch.float32)
    outputs = torch.empty((padded_rows, hidden_size), dtype=torch.bfloat16)
    topk_ids = torch.zeros((num_tokens, top_k), dtype=torch.int32)
    residual = torch.empty((num_tokens, hidden_size), dtype=torch.bfloat16)

    res = mfms.moe_fused_mul_sum(
        inputs=inputs,
        topk_weights=weights,
        outputs=outputs,
        topk_ids=topk_ids,
        residual=residual,
    )
    assert res is outputs
    assert len(launched) == 1
    grid, args, kwargs = launched[0]
    # 5120 / 1024 = 5 tiles per row -> 24 * 5 = 120 CTAs.
    assert grid == (padded_rows * 5,)
    assert args[7] == num_tokens
    assert args[8] == top_k * hidden_size
    assert args[9:16] == (True, False, False, True, top_k, hidden_size, 1024)
    assert kwargs == {"num_warps": 4, "num_stages": 1}
