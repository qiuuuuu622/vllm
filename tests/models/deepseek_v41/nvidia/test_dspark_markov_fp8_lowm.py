# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Super-Patch #58:
1. Opt-in per-row FP8 E4M3 quantization of DSpark `markov_w2`
   (`VLLM_DSPARK_MARKOV_W2_QUANT=fp8`) in `process_weights_after_loading`.
2. Specialized low-M (`1 <= M <= 4`) vectorized-FMA Triton kernels in both
   `vllm/models/deepseek_v41/nvidia/ops/fused_markov.py` and
   `vllm/v1/worker/gpu/spec_decode/dspark/fused_markov.py` (for BF16 & FP8).
3. FP8 accuracy (`cos_sim > 0.9995`, `top-1 match > 99%`), zero-row safety,
   VRAM reclamation, fallback `markov_bias()`, and sharded-path guards.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)
from vllm.models.deepseek_v41.nvidia import dspark as dspark_mod
from vllm.models.deepseek_v41.nvidia.ops import fused_markov as nv_mk
from vllm.utils.math_utils import next_power_of_2
from vllm.v1.worker.gpu.spec_decode.dspark import fused_markov as v1_mk

pytestmark = pytest.mark.cpu_test


class _FakeCudaTensor(torch.Tensor):
    """CPU tensor reporting `is_cuda=True` for unit-testing CUDA launch routing."""

    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return True


def _as_cuda_like(t: torch.Tensor) -> torch.Tensor:
    return t.as_subclass(_FakeCudaTensor)


def _make_stub_dspark_model(
    w2: torch.Tensor,
    *,
    decode_backend_name: str = "default",
) -> dspark_mod.DSparkDeepseekV4ForCausalLM:
    """Build a minimal `DSparkDeepseekV4ForCausalLM` instance without loading
    the full draft backbone so we can test weight lifecycle directly on CPU."""
    obj = object.__new__(dspark_mod.DSparkDeepseekV4ForCausalLM)
    nn.Module.__init__(obj)

    class _StubHead(nn.Module):
        def __init__(self, weight: torch.Tensor) -> None:
            super().__init__()
            self.weight = nn.Parameter(weight.clone(), requires_grad=False)
            self.quant_method = UnquantizedEmbeddingMethod()

    head = _StubHead(w2)

    class _StubMarkovHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.markov_w2 = head

        def bias(self, markov_embed: torch.Tensor, _lp: Any) -> torch.Tensor:
            return torch.nn.functional.linear(markov_embed, self.markov_w2.weight)

    obj.model = SimpleNamespace(markov_head=_StubMarkovHead())
    obj.logits_processor = SimpleNamespace(
        scale=1.0,
        soft_cap=None,
        logits_as_input=False,
        head_dtype=None,
    )
    obj.vllm_config = SimpleNamespace(
        additional_config={"decode_backend": decode_backend_name}
        if decode_backend_name != "default"
        else {}
    )
    return obj


def test_markov_w2_quant_mode_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    for raw, expected in (
        ("", "bf16"),
        ("0", "bf16"),
        ("off", "bf16"),
        ("none", "bf16"),
        ("BF16", "bf16"),
        ("1", "fp8"),
        ("fp8", "fp8"),
        ("E4M3", "fp8"),
    ):
        monkeypatch.setenv("VLLM_DSPARK_MARKOV_W2_QUANT", raw)
        assert nv_mk.markov_w2_quant_mode() == expected

    monkeypatch.setenv("VLLM_DSPARK_MARKOV_W2_QUANT", "int4")
    with pytest.raises(ValueError, match="VLLM_DSPARK_MARKOV_W2_QUANT"):
        nv_mk.markov_w2_quant_mode()


def test_quantize_markov_w2_fp8_accuracy_outliers_and_zero_rows() -> None:
    torch.manual_seed(5801)
    vocab, rank, batch = 4096, 256, 256
    w2 = (torch.randn((vocab, rank), dtype=torch.float32) * 0.15).to(torch.bfloat16)
    # Inject outliers on a subset of rows and exact all-zero rows.
    w2[0].zero_()
    w2[17].zero_()
    w2[100:200, 0] *= 12.0
    w2[100:200, 127] *= -9.0

    w_fp8, w_scale = nv_mk.quantize_markov_w2_fp8(w2)
    assert w_fp8.dtype == torch.float8_e4m3fn
    assert w_fp8.shape == (vocab, rank)
    assert w_fp8.is_contiguous()
    assert w_scale.dtype == torch.float32
    assert w_scale.shape == (vocab,)
    assert w_scale.is_contiguous()
    assert torch.isfinite(w_scale).all()
    assert torch.isfinite(w_fp8.float()).all()
    assert (w_fp8[0].float() == 0).all()
    assert (w_fp8[17].float() == 0).all()
    assert float(w_scale[0].item()) == 1.0
    # ~49% DRAM reduction (1 B/elem + 4 B/row vs 2 B/elem).
    assert (w_fp8.nbytes + w_scale.nbytes) < 0.52 * w2.nbytes

    embeds = (torch.randn((batch, rank), dtype=torch.float32) * 0.25).to(torch.bfloat16)
    ref_bias = (embeds.float() @ w2.float().t()).to(torch.bfloat16)
    fp8_bias = nv_mk.markov_bias_from_fp8(embeds, w_fp8, w_scale)
    assert fp8_bias.dtype == torch.bfloat16
    assert fp8_bias.shape == (batch, vocab)

    cos = torch.nn.functional.cosine_similarity(
        ref_bias.float().flatten(), fp8_bias.float().flatten(), dim=0
    ).item()
    assert cos > 0.9995, f"Expected cosine similarity > 0.9995, got {cos:.6f}"

    # Combined with realistic LLM base logits (background std=2, top-1 mode
    # above the 4096-vocab noise floor ~8.1), greedy top-1 match must exceed 99%.
    base = (torch.randn((batch, vocab), dtype=torch.float32) * 2.0).to(torch.bfloat16)
    peak_ids = torch.randint(0, vocab, (batch,))
    base[torch.arange(batch), peak_ids] += 10.0
    ref_top1 = (base.float() + ref_bias.float()).argmax(dim=-1)
    fp8_top1 = (base.float() + fp8_bias.float()).argmax(dim=-1)
    match_rate = (ref_top1 == fp8_top1).float().mean().item()
    assert match_rate > 0.99, f"Expected top-1 match > 0.99, got {match_rate:.4f}"


def test_dspark_markov_w2_lifecycle_vram_reclaim_and_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(5802)
    w2 = (torch.randn((512, 256), dtype=torch.float32) * 0.1).to(torch.bfloat16)
    embed = (torch.randn((2, 256), dtype=torch.float32) * 0.2).to(torch.bfloat16)

    # 1. Default OFF keeps BF16 untouched.
    monkeypatch.setenv("VLLM_DSPARK_MARKOV_W2_QUANT", "")
    monkeypatch.setenv("VLLM_DSPARK_VOCAB_SHARDED_VERIFY", "0")
    m_bf16 = _make_stub_dspark_model(w2)
    m_bf16._maybe_quantize_markov_w2()
    assert m_bf16.markov_bias_weight() is m_bf16.model.markov_head.markov_w2.weight
    assert m_bf16.markov_bias_weight_fp8() is None

    # 2. Opt-in FP8 quantizes once, reclaims BF16 storage, and keeps fallback working.
    monkeypatch.setenv("VLLM_DSPARK_MARKOV_W2_QUANT", "fp8")
    m_fp8 = _make_stub_dspark_model(w2)
    m_fp8._maybe_quantize_markov_w2()
    assert m_fp8.markov_bias_weight() is None
    assert m_fp8.model.markov_head.markov_w2.weight.numel() == 0
    assert m_fp8.model.markov_head.markov_w2.weight.dtype == torch.bfloat16
    fp8_pair = m_fp8.markov_bias_weight_fp8()
    assert fp8_pair is not None
    w_fp8, w_scale = fp8_pair
    assert w_fp8.shape == (512, 256)
    assert w_fp8.dtype == torch.float8_e4m3fn
    assert w_scale.shape == (512,)
    assert w_scale.dtype == torch.float32

    # Idempotent on repeated calls (weight cache IPC / reload).
    m_fp8._maybe_quantize_markov_w2()
    assert m_fp8.markov_bias_weight_fp8() == (w_fp8, w_scale)

    # Fallback `markov_bias()` still produces accurate BF16 bias without BF16 weight.
    fb_bias = m_fp8.markov_bias(embed)
    ref_bias = m_bf16.markov_bias(embed)
    cos = torch.nn.functional.cosine_similarity(
        fb_bias.float().flatten(), ref_bias.float().flatten(), dim=0
    ).item()
    assert cos > 0.9995

    # 3. Guarded off under `VLLM_DSPARK_VOCAB_SHARDED_VERIFY=1`.
    monkeypatch.setenv("VLLM_DSPARK_VOCAB_SHARDED_VERIFY", "1")
    m_vs = _make_stub_dspark_model(w2)
    m_vs._maybe_quantize_markov_w2()
    assert m_vs.markov_bias_weight() is not None
    assert m_vs.markov_bias_weight_fp8() is None

    # 4. Guarded off under `decode_backend="latency_specialized"`.
    monkeypatch.setenv("VLLM_DSPARK_VOCAB_SHARDED_VERIFY", "0")
    monkeypatch.setattr(
        dspark_mod, "decode_backend", lambda _cfg: "latency_specialized"
    )
    m_ls = _make_stub_dspark_model(w2, decode_backend_name="latency_specialized")
    m_ls._maybe_quantize_markov_w2()
    assert m_ls.markov_bias_weight() is not None
    assert m_ls.markov_bias_weight_fp8() is None


def test_low_m_block_selection_and_kernel_signatures() -> None:
    expected = {0: None, 1: 1, 2: 2, 3: 4, 4: 4, 5: None, 8: None, 16: None}
    for n, exp in expected.items():
        assert nv_mk._sm120_fused_markov_low_m_block(n) == exp
        assert v1_mk._sm120_fused_markov_low_m_block(n) == exp

    for mod in (nv_mk, v1_mk):
        low_fn = getattr(
            mod._sm120_fused_markov_w2_sample_low_m_kernel,
            "fn",
            mod._sm120_fused_markov_w2_sample_low_m_kernel,
        )
        tc_fn = getattr(
            mod._sm120_fused_markov_w2_sample_kernel,
            "fn",
            mod._sm120_fused_markov_w2_sample_kernel,
        )
        for fn in (low_fn, tc_fn):
            params = inspect.signature(fn).parameters
            assert "w2_scale_ptr" in params
            assert "W2_IS_FP8" in params
            assert "BLOCK_M" in params


@pytest.mark.parametrize("num_reqs", [1, 2, 3, 4, 5, 16])
@pytest.mark.parametrize("use_fp8", [False, True])
def test_ops_fused_markov_low_m_and_fp8_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    num_reqs: int,
    use_fp8: bool,
) -> None:
    if not hasattr(nv_mk.triton, "next_power_of_2"):
        monkeypatch.setattr(
            nv_mk.triton, "next_power_of_2", next_power_of_2, raising=False
        )
    monkeypatch.setenv("VLLM_DSPARK_FUSED_MARKOV", "1")
    vocab, rank, n_spec, max_reqs = 512, 256, 2, 32
    sampler = nv_mk.FusedMarkovSampler(max_reqs, vocab, rank, torch.bfloat16, n_spec)

    torch.manual_seed(5810 + num_reqs + int(use_fp8) * 100)
    w2_bf16 = (torch.randn((vocab, rank), dtype=torch.float32) * 0.1).to(torch.bfloat16)
    w2_fp8, w2_scale = nv_mk.quantize_markov_w2_fp8(w2_bf16)
    base = (torch.randn((num_reqs * n_spec, vocab), dtype=torch.float32) * 0.5).to(
        torch.bfloat16
    )
    embed0 = (torch.randn((num_reqs, rank), dtype=torch.float32) * 0.2).to(
        torch.bfloat16
    )
    w1 = (torch.randn((vocab, rank), dtype=torch.float32) * 0.1).to(torch.bfloat16)

    low_launches: list[tuple[tuple[int, ...], dict[str, Any]]] = []
    tc_launches: list[tuple[tuple[int, ...], dict[str, Any]]] = []

    def _run_reference_step(
        embed_t, w2_t, base_t, step, n_reqs, partial_max, partial_arg, kw
    ):
        e_t = embed_t.as_subclass(torch.Tensor).float()
        w_t = w2_t.as_subclass(torch.Tensor)
        if kw["W2_IS_FP8"]:
            w_f = w_t.to(torch.bfloat16).float()
            scale = kw["w2_scale_ptr"].as_subclass(torch.Tensor).float()
            bias = ((e_t @ w_f.t()) * scale.unsqueeze(0)).to(torch.bfloat16).float()
        else:
            bias = (e_t @ w_t.float().t()).to(torch.bfloat16).float()
        rows_idx = torch.arange(n_reqs) * n_spec + step
        logits = (base_t.as_subclass(torch.Tensor)[rows_idx].float() + bias).to(
            torch.bfloat16
        )
        block_v = kw["BLOCK_V"]
        for pid_v in range((vocab + block_v - 1) // block_v):
            v0, v1 = pid_v * block_v, min((pid_v + 1) * block_v, vocab)
            vals, idxs = logits[:, v0:v1].float().max(dim=1)
            partial_max[:n_reqs, pid_v] = vals
            partial_arg[:n_reqs, pid_v] = (v0 + idxs).to(torch.int32)

    class _MockLowM:
        def __getitem__(self, grid):
            def _run(
                embed_t,
                _es,
                w2_t,
                _ws,
                base_t,
                _bs,
                step,
                n_reqs,
                _idx_map,
                _temp,
                _cache,
                partial_max,
                _partial_sum,
                partial_arg,
                **kw,
            ):
                low_launches.append((grid, kw))
                _run_reference_step(
                    embed_t, w2_t, base_t, step, n_reqs, partial_max, partial_arg, kw
                )

            return _run

    class _MockTC:
        def __getitem__(self, grid):
            def _run(
                embed_t,
                _es,
                w2_t,
                _ws,
                base_t,
                _bs,
                step,
                n_reqs,
                _idx_map,
                _temp,
                _cache,
                partial_max,
                _partial_sum,
                partial_arg,
                **kw,
            ):
                tc_launches.append((grid, kw))
                _run_reference_step(
                    embed_t, w2_t, base_t, step, n_reqs, partial_max, partial_arg, kw
                )

            return _run

    class _MockSelectGreedy:
        def __getitem__(self, grid):
            def _run(
                step,
                draft_tokens,
                _stride,
                w1_weight,
                embed_out,
                _step_embeds,
                partial_max,
                partial_arg,
                **kw,
            ):
                n_blks = (vocab + kw["BLOCK_SIZE"] - 1) // kw["BLOCK_SIZE"]
                for r in range(grid[0]):
                    w = int(partial_max[r, :n_blks].argmax().item())
                    tok = int(partial_arg[r, w].item())
                    draft_tokens[r, step] = tok
                    embed_out[r] = w1_weight[tok]

            return _run

    monkeypatch.setattr(
        nv_mk, "_sm120_fused_markov_w2_sample_low_m_kernel", _MockLowM()
    )
    monkeypatch.setattr(nv_mk, "_sm120_fused_markov_w2_sample_kernel", _MockTC())
    monkeypatch.setattr(
        nv_mk, "_sm120_markov_select_greedy_kernel", _MockSelectGreedy()
    )

    model = SimpleNamespace(
        markov_bias_weight=(lambda: None)
        if use_fp8
        else (lambda: _as_cuda_like(w2_bf16)),
        markov_bias_weight_fp8=(
            lambda: (_as_cuda_like(w2_fp8), _as_cuda_like(w2_scale))
        )
        if use_fp8
        else (lambda: None),
        compute_draft_logits=lambda _h: _as_cuda_like(base),
        markov_embed=lambda _ids: _as_cuda_like(embed0.clone()),
        model=SimpleNamespace(
            markov_head=SimpleNamespace(markov_w1=SimpleNamespace(weight=w1))
        ),
    )
    draft_tokens = torch.full((max_reqs, n_spec), -1, dtype=torch.int64)
    spec = SimpleNamespace(
        draft_logits=None,
        use_fp64_gumbel=False,
        acceptance_estimator=None,
        draft_watermarker=None,
        _d2t_scatter_index=None,
        model=model,
        num_speculative_steps=n_spec,
        sample_indices=torch.arange(num_reqs * n_spec),
        input_buffers=SimpleNamespace(input_ids=torch.arange(max_reqs)),
        _anchor_idx=torch.arange(max_reqs),
        use_confidence_head=False,
        sample_idx_mapping=torch.arange(num_reqs * n_spec, dtype=torch.int32),
        temperature=torch.zeros(max_reqs, dtype=torch.float32),
        draft_tokens=draft_tokens,
    )

    assert sampler(spec, num_reqs, torch.zeros((num_reqs * n_spec, 16))) is True
    if num_reqs <= 4:
        assert len(low_launches) == n_spec
        assert len(tc_launches) == 0
        exp_bm = 1 if num_reqs == 1 else (2 if num_reqs == 2 else 4)
        for grid, kw in low_launches:
            assert grid == (sampler.sm120_num_blocks,)
            assert kw["BLOCK_M"] == exp_bm
            assert kw["W2_IS_FP8"] is use_fp8
            assert kw["num_warps"] == 4
            assert kw["num_stages"] == 2
    else:
        assert len(low_launches) == 0
        assert len(tc_launches) == n_spec
        for grid, kw in tc_launches:
            assert grid == (sampler.sm120_num_blocks, 1)
            assert kw["BLOCK_M"] == 16
            assert kw["W2_IS_FP8"] is use_fp8
    assert (draft_tokens[:num_reqs] >= 0).all()


@pytest.mark.parametrize("num_rows", [1, 4, 8])
@pytest.mark.parametrize("use_fp8", [False, True])
def test_sharded_fused_markov_low_m_and_fp8_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    num_rows: int,
    use_fp8: bool,
) -> None:
    monkeypatch.setenv("VLLM_DSPARK_SHARDED_FUSED_MARKOV", "1")
    vocab, rank, n_spec, max_reqs = 512, 256, 2, 16
    sampler = v1_mk.FusedMarkovChainSampler(
        max_num_reqs=max_reqs,
        num_steps=n_spec,
        vocab_size=vocab,
        device=torch.device("cpu"),
        markov_rank=rank,
        embed_dtype=torch.bfloat16,
        record_markov_embeds=False,
    )
    # Manually populate SM120 scratch buffers on CPU to test dispatch routing.
    sampler.sm120_partial_max = _as_cuda_like(
        torch.empty((max_reqs, sampler.sm120_block_p), dtype=torch.float32)
    )
    sampler.sm120_partial_sum = _as_cuda_like(
        torch.empty((max_reqs, sampler.sm120_block_p), dtype=torch.float32)
    )

    torch.manual_seed(5850 + num_rows)
    w2_bf16 = (torch.randn((vocab, rank), dtype=torch.float32) * 0.1).to(torch.bfloat16)
    w2_fp8, w2_scale = nv_mk.quantize_markov_w2_fp8(w2_bf16)
    w1 = torch.zeros((vocab, rank), dtype=torch.bfloat16)
    base = _as_cuda_like(torch.zeros((num_rows, n_spec, vocab), dtype=torch.bfloat16))
    embed0 = _as_cuda_like(torch.zeros((num_rows, rank), dtype=torch.bfloat16))
    cache = _as_cuda_like(torch.zeros((max_reqs, n_spec, vocab), dtype=torch.bfloat16))

    low_calls: list[tuple[tuple[int, ...], dict[str, Any]]] = []
    tc_calls: list[tuple[tuple[int, ...], dict[str, Any]]] = []

    class _CapLow:
        def __getitem__(self, grid):
            return lambda *args, **kw: low_calls.append((grid, kw))

    class _CapTC:
        def __getitem__(self, grid):
            return lambda *args, **kw: tc_calls.append((grid, kw))

    class _CapSel:
        def __getitem__(self, grid):
            return lambda *args, **kw: None

    monkeypatch.setattr(v1_mk, "_sm120_fused_markov_w2_sample_low_m_kernel", _CapLow())
    monkeypatch.setattr(v1_mk, "_sm120_fused_markov_w2_sample_kernel", _CapTC())
    monkeypatch.setattr(v1_mk, "_sm120_markov_select_kernel", _CapSel())

    model = SimpleNamespace(
        has_recurrent_markov_head=False,
        markov_bias_weight=(lambda: None)
        if use_fp8
        else (lambda: _as_cuda_like(w2_bf16)),
        markov_bias_weight_fp8=(
            lambda: (_as_cuda_like(w2_fp8), _as_cuda_like(w2_scale))
        )
        if use_fp8
        else (lambda: None),
        model=SimpleNamespace(
            markov_head=SimpleNamespace(markov_w1=SimpleNamespace(weight=w1))
        ),
    )
    spec = SimpleNamespace(
        draft_logits=SimpleNamespace(values=cache, row_mapping=None),
        _sharded_sequential_comm=None,
        model=model,
        use_confidence_head=False,
        temperature=torch.zeros(max_reqs, dtype=torch.float32),
        seeds=torch.zeros(max_reqs, dtype=torch.int64),
        _markov_step=lambda _prev, _h, _st: (embed0, None),
    )
    out_tokens = torch.zeros((num_rows, n_spec), dtype=torch.int64)
    idx_map = torch.arange(num_rows * n_spec, dtype=torch.int32).view(num_rows, n_spec)
    sample_pos = torch.ones((num_rows, n_spec), dtype=torch.int32)
    ran, embeds = sampler.run(
        spec,
        base,
        torch.zeros((num_rows * n_spec, 16)),
        torch.zeros(num_rows, dtype=torch.int64),
        idx_map,
        sample_pos,
        out_tokens,
    )
    assert ran is True
    assert embeds is None
    if num_rows <= 4:
        assert len(low_calls) == n_spec
        assert len(tc_calls) == 0
        for grid, kw in low_calls:
            assert grid == (sampler.sm120_num_blocks,)
            assert kw["BLOCK_M"] == (1 if num_rows == 1 else 4)
            assert kw["W2_IS_FP8"] is use_fp8
    else:
        assert len(low_calls) == 0
        assert len(tc_calls) == n_spec
        for grid, kw in tc_calls:
            assert grid == (sampler.sm120_num_blocks, 1)
            assert kw["BLOCK_M"] == 16
            assert kw["W2_IS_FP8"] is use_fp8
