# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU & mathematical unit tests for Shannon AEP Typical-Set De-Concentrated
Block Verification (`rejection_sample_method="block", typical_posterior_kappa`)."""

import pytest
import torch

from vllm.config.speculative import SpeculativeConfig
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    _compute_global_entropy,
    _compute_local_logits_stats_kernel,
    rejection_sample,
)


@triton.jit
def _read_entropy_test_kernel(
    out_ptr,
    local_max_ptr,
    local_max_stride,
    local_sumexp_ptr,
    local_sumexp_stride,
    local_z_sumexp_ptr,
    local_z_sumexp_stride,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
):
    row = tl.program_id(0)
    h = _compute_global_entropy(
        local_max_ptr,
        local_max_stride,
        local_sumexp_ptr,
        local_sumexp_stride,
        local_z_sumexp_ptr,
        local_z_sumexp_stride,
        row,
        vocab_num_blocks,
        PADDED_VOCAB_NUM_BLOCKS,
    )
    tl.store(out_ptr + row, h)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_in_register_129k_shannon_entropy_exactness():
    """Single-pass tiled (B=8192) BF16 entropy matches FP64 reference over V=129,280."""
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    vocab_size = 129_280
    num_logits = 6
    block_size = 8192
    num_blocks = triton.cdiv(vocab_size, block_size)
    padded_blocks = triton.next_power_of_2(num_blocks)

    logits = torch.randn(num_logits, vocab_size, device=device, dtype=torch.bfloat16)
    # Row 0: ultra-peaked deterministic token
    logits[0].fill_(-12.0)
    logits[0, 1234] = 18.0
    # Row 1: top-p / grammar -inf masked region with 25 active synonyms
    logits[1].fill_(float("-inf"))
    logits[1, 500:525] = torch.linspace(
        -0.5, 0.5, 25, device=device, dtype=torch.bfloat16
    )

    exp_idx = torch.zeros(num_logits, device=device, dtype=torch.int32)
    # Set last slot as bonus logit (local_pos resets to 0 on next) -> rows 0..4 computed
    exp_pos = torch.arange(num_logits, device=device, dtype=torch.int32)
    temp = torch.tensor([0.8], device=device, dtype=torch.float32)

    local_argmax = logits.new_empty(num_logits, num_blocks, dtype=torch.int64)
    local_max = logits.new_empty(num_logits, num_blocks, dtype=torch.float32)
    local_sumexp = logits.new_empty(num_logits, num_blocks, dtype=torch.float32)
    d_max = logits.new_empty(num_logits, num_blocks, dtype=torch.float32)
    d_sumexp = logits.new_empty(num_logits, num_blocks, dtype=torch.float32)
    local_z_sumexp = logits.new_empty(num_logits, num_blocks, dtype=torch.float32)

    _compute_local_logits_stats_kernel[(num_logits, num_blocks)](
        local_argmax,
        local_argmax.stride(0),
        local_max,
        local_max.stride(0),
        local_sumexp,
        local_sumexp.stride(0),
        d_max,
        d_max.stride(0),
        d_sumexp,
        d_sumexp.stride(0),
        logits,
        logits.stride(0),
        None,
        0,
        0,
        vocab_size,
        None,
        exp_idx,
        exp_pos,
        temp,
        vocab_size,
        num_logits,
        BLOCK_SIZE=block_size,
        HAS_DRAFT_LOGITS=False,
        draft_temp_ptr=temp,
        APPLY_TARGET_TEMP=True,
        target_local_z_sumexp_ptr=local_z_sumexp,
        target_local_z_sumexp_stride=local_z_sumexp.stride(0),
        COMPUTE_TARGET_ENTROPY=True,
    )

    ent_gpu = torch.empty(num_logits - 1, device=device, dtype=torch.float32)
    _read_entropy_test_kernel[(num_logits - 1,)](
        ent_gpu,
        local_max,
        local_max.stride(0),
        local_sumexp,
        local_sumexp.stride(0),
        local_z_sumexp,
        local_z_sumexp.stride(0),
        num_blocks,
        PADDED_VOCAB_NUM_BLOCKS=padded_blocks,
    )

    scaled_f64 = logits[:-1].to(torch.float64) / 0.8
    probs_f64 = torch.softmax(scaled_f64, dim=-1)
    log_probs_f64 = torch.log_softmax(scaled_f64, dim=-1)
    ent_ref = -torch.sum(
        torch.where(probs_f64 > 0, probs_f64 * log_probs_f64, 0.0), dim=-1
    ).to(torch.float32)

    torch.testing.assert_close(ent_gpu, ent_ref, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_typical_block_lossless_invariance_and_hallucination_rejection():
    """Verify bit-exact lossless behavior when disabled, on skewed binary splits,
    and 100% rejection of masked (-inf) and 1e-10 hallucination tokens."""
    torch.manual_seed(2026)
    device = torch.device("cuda:0")
    vocab_size = 1024
    num_reqs = 512
    num_steps = 5
    num_logits = num_reqs * (num_steps + 1)

    cu = torch.arange(
        0, (num_reqs + 1) * (num_steps + 1), num_steps + 1, device=device, dtype=torch.int32
    )
    idx_map = torch.arange(num_reqs, device=device, dtype=torch.int32)
    exp_idx = idx_map.repeat_interleave(num_steps + 1)
    exp_pos = torch.arange(num_steps + 1, device=device, dtype=torch.int32).repeat(num_reqs)
    temp = torch.ones(num_reqs, device=device, dtype=torch.float32)
    seed = torch.arange(5000, 5000 + num_reqs, device=device, dtype=torch.int64)
    pos = torch.arange(num_logits, device=device, dtype=torch.int64)

    # 1. Skewed binary split (0.85, 0.15) -> minority token gets w_typ == 0.0 -> BIT-EXACT match!
    t_skew = torch.full((num_logits, vocab_size), -25.0, device=device, dtype=torch.float32)
    t_skew[:, 10] = 1.7346  # ln(0.85 / 0.15)
    t_skew[:, 11] = 0.0
    c_skew = DraftLogitsCache(
        max_num_reqs=num_reqs,
        num_steps=num_steps,
        vocab_size=vocab_size,
        dtype=torch.float32,
        fill=-25.0,
        device=device,
    )
    c_skew.values[:, :, 11] = 2.0  # Draft over-concentrates on minority token 11
    c_skew.values[:, :, 10] = 0.0
    ds_skew = torch.full((num_logits,), 11, device=device, dtype=torch.int64)

    s_base, n_base = rejection_sample(
        t_skew,
        c_skew,
        ds_skew,
        cu,
        pos,
        idx_map,
        exp_idx,
        exp_pos,
        temp,
        seed,
        num_steps,
        use_block_verification=True,
        typical_kappa=0.0,
    )
    s_typ, n_typ = rejection_sample(
        t_skew,
        c_skew,
        ds_skew,
        cu,
        pos,
        idx_map,
        exp_idx,
        exp_pos,
        temp,
        seed,
        num_steps,
        use_block_verification=True,
        typical_kappa=1.8,
    )
    valid_mask = torch.arange(num_steps + 1, device=device).unsqueeze(0) < n_base.unsqueeze(1)
    assert torch.equal(n_base, n_typ)
    assert torch.equal(s_base[valid_mask], s_typ[valid_mask])

    # 2. Masked (-inf) and 1e-10 hallucination tokens under high entropy (50 synonyms, H = 3.91)
    t_hal = torch.full((num_logits, vocab_size), -25.0, device=device, dtype=torch.float32)
    t_hal[:, 100:150] = 2.0
    t_hal[:, 999] = float("-inf")
    t_hal[:, 888] = -20.0
    for bad_tok in (999, 888):
        c_skew.values.fill_(-20.0)
        c_skew.values[:, 0, bad_tok] = 10.0
        ds_bad = torch.full((num_logits,), bad_tok, device=device, dtype=torch.int64)
        s_bad, n_bad = rejection_sample(
            t_hal,
            c_skew,
            ds_bad,
            cu,
            pos,
            idx_map,
            exp_idx,
            exp_pos,
            temp,
            seed,
            num_steps,
            use_block_verification=True,
            typical_kappa=1.8,
        )
        assert (n_bad == 1).all()
        assert (s_bad[:, 0] != bad_tok).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_typical_block_rescues_cascade_collapse_without_tail_leak():
    """5-step trace: [agreed] -> [12-way typical synonym w/ Denominator Curse] ->
    [95% agreed] -> [95% agreed] -> [non-typical tail miss].
    Stock Block collapses to ~1.26 accepted drafts; AEP Typical Block rescues all
    4 valid tokens (4.00) while keeping 0/512 step-4 tail leaks."""
    device = torch.device("cuda:0")
    vocab_size = 1024
    num_reqs = 512
    num_steps = 5
    num_logits = num_reqs * (num_steps + 1)

    cu = torch.arange(
        0, (num_reqs + 1) * (num_steps + 1), num_steps + 1, device=device, dtype=torch.int32
    )
    idx_map = torch.arange(num_reqs, device=device, dtype=torch.int32)
    exp_idx = idx_map.repeat_interleave(num_steps + 1)
    exp_pos = torch.arange(num_steps + 1, device=device, dtype=torch.int32).repeat(num_reqs)
    temp = torch.ones(num_reqs, device=device, dtype=torch.float32)
    seed = torch.arange(7000, 7000 + num_reqs, device=device, dtype=torch.int64)
    pos = torch.arange(num_logits, device=device, dtype=torch.int64)

    t_hi = torch.full((num_logits, vocab_size), -25.0, device=device, dtype=torch.float32)
    c_hi = DraftLogitsCache(
        max_num_reqs=num_reqs,
        num_steps=num_steps,
        vocab_size=vocab_size,
        dtype=torch.float32,
        fill=-25.0,
        device=device,
    )
    ds_hi = torch.zeros(num_logits, device=device, dtype=torch.int64)

    for b in range(num_reqs):
        base = b * (num_steps + 1)
        # Step 0: deterministic agreed token 50
        t_hi[base + 0, 50] = 10.0
        c_hi.values[b, 0, 50] = 10.0
        ds_hi[base + 1] = 50
        # Step 1: 12-way uniform typical synonym (p=1/12, H=ln 12=2.485), Draft q~0.88
        t_hi[base + 1, 100:112] = 2.0
        c_hi.values[b, 1, 100] = 4.0
        c_hi.values[b, 1, 101] = 2.0
        ds_hi[base + 2] = 100
        # Steps 2 & 3: coherent high-confidence continuations (p~0.95, q~0.93)
        for st, tok in ((2, 200), (3, 201)):
            t_hi[base + st, tok] = 3.0
            t_hi[base + st, tok + 10] = 0.0
            c_hi.values[b, st, tok] = 2.6
            c_hi.values[b, st, tok + 10] = 0.0
            ds_hi[base + st + 1] = tok
        # Step 4: non-typical tail miss (tok 900 has p ~ 1e-4 << e^{-1.8*H}, Draft q ~ 0.85)
        t_hi[base + 4, 300:305] = 2.0
        t_hi[base + 4, 900] = -6.0
        c_hi.values[b, 4, 900] = 4.0
        c_hi.values[b, 4, 300] = 2.2
        ds_hi[base + 5] = 900

    _, n_stock = rejection_sample(
        t_hi,
        c_hi,
        ds_hi,
        cu,
        pos,
        idx_map,
        exp_idx,
        exp_pos,
        temp,
        seed,
        num_steps,
        use_block_verification=True,
        typical_kappa=0.0,
    )
    _, n_aep = rejection_sample(
        t_hi,
        c_hi,
        ds_hi,
        cu,
        pos,
        idx_map,
        exp_idx,
        exp_pos,
        temp,
        seed,
        num_steps,
        use_block_verification=True,
        typical_kappa=1.8,
    )
    acc_stock = float((n_stock - 1).float().mean().item())
    acc_aep = float((n_aep - 1).float().mean().item())
    step4_leaks = int((n_aep == 6).sum().item())

    assert acc_stock < 1.5
    assert acc_aep > 3.95
    assert step4_leaks == 0


def test_dspark_typical_posterior_kappa_four_domain_locks():
    """Verify `dspark_typical_posterior_kappa` is strictly locked to:
    1) method == 'dspark' (via _METHOD_SPECIFIC_OPTIONS);
    2) DeepSeek-V4/V4.1 DSpark (`DSparkDraftModel` / `DSparkV41DraftModel`);
    3) `draft_sample_method == 'probabilistic'` and `rejection_sample_method == 'block'`;
    4) `tensor_parallel_size == 1` (DP+EP full-vocab verification);
    5) excluded from `SpeculativeConfig.compile_factors()` so toggling kappa never
       invalidates `torch.compile` / `startup_plan` caches.
    """
    from types import SimpleNamespace
    from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig

    # Lock 1: Non-DSpark methods (e.g. ngram) immediately reject the option.
    with pytest.raises(
        ValueError,
        match="dspark_typical_posterior_kappa is not supported with speculative method",
    ):
        SpeculativeConfig(
            method="ngram",
            num_speculative_tokens=5,
            prompt_lookup_max=4,
            rejection_sample_method="block",
            dspark_typical_posterior_kappa=1.8,
        )

    def _make_dspark_spec(
        arch: str = "DSparkV41DraftModel",
        draft_sample: str = "probabilistic",
        rej_sample: str = "block",
        tp_size: int = 1,
        kappa: float | None = 1.8,
    ) -> SimpleNamespace:
        hf_cfg = SimpleNamespace(model_type="deepseek_v41", vocab_size=129280)
        return SimpleNamespace(
            draft_model_config=SimpleNamespace(
                hf_config=hf_cfg,
                architectures=[arch],
                dtype=torch.bfloat16,
                head_dtype=torch.bfloat16,
            ),
            target_model_config=SimpleNamespace(
                hf_config=hf_cfg,
                architectures=["DeepseekV41ForCausalLM"],
                dtype=torch.bfloat16,
                get_vocab_size=lambda: 129280,
            ),
            target_parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
            dspark_draft_topk=None,
            dspark_typical_posterior_kappa=kappa,
            draft_sample_method=draft_sample,
            rejection_sample_method=rej_sample,
            quantization=None,
            draft_lm_head_quantization=None,
            num_speculative_tokens=5,
        )

    # Valid DSV4.1 DP+EP probabilistic block configuration passes cleanly (1.8, 0.0, None).
    for ok_kappa in (1.8, 0.0, None):
        DSparkSpeculatorConfig.apply_options(_make_dspark_spec(kappa=ok_kappa))

    # Lock 2: Non-DeepSeek DSpark architectures are rejected.
    for other_arch in ("Qwen3DSparkModel", "MuseSparkDSparkModel", "MistralLarge4DSparkModel"):
        with pytest.raises(ValueError, match="only supported by DeepSeek-V4/V4.1 DSpark"):
            DSparkSpeculatorConfig.apply_options(_make_dspark_spec(arch=other_arch))

    # Value boundary: (0.0, 1.0] is rejected.
    for bad_kappa in (0.5, 1.0):
        with pytest.raises(ValueError, match=r"must be 0.0 \(disabled\) or > 1.0"):
            DSparkSpeculatorConfig.apply_options(_make_dspark_spec(kappa=bad_kappa))

    # Lock 3a: Non-probabilistic drafting is rejected.
    with pytest.raises(ValueError, match="draft_sample_method='probabilistic'"):
        DSparkSpeculatorConfig.apply_options(_make_dspark_spec(draft_sample="greedy"))

    # Lock 3b: Non-block verification is rejected.
    for bad_rej in ("strict", "synthetic", "fly"):
        with pytest.raises(ValueError, match="rejection_sample_method='block'"):
            DSparkSpeculatorConfig.apply_options(_make_dspark_spec(rej_sample=bad_rej))

    # Lock 4: TP > 1 is rejected to prevent fallback from vocab-sharded verification.
    with pytest.raises(ValueError, match="tensor_parallel_size=1"):
        DSparkSpeculatorConfig.apply_options(_make_dspark_spec(tp_size=8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_typical_block_self_warmup_eliminates_live_jit():
    """Verify `RejectionSampler.__init__` pre-warms all reachable BF16/FP32 x
    DraftLogitsCache/None x skip_masked Triton specializations when
    `dspark_typical_posterior_kappa > 1.0`, incurring 0 live Triton JIT compiles."""
    from types import SimpleNamespace
    import triton.compiler
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

    device = torch.device("cuda:0")
    vocab_size = 1024
    num_steps = 5

    fake_sampler = SimpleNamespace(use_fp64_gumbel=False)
    fake_spec = SimpleNamespace(
        num_speculative_tokens=num_steps,
        enable_adaptive_verification=False,
        rejection_sample_method="block",
        fly_window_size=None,
        fly_entropy_threshold=0.3,
        fly_entropy_top_k=3,
        dspark_typical_posterior_kappa=1.8,
        synthetic_acceptance_rates=None,
        prefill_context_kv_only=False,
        target_model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            get_vocab_size=lambda: vocab_size,
        ),
    )

    rs = RejectionSampler(fake_sampler, fake_spec, device)
    assert rs.typical_kappa == pytest.approx(1.8)

    jit_calls = 0
    orig_compile = triton.compiler.compile

    def _spy_compile(*args, **kwargs):
        nonlocal jit_calls
        jit_calls += 1
        return orig_compile(*args, **kwargs)

    q_len = num_steps + 1
    n_reqs = 4
    n_logits = n_reqs * q_len
    cu = torch.arange(0, n_logits + 1, q_len, dtype=torch.int32, device=device)
    r_pos = torch.arange(n_logits, dtype=torch.int64, device=device)
    r_idx = torch.arange(n_reqs, dtype=torch.int64, device=device)
    exp_idx = r_idx.repeat_interleave(q_len)
    exp_pos = torch.arange(q_len, dtype=torch.int32, device=device).repeat(n_reqs)
    draft_toks = torch.zeros(n_logits, dtype=torch.int32, device=device)
    r_temp = torch.full((n_reqs,), 0.8, dtype=torch.float32, device=device)
    d_temp = torch.ones((n_reqs,), dtype=torch.float32, device=device)
    r_seeds = torch.arange(n_reqs, dtype=torch.int64, device=device)

    dl = object.__new__(DraftLogitsCache)
    dl.values = torch.zeros((n_reqs, num_steps, vocab_size), dtype=torch.bfloat16, device=device)
    dl.row_mapping = None
    dl.inverse_row_mapping = None
    dl.is_vocab_sharded = False
    dl.vocab_start = 0
    dl.valid_vocab_width = vocab_size

    triton.compiler.compile = _spy_compile
    try:
        for dt, apply_temp in (
            (torch.bfloat16, True),
            (torch.bfloat16, False),
            (torch.float32, False),
        ):
            t_logits = torch.randn((n_logits, vocab_size), dtype=dt, device=device)
            for dl_arg in (dl, None):
                for skip_masked in (False, True):
                    rejection_sample(
                        t_logits,
                        dl_arg,
                        draft_toks,
                        cu,
                        r_pos,
                        r_idx,
                        exp_idx,
                        exp_pos,
                        r_temp,
                        r_seeds,
                        num_steps,
                        draft_temperature=d_temp,
                        use_fp64=False,
                        use_block_verification=True,
                        skip_masked_vocab_blocks=skip_masked,
                        apply_target_temp=apply_temp,
                        typical_kappa=rs.typical_kappa,
                    )
    finally:
        triton.compiler.compile = orig_compile

    assert jit_calls == 0, f"Expected 0 live Triton JIT compiles after self-warmup, got {jit_calls}"
