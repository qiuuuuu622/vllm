# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The cost-model tactic selectors pick what the replaced tables picked on
every production shape and architecture.

The expected tactics come from the tables and fitted policies the selectors
replace, copied below verbatim from local-main 92a1db5fe. Production shapes:
DeepSeek-V4.1-Flash on RTX PRO 6000 (SM120, 188 SMs, TP8), GLM-5.3-Flash on
RTX 6000D (SM120, 156 SMs, TP4) and Kimi-K3.1 on B300 (SM103, TP8).
"""

from dataclasses import replace

import pytest
import torch

from vllm.model_executor.kernels.linear import decode_gemv
from vllm.model_executor.kernels.linear.cost_model import DeviceSpec, cheapest
from vllm.model_executor.kernels.linear.cute_dsl import _fp8_gemv_layout as gemv
from vllm.model_executor.kernels.linear.cute_dsl import _fp8_ptpc_config as ptpc
from vllm.model_executor.kernels.linear.cute_dsl import _ll_bf16_sm12x as sm12x
from vllm.model_executor.kernels.linear.cute_dsl import ll_bf16
from vllm.model_executor.kernels.linear.cute_dsl._fp8_ptpc_layout import (
    PtpcConfig,
    PtpcLayout,
)

PRO_6000 = DeviceSpec(188, 102400, 101376, 65536, 1536, 128 << 20, 1.792e12, 2.43e9)
RTX_6000D = replace(PRO_6000, sms=156)

# ---- local-main 92a1db5fe: ll_bf16.py (SM12x tables, dispatch) ----
_SM120F_TUNED_DOTPROD_BS = {(5120, 32): {M: 128 for M in range(5, 9)}}
_SM120F_TUNED_SPLITK_CONFIGS = {
    (5120, 256): {
        **{M: (4, 4) for M in range(9, 17)},
        **{M: (1, 5) for M in range(81, 177)},
        **{M: (1, 2) for M in range(177, 369)},
    },
    (5120, 32): {M: (4, 4) for M in range(9, 65)},
    (5120, 384): {
        **{M: (4, 4) for M in range(9, 17)},
        **{M: (1, 5) for M in range(81, 177)},
        **{M: (1, 2) for M in range(177, 257)},
    },
    (4096, 288): {M: (1, 4) for M in range(65, 97)},
    (512, 128): {M: (1, 4) for M in range(9, 65)},
}
_SM100F_TUNED_DOTPROD_BS = {(6144, 256): {M: 256 for M in (1, 3, 4)}}
_SM100F_TUNED_SPLITK_CONFIGS = {
    (4096, 256): {**{M: (8, 5) for M in (5, 8)}, 9: (8, 2)},
    (5120, 1792): {M: (2, 4) for M in range(5, 17)},
    (5120, 3584): {M: (2, 4) for M in range(5, 17)},
    (7168, 256): {14: (8, 2)},
    (6144, 256): {M: (8, 2) for M in (9, 12, 16)},
    (7168, 384): {M: (7, 5) for M in (13, 16)},
}


def _old_dispatch(M, K, N, sm120):
    tuned_bs = _SM120F_TUNED_DOTPROD_BS if sm120 else _SM100F_TUNED_DOTPROD_BS
    tuned = _SM120F_TUNED_SPLITK_CONFIGS if sm120 else _SM100F_TUNED_SPLITK_CONFIGS
    default = (2, 4) if sm120 else (6, 4)
    splitk = tuned.get((K, N), {}).get(M)
    bs = tuned_bs.get((K, N), {}).get(M)
    if splitk is None and (bs is not None or M <= 4 or K < 2048):
        return ("dotprod", bs or 128)
    if splitk is None and sm120 and N >= 8192 and K >= 2048 and M <= 16:
        return ("splitk", 1, 2)
    return ("splitk", *(splitk or default))


# Production (K, N) and token counts of ll_bf16 on SM12x, with the device.
_SM12X_SHAPES = [
    (PRO_6000, 5120, 384, range(1, 65)),  # DSv4.1 router (GateLinear <= 64)
    (PRO_6000, 5120, 32, range(1, 65)),  # DSv4.1 indexer weights_proj
    (PRO_6000, 512, 128, range(1, 65)),  # DSv4.1 indexer wk
    (PRO_6000, 5120, 1024, range(1, 17)),  # DSv4.1 compressor
    (PRO_6000, 5120, 512, range(1, 33)),  # DSv4.1 indexer compressor
    (PRO_6000, 5120, 16160, range(2, 17)),  # DSv4.1 LM head, TP8
    (RTX_6000D, 4096, 288, range(1, 97)),  # GLM-5.3-Flash router
    (RTX_6000D, 4096, 128, range(1, 65)),  # GLM indexer wk, kpool gate
    (RTX_6000D, 4096, 32, range(1, 65)),  # GLM indexer weights
    (RTX_6000D, 4096, 38720, range(2, 17)),  # GLM LM head, TP4
]
# The table entries, on the device they were measured on.
_SM12X_TABLE = [
    (PRO_6000 if K in (512, 5120) else RTX_6000D, K, N, M)
    for (K, N), M in [
        *((shape, M) for shape, t in _SM120F_TUNED_SPLITK_CONFIGS.items() for M in t),
        *((shape, M) for shape, t in _SM120F_TUNED_DOTPROD_BS.items() for M in t),
    ]
]


def _new_dispatch(monkeypatch, M, K, N, family, device=PRO_6000):
    from vllm import platforms

    monkeypatch.setattr(
        platforms.current_platform,
        "is_device_capability_family",
        lambda f: f == family,
    )
    monkeypatch.setattr(
        platforms.current_platform, "is_device_capability", lambda cap: False
    )
    monkeypatch.setattr(sm12x, "device_spec", lambda index: device)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    key = ll_bf16.LLBf16Gemm().dispatch(M=M, K=K, N=N)
    if key.backend == "dotprod":
        return ("dotprod", key.bs)
    return ("splitk", key.split_k, key.num_stages)


@pytest.mark.parametrize(
    "device,K,N,M",
    [(d, K, N, M) for d, K, N, ms in _SM12X_SHAPES for M in ms] + _SM12X_TABLE,
)
def test_ll_bf16_sm12x_matches_table(monkeypatch, device, K, N, M):
    got = _new_dispatch(monkeypatch, M, K, N, 120, device)
    assert got == _old_dispatch(M, K, N, sm120=True)


# Kimi-K3.1 on B300 (TP8): the 896-expert router takes ll_bf16 up to 16 rows;
# KDA q/k/v/g (1536 columns each) and o (12288 -> 7168) for any path to it.
_SM103_SHAPES = [
    (7168, 896),
    (7168, 1536),
    (7168, 6144),
    (1536, 7168),
    (12288, 7168),
    *_SM100F_TUNED_SPLITK_CONFIGS,
    *_SM100F_TUNED_DOTPROD_BS,
]


@pytest.mark.parametrize("K,N", _SM103_SHAPES)
@pytest.mark.parametrize("M", range(1, 17))
def test_ll_bf16_sm103_unchanged(monkeypatch, K, N, M):
    got = _new_dispatch(monkeypatch, M, K, N, 100)
    assert got == _old_dispatch(M, K, N, sm120=False)


def _sm12x_model(m, k, n, device):
    if m <= 4 or k < 2048:
        return sm12x.DOTPROD
    launches = ((t, sm12x._launch(m, k, n, t)) for t in sm12x.SPLITK_TACTICS)
    return cheapest(launches, device, sm12x.LL_BF16_SPLITK)


def test_ll_bf16_pins_differ_from_the_model():
    for (k, n), pins in sm12x.PINS.items():
        device = PRO_6000 if k in (512, 5120) else RTX_6000D
        for pin in pins:
            for m in range(pin.first, pin.last + 1):
                assert pin.tactic != _sm12x_model(m, k, n, device), (k, n, m)


# ---- local-main 92a1db5fe: fp8_gemv.default_config, SM12X_DECODE_GEMV ----
def _old_gemv_config(n, k, rows, sms, block_scales=False, gated=False):
    x_tiles = (rows + 7) // 8
    tiles, k_groups = n // 16, k // 32
    candidates = []
    for warps_n in (1, 2, 4, 8, 16):
        for warps_k in (1, 2, 4, 8, 16):
            if tiles % warps_n or warps_n * warps_k > 16 or (gated and warps_n % 4):
                continue
            for groups in range(1, 17):
                if k_groups % (warps_k * groups) or (block_scales and groups % 4):
                    continue
                config = gemv.GemvConfig(warps_n, warps_k, groups)
                kernel = gemv.GemvLayout(n, k, x_tiles, config, block_scales)
                split_read = kernel.splits * kernel.cta_rows * kernel.x_rows * 4
                if kernel.smem_bytes() > 101376 or (
                    kernel.splits > 1 and split_read > 96 << 10
                ):
                    continue
                ctas = kernel.row_blocks * kernel.splits
                busiest = -(-ctas // sms)
                cost = busiest * (
                    kernel.cta_rows * kernel.cta_cols
                    + 1.0 * 2 * rows * kernel.cta_cols
                    + (2 << 10) * groups
                )
                if kernel.splits > 1:
                    cost += (32 << 10) + kernel.splits * kernel.cta_rows * rows * 4
                fills = sms // 2 <= ctas <= 4 * sms
                candidates.append((not fills, cost, config))
    return min(candidates, key=lambda c: (c[0], c[1]))[2]


_OLD_DECODE_SPLITS = {
    (1792, 5120): ((6, (2, 4, 8)), (12, (4, 4, 8)), (24, None)),
    (576, 5120): ((6, (2, 2, 10)), (12, (2, 4, 4)), (24, None)),
    (1024, 4096): ((6, (2, 8, 4)), (12, (2, 4, 8)), (24, None)),
}

# DSv4.1-Flash MXFP8 dense projections on RTX PRO 6000, TP8: (N, K, gated).
_GEMV_SHAPES = [
    (1792, 5120, False),  # fused wq_a / wkv
    (4096, 1280, False),  # wq_b
    (1024, 4096, False),  # wo_a (inverse RoPE)
    (5120, 1024, False),  # wo_b
    (576, 5120, False),  # shared gate_up, unpaired
    (576, 5120, True),  # shared gate_up, paired
    (5120, 288, False),  # shared down
]


def _old_decode_split(n, k, rows, gated):
    for max_rows, split in () if gated else _OLD_DECODE_SPLITS.get((n, k), ()):
        if rows <= max_rows:
            if split is not None:
                return gemv.GemvConfig(*split)
            break
    return _old_gemv_config(n, k, rows, 188, gated=gated)


@pytest.mark.parametrize("n,k,gated", _GEMV_SHAPES)
@pytest.mark.parametrize("rows", range(1, decode_gemv.SM12X_DECODE_GEMV.max_rows + 2))
def test_decode_gemv_matches_table(n, k, gated, rows):
    policy = decode_gemv.SM12X_DECODE_GEMV
    model = gemv.select_config(n, k, min(rows, policy.max_rows), PRO_6000, gated=gated)
    takes, pin = policy.split(n, k, rows, gated, lambda: model)
    if rows > policy.max_rows:
        assert (takes, pin) == (False, None)
        return
    assert takes and (pin or model) == _old_decode_split(n, k, rows, gated)
    assert pin is None or pin != model


@pytest.mark.parametrize("sms", [84, 156, 170, 188])
@pytest.mark.parametrize("n", [256, 576, 1024, 1152, 1792, 3072, 4096, 5120, 7168])
@pytest.mark.parametrize("k", [288, 1024, 1280, 1536, 4096, 5120, 7168])
def test_gemv_default_config_matches_fitted_policy(sms, n, k):
    device = replace(PRO_6000, sms=sms)
    for rows in (1, 5, 8, 9, 13, 17, 24, 32, 48):
        for gated in (False, True) if n % 64 == 0 else (False,):
            for block_scales in (False, True) if n % 128 == k % 128 == 0 else (False,):
                if gated and block_scales:
                    continue
                try:
                    old = _old_gemv_config(n, k, rows, sms, block_scales, gated)
                except ValueError:  # no split fits
                    with pytest.raises(AssertionError):
                        gemv.select_config(n, k, rows, device, block_scales, gated)
                    continue
                new = gemv.select_config(n, k, rows, device, block_scales, gated)
                assert new == old, (rows, gated, block_scales)


# ---- local-main 92a1db5fe: _fp8_ptpc_config.select_config ----
def _old_ptpc_config(n, k, x_tiles, sms, smem_limit=101376):
    rows = x_tiles * 8
    candidates = []
    for warps_n in (1, 2, 4):
        for warps_k in (2, 4):
            warps = warps_n * warps_k
            if warps < 4 or warps > 8:
                continue
            for b_tiles_n in (1, 2):
                cta_n, cta_k = warps_n * b_tiles_n * 16, warps_k * 64
                if n % cta_n != 0 or k % cta_k != 0:
                    continue
                n_blocks = n // cta_n
                for splits in (1, 2, 3, 4):
                    if k % (splits * cta_k) != 0 or k // (splits * cta_k) < 2:
                        continue
                    cfg = PtpcConfig(warps_n, warps_k, splits, 3, b_tiles_n)
                    kernel = PtpcLayout(n, k, x_tiles, cfg)
                    smem = kernel.smem_bytes()
                    if smem > smem_limit:
                        continue
                    est_regs = 40 + 6 * b_tiles_n * x_tiles
                    regs_per_cta = ((est_regs + 7) // 8 * 8) * kernel.threads
                    ctas_per_sm = min(
                        smem_limit // max(smem, 1),
                        1536 // kernel.threads,
                        65536 // max(regs_per_cta, 1),
                        4,
                    )
                    if ctas_per_sm < 1:
                        continue
                    total_ctas = n_blocks * splits
                    slots = sms * min(ctas_per_sm, 3)
                    waves = -(-total_ctas // slots)
                    active = min(total_ctas, slots)
                    occ = max(1.0, (2.0 * sms) / max(active, 1))
                    wave = 1.0 + 0.35 * (waves * active / total_ctas - 1.0)
                    work = (
                        n * k
                        + 0.25 * n_blocks * rows * k
                        + (n_blocks * k // cta_k) * 4096
                    )
                    split_cost = (
                        (splits * rows * n * 16 + total_ctas * 24576)
                        if splits > 1
                        else 0
                    )
                    good = sms <= total_ctas <= 4 * sms
                    candidates.append((not good, occ * wave * work + split_cost, cfg))
    if not candidates:
        return None
    return min(candidates, key=lambda item: (item[0], item[1]))[2]


# GLM-5.3-Flash fp8_per_channel projections on RTX 6000D, TP4: (N, K).
_PTPC_SHAPES = [
    (6416, 4096),  # KDA in_proj_qkvbfg_a
    (4096, 2048),  # KDA o_proj
    (2048, 128),  # KDA f_b / g_b
    (2048, 4096),  # MLA fused_qkv_a_proj
    (4096, 1536),  # MLA q_b_proj, indexer wq_b
    (4096, 4096),  # MLA o_proj
    (1024, 4096),  # shared experts gate_up
    (4096, 512),  # shared experts down
]


@pytest.mark.parametrize("n,k", _PTPC_SHAPES)
def test_fp8_ptpc_matches_fitted_policy_on_production_shapes(n, k):
    for x_tiles in range(1, ptpc.max_rows_for_shape(n, k) // 8 + 1):
        got = ptpc.select_config(n, k, x_tiles, RTX_6000D)
        assert got == _old_ptpc_config(n, k, x_tiles, 156), x_tiles


@pytest.mark.parametrize("sms", [84, 156, 170, 188])
@pytest.mark.parametrize("n", [512, 1024, 2048, 3072, 4096, 6144, 6416, 8192, 12288])
@pytest.mark.parametrize("k", [128, 512, 1536, 2048, 4096, 7168, 8192])
def test_fp8_ptpc_matches_fitted_policy(sms, n, k):
    device = replace(PRO_6000, sms=sms)
    for x_tiles in range(1, 9):
        got = ptpc.select_config(n, k, x_tiles, device)
        assert got == _old_ptpc_config(n, k, x_tiles, sms), x_tiles
