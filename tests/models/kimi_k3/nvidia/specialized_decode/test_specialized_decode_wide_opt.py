# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3.1 specialized decode wide-batch optimizations:

- CPU-runnable tests (no GPU):
  - `QueryWait` grid sizing across small/wide batches and high-priority `side_stream`.
  - `WideMoE` split-K front & accumulating tail-up tactic policies (SMEM budget,
    K-tile divisibility, epilogue alignment) and `WideMoE.tail` stream-join order.
- SM100/SM103 GPU tests:
  - `PreparedProjection(..., output_dtype=torch.float32)` on the TP8 sharded front
    shape `[M, 7168] @ [560, 7168]^T -> FP32`.
  - `PreparedProjection(..., accumulate=True)` on the strided TP8 tail up-projection
    slice `shared[:, start:start+896] += normed @ up^T` (including tail-row M).
"""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

SM100_SMEM_BYTES = 232448


def _splitk_smem_bytes(tactic: tuple[int, int, int, int]) -> int:
    mma_m, mma_n, split_k, stages = tactic
    align = lambda v, a: ((v + a - 1) // a) * a
    cursor = align(mma_m * 128 * 2 * stages, 1024) + mma_n * 128 * 2 * stages
    cursor = align(cursor, 8) + (2 * stages + 3) * 8
    cursor = align(cursor, 4) + 4
    if split_k == 1:
        return cursor
    return align(align(cursor, 128) + (split_k - 1) * mma_m * mma_n * 4, 8) + 8


@pytest.mark.parametrize(
    ("batch", "want_ctas"),
    [(1, 2), (5, 9), (16, 27), (32, 54), (64, 108), (128, 128), (320, 128)],
)
def test_query_wait_ctas_scaling(batch: int, want_ctas: int):
    pytest.importorskip("cutlass")
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.overlap import (
        QUERY_WAIT_MAX_CTAS,
        QueryWait,
    )

    wait = QueryWait(batch, gathered=96, q_heads=128, q_bytes=1)
    assert wait.ctas == want_ctas
    assert 1 <= wait.ctas <= QUERY_WAIT_MAX_CTAS
    # At M=128 (C=32, K=3), 128 CTAs cut per-thread polling steps from 54 to 14.
    if batch == 128:
        steps = -(-wait.chunks // (wait.ctas * 256))
        assert steps == 14


def test_dsa_side_stream_uses_high_priority(monkeypatch):
    pytest.importorskip("cutlass")
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa import overlap

    created: list[tuple[int, int]] = []

    class FakeStream:
        @staticmethod
        def priority_range():
            return (0, -5)

        def __init__(self, *, device: int, priority: int = 0):
            created.append((device, priority))

    overlap.side_stream.cache_clear()
    try:
        monkeypatch.setattr(torch.cuda, "Stream", FakeStream)
        monkeypatch.setattr(
            torch.cuda,
            "current_stream",
            lambda _dev: SimpleNamespace(priority_range=FakeStream.priority_range),
        )
        monkeypatch.setattr(
            torch.accelerator, "device_index", lambda _idx: nullcontext()
        )
        overlap.side_stream(3)
        assert created == [(3, -5)]
    finally:
        overlap.side_stream.cache_clear()


@pytest.mark.parametrize("k", [7168])
def test_wide_front_policies_valid(k: int):
    pytest.importorskip("cutlass")
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe.wide import (
        WIDE_FRONT_MAX,
        wide_front_policies,
    )

    batches = [1, 64, 65, 80, 128, 192, 193, 256, 320, 352]
    policies = wide_front_policies(batches, k)
    assert sorted(policies) == [b for b in batches if 64 < b <= WIDE_FRONT_MAX]
    for batch, tactic in policies.items():
        mma_m, mma_n, split_k, _ = tactic
        assert (k // 128) % split_k == 0, (batch, tactic)
        assert (mma_m * mma_n // 128) % 4 == 0, (batch, tactic)
        assert _splitk_smem_bytes(tactic) <= SM100_SMEM_BYTES, (batch, tactic)
    assert policies[128] == (64, 64, 4, 5)
    assert policies[320] == (64, 64, 2, 5)


@pytest.mark.parametrize("k", [3584])
def test_wide_up_policies_valid(k: int):
    pytest.importorskip("cutlass")
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe.wide import (
        WIDE_UP_MAX,
        wide_up_policies,
    )

    batches = [1, 64, 65, 80, 128, 129, 192, 256, 320, 352]
    policies = wide_up_policies(batches, k)
    assert sorted(policies) == [b for b in batches if 64 < b <= WIDE_UP_MAX]
    for batch, tactic in policies.items():
        mma_m, mma_n, split_k, _ = tactic
        assert (k // 128) % split_k == 0, (batch, tactic)
        assert (mma_m * mma_n // 128) % 4 == 0, (batch, tactic)
        assert _splitk_smem_bytes(tactic) <= SM100_SMEM_BYTES, (batch, tactic)
    assert policies[128] == (64, 64, 4, 5)
    assert policies[320] == (64, 64, 2, 6)


@pytest.mark.parametrize("placement", ["front", "tail"])
def test_wide_moe_tail_wait_order(placement: str, monkeypatch):
    """When shared_experts is not placed in 'tail', join it before the latent
    norm so `rmsNormLamport -> up_proj` stay adjacent on `main` for PDL."""
    pytest.importorskip("cutlass")
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe import wide

    events: list[str] = []

    class FakeStream:
        def wait_event(self, ev):
            events.append(f"wait:{ev}")

    moe = wide.WideMoE.__new__(wide.WideMoE)
    moe.state = SimpleNamespace(device=torch.device("cpu"), events=["e0", "e1", "sh"])
    moe.shared = {128: placement}
    moe.norm = "norm"
    moe.columns = (0, 896)
    moe.up = torch.zeros(896, 3584, dtype=torch.bfloat16)

    class FakeUpProj:
        kernels = {128: object()}

        def run(self, x, out):
            events.append("up_proj")
            return out

    moe.up_proj = FakeUpProj()  # type: ignore[assignment]

    def fake_ar_norm(routed, norm):
        events.append("ar_norm")
        return routed

    moe.module = SimpleNamespace(
        experts=SimpleNamespace(allreduce_norm_latent_out=fake_ar_norm)
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev: FakeStream())

    def fake_ar_hidden(x):
        events.append("ar_hidden")
        return x

    monkeypatch.setattr(wide, "tensor_model_parallel_all_reduce", fake_ar_hidden)
    routed = torch.zeros(128, 3584, dtype=torch.bfloat16)
    shared = torch.zeros(128, 7168, dtype=torch.bfloat16)
    out = moe.tail(routed, shared)
    assert out is shared
    if placement == "front":
        assert events == ["wait:sh", "ar_norm", "up_proj", "ar_hidden"]
    else:
        assert events == ["ar_norm", "wait:sh", "up_proj", "ar_hidden"]


@pytest.mark.skipif(
    not (
        current_platform.is_cuda() and current_platform.is_device_capability_family(100)
    ),
    reason="SplitKGemm requires SM100/SM103",
)
@pytest.mark.parametrize("rows", [80, 128, 320])
def test_wide_front_splitk_fp32_matches_reference(rows: int):
    pytest.importorskip("cutlass")
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm.projection import (
        PreparedProjection,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe.wide import (
        wide_front_policies,
    )

    n, k = 560, 7168
    gen = torch.Generator(device="cuda").manual_seed(100 + rows)
    weight = (torch.randn(n, k, device="cuda", generator=gen) / k**0.5).bfloat16()
    x = torch.randn(rows, k, device="cuda", generator=gen).bfloat16()
    proj = PreparedProjection(
        weight, wide_front_policies([rows], k), output_dtype=torch.float32
    ).prepare()
    out = torch.full((rows, n), float("nan"), device="cuda", dtype=torch.float32)
    proj.run(x, out)
    ref = x.float() @ weight.float().T
    assert torch.isfinite(out).all()
    err = float((out - ref).norm() / ref.norm())
    assert err < 2e-3, (rows, err)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=1e-2)


@pytest.mark.skipif(
    not (
        current_platform.is_cuda() and current_platform.is_device_capability_family(100)
    ),
    reason="SplitKGemm requires SM100/SM103",
)
@pytest.mark.parametrize("rows", [80, 128, 320])
@pytest.mark.parametrize("rank", [0, 3, 7])
def test_wide_up_splitk_accumulate_strided_matches_addmm(rows: int, rank: int):
    pytest.importorskip("cutlass")
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm.projection import (
        PreparedProjection,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe.wide import (
        wide_up_policies,
    )

    n, k, hidden = 896, 3584, 7168
    start = rank * n
    gen = torch.Generator(device="cuda").manual_seed(200 + rows + rank)
    weight = (torch.randn(n, k, device="cuda", generator=gen) / k**0.5).bfloat16()
    normed = torch.randn(rows, k, device="cuda", generator=gen).bfloat16()
    shared = torch.randn(rows, hidden, device="cuda", generator=gen).bfloat16()
    ref_shared = shared.clone()
    ref_shared.narrow(-1, start, n).addmm_(normed, weight.t())

    proj = PreparedProjection(
        weight, wide_up_policies([rows], k), accumulate=True
    ).prepare()
    proj.run(normed, shared.narrow(-1, start, n))

    # Columns outside [start, start + n) must stay bit-identical.
    if start > 0:
        assert torch.equal(shared[:, :start], ref_shared[:, :start])
    if start + n < hidden:
        assert torch.equal(shared[:, start + n :], ref_shared[:, start + n :])
    ours = shared.narrow(-1, start, n).float()
    want = ref_shared.narrow(-1, start, n).float()
    assert torch.isfinite(ours).all()
    err = float((ours - want).norm() / want.norm())
    assert err < 4e-3, (rows, rank, err)
    torch.testing.assert_close(ours, want, atol=0.1, rtol=2e-2)
