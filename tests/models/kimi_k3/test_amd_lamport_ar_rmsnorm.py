# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for gfx950 TP8 Lamport AR thresholds and fused Lamport AR + RMSNorm."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.multiprocessing import spawn

from tests.utils import (
    ensure_current_vllm_config,
    init_test_distributed_environment,
    multi_gpu_test,
)
from vllm.distributed.device_communicators.aiter_custom_all_reduce import (
    AiterCustomAllreduce,
)
from vllm.model_executor.layers.fused_allreduce_gemma_rms_norm import (
    _can_use_aiter_fused_ar_rms,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.models.common.ops import fused_allreduce_rms_norm as fused_ar_mod
from vllm.models.kimi_k3.amd import latent_moe_runner
from vllm.models.kimi_k3.amd.ops import lamport_ar_rmsnorm as lamport_mod
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port


def _fake_aiter_ar(
    *,
    is_gfx950: bool = True,
    world_size: int = 8,
    lamport_enabled: bool = True,
    disabled: bool = False,
    is_capturing: bool = False,
    lamport_calls: list | None = None,
    fallback_calls: list | None = None,
) -> AiterCustomAllreduce:
    ca = object.__new__(AiterCustomAllreduce)

    class _FakeImpl:
        def __init__(self) -> None:
            self.disabled = disabled
            self.lamport_enabled = lamport_enabled
            self.world_size = world_size
            self.fully_connected = True
            self._ptr = 12345
            self._IS_CAPTURING = is_capturing

        def should_custom_ar(self, inp: torch.Tensor) -> bool:
            return inp.numel() * inp.element_size() <= AiterCustomAllreduce.MAX_SIZE

        def custom_all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
            if fallback_calls is not None:
                fallback_calls.append(inp.shape)
            return inp + 1

    def _fake_lamport(ptr: int, inp: torch.Tensor, out: torch.Tensor, k: int) -> None:
        if lamport_calls is not None:
            lamport_calls.append((ptr, inp.shape, k))
        out.copy_(inp * 2)

    ca._impl = _FakeImpl()
    ca._register_graph_buffers = True
    ca._is_gfx950 = is_gfx950
    ca._lamport_ar_fn = _fake_lamport
    return ca


@pytest.mark.parametrize(
    "shape,dtype,kwargs,expect_extended",
    [
        # <= 1 MiB: handled by AITER's built-in Lamport path
        ((64, 7168), torch.bfloat16, {}, False),
        ((128, 3584), torch.bfloat16, {}, False),
        # (1 MiB, 1.5 MiB]: routed to extended Lamport 2-shot
        ((80, 7168), torch.bfloat16, {}, True),
        ((96, 7168), torch.bfloat16, {}, True),
        ((192, 3584), torch.bfloat16, {}, True),
        ((96, 7168), torch.float16, {}, True),
        # > 1.5 MiB: falls back to cross_device_reduce_2stage
        ((112, 7168), torch.bfloat16, {}, False),
        ((128, 7168), torch.bfloat16, {}, False),
        # Ineligible dtype / arch / TP / lamport state
        ((96, 7168), torch.float32, {}, False),
        ((96, 7168), torch.bfloat16, {"is_gfx950": False}, False),
        ((96, 7168), torch.bfloat16, {"world_size": 4}, False),
        ((96, 7168), torch.bfloat16, {"lamport_enabled": False}, False),
        ((96, 7168), torch.bfloat16, {"disabled": True}, False),
    ],
)
def test_extended_lamport_2shot_dispatch_gate(
    shape: tuple[int, int],
    dtype: torch.dtype,
    kwargs: dict,
    expect_extended: bool,
) -> None:
    lamport_calls: list = []
    fallback_calls: list = []
    ca = _fake_aiter_ar(
        lamport_calls=lamport_calls, fallback_calls=fallback_calls, **kwargs
    )
    inp = torch.ones(shape, dtype=dtype)
    out = ca.custom_all_reduce(inp)
    assert out is not None
    if expect_extended:
        assert lamport_calls == [(12345, shape, 2)]
        assert fallback_calls == []
        torch.testing.assert_close(out, inp * 2)
    else:
        assert lamport_calls == []
        assert fallback_calls == [shape]


def test_extended_lamport_capture_warmup_vs_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lamport_calls: list = []
    ca = _fake_aiter_ar(is_capturing=True, lamport_calls=lamport_calls)
    inp = torch.ones((96, 7168), dtype=torch.bfloat16)

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    warmup_out = ca.custom_all_reduce(inp)
    assert warmup_out is not None
    assert lamport_calls == []
    torch.testing.assert_close(warmup_out, torch.zeros_like(inp))

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    cap_out = ca.custom_all_reduce(inp)
    assert cap_out is not None
    assert lamport_calls == [(12345, (96, 7168), 2)]
    torch.testing.assert_close(cap_out, inp * 2)


def test_prefers_unfused_lamport_skips_aiter_1stage_fused_ar_rms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm._aiter_ops import rocm_aiter_ops

    ca_prefer_unfused = _fake_aiter_ar(
        is_gfx950=True, world_size=8, lamport_enabled=True
    )
    ca_allow_fused = _fake_aiter_ar(is_gfx950=False, world_size=8, lamport_enabled=True)
    assert ca_prefer_unfused.prefers_unfused_lamport_ar_rms is True
    assert ca_allow_fused.prefers_unfused_lamport_ar_rms is False

    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(
        rocm_aiter_ops, "is_custom_all_reduce_enabled", lambda: True
    )
    monkeypatch.setattr(
        fused_ar_mod, "flashinfer_trtllm_fused_allreduce_norm", None
    )
    monkeypatch.setattr(
        fused_ar_mod, "get_tensor_model_parallel_world_size", lambda: 8
    )

    fused_op_calls: list = []

    def _fake_fused_op(*args: object) -> tuple[object, object]:
        fused_op_calls.append(args)
        return (args[0], args[1])

    monkeypatch.setattr(
        rocm_aiter_ops,
        "get_fused_allreduce_rmsnorm_op",
        lambda: _fake_fused_op,
    )
    monkeypatch.setattr(
        fused_ar_mod, "tensor_model_parallel_all_reduce", lambda x: x * 2
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.ones((4, 3584), dtype=torch.bfloat16, device=device)
    res = torch.zeros_like(x)
    with ensure_current_vllm_config():
        norm = RMSNorm(3584).to(device=device, dtype=torch.bfloat16)

        monkeypatch.setattr(
            rocm_aiter_ops, "get_aiter_allreduce", lambda: ca_prefer_unfused
        )
        assert _can_use_aiter_fused_ar_rms(x) is False
        fused_ar_mod.fused_allreduce_rms_norm(x, res, norm)
        assert fused_op_calls == []

        monkeypatch.setattr(
            rocm_aiter_ops, "get_aiter_allreduce", lambda: ca_allow_fused
        )
        assert _can_use_aiter_fused_ar_rms(x) is True
        fused_ar_mod.fused_allreduce_rms_norm(x, res, norm)
        assert len(fused_op_calls) == 1


def test_rocm_aiter_fused_ar_rms_impl_respects_prefers_unfused_lamport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm._aiter_ops as aiter_ops_mod
    from vllm._aiter_ops import rocm_aiter_ops

    unfused_calls: list[tuple[tuple[int, ...], bool]] = []
    fused_calls: list[tuple[tuple[int, ...], bool]] = []

    def _fake_unfused(inp, res, weight, eps, gemma_norm):
        unfused_calls.append((tuple(inp.shape), gemma_norm))
        return inp, res

    def _fake_fused(inp, res, _w, _eps, **kw):
        fused_calls.append((tuple(inp.shape), kw["use_1stage"]))
        return inp, res

    ca_prefer = _fake_aiter_ar(is_gfx950=True, world_size=8, lamport_enabled=True)
    ca_prefer._impl.custom_fused_ar_rms = _fake_fused
    monkeypatch.setattr(aiter_ops_mod, "_unfused_allreduce_rmsnorm", _fake_unfused)
    monkeypatch.setattr(rocm_aiter_ops, "get_aiter_allreduce", lambda: ca_prefer)

    x = torch.ones((32, 7168), dtype=torch.bfloat16)
    res = torch.zeros_like(x)
    w = torch.ones((7168,), dtype=torch.bfloat16)
    aiter_ops_mod._rocm_aiter_fused_allreduce_rmsnorm_impl(x, res, w, 1e-5, False)
    assert unfused_calls == [((32, 7168), False)]
    assert fused_calls == []


def test_maybe_lamport_ar_rmsnorm_eager_init_and_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm._aiter_ops import rocm_aiter_ops

    class _FakeTPGroup:
        world_size = 8
        rank_in_group = 0
        cpu_group = None

    tp_group = _FakeTPGroup()
    ca = _fake_aiter_ar(is_gfx950=True, world_size=8, lamport_enabled=True)
    init_calls: list[int] = []
    run_calls: list[tuple[int, int]] = []

    class _FakeState(lamport_mod.LamportTwoShotARRMSNorm):
        def __init__(self, hidden: int) -> None:
            init_calls.append(hidden)

        def __call__(
            self, hidden_states: torch.Tensor, weight: torch.Tensor, eps: float
        ) -> torch.Tensor:
            run_calls.append(tuple(hidden_states.shape))
            return hidden_states + 3

        def close(self) -> None:
            pass

    monkeypatch.setattr(lamport_mod, "on_gfx950", lambda: True)
    monkeypatch.setattr(lamport_mod.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(rocm_aiter_ops, "is_enabled", lambda: True)
    monkeypatch.setattr(rocm_aiter_ops, "get_aiter_allreduce", lambda: ca)
    monkeypatch.setattr(lamport_mod, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(lamport_mod, "_compile_kernel", lambda h, m: (object(), 1024))
    monkeypatch.setattr(lamport_mod, "tp_agree", lambda ok, g: ok)
    monkeypatch.setattr(
        lamport_mod,
        "LamportTwoShotARRMSNorm",
        lambda cg, r, h, m, dev, l, ib: _FakeState(h),
    )

    with ensure_current_vllm_config():
        norm = RMSNorm(3584).to(torch.bfloat16)

    orig_fn = lamport_mod.maybe_lamport_ar_rmsnorm
    assert orig_fn(torch.ones((16, 3584), dtype=torch.bfloat16), norm) is None

    if not torch.cuda.is_available():
        return

    norm = norm.cuda()
    # Capture before init declines without initializing.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    t16 = torch.ones((16, 3584), dtype=torch.bfloat16, device="cuda")
    assert orig_fn(t16, norm) is None
    assert init_calls == []

    # First eager pass with M > 256 (like profile_run) initializes cache but
    # returns None so caller falls back.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    t512 = torch.ones((512, 3584), dtype=torch.bfloat16, device="cuda")
    assert orig_fn(t512, norm) is None
    assert init_calls == [3584]
    assert run_calls == []

    # Subsequent capture call with M <= 256 uses cached state without re-init.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    t128 = torch.ones((128, 3584), dtype=torch.bfloat16, device="cuda")
    out = orig_fn(t128, norm)
    assert out is not None
    assert init_calls == [3584]
    assert run_calls == [(128, 3584)]

    # M == 0 declines cleanly.
    t0 = torch.ones((0, 3584), dtype=torch.bfloat16, device="cuda")
    assert orig_fn(t0, norm) is None


def test_shard_up_proj_tail_uses_lamport_ar_rmsnorm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fused_calls: list = []
    ar_calls: list = []
    norm_calls: list = []

    class _FakeNorm(RMSNorm):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)

        def forward(
            self,
            x: torch.Tensor,
            residual: torch.Tensor | None = None,
        ) -> torch.Tensor:
            norm_calls.append(x.shape)
            return x

    def _fake_ar(x: torch.Tensor) -> torch.Tensor:
        ar_calls.append(x.shape)
        return x

    def _fake_fused(x: torch.Tensor, _n: RMSNorm) -> torch.Tensor:
        fused_calls.append(x.shape)
        return x

    runner = object.__new__(latent_moe_runner.ROCmLatentMoERunner)
    object.__setattr__(runner, "_logged_sharded_tail", True)
    object.__setattr__(runner, "_up_proj_preshard", True)
    object.__setattr__(runner, "_up_proj_shard_size", 4)
    object.__setattr__(
        runner,
        "routed_output_transform",
        SimpleNamespace(
            norm=_FakeNorm(),
            up_proj=SimpleNamespace(weight=torch.zeros(4, 8)),
        ),
    )
    object.__setattr__(
        runner, "_maybe_reduce_final_output", lambda s, t, output_is_reduced=None: s
    )
    monkeypatch.setattr(latent_moe_runner, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        latent_moe_runner,
        "tensor_model_parallel_all_reduce",
        _fake_ar,
    )

    fused_out = torch.ones(2, 8)
    shared = torch.zeros(2, 8)

    monkeypatch.setattr(
        latent_moe_runner,
        "maybe_lamport_ar_rmsnorm",
        _fake_fused,
    )
    runner._shard_up_proj_tail(fused_out, shared.clone(), None)
    assert fused_calls == [(2, 8)]
    assert ar_calls == []
    assert norm_calls == []

    monkeypatch.setattr(
        latent_moe_runner, "maybe_lamport_ar_rmsnorm", lambda x, n: None
    )
    runner._shard_up_proj_tail(fused_out, shared.clone(), None)
    assert ar_calls == [(2, 8)]
    assert norm_calls == [(2, 8)]


def _bf16_max_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> int:
    ai = a.view(torch.int16).to(torch.int32)
    bi = b.view(torch.int16).to(torch.int32)
    ai_ord = torch.where(ai < 0, 0x8000 - ai, ai)
    bi_ord = torch.where(bi < 0, 0x8000 - bi, bi)
    return int((ai_ord - bi_ord).abs().max().item())


def _tp8_worker(rank: int, world_size: int, port: str) -> None:
    import aiter

    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.distributed import cleanup_dist_env_and_memory, get_tp_group
    from vllm.distributed.parallel_state import graph_capture

    device = torch.device(f"cuda:{rank}")
    torch.accelerator.set_device_index(device)
    with ensure_current_vllm_config():
        init_test_distributed_environment(world_size, 1, rank, port, local_rank=rank)
        try:
            tp_group = get_tp_group()
            aiter_ar = rocm_aiter_ops.get_aiter_allreduce()
            assert aiter_ar is not None and aiter_ar.lamport_enabled

            # 1) Verify extended Lamport 2-shot (1 MiB, 1.5 MiB] vs 2-stage.
            for shape in ((96, 7168), (192, 3584), (128, 7168)):
                torch.manual_seed(2026 + rank)
                x = torch.randn(shape, dtype=torch.bfloat16, device=device) * 0.5
                ref = aiter_ar._impl.custom_all_reduce(x)
                assert ref is not None
                actual = aiter_ar.custom_all_reduce(x)
                assert actual is not None
                assert _bf16_max_ulp_diff(actual, ref) == 0

                with graph_capture(device=device) as ctx:
                    torch.accelerator.synchronize()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=ctx.stream):
                        g_out = aiter_ar.custom_all_reduce(x)
                g.replay()
                torch.cuda.synchronize()
                assert g_out is not None
                assert _bf16_max_ulp_diff(g_out, ref) == 0

            # 2) Verify fused Lamport AR + RMSNorm (H=3584, variable M, sentinel,
            #    cross-rank bit exactness, and CUDA-graph replay).
            norm = RMSNorm(3584, eps=1e-5).to(device=device, dtype=torch.bfloat16)
            torch.manual_seed(42)
            norm.weight.data.copy_(1.0 + 0.25 * torch.randn_like(norm.weight))

            # First eager call with M=512 initializes inbox and returns None.
            big = torch.zeros((512, 3584), dtype=torch.bfloat16, device=device)
            assert lamport_mod.maybe_lamport_ar_rmsnorm(big, norm) is None

            for m in (1, 7, 16, 32, 64, 128, 192, 256, 32):
                torch.manual_seed(1000 + m + rank)
                x = torch.randn((m, 3584), dtype=torch.bfloat16, device=device) * 0.5
                ref_ar = aiter_ar.custom_all_reduce(x)
                assert ref_ar is not None
                ref_aiter = aiter.rms_norm(ref_ar, norm.weight, norm.variance_epsilon)
                ref_fp32 = (
                    ref_ar.float()
                    * torch.rsqrt(
                        ref_ar.float().pow(2).mean(-1, keepdim=True)
                        + norm.variance_epsilon
                    )
                    * norm.weight.float()
                ).to(torch.bfloat16)

                out = lamport_mod.maybe_lamport_ar_rmsnorm(x, norm)
                assert out is not None
                torch.cuda.synchronize()
                assert _bf16_max_ulp_diff(out, ref_aiter) <= 1
                assert _bf16_max_ulp_diff(out, ref_fp32) <= 1

                # Bit-identical across all 8 TP ranks.
                r0 = out.clone()
                dist.broadcast(r0, src=0, group=tp_group.device_group)
                assert torch.equal(out.view(torch.int16), r0.view(torch.int16))

            # 0xFFFF sentinel payload must canonicalize and never hang.
            sent = torch.randn((8, 3584), dtype=torch.bfloat16, device=device)
            sent.view(torch.uint16)[0, 0] = 0xFFFF
            out_sent = lamport_mod.maybe_lamport_ar_rmsnorm(sent, norm)
            assert out_sent is not None
            torch.cuda.synchronize()
            assert torch.isnan(out_sent[0, 0])

            # CUDA graph capture + 10x replay across 3-buffer round rotation.
            torch.manual_seed(777 + rank)
            gx = torch.randn((128, 3584), dtype=torch.bfloat16, device=device) * 0.5
            g_ar = aiter_ar.custom_all_reduce(gx)
            assert g_ar is not None
            g_ref = aiter.rms_norm(g_ar, norm.weight, norm.variance_epsilon)
            with graph_capture(device=device) as ctx:
                torch.accelerator.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=ctx.stream):
                    g_out = lamport_mod.maybe_lamport_ar_rmsnorm(gx, norm)
            assert g_out is not None
            for _ in range(10):
                g.replay()
            torch.cuda.synchronize()
            g_ulp = _bf16_max_ulp_diff(g_out, g_ref)
            assert g_ulp <= 1, f"graph ulp={g_ulp}"
            r0_g = g_out.clone()
            dist.broadcast(r0_g, src=0, group=tp_group.device_group)
            assert torch.equal(g_out.view(torch.int16), r0_g.view(torch.int16))
        finally:
            lamport_mod.close_lamport_ar_rmsnorm()
            cleanup_dist_env_and_memory()


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm gfx950 only")
@multi_gpu_test(num_gpus=8)
def test_tp8_gfx950_lamport_extended_and_fused_ar_rmsnorm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("Requires gfx950 (MI350X)")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_CUSTOM_AR", "1")
    monkeypatch.setenv("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION", "NONE")
    spawn(_tp8_worker, args=(8, str(get_open_port())), nprocs=8, join=True)
