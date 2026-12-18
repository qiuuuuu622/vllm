# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for SM120 DP8+EP8 / Track B+C Round-3 fusion & tax patches:
1. `VLLM_DSV41_PREFILL_MHC_BALANCED_CHUNK`: balanced 128-row-aligned chunk
   sizing up to `FUSED_MAX_ROWS=1536` for fused `PostPrenormFusedMma` +
   `CollapseNormStatsFinish` only (leaves legacy `PostCollapse + DeepGEMM`
   strictly at `chunk=1024`).
2. `VLLM_DSV41_FUSE_AGRS_SHARED_MHC` + `_SplitWaveCombineDeferredJoin`:
   extends SM120 CuTe DSL mHC extra-add fusion to `agrs_async_pipeline.py`
   across single-chunk, non-deferred 2-chunk, decode whole-defer, and prefill
   `ready_rows > 0` split-overlap defer paths.
3. `ParallelEngramEmbedding.lookup`: skips no-op `- 0` subtraction when
   `vocab_start_idx == 0` before sorting.
"""

from __future__ import annotations

import base64
import contextlib
import importlib
import importlib.machinery
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

pytestmark = pytest.mark.cpu_test

_REPO_ROOT = Path(__file__).resolve().parents[4]


def _install_optional_cpu_stubs() -> None:
    class _StubType(type):
        def __getattr__(cls, name: str) -> Any:
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return _StubType(name, (), {})

    class _StubBase(metaclass=_StubType):
        def __init_subclass__(cls, **kwargs: Any) -> None:
            pass

        def __new__(cls, *args: Any, **kwargs: Any) -> Any:
            return object.__new__(cls)

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __class_getitem__(cls, item: Any) -> Any:
            return cls

    def _make_stub(name: str) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__path__ = []  # type: ignore[attr-defined]
        mod.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)

        def _ga(attr: str) -> Any:
            if attr.startswith("__") and attr.endswith("__"):
                raise AttributeError(attr)
            return _StubType(attr, (_StubBase,), {})

        mod.__getattr__ = _ga  # type: ignore[attr-defined]
        return mod

    for _ in range(40):
        try:
            import vllm.model_executor.layers.fused_moe.prepare_finalize.agrs_async_pipeline  # noqa: E501, F401

            return
        except ModuleNotFoundError as exc:
            missing = exc.name
            if not missing or missing.startswith("vllm"):
                raise
            parts = missing.split(".")
            for i in range(1, len(parts) + 1):
                sub = ".".join(parts[:i])
                if sub not in sys.modules:
                    sys.modules[sub] = base64 if sub == "pybase64" else _make_stub(sub)


_install_optional_cpu_stubs()

import vllm.envs as envs  # noqa: E402
from tests.models.deepseek_v41.nvidia.ampere_mhc_cpu import (  # noqa: E402
    load_ampere_mhc,
)
from tests.models.deepseek_v41.nvidia.ampere_mhc_cpu import (  # noqa: E402
    mk_module as _mk_module,
)
from vllm.envs_compile_factors import COMPILE_FACTORS  # noqa: E402
from vllm.model_executor.layers.fused_moe.activation import (  # noqa: E402
    MoEActivation,
)
from vllm.model_executor.layers.fused_moe.config import (  # noqa: E402
    FUSED_MOE_UNQUANTIZED_CONFIG,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize import (  # noqa: E402
    agrs_async_pipeline as agrs_mod,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize import (  # noqa: E402
    flashinfer_rdma as rdma_mod,
)
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (  # noqa: E402
    SharedExpertsOrder,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (  # noqa: E402
    TopKWeightAndReduceNoOP,
)


def _load_mhc_mod(monkeypatch: pytest.MonkeyPatch):
    pkg_paths = {
        "vllm.models": _REPO_ROOT / "vllm/models",
        "vllm.models.deepseek_v41": _REPO_ROOT / "vllm/models/deepseek_v41",
        "vllm.models.deepseek_v41.nvidia": (
            _REPO_ROOT / "vllm/models/deepseek_v41/nvidia"
        ),
        "vllm.models.deepseek_v41.nvidia.ops": (
            _REPO_ROOT / "vllm/models/deepseek_v41/nvidia/ops"
        ),
        "vllm.models.deepseek_v41.nvidia.specialized_decode": (
            _REPO_ROOT / "vllm/models/deepseek_v41/nvidia/specialized_decode"
        ),
    }
    for name, path in pkg_paths.items():
        if name not in sys.modules:
            pkg = _mk_module(name)
            pkg.__path__ = [str(path)]
            monkeypatch.setitem(sys.modules, name, pkg)

    ampere_mhc = load_ampere_mhc(monkeypatch)
    for stub_name, attrs in (
        (
            "vllm.models.deepseek_v41.nvidia.ops.mega_mhc",
            {
                "can_use_mega_mhc": lambda *a, **k: False,
                "mhc_shifted_post_pre_deep_gemm": lambda *a, **k: None,
            },
        ),
        (
            "vllm.model_executor.kernels.mhc.warmup",
            {"compute_mhc_pre_num_splits": lambda *a, **k: 1},
        ),
        (
            "vllm.utils.deep_gemm",
            {
                "is_deep_gemm_supported": lambda: True,
                "tf32_hc_prenorm_gemm": lambda *a, **k: None,
            },
        ),
    ):
        if stub_name not in sys.modules:
            monkeypatch.setitem(sys.modules, stub_name, _mk_module(stub_name, **attrs))

    mod_name = "vllm.models.deepseek_v41.nvidia.ops.mhc"
    had_mod = mod_name in sys.modules
    prev_mod = sys.modules.pop(mod_name, None)
    mod = importlib.import_module(mod_name)
    sys.modules.pop(mod_name, None)
    if had_mod and prev_mod is not None:
        sys.modules[mod_name] = prev_mod
    monkeypatch.setitem(sys.modules, mod_name, mod)
    return mod, ampere_mhc


def test_round3_env_vars_defaults_and_compile_factors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VLLM_DSV41_PREFILL_MHC_BALANCED_CHUNK", raising=False)
    monkeypatch.delenv("VLLM_DSV41_FUSE_AGRS_SHARED_MHC", raising=False)

    assert envs.VLLM_DSV41_PREFILL_MHC_BALANCED_CHUNK is False
    assert envs.VLLM_DSV41_FUSE_AGRS_SHARED_MHC is False

    for name in (
        "VLLM_DSV41_PREFILL_MHC_BALANCED_CHUNK",
        "VLLM_DSV41_FUSE_AGRS_SHARED_MHC",
    ):
        assert name in COMPILE_FACTORS
        for raw, expected in (
            ("0", False),
            ("false", False),
            ("1", True),
            ("true", True),
        ):
            monkeypatch.setenv(name, raw)
            actual = getattr(envs, name)
            assert actual is expected


@pytest.mark.parametrize(
    ("seg_rows", "expected_chunk", "expected_num_chunks"),
    [
        (512, 1024, 1),
        (1024, 1024, 1),
        (1536, 1536, 1),
        (2048, 1024, 2),
        (3072, 1536, 2),
        (4096, 1408, 3),
        (4608, 1536, 3),
        (5120, 1280, 4),
        (6144, 1536, 4),
        (11040, 1408, 8),
        (11151, 1408, 8),
    ],
)
def test_balanced_fused_mhc_chunk_geometry(
    monkeypatch: pytest.MonkeyPatch,
    seg_rows: int,
    expected_chunk: int,
    expected_num_chunks: int,
) -> None:
    mhc, _ = _load_mhc_mod(monkeypatch)
    c = mhc._balanced_fused_mhc_chunk(seg_rows)
    assert c == expected_chunk
    assert c % 128 == 0
    assert 128 <= c <= 1536
    assert (seg_rows + c - 1) // c == expected_num_chunks


@pytest.mark.parametrize("balanced", [False, True])
def test_prefill_shifted_post_pre_balanced_chunk_gating(
    monkeypatch: pytest.MonkeyPatch,
    balanced: bool,
) -> None:
    mhc, ampere_mhc = _load_mhc_mod(monkeypatch)
    rdma_mod.flush_pending_chunk_combine()

    monkeypatch.setenv(
        "VLLM_DSV41_PREFILL_MHC_BALANCED_CHUNK", "1" if balanced else "0"
    )
    monkeypatch.setenv("VLLM_DSV41_PREFILL_MHC_PRENORM", "1")
    monkeypatch.setenv("VLLM_DSV41_MHC_POST_V2_PREFETCH", "1")
    monkeypatch.setenv("VLLM_DSV41_MHC_INPLACE_RESIDUAL", "1")
    monkeypatch.setenv("VLLM_DSV41_FUSE_WAVE_COMBINE_MHC", "0")
    monkeypatch.setenv("VLLM_DSV41_PREFILL_MHC_MXFP8", "0")

    monkeypatch.setattr(ampere_mhc, "_prefill_mhc_prenorm_mode", lambda: "fused")
    monkeypatch.setattr(ampere_mhc, "_dbo_enabled", lambda: False)

    seen_chunks: list[tuple[int, int, int]] = []

    def fake_fused_range(*args: Any, **kwargs: Any) -> bool:
        seen_chunks.append((kwargs["r_start"], kwargs["r_end"], kwargs["chunk"]))
        return True

    monkeypatch.setattr(ampere_mhc, "mhc_post_pre_fused_range", fake_fused_range)

    m = 3072
    hidden = 512
    x = torch.zeros((m, hidden), dtype=torch.bfloat16)
    res = torch.zeros((m, 4, hidden), dtype=torch.bfloat16)
    post = torch.zeros((m, 4, 1), dtype=torch.float32)
    comb = torch.zeros((m, 4, 4), dtype=torch.float32)
    fn = torch.zeros((24, 4 * hidden), dtype=torch.float32)
    scale = torch.ones((3,), dtype=torch.float32)
    base = torch.zeros((24,), dtype=torch.float32)
    pre = torch.ones((m, 4), dtype=torch.float32)
    nw = torch.ones((hidden,), dtype=torch.bfloat16)

    mhc._sm12x_prefill_shifted_post_pre(
        x,
        res,
        post,
        comb,
        fn,
        scale,
        base,
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        pre,
        nw,
        1e-6,
    )

    assert seen_chunks == [(0, 3072, 1536 if balanced else 1024)]


def test_legacy_post_collapse_keeps_chunk_1024_even_when_balanced_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """KB VETO compliance: non-fused PostCollapse+DeepGEMM must stay at chunk=1024."""
    mhc, ampere_mhc = _load_mhc_mod(monkeypatch)
    rdma_mod.flush_pending_chunk_combine()

    monkeypatch.setenv("VLLM_DSV41_PREFILL_MHC_BALANCED_CHUNK", "1")
    monkeypatch.setenv("VLLM_DSV41_PREFILL_MHC_PRENORM", "0")
    monkeypatch.setenv("VLLM_DSV41_MHC_POST_V2_PREFETCH", "1")
    monkeypatch.setenv("VLLM_DSV41_FUSE_WAVE_COMBINE_MHC", "0")
    monkeypatch.setenv("VLLM_DSV41_PREFILL_MHC_MXFP8", "0")

    monkeypatch.setattr(ampere_mhc, "_prefill_mhc_prenorm_mode", lambda: "off")
    monkeypatch.setattr(ampere_mhc, "_dbo_enabled", lambda: False)

    seen_chunk_lens: list[int] = []

    def fake_chunk(x_slice: torch.Tensor, *args: Any, **kwargs: Any):
        seen_chunk_lens.append(int(x_slice.shape[0]))
        return None

    monkeypatch.setattr(mhc, "_sm12x_prefill_shifted_post_pre_chunk", fake_chunk)

    m = 3072
    hidden = 512
    mhc._sm12x_prefill_shifted_post_pre(
        torch.zeros((m, hidden), dtype=torch.bfloat16),
        torch.zeros((m, 4, hidden), dtype=torch.bfloat16),
        torch.zeros((m, 4, 1), dtype=torch.float32),
        torch.zeros((m, 4, 4), dtype=torch.float32),
        torch.zeros((24, 4 * hidden), dtype=torch.float32),
        torch.ones((3,), dtype=torch.float32),
        torch.zeros((24,), dtype=torch.float32),
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        torch.ones((m, 4), dtype=torch.float32),
        torch.ones((hidden,), dtype=torch.bfloat16),
        1e-6,
    )

    assert seen_chunk_lens == [1024, 1024, 1024]


def test_split_wave_combine_claim_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rdma_mod.flush_pending_chunk_combine()
    waited: list[str] = []
    monkeypatch.setattr(
        rdma_mod,
        "current_stream",
        lambda: SimpleNamespace(wait_event=lambda ev: waited.append(str(ev))),
    )

    x_orig = torch.randn((32, 512), dtype=torch.bfloat16)
    e1 = torch.randn((32, 512), dtype=torch.bfloat16)

    # 1. Non-mHC flush waits tail event and adds full tensor 0-ULP bit-exact.
    x_fb = x_orig.clone()
    join_fb = rdma_mod._SplitWaveCombineDeferredJoin(("ev_rs1",), x_fb, (e1,))
    rdma_mod.register_pending_chunk_combine(
        rdma_mod.PendingChunkCombine(
            tensor_data_ptr=x_fb.data_ptr(),
            ready_rows=16,
            done_event=join_fb,
            keepalive=(x_fb, e1),
        )
    )
    # Whole-tensor claim must never touch ready_rows > 0 split joins.
    monkeypatch.setenv("VLLM_DSV41_FUSE_WAVE_COMBINE_MHC", "1")
    assert rdma_mod.claim_pending_wave_combine(x_fb) is None
    assert rdma_mod.has_pending_chunk_combine()

    # Flag OFF -> split claim refuses and leaves pending untouched.
    monkeypatch.setenv("VLLM_DSV41_FUSE_WAVE_COMBINE_MHC", "0")
    assert rdma_mod.claim_pending_split_wave_combine(x_fb) is None
    assert rdma_mod.has_pending_chunk_combine()

    rdma_mod.flush_pending_chunk_combine()
    assert waited == ["ev_rs1"]
    expected = (x_orig.float() + e1.float()).to(torch.bfloat16)
    assert torch.equal(x_fb, expected)
    # Idempotent on second wait.
    join_fb.wait()
    assert waited == ["ev_rs1"]
    assert torch.equal(x_fb, expected)

    # 2. Fused split claim returns extras + event-only tail_pending without add_.
    waited.clear()
    x_fused = x_orig.clone()
    join_f = rdma_mod._SplitWaveCombineDeferredJoin(("ev_rs1_tail",), x_fused, (e1,))
    rdma_mod.register_pending_chunk_combine(
        rdma_mod.PendingChunkCombine(
            tensor_data_ptr=x_fused.data_ptr(),
            ready_rows=16,
            done_event=join_f,
            keepalive=(x_fused, e1),
        )
    )
    monkeypatch.setenv("VLLM_DSV41_FUSE_WAVE_COMBINE_MHC", "1")
    # Wrong tensor must not claim or clear pending.
    other = torch.randn((32, 512), dtype=torch.bfloat16)
    assert rdma_mod.claim_pending_split_wave_combine(other) is None
    assert rdma_mod.has_pending_chunk_combine()

    claimed = rdma_mod.claim_pending_split_wave_combine(x_fused)
    assert claimed is not None
    extras, tail_pending, _ka = claimed
    assert not rdma_mod.has_pending_chunk_combine()
    assert extras == (e1,)
    assert tail_pending.ready_rows == 16
    # Head claim has NOT waited the tail event yet and has NOT mutated x_fused.
    assert waited == []
    assert torch.equal(x_fused, x_orig)

    # Waiting tail_pending waits ONLY the tail event (zero add_!).
    rdma_mod.wait_pending_chunk_combine(tail_pending)
    assert waited == ["ev_rs1_tail"]
    assert torch.equal(x_fused, x_orig)
    # Idempotent.
    rdma_mod.wait_pending_chunk_combine(tail_pending)
    assert waited == ["ev_rs1_tail"]


@pytest.mark.parametrize("with_defer_tail", [True, False])
def test_mhc_prefill_claims_split_wave_combine_head_and_tail(
    monkeypatch: pytest.MonkeyPatch,
    with_defer_tail: bool,
) -> None:
    mhc, ampere_mhc = _load_mhc_mod(monkeypatch)
    rdma_mod.flush_pending_chunk_combine()

    monkeypatch.setenv("VLLM_DSV41_FUSE_WAVE_COMBINE_MHC", "1")
    monkeypatch.setenv("VLLM_DSV41_PREFILL_MHC_PRENORM", "1")
    monkeypatch.setenv("VLLM_DSV41_MHC_POST_V2_PREFETCH", "1")
    monkeypatch.setenv("VLLM_DSV41_PREFILL_MHC_MXFP8", "0")
    monkeypatch.setattr(mhc.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        mhc.current_platform, "is_device_capability_family", lambda f: f == 120
    )

    monkeypatch.setattr(ampere_mhc, "_prefill_mhc_prenorm_mode", lambda: "fused")
    monkeypatch.setattr(ampere_mhc, "_dbo_enabled", lambda: False)

    events_log: list[Any] = []
    monkeypatch.setattr(
        rdma_mod,
        "current_stream",
        lambda: SimpleNamespace(
            wait_event=lambda ev: events_log.append(("wait", str(ev)))
        ),
    )

    def fake_fused_range(*args: Any, **kwargs: Any) -> bool:
        events_log.append(
            (
                "mhc",
                kwargs["r_start"],
                kwargs["r_end"],
                len(kwargs.get("x_extras", ())),
            )
        )
        return True

    monkeypatch.setattr(ampere_mhc, "mhc_post_pre_fused_range", fake_fused_range)

    m = 2048
    ready = 1024
    hidden = 512
    x = torch.randn((m, hidden), dtype=torch.bfloat16)
    x_snap = x.clone()
    shared = torch.randn((m, hidden), dtype=torch.bfloat16)
    rdma_mod.register_pending_chunk_combine(
        rdma_mod.PendingChunkCombine(
            tensor_data_ptr=x.data_ptr(),
            ready_rows=ready,
            done_event=rdma_mod._SplitWaveCombineDeferredJoin(
                ("ev_rs1",), x, (shared,)
            ),
            keepalive=(x, shared),
        )
    )

    defer_out: list[Any] | None = [] if with_defer_tail else None
    mhc._sm12x_prefill_shifted_post_pre(
        x,
        torch.zeros((m, 4, hidden), dtype=torch.bfloat16),
        torch.zeros((m, 4, 1), dtype=torch.float32),
        torch.zeros((m, 4, 4), dtype=torch.float32),
        torch.zeros((24, 4 * hidden), dtype=torch.float32),
        torch.ones((3,), dtype=torch.float32),
        torch.zeros((24,), dtype=torch.float32),
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        torch.ones((m, 4), dtype=torch.float32),
        torch.ones((hidden,), dtype=torch.bfloat16),
        1e-6,
        defer_tail_out=defer_out,
    )

    if with_defer_tail:
        assert defer_out is not None and len(defer_out) == 1
        assert defer_out[0][0] == ready
        # Head ran with x_extras=(shared,) BEFORE waiting ev_rs1!
        assert events_log == [("mhc", 0, 1024, 1)]
        defer_out[0][1]()
        assert events_log == [
            ("mhc", 0, 1024, 1),
            ("wait", "ev_rs1"),
            ("mhc", 1024, 2048, 1),
        ]
    else:
        # Even without defer_tail_out, head ran before waiting ev_rs1 and both
        # halves fused x_extras=(shared,) with zero add_!
        assert events_log == [
            ("mhc", 0, 1024, 1),
            ("wait", "ev_rs1"),
            ("mhc", 1024, 2048, 1),
        ]
    # Zero in-place mutation of x (no standalone add_ ran!).
    assert torch.equal(x, x_snap)


@dataclass
class _FakeEvent:
    name: str
    log: list[str]

    def record(self, stream: Any = None) -> None:
        self.log.append(f"rec:{self.name}")

    def wait(self) -> None:
        self.log.append(f"wait:{self.name}")


class _FakeStream:
    def __init__(self, name: str, log: list[str]) -> None:
        self.name = name
        self.log = log

    def wait_event(self, ev: Any) -> None:
        self.log.append(f"{self.name}.wait:{ev.name}")

    @contextlib.contextmanager
    def context(self):
        yield


class _FakeSharedExperts:
    def __init__(self, shared_tensor: torch.Tensor) -> None:
        self._shared = shared_tensor
        self._ready: torch.Tensor | None = None

    def uses_mk_internal_overlap(self, x: Any) -> bool:
        return True

    def supports_split_forward(self, x: Any) -> bool:
        return False

    def supports_phase_split(self) -> bool:
        return False

    def __call__(self, x: Any, order: SharedExpertsOrder) -> None:
        self._ready = self._shared.clone()

    def pop_ready_output(self) -> torch.Tensor | None:
        out = self._ready
        self._ready = None
        return out

    def restore_output(self, t: torch.Tensor) -> None:
        self._ready = t


class _FakeFusedExperts:
    expects_unquantized_inputs = False
    quant_config: FusedMoEQuantConfig = FUSED_MOE_UNQUANTIZED_CONFIG
    a2_scale = None

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        return (
            1,
            int(a1.shape[0]),
            int(a1.shape[1]),
            int(a1.shape[1]),
            int(topk_ids.shape[1]),
        )

    def workspace_dtype(self, out_dtype: torch.dtype) -> torch.dtype:
        return out_dtype

    def supports_chunking(self) -> bool:
        return False

    def workspace_shapes(self, *args: Any, **kwargs: Any):
        m, hidden = int(args[0]), int(args[1])
        return ((m, hidden), (m, hidden), (m, hidden))

    def finalize_weight_and_reduce_impl(self):
        return TopKWeightAndReduceNoOP()

    def apply(self, output: torch.Tensor, hidden_states: torch.Tensor, **kwargs: Any):
        output.copy_(hidden_states * 2.0)


def _make_fake_agrs_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    num_tokens: int,
    hidden: int,
    rs_uses_dma: bool,
):
    log: list[str] = []
    ev_seq = iter(range(100))

    def event_factory():
        return _FakeEvent(f"e{next(ev_seq)}", log)

    class _FakeCommGroup:
        rank_in_group = 0
        world_size = 1

        def all_gatherv(self, tensors: list[torch.Tensor], dim: int, sizes: list[int]):
            return [t.clone() for t in tensors]

        def reduce_scatterv_into_output(
            self,
            src: torch.Tensor,
            dst: torch.Tensor,
            dim: int,
            sizes: list[int],
        ):
            dst.copy_(src)

    comm_group = _FakeCommGroup()

    class _FakePF:
        is_sequence_parallel = False
        _agrs_pipeline_combine_shared = True
        _agrs_pipeline_defer_last_combine = True

        def _will_prequant_humming_mxfp8(self, *args: Any, **kwargs: Any) -> bool:
            return False

        def _prepare_local_inputs(
            self,
            a1: torch.Tensor,
            quant_config: Any,
            *,
            defer_input_quant: bool,
            a1_scale: Any,
        ):
            return SimpleNamespace(a1q=a1, scales=None)

        def _unwrap_gathered_inputs(
            self, gathered: list[torch.Tensor], prep: Any, quant_config: Any
        ):
            return gathered[0], None, gathered[1], gathered[2]

        def _get_agrs_pipeline_events(self, *, event_factory: Any):
            return (
                [event_factory() for _ in range(2)],
                [event_factory() for _ in range(2)],
                [event_factory() for _ in range(2)],
                [event_factory() for _ in range(2)],
            )

    fake_a2a = SimpleNamespace(
        get_comm_group_and_sizes=lambda n, is_sequence_parallel=False: (
            comm_group,
            [n],
        )
    )
    fake_ep_group = SimpleNamespace(
        device_communicator=SimpleNamespace(all2all_manager=fake_a2a)
    )
    monkeypatch.setattr(agrs_mod, "get_ep_group", lambda: fake_ep_group)
    monkeypatch.setattr(
        agrs_mod,
        "_inspect_pcie_dma_policy",
        lambda *a, **k: (False, rs_uses_dma, False, "full", 0, True),
    )
    monkeypatch.setattr(
        agrs_mod, "should_use_agrs_comm_stream", lambda *a, **k: True
    )
    monkeypatch.setattr(agrs_mod, "in_piecewise_cudagraph", lambda: False)
    monkeypatch.setattr(agrs_mod.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        agrs_mod.current_platform,
        "is_device_capability_family",
        lambda fam: fam == 120,
    )

    a1 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16)
    shared = torch.randn((num_tokens, hidden), dtype=torch.bfloat16)
    output = torch.zeros_like(a1)
    topk_weights = torch.ones((num_tokens, 2), dtype=torch.float32)
    topk_ids = torch.zeros((num_tokens, 2), dtype=torch.int32)
    w = torch.empty((1,), dtype=torch.bfloat16)

    return (
        _FakePF(),
        output,
        a1,
        shared,
        w,
        topk_weights,
        topk_ids,
        _FakeStream("comm", log),
        _FakeStream("comp", log),
        event_factory,
        log,
    )


@pytest.mark.parametrize(
    ("mode", "fuse_flag", "expected_join_cls", "expected_ready"),
    [
        ("prefill_split", False, agrs_mod._DeferredSharedAddJoin, 128),
        ("prefill_split", True, rdma_mod._SplitWaveCombineDeferredJoin, 128),
        ("decode_whole", False, agrs_mod._DeferredSharedAddJoin, 0),
        ("decode_whole", True, rdma_mod._WaveCombineDeferredJoin, 0),
        ("nondefer_2chunk", False, None, None),
        ("nondefer_2chunk", True, rdma_mod._WaveCombineDeferredJoin, 0),
        ("single_chunk_sync", False, None, None),
        ("single_chunk_sync", True, rdma_mod._WaveCombineDeferredJoin, 0),
    ],
)
def test_agrs_async_pipeline_shared_mhc_fusion_matrix(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    fuse_flag: bool,
    expected_join_cls: type | None,
    expected_ready: int | None,
) -> None:
    rdma_mod.flush_pending_chunk_combine()
    monkeypatch.setenv("VLLM_DSV41_FUSE_WAVE_COMBINE_MHC", "1")
    monkeypatch.setenv("VLLM_DSV41_FUSE_AGRS_SHARED_MHC", "1" if fuse_flag else "0")

    if mode == "prefill_split":
        num_tokens = 256
        monkeypatch.setenv("VLLM_AGRS_ASYNC_PIPELINE_MIN_SPLIT_TOKENS", "256")
        monkeypatch.setenv("VLLM_DSV41_OVERLAP_QKV_COMBINE", "2")
        monkeypatch.setenv("VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE", "0")
        defer_last = True
        rs_uses_dma = True
    elif mode == "decode_whole":
        num_tokens = 64
        monkeypatch.setenv("VLLM_AGRS_ASYNC_PIPELINE_MIN_SPLIT_TOKENS", "0")
        monkeypatch.setenv("VLLM_DSV41_OVERLAP_QKV_COMBINE", "0")
        monkeypatch.setenv("VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE", "2")
        defer_last = True
        rs_uses_dma = False
    elif mode == "nondefer_2chunk":
        num_tokens = 256
        monkeypatch.setenv("VLLM_AGRS_ASYNC_PIPELINE_MIN_SPLIT_TOKENS", "256")
        monkeypatch.setenv("VLLM_DSV41_OVERLAP_QKV_COMBINE", "0")
        monkeypatch.setenv("VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE", "0")
        defer_last = False
        rs_uses_dma = True
    else:  # single_chunk_sync
        num_tokens = 64
        monkeypatch.setenv("VLLM_AGRS_ASYNC_PIPELINE_MIN_SPLIT_TOKENS", "0")
        monkeypatch.setenv("VLLM_DSV41_OVERLAP_QKV_COMBINE", "0")
        monkeypatch.setenv("VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE", "0")
        defer_last = False
        rs_uses_dma = False

    (
        pf,
        output,
        a1,
        shared,
        w,
        topk_weights,
        topk_ids,
        comm_stream,
        compute_stream,
        event_factory,
        _log,
    ) = _make_fake_agrs_env(
        monkeypatch, num_tokens=num_tokens, hidden=64, rs_uses_dma=rs_uses_dma
    )
    if mode == "single_chunk_sync":
        monkeypatch.setattr(
            agrs_mod, "should_use_agrs_comm_stream", lambda *a, **k: False
        )

    expected_routed = (a1 * 2.0).to(torch.bfloat16)
    expected_sum = (expected_routed.float() + shared.float()).to(torch.bfloat16)

    out = agrs_mod.run_agrs_async_pipeline(
        pf,  # type: ignore[arg-type]
        output=output,
        a1=a1,
        w1=w,
        w2=w,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=8,
        local_num_experts=8,
        expert_map=None,
        fused_experts=_FakeFusedExperts(),  # type: ignore[arg-type]
        shared_experts=_FakeSharedExperts(shared),  # type: ignore[arg-type]
        shared_experts_input=a1,
        defer_last_combine=defer_last,
        comm_stream_override=comm_stream,
        compute_stream_override=compute_stream,
        event_factory=event_factory,
    )
    assert out is output

    pending = getattr(rdma_mod._PENDING_CHUNK_COMBINE, "pending", None)
    if expected_join_cls is None:
        assert pending is None
        assert torch.equal(out, expected_sum)
    else:
        assert pending is not None
        assert isinstance(pending.done_event, expected_join_cls)
        assert pending.ready_rows == expected_ready
        if fuse_flag:
            # Fused path never ran eager output.add_(shared_out) on any row!
            assert torch.equal(out, expected_routed)
        elif mode == "prefill_split":
            # Stock path eagerly added head rows and left tail rows raw.
            assert torch.equal(out[:128], expected_sum[:128])
            assert torch.equal(out[128:], expected_routed[128:])

        # Fallback flush always produces exact full-tensor routed + shared!
        rdma_mod.flush_pending_chunk_combine()
        assert not rdma_mod.has_pending_chunk_combine()
        assert torch.equal(out, expected_sum)


def test_engram_lookup_vocab_start_zero_skips_noop_sub() -> None:
    """Verify the zero-copy vocab_start_idx == 0 sort prep produces identical
    `(indices, dst)` to `indices - 0` without launching a subtraction op."""
    src = (_REPO_ROOT / "vllm/models/deepseek_v41/common/engram.py").read_text()
    assert "if self.vocab_start_idx != 0:" in src
    assert "local.reshape(-1).sort()" in src

    ids = torch.randint(0, 100_000, (64, 8), dtype=torch.int32)
    ref_vals, ref_dst = (ids[:, 0:8] - 0).flatten().sort()
    fast_vals, fast_dst = ids[:, 0:8].reshape(-1).sort()
    assert torch.equal(fast_vals, ref_vals)
    assert torch.equal(fast_dst.int(), ref_dst.int())
