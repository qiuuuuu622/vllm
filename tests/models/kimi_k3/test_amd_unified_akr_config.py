# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for unified Kimi-K3.1 ROCm amd_kernels integration."""

import sys
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch

import vllm.envs as envs
from vllm.config.kernel import AmdKernelsConfig, KernelConfig
from vllm.models.kimi_k3.amd import (
    akr_attnres,
    akr_config,
    akr_draft,
    akr_dsa,
    akr_lmhead,
    akr_moe,
    akr_nonlayer,
    akr_sampling,
    akr_switch,
)
from vllm.v1.attention.backends.registry import AttentionBackendEnum


@pytest.fixture(autouse=True)
def _cpu_only_rocm_import_compat(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow importing `vllm.platforms.rocm` on CPU-only runners where
    `torch.cuda.get_device_properties` fails without a GPU driver."""
    if not torch.cuda.is_available():
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda *a, **kw: SimpleNamespace(gcnArchName=""),
        )


def test_amd_kernels_config_compile_factors_and_routes() -> None:
    cfg_default = AmdKernelsConfig()
    assert cfg_default.enabled is True
    assert cfg_default.disabled_routes == []
    factors = cfg_default.compile_factors()
    assert factors["enabled"] is True
    assert factors["disabled_routes"] == []
    assert "amd_kernels" in factors

    cfg_custom = AmdKernelsConfig(
        enabled=True,
        disabled_routes=["draft", "indexer"],
    )
    custom_factors = cfg_custom.compile_factors()
    assert custom_factors["disabled_routes"] == ["draft", "indexer"]

    kc = KernelConfig(amd_kernels=cfg_custom)
    assert kc.amd_kernels.enabled is True
    assert kc.amd_kernels.disabled_routes == ["draft", "indexer"]


def test_akr_sub_switches_are_registered() -> None:
    """Every per-kernel `VLLM_KIMI_AKR_<NAME>` switch a reader looks up is a
    registered env var, so `getattr(envs, ...)` never misses one."""
    names = {
        f"VLLM_KIMI_AKR_{name}"
        for module in (akr_dsa, akr_nonlayer, akr_switch)
        for name in module.SWITCHES
    } | {
        "VLLM_KIMI_AKR_PREFILL_TABLE_BUCKET",
        "VLLM_KIMI_AKR_INDEXER_SCORE",
        "VLLM_KIMI_AKR_INDEXER_TOPK",
    }
    assert names == set(envs.KIMI_AKR_SUB_SWITCHES)


def test_akr_config_unavailable_without_k31_submodule() -> None:
    with (
        patch("vllm.platforms.current_platform.is_rocm", return_value=True),
        patch("vllm.platforms.rocm.on_gfx950", return_value=True),
        patch("importlib.util.find_spec", return_value=None),
    ):
        assert akr_config._available() is False


def test_akr_lmhead_falls_back_above_max_rows() -> None:
    lm_head = SimpleNamespace(weight=torch.zeros(16, 8, dtype=torch.bfloat16))
    fake_ex = SimpleNamespace(max_rows=256)
    saved = dict(akr_lmhead._state)
    try:
        akr_lmhead._state["target"] = fake_ex
        too_many = torch.zeros(260, 8, dtype=torch.bfloat16)
        assert akr_lmhead.logits("target", lm_head, too_many) is None
        empty = torch.zeros(0, 8, dtype=torch.bfloat16)
        assert akr_lmhead.logits("target", lm_head, empty) is None
    finally:
        akr_lmhead._state.clear()
        akr_lmhead._state.update(saved)


def test_akr_sampling_guards_narrow_k_ladder() -> None:
    narrow_spec = SimpleNamespace(
        _akr_markov=(None, None, None, 16),
        num_speculative_steps=4,
        num_draft_steps=2,
    )
    assert akr_sampling.markov_sequential(narrow_spec, 1, torch.zeros(2, 16)) is False


def test_flydsl_swa_gqa_backend_registered() -> None:
    entry = AttentionBackendEnum.KIMI_K3_FLYDSL_SWA_GQA
    assert entry.get_path() == (
        "vllm.models.kimi_k3.amd.flydsl_swa_gqa_attn.KimiK3FlyDSLSwaGqaBackend"
    )


def test_rocm_cudagraph_warmup_breakpoints_and_stream_hook() -> None:
    from vllm.models.kimi_k3.amd.dsa import KimiK3DSAAttention
    from vllm.models.kimi_k3.amd.linear import KimiMoE
    from vllm.platforms.interface import Platform
    from vllm.platforms.rocm import RocmPlatform
    from vllm.v1.worker.gpu.cudagraph_regimes import (
        CudagraphPreCapturePlanner,
        DispatchBreakpointProvider,
    )

    dummy_moe = SimpleNamespace(_akr_state=None)
    moe_bps = KimiMoE.cudagraph_warmup_breakpoints(dummy_moe)  # type: ignore[arg-type]
    assert 64 in moe_bps
    assert 160 in moe_bps
    assert 192 in moe_bps
    assert KimiMoE.cudagraph_pre_capture_key(dummy_moe) == "kimi_k3_akr_moe"  # type: ignore[arg-type]
    assert issubclass(KimiMoE, DispatchBreakpointProvider)
    assert issubclass(KimiMoE, CudagraphPreCapturePlanner)

    dummy_dsa = SimpleNamespace()
    dsa_bps = KimiK3DSAAttention.cudagraph_warmup_breakpoints(dummy_dsa)  # type: ignore[arg-type]
    assert dsa_bps == (42, 85, 128, 215, 320)
    assert issubclass(KimiK3DSAAttention, DispatchBreakpointProvider)

    assert Platform.prepare_cudagraph_streams(torch.device("cpu"), ()) is None
    assert RocmPlatform.prepare_cudagraph_streams(torch.device("cpu"), ()) is None


def test_rocm_sparse_mla_skips_dcp_overlap_when_dsa_multistream_pending() -> None:
    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
        ROCMAiterMLASparseImpl,
    )
    from vllm.v1.worker.gpu.cudagraph_regimes import CudagraphPreCapturePlanner

    assert issubclass(ROCMAiterMLASparseImpl, CudagraphPreCapturePlanner)
    fake_impl = SimpleNamespace(
        dsa_ms_state=SimpleNamespace(pending=(object(), object(), 16)),
        use_hisparse=False,
        dcp_world_size=8,
        topk_indices_buffer=torch.zeros(32, 16, dtype=torch.int32),
        dcp_scores=torch.zeros(32, 16, dtype=torch.float32),
        _dcp_scores_prefill_state=None,
    )
    fake_md = SimpleNamespace(num_prefills=0)
    assert (
        ROCMAiterMLASparseImpl.can_overlap_dcp_scores(fake_impl, fake_md, 16) is False  # type: ignore[arg-type]
    )


def _make_fake_comm_module(mod_name: str, max_rows: int) -> tuple[ModuleType, type]:
    mod = ModuleType(mod_name)
    mod.MAX_ROWS = max_rows  # type: ignore[attr-defined]

    class _FakeComm:
        pass

    _FakeComm.__module__ = mod_name
    return mod, _FakeComm


@pytest.mark.parametrize("kernel_cap", [256, 320])
def test_akr_lmhead_setup_and_dispatch_syncs_live_cap(
    monkeypatch: pytest.MonkeyPatch, kernel_cap: int
) -> None:
    created_max_rows: list[int] = []
    called_rows: list[int] = []

    class _FakeComm:
        def __init__(self, max_rows: int) -> None:
            self.max_rows = max_rows

        def warmup(self) -> None:
            pass

        def gemm_exchange(self, x, w, idx, counts, buf) -> None:
            assert idx.numel() == x.shape[0] <= self.max_rows
            called_rows.append(x.shape[0])

        def recv(self, rows: int, buf: int) -> torch.Tensor:
            assert 0 <= rows <= self.max_rows
            return torch.zeros(rows, 128, dtype=torch.bfloat16)

    def _make_comm(r, g, d, **kw) -> _FakeComm:
        created_max_rows.append(kw["max_rows"])
        return _FakeComm(kw["max_rows"])

    fake_shape_host = SimpleNamespace(RECV_ROWS=kernel_cap)
    fake_gemm_host = SimpleNamespace(MAX_M=kernel_cap)
    fake_lib = SimpleNamespace(
        available=lambda: True,
        logits_gemm_exchange_shapes=lambda: frozenset({(16, 8, 8)}),
        _shape_host=lambda key: fake_shape_host,
        _gemm_host=lambda key: fake_gemm_host,
        logits_exchange_comm_unsupported_reason=lambda r, g, d, **kw: (
            None
            if 1 <= kw["max_rows"] <= kernel_cap
            else f"logits_exchange_comm: max_rows {kw['max_rows']} "
            f"(the kernel takes 1..{kernel_cap})"
        ),
        logits_exchange_comm=_make_comm,
        logits_gemm_exchange_unsupported_reason=lambda comm, x, w, idx, c, b: (
            None
            if 1 <= idx.numel() <= comm.max_rows
            else f"logits_gemm_exchange: {idx.numel()} rows "
            f"(the communicator takes 1..{comm.max_rows})"
        ),
    )
    fake_tp = SimpleNamespace(rank_in_group=0, world_size=8, cpu_group=None)
    lm_head = SimpleNamespace(
        weight=torch.zeros(16, 8, dtype=torch.bfloat16),
        bias=None,
        org_vocab_size=128,
        num_embeddings=128,
        shard_indices=SimpleNamespace(org_vocab_start_index=0),
    )
    lp = SimpleNamespace(
        scale=1.0, soft_cap=None, logits_as_input=False, head_dtype=None
    )
    vllm_cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=64),
        speculative_config=SimpleNamespace(num_speculative_tokens=4),
    )

    saved = dict(akr_lmhead._state)
    try:
        akr_lmhead._state.clear()
        monkeypatch.setattr(akr_lmhead, "_lib", lambda: fake_lib)
        monkeypatch.setattr(akr_lmhead.akr_nonlayer, "switch", lambda name: True)
        monkeypatch.setattr(akr_lmhead.akr_nonlayer, "tp_group", lambda: fake_tp)
        monkeypatch.setattr(
            akr_lmhead.akr_nonlayer, "blocked", lambda name, reason: reason is not None
        )
        monkeypatch.setattr(torch.accelerator, "synchronize", lambda *a, **kw: None)

        assert akr_lmhead.setup("target", lm_head, lp, vllm_cfg) is True
        assert created_max_rows == [kernel_cap]
        ex = akr_lmhead._state["target"]
        assert ex.max_rows == kernel_cap
        assert ex.arange.numel() == kernel_cap

        called_rows.clear()
        for m in (152, 160, 256, 260, 320, 321):
            x = torch.zeros(m, 8, dtype=torch.bfloat16)
            out = akr_lmhead.logits("target", lm_head, x)
            if m <= kernel_cap:
                assert out is not None and out.shape == (m, 128)
            else:
                assert out is None
        expected_ran = [m for m in (152, 160, 256, 260, 320, 321) if m <= kernel_cap]
        assert called_rows == expected_ran
    finally:
        akr_lmhead._state.clear()
        akr_lmhead._state.update(saved)


class _FakeRoutes:
    """Minimal stand-in for `amd_kernels.routes.Routes` (`hosts` + `host(key)`)."""

    def __init__(self, table: dict[tuple[int, ...], object]) -> None:
        self.hosts = dict(table)

    def host(self, key: tuple[int, ...]) -> object | None:
        return self.hosts.get(key)


@pytest.mark.parametrize("wrapper_api", ["routes", "legacy"])
def test_akr_lmhead_respects_min_of_recv_and_gemm_cap(
    wrapper_api: str,
) -> None:
    key = (20480, 7168, 8)
    sh = SimpleNamespace(RECV_ROWS=320)
    gh = SimpleNamespace(MAX_M=256)
    if wrapper_api == "routes":
        fake_host = SimpleNamespace(
            _ROUTES=_FakeRoutes({key: sh}),
            _GEMM_ROUTES=_FakeRoutes({key: gh}),
        )
        fake_lib: object = SimpleNamespace(host=fake_host)
    else:
        fake_lib = SimpleNamespace(
            _shape_host=lambda k: sh if k == key else None,
            _gemm_host=lambda k: gh if k == key else None,
        )
    assert akr_lmhead._live_max_rows(fake_lib, *key) == 256
    fake_lib_no_hooks = SimpleNamespace()
    assert (
        akr_lmhead._live_max_rows(
            fake_lib_no_hooks,
            *key,
            "logits_exchange_comm: max_rows 320 (the kernel takes 1..256)",
        )
        == 256
    )


@pytest.mark.parametrize("kernel_cap", [256, 320])
def test_akr_draft_ar_norm_and_attnres_row_bounds(
    monkeypatch: pytest.MonkeyPatch, kernel_cap: int
) -> None:
    from vllm.v1.worker.gpu.cudagraph_regimes import DispatchBreakpointProvider

    mod_name = f"_test_fake_attnres_mod_{kernel_cap}"
    mod, fake_comm_cls = _make_fake_comm_module(mod_name, kernel_cap)
    monkeypatch.setitem(sys.modules, mod_name, mod)

    fused_rows: list[int] = []
    stock_ar_rows: list[int] = []

    class _Comm(fake_comm_cls):  # type: ignore[misc,valid-type]
        def allreduce_attnres_rmsnorm(self, *args):
            x, res = args[0], args[1]
            fused_rows.append(x.shape[0])
            return x + 1, res

    comm = _Comm()
    assert akr_attnres.max_rows(comm) == kernel_cap

    def _fake_reason(c, *args):
        m = args[0].shape[0]
        if not 1 <= m <= kernel_cap:
            return (
                f"allreduce_attnres_rmsnorm: {m} rows "
                f"(the kernel takes 1..{kernel_cap})"
            )
        return None

    fake_norm_entry = SimpleNamespace(
        allreduce_attnres_rmsnorm_unsupported_reason=_fake_reason
    )
    monkeypatch.setattr(akr_draft, "_norm_entry", lambda: fake_norm_entry)

    class _StockNorm(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.ones(8, dtype=torch.bfloat16)
            self.variance_epsilon = 1e-6

        def forward(self, x: torch.Tensor, res: torch.Tensor):
            return x, res

    ar_norm = akr_draft.AkrArNorm(_StockNorm(), comm)
    assert isinstance(ar_norm, DispatchBreakpointProvider)
    assert ar_norm.cudagraph_warmup_breakpoints() == (kernel_cap,)

    import vllm.distributed as dist_mod

    def _fake_tp_ar(x: torch.Tensor) -> torch.Tensor:
        stock_ar_rows.append(x.shape[0])
        return x

    monkeypatch.setattr(dist_mod, "tensor_model_parallel_all_reduce", _fake_tp_ar)

    for m in (152, 160, 256, 260, 320, 321):
        x = torch.zeros(m, 8, dtype=torch.bfloat16)
        res = torch.zeros(m, 8, dtype=torch.bfloat16)
        ar_norm(x, res)

    assert fused_rows == [m for m in (152, 160, 256, 260, 320, 321) if m <= kernel_cap]
    assert stock_ar_rows == [
        m for m in (152, 160, 256, 260, 320, 321) if m > kernel_cap
    ]

    # Env override VLLM_KIMI_AKR_DRAFT_AR_MAX_ROWS lets A/B pin 152 or disable (0)
    monkeypatch.setenv("VLLM_KIMI_AKR_DRAFT_AR_MAX_ROWS", "152")
    ar_152 = akr_draft.AkrArNorm(_StockNorm(), comm)
    assert ar_152.cudagraph_warmup_breakpoints() == (152,)
    fused_rows.clear()
    stock_ar_rows.clear()
    for m in (152, 160):
        ar_152(
            torch.zeros(m, 8, dtype=torch.bfloat16),
            torch.zeros(m, 8, dtype=torch.bfloat16),
        )
    assert fused_rows == [152]
    assert stock_ar_rows == [160]

    monkeypatch.setenv("VLLM_KIMI_AKR_DRAFT_AR_MAX_ROWS", "0")
    ar_off = akr_draft.AkrArNorm(_StockNorm(), comm)
    assert ar_off.cudagraph_warmup_breakpoints() == ()
    fused_rows.clear()
    stock_ar_rows.clear()
    ar_off(
        torch.zeros(16, 8, dtype=torch.bfloat16),
        torch.zeros(16, 8, dtype=torch.bfloat16),
    )
    assert fused_rows == []
    assert stock_ar_rows == [16]


@pytest.mark.parametrize("wrapper_api", ["routes", "legacy"])
@pytest.mark.parametrize("kernel_cap", [256, 320])
def test_akr_draft_ctx_and_mlp_sync_live_kernel_cap(
    monkeypatch: pytest.MonkeyPatch, wrapper_api: str, kernel_cap: int
) -> None:
    from vllm.v1.worker.gpu.cudagraph_regimes import DispatchBreakpointProvider

    ctx_host = SimpleNamespace(
        MAX_ROWS=kernel_cap, TIERS=((kernel_cap, (16, 4, 16, 4, 2, 2)),)
    )
    mlp_host = SimpleNamespace(MAX_ROWS=kernel_cap)
    if wrapper_api == "routes":
        fake_lg: object = SimpleNamespace(
            _ROUTES=_FakeRoutes({(896, 35840, 8): ctx_host})
        )
        fake_dense_host: object = SimpleNamespace(
            _ROUTES=_FakeRoutes({(7168, 1792): mlp_host})
        )
    else:
        fake_lg = SimpleNamespace(_shape_host=lambda key: ctx_host)
        fake_dense_host = SimpleNamespace(_shape_host=lambda key: mlp_host)
    monkeypatch.setattr(
        akr_draft, "_gemm", lambda: SimpleNamespace(linear_gather=fake_lg)
    )
    assert akr_draft._ctx_max_rows(896, 35840, 8) == kernel_cap

    monkeypatch.setattr(
        akr_draft, "_dense", lambda: SimpleNamespace(host=fake_dense_host)
    )
    assert akr_draft._mlp_max_rows(7168, 1792) == kernel_cap

    # Unknown wrapper structure must fail safe to 256 (never over-allocate 320)
    monkeypatch.setattr(
        akr_draft, "_gemm", lambda: SimpleNamespace(linear_gather=SimpleNamespace())
    )
    monkeypatch.setattr(
        akr_draft, "_dense", lambda: SimpleNamespace(host=SimpleNamespace())
    )
    assert akr_draft._ctx_max_rows(896, 35840, 8) == 256
    assert akr_draft._mlp_max_rows(7168, 1792) == 256

    stock_mlp = SimpleNamespace(
        down_proj=SimpleNamespace(reduce_results=True, tp_size=8)
    )
    wrapped = akr_draft.AkrDenseMlp(stock_mlp, key=0, max_rows=kernel_cap)
    assert isinstance(wrapped, DispatchBreakpointProvider)
    assert wrapped.cudagraph_warmup_breakpoints() == (kernel_cap,)


@pytest.mark.parametrize("wrapper_api", ["routes", "legacy"])
@pytest.mark.parametrize("kernel_cap", [256, 320])
def test_akr_dsa_caps_and_sparse_fallback(
    monkeypatch: pytest.MonkeyPatch, wrapper_api: str, kernel_cap: int
) -> None:
    assert akr_dsa.Q_BUFFER_ROWS == 320
    assert akr_dsa.MAX_ROWS_SPARSE == 320

    # _decode_shape unlocks up to 320 for C=64, k=4 (q=5) and caps larger batches at 320
    fake_cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=64),
        speculative_config=SimpleNamespace(num_speculative_tokens=4),
    )
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: fake_cfg)
    monkeypatch.setattr("vllm.v1.attention.backend.max_decode_query_len", lambda cfg: 5)
    assert akr_dsa._decode_shape() == (320, 5)
    fake_cfg.scheduler_config.max_num_seqs = 96
    assert akr_dsa._decode_shape() == (320, 5)

    # _combine_max_tokens + _create_comms clamps to unpatched 256 instead of disabling
    combine_seen: list[int] = []

    def _make_combine_comm(r, g, d, **kw) -> SimpleNamespace:
        combine_seen.append(kw["max_tokens"])
        return SimpleNamespace(max_tokens=kw["max_tokens"])

    combine_pkg = SimpleNamespace(host=SimpleNamespace(MAX_TOKENS=kernel_cap))
    if wrapper_api == "routes":
        combine_mod: object = SimpleNamespace(
            _COMM_ROUTES=_FakeRoutes({(96, 128, 512, 8): combine_pkg})
        )
    else:
        combine_mod = SimpleNamespace(_shape_host=lambda key: combine_pkg)
    fake_mla = SimpleNamespace(
        combine=combine_mod,
        lse_combine_comm_unsupported_reason=lambda r, g, d, **kw: (
            None
            if kw["max_tokens"] <= kernel_cap
            else f"lse_combine_comm: max_tokens {kw['max_tokens']} "
            f"(the kernel takes 1..{kernel_cap})"
        ),
        lse_combine_comm=_make_combine_comm,
    )
    fake_attn = SimpleNamespace(num_local_heads=12, v_head_dim=128, kv_lora_rank=512)
    saved_combine = akr_dsa._comms.combine
    saved_qgather = akr_dsa._comms.qgather
    saved_qbuf = akr_dsa._q_buffer
    try:
        akr_dsa._comms.combine = None
        monkeypatch.setitem(
            sys.modules, "amd_kernels.attention.mla_decode_common", fake_mla
        )
        fake_attn_pkg = ModuleType("amd_kernels.attention")
        fake_attn_pkg.mla_decode_common = fake_mla  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "amd_kernels.attention", fake_attn_pkg)
        akr_dsa._create_comms(
            {"GATHER_MERGE": False, "QGATHER": False, "COMBINE": True},
            0,
            None,
            torch.device("cpu"),
            fake_attn,
            8,
        )
        assert combine_seen == [kernel_cap]
        assert akr_dsa._comms.combine is not None

        # ensure_q_buffer syncs to live qgather comm MAX_ROWS
        qg_mod_name = f"_test_fake_qgather_comm_{kernel_cap}"
        qg_mod, qg_cls = _make_fake_comm_module(qg_mod_name, kernel_cap)
        monkeypatch.setitem(sys.modules, qg_mod_name, qg_mod)
        akr_dsa._comms.qgather = qg_cls()
        akr_dsa._q_buffer = None
        monkeypatch.setattr(
            akr_dsa,
            "_dims",
            lambda w: {"heads": 4, "kv_lora": 8, "rope": 4},
        )
        dummy_w = SimpleNamespace(
            fused_qkv_a_proj=SimpleNamespace(weight=torch.zeros(1, device="cpu"))
        )
        qbuf = akr_dsa.ensure_q_buffer(dummy_w)
        assert qbuf.shape == (kernel_cap, 4, 12)

        # sparse_mla_decode tests M=152, 160, 256, 260, 320, 321 cleanly
        sparse_ran: list[int] = []
        fake_mla.fp8_sparse_mla_decode_unsupported_reason = lambda q, *a: (
            None
            if q.shape[0] <= kernel_cap
            else f"fp8_sparse_mla_decode: {q.shape[0]} rows "
            f"(the kernel takes 0..{kernel_cap})"
        )

        def _fake_sparse_mla(q, *a):
            sparse_ran.append(q.shape[0])
            return q, None

        fake_mla.fp8_sparse_mla_decode = _fake_sparse_mla
        monkeypatch.setattr(akr_dsa, "on", lambda name: True)
        monkeypatch.setattr(akr_dsa, "_flydsl_sparse_wins", lambda q: False)
        for m in (152, 160, 256, 260, 320, 321):
            q = torch.zeros(m, 4, 12, dtype=torch.bfloat16)
            res = akr_dsa.sparse_mla_decode(q, None, None, None, 1.0, torch.bfloat16)
            if m <= kernel_cap:
                assert res is not None
            else:
                assert res is None
        assert sparse_ran == [
            m for m in (152, 160, 256, 260, 320, 321) if m <= kernel_cap
        ]
    finally:
        akr_dsa._comms.combine = saved_combine
        akr_dsa._comms.qgather = saved_qgather
        akr_dsa._q_buffer = saved_qbuf


@pytest.mark.parametrize("wrapper_api", ["routes", "legacy"])
@pytest.mark.parametrize("kernel_cap", [256, 320])
def test_akr_dsa_score_topk_preallocate_clamps_to_live_cap(
    monkeypatch: pytest.MonkeyPatch, wrapper_api: str, kernel_cap: int
) -> None:
    seen_rows: list[int | None] = []
    paged_pkg = SimpleNamespace(geometry=SimpleNamespace(MAX_ROWS=kernel_cap))
    if wrapper_api == "routes":
        fake_paged: object = SimpleNamespace(
            _ROUTES=_FakeRoutes({(32, 128, 2048, 64): paged_pkg})
        )
    else:
        fake_paged = SimpleNamespace(
            _scratch_host=lambda cache, out_indices, need=False: paged_pkg
        )
    fake_ix = SimpleNamespace(
        paged=fake_paged,
        paged_score_topk_preallocate=lambda dev, streams, **kw: seen_rows.append(
            kw.get("rows")
        ),
    )
    monkeypatch.setitem(
        sys.modules, "amd_kernels.indexer.mxfp4_indexer_common", fake_ix
    )
    monkeypatch.setitem(
        sys.modules, "amd_kernels.indexer.mxfp4_indexer_common.paged", fake_paged
    )
    monkeypatch.setattr(akr_dsa, "_decode_shape", lambda: (320, 5))
    monkeypatch.setattr(akr_dsa, "_decode_reason", lambda *a: None)
    monkeypatch.setattr("vllm.utils.torch_utils.aux_stream", lambda: object())

    w = SimpleNamespace(ms_comm=object())
    akr_dsa.preallocate_score_topk_scratch(
        w,
        torch.device("cpu"),
        torch.zeros(1, 64, 68, dtype=torch.uint8),
        torch.zeros(1, 2048, dtype=torch.int32),
    )
    assert seen_rows == [kernel_cap]


@pytest.mark.parametrize("wrapper_api", ["routes", "routes_pkg", "legacy"])
@pytest.mark.parametrize("kernel_cap", [192, 320])
def test_akr_moe_router_live_cap_introspection(
    monkeypatch: pytest.MonkeyPatch, wrapper_api: str, kernel_cap: int
) -> None:
    # Keep akr_moe full-chain cap fixed at 192 (BM=16 loses to AITER BM=32 above 192).
    assert akr_moe.MAX_M == 192
    assert akr_moe.ROUTER_MAX_M == 320

    key = (896, 7168, 16)
    host_mod = SimpleNamespace(MAX_M=kernel_cap)
    if wrapper_api == "routes":
        router_mod: object = SimpleNamespace(_ROUTES=_FakeRoutes({key: host_mod}))
    elif wrapper_api == "routes_pkg":
        router_mod = SimpleNamespace(
            _ROUTES=_FakeRoutes({key: SimpleNamespace(host=host_mod)})
        )
    else:
        router_mod = SimpleNamespace(
            _shape_host=lambda k: host_mod if k == key else None
        )

    fake_lib = SimpleNamespace(router=router_mod)
    monkeypatch.setattr(akr_moe, "_moe", lambda: fake_lib)
    monkeypatch.delenv("VLLM_KIMI_AKR_ROUTER_MAX_M", raising=False)

    assert akr_moe._router_max_rows() == kernel_cap
    assert akr_moe.router_max_rows() == kernel_cap

    # Env override: 0 disables, smaller value caps, larger value clamps to live cap.
    monkeypatch.setenv("VLLM_KIMI_AKR_ROUTER_MAX_M", "0")
    assert akr_moe.router_max_rows() == 0
    monkeypatch.setenv("VLLM_KIMI_AKR_ROUTER_MAX_M", "192")
    assert akr_moe.router_max_rows() == 192
    monkeypatch.setenv("VLLM_KIMI_AKR_ROUTER_MAX_M", "512")
    assert akr_moe.router_max_rows() == kernel_cap

    # Unknown wrapper structure or ImportError must fail safe to 192 (never 320).
    monkeypatch.delenv("VLLM_KIMI_AKR_ROUTER_MAX_M", raising=False)
    monkeypatch.setattr(akr_moe, "_moe", lambda: SimpleNamespace())
    assert akr_moe._router_max_rows() == 192
    assert (
        akr_moe._router_max_rows(
            reason="router_sigmoid_bias_topk: 320 rows (the kernel takes 1..192)"
        )
        == 192
    )
    assert (
        akr_moe._router_max_rows(
            reason="router_sigmoid_bias_topk: 321 rows (the kernel takes 1..320)"
        )
        == 320
    )

    def _raise_import_error() -> object:
        raise ImportError("no amd_kernels")

    monkeypatch.setattr(akr_moe, "_moe", _raise_import_error)
    assert akr_moe._router_max_rows() == 192


def _make_fake_stock_router_moe(
    *,
    num_experts: int = 896,
    hidden_size: int = 7168,
    topk: int = 16,
    routed_scaling_factor: float = 1.0,
) -> tuple[SimpleNamespace, Any]:
    from vllm.models.kimi_k3.amd.latent_moe_runner import ROCmLatentMoERunner

    runner = object.__new__(ROCmLatentMoERunner)
    runner.routed_output_transform = SimpleNamespace(up_proj=None, norm=None)  # type: ignore[assignment]
    runner._tail_shardable = False
    runner._up_proj_preshard = False
    runner._akr_tail = None
    runner.gate = None
    runner.routing_front = None
    runner.moe_config = SimpleNamespace(  # type: ignore[assignment]
        is_lora_enabled=False,
        is_sequence_parallel=False,
        ep_size=1,
        dp_size=1,
        pcp_size=1,
        experts_per_token=topk,
    )
    runner.routed_experts = SimpleNamespace(  # type: ignore[assignment]
        quant_method=SimpleNamespace(is_monolithic=False, topk_indices_dtype=None),
        w13_weight=torch.zeros(4, 4, dtype=torch.uint8),
        w13_weight_scale=torch.zeros(4, 1, dtype=torch.uint8),
        w2_weight=torch.zeros(4, 4, dtype=torch.uint8),
        w2_weight_scale=torch.zeros(4, 1, dtype=torch.uint8),
    )
    runner.routed_input_transform = SimpleNamespace(  # type: ignore[assignment]
        weight=torch.zeros(16, hidden_size, dtype=torch.bfloat16)
    )
    runner.router = SimpleNamespace(  # type: ignore[assignment]
        eplb_state=None,
        capture_fn=None,
        _routing_replay_out=None,
        num_fused_shared_experts=0,
        scoring_func="sigmoid",
        renormalize=True,
        num_expert_group=1,
        topk_group=1,
        masks_padding=False,
    )
    moe = SimpleNamespace(
        experts=runner,
        gate=SimpleNamespace(
            weight=torch.zeros(num_experts, hidden_size, dtype=torch.bfloat16),
            bias=None,
            e_score_correction_bias=torch.zeros(num_experts, dtype=torch.float32),
        ),
        routed_scaling_factor=routed_scaling_factor,
        moe_hidden_size=16,
        _akr_state=None,
        _akr_stock_router=False,
    )
    return moe, runner


def _make_fake_router_moe_lib(
    kernel_cap: int,
    calls: list[tuple[int, float, object]],
    *,
    key: tuple[int, int, int] = (896, 7168, 16),
    wrapper_api: str = "routes",
) -> SimpleNamespace:
    host_mod = SimpleNamespace(MAX_M=kernel_cap)
    router_mod: object = (
        SimpleNamespace(_ROUTES=_FakeRoutes({key: host_mod}))
        if wrapper_api == "routes"
        else SimpleNamespace(_shape_host=lambda k: host_mod if k == key else None)
    )

    def _unsupported_reason(
        x: torch.Tensor,
        w: torch.Tensor,
        bias: torch.Tensor,
        scale: float = 1.0,
        out: object = None,
        *,
        topk: int = 16,
        shuffled: bool = False,
        aux: object = None,
    ) -> str | None:
        m = x.shape[0]
        if not 1 <= m <= kernel_cap:
            return (
                f"router_sigmoid_bias_topk: {m} rows (the kernel takes 1..{kernel_cap})"
            )
        return None

    def _router_call(
        x: torch.Tensor,
        w: torch.Tensor,
        bias: torch.Tensor,
        scale: float = 1.0,
        out: object = None,
        *,
        topk: int = 16,
        shuffled: bool = False,
        aux: object = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = x.shape[0]
        assert 1 <= m <= kernel_cap
        calls.append((m, scale, aux))
        return (
            torch.full((m, topk), scale / topk, dtype=torch.float32),
            torch.arange(m * topk, dtype=torch.int32).view(m, topk) % w.shape[0],
        )

    return SimpleNamespace(
        router=router_mod,
        router_sigmoid_bias_topk_weight_reason=lambda w, bias=None, *, topk=16: None,
        router_sigmoid_bias_topk_unsupported_reason=_unsupported_reason,
        router_sigmoid_bias_topk=_router_call,
        moe_weights_unsupported_reason=lambda *a: None,
        moe_weights=lambda *a: SimpleNamespace(w13=torch.zeros(1, dtype=torch.uint8)),
    )


@pytest.mark.parametrize("kernel_cap", [192, 320])
@pytest.mark.parametrize("experts_on", [True, False])
def test_akr_moe_stock_router_prepare_and_route_dispatch(
    monkeypatch: pytest.MonkeyPatch, kernel_cap: int, experts_on: bool
) -> None:
    calls: list[tuple[int, float, object]] = []
    # Use small hidden dim to keep CPU test memory tiny.
    key = (16, 32, 4)
    fake_lib = _make_fake_router_moe_lib(kernel_cap, calls, key=key)
    fake_gemm = SimpleNamespace(
        bf16_latent_down_mxfp4_quant_weight_reason=lambda *a: None
    )
    moe, runner = _make_fake_stock_router_moe(
        num_experts=16, hidden_size=32, topk=4, routed_scaling_factor=1.0
    )

    monkeypatch.delenv("VLLM_KIMI_AKR_ROUTER_MAX_M", raising=False)
    monkeypatch.setattr(akr_moe, "_moe", lambda: fake_lib)
    monkeypatch.setattr(akr_moe, "_gemm", lambda: fake_gemm)
    monkeypatch.setattr(
        akr_moe,
        "_chain_reason",
        lambda m, weights, r_ok, d_ok: (None, r_ok, d_ok),
    )
    monkeypatch.setattr(
        akr_moe.akr_switch,
        "on",
        lambda name: experts_on if name == "EXPERTS" else name == "ROUTER",
    )
    monkeypatch.setattr(akr_moe.akr_switch, "shared_mode", lambda: "experts")
    monkeypatch.setattr(akr_moe.envs, "VLLM_BATCH_INVARIANT", False)

    prepared_chain = akr_moe.prepare(moe)
    assert prepared_chain is experts_on
    assert moe._akr_stock_router is True
    assert runner.routing_front == runner._consume_given_routing  # type: ignore[attr-defined]

    test_ms = (160, 192, 193, 240, 256, 320, 321)
    for m in test_ms:
        x = torch.zeros(m, 32, dtype=torch.bfloat16)
        res = akr_moe.route_stock_experts(moe, x)
        if m <= kernel_cap:
            assert res is not None
            w_out, ids_out = res
            assert w_out.shape == (m, 4) and w_out.dtype == torch.float32
            assert ids_out.shape == (m, 4) and ids_out.dtype == torch.int32
        else:
            assert res is None

    assert calls == [(m, 1.0, None) for m in test_ms if m <= kernel_cap]

    # Disabling ROUTER switch falls back cleanly without invoking fused router.
    calls.clear()
    monkeypatch.setattr(akr_moe.akr_switch, "on", lambda name: False)
    assert (
        akr_moe.route_stock_experts(moe, torch.zeros(240, 32, dtype=torch.bfloat16))
        is None
    )
    assert calls == []

    # Dynamic capture_fn / eplb_state hook forces fallback to stock select_experts.
    monkeypatch.setattr(akr_moe.akr_switch, "on", lambda name: name == "ROUTER")
    runner.router.capture_fn = lambda ids: None  # type: ignore[attr-defined]
    assert (
        akr_moe.route_stock_experts(moe, torch.zeros(128, 32, dtype=torch.bfloat16))
        is None
    )
    assert calls == []


@pytest.mark.parametrize("kernel_cap", [192, 320])
def test_kimi_moe_merged_front_and_standalone_stock_router_dispatch(
    monkeypatch: pytest.MonkeyPatch, kernel_cap: int
) -> None:
    from vllm.models.kimi_k3.amd.linear import KimiMoE

    router_calls: list[tuple[int, float, object]] = []
    gate_calls: list[int] = []
    merged_calls: list[int] = []
    received_routing: list[tuple[int, bool]] = []

    key = (16, 32, 4)
    fake_lib = _make_fake_router_moe_lib(kernel_cap, router_calls, key=key)
    moe, runner = _make_fake_stock_router_moe(num_experts=16, hidden_size=32, topk=4)
    moe._akr_stock_router = True
    runner.routing_front = runner._consume_given_routing  # type: ignore[attr-defined]

    def _fake_gate(x: torch.Tensor) -> tuple[torch.Tensor, None]:
        gate_calls.append(x.shape[0])
        return torch.zeros(x.shape[0], 16, dtype=torch.float32), None

    class _CallableGate:
        def __init__(self, w: torch.Tensor, bias_vec: torch.Tensor) -> None:
            self.weight = w
            self.bias = None
            self.e_score_correction_bias = bias_vec

        def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            return _fake_gate(x)

    moe.gate = _CallableGate(moe.gate.weight, moe.gate.e_score_correction_bias)
    moe.shared_experts = SimpleNamespace(
        gate_up_proj=SimpleNamespace(weight=torch.zeros(16, 32, dtype=torch.bfloat16)),
        act_fn=SimpleNamespace(beta=4.0, linear_beta=25.0),
    )
    moe.merged_front_weight = torch.zeros(48, 32, dtype=torch.bfloat16)

    runner.should_defer_routed_input_projection = lambda x: False  # type: ignore[method-assign]
    runner.apply_routed_input_transform = lambda x: (  # type: ignore[method-assign]
        torch.zeros(x.shape[0], 16, dtype=torch.bfloat16),
        x,
    )

    def _fake_forward_impl(
        routed_input: torch.Tensor,
        router_logits: torch.Tensor,
        shared_input: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        routed = (
            runner.routing_front(runner, routed_input, router_logits, None)  # type: ignore[misc]
            if runner.routing_front is not None
            else None
        )
        received_routing.append((routed_input.shape[0], routed is not None))
        return (
            torch.zeros(routed_input.shape[0], 32, dtype=torch.bfloat16),
            torch.zeros(routed_input.shape[0], 16, dtype=torch.bfloat16),
        )

    runner._forward_impl = _fake_forward_impl  # type: ignore[method-assign]

    fake_epilogue_mod = ModuleType("aiter.ops.triton.moe.moe_situ_epilogue")

    def _fake_epilogue(
        gemm_out: torch.Tensor, **kw: object
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m = gemm_out.shape[0]
        return (
            torch.zeros(m, 8, dtype=torch.bfloat16),
            torch.zeros(m, 16, dtype=torch.float32),
            torch.zeros(m, 16, dtype=torch.bfloat16),
        )

    fake_epilogue_mod.moe_situ_epilogue = _fake_epilogue  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "aiter.ops.triton.moe.moe_situ_epilogue", fake_epilogue_mod
    )

    def _fake_merged_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        merged_calls.append(x.shape[0])
        return torch.zeros(x.shape[0], 48, dtype=torch.float32)

    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.linear.merged_front_fp32_gemm",
        _fake_merged_gemm,
    )
    monkeypatch.delenv("VLLM_KIMI_AKR_ROUTER_MAX_M", raising=False)
    monkeypatch.setattr(akr_moe, "_moe", lambda: fake_lib)
    monkeypatch.setattr(akr_moe.akr_switch, "on", lambda name: name == "ROUTER")
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.linear.envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM", False
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.linear.envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD",
        256,
    )

    # 1. M=240 (193..256): unfused branch -> fused router on 320, stock gate on 192.
    KimiMoE._merged_front_core(moe, torch.zeros(240, 32, dtype=torch.bfloat16))  # type: ignore[arg-type]
    if kernel_cap == 320:
        assert router_calls == [(240, 1.0, None)]
        assert gate_calls == []
        assert merged_calls == []
        assert received_routing == [(240, True)]
    else:
        assert router_calls == []
        assert gate_calls == [240]
        assert merged_calls == []
        assert received_routing == [(240, False)]

    # 2. M=320 with default threshold=256: preserves merged_front (no dup GEMM).
    router_calls.clear()
    gate_calls.clear()
    merged_calls.clear()
    received_routing.clear()
    KimiMoE._merged_front_core(moe, torch.zeros(320, 32, dtype=torch.bfloat16))  # type: ignore[arg-type]
    assert router_calls == []
    assert gate_calls == []
    assert merged_calls == [320]
    assert received_routing == [(320, False)]

    # 3. M=320 with threshold=320: unfused branch -> fused router on 320, gate on 192.
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.linear.envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD",
        320,
    )
    router_calls.clear()
    gate_calls.clear()
    merged_calls.clear()
    received_routing.clear()
    KimiMoE._merged_front_core(moe, torch.zeros(320, 32, dtype=torch.bfloat16))  # type: ignore[arg-type]
    if kernel_cap == 320:
        assert router_calls == [(320, 1.0, None)]
        assert gate_calls == []
        assert received_routing == [(320, True)]
    else:
        assert router_calls == []
        assert gate_calls == [320]
        assert received_routing == [(320, False)]

    # 4. Standalone KimiMoE.forward (merged_front_weight=None): M=320 vs M=321.
    moe.merged_front_weight = None
    runner_calls: list[tuple[int, bool]] = []

    def _fake_runner_call(
        *, hidden_states: torch.Tensor, router_logits: torch.Tensor
    ) -> torch.Tensor:
        routed = runner.routing_front(runner, hidden_states, router_logits, None)  # type: ignore[misc]
        runner_calls.append((hidden_states.shape[0], routed is not None))
        return torch.zeros_like(hidden_states)

    monkeypatch.setattr(
        type(runner), "__call__", lambda self, **kw: _fake_runner_call(**kw)
    )
    router_calls.clear()
    gate_calls.clear()
    for m in (320, 321):
        out = KimiMoE.forward(moe, torch.zeros(m, 32, dtype=torch.bfloat16))  # type: ignore[arg-type]
        assert out.shape == (m, 32)
    if kernel_cap == 320:
        assert router_calls == [(320, 1.0, None)]
        assert gate_calls == [321]
        assert runner_calls == [(320, True), (321, False)]
    else:
        assert router_calls == []
        assert gate_calls == [320, 321]
        assert runner_calls == [(320, False), (321, False)]


@pytest.mark.parametrize("kernel_cap", [192, 320])
def test_akr_moe_stock_router_prewarm_and_cudagraph_breakpoints(
    monkeypatch: pytest.MonkeyPatch, kernel_cap: int
) -> None:
    from vllm.models.kimi_k3.amd.linear import KimiMoE

    router_calls: list[tuple[int, float, object]] = []
    key = (16, 32, 4)
    fake_lib = _make_fake_router_moe_lib(kernel_cap, router_calls, key=key)
    moe, _ = _make_fake_stock_router_moe(num_experts=16, hidden_size=32, topk=4)
    moe._akr_stock_router = True
    # Simulate _akr_state active (M<=192 in akr_moe chain, M>192 in stock router).
    moe._akr_state = SimpleNamespace(hidden=32, topk=4)

    saved_warmed = set(akr_moe._WARMED_STOCK_ROUTER)
    try:
        akr_moe._WARMED_STOCK_ROUTER.clear()
        monkeypatch.delenv("VLLM_KIMI_AKR_ROUTER_MAX_M", raising=False)
        monkeypatch.delenv("VLLM_KIMI_AKR_MOE_MAX_M", raising=False)
        monkeypatch.setattr(akr_moe, "_moe", lambda: fake_lib)
        monkeypatch.setattr(akr_moe.akr_switch, "on", lambda name: name == "ROUTER")
        monkeypatch.setattr(akr_moe, "_prewarm_one", lambda m, n, dev: None)
        monkeypatch.setattr(
            akr_moe, "current_stream", lambda: SimpleNamespace(cuda_stream=42)
        )
        cpu_dev = torch.device("cpu")
        monkeypatch.setattr("torch.accelerator.current_device_index", lambda: 0)
        monkeypatch.setattr("torch.device", lambda *a, **kw: cpu_dev)
        fake_cfg = SimpleNamespace(
            compilation_config=SimpleNamespace(
                cudagraph_capture_sizes=[64, 192, 200, 240, 256, 320]
            )
        )
        monkeypatch.setattr(
            "vllm.config.get_current_vllm_config_or_none", lambda: fake_cfg
        )

        # Breakpoints expose 320 on patched images and stay at 192/256 on unpatched.
        bps = KimiMoE.cudagraph_warmup_breakpoints(moe)  # type: ignore[arg-type]
        assert 192 in bps
        assert (320 in bps) is (kernel_cap == 320)

        # prewarm_capture_stream warms only (max_rows(), kernel_cap] with aux=None.
        akr_moe.prewarm_capture_stream(moe)
        if kernel_cap == 320:
            assert [m for m, _, aux in router_calls if aux is None] == [
                200,
                240,
                256,
                320,
            ]
        else:
            assert router_calls == []

        # Second prewarm_for_tokens for same mt (232 -> mt=15, same as 240) is a no-op.
        before = len(router_calls)
        akr_moe.prewarm_for_tokens(moe, 232)
        assert len(router_calls) == before

        # New unseen mt (224 -> mt=14) warms eagerly before capture when patched.
        akr_moe.prewarm_for_tokens(moe, 224)
        if kernel_cap == 320:
            assert len(router_calls) == before + 1
            assert router_calls[-1] == (224, 1.0, None)
        else:
            assert len(router_calls) == before

        # When _akr_state is None (e.g. EXPERTS=0), stock router warms (0, kernel_cap].
        moe._akr_state = None
        router_calls.clear()
        akr_moe._WARMED_STOCK_ROUTER.clear()
        akr_moe.prewarm_capture_stream(moe)
        expected_no_chain = [
            m for m in (64, 192, 200, 240, 256, 320) if m <= kernel_cap
        ]
        assert [m for m, _, aux in router_calls if aux is None] == expected_no_chain
    finally:
        akr_moe._WARMED_STOCK_ROUTER.clear()
        akr_moe._WARMED_STOCK_ROUTER.update(saved_warmed)
