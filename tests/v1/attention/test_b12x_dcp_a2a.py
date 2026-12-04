# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import vllm.v1.attention.ops.b12x_dcp_a2a as b12x_mod
import vllm.v1.attention.ops.dcp as dcp_mod
from vllm.distributed.device_communicators.pcie_ipc_envelope import StrategyCurve
from vllm.v1.attention.ops.b12x_dcp_a2a import (
    MAX_B12X_PCIE_DCP_A2A_TOKENS,
    clear_b12x_pcie_dcp_a2a_cache,
    get_b12x_pcie_dcp_a2a,
)
from vllm.v1.attention.ops.dcp_comm_calibration import calibrate_dcp_combine_policy


class _FakePlan:
    def __init__(self, query: dict, runtime: object) -> None:
        self.query = query
        self.runtime = runtime
        self.requests: list[tuple[str, object]] = []

    def request(self, *, name: str, prepare_call):
        req = SimpleNamespace(name=name, plan=self, prepare_call=prepare_call)
        self.requests.append((name, prepare_call))
        return req


class _FakeB12xFixture:
    def __init__(self, *, supported: bool = True, world_size: int = 8) -> None:
        self.supported = supported
        self.world_size = world_size
        self.from_exchange_calls: list[dict] = []
        self.queries: list[dict] = []
        self.prepare_invocations: list[tuple[str, dict]] = []
        self.sessions: list[MagicMock] = []
        self.runtimes: list[MagicMock] = []

        self.pcie = SimpleNamespace(
            is_supported=MagicMock(side_effect=lambda dev: self.supported),
            DcpAllToAll=SimpleNamespace(
                from_exchange_group=MagicMock(side_effect=self._make_runtime)
            ),
            query_from_runtime=MagicMock(side_effect=self._query_from_runtime),
            plan=MagicMock(
                side_effect=lambda query, *, runtime: _FakePlan(query, runtime)
            ),
        )

    def _make_runtime(self, **kwargs):
        self.from_exchange_calls.append(kwargs)
        rt = MagicMock(name=f"DcpAllToAllRuntime[{len(self.runtimes)}]")
        rt.lse_reduce_scatter.side_effect = (
            lambda partial_output, partial_lse, out=None, **kw: (
                torch.empty(
                    (
                        partial_output.shape[0],
                        kwargs["total_heads"] // self.world_size,
                        kwargs["head_dim"],
                    ),
                    dtype=partial_output.dtype,
                    device=partial_output.device,
                )
                if out is None
                else out
            )
        )
        rt.all_gather_heads.side_effect = lambda local_input, out=None, **kw: (
            torch.empty(
                (
                    local_input.shape[0],
                    kwargs["total_heads"],
                    kwargs["query_head_dim"],
                ),
                dtype=local_input.dtype,
                device=local_input.device,
            )
            if out is None
            else out
        )
        self.runtimes.append(rt)
        return rt

    def _query_from_runtime(self, runtime, *, surface: str, call: dict):
        entry = {"runtime": runtime, "surface": surface, "call": dict(call)}
        self.queries.append(entry)
        return entry

    def prepare_call(self, state, **call):
        self.prepare_invocations.append((state.surface, dict(call)))
        return SimpleNamespace(run=lambda: None, output=call.get("out"))

    def session_cls(self, *, device, autotune: bool = True):
        session = MagicMock(name="PreparationSession")
        session.device = device
        session.autotune = autotune

        def _prepare(requests):
            for req in requests:
                state = SimpleNamespace(surface=req.plan.query["surface"])
                prepared = req.prepare_call(state)
                prepared.run()
            return MagicMock(name="PreparationResult")

        session.prepare.side_effect = _prepare
        self.sessions.append(session)
        return session

    def deps(self):
        return (self.pcie, self.prepare_call, self.session_cls)


def _make_group(
    *,
    world_size: int = 8,
    has_device_group: bool = True,
    fi_pcie_ipc_ar_comm: object = None,
    fi_pcie_ipc_ag_comm: object = None,
) -> MagicMock:
    group = MagicMock()
    group.world_size = world_size
    group.rank_in_group = 0
    group.device_group = MagicMock() if has_device_group else None
    group.cpu_group = MagicMock()
    group.device_communicator = SimpleNamespace(
        fi_pcie_ipc_ar_comm=fi_pcie_ipc_ar_comm,
        fi_pcie_ipc_ag_comm=fi_pcie_ipc_ag_comm,
    )
    return group


def _make_fi_pcie_ipc_comms(
    *,
    rs_max_rows: dict[int, int] | None = None,
    ag_max_rows: dict[int, int] | None = None,
    dtype: torch.dtype = torch.bfloat16,
    disabled: bool = False,
    rs_initialized: bool = True,
    ag_initialized: bool = True,
) -> tuple[SimpleNamespace, SimpleNamespace]:
    ar_comm = SimpleNamespace(
        disabled=disabled,
        rs_workspace=object() if rs_initialized else None,
        dtype=dtype,
        rs_max_rows={4096: 64} if rs_max_rows is None else rs_max_rows,
    )
    ag_comm = SimpleNamespace(
        disabled=disabled,
        workspace=object() if ag_initialized else None,
        dtype=dtype,
        max_rows={4608: 56, 128: 256} if ag_max_rows is None else ag_max_rows,
    )
    return ar_comm, ag_comm


def _manager_config(
    *,
    dcp_comm_backend: str = "ag_rs",
    max_num_batched_tokens: int = 256,
    max_num_seqs: int = 256,
    max_cudagraph_capture_size: int = 256,
) -> MagicMock:
    config = MagicMock()
    config.parallel_config.dcp_comm_backend = dcp_comm_backend
    config.parallel_config.num_ubatches = 1
    config.scheduler_config.max_num_batched_tokens = max_num_batched_tokens
    config.scheduler_config.max_num_seqs = max_num_seqs
    config.compilation_config.max_cudagraph_capture_size = max_cudagraph_capture_size
    config.kernel_config.enable_jit_warmup = False
    config.num_speculative_tokens = 0
    config.speculative_config = None
    return config


@pytest.fixture(autouse=True)
def _reset_b12x_cache():
    clear_b12x_pcie_dcp_a2a_cache()
    yield
    clear_b12x_pcie_dcp_a2a_cache()


def _enable_env_and_platform(
    monkeypatch,
    fixture: _FakeB12xFixture,
    *,
    enabled: bool = True,
    is_cuda: bool = True,
    same_node: list[bool] | None = None,
) -> None:
    monkeypatch.setattr(b12x_mod.envs, "VLLM_USE_B12X_PCIE_DCP_A2A", enabled)
    monkeypatch.setattr(b12x_mod.current_platform, "is_cuda", lambda: is_cuda)
    monkeypatch.setattr(b12x_mod, "_load_b12x_pcie_dcp", fixture.deps)
    monkeypatch.setattr(
        b12x_mod,
        "in_the_same_node_as",
        MagicMock(
            return_value=[True] * fixture.world_size if same_node is None else same_node
        ),
    )


def test_opt_in_disabled_by_default(monkeypatch):
    fixture = _FakeB12xFixture()
    loader = MagicMock(side_effect=fixture.deps)
    monkeypatch.setattr(b12x_mod.envs, "VLLM_USE_B12X_PCIE_DCP_A2A", False)
    monkeypatch.setattr(b12x_mod.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(b12x_mod, "_load_b12x_pcie_dcp", loader)

    channel = get_b12x_pcie_dcp_a2a(
        _make_group(world_size=8),
        torch.device("cpu"),
        total_heads=64,
        head_dim=512,
        query_head_dim=576,
        dtype=torch.bfloat16,
        max_num_tokens=256,
    )
    assert channel is None
    loader.assert_not_called()


def test_preparation_creates_stream_non_affine_channel_and_both_plans(monkeypatch):
    fixture = _FakeB12xFixture()
    _enable_env_and_platform(monkeypatch, fixture)
    group = _make_group(world_size=8)

    channel = get_b12x_pcie_dcp_a2a(
        group,
        torch.device("cpu"),
        total_heads=64,
        head_dim=512,
        query_head_dim=576,
        dtype=torch.bfloat16,
        query_dtype=torch.float8_e4m3fn,
        max_num_tokens=256,
        is_lse_base_on_e=False,
    )
    assert channel is not None
    assert len(fixture.from_exchange_calls) == 1
    assert fixture.from_exchange_calls[0] == {
        "exchange_group": group.device_group,
        "device": torch.device("cpu"),
        "max_batch_size": 256,
        "total_heads": 64,
        "head_dim": 512,
        "query_head_dim": 576,
        "stream_affine": False,
    }
    assert len(fixture.sessions) == 1
    assert fixture.sessions[0].autotune is False

    surfaces = [q["surface"] for q in fixture.queries]
    assert surfaces == [
        "DcpAllToAll.lse_reduce_scatter",
        "DcpAllToAll.all_gather_heads",
    ]
    assert fixture.queries[0]["call"]["is_lse_base_on_e"] is False
    assert fixture.queries[1]["call"]["local_input"].dtype == torch.float8_e4m3fn
    assert [s for s, _ in fixture.prepare_invocations] == surfaces

    # close() tears down runtime, prepared handle, and session once.
    runtime, prepared, session = channel.runtime, channel.prepared, channel.session
    channel.close()
    channel.close()
    runtime.close.assert_called_once()
    prepared.close.assert_called_once()
    session.close.assert_called_once()


@pytest.mark.parametrize(
    "overrides",
    [
        {"is_cuda": False},
        {"supported": False},
        {"same_node": [True, True, False, True, True, True, True, True]},
        {"world_size": 1},
        {"world_size": 3},
        {"has_device_group": False},
        {"dtype": torch.float32},
        {"query_dtype": torch.float32},
        {"total_heads": 60},
        {"head_dim": 510},
        {"query_head_dim": 572},
        {"query_dtype": torch.float8_e4m3fn, "query_head_dim": 568},
        {"max_num_tokens": 0},
    ],
)
def test_eligibility_rejections(monkeypatch, overrides):
    fixture = _FakeB12xFixture(supported=overrides.get("supported", True))
    _enable_env_and_platform(
        monkeypatch,
        fixture,
        is_cuda=overrides.get("is_cuda", True),
        same_node=overrides.get("same_node"),
    )
    group = _make_group(
        world_size=overrides.get("world_size", 8),
        has_device_group=overrides.get("has_device_group", True),
    )

    channel = get_b12x_pcie_dcp_a2a(
        group,
        torch.device("cpu"),
        total_heads=overrides.get("total_heads", 64),
        head_dim=overrides.get("head_dim", 512),
        query_head_dim=overrides.get("query_head_dim", 576),
        dtype=overrides.get("dtype", torch.bfloat16),
        query_dtype=overrides.get("query_dtype", torch.bfloat16),
        max_num_tokens=overrides.get("max_num_tokens", 256),
    )
    assert channel is None
    assert fixture.from_exchange_calls == []


def test_max_batch_size_is_capped_for_large_prefill_configs(monkeypatch):
    fixture = _FakeB12xFixture()
    _enable_env_and_platform(monkeypatch, fixture)

    channel = get_b12x_pcie_dcp_a2a(
        _make_group(world_size=8),
        torch.device("cpu"),
        total_heads=64,
        head_dim=512,
        query_head_dim=576,
        dtype=torch.bfloat16,
        max_num_tokens=16384,
    )
    assert channel is not None
    assert channel.max_batch_size == MAX_B12X_PCIE_DCP_A2A_TOKENS
    assert (
        fixture.from_exchange_calls[0]["max_batch_size"] == MAX_B12X_PCIE_DCP_A2A_TOKENS
    )


def test_mla_dcp_manager_caches_single_channel_across_78_layers(monkeypatch):
    fixture = _FakeB12xFixture()
    _enable_env_and_platform(monkeypatch, fixture)
    group = _make_group(world_size=8)
    monkeypatch.setattr(dcp_mod, "get_dcp_group", lambda: group)
    monkeypatch.setattr(
        dcp_mod, "get_direct_dcp_a2a_workspace", MagicMock(return_value=None)
    )
    monkeypatch.setattr(
        dcp_mod, "get_direct_dcp_q_gather_workspace", MagicMock(return_value=None)
    )

    managers = [
        dcp_mod.MLADCPManager(
            vllm_config=_manager_config(dcp_comm_backend="ag_rs"),
            device=torch.device("cpu"),
            num_heads=8,
            query_head_dim=576,
            output_head_dim=512,
            query_dtype=torch.bfloat16,
            output_dtype=torch.bfloat16,
            padded_num_heads=None,
            is_lse_base_on_e=True,
            use_pcp=False,
        )
        for _ in range(78)
    ]

    assert len(fixture.from_exchange_calls) == 1
    assert len(fixture.sessions) == 1
    assert all(m.b12x_dcp_a2a is managers[0].b12x_dcp_a2a for m in managers)
    assert managers[0].b12x_dcp_a2a is not None
    assert managers[0].direct_query_gather_max_tokens == 0
    # On world_size=8 with ag_rs, keep mid-band FlashInfer PCIe IPC widths
    # populated so warmup_flashinfer_pcie_ipc tunes them for hybrid routing.
    assert managers[0].dcp_all_gather_widths == (
        (8 * 576, torch.bfloat16),
        (64, torch.float32),
    )
    assert managers[0].dcp_reduce_scatter_widths == ((8 * 512, torch.bfloat16),)


def test_mla_dcp_manager_masks_empty_shards_before_lse_reduce_scatter(monkeypatch):
    fixture = _FakeB12xFixture()
    _enable_env_and_platform(monkeypatch, fixture)
    group = _make_group(world_size=8)
    monkeypatch.setattr(dcp_mod, "get_dcp_group", lambda: group)
    monkeypatch.setattr(
        dcp_mod, "get_direct_dcp_a2a_workspace", MagicMock(return_value=None)
    )
    monkeypatch.setattr(
        dcp_mod, "get_direct_dcp_q_gather_workspace", MagicMock(return_value=None)
    )
    monkeypatch.setattr(dcp_mod, "dbo_enabled", lambda schedule=None: False)

    manager = dcp_mod.MLADCPManager(
        vllm_config=_manager_config(dcp_comm_backend="ag_rs"),
        device=torch.device("cpu"),
        num_heads=8,
        query_head_dim=576,
        output_head_dim=512,
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        padded_num_heads=None,
        is_lse_base_on_e=False,
        use_pcp=False,
    )
    assert manager.b12x_dcp_a2a is not None

    seen: dict[str, object] = {}

    def _capture_lse(partial_output, partial_lse, *, out=None, plan, is_lse_base_on_e):
        seen["output"] = partial_output
        seen["lse"] = partial_lse.clone()
        seen["plan"] = plan
        seen["is_lse_base_on_e"] = is_lse_base_on_e
        return torch.zeros(
            (partial_output.shape[0], 8, 512), dtype=partial_output.dtype
        )

    manager.b12x_dcp_a2a.runtime.lse_reduce_scatter.side_effect = _capture_lse

    # 4 rows: seq0 has len=10 (rows 0..1), seq1 has len=0 (row 2), row 3 is graph pad.
    partial_out = torch.randn((4, 64, 512), dtype=torch.bfloat16)
    # Non-contiguous bf16 LSE exercises float32 cast + contiguity + masking.
    partial_lse = torch.ones((64, 4), dtype=torch.bfloat16).transpose(0, 1)
    seq_lens = torch.tensor([10, 0], dtype=torch.int32)
    query_start_loc = torch.tensor([0, 2, 3], dtype=torch.int32)

    out = manager.combine(
        partial_out,
        partial_lse,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
    )
    assert out.shape == (4, 8, 512)
    assert seen["plan"] is manager.b12x_dcp_a2a.lse_plan
    assert seen["is_lse_base_on_e"] is False
    lse_arg = seen["lse"]
    assert isinstance(lse_arg, torch.Tensor)
    assert lse_arg.dtype == torch.float32
    assert lse_arg.is_contiguous()
    assert torch.all(lse_arg[:2] == 1.0)
    assert torch.all(torch.isneginf(lse_arg[2:]))

    # Capacity-strided head-major BHD passes zero-copy to b12x runtime.
    hm_storage = torch.randn((64, 8, 512), dtype=torch.bfloat16)
    hm_out = hm_storage.transpose(0, 1)[:4]
    manager.combine(
        hm_out,
        torch.ones((4, 64), dtype=torch.float32),
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
    )
    assert seen["output"] is hm_out


def test_mla_dcp_manager_query_gather_and_padded_heads(monkeypatch):
    fixture = _FakeB12xFixture()
    _enable_env_and_platform(monkeypatch, fixture)
    group = _make_group(world_size=8)
    monkeypatch.setattr(dcp_mod, "get_dcp_group", lambda: group)
    monkeypatch.setattr(
        dcp_mod, "get_direct_dcp_a2a_workspace", MagicMock(return_value=None)
    )
    monkeypatch.setattr(
        dcp_mod, "get_direct_dcp_q_gather_workspace", MagicMock(return_value=None)
    )
    monkeypatch.setattr(dcp_mod, "dbo_enabled", lambda schedule=None: False)

    manager = dcp_mod.MLADCPManager(
        vllm_config=_manager_config(dcp_comm_backend="ag_rs"),
        device=torch.device("cpu"),
        num_heads=8,
        query_head_dim=576,
        output_head_dim=512,
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        padded_num_heads=128,
        is_lse_base_on_e=True,
        use_pcp=False,
    )
    assert manager.b12x_dcp_a2a is not None
    assert manager.query_gather is not None

    gathered_raw = torch.arange(2 * 64 * 576, dtype=torch.bfloat16).reshape(2, 64, 576)
    manager.b12x_dcp_a2a.runtime.all_gather_heads.side_effect = (
        lambda inp, *, out=None, plan: gathered_raw
    )

    q = torch.randn((2, 8, 576), dtype=torch.bfloat16)
    result = manager.query_gather(q)
    assert result.shape == (2, 64, 576)
    assert result.untyped_storage().nbytes() >= 2 * 128 * 576 * 2
    assert torch.equal(result, gathered_raw)
    manager.b12x_dcp_a2a.runtime.all_gather_heads.assert_called_once()
    group.all_gather.assert_not_called()


@pytest.mark.parametrize("reason", ["batch_exceeds_cap", "dbo_overlap"])
def test_mla_dcp_manager_fallbacks_for_combine_and_query_gather(monkeypatch, reason):
    fixture = _FakeB12xFixture()
    _enable_env_and_platform(monkeypatch, fixture)
    group = _make_group(world_size=8)
    group.all_gather.side_effect = lambda t, dim=1: torch.zeros(
        (t.shape[0], t.shape[1] * 8, t.shape[2]), dtype=t.dtype
    )
    monkeypatch.setattr(dcp_mod, "get_dcp_group", lambda: group)
    monkeypatch.setattr(
        dcp_mod, "get_direct_dcp_a2a_workspace", MagicMock(return_value=None)
    )
    monkeypatch.setattr(
        dcp_mod, "get_direct_dcp_q_gather_workspace", MagicMock(return_value=None)
    )
    fallback_rs = MagicMock(return_value=torch.zeros((1, 8, 512), dtype=torch.bfloat16))
    monkeypatch.setattr(dcp_mod, "cp_lse_ag_out_rs", fallback_rs)
    monkeypatch.setattr(
        dcp_mod,
        "dbo_enabled",
        lambda schedule=None: (
            reason == "dbo_overlap" and schedule == "all-reduce-overlap"
        ),
    )

    manager = dcp_mod.MLADCPManager(
        vllm_config=_manager_config(
            dcp_comm_backend="ag_rs",
            max_num_batched_tokens=16,
            max_num_seqs=16,
            max_cudagraph_capture_size=16,
        ),
        device=torch.device("cpu"),
        num_heads=8,
        query_head_dim=576,
        output_head_dim=512,
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        padded_num_heads=None,
        is_lse_base_on_e=True,
        use_pcp=False,
    )
    assert manager.b12x_dcp_a2a is not None
    assert manager.query_gather is not None

    batch = 17 if reason == "batch_exceeds_cap" else 4
    partial_out = torch.randn((batch, 64, 512), dtype=torch.bfloat16)
    partial_lse = torch.randn((batch, 64), dtype=torch.float32)
    seq_lens = torch.ones((batch,), dtype=torch.int32)
    query_start_loc = torch.arange(batch + 1, dtype=torch.int32)

    manager.combine(
        partial_out,
        partial_lse,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
    )
    fallback_rs.assert_called_once()
    manager.b12x_dcp_a2a.runtime.lse_reduce_scatter.assert_not_called()

    q = torch.randn((batch, 8, 576), dtype=torch.bfloat16)
    manager.query_gather(q)
    group.all_gather.assert_called_once_with(q, dim=1)
    manager.b12x_dcp_a2a.runtime.all_gather_heads.assert_not_called()


def test_mla_dcp_manager_a2a_backend_disables_v_up_proj_and_pcp_skips_b12x(monkeypatch):
    fixture = _FakeB12xFixture()
    _enable_env_and_platform(monkeypatch, fixture)
    group = _make_group(world_size=8)
    monkeypatch.setattr(dcp_mod, "get_dcp_group", lambda: group)
    monkeypatch.setattr(
        dcp_mod, "get_direct_dcp_a2a_workspace", MagicMock(return_value=None)
    )
    monkeypatch.setattr(
        dcp_mod, "get_direct_dcp_q_gather_workspace", MagicMock(return_value=None)
    )

    a2a_mgr = dcp_mod.MLADCPManager(
        vllm_config=_manager_config(dcp_comm_backend="a2a"),
        device=torch.device("cpu"),
        num_heads=8,
        query_head_dim=576,
        output_head_dim=512,
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        padded_num_heads=None,
        is_lse_base_on_e=True,
        use_pcp=False,
    )
    assert a2a_mgr.b12x_dcp_a2a is not None
    assert a2a_mgr.v_up_proj_combine is None

    pcp_mgr = dcp_mod.MLADCPManager(
        vllm_config=_manager_config(dcp_comm_backend="ag_rs"),
        device=torch.device("cpu"),
        num_heads=8,
        query_head_dim=576,
        output_head_dim=512,
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        padded_num_heads=None,
        is_lse_base_on_e=True,
        use_pcp=True,
    )
    assert pcp_mgr.b12x_dcp_a2a is None


def test_mla_dcp_manager_direct_a2a_takes_precedence_over_b12x(monkeypatch):
    fixture = _FakeB12xFixture()
    _enable_env_and_platform(monkeypatch, fixture)
    group = _make_group(world_size=8)
    direct_a2a = MagicMock(max_num_tokens=256, cutedsl_counters=None)
    direct_q = MagicMock(max_num_tokens=256)
    monkeypatch.setattr(dcp_mod, "get_dcp_group", lambda: group)
    monkeypatch.setattr(
        dcp_mod, "get_direct_dcp_a2a_workspace", MagicMock(return_value=direct_a2a)
    )
    monkeypatch.setattr(
        dcp_mod, "get_direct_dcp_q_gather_workspace", MagicMock(return_value=direct_q)
    )

    manager = dcp_mod.MLADCPManager(
        vllm_config=_manager_config(dcp_comm_backend="a2a"),
        device=torch.device("cpu"),
        num_heads=8,
        query_head_dim=576,
        output_head_dim=512,
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        padded_num_heads=None,
        is_lse_base_on_e=True,
        use_pcp=False,
    )
    assert manager.direct_a2a is direct_a2a
    assert manager.b12x_dcp_a2a is None
    assert manager.direct_query_gather_max_tokens == 256
    assert fixture.from_exchange_calls == []


def test_mla_dcp_manager_b12x_handles_none_mask_and_noncontiguous_query(monkeypatch):
    fixture = _FakeB12xFixture()
    _enable_env_and_platform(monkeypatch, fixture)
    group = _make_group(world_size=8)
    monkeypatch.setattr(dcp_mod, "get_dcp_group", lambda: group)
    monkeypatch.setattr(
        dcp_mod, "get_direct_dcp_a2a_workspace", MagicMock(return_value=None)
    )
    monkeypatch.setattr(
        dcp_mod, "get_direct_dcp_q_gather_workspace", MagicMock(return_value=None)
    )
    monkeypatch.setattr(dcp_mod, "dbo_enabled", lambda schedule=None: False)

    manager = dcp_mod.MLADCPManager(
        vllm_config=_manager_config(dcp_comm_backend="ag_rs"),
        device=torch.device("cpu"),
        num_heads=8,
        query_head_dim=576,
        output_head_dim=512,
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        padded_num_heads=None,
        is_lse_base_on_e=True,
        use_pcp=False,
    )
    assert manager.b12x_dcp_a2a is not None
    assert manager.query_gather is not None

    # seq_lens=None and query_start_loc=None (e.g. DeepSeek-V3.2 backend).
    partial_out = torch.randn((2, 64, 512), dtype=torch.bfloat16)
    partial_lse = torch.full((2, 64), 2.5, dtype=torch.float32)
    manager.combine(
        partial_out,
        partial_lse,
        seq_lens=None,  # type: ignore[arg-type]
        query_start_loc=None,  # type: ignore[arg-type]
    )
    passed_lse = manager.b12x_dcp_a2a.runtime.lse_reduce_scatter.call_args.args[1]
    assert torch.all(passed_lse == 2.5)

    # Non-contiguous query is materialized contiguous before all_gather_heads.
    q_noncontig = torch.randn((8, 2, 576), dtype=torch.bfloat16).transpose(0, 1)
    assert not q_noncontig.is_contiguous()
    manager.query_gather(q_noncontig)
    passed_q = manager.b12x_dcp_a2a.runtime.all_gather_heads.call_args.args[0]
    assert passed_q.is_contiguous()
    assert torch.equal(passed_q, q_noncontig)


@pytest.mark.parametrize(
    ("world_size", "backend", "expect_ag", "expect_rs"),
    [
        (
            8,
            "ag_rs",
            ((8 * 576, torch.bfloat16), (64, torch.float32)),
            ((8 * 512, torch.bfloat16),),
        ),
        (8, "a2a", (), ()),
        (
            4,
            "ag_rs",
            ((8 * 576, torch.bfloat16), (32, torch.float32)),
            ((8 * 512, torch.bfloat16),),
        ),
        (4, "a2a", (), ()),
    ],
)
def test_dcp_width_registration_for_ag_rs_and_a2a(
    monkeypatch, world_size, backend, expect_ag, expect_rs
):
    fixture = _FakeB12xFixture(world_size=world_size)
    _enable_env_and_platform(monkeypatch, fixture)
    group = _make_group(world_size=world_size)
    monkeypatch.setattr(dcp_mod, "get_dcp_group", lambda: group)
    monkeypatch.setattr(
        dcp_mod, "get_direct_dcp_a2a_workspace", MagicMock(return_value=None)
    )
    monkeypatch.setattr(
        dcp_mod, "get_direct_dcp_q_gather_workspace", MagicMock(return_value=None)
    )

    manager = dcp_mod.MLADCPManager(
        vllm_config=_manager_config(dcp_comm_backend=backend),
        device=torch.device("cpu"),
        num_heads=8,
        query_head_dim=576,
        output_head_dim=512,
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        padded_num_heads=None,
        is_lse_base_on_e=True,
        use_pcp=False,
    )
    assert manager.b12x_dcp_a2a is not None
    assert manager.dcp_all_gather_widths == expect_ag
    assert manager.dcp_reduce_scatter_widths == expect_rs


def _make_routing_manager(
    monkeypatch,
    *,
    world_size: int = 8,
    num_heads: int = 8,
    backend: str = "ag_rs",
    query_dtype: torch.dtype = torch.bfloat16,
    fi_ar_comm: object = None,
    fi_ag_comm: object = None,
    max_tokens: int = 256,
):
    fixture = _FakeB12xFixture(world_size=world_size)
    _enable_env_and_platform(monkeypatch, fixture)
    group = _make_group(
        world_size=world_size,
        fi_pcie_ipc_ar_comm=fi_ar_comm,
        fi_pcie_ipc_ag_comm=fi_ag_comm,
    )
    group.all_gather.side_effect = lambda t, dim=1: torch.zeros(
        (t.shape[0], t.shape[1] * world_size, t.shape[2]), dtype=t.dtype
    )
    fallback_rs = MagicMock(
        side_effect=lambda out, lse, **kw: torch.zeros(
            (out.shape[0], num_heads, 512), dtype=out.dtype
        )
    )
    fallback_a2a = MagicMock(
        side_effect=lambda out, lse, **kw: torch.zeros(
            (out.shape[0], num_heads, 512), dtype=out.dtype
        )
    )
    monkeypatch.setattr(dcp_mod, "get_dcp_group", lambda: group)
    monkeypatch.setattr(
        dcp_mod, "get_direct_dcp_a2a_workspace", MagicMock(return_value=None)
    )
    monkeypatch.setattr(
        dcp_mod, "get_direct_dcp_q_gather_workspace", MagicMock(return_value=None)
    )
    monkeypatch.setattr(dcp_mod, "dbo_enabled", lambda schedule=None: False)
    monkeypatch.setattr(dcp_mod, "cp_lse_ag_out_rs", fallback_rs)
    monkeypatch.setattr(dcp_mod, "dcp_a2a_lse_reduce", fallback_a2a)

    manager = dcp_mod.MLADCPManager(
        vllm_config=_manager_config(
            dcp_comm_backend=backend,
            max_num_batched_tokens=max_tokens,
            max_num_seqs=max_tokens,
            max_cudagraph_capture_size=max_tokens,
        ),
        device=torch.device("cpu"),
        num_heads=num_heads,
        query_head_dim=576,
        output_head_dim=512,
        query_dtype=query_dtype,
        output_dtype=torch.bfloat16,
        padded_num_heads=None,
        is_lse_base_on_e=True,
        use_pcp=False,
    )
    assert manager.b12x_dcp_a2a is not None
    assert manager.query_gather is not None
    fallback_combine = fallback_a2a if backend == "a2a" else fallback_rs
    return manager, manager.b12x_dcp_a2a, manager.query_gather, group, fallback_combine


def test_byte_normalized_analytical_routing_with_flashinfer_pcie_ipc(monkeypatch):
    # Uncalibrated byte-normalized analytical fallback uses 128 KiB/rank floor:
    # - GLM-5.3 Q AG (8*576*2 = 9 KiB/row): <=14 rows -> b12x, 15..56 -> FI IPC.
    # - GLM-5.3 O RS (8*512*2 = 8 KiB/row): <=16 rows -> b12x, 17..64 -> FI IPC.
    ar_comm, ag_comm = _make_fi_pcie_ipc_comms(
        rs_max_rows={4096: 64}, ag_max_rows={4608: 56, 128: 256}
    )
    manager, b12x, query_gather, group, fallback_rs = _make_routing_manager(
        monkeypatch,
        world_size=8,
        backend="ag_rs",
        fi_ar_comm=ar_comm,
        fi_ag_comm=ag_comm,
    )
    rt = b12x.runtime

    q_cases = [
        (1, True),
        (4, True),
        (14, True),
        (15, False),
        (32, False),
        (48, False),
        (56, False),
        (57, True),
        (64, True),
        (80, True),
        (256, True),
        (257, False),
    ]
    for num_tokens, expect_b12x in q_cases:
        rt.all_gather_heads.reset_mock()
        group.all_gather.reset_mock()
        q = torch.randn((num_tokens, 8, 576), dtype=torch.bfloat16)
        query_gather(q)
        assert rt.all_gather_heads.call_count == int(expect_b12x), f"Q B={num_tokens}"
        assert group.all_gather.call_count == int(not expect_b12x), f"Q B={num_tokens}"

    o_cases = [
        (1, True),
        (4, True),
        (16, True),
        (17, False),
        (32, False),
        (48, False),
        (64, False),
        (65, True),
        (80, True),
        (256, True),
        (257, False),
    ]
    for num_tokens, expect_b12x in o_cases:
        rt.lse_reduce_scatter.reset_mock()
        fallback_rs.reset_mock()
        out = torch.randn((num_tokens, 64, 512), dtype=torch.bfloat16)
        lse = torch.randn((num_tokens, 64), dtype=torch.float32)
        seq_lens = torch.ones((num_tokens,), dtype=torch.int32)
        q_start = torch.arange(num_tokens + 1, dtype=torch.int32)
        manager.combine(out, lse, seq_lens=seq_lens, query_start_loc=q_start)
        assert rt.lse_reduce_scatter.call_count == int(expect_b12x), f"O B={num_tokens}"
        assert fallback_rs.call_count == int(not expect_b12x), f"O B={num_tokens}"

    # DS-V3.2 (H=128 -> 16 heads/rank, 16 KiB/row O RS): byte-normalized 128 KiB
    # floor automatically shifts crossover to 8 rows (not hardcoded 16!).
    ar_v32, ag_v32 = _make_fi_pcie_ipc_comms(
        rs_max_rows={8192: 32}, ag_max_rows={9216: 28, 256: 256}
    )
    mgr_v32, b12x_v32, _, _, fb_v32 = _make_routing_manager(
        monkeypatch,
        world_size=8,
        num_heads=16,
        backend="ag_rs",
        fi_ar_comm=ar_v32,
        fi_ag_comm=ag_v32,
    )
    for num_tokens, expect_b12x in ((8, True), (9, False), (32, False), (33, True)):
        b12x_v32.runtime.lse_reduce_scatter.reset_mock()
        fb_v32.reset_mock()
        mgr_v32.combine(
            torch.randn((num_tokens, 128, 512), dtype=torch.bfloat16),
            torch.randn((num_tokens, 128), dtype=torch.float32),
            seq_lens=torch.ones((num_tokens,), dtype=torch.int32),
            query_start_loc=torch.arange(num_tokens + 1, dtype=torch.int32),
        )
        assert b12x_v32.runtime.lse_reduce_scatter.call_count == int(expect_b12x)
        assert fb_v32.call_count == int(not expect_b12x)


def test_byte_normalized_fp8_query_uses_workspace_dtype_width(monkeypatch):
    # FP8 query [B, 8, 576] = 4.5 KiB/row = 2304 bf16 elems:
    # 128 KiB floor -> <=28 rows on b12x, 29..113 on FI PCIe IPC, >=114 on b12x.
    ar_comm, ag_comm = _make_fi_pcie_ipc_comms(
        rs_max_rows={4096: 64}, ag_max_rows={2304: 113, 128: 256}
    )
    _, b12x, query_gather, group, _ = _make_routing_manager(
        monkeypatch,
        world_size=8,
        backend="ag_rs",
        query_dtype=torch.float8_e4m3fn,
        fi_ar_comm=ar_comm,
        fi_ag_comm=ag_comm,
    )
    rt = b12x.runtime

    for num_tokens, expect_b12x in ((28, True), (29, False), (113, False), (114, True)):
        rt.all_gather_heads.reset_mock()
        group.all_gather.reset_mock()
        q = torch.zeros((num_tokens, 8, 576), dtype=torch.float8_e4m3fn)
        query_gather(q)
        assert rt.all_gather_heads.call_count == int(expect_b12x), f"fp8 B={num_tokens}"
        assert group.all_gather.call_count == int(not expect_b12x), (
            f"fp8 B={num_tokens}"
        )


def test_calibrated_b12x_standalone_combine_and_query_gather_policy(
    monkeypatch, tmp_path
):
    """Calibrated `DCPCombinePolicy` governs standalone b12x combine and
    query_gather on any world size, overriding analytical defaults."""
    ar_comm, ag_comm = _make_fi_pcie_ipc_comms(
        rs_max_rows={4096: 64}, ag_max_rows={4608: 56, 128: 256}
    )
    manager, b12x, query_gather, group, fallback_rs = _make_routing_manager(
        monkeypatch,
        world_size=4,
        backend="ag_rs",
        fi_ar_comm=ar_comm,
        fi_ag_comm=ag_comm,
    )
    rt = b12x.runtime

    # Calibrate standalone b12x combine & query_gather where b12x wins everywhere
    # on single-socket TP4, overriding the uncalibrated midband fallback.
    def _tp4_b12x_wins_timer(fn, _dev):
        b_c = rt.lse_reduce_scatter.call_count
        b_q = rt.all_gather_heads.call_count
        fn()
        ran_b12x = (
            rt.lse_reduce_scatter.call_count > b_c
            or rt.all_gather_heads.call_count > b_q
        )
        return 12.0 if ran_b12x else 30.0

    calibrate_dcp_combine_policy(
        manager,
        capture_sizes=[1, 16, 32, 64],
        cache_dir=tmp_path,
        timer=_tp4_b12x_wins_timer,
    )
    assert manager.policy.calibrated
    for num_tokens in (1, 16, 32, 64, 128):
        rt.all_gather_heads.reset_mock()
        rt.lse_reduce_scatter.reset_mock()
        group.all_gather.reset_mock()
        fallback_rs.reset_mock()
        query_gather(torch.randn((num_tokens, 8, 576), dtype=torch.bfloat16))
        assert rt.all_gather_heads.call_count == 1
        assert group.all_gather.call_count == 0
        manager.combine(
            torch.randn((num_tokens, 32, 512), dtype=torch.bfloat16),
            torch.randn((num_tokens, 32), dtype=torch.float32),
            seq_lens=torch.ones((num_tokens,), dtype=torch.int32),
            query_start_loc=torch.arange(num_tokens + 1, dtype=torch.int32),
        )
        assert rt.lse_reduce_scatter.call_count == 1
        assert fallback_rs.call_count == 0

    # Custom calibrated midband curve selects exact measured buckets.
    manager.policy.b12x_combine = StrategyCurve.from_items(
        [(1, True), (12, True), (24, False), (64, False), (96, True)]
    )
    assert manager.policy.should_use_b12x_combine(12) is True
    assert manager.policy.should_use_b12x_combine(24) is False
    assert manager.policy.should_use_b12x_combine(96) is True


@pytest.mark.parametrize(
    "case",
    [
        "no_fi_pcie_ipc",
        "fi_disabled",
        "fi_uninitialized",
        "batch_invariant",
        "tp8_use_a2a",
    ],
)
def test_all_batches_route_to_b12x_when_pcie_ipc_midband_inactive(monkeypatch, case):
    world_size = 8
    backend = "a2a" if case == "tp8_use_a2a" else "ag_rs"
    if case == "no_fi_pcie_ipc":
        ar_comm = ag_comm = None
    elif case == "fi_disabled":
        ar_comm, ag_comm = _make_fi_pcie_ipc_comms(disabled=True)
    elif case == "fi_uninitialized":
        ar_comm, ag_comm = _make_fi_pcie_ipc_comms(
            rs_initialized=False, ag_initialized=False
        )
    else:
        ar_comm, ag_comm = _make_fi_pcie_ipc_comms()
    if case == "batch_invariant":
        monkeypatch.setattr(b12x_mod.envs, "VLLM_BATCH_INVARIANT", True)

    manager, b12x, query_gather, group, fallback_combine = _make_routing_manager(
        monkeypatch,
        world_size=world_size,
        backend=backend,
        fi_ar_comm=ar_comm,
        fi_ag_comm=ag_comm,
    )
    rt = b12x.runtime

    for num_tokens in (1, 16, 17, 32, 48, 56, 64, 80, 256):
        rt.all_gather_heads.reset_mock()
        rt.lse_reduce_scatter.reset_mock()
        group.all_gather.reset_mock()
        fallback_combine.reset_mock()

        q = torch.randn((num_tokens, 8, 576), dtype=torch.bfloat16)
        query_gather(q)
        assert rt.all_gather_heads.call_count == 1, f"{case} Q B={num_tokens}"
        assert group.all_gather.call_count == 0, f"{case} Q B={num_tokens}"

        out = torch.randn((num_tokens, 8 * world_size, 512), dtype=torch.bfloat16)
        lse = torch.randn((num_tokens, 8 * world_size), dtype=torch.float32)
        seq_lens = torch.ones((num_tokens,), dtype=torch.int32)
        q_start = torch.arange(num_tokens + 1, dtype=torch.int32)
        manager.combine(out, lse, seq_lens=seq_lens, query_start_loc=q_start)
        assert rt.lse_reduce_scatter.call_count == 1, f"{case} O B={num_tokens}"
        assert fallback_combine.call_count == 0, f"{case} O B={num_tokens}"
