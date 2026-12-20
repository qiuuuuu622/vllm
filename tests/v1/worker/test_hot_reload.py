# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline unit tests for live in-process hot-reload (`hot_reload_tune` RPC
and `/dev/hot_reload` FastAPI dev endpoint)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import vllm.envs as envs
from vllm.config.compilation import CUDAGraphMode
from vllm.entrypoints.serve.dev.hot_reload.api_router import (
    attach_router as attach_hot_reload_router,
)
from vllm.v1.engine.core import EngineCore
from vllm.v1.worker.hot_reload import (
    HOT_RELOAD_DISALLOWED_ENV_VARS,
    VALID_SM120_DSA_SAMPLE_TILES,
    apply_process_hot_reload,
    normalize_hot_reload_args,
    validate_hot_reload_env_updates,
    validate_reload_module_name,
)
from vllm.v1.worker.worker_base import WorkerBase


def test_validate_reload_module_allowlist():
    for valid in (
        "vllm",
        "vllm.envs",
        "vllm.v1.worker.hot_reload",
        "flashinfer.moe",
        "humming.kernels.fp4",
    ):
        assert validate_reload_module_name(valid) == valid

    for rejected in (
        "",
        " ",
        "os",
        "sys",
        "subprocess",
        "builtins",
        "torch.cuda",
        "vllm_evil.mod",
        "vllm..bad",
        "vllm.foo bar",
        "vllm.123bad",
        123,
    ):
        with pytest.raises(ValueError):
            validate_reload_module_name(rejected)


def test_hot_reload_env_updates_delete_and_envs_cache_clear(monkeypatch):
    """Env updates apply strings, delete None keys, and clear cached vllm.envs."""
    monkeypatch.setenv("VLLM_FAST_TUNE_WARMUP", "0")
    monkeypatch.setenv("VLLM_HOT_RELOAD_TEMP_KEY", "old")
    envs.enable_envs_cache()
    try:
        assert envs.VLLM_FAST_TUNE_WARMUP is False

        res = apply_process_hot_reload(
            env_updates={
                "VLLM_FAST_TUNE_WARMUP": "1",
                "VLLM_HOT_RELOAD_TEMP_KEY": None,
            },
            role="worker",
            rank=0,
        )
        assert res["ok"] is True
        assert res["status"] == "ok"
        assert res["envs_cache_cleared"] is True
        assert res["applied_env"] == {
            "VLLM_FAST_TUNE_WARMUP": "1",
            "VLLM_HOT_RELOAD_TEMP_KEY": None,
        }
        assert os.environ["VLLM_FAST_TUNE_WARMUP"] == "1"
        assert "VLLM_HOT_RELOAD_TEMP_KEY" not in os.environ
        # Cached vllm.envs reflects updated value immediately!
        assert envs.VLLM_FAST_TUNE_WARMUP is True
        assert res["elapsed_s"] >= 0.0
        assert res["elapsed_ms"] >= 0.0
        assert set(res["phase_elapsed_s"]) == {"env_s", "reload_s", "recapture_s"}
        assert set(res["phase_elapsed_ms"]) == {"env_ms", "reload_ms", "recapture_ms"}
    finally:
        envs.disable_envs_cache()
        os.environ.pop("VLLM_HOT_RELOAD_TEMP_KEY", None)


def test_hot_reload_reloads_overlay_module_on_disk(tmp_path: Path, monkeypatch):
    """Updating a mounted overlay module on disk and calling hot_reload_tune
    reloads the new Python code in-process."""
    # Create a temporary namespace overlay package under `humming._test_hot_reload`
    # so it passes the `humming.*` allowlist without touching real vllm files.
    pkg_dir = tmp_path / "humming"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("")
    mod_file = pkg_dir / "_hot_reload_overlay_probe.py"
    mod_file.write_text("VALUE = 1\ndef get_val():\n    return VALUE\n")

    monkeypatch.syspath_prepend(str(tmp_path))
    mod_name = "humming._hot_reload_overlay_probe"
    saved_humming = sys.modules.pop("humming", None)
    sys.modules.pop(mod_name, None)
    try:
        res1 = apply_process_hot_reload(reload_modules=[mod_name])
        assert res1["ok"] is True
        assert res1["reloaded_modules"] == [mod_name]
        assert sys.modules[mod_name].get_val() == 1

        # Rewrite module source on disk with different size + content.
        mod_file.write_text(
            "VALUE = 42\ndef get_val():\n    return VALUE + 100\n"
        )
        res2 = apply_process_hot_reload(reload_modules=[mod_name])
        assert res2["ok"] is True
        assert res2["reloaded_modules"] == [mod_name]
        assert sys.modules[mod_name].get_val() == 142
    finally:
        sys.modules.pop(mod_name, None)
        sys.modules.pop("humming", None)
        if saved_humming is not None:
            sys.modules["humming"] = saved_humming


def test_hot_reload_rejects_disallowed_module_before_mutating_env(monkeypatch):
    """Invalid module names fail fast before mutating os.environ."""
    monkeypatch.delenv("VLLM_SHOULD_NOT_BE_SET", raising=False)
    with pytest.raises(ValueError, match="not allowed for hot-reload"):
        apply_process_hot_reload(
            env_updates={"VLLM_SHOULD_NOT_BE_SET": "1"},
            reload_modules=["vllm.envs", "os"],
        )
    assert "VLLM_SHOULD_NOT_BE_SET" not in os.environ


def test_normalize_hot_reload_args_accepts_json_strings_and_mode_aliases():
    env, mods, recap, modes = normalize_hot_reload_args(
        env_updates='{"VLLM_A": "2", "VLLM_B": null}',
        reload_modules='["vllm.envs", "vllm.envs"]',
        recapture_cudagraphs="true",
        recapture_modes='["decode", "inner"]',
    )
    assert env == {"VLLM_A": "2", "VLLM_B": None}
    assert mods == ["vllm.envs"]
    assert recap is True
    assert modes == ["full", "inner"]

    with pytest.raises(ValueError, match="Unsupported recapture mode"):
        normalize_hot_reload_args(recapture_modes=["bogus"])


def test_worker_base_hot_reload_tune(monkeypatch):
    monkeypatch.delenv("VLLM_UNIT_WORKER_TEST", raising=False)
    worker = object.__new__(WorkerBase)
    worker.rank = 3
    worker.local_rank = 1
    try:
        res = worker.hot_reload_tune(
            env_updates={"VLLM_UNIT_WORKER_TEST": "ok"},
            reload_modules=[],
            recapture_cudagraphs=True,
        )
        assert res["ok"] is True
        assert res["rank"] == 3
        assert res["local_rank"] == 1
        assert res["recaptured_cudagraphs"] is False
        assert os.environ["VLLM_UNIT_WORKER_TEST"] == "ok"
    finally:
        os.environ.pop("VLLM_UNIT_WORKER_TEST", None)


def test_gpu_worker_recapture_full_and_selective(monkeypatch):
    """Verify full and selective CUDA graph recapture release, pool swap,
    workspace unlock/lock, and eager-mode no-op."""
    import torch

    from vllm.v1.worker.gpu import hot_reload_capture as hrc

    events: list[str] = []

    class FakePlatform:
        _global_graph_pool = "old_pool"

        def graph_pool_handle(self):
            events.append("new_pool")
            return "fresh_pool"

    monkeypatch.setattr(hrc, "current_platform", FakePlatform())
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(hrc, "unlock_workspace", lambda: events.append("unlock"))
    monkeypatch.setattr(hrc, "lock_workspace", lambda: events.append("lock"))
    monkeypatch.setattr(
        hrc,
        "set_current_vllm_config",
        lambda cfg: SimpleNamespace(
            __enter__=lambda s: None, __exit__=lambda s, *a: None
        ),
    )
    monkeypatch.setattr(
        hrc,
        "preserve_serving_state",
        lambda runner: SimpleNamespace(
            __enter__=lambda s: events.append("preserve_enter"),
            __exit__=lambda s, *a: events.append("preserve_exit"),
        ),
    )
    monkeypatch.setattr(
        hrc.CUDAGraphWrapper,
        "clear_all_graphs",
        classmethod(lambda cls: events.append("clear_cg_wrappers")),
    )
    monkeypatch.setattr(
        hrc.BreakableCUDAGraphWrapper,
        "clear_all_graphs",
        classmethod(lambda cls: events.append("clear_breakable_wrappers")),
    )
    monkeypatch.setattr(hrc, "create_lora_capture_hook", lambda *a, **kw: None)

    captured_modes: list[list[CUDAGraphMode]] = []

    class FakeManager:
        def __init__(self):
            self.pool = "old_pool"
            self.capture_stream = None
            self.graphs = {"g": 1}
            self._warmed_full_regimes = {("r",)}
            self.logits_descs = {"d"}
            self._capture_descs = {
                CUDAGraphMode.FULL: ["f1"],
                CUDAGraphMode.PIECEWISE: ["p1"],
            }

        def release_graphs(self):
            events.append("release_graphs")
            self.graphs.clear()

        def capture(self, *args, **kwargs):
            captured_modes.append(list(self._capture_descs.keys()))
            events.append("manager_capture")

    class FakeRunner:
        def __init__(self, mgr):
            self.cudagraph_manager = mgr
            self.speculator = None
            self.pcp_manager = None
            self.input_buffers = object()
            self.model = object()
            self.intermediate_tensors = None
            self.block_tables = object()
            self.attn_groups = []
            self.kv_cache_config = object()
            self.use_aux_hidden_state_outputs = False
            self.lora_config = None
            self.pp_handler = None
            self.batch_sharder = None
            self.vocab_sharded_verifier = None
            self.is_dsv41_cache_only_prefill = False
            self.is_dsv41_encoder_only_prefill = False
            self.eplb = SimpleNamespace(
                suppress=lambda: SimpleNamespace(
                    __enter__=lambda s: None, __exit__=lambda s, *a: None
                )
            )
            self.kv_connector = SimpleNamespace(
                reset_capture_state=lambda: events.append("reset_kv_conn")
            )
            self.model_state = SimpleNamespace(
                supports_mm_inputs=False,
                has_inner_cudagraphs=lambda: False,
                release_inner_cudagraphs=lambda: events.append("release_inner"),
            )

        def needs_cudagraph_capture(self) -> bool:
            return True

        def maybe_setup_dummy_loras(self, cfg):
            return SimpleNamespace(
                __enter__=lambda s: None, __exit__=lambda s, *a: None
            )

        def capture_model(self):
            events.append("capture_model")
            return 0

    mgr = FakeManager()
    runner = FakeRunner(mgr)
    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(),
        model_config=SimpleNamespace(enforce_eager=False),
        model_runner=runner,
        _get_cudagraph_capture_context=lambda: SimpleNamespace(
            __enter__=lambda s: None, __exit__=lambda s, *a: None
        ),
    )

    # 1. Full recapture
    assert hrc.recapture_gpu_worker_cudagraphs(worker, None) is True
    assert mgr.pool == "fresh_pool"
    assert "release_graphs" in events
    assert "clear_cg_wrappers" in events
    assert "capture_model" in events
    assert events.index("unlock") < events.index("capture_model") < events.index("lock")

    # 2. Selective FULL-only recapture leaves PIECEWISE wrappers untouched &
    # restores full _capture_descs map afterwards.
    events.clear()
    mgr.pool = "old_pool"
    mgr.graphs = {"g": 1}
    assert hrc.recapture_gpu_worker_cudagraphs(worker, ["full"]) is True
    assert captured_modes == [[CUDAGraphMode.FULL]]
    assert set(mgr._capture_descs) == {CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE}
    assert "clear_cg_wrappers" not in events
    assert "manager_capture" in events

    # 3. Eager mode cleanly returns False without recapturing.
    worker.model_config.enforce_eager = True
    assert hrc.recapture_gpu_worker_cudagraphs(worker, None) is False


def test_engine_core_collective_rpc_dispatches_hot_reload_tune(monkeypatch):
    """EngineCore.collective_rpc('hot_reload_tune', ...) updates EngineCore
    itself AND dispatches to all workers via model_executor.collective_rpc."""
    monkeypatch.delenv("VLLM_CORE_HOT_RELOAD_TEST", raising=False)
    worker_calls: list[dict] = []

    class FakeExecutor:
        def collective_rpc(self, method, timeout=None, args=(), kwargs=None):
            worker_calls.append(
                {"method": method, "timeout": timeout, "kwargs": kwargs}
            )
            return [
                {
                    "ok": True,
                    "status": "ok",
                    "pid": os.getpid() + 100 + r,
                    "role": "gpu_worker",
                    "rank": r,
                    "local_rank": r,
                    "elapsed_s": 0.01,
                    "elapsed_ms": 10.0,
                    "phase_elapsed_s": {
                        "env_s": 0.001,
                        "reload_s": 0.0,
                        "recapture_s": 0.009,
                    },
                    "phase_elapsed_ms": {
                        "env_ms": 1.0,
                        "reload_ms": 0.0,
                        "recapture_ms": 9.0,
                    },
                    "applied_env": kwargs["env_updates"],
                    "envs_cache_cleared": True,
                    "reloaded_modules": [],
                    "recaptured_cudagraphs": bool(kwargs["recapture_cudagraphs"]),
                    "recapture_modes": kwargs["recapture_modes"],
                }
                for r in range(2)
            ]

    core = object.__new__(EngineCore)
    core.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_rank=1)
    )
    core.model_executor = FakeExecutor()

    try:
        results = core.collective_rpc(
            "hot_reload_tune",
            timeout=60.0,
            kwargs={
                "env_updates": {"VLLM_CORE_HOT_RELOAD_TEST": "hello"},
                "reload_modules": [],
                "recapture_cudagraphs": True,
                "recapture_modes": ["decode"],
            },
        )
        assert os.environ["VLLM_CORE_HOT_RELOAD_TEST"] == "hello"
        assert len(results) == 1
        summary = results[0]
        assert summary["ok"] is True
        assert summary["dp_rank"] == 1
        assert summary["applied_env"] == {"VLLM_CORE_HOT_RELOAD_TEST": "hello"}
        assert summary["recaptured_cudagraphs"] is True
        assert summary["recapture_modes"] == ["full"]
        assert len(summary["rank_results"]) == 2
        assert worker_calls[0]["method"] == "hot_reload_tune"
        assert worker_calls[0]["kwargs"]["_skip_env_reload_pid"] == os.getpid()
    finally:
        os.environ.pop("VLLM_CORE_HOT_RELOAD_TEST", None)


def test_dev_hot_reload_http_endpoint_and_dp_aggregation():
    """POST /dev/hot_reload validates input, rejects disallowed modules with
    HTTP 400, and aggregates results across all DP engines and worker ranks."""
    app = FastAPI()
    attach_hot_reload_router(app)

    calls: list[tuple] = []

    class FakeEngineCoreClient:
        async def call_utility_all_async(self, method, *args):
            calls.append((method, args))
            rpc_kwargs = args[3]
            return [
                [
                    {
                        "ok": True,
                        "status": "ok",
                        "dp_rank": dp_idx,
                        "elapsed_s": 0.05,
                        "elapsed_ms": 50.0,
                        "applied_env": rpc_kwargs["env_updates"],
                        "envs_cache_cleared": True,
                        "reloaded_modules": rpc_kwargs["reload_modules"],
                        "recaptured_cudagraphs": rpc_kwargs["recapture_cudagraphs"],
                        "recapture_modes": rpc_kwargs["recapture_modes"],
                        "rank_results": [
                            {"ok": True, "rank": r, "elapsed_ms": 12.5}
                            for r in range(2)
                        ],
                    }
                ]
                for dp_idx in range(2)
            ]

    app.state.engine_client = SimpleNamespace(
        engine_core=FakeEngineCoreClient(),
    )
    client = TestClient(app)

    # Disallowed module prefix -> HTTP 400 without dispatching RPC.
    bad = client.post(
        "/dev/hot_reload",
        json={"env_updates": {"VLLM_X": "1"}, "reload_modules": ["subprocess"]},
    )
    assert bad.status_code == 400
    assert "not allowed for hot-reload" in bad.json()["detail"]
    assert calls == []

    # Valid DP2 x TP2 request -> HTTP 200 with all 4 rank_results aggregated.
    resp = client.post(
        "/dev/hot_reload",
        json={
            "env_updates": {"VLLM_FAST_TUNE_WARMUP": "1", "VLLM_OLD": None},
            "reload_modules": ["vllm.v1.worker.hot_reload"],
            "recapture_cudagraphs": True,
            "recapture_modes": ["decode"],
            "timeout": 90,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True
    assert data["status"] == "ok"
    assert data["applied_env"] == {"VLLM_FAST_TUNE_WARMUP": "1", "VLLM_OLD": None}
    assert data["reloaded_modules"] == ["vllm.v1.worker.hot_reload"]
    assert data["recaptured_cudagraphs"] is True
    assert data["recapture_modes"] == ["full"]
    assert len(data["dp_results"]) == 2
    assert len(data["rank_results"]) == 4
    assert {r["dp_rank"] for r in data["rank_results"]} == {0, 1}


def test_dev_hot_reload_gated_behind_server_dev_mode(monkeypatch):
    """`/dev/hot_reload` is only registered when VLLM_SERVER_DEV_MODE=1."""
    from vllm.entrypoints.launchers.api_server.routers import (
        register_task_api_routers,
    )

    monkeypatch.setenv("VLLM_SERVER_DEV_MODE", "0")
    app_prod = FastAPI()
    register_task_api_routers(SimpleNamespace(), app_prod, ())
    prod_paths = {route.path for route in app_prod.routes}
    assert "/dev/hot_reload" not in prod_paths

    monkeypatch.setenv("VLLM_SERVER_DEV_MODE", "1")
    app_dev = FastAPI()
    register_task_api_routers(SimpleNamespace(), app_dev, ())
    dev_paths = {route.path for route in app_dev.routes}
    assert "/dev/hot_reload" in dev_paths


@pytest.mark.parametrize(
    "blocked_var",
    [
        "VLLM_KIMI_K3_DEFER_LAST_COMBINE",
        "VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT",
        "VLLM_FLASHINFER_RDMA_MAX_CHUNK_TOKENS",
        "VLLM_FLASHINFER_RDMA_DISPATCH_NUM_CONTEXTS",
        "VLLM_FLASHINFER_RDMA_COMBINE_NUM_CONTEXTS",
        "VLLM_FLASHINFER_RDMA_GIN",
        "FLASHINFER_RDMA_GIN",
        "VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE",
        "VLLM_DCP_GATHER_MAX_TOKENS",
    ],
)
def test_hot_reload_rejects_denylisted_init_time_env_vars(
    monkeypatch, blocked_var: str
):
    """Init-time-allocated/unsafe env vars are rejected cleanly with ok=False
    before mutating os.environ (including co-bundled safe env vars)."""
    assert blocked_var in HOT_RELOAD_DISALLOWED_ENV_VARS
    monkeypatch.setenv(blocked_var, "orig_val")
    monkeypatch.delenv("VLLM_SAFE_CO_KEY", raising=False)
    recapture_called = False

    def _recap(_modes):
        nonlocal recapture_called
        recapture_called = True
        return True

    # Rejects setting to a new value AND deleting (None) atomically.
    for val in ("2", None):
        res = apply_process_hot_reload(
            env_updates={blocked_var: val, "VLLM_SAFE_CO_KEY": "should_not_apply"},
            recapture_cudagraphs=True,
            recapture_fn=_recap,
            role="worker",
            rank=0,
        )
        assert res["ok"] is False
        assert res["status"] == "error"
        assert blocked_var in res["error"]
        assert res["applied_env"] == {}
        assert res["recaptured_cudagraphs"] is False
        assert recapture_called is False
        assert os.environ[blocked_var] == "orig_val"
        assert "VLLM_SAFE_CO_KEY" not in os.environ


def test_hot_reload_rejects_denylisted_env_across_worker_core_and_http(monkeypatch):
    """WorkerBase, EngineCore.collective_rpc, and POST /dev/hot_reload all
    reject denylisted init-time env vars before mutating state or dispatching."""
    monkeypatch.setenv("VLLM_KIMI_K3_DEFER_LAST_COMBINE", "3")
    monkeypatch.delenv("VLLM_SAFE_OTHER", raising=False)

    # 1. WorkerBase.hot_reload_tune
    worker = object.__new__(WorkerBase)
    worker.rank = 0
    worker.local_rank = 0
    w_res = worker.hot_reload_tune(
        env_updates={
            "VLLM_KIMI_K3_DEFER_LAST_COMBINE": "2",
            "VLLM_SAFE_OTHER": "1",
        }
    )
    assert w_res["ok"] is False
    assert "VLLM_KIMI_K3_DEFER_LAST_COMBINE" in w_res["error"]
    assert os.environ["VLLM_KIMI_K3_DEFER_LAST_COMBINE"] == "3"
    assert "VLLM_SAFE_OTHER" not in os.environ

    # 2. EngineCore.collective_rpc("hot_reload_tune", ...)
    dispatched: list[str] = []

    class FakeExecutor:
        def collective_rpc(self, method, timeout=None, args=(), kwargs=None):
            dispatched.append(method)
            return []

    core = object.__new__(EngineCore)
    core.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_rank=0)
    )
    core.model_executor = FakeExecutor()
    core_results = core.collective_rpc(
        "hot_reload_tune",
        kwargs={
            "env_updates": {
                "VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE": "1073741824",
                "VLLM_SAFE_OTHER": "1",
            }
        },
    )
    assert len(core_results) == 1
    assert core_results[0]["ok"] is False
    assert core_results[0]["status"] == "error"
    assert "VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE" in core_results[0]["error"]
    assert dispatched == []
    assert "VLLM_SAFE_OTHER" not in os.environ

    # 3. POST /dev/hot_reload
    app = FastAPI()
    attach_hot_reload_router(app)
    http_calls: list[tuple] = []

    class FakeEngineCoreClient:
        async def call_utility_all_async(self, method, *args):
            http_calls.append((method, args))
            return []

    app.state.engine_client = SimpleNamespace(engine_core=FakeEngineCoreClient())
    client = TestClient(app)
    resp = client.post(
        "/dev/hot_reload",
        json={
            "env_updates": {
                "VLLM_KIMI_K3_DEFER_LAST_COMBINE": "2",
                "VLLM_SAFE_OTHER": "1",
            }
        },
    )
    assert resp.status_code == 400
    body = resp.json()
    assert body["ok"] is False
    assert body["status"] == "error"
    assert "VLLM_KIMI_K3_DEFER_LAST_COMBINE" in body["error"]
    assert "VLLM_KIMI_K3_DEFER_LAST_COMBINE" in body["detail"]
    assert http_calls == []


def test_hot_reload_validates_sm120_dsa_sample_tiles(monkeypatch):
    """FLASHINFER_SM120_DSA_SAMPLE_TILES accepts only {'12','32','64'} or None
    and rejects illegal tile sizes like '48' before mutating os.environ."""
    assert set(VALID_SM120_DSA_SAMPLE_TILES) == {"12", "32", "64"}
    monkeypatch.setenv("FLASHINFER_SM120_DSA_SAMPLE_TILES", "32")
    monkeypatch.delenv("VLLM_SAFE_TILE_PEER", raising=False)

    # Illegal values fail cleanly without mutating os.environ.
    for bad_val in ("48", 48, "0", "", "16", "bogus"):
        res = apply_process_hot_reload(
            env_updates={
                "FLASHINFER_SM120_DSA_SAMPLE_TILES": bad_val,
                "VLLM_SAFE_TILE_PEER": "nope",
            }
        )
        assert res["ok"] is False
        assert res["status"] == "error"
        assert "FLASHINFER_SM120_DSA_SAMPLE_TILES" in res["error"]
        assert "Xid 13" in res["error"]
        assert os.environ["FLASHINFER_SM120_DSA_SAMPLE_TILES"] == "32"
        assert "VLLM_SAFE_TILE_PEER" not in os.environ

    # HTTP endpoint also rejects illegal tile size with HTTP 400 + ok=False.
    app = FastAPI()
    attach_hot_reload_router(app)
    http_calls: list[tuple] = []

    class FakeEngineCoreClient:
        async def call_utility_all_async(self, method, *args):
            http_calls.append((method, args))
            return []

    app.state.engine_client = SimpleNamespace(engine_core=FakeEngineCoreClient())
    client = TestClient(app)
    bad_resp = client.post(
        "/dev/hot_reload",
        json={"env_updates": {"FLASHINFER_SM120_DSA_SAMPLE_TILES": "48"}},
    )
    assert bad_resp.status_code == 400
    assert bad_resp.json()["ok"] is False
    assert "FLASHINFER_SM120_DSA_SAMPLE_TILES" in bad_resp.json()["error"]
    assert http_calls == []

    # Legal values ('12', '32', '64', ints normalized to strings, and None) succeed.
    for ok_val, expected in (("12", "12"), (64, "64"), ("32", "32")):
        assert validate_hot_reload_env_updates(
            {"FLASHINFER_SM120_DSA_SAMPLE_TILES": expected}
        ) is None
        res = apply_process_hot_reload(
            env_updates={"FLASHINFER_SM120_DSA_SAMPLE_TILES": ok_val}
        )
        assert res["ok"] is True
        assert os.environ["FLASHINFER_SM120_DSA_SAMPLE_TILES"] == expected

    res_unset = apply_process_hot_reload(
        env_updates={"FLASHINFER_SM120_DSA_SAMPLE_TILES": None}
    )
    assert res_unset["ok"] is True
    assert "FLASHINFER_SM120_DSA_SAMPLE_TILES" not in os.environ
