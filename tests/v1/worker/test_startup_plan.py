# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for startup-plan persistence via `artifact_cache`."""

import errno
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from vllm.v1.worker import startup_plan
from vllm.v1.worker.startup_plan import (
    compute_plan_fingerprint,
    maybe_apply_startup_plan,
    maybe_save_startup_plan,
)

GIB = 1 << 30


def _fake_worker(
    config_hash: str = "cfg1",
    free_memory: int = 70 * GIB,
    kv_bytes: int | None = None,
) -> Any:
    return SimpleNamespace(
        vllm_config=SimpleNamespace(compile_factors=lambda: {"id": config_hash}),
        rank=0,
        parallel_config=SimpleNamespace(world_size=1),
        init_snapshot=SimpleNamespace(free_memory=free_memory),
        cache_config=SimpleNamespace(kv_cache_memory_bytes=kv_bytes),
        _pp_transport=None,
    )


def _fake_platform() -> Any:
    return SimpleNamespace(
        get_device_name=lambda device_id=0: "NVIDIA Test GPU",
        get_device_total_memory=lambda device_id=0: 80 * GIB,
        get_device_capability=lambda device_id=0: (9, 0),
    )


def test_startup_plan_roundtrip_corrupt_nondict_and_readonly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VLLM_ENABLE_STARTUP_PLAN", "1")
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))

    with patch.object(startup_plan, "current_platform", _fake_platform()):
        worker = _fake_worker()
        maybe_save_startup_plan(worker, 42 * GIB)
        fp = compute_plan_fingerprint(worker.vllm_config, 0, 1)
        plan_path = Path(startup_plan._plan_path(fp))
        assert plan_path.is_file()
        assert list(plan_path.parent.glob("*.tmp")) == []

        applied = _fake_worker()
        maybe_apply_startup_plan(applied)
        assert applied.cache_config.kv_cache_memory_bytes == 42 * GIB

        # Corrupt JSON is ignored cleanly.
        plan_path.write_text("{broken", encoding="utf-8")
        corrupt_worker = _fake_worker()
        maybe_apply_startup_plan(corrupt_worker)
        assert corrupt_worker.cache_config.kv_cache_memory_bytes is None

        # Valid non-dict JSON (e.g. list) is ignored cleanly.
        plan_path.write_text("[]", encoding="utf-8")
        list_worker = _fake_worker()
        maybe_apply_startup_plan(list_worker)
        assert list_worker.cache_config.kv_cache_memory_bytes is None

        # Mismatched fingerprint inside file is rejected.
        plan_path.write_text(
            json.dumps(
                {
                    "schema": startup_plan.PLAN_SCHEMA_VERSION,
                    "fingerprint": "wrong",
                    "kv_cache_memory_bytes": 42 * GIB,
                    "free_memory_baseline": 70 * GIB,
                }
            ),
            encoding="utf-8",
        )
        mismatch_worker = _fake_worker()
        maybe_apply_startup_plan(mismatch_worker)
        assert mismatch_worker.cache_config.kv_cache_memory_bytes is None

        # Read-only cache directory degrades cleanly on save.
        ro_root = tmp_path / "ro_cache"
        ro_dir = ro_root / "startup_plan"
        ro_dir.mkdir(parents=True)
        monkeypatch.setenv("VLLM_CACHE_ROOT", str(ro_root))
        with monkeypatch.context() as mp:
            mp.setattr(
                tempfile,
                "mkstemp",
                lambda *a, **kw: (_ for _ in ()).throw(
                    PermissionError(errno.EROFS, "Read-only file system")
                ),
            )
            maybe_save_startup_plan(_fake_worker(), 42 * GIB)
        assert list(ro_dir.iterdir()) == []


def test_save_uses_the_key_the_apply_step_computed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The config can change between a boot's apply and save steps (a shared HF
    config class re-registered under another model type); the plan must land
    under the key the next boot's apply step computes."""
    monkeypatch.setenv("VLLM_ENABLE_STARTUP_PLAN", "1")
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))

    with patch.object(startup_plan, "current_platform", _fake_platform()):
        factors = {"model_type": "kimi_k3"}
        worker = _fake_worker()
        worker.vllm_config = SimpleNamespace(compile_factors=lambda: dict(factors))
        maybe_apply_startup_plan(worker)
        assert worker.cache_config.kv_cache_memory_bytes is None

        factors["model_type"] = "kimi_k31"
        maybe_save_startup_plan(worker, 42 * GIB)

        factors["model_type"] = "kimi_k3"
        next_boot = _fake_worker()
        next_boot.vllm_config = SimpleNamespace(compile_factors=lambda: dict(factors))
        maybe_apply_startup_plan(next_boot)
        assert next_boot.cache_config.kv_cache_memory_bytes == 42 * GIB


def test_plan_fingerprint_ignores_volatile_observability_and_endpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Observability, profiler, structured-output, EPLB cadence/logging, and
    volatile KV-connector ports/hostnames/engine_ids must not invalidate a
    recorded startup plan, while real memory/graph/parallel sizing knobs must."""
    from vllm.config import KVTransferConfig, VllmConfig

    with patch.object(startup_plan, "current_platform", _fake_platform()):
        base_cfg = VllmConfig()
        base_cfg.cache_config.enable_extensible_kv_cache = True
        base_cfg.parallel_config.enable_eplb = True
        base_cfg.parallel_config.eplb_config.step_interval = 3000
        base_cfg.parallel_config.eplb_config.window_size = 1000
        base_cfg.parallel_config.eplb_config.log_balancedness = False
        base_cfg.kv_transfer_config = KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "engine_id": "boot-uuid-1",
                "dsv41_max_replay_tokens_per_step": 32,
                "connectors": [
                    {
                        "kv_connector": "NixlConnector",
                        "kv_role": "kv_consumer",
                        "kv_connector_extra_config": {
                            "engine_id": "nixl-uuid-1",
                            "nixl_port": 18501,
                            "sidecar_host": "10.0.0.1",
                            "transfer_timeout": 30,
                            "num_threads": 4,
                        },
                    },
                    {
                        "kv_connector": "MooncakeStoreConnector",
                        "kv_role": "kv_both",
                        "kv_connector_extra_config": {
                            "local_hostname": "node-a:12345",
                            "metadata_server": "http://10.0.0.2:8080/metadata",
                            "master_server_address": "10.0.0.2:50051",
                            "rpc_port": 29500,
                            "custom_mem_pool": True,
                        },
                    },
                ],
            },
        )
        monkeypatch.setenv("VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS", "1")
        base_fp = compute_plan_fingerprint(base_cfg, 0, 8)

        # Mutate pure observability, profiler, structured outputs, EPLB cadence,
        # volatile KV connector ports/URLs/IDs, and cudagraph-estimate env var
        # (ignored under enable_extensible_kv_cache=True).
        mut_cfg = VllmConfig()
        mut_cfg.cache_config.enable_extensible_kv_cache = True
        mut_cfg.observability_config.jit_monitor_mode = "error"
        mut_cfg.observability_config.jit_monitor_verbose = True
        mut_cfg.observability_config.enable_logging_iteration_details = True
        mut_cfg.profiler_config.delay_iterations = 10
        mut_cfg.profiler_config.max_iterations = 50
        mut_cfg.structured_outputs_config.reasoning_parser = "deepseek_r1"
        mut_cfg.compilation_config.cudagraph_num_of_warmups = 3
        mut_cfg.parallel_config.dp_sync_interval = 99
        mut_cfg.parallel_config.dbo_decode_token_threshold = 64
        mut_cfg.parallel_config.enable_eplb = True
        mut_cfg.parallel_config.eplb_config.step_interval = 9000
        mut_cfg.parallel_config.eplb_config.window_size = 4000
        mut_cfg.parallel_config.eplb_config.log_balancedness = True
        mut_cfg.kv_transfer_config = KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "engine_id": "boot-uuid-2-different",
                "dsv41_max_replay_tokens_per_step": 32,
                "connectors": [
                    {
                        "kv_connector": "NixlConnector",
                        "kv_role": "kv_consumer",
                        "kv_connector_extra_config": {
                            "engine_id": "nixl-uuid-2",
                            "nixl_port": 29999,
                            "sidecar_host": "10.9.9.9",
                            "transfer_timeout": 120,
                            "num_threads": 16,
                        },
                    },
                    {
                        "kv_connector": "MooncakeStoreConnector",
                        "kv_role": "kv_both",
                        "kv_connector_extra_config": {
                            "local_hostname": "node-b:54321",
                            "metadata_server": "http://10.9.9.8:9090/metadata",
                            "master_server_address": "10.9.9.8:60051",
                            "rpc_port": 39500,
                            "custom_mem_pool": True,
                        },
                    },
                ],
            },
        )
        monkeypatch.setenv("VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS", "0")
        assert compute_plan_fingerprint(mut_cfg, 0, 8) == base_fp

        # Real memory/sizing changes MUST invalidate the fingerprint:
        # 1) EPLB redundant experts count
        eplb_size_cfg = VllmConfig()
        eplb_size_cfg.cache_config.enable_extensible_kv_cache = True
        eplb_size_cfg.parallel_config.enable_eplb = True
        eplb_size_cfg.parallel_config.eplb_config.num_redundant_experts = 32
        eplb_size_cfg.kv_transfer_config = base_cfg.kv_transfer_config
        assert compute_plan_fingerprint(eplb_size_cfg, 0, 8) != base_fp

        # 2) EPLB step_interval crossing static CoW threshold (>= 100_000)
        eplb_static_cfg = VllmConfig()
        eplb_static_cfg.cache_config.enable_extensible_kv_cache = True
        eplb_static_cfg.parallel_config.enable_eplb = True
        eplb_static_cfg.parallel_config.eplb_config.step_interval = 100_000
        eplb_static_cfg.kv_transfer_config = base_cfg.kv_transfer_config
        assert compute_plan_fingerprint(eplb_static_cfg, 0, 8) != base_fp

        # 3) DSv4.1 replay token budget in kv_connector_extra_config
        replay_cfg = VllmConfig()
        replay_cfg.cache_config.enable_extensible_kv_cache = True
        replay_cfg.parallel_config.enable_eplb = True
        replay_cfg.parallel_config.eplb_config.step_interval = 3000
        replay_cfg.kv_transfer_config = KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                **base_cfg.kv_transfer_config.kv_connector_extra_config,
                "dsv41_max_replay_tokens_per_step": 64,
            },
        )
        assert compute_plan_fingerprint(replay_cfg, 0, 8) != base_fp

        # 4) CUDA graph capture sizes / batch / utilization bounds
        cg_cfg = VllmConfig()
        cg_cfg.cache_config.enable_extensible_kv_cache = True
        cg_cfg.compilation_config.cudagraph_capture_sizes = [1, 2, 4, 8]
        cg_cfg.parallel_config.enable_eplb = True
        cg_cfg.parallel_config.eplb_config.step_interval = 3000
        cg_cfg.kv_transfer_config = base_cfg.kv_transfer_config
        assert compute_plan_fingerprint(cg_cfg, 0, 8) != base_fp
