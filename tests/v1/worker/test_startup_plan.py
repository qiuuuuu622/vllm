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
