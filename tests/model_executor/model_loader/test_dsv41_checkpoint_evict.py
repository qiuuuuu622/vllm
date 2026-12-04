# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for DSv4.1 checkpoint page-cache eviction guards."""

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from torch import nn

import vllm.envs as envs
from vllm.model_executor.utils import weights_already_processed
from vllm.models.deepseek_v41.nvidia import dspark as dspark_mod
from vllm.models.deepseek_v41.nvidia import model as dsv41_model_mod
from vllm.models.deepseek_v41.nvidia.dspark_checkpoint import (
    is_dspark_checkpoint_weight,
)


def _make_vllm_config(
    *,
    load_format: str = "auto",
    model_path: str = "/fake/model",
    dp_shared_memory: bool = False,
    pipeline_parallel_size: int = 1,
    lora_config: Any = None,
) -> Any:
    return SimpleNamespace(
        model_config=SimpleNamespace(
            model=model_path,
            model_weights=None,
            revision=None,
        ),
        load_config=SimpleNamespace(
            load_format=load_format,
            download_dir=None,
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pipeline_parallel_size,
            enable_elastic_ep=False,
        ),
        engram_config=SimpleNamespace(
            use_thp=True,
            dp_shared_memory=dp_shared_memory,
        ),
        lora_config=lora_config,
    )


def test_snapshot_root_prefix():
    assert dsv41_model_mod._snapshot_root_prefix("model") == ""
    assert dsv41_model_mod._snapshot_root_prefix("language_model.model") == ""
    assert dsv41_model_mod._snapshot_root_prefix("outer.model") == "outer"
    assert (
        dsv41_model_mod._snapshot_root_prefix("outer.language_model.model") == "outer"
    )
    assert dsv41_model_mod._snapshot_root_prefix("custom") == "custom"


def test_should_drop_checkpoint_cache_before_init_guards(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_WEIGHT_SNAPSHOT_DIR", None)
    cfg = _make_vllm_config(load_format="auto")
    assert dsv41_model_mod._should_drop_checkpoint_cache_before_init(cfg, "model")

    with weights_already_processed():
        assert not dsv41_model_mod._should_drop_checkpoint_cache_before_init(
            cfg, "model"
        )

    for load_format in ("preload", "dummy", "none", "ipc_cache", "peer_cache"):
        no_disk_cfg = _make_vllm_config(load_format=load_format)
        assert not dsv41_model_mod._should_drop_checkpoint_cache_before_init(
            no_disk_cfg, "model"
        )


@pytest.mark.parametrize(
    ("manifest_key", "all_ranks_hit", "expected_should_drop"),
    [
        ("expectedkey", True, False),
        ("stalekey", True, True),
        ("expectedkey", False, True),
    ],
)
def test_should_drop_checkpoint_cache_skips_only_on_matching_snapshot_hit(
    tmp_path, monkeypatch, manifest_key, all_ranks_hit, expected_should_drop
):
    from vllm.distributed import parallel_state
    from vllm.distributed import utils as dist_utils
    from vllm.model_executor.model_loader import weight_snapshot, weight_snapshot_key

    target_dir = tmp_path / "target"
    target_dir.mkdir()
    manifest_file = target_dir / f"{manifest_key}-layout1234-rank0.json"
    manifest_file.write_text("{}")

    monkeypatch.setattr(envs, "VLLM_WEIGHT_SNAPSHOT_DIR", str(tmp_path))
    monkeypatch.setattr(dsv41_model_mod.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        parallel_state,
        "get_world_group",
        lambda: SimpleNamespace(rank=0, cpu_group="fake_cpu_group"),
    )
    monkeypatch.setattr(
        dsv41_model_mod,
        "get_tp_group",
        lambda: SimpleNamespace(world_size=8),
    )

    seen_identity_args: list[tuple[Any, ...]] = []

    def fake_snapshot_identity(config, model_config, source, role, prefix, tp_size):
        seen_identity_args.append((source, role, prefix, tp_size))
        return {"k": "v"}

    monkeypatch.setattr(
        weight_snapshot_key, "snapshot_identity", fake_snapshot_identity
    )
    monkeypatch.setattr(weight_snapshot_key, "identity_key", lambda _: "expectedkey")
    monkeypatch.setattr(
        weight_snapshot,
        "_usable_manifest",
        lambda path: object() if path == manifest_file else None,
    )

    reduced_values: list[int] = []

    def fake_all_reduce_int(group, value, *args, **kwargs):
        assert group == "fake_cpu_group"
        reduced_values.append(value)
        return value if all_ranks_hit else 0

    monkeypatch.setattr(dist_utils, "all_reduce_int", fake_all_reduce_int)

    cfg = _make_vllm_config(load_format="auto", model_path="/ckpt/dsv41")
    should_drop = dsv41_model_mod._should_drop_checkpoint_cache_before_init(
        cfg, "language_model.model"
    )
    assert should_drop is expected_should_drop
    assert seen_identity_args == [("/ckpt/dsv41", "target", "", 8)]
    assert reduced_values == [1 if manifest_key == "expectedkey" else 0]


def test_dspark_process_weights_evicts_only_dspark_shards(monkeypatch):
    """DSpark post-load eviction passes `only_weights=is_dspark_checkpoint_weight`."""
    outer: Any = object.__new__(cast(Any, dspark_mod.DSparkDeepseekV4ForCausalLM))
    nn.Module.__init__(outer)
    outer.sample_sequential = None
    outer.draft_model_config = SimpleNamespace(revision="rev-1")
    outer.vllm_config = SimpleNamespace(
        engram_config=SimpleNamespace(use_thp=True),
        load_config=SimpleNamespace(download_dir="/tmp/dl"),
    )

    monkeypatch.setattr(
        dspark_mod,
        "shared_dspark_checkpoint",
        lambda cfg: "/shared/dsv41-ckpt",
    )

    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    monkeypatch.setattr(
        dspark_mod,
        "drop_checkpoint_cache",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )

    outer.process_weights_after_loading()
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args == ("/shared/dsv41-ckpt",)
    assert kwargs["revision"] == "rev-1"
    assert kwargs["cache_dir"] == "/tmp/dl"
    assert kwargs["only_weights"] is is_dspark_checkpoint_weight
