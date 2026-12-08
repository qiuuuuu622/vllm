# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for DSpark draft model weight cache integration."""

from __future__ import annotations

import types
from dataclasses import replace
from typing import Any, cast

import torch
from torch import nn

from vllm.config.attention import AttentionConfig
from vllm.config.cache import CacheConfig
from vllm.config.kernel import KernelConfig
from vllm.config.load import LoadConfig
from vllm.config.parallel import ParallelConfig
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.model_executor.model_loader.weight_cache.daemon import (
    get_draft_daemon_config,
)
from vllm.model_executor.model_loader.weight_cache.utils import (
    build_weight_cache_key,
    is_draft_model_cacheable,
)
from vllm.model_executor.utils import weights_already_processed
from vllm.models.deepseek_v41.nvidia.dspark import (
    DSparkDeepseekV4ForCausalLM,
    DSparkDeepseekV4Model,
)
from vllm.models.deepseek_v41.nvidia.ops.fused_markov import FusedMarkovSampler
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.eagle.config import EagleSpeculatorConfig


def _make_dspark_spec_config(
    *,
    target_tp: int = 8,
    draft_tp: int = 8,
    has_draft_model: bool = True,
    kv_cache_dtype: str | None = "fp8_ds_mla",
) -> types.SimpleNamespace:
    target_pc = ParallelConfig(tensor_parallel_size=target_tp)
    draft_pc = ParallelConfig(tensor_parallel_size=draft_tp)
    draft_model_config = (
        types.SimpleNamespace(
            model="fake/dsv41",
            dtype=torch.bfloat16,
            quantization="modelopt",
            quantization_config=None,
            revision=None,
            multimodal_config=None,
            is_moe=True,
            hf_config=types.SimpleNamespace(
                model_type="deepseek_v41",
                architectures=["DSparkDeepseekV4ForCausalLM"],
                quantization_config={"quant_method": "modelopt"},
            ),
            hf_text_config=types.SimpleNamespace(
                rope_parameters={"rope_theta": 10000},
                max_position_embeddings=131072,
            ),
        )
        if has_draft_model
        else None
    )
    spec = types.SimpleNamespace(
        speculator_config=object.__new__(DSparkSpeculatorConfig),
        draft_model_config=draft_model_config,
        target_parallel_config=target_pc,
        draft_parallel_config=draft_pc,
        draft_tensor_parallel_size=draft_tp,
        draft_load_config=None,
        attention_backend=None,
        kv_cache_dtype=kv_cache_dtype,
        draft_enable_eplb=False,
        apply_draft_overrides=lambda cfg: cfg,
    )
    return spec


def test_is_draft_model_cacheable_for_eagle_and_dspark() -> None:
    assert is_draft_model_cacheable(None) is False

    eagle = types.SimpleNamespace(
        speculator_config=object.__new__(EagleSpeculatorConfig),
        draft_model_config=object(),
    )
    assert is_draft_model_cacheable(eagle) is True

    # DSpark with matching TP is cacheable.
    assert (
        is_draft_model_cacheable(_make_dspark_spec_config(target_tp=8, draft_tp=8))
        is True
    )
    # DSpark with mismatched TP falls back to disk loading.
    assert (
        is_draft_model_cacheable(_make_dspark_spec_config(target_tp=8, draft_tp=1))
        is False
    )
    # DSpark without draft model config is not cacheable.
    assert (
        is_draft_model_cacheable(_make_dspark_spec_config(has_draft_model=False))
        is False
    )
    # Unrelated speculator method is not cacheable.
    other = types.SimpleNamespace(
        speculator_config=object(),
        draft_model_config=object(),
    )
    assert is_draft_model_cacheable(other) is False


def test_get_draft_load_config_routes_dspark_to_ipc_cache() -> None:
    spec_ok = _make_dspark_spec_config(target_tp=8, draft_tp=8)
    vllm_cfg = types.SimpleNamespace(
        speculative_config=spec_ok,
        load_config=LoadConfig(
            load_format="ipc_cache", model_loader_extra_config={"socket_dir": "/tmp/wc"}
        ),
    )
    draft_load = get_draft_load_config(vllm_cfg)
    assert draft_load.load_format == "ipc_cache"
    assert draft_load.model_loader_extra_config == {
        "socket_dir": "/tmp/wc",
        "is_draft": True,
    }

    # Mismatched TP falls back to auto (disk).
    spec_mismatch = _make_dspark_spec_config(target_tp=8, draft_tp=1)
    vllm_cfg_mismatch = types.SimpleNamespace(
        speculative_config=spec_mismatch,
        load_config=vllm_cfg.load_config,
    )
    fallback_load = get_draft_load_config(vllm_cfg_mismatch)
    assert fallback_load.load_format == "auto"
    assert fallback_load.model_loader_extra_config == {}


def test_get_draft_daemon_config_matches_engine_dspark_cache_key(monkeypatch) -> None:
    import vllm.model_executor.models.qwen3_dflash as dflash_mod
    import vllm.model_executor.models.utils as model_utils_mod
    from vllm.v1.worker.gpu.spec_decode.dspark.utils import (
        build_dspark_draft_vllm_config,
    )

    fake_draft_quant = object()
    monkeypatch.setattr(dflash_mod, "dflash_has_any_non_causal", lambda cfg: True)
    monkeypatch.setattr(
        model_utils_mod, "get_draft_quant_config", lambda cfg: fake_draft_quant
    )

    spec = _make_dspark_spec_config(
        target_tp=8, draft_tp=8, kv_cache_dtype="fp8_ds_mla"
    )

    # Build a lightweight dataclass mimicking VllmConfig for replace().
    from dataclasses import dataclass

    @dataclass
    class _FakeVllmConfig:
        model_config: object
        parallel_config: ParallelConfig
        attention_config: AttentionConfig
        cache_config: CacheConfig
        load_config: LoadConfig
        kernel_config: KernelConfig
        speculative_config: object
        engram_config: object = None
        quant_config: object = None

    target_model_cfg = types.SimpleNamespace(is_moe=True)
    daemon_base_cfg = _FakeVllmConfig(
        model_config=target_model_cfg,
        parallel_config=ParallelConfig(
            tensor_parallel_size=8, pipeline_parallel_size=2, rank=11
        ),
        attention_config=AttentionConfig(),
        cache_config=CacheConfig(cache_dtype="auto"),
        load_config=LoadConfig(load_format="auto"),
        kernel_config=KernelConfig(),
        speculative_config=spec,
    )
    engine_base_cfg = replace(
        daemon_base_cfg,
        load_config=LoadConfig(load_format="ipc_cache"),
    )

    daemon_draft_cfg = get_draft_daemon_config(daemon_base_cfg)
    engine_draft_cfg = build_dspark_draft_vllm_config(engine_base_cfg)

    assert daemon_draft_cfg is not None
    # Daemon keeps its disk load_config and target PP size (for daemon_serves_model).
    assert daemon_draft_cfg.load_config.load_format == "auto"
    assert daemon_draft_cfg.parallel_config.pipeline_parallel_size == 2
    assert daemon_draft_cfg.quant_config is fake_draft_quant
    assert daemon_draft_cfg.attention_config.use_non_causal is True
    assert daemon_draft_cfg.cache_config.cache_dtype == "fp8_ds_mla"
    # Engine routes draft through ipc_cache with is_draft=True and pp=1.
    assert engine_draft_cfg.load_config.load_format == "ipc_cache"
    assert engine_draft_cfg.load_config.model_loader_extra_config["is_draft"] is True
    assert engine_draft_cfg.parallel_config.pipeline_parallel_size == 1

    # Fingerprints produced by daemon and engine must match identically.
    daemon_key = build_weight_cache_key(
        daemon_draft_cfg, spec.draft_model_config, is_draft=True
    )
    engine_key = build_weight_cache_key(
        engine_draft_cfg, spec.draft_model_config, is_draft=True
    )
    assert daemon_key == engine_key


def test_dspark_model_and_fused_markov_materialize_meta_buffers(monkeypatch) -> None:
    import vllm.models.deepseek_v41.nvidia.dspark as dspark_mod
    import vllm.models.deepseek_v41.nvidia.ops.fused_markov as fused_markov_mod

    monkeypatch.setattr(
        fused_markov_mod,
        "triton",
        types.SimpleNamespace(
            cdiv=lambda a, b: (a + b - 1) // b,
            next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
        ),
    )

    # 1. DSparkDeepseekV4Model materializes topk_indices_buffer in place.
    inner = object.__new__(DSparkDeepseekV4Model)
    nn.Module.__init__(inner)
    inner.dummy = nn.Parameter(torch.zeros(4), requires_grad=False)
    inner.topk_indices_buffer = torch.empty((16, 8), dtype=torch.int32, device="meta")
    shared_ref = inner.topk_indices_buffer

    inner.process_weights_after_loading()
    assert not inner.topk_indices_buffer.is_meta
    assert not shared_ref.is_meta
    assert shared_ref is inner.topk_indices_buffer

    # 2. DSparkDeepseekV4ForCausalLM materializes FusedMarkovSampler scratch
    # tensors and skips drop_checkpoint_cache when pre-processed.
    with torch.device("meta"):
        sampler = FusedMarkovSampler(
            max_num_reqs=4,
            vocab_size=4096,
            rank=64,
            dtype=torch.bfloat16,
            num_steps=3,
        )
    assert sampler.markov_embed.is_meta
    assert sampler.partial_max.is_meta
    assert sampler.partial_sum.is_meta
    assert sampler.step_embeds.is_meta

    outer: Any = object.__new__(cast(Any, DSparkDeepseekV4ForCausalLM))
    nn.Module.__init__(outer)
    outer.model = inner
    outer.sample_sequential = sampler
    outer.vllm_config = types.SimpleNamespace(
        engram_config=types.SimpleNamespace(use_thp=True)
    )
    monkeypatch.setattr(
        dspark_mod,
        "drop_checkpoint_cache",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("drop_checkpoint_cache must not run when pre-processed")
        ),
    )

    with weights_already_processed():
        outer.process_weights_after_loading()

    assert not sampler.markov_embed.is_meta
    assert not sampler.partial_max.is_meta
    assert not sampler.partial_sum.is_meta
    assert not sampler.step_embeds.is_meta
    assert sampler.markov_embed.device == torch.device("cpu")


def test_draft_key_survives_target_kv_cache_dtype_canonicalization() -> None:
    from vllm.config import CacheConfig, replace

    def _make_vllm_config(cache_config: CacheConfig) -> Any:
        hf_config = types.SimpleNamespace(
            model_type="deepseek_v41",
            architectures=["DSparkV41DraftModel"],
            quantization_config={"quant_method": "deepseek_v4_fp8"},
        )
        model_config = types.SimpleNamespace(
            model="/fake/model",
            dtype=torch.bfloat16,
            quantization="deepseek_v4_fp8",
            quantization_config=None,
            hf_config=hf_config,
            hf_text_config=hf_config,
            revision=None,
            multimodal_config=None,
            is_moe=True,
        )
        return (
            types.SimpleNamespace(
                model_config=model_config,
                parallel_config=types.SimpleNamespace(
                    tensor_parallel_size=8,
                    pipeline_parallel_size=1,
                    data_parallel_size=1,
                    data_parallel_rank=0,
                    rank=0,
                    enable_expert_parallel=False,
                    expert_placement_strategy="linear",
                ),
                cache_config=cache_config,
                kernel_config=None,
                engram_config=types.SimpleNamespace(
                    cpu_offload=True, embedding_across_dp=False
                ),
                attention_config=types.SimpleNamespace(indexer_kv_dtype="fp8"),
            ),
            model_config,
        )

    # Separate draft daemon fingerprints before any model mutates cache_dtype.
    daemon_cc = CacheConfig(cache_dtype="fp8")
    daemon_vc, draft_mc = _make_vllm_config(daemon_cc)
    daemon_key = build_weight_cache_key(daemon_vc, draft_mc, is_draft=True)

    # Engine worker fingerprints target first, then DeepseekV4Attention mutates
    # shared cache_config.cache_dtype in place ("fp8" -> "fp8_ds_mla").
    engine_cc = CacheConfig(cache_dtype="fp8")
    engine_vc, target_mc = _make_vllm_config(engine_cc)
    build_weight_cache_key(engine_vc, target_mc, is_draft=False)
    engine_cc.cache_dtype = "fp8_ds_mla"

    # Draft sharing engine_cc still resolves the pre-load "fp8" key.
    engine_draft_key = build_weight_cache_key(engine_vc, draft_mc, is_draft=True)
    assert engine_draft_key == daemon_key
    assert engine_draft_key.kv_cache_dtype == "fp8"

    # An explicit draft kv_cache_dtype override creates a distinct CacheConfig
    # and must still take effect.
    override_cc = replace(engine_cc, cache_dtype="auto")
    override_vc, _ = _make_vllm_config(override_cc)
    override_key = build_weight_cache_key(override_vc, draft_mc, is_draft=True)
    assert override_key.kv_cache_dtype == "auto"


def test_materialize_remaining_meta_tensors_handles_plain_attributes() -> None:
    from vllm.model_executor.model_loader.utils import (
        _materialize_remaining_meta_tensors,
    )

    class _Child(nn.Module):
        def __init__(self, shared: torch.Tensor) -> None:
            super().__init__()
            self.kv_cache = torch.tensor([])
            self.shared_buf = shared

    class _Parent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.shared_buf = torch.empty((4, 8), dtype=torch.int32)
            self.child_a = _Child(self.shared_buf)
            self.child_b = _Child(self.shared_buf)

    with torch.device("meta"):
        model = _Parent()

    assert model.child_a.kv_cache.is_meta
    assert model.shared_buf.is_meta
    assert model.child_a.shared_buf is model.shared_buf
    assert model.child_b.shared_buf is model.shared_buf

    _materialize_remaining_meta_tensors(model, torch.device("cpu"))

    assert not model.child_a.kv_cache.is_meta
    assert model.child_a.kv_cache.device == torch.device("cpu")
    assert model.child_a.kv_cache.numel() == 0
    assert not model.child_b.kv_cache.is_meta
    assert not model.shared_buf.is_meta
    assert model.shared_buf.device == torch.device("cpu")
    assert model.child_a.shared_buf is model.shared_buf
    assert model.child_b.shared_buf is model.shared_buf


def test_daemon_prune_watchers_uses_poll_for_high_fds(monkeypatch) -> None:
    import select

    from vllm.model_executor.model_loader.weight_cache.daemon import WeightCacheDaemon

    class _FakeWatcher:
        def __init__(self, fd: int, events: list[tuple[int, int]]) -> None:
            self._fd = fd
            self._events = events
            self.closed = False

        def fileno(self) -> int:
            return self._fd

        def close(self) -> None:
            self.closed = True

    class _FakePoll:
        def __init__(self) -> None:
            self._registered: list[_FakeWatcher] = []

        def register(self, watcher: _FakeWatcher, mask: int) -> None:
            self._registered.append(watcher)

        def poll(self, timeout: int) -> list[tuple[int, int]]:
            return self._registered[0]._events

    monkeypatch.setattr(select, "poll", _FakePoll)
    monkeypatch.setattr(
        select,
        "select",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            ValueError("filedescriptor out of range in select()")
        ),
    )

    daemon = WeightCacheDaemon.__new__(WeightCacheDaemon)
    alive_watcher = _FakeWatcher(2048, [])
    closed_watcher = _FakeWatcher(2049, [(2049, select.POLLHUP)])
    daemon._watchers = cast(Any, [alive_watcher, closed_watcher])

    daemon._prune_watchers()

    assert alive_watcher.closed is False
    assert closed_watcher.closed is True
    assert daemon._watchers == cast(Any, [alive_watcher])
