# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from tests.v1.core.utils import new_kv_cache_group
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVTransferConfig,
    ParallelConfig,
    VllmConfig,
)
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.engine.core import EngineCore
from vllm.v1.executor.abstract import Executor
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.worker.worker_base import WorkerBase

pytestmark = pytest.mark.cpu_test

BASE_BLOCK_SIZE = 1536
DCP_WORLD_SIZE = 8


@pytest.mark.parametrize("interleave,expected", [(None, 16), (8, 8)])
def test_global_layout_finalizes_worker_interleave_before_profiling(
    interleave, expected
):
    """Workers with different local blocks must use the global interleave."""
    config = VllmConfig(
        cache_config=CacheConfig(block_size=64, enable_extensible_kv_cache=False),
        device_config=DeviceConfig(device="cpu"),
        parallel_config=ParallelConfig(
            tensor_parallel_size=2,
            decode_context_parallel_size=2,
            distributed_executor_backend="mp",
            cp_kv_cache_interleave_size=interleave or 1,
            _allow_auto_resolve_cp_interleave_size=interleave is None,
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="NixlConnector", kv_role="kv_both"
        ),
    )
    config.model_config = SimpleNamespace(supports_kv_cache_grouping=False)
    config.cache_config.kv_cache_layout = "BLHNC"
    workers = []
    specs = []
    for i, block_size in enumerate((16, 64)):
        worker = object.__new__(WorkerBase)
        worker.vllm_config = deepcopy(config)
        worker.vllm_config.cache_config.kv_cache_layout = None
        workers.append(worker)
        spec = AttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=64, dtype=torch.float16
        )
        specs.append({f"layer{i}": FullAttentionManager.layer_config(spec)})
    parallel_configs = [config.parallel_config] + [
        worker.vllm_config.parallel_config for worker in workers
    ]

    class ProfilingStarted(Exception):
        pass

    class LocalExecutor:
        set_kv_cache_layout = Executor.set_kv_cache_layout

        def get_kv_cache_layer_configs(self):
            return specs

        def get_supported_kv_cache_layouts(self):
            return [["BLHNC"] for _ in workers]

        def collective_rpc(self, method, args):
            for worker in workers:
                getattr(worker, method)(*args)

        def determine_available_memory(self):
            assert all(
                parallel.cp_kv_cache_interleave_size == expected
                for parallel in parallel_configs
            )
            assert all(
                worker.vllm_config.cache_config.kv_cache_layout == "BLHNC"
                for worker in workers
            )
            raise ProfilingStarted

    engine = object.__new__(EngineCore)
    engine.model_executor = LocalExecutor()
    with pytest.raises(ProfilingStarted):
        engine._initialize_kv_caches(config)


def _make_engine_core_with_dcp_manager() -> tuple[EngineCore, KVCacheManager]:
    mla_spec = MLAAttentionSpec(
        block_size=BASE_BLOCK_SIZE,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
    )
    mamba_spec = MambaSpec(
        block_size=BASE_BLOCK_SIZE,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
    )
    config = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(["mla"], mla_spec),
            new_kv_cache_group(
                ["mamba"], mamba_spec, MambaManager.config(enable_prefix_caching=True)
            ),
        ],
    )
    manager = KVCacheManager(
        config,
        max_model_len=BASE_BLOCK_SIZE * DCP_WORLD_SIZE * 2,
        scheduler_block_size=BASE_BLOCK_SIZE * DCP_WORLD_SIZE,
        hash_block_size=BASE_BLOCK_SIZE,
        dcp_world_size=DCP_WORLD_SIZE,
    )
    scheduler = SimpleNamespace(kv_cache_config=config, kv_cache_manager=manager)
    engine_core = object.__new__(EngineCore)
    engine_core.scheduler = scheduler
    return engine_core, manager


def test_kv_cache_group_metadata_uses_effective_dcp_block_sizes() -> None:
    engine_core, manager = _make_engine_core_with_dcp_manager()

    metadata = engine_core.get_kv_cache_group_metadata()

    # DCP scales attention blocks but does not scale replicated Mamba state.
    assert [item["block_size"] for item in metadata] == [12288, 1536]
    assert [item["kind"] for item in metadata] == ["mla_attention", "mamba"]

    managers = manager.coordinator.single_type_managers
    assert [item["block_size"] for item in metadata] == [
        manager.block_size for manager in managers
    ]


def test_post_load_kv_cache_updates_sync_detached_draft_configs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import copy
    from dataclasses import dataclass, field
    from functools import partial
    from typing import Any, cast

    import torch.nn as nn

    from vllm.config import (
        CompilationConfig,
        EPLBConfig,
        SpeculativeConfig,
        get_current_vllm_config,
        replace,
        set_current_vllm_config,
    )
    from vllm.platforms import current_platform
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.spec_decode import speculator as spec_mod
    from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(current_platform, "supports_eplb", lambda: True)

    @dataclass
    class _TestVllmConfig:
        cache_config: CacheConfig
        parallel_config: ParallelConfig
        model_config: Any = field(
            default_factory=lambda: SimpleNamespace(supports_multimodal_inputs=False)
        )
        compilation_config: CompilationConfig = field(default_factory=CompilationConfig)

    target_parallel = ParallelConfig(
        tensor_parallel_size=8,
        decode_context_parallel_size=8,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(num_redundant_experts=16),
        distributed_executor_backend="mp",
    )
    worker_config = _TestVllmConfig(
        cache_config=CacheConfig(block_size=64, enable_extensible_kv_cache=False),
        parallel_config=target_parallel,
    )
    spec = SimpleNamespace(
        moe_backend=None,
        attention_backend=None,
        kv_cache_dtype="fp8_e4m3",
        draft_enable_eplb=False,
        resolved_draft_num_redundant_experts=None,
    )
    spec.apply_draft_eplb_overrides = partial(
        SpeculativeConfig.apply_draft_eplb_overrides, spec
    )
    spec.apply_draft_overrides = partial(SpeculativeConfig.apply_draft_overrides, spec)

    class _DraftIndexerModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            cfg = get_current_vllm_config()
            self._vllm_config = cfg
            self._parallel_config = cfg.parallel_config

    class _DummySpeculator(DraftModelSpeculator):
        def init_cudagraph_manager(self, cudagraph_mode) -> None:
            pass

        def capture(self) -> None:
            pass

        def propose(self, *args, **kwargs):
            raise NotImplementedError

        def _validate_local_argmax_reduction(self) -> None:
            pass

        def _resolve_vocab_shard_info(self, target_model: nn.Module):
            return None

        def load_draft_model(
            self, target_model: nn.Module, target_attn_layer_names: set[str]
        ) -> nn.Module:
            # Simulate eagle/dspark/dflash loading with a detached draft config.
            draft_cfg = spec.apply_draft_overrides(self.vllm_config)
            with set_current_vllm_config(draft_cfg):
                return _DraftIndexerModule()

    # Speculator also holds a detached DCP=8 self.vllm_config (as DFlash/DSpark do).
    spec_vllm_config = copy.copy(worker_config)
    spec_vllm_config.parallel_config = replace(
        worker_config.parallel_config,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=8,
    )
    spec_cfg = cast(VllmConfig, spec_vllm_config)

    speculator = object.__new__(_DummySpeculator)
    speculator.vllm_config = spec_cfg
    speculator.speculative_config = cast(SpeculativeConfig, spec)
    speculator._draft_vllm_configs = [spec_cfg]
    speculator.use_draft_logits = False
    speculator.use_acceptance_estimator = False

    monkeypatch.setattr(spec_mod, "get_layers_from_vllm_config", lambda *a, **kw: {})
    monkeypatch.setattr(spec_mod, "supports_multimodal_embeddings", lambda _: False)

    speculator.load_model(nn.Module())
    draft_mod = speculator.model
    assert isinstance(draft_mod, _DraftIndexerModule)
    assert draft_mod._parallel_config is not worker_config.parallel_config
    assert draft_mod._vllm_config.cache_config is not worker_config.cache_config
    assert draft_mod._parallel_config.cp_kv_cache_interleave_size == 1
    assert draft_mod._vllm_config.cache_config.kv_cache_layout is None
    assert draft_mod._vllm_config.cache_config.mamba_block_size is None

    runner = object.__new__(GPUModelRunner)
    runner.cp_interleave = 1
    runner.speculator = speculator

    worker = object.__new__(WorkerBase)
    worker.vllm_config = cast(VllmConfig, worker_config)
    worker.model_runner = runner

    worker.set_mamba_block_size(128)
    worker.set_kv_cache_layout("BLHNC", 64)

    # Worker, runner, speculator attn config, and detached draft module all sync.
    assert worker.vllm_config.parallel_config.cp_kv_cache_interleave_size == 64
    assert runner.cp_interleave == 64
    assert draft_mod._parallel_config.cp_kv_cache_interleave_size == 64
    assert not draft_mod._parallel_config.enable_eplb
    assert worker.vllm_config.parallel_config.enable_eplb
    assert draft_mod._vllm_config.cache_config.kv_cache_layout == "BLHNC"
    assert draft_mod._vllm_config.cache_config.cache_dtype == "fp8_e4m3"
    assert draft_mod._vllm_config.cache_config.mamba_block_size == 128
    assert speculator.attn_vllm_config.parallel_config.cp_kv_cache_interleave_size == 64
    assert speculator.attn_vllm_config.cache_config.kv_cache_layout == "BLHNC"


def test_non_dcp_draft_config_keeps_interleave_1_while_syncing_layout() -> None:
    import torch.nn as nn

    from vllm.config import replace
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

    class _DummySpeculator(DraftModelSpeculator):
        _draft_vllm_config: VllmConfig

        def init_cudagraph_manager(self, cudagraph_mode) -> None:
            pass

        def capture(self) -> None:
            pass

        def propose(self, *args, **kwargs):
            raise NotImplementedError

        def load_draft_model(
            self, target_model: nn.Module, target_attn_layer_names: set[str]
        ) -> nn.Module:
            return nn.Module()

    worker_config = VllmConfig(
        cache_config=CacheConfig(block_size=64, enable_extensible_kv_cache=False),
        device_config=DeviceConfig(device="cpu"),
        parallel_config=ParallelConfig(
            tensor_parallel_size=8,
            decode_context_parallel_size=8,
            distributed_executor_backend="mp",
        ),
    )
    # Replicated non-DCP draft (e.g., StandaloneAR or DFlash with draft_dcp=1).
    draft_config = VllmConfig(
        cache_config=replace(worker_config.cache_config, cache_dtype="fp8_e4m3"),
        device_config=DeviceConfig(device="cpu"),
        parallel_config=ParallelConfig(
            tensor_parallel_size=1,
            decode_context_parallel_size=1,
            distributed_executor_backend="mp",
        ),
    )

    speculator = object.__new__(_DummySpeculator)
    speculator.vllm_config = worker_config
    speculator._draft_vllm_config = draft_config
    speculator._draft_vllm_configs = [worker_config, draft_config]

    runner = object.__new__(GPUModelRunner)
    runner.cp_interleave = 1
    runner.speculator = speculator

    worker = object.__new__(WorkerBase)
    worker.vllm_config = worker_config
    worker.model_runner = runner

    worker.set_mamba_block_size(256)
    worker.set_kv_cache_layout("BLHNC", 64)

    assert worker.vllm_config.parallel_config.cp_kv_cache_interleave_size == 64
    assert draft_config.cache_config.kv_cache_layout == "BLHNC"
    assert draft_config.cache_config.mamba_block_size == 256
    assert draft_config.parallel_config.cp_kv_cache_interleave_size == 1


def test_initialize_from_config_syncs_layout_to_detached_draft_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext
    from typing import cast

    import torch.nn as nn

    from vllm.config import ModelConfig, replace
    from vllm.v1.worker import gpu_worker
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
    from vllm.v1.worker.gpu_worker import Worker

    class _DummySpeculator(DraftModelSpeculator):
        def init_cudagraph_manager(self, cudagraph_mode) -> None:
            pass

        def capture(self) -> None:
            pass

        def propose(self, *args, **kwargs):
            raise NotImplementedError

        def load_draft_model(
            self, target_model: nn.Module, target_attn_layer_names: set[str]
        ) -> nn.Module:
            return nn.Module()

    worker_config = VllmConfig(
        cache_config=CacheConfig(block_size=64, enable_extensible_kv_cache=False),
        device_config=DeviceConfig(device="cpu"),
        parallel_config=ParallelConfig(
            tensor_parallel_size=8,
            decode_context_parallel_size=8,
            cp_kv_cache_interleave_size=64,
            distributed_executor_backend="mp",
        ),
    )
    draft_config = VllmConfig(
        cache_config=replace(worker_config.cache_config, cache_dtype="fp8_e4m3"),
        device_config=DeviceConfig(device="cpu"),
        parallel_config=replace(
            worker_config.parallel_config, cp_kv_cache_interleave_size=1
        ),
    )

    speculator = object.__new__(_DummySpeculator)
    speculator.vllm_config = worker_config
    speculator._draft_vllm_configs = [worker_config, draft_config]

    runner = object.__new__(GPUModelRunner)
    runner.cp_interleave = 1
    runner.speculator = speculator
    monkeypatch.setattr(runner, "initialize_kv_cache", lambda *a, **kw: None)

    worker = object.__new__(Worker)
    worker.vllm_config = worker_config
    worker.cache_config = worker_config.cache_config
    worker.parallel_config = worker_config.parallel_config
    worker.model_config = cast(
        ModelConfig, SimpleNamespace(enable_return_routed_experts=False)
    )
    worker.model_runner = runner
    monkeypatch.setattr(
        worker, "_maybe_get_memory_pool_context", lambda tag: nullcontext()
    )

    monkeypatch.setattr(
        gpu_worker, "ensure_kv_transfer_initialized", lambda *a, **kw: None
    )
    monkeypatch.setattr(gpu_worker, "has_kv_transfer_group", lambda: False)

    kv_cache_config = cast(
        KVCacheConfig,
        SimpleNamespace(
            num_blocks=16,
            kv_cache_layout="BLHNC",
            needs_kv_cache_zeroing=False,
            hash_block_size=64,
            cache_hit_alignment_tokens=64,
        ),
    )
    worker.initialize_from_config(kv_cache_config)

    assert draft_config.cache_config.kv_cache_layout == "BLHNC"
    assert draft_config.parallel_config.cp_kv_cache_interleave_size == 64
    assert runner.cp_interleave == 64
