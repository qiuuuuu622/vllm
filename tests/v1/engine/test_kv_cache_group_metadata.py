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
            # Explicit _draft_vllm_config ownership as in Eagle/MTP/DFlash/DSpark.
            draft_cfg = spec.apply_draft_overrides(self.vllm_config)
            self._draft_vllm_config = draft_cfg
            with set_current_vllm_config(draft_cfg):
                return _DraftIndexerModule()

    # Speculator also holds a detached DCP=8 self.vllm_config (as DFlash under PCP>1).
    spec_vllm_config = copy.copy(worker_config)
    spec_vllm_config.parallel_config = replace(
        worker_config.parallel_config,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=8,
    )
    spec_cfg = cast(VllmConfig, spec_vllm_config)

    speculator = object.__new__(_DummySpeculator)
    speculator.vllm_config = spec_cfg
    speculator._draft_vllm_config = None
    speculator.speculative_config = cast(SpeculativeConfig, spec)
    speculator.use_draft_logits = False
    speculator.use_acceptance_estimator = False

    monkeypatch.setattr(spec_mod, "get_layers_from_vllm_config", lambda *a, **kw: {})
    monkeypatch.setattr(spec_mod, "supports_multimodal_embeddings", lambda _: False)

    speculator.load_model(nn.Module())
    draft_mod = speculator.model
    assert isinstance(draft_mod, _DraftIndexerModule)
    assert draft_mod._parallel_config is not worker_config.parallel_config
    assert draft_mod._parallel_config.cp_kv_cache_interleave_size == 1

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
    assert speculator.attn_vllm_config.parallel_config.cp_kv_cache_interleave_size == 64
    assert speculator.attn_vllm_config.cache_config.kv_cache_layout == "BLHNC"
    assert speculator.attn_vllm_config.cache_config.cache_dtype == "fp8_e4m3"
    assert speculator.attn_vllm_config.cache_config.mamba_block_size == 128


def test_non_dcp_draft_config_keeps_interleave_1_while_syncing_layout() -> None:
    from typing import cast

    import torch.nn as nn

    from vllm.config import SpeculativeConfig, replace
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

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
    speculator.speculative_config = cast(
        SpeculativeConfig,
        SimpleNamespace(
            moe_backend=None,
            attention_backend=None,
            kv_cache_dtype="fp8_e4m3",
        ),
    )

    runner = object.__new__(GPUModelRunner)
    runner.cp_interleave = 1
    runner.speculator = speculator

    worker = object.__new__(WorkerBase)
    worker.vllm_config = worker_config
    worker.model_runner = runner

    worker.set_mamba_block_size(256)
    worker.set_kv_cache_layout("BLHNC", 64)

    assert worker.vllm_config.parallel_config.cp_kv_cache_interleave_size == 64
    assert draft_config.parallel_config.cp_kv_cache_interleave_size == 1
    assert speculator.attn_vllm_config.cache_config.kv_cache_layout == "BLHNC"
    assert speculator.attn_vllm_config.cache_config.cache_dtype == "fp8_e4m3"
    assert speculator.attn_vllm_config.cache_config.mamba_block_size == 256


def test_initialize_from_config_syncs_layout_to_detached_draft_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext
    from typing import cast

    import torch.nn as nn

    from vllm.config import ModelConfig, SpeculativeConfig, replace
    from vllm.v1.worker import gpu_worker
    from vllm.v1.worker.gpu import model_runner as runner_mod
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
    speculator._draft_vllm_config = draft_config
    speculator.speculative_config = cast(
        SpeculativeConfig,
        SimpleNamespace(
            moe_backend=None,
            attention_backend=None,
            kv_cache_dtype="fp8_e4m3",
        ),
    )

    class _StopInit(Exception):
        pass

    runner = object.__new__(GPUModelRunner)
    runner.parallel_config = worker_config.parallel_config
    runner.cp_interleave = 1
    runner.speculator = speculator
    monkeypatch.setattr(
        runner_mod, "deepcopy", lambda *a, **kw: (_ for _ in ()).throw(_StopInit())
    )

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
    with pytest.raises(_StopInit):
        worker.initialize_from_config(kv_cache_config)

    assert worker_config.cache_config.kv_cache_layout == "BLHNC"
    assert speculator.attn_vllm_config.cache_config.kv_cache_layout == "BLHNC"
    assert draft_config.parallel_config.cp_kv_cache_interleave_size == 64
    assert runner.cp_interleave == 64


def test_sparse_mla_disables_dcp_shardq_when_nixl_pd_auto_resolves_interleave() -> None:
    from vllm.model_executor.layers.attention.sparse_mla_attention import (
        dcp_prefill_gather_shard_rows,
    )

    base_parallel = ParallelConfig(
        tensor_parallel_size=8,
        decode_context_parallel_size=8,
        distributed_executor_backend="mp",
    )
    nixl_cfg = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=131072),
        cache_config=CacheConfig(block_size=64, enable_extensible_kv_cache=False),
        parallel_config=base_parallel,
        kv_transfer_config=KVTransferConfig(
            kv_connector="NixlPullConnector", kv_role="kv_producer"
        ),
        speculative_config=None,
    )
    # Pre-load estimate reflects the upcoming 1 -> 64 auto-resolution so
    # interleave=1-only DCP ShardQ is not selected during model loading.
    assert VllmConfig.estimated_cp_kv_cache_interleave_size(nixl_cfg) == 64
    assert dcp_prefill_gather_shard_rows(nixl_cfg) == dcp_prefill_gather_shard_rows(
        SimpleNamespace(
            model_config=SimpleNamespace(max_model_len=131072),
            cache_config=CacheConfig(block_size=64, enable_extensible_kv_cache=False),
            parallel_config=ParallelConfig(
                tensor_parallel_size=8,
                decode_context_parallel_size=8,
                cp_kv_cache_interleave_size=64,
                _allow_auto_resolve_cp_interleave_size=False,
                distributed_executor_backend="mp",
            ),
            kv_transfer_config=None,
            speculative_config=None,
        )
    )


@pytest.mark.parametrize(
    ("kv_transfer_config", "allow_auto_resolve", "expected_use_shardq"),
    [
        (
            KVTransferConfig(kv_connector="NixlPullConnector", kv_role="kv_producer"),
            True,
            False,
        ),
        (
            KVTransferConfig(kv_connector="NixlPullConnector", kv_role="kv_producer"),
            False,
            True,
        ),
        (None, True, True),
    ],
)
def test_sparse_mla_impl_disables_dcp_shardq_when_nixl_pd_auto_resolves_interleave(
    monkeypatch: pytest.MonkeyPatch,
    kv_transfer_config: KVTransferConfig | None,
    allow_auto_resolve: bool,
    expected_use_shardq: bool,
) -> None:
    from vllm.config import AttentionConfig
    from vllm.model_executor.layers.attention import (
        sparse_mla_attention as sparse_mla_mod,
    )
    from vllm.model_executor.layers.attention.mla_attention import MLACommonBaseImpl
    from vllm.model_executor.layers.attention.sparse_mla_attention import (
        SparseMLACommonImpl,
    )

    class _DummyImpl(SparseMLACommonImpl):
        supports_shardq = True
        supports_dcp_shardq = True

    vllm_cfg = SimpleNamespace(
        attention_config=AttentionConfig(sparse_mla_shard_q=True),
        cache_config=CacheConfig(block_size=64, enable_extensible_kv_cache=False),
        parallel_config=ParallelConfig(
            tensor_parallel_size=8,
            decode_context_parallel_size=8,
            cp_kv_cache_interleave_size=1,
            _allow_auto_resolve_cp_interleave_size=allow_auto_resolve,
            distributed_executor_backend="mp",
        ),
        compilation_config=SimpleNamespace(cudagraph_mode=None),
        kv_transfer_config=kv_transfer_config,
        speculative_config=None,
    )
    impl = object.__new__(_DummyImpl)
    impl.num_heads = 16
    impl.qk_nope_head_dim = 512
    impl.qk_rope_head_dim = 0
    monkeypatch.setattr(MLACommonBaseImpl, "__init__", lambda *a, **kw: None)
    monkeypatch.setattr(
        sparse_mla_mod, "get_tensor_model_parallel_world_size", lambda: 8
    )
    monkeypatch.setattr(sparse_mla_mod, "get_current_vllm_config", lambda: vllm_cfg)
    monkeypatch.setattr(sparse_mla_mod, "symm_mem_available", True)
    monkeypatch.setattr(
        sparse_mla_mod.current_platform,
        "is_device_capability_family",
        lambda family: family == 100,
    )
    SparseMLACommonImpl.__init__(
        impl,
        num_heads=16,
        head_size=512,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="fp8_ds_mla",
        logits_soft_cap=None,
        attn_type="decoder",
        kv_sharing_target_layer_name=None,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_head_dim=512,
        qk_rope_head_dim=0,
        qk_head_dim=512,
        v_head_dim=512,
        kv_b_proj=None,  # type: ignore[arg-type]
        indexer=None,
    )
    assert impl.use_shardq is expected_use_shardq


@pytest.mark.parametrize("kind", ["mtp", "dflash", "dspark"])
def test_speculator_loaders_populate_explicit_draft_vllm_config_for_interleave_sync(
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    from dataclasses import dataclass
    from typing import cast

    import torch
    import torch.nn as nn

    from vllm.config import (
        AttentionConfig,
        KernelConfig,
        LoadConfig,
        SpeculativeConfig,
    )
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.spec_decode.dflash import speculator as dflash_spec_mod
    from vllm.v1.worker.gpu.spec_decode.dflash import utils as dflash_utils
    from vllm.v1.worker.gpu.spec_decode.dspark import speculator as dspark_spec_mod
    from vllm.v1.worker.gpu.spec_decode.dspark import utils as dspark_utils
    from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils
    from vllm.v1.worker.gpu.spec_decode.mtp import speculator as mtp_spec_mod
    from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

    @dataclass
    class _FakeVllmConfig:
        cache_config: CacheConfig
        parallel_config: ParallelConfig
        attention_config: AttentionConfig
        kernel_config: KernelConfig
        load_config: LoadConfig
        speculative_config: SpeculativeConfig
        model_config: object
        quant_config: object | None = None

    spec_cfg = object.__new__(SpeculativeConfig)
    spec_cfg.moe_backend = None
    spec_cfg.attention_backend = None
    spec_cfg.kv_cache_dtype = None
    spec_cfg.draft_enable_eplb = False
    spec_cfg.resolved_draft_num_redundant_experts = None
    spec_cfg.draft_parallel_config = ParallelConfig(
        tensor_parallel_size=8,
        decode_context_parallel_size=8,
        distributed_executor_backend="mp",
    )
    spec_cfg.draft_model_config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="deepseek_v4"),
        dtype=torch.bfloat16,
        quantization=None,
        model="dummy-draft",
    )  # type: ignore[assignment]

    parallel_cfg = ParallelConfig(
        tensor_parallel_size=8,
        decode_context_parallel_size=8,
        distributed_executor_backend="mp",
    )
    parallel_cfg.enable_eplb = True
    worker_config = cast(
        VllmConfig,
        _FakeVllmConfig(
            cache_config=CacheConfig(block_size=64, enable_extensible_kv_cache=False),
            parallel_config=parallel_cfg,
            attention_config=AttentionConfig(),
            kernel_config=KernelConfig(),
            load_config=LoadConfig(),
            speculative_config=spec_cfg,
            model_config=SimpleNamespace(dtype=torch.bfloat16),
        ),
    )

    captured: list[VllmConfig] = []

    class _DummyDraftModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.draft_id_to_target_id = None

    def _fake_loader(
        target_model: nn.Module,
        vllm_config: VllmConfig,
        *,
        draft_vllm_config: VllmConfig | None = None,
    ) -> nn.Module:
        assert draft_vllm_config is not None
        captured.append(draft_vllm_config)
        return _DummyDraftModel()

    speculator: DraftModelSpeculator
    if kind == "mtp":
        monkeypatch.setattr(
            eagle_utils, "get_draft_load_config", lambda c: c.load_config
        )
        monkeypatch.setattr(mtp_spec_mod, "load_eagle_model", _fake_loader)
        speculator = object.__new__(mtp_spec_mod.MTPSpeculator)
    elif kind == "dflash":
        monkeypatch.setattr(
            dflash_utils, "get_draft_load_config", lambda c: c.load_config
        )
        monkeypatch.setattr(
            "vllm.model_executor.models.qwen3_dflash.dflash_has_any_non_causal",
            lambda _: False,
        )
        monkeypatch.setattr(dflash_spec_mod, "load_dflash_model", _fake_loader)
        speculator = object.__new__(dflash_spec_mod.DFlashSpeculator)
    else:
        monkeypatch.setattr(
            dspark_utils, "get_draft_load_config", lambda c: c.load_config
        )
        monkeypatch.setattr(
            "vllm.model_executor.models.qwen3_dflash.dflash_has_any_non_causal",
            lambda _: False,
        )
        monkeypatch.setattr(
            "vllm.model_executor.models.utils.get_draft_quant_config",
            lambda _: None,
        )
        monkeypatch.setattr(dspark_spec_mod, "load_dspark_model", _fake_loader)
        dspark_spec = object.__new__(dspark_spec_mod.DSparkSpeculator)
        dspark_spec.use_draft_logits = False
        dspark_spec.use_confidence_head = False
        dspark_spec.enable_adaptive_verification = False
        speculator = dspark_spec

    speculator.vllm_config = worker_config
    speculator._draft_vllm_config = None
    speculator.speculative_config = cast(SpeculativeConfig, spec_cfg)

    speculator.load_draft_model(nn.Module(), set())
    assert len(captured) == 1
    draft_cfg = speculator._draft_vllm_config
    assert draft_cfg is captured[0]
    assert draft_cfg.parallel_config is not worker_config.parallel_config
    assert not draft_cfg.parallel_config.enable_eplb
    assert draft_cfg.parallel_config.cp_kv_cache_interleave_size == 1

    runner = object.__new__(GPUModelRunner)
    runner.cp_interleave = 1
    runner.speculator = speculator

    worker = object.__new__(WorkerBase)
    worker.vllm_config = worker_config
    worker.model_runner = runner

    worker.set_kv_cache_layout("BLHNC", 64)
    assert worker_config.parallel_config.cp_kv_cache_interleave_size == 64
    assert worker_config.parallel_config.enable_eplb
    assert draft_cfg.parallel_config.cp_kv_cache_interleave_size == 64
    assert not draft_cfg.parallel_config.enable_eplb


@pytest.mark.parametrize(
    ("pcp", "dcp", "draft_dcp", "expect_shared", "expected_draft_interleave"),
    [
        (1, 8, None, True, 64),
        (1, 8, 8, True, 64),
        (2, 2, None, False, 64),
        (1, 8, 1, False, 1),
    ],
)
def test_dflash_init_detaches_parallel_config_only_when_cp_differs(
    monkeypatch: pytest.MonkeyPatch,
    pcp: int,
    dcp: int,
    draft_dcp: int | None,
    expect_shared: bool,
    expected_draft_interleave: int,
) -> None:
    from typing import cast

    import torch

    from vllm.config import SpeculativeConfig
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.spec_decode.dflash import speculator as dflash_spec_mod
    from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

    worker_config = VllmConfig(
        cache_config=CacheConfig(block_size=64, enable_extensible_kv_cache=False),
        device_config=DeviceConfig(device="cpu"),
        parallel_config=ParallelConfig(
            tensor_parallel_size=8,
            prefill_context_parallel_size=pcp,
            decode_context_parallel_size=dcp,
            distributed_executor_backend="mp",
        ),
    )
    spec_stub = SimpleNamespace(
        num_speculative_tokens=4,
        draft_decode_context_parallel_size=draft_dcp,
        prefill_context_kv_only=False,
        narrow_dflash_draft_block=False,
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(parallel_drafting_token_id=0),
            dtype=torch.bfloat16,
        ),
    )
    spec_stub.speculator_config = DFlashSpeculatorConfig(
        cast(SpeculativeConfig, spec_stub)
    )
    worker_config.speculative_config = cast(SpeculativeConfig, spec_stub)

    def _fake_parent_init(self, vllm_config: VllmConfig, device: torch.device) -> None:
        assert vllm_config.speculative_config is not None
        self.vllm_config = vllm_config
        self._draft_vllm_config = None
        self.speculative_config = vllm_config.speculative_config
        self.draft_model_config = vllm_config.speculative_config.draft_model_config
        self.num_speculative_steps = 4
        self.max_num_tokens = 16
        self.max_num_reqs = 4
        self.hidden_size = 8
        self.dtype = torch.bfloat16
        self.use_draft_logits = False

    monkeypatch.setattr(DraftModelSpeculator, "__init__", _fake_parent_init)
    monkeypatch.setattr(dflash_spec_mod, "get_parallel_drafting_token_id", lambda _: 0)
    monkeypatch.setattr(
        "vllm.model_executor.models.qwen3_dflash.dflash_has_any_non_causal",
        lambda _: False,
    )
    monkeypatch.setattr(
        dflash_spec_mod, "get_eagle3_aux_layers_from_config", lambda _: []
    )

    speculator = dflash_spec_mod.DFlashSpeculator(worker_config, torch.device("cpu"))
    assert (
        speculator.vllm_config.parallel_config is worker_config.parallel_config
    ) is expect_shared

    runner = object.__new__(GPUModelRunner)
    runner.cp_interleave = 1
    runner.speculator = speculator

    worker = object.__new__(WorkerBase)
    worker.vllm_config = worker_config
    worker.model_runner = runner

    worker.set_kv_cache_layout("BLHNC", 64)
    assert (
        speculator.vllm_config.parallel_config.cp_kv_cache_interleave_size
        == expected_draft_interleave
    )
