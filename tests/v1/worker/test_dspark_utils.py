# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
import torch

from tests.v1.core.utils import full_layer
from vllm.config import EngramConfig, ParallelConfig, VllmConfig
from vllm.platforms import current_platform
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker.gpu import model_runner
from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark.utils import (
    _get_dspark_parallel_config,
    build_dspark_draft_vllm_config,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.gpu.spec_decode.speculator_config import (
    DraftModelSpeculatorConfig,
)


@dataclass(slots=True)
class _FakeHFConfig:
    model_type: str


@dataclass(slots=True)
class _FakeModelConfig:
    hf_config: _FakeHFConfig


@dataclass(slots=True)
class _FakeEPLBConfig:
    num_redundant_experts: int = 0
    initial_placement: str | None = None


@dataclass(slots=True)
class _FakeParallelConfig:
    pipeline_parallel_size: int = 2
    tensor_parallel_size: int = 8
    enable_eplb: bool = True
    eplb_config: _FakeEPLBConfig = field(
        default_factory=lambda: _FakeEPLBConfig(num_redundant_experts=32)
    )
    enable_elastic_ep: bool = True

    def __post_init__(self) -> None:
        if not self.enable_eplb and self.eplb_config.num_redundant_experts:
            raise ValueError("redundant experts require EPLB")
        if self.enable_elastic_ep and not self.enable_eplb:
            raise ValueError("elastic EP requires EPLB")


@pytest.mark.parametrize("model_type", ["deepseek_v4", "deepseek_v41"])
@pytest.mark.skipif(
    current_platform.is_rocm(),
    reason="DSV4/DSV41 EPLB is disabled on ROCm",
)
def test_dspark_parallel_config_preserves_eplb_for_dsv4_and_dsv41(
    model_type: str,
):
    target_config = _FakeParallelConfig()
    draft_model_config = _FakeModelConfig(
        hf_config=_FakeHFConfig(model_type=model_type)
    )

    draft_config = _get_dspark_parallel_config(
        target_config,
        tensor_parallel_size=4,
        draft_model_config=draft_model_config,
    )

    assert target_config.pipeline_parallel_size == 2
    assert target_config.tensor_parallel_size == 8
    assert target_config.enable_eplb
    assert target_config.eplb_config.num_redundant_experts == 32
    assert target_config.enable_elastic_ep

    assert draft_config is not target_config
    assert draft_config.pipeline_parallel_size == 1
    assert draft_config.tensor_parallel_size == 4
    assert draft_config.enable_eplb
    assert draft_config.eplb_config.num_redundant_experts == 32
    assert not draft_config.enable_elastic_ep
    assert draft_config.eplb_config is target_config.eplb_config


def test_dspark_parallel_config_can_disable_draft_eplb():
    target_config = _FakeParallelConfig(
        eplb_config=_FakeEPLBConfig(num_redundant_experts=32, initial_placement="p.npz")
    )
    draft_model_config = _FakeModelConfig(
        hf_config=_FakeHFConfig(model_type="deepseek_v41")
    )

    draft_config = _get_dspark_parallel_config(
        target_config,
        tensor_parallel_size=4,
        draft_model_config=draft_model_config,
        draft_enable_eplb=False,
    )

    assert not draft_config.enable_eplb
    assert draft_config.eplb_config.num_redundant_experts == 0
    # the target's placement plan does not apply to a draft without EPLB
    assert draft_config.eplb_config.initial_placement is None
    assert target_config.enable_eplb
    assert target_config.eplb_config.num_redundant_experts == 32
    assert target_config.eplb_config.initial_placement == "p.npz"


def test_dspark_parallel_config_drops_initial_placement_with_draft_eplb(monkeypatch):
    """A DSpark draft that registers with EPLB keeps the target's EPLB
    settings but never loads the target's placement plan."""
    import vllm.v1.worker.gpu.spec_decode.dspark.utils as dspark_utils

    monkeypatch.setattr(dspark_utils, "dspark_draft_supports_eplb", lambda _: True)
    target_config = _FakeParallelConfig(
        eplb_config=_FakeEPLBConfig(num_redundant_experts=32, initial_placement="p.npz")
    )
    draft_config = _get_dspark_parallel_config(
        target_config,
        tensor_parallel_size=4,
        draft_model_config=_FakeModelConfig(
            hf_config=_FakeHFConfig(model_type="deepseek_v41")
        ),
    )

    assert draft_config.enable_eplb
    assert draft_config.eplb_config.num_redundant_experts == 32
    assert draft_config.eplb_config.initial_placement is None
    assert target_config.eplb_config.initial_placement == "p.npz"


@pytest.mark.parametrize("pcp_size", [1, 4])
@pytest.mark.parametrize("dcp_size", [1, 4])
@pytest.mark.parametrize("use_mla", [False, True])
def test_draft_context_parallelism_without_changing_target(
    monkeypatch, pcp_size, dcp_size, use_mla
):
    target_parallel = ParallelConfig(
        tensor_parallel_size=4,
        prefill_context_parallel_size=pcp_size,
        decode_context_parallel_size=dcp_size,
        cp_kv_cache_interleave_size=16,
        distributed_executor_backend="mp",
    )
    speculative_config = SimpleNamespace(
        draft_decode_context_parallel_size=dcp_size if use_mla else 1,
        enable_adaptive_verification=False,
    )
    speculative_config.speculator_config = DFlashSpeculatorConfig(speculative_config)
    target_config = SimpleNamespace(
        parallel_config=target_parallel, speculative_config=speculative_config
    )

    class CapturedConfig(Exception):
        pass

    def capture_init(self, config, device):
        raise CapturedConfig(config)

    monkeypatch.setattr(DraftModelSpeculator, "__init__", capture_init)
    with pytest.raises(CapturedConfig) as captured:
        DFlashSpeculator(target_config, device=None)
    draft_parallel = captured.value.args[0].parallel_config
    assert draft_parallel.tensor_parallel_size == 4
    assert draft_parallel.prefill_context_parallel_size == 1
    assert draft_parallel.decode_context_parallel_size == (dcp_size if use_mla else 1)
    assert draft_parallel.cp_kv_cache_interleave_size == 16
    assert target_parallel.prefill_context_parallel_size == pcp_size
    assert target_parallel.decode_context_parallel_size == dcp_size
    assert target_parallel.cp_kv_cache_interleave_size == 16


@pytest.mark.parametrize("dflash", [False, True])
@pytest.mark.parametrize("use_mla", [False, True])
@pytest.mark.parametrize(
    "window_config",
    [
        {},
        {"sliding_window": 2051},
        # Windowed layers resolved from the DFlash config alone.
        {"dflash_config": {"use_swa": True, "swa_window_size": 2051}},
        {"layer_types": ["full_attention", "sliding_attention"]},
    ],
)
def test_default_draft_decode_context_parallel_size(dflash, use_mla, window_config):
    spec = SimpleNamespace(
        target_parallel_config=SimpleNamespace(decode_context_parallel_size=4),
        draft_model_config=SimpleNamespace(
            use_mla=use_mla,
            hf_config=SimpleNamespace(**window_config),
            get_sliding_window=lambda: window_config.get("sliding_window"),
        ),
    )
    config_cls = DFlashSpeculatorConfig if dflash else DraftModelSpeculatorConfig
    # Only full-attention MLA DFlash drafts shard their cache with the target.
    expected = 1 if dflash and (not use_mla or window_config) else 4
    assert config_cls.default_draft_decode_context_parallel_size(spec) == expected


@pytest.mark.parametrize("draft_dcp_size", [1, 4])
def test_dflash_rejects_windowed_draft_layers_under_dcp(monkeypatch, draft_dcp_size):
    from vllm.v1.worker.gpu.spec_decode.dflash import speculator as dflash_module

    layers = {
        "draft.0.attn": SimpleNamespace(sliding_window=None),
        "draft.1.attn": SimpleNamespace(sliding_window=128),
    }
    monkeypatch.setattr(DraftModelSpeculator, "load_model", lambda self, _: None)
    monkeypatch.setattr(
        dflash_module,
        "get_layers_from_vllm_config",
        lambda _config, _type, names: {name: layers[name] for name in names},
    )
    speculator = object.__new__(DFlashSpeculator)
    speculator.vllm_config = None
    speculator.dcp_size = draft_dcp_size
    speculator.draft_attn_layer_names = set(layers)

    if draft_dcp_size == 1:
        speculator.load_model(None)
    else:
        with pytest.raises(ValueError, match=r"\['draft.1.attn'\]"):
            speculator.load_model(None)


@pytest.mark.parametrize("configured_dcp", [1, 4])
def test_attention_uses_draft_dcp_setting_inside_target_process_group(
    monkeypatch, configured_dcp
):
    import vllm.config as config_module
    from vllm.distributed import parallel_state
    from vllm.v1.attention.backend import AttentionImplBase, AttentionMetadata

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=configured_dcp)
    )
    monkeypatch.setattr(
        config_module, "get_current_vllm_config_or_none", lambda: config
    )

    monkeypatch.setattr(
        parallel_state, "_DCP", SimpleNamespace(world_size=4, rank_in_group=2)
    )
    impl: AttentionImplBase[AttentionMetadata] = AttentionImplBase()
    assert impl.dcp_world_size == configured_dcp
    assert impl.dcp_rank == (0 if configured_dcp == 1 else 2)


@pytest.mark.parametrize("draft_dcp_size", [1, 4])
def test_runner_marks_only_replicated_draft_caches(monkeypatch, draft_dcp_size):
    layer = full_layer(
        AttentionSpec(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.bfloat16)
    )
    monkeypatch.setattr(
        model_runner,
        "get_kv_cache_layer_configs",
        lambda _: {"target": layer, "draft": layer},
    )
    runner = object.__new__(model_runner.GPUModelRunner)
    runner.vllm_config = None
    runner.dcp_size = 4
    runner.speculator = object.__new__(DFlashSpeculator)
    runner.speculator.dcp_size = draft_dcp_size
    runner.speculator.draft_attn_layer_names = {"draft"}

    layer_configs = runner.get_kv_cache_layer_configs()

    assert layer_configs["target"].spec.dcp_sharded
    assert layer_configs["draft"].spec.dcp_sharded == (draft_dcp_size == 4)


def test_dspark_parallel_config_disables_ep_when_experts_not_divisible_by_ep(
    monkeypatch,
):
    import vllm.utils.flashinfer as fi_utils

    monkeypatch.setattr(fi_utils, "has_flashinfer_rdma_moe_alltoall", lambda: True)
    # DeepSeek-V4.1: target has 384 routed experts (384 % 24 == 0) while the
    # DSpark draft has 128 routed experts (128 % 24 != 0).
    target_parallel = ParallelConfig(
        tensor_parallel_size=1,
        data_parallel_size=24,
        data_parallel_size_local=8,
        data_parallel_rank=3,
        data_parallel_rank_local=3,
        data_parallel_external_lb=True,
        enable_expert_parallel=True,
        enable_dbo=True,
        all2all_backend="flashinfer_rdma",
        distributed_executor_backend="mp",
    )
    draft_model_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            model_type="deepseek_v41",
            n_routed_experts=384,
            dspark_n_routed_experts=128,
        ),
        hf_text_config=SimpleNamespace(
            model_type="deepseek_v41",
            n_routed_experts=384,
            dspark_n_routed_experts=128,
        ),
    )

    draft_parallel = _get_dspark_parallel_config(
        target_parallel,
        tensor_parallel_size=1,
        draft_model_config=draft_model_config,  # type: ignore[arg-type]
        draft_enable_eplb=False,
    )

    assert not draft_parallel.enable_expert_parallel
    assert draft_parallel.data_parallel_size == 1
    assert draft_parallel.data_parallel_size_local == 1
    assert draft_parallel.data_parallel_rank == 0
    assert draft_parallel.data_parallel_rank_local == 0
    assert not draft_parallel.data_parallel_external_lb
    assert not draft_parallel.enable_eplb
    assert draft_parallel.eplb_config.num_redundant_experts == 0
    assert not draft_parallel.enable_dbo
    assert draft_parallel.ubatch_size == 1
    assert draft_parallel.all2all_backend == "allgather_reducescatter"
    # Target config remains intact.
    assert target_parallel.enable_expert_parallel
    assert target_parallel.data_parallel_size == 24
    assert target_parallel.enable_dbo
    assert target_parallel.all2all_backend == "flashinfer_rdma"


def test_dspark_parallel_config_keeps_ep_when_divisible_and_disables_dbo(
    monkeypatch,
):
    import vllm.utils.flashinfer as fi_utils

    monkeypatch.setattr(fi_utils, "has_flashinfer_rdma_moe_alltoall", lambda: True)
    target_parallel = ParallelConfig(
        tensor_parallel_size=1,
        data_parallel_size=8,
        data_parallel_size_local=8,
        enable_expert_parallel=True,
        enable_dbo=True,
        all2all_backend="flashinfer_rdma",
        distributed_executor_backend="mp",
    )
    draft_model_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            model_type="deepseek_v41",
            n_routed_experts=384,
            dspark_n_routed_experts=128,
        ),
    )

    draft_parallel = _get_dspark_parallel_config(
        target_parallel,
        tensor_parallel_size=1,
        draft_model_config=draft_model_config,  # type: ignore[arg-type]
        draft_enable_eplb=False,
    )

    assert draft_parallel.enable_expert_parallel
    assert draft_parallel.data_parallel_size == 8
    assert draft_parallel.all2all_backend == "flashinfer_rdma"
    assert not draft_parallel.enable_dbo
    assert draft_parallel.ubatch_size == 1


def test_dspark_parallel_config_keeps_ep_when_eplb_pads_experts_to_ep(
    monkeypatch,
):
    monkeypatch.setattr(current_platform, "supports_eplb", lambda: True)
    target_parallel = ParallelConfig(
        tensor_parallel_size=1,
        data_parallel_size=24,
        data_parallel_size_local=8,
        enable_expert_parallel=True,
        enable_eplb=True,
        distributed_executor_backend="mp",
    )
    draft_model_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            model_type="deepseek_v41",
            dspark_n_routed_experts=128,
        ),
    )

    draft_parallel = _get_dspark_parallel_config(
        target_parallel,
        tensor_parallel_size=1,
        draft_model_config=draft_model_config,  # type: ignore[arg-type]
        draft_enable_eplb=True,
        resolved_draft_num_redundant_experts=16,  # 128 + 16 = 144, divisible by 24
    )

    assert draft_parallel.enable_expert_parallel
    assert draft_parallel.data_parallel_size == 24
    assert draft_parallel.enable_eplb


def test_dflash_speculator_draft_dp_local_uses_draft_forward_context(monkeypatch):
    from contextlib import nullcontext

    from vllm.v1.worker.gpu.spec_decode.dflash import speculator as dflash_module

    recorded: list[tuple[object, object]] = []

    def fake_set_forward_context(
        attn_metadata,
        vllm_config,
        *,
        num_tokens_across_dp=None,
        **_kwargs,
    ):
        recorded.append((vllm_config, num_tokens_across_dp))
        return nullcontext()

    monkeypatch.setattr(dflash_module, "set_forward_context", fake_set_forward_context)

    spec = object.__new__(DFlashSpeculator)
    spec.dp_size = 24
    spec.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            enable_expert_parallel=True, data_parallel_size=24
        )
    )
    spec._draft_vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            enable_expert_parallel=False, data_parallel_size=1
        )
    )
    spec.input_buffers = SimpleNamespace(
        input_ids=torch.zeros(8, dtype=torch.int32),
        positions=torch.zeros(8, dtype=torch.int64),
        is_padding=torch.zeros(8, dtype=torch.bool),
    )
    spec.model = lambda **_kw: torch.zeros(4, 16)

    assert spec._is_draft_dp_local()
    out = spec._run_model(
        num_tokens=4,
        attn_metadata=None,
        slot_mappings=None,
        num_tokens_across_dp=torch.full((24,), 4, dtype=torch.int32),
    )
    assert out.shape == (4, 16)
    assert recorded == [(spec._draft_vllm_config, None)]


def test_eplb_controller_skips_draft_when_draft_parallel_disables_eplb():
    from vllm.v1.worker.gpu.eplb_utils import EPLBController

    ctrl = EPLBController(SimpleNamespace(enable_eplb=True), torch.device("cpu"))
    spec = SimpleNamespace(
        model=object(),
        _draft_vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(enable_eplb=False)
        ),
    )
    assert not ctrl.maybe_register_speculator(
        spec, SimpleNamespace(draft_enable_eplb=True), load_dummy_weights=False
    )


def test_build_dspark_draft_vllm_config_clears_engram_dp_shm_on_ep24_fallback(
    monkeypatch,
):
    from vllm.config import ModelConfig, SpeculativeConfig
    from vllm.model_executor.models import qwen3_dflash
    from vllm.model_executor.models import utils as model_utils
    from vllm.utils import flashinfer as fi_utils
    from vllm.v1.worker.gpu.spec_decode.dspark import utils as dspark_utils

    monkeypatch.setattr(fi_utils, "has_flashinfer_rdma_moe_alltoall", lambda: True)
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        current_platform, "apply_config_platform_defaults", lambda _cfg: None
    )
    monkeypatch.setattr(qwen3_dflash, "dflash_has_any_non_causal", lambda _cfg: False)
    monkeypatch.setattr(model_utils, "get_draft_quant_config", lambda _cfg: None)
    monkeypatch.setattr(
        dspark_utils, "get_draft_load_config", lambda cfg: cfg.load_config
    )
    monkeypatch.setattr(VllmConfig, "try_verify_and_update_config", lambda self: None)
    monkeypatch.setattr(
        VllmConfig, "_get_quantization_config", staticmethod(lambda *_a, **_kw: None)
    )
    monkeypatch.setattr(
        ModelConfig, "architecture", property(lambda self: self._test_arch)
    )
    monkeypatch.setattr(ModelConfig, "is_moe", property(lambda self: True))
    monkeypatch.setattr(ModelConfig, "is_encoder_decoder", property(lambda self: False))
    monkeypatch.setattr(ModelConfig, "is_hybrid", property(lambda self: False))
    monkeypatch.setattr(ModelConfig, "use_mla", property(lambda self: True))
    monkeypatch.setattr(ModelConfig, "get_num_experts", lambda self: 384)
    monkeypatch.setattr(
        ModelConfig, "verify_with_parallel_config", lambda self, _pc: None
    )
    monkeypatch.setattr(ModelConfig, "maybe_untie_word_embeddings", lambda self: None)

    hf_text_config = SimpleNamespace(
        model_type="deepseek_v41",
        n_routed_experts=384,
        dspark_n_routed_experts=128,
        engram_layer_ids=[1, 14],
    )
    target_model_config = object.__new__(ModelConfig)
    target_model_config._test_arch = "DeepseekV41ForCausalLM"  # type: ignore[attr-defined]
    target_model_config.model = "deepseek-v41"
    target_model_config.tokenizer = "deepseek-v41"
    target_model_config.hf_config = hf_text_config
    target_model_config.hf_text_config = hf_text_config
    target_model_config.model_arch_config = SimpleNamespace(  # type: ignore[assignment]
        architectures=["DeepseekV41ForCausalLM"],
        text_model_type="deepseek_v41",
    )
    target_model_config.is_submodel_config = False
    target_model_config.enforce_eager = False
    target_model_config.multimodal_config = None
    target_model_config.pooler_config = None
    target_model_config.runner_type = "generate"
    target_model_config.dtype = torch.bfloat16
    target_model_config.max_model_len = 8192
    target_model_config.quantization = None
    target_model_config.generation_config = "auto"
    target_model_config.attention_chunk_size = None

    draft_model_config = object.__new__(ModelConfig)
    draft_model_config._test_arch = "DeepseekV41DsparkForCausalLM"  # type: ignore[attr-defined]
    draft_model_config.model = "deepseek-v41"
    draft_model_config.tokenizer = "deepseek-v41"
    draft_model_config.hf_config = hf_text_config
    draft_model_config.hf_text_config = hf_text_config
    draft_model_config.model_arch_config = SimpleNamespace(  # type: ignore[assignment]
        architectures=["DeepseekV41DsparkForCausalLM"],
        text_model_type="deepseek_v41",
    )
    draft_model_config.is_submodel_config = False
    draft_model_config.max_model_len = 8192
    draft_model_config.attention_chunk_size = None

    target_parallel = ParallelConfig(
        tensor_parallel_size=1,
        data_parallel_size=24,
        data_parallel_size_local=8,
        enable_expert_parallel=True,
        enable_dbo=True,
        all2all_backend="flashinfer_rdma",
        distributed_executor_backend="mp",
    )
    draft_parallel_orig = ParallelConfig(
        tensor_parallel_size=1,
        data_parallel_size=24,
        data_parallel_size_local=8,
        enable_expert_parallel=True,
        all2all_backend="flashinfer_rdma",
        distributed_executor_backend="mp",
    )
    spec_config = object.__new__(SpeculativeConfig)
    spec_config.draft_model_config = draft_model_config
    spec_config.target_model_config = target_model_config
    spec_config.draft_parallel_config = draft_parallel_orig
    spec_config.attention_backend = None
    spec_config.kv_cache_dtype = None
    spec_config.moe_backend = None
    spec_config.draft_enable_eplb = False
    spec_config.resolved_draft_num_redundant_experts = 0
    spec_config.draft_confidence_threshold = None
    spec_config.method = "dspark"
    spec_config.num_speculative_tokens = 5
    spec_config.prefill_context_kv_only = False
    spec_config.prefill_skip_draft_verification = False
    monkeypatch.setattr(spec_config, "apply_draft_overrides", lambda cfg: cfg)

    target_engram = EngramConfig(
        cpu_offload=True,
        dp_shared_memory=True,
        use_thp=False,
    )
    target_vllm_config = VllmConfig(
        model_config=target_model_config,
        parallel_config=target_parallel,
        engram_config=target_engram,
        speculative_config=spec_config,
    )

    draft_vllm_config = build_dspark_draft_vllm_config(target_vllm_config)

    assert not draft_vllm_config.parallel_config.enable_expert_parallel
    assert draft_vllm_config.parallel_config.data_parallel_size == 1
    assert not draft_vllm_config.parallel_config.enable_dbo
    assert draft_vllm_config.engram_config is not None
    assert draft_vllm_config.engram_config.dp_shared_memory is False
    # Target configs and shared speculative_config remain unmodified.
    assert target_vllm_config.engram_config is not None
    assert target_vllm_config.engram_config.dp_shared_memory is True
    assert target_vllm_config.parallel_config.data_parallel_size == 24
    assert draft_parallel_orig.all2all_backend == "flashinfer_rdma"
