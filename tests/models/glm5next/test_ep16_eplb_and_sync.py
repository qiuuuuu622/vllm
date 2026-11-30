# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for GLM-5.3-Flash EP16 EPLB (32 redundant + MTP) & sync removal."""

import importlib.util
import sys
import types
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn

from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata
from vllm.config import SpeculativeConfig
from vllm.distributed.eplb.eplb_state import compute_logical_maps
from vllm.distributed.eplb.policy import EplbStats
from vllm.distributed.eplb.policy.default import DefaultEplbPolicy
from vllm.model_executor.models.interfaces import is_mixture_of_experts
from vllm.models.glm5next.common.sparse_indexer import (
    _is_short_prefill,
    _resolve_kpool_decode_layout,
)
from vllm.models.kimi_k3.nvidia.kda_metadata import KimiK3KDAMetadataBuilder
from vllm.transformers_utils.model_arch_config_convertor import (
    MODEL_ARCH_CONFIG_CONVERTORS,
    GLM4MoeMTPModelArchConfigConvertor,
)
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.worker.gpu import eplb_utils as eplb
from vllm.v1.worker.gpu.spec_decode.autoregressive.speculator import (
    AutoRegressiveSpeculator,
)
from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)


def _import_glm5next_model_classes(monkeypatch):
    """Import GLM-5.3 model classes even in CPU-only envs without torchvision."""
    if importlib.util.find_spec("torchvision") is None:
        tv: Any = types.ModuleType("torchvision")
        tv_transforms: Any = types.ModuleType("torchvision.transforms")
        tv_v2: Any = types.ModuleType("torchvision.transforms.v2")
        tv_func: Any = types.ModuleType("torchvision.transforms.v2.functional")
        tv.transforms = tv_transforms
        tv_transforms.v2 = tv_v2
        tv_v2.functional = tv_func
        for name, mod in (
            ("torchvision", tv),
            ("torchvision.transforms", tv_transforms),
            ("torchvision.transforms.v2", tv_v2),
            ("torchvision.transforms.v2.functional", tv_func),
        ):
            monkeypatch.setitem(sys.modules, name, mod)

    from vllm.models.glm5next.common.model import (
        Glm5NextDecoderLayer,
        Glm5NextForCausalLM,
        Glm5NextForConditionalGeneration,
        Glm5NextMoE,
    )
    from vllm.models.glm5next.common.mtp import Glm5NextMTP

    return (
        Glm5NextDecoderLayer,
        Glm5NextForCausalLM,
        Glm5NextForConditionalGeneration,
        Glm5NextMoE,
        Glm5NextMTP,
    )


class _NoSyncTensor(torch.Tensor):
    """Tensor wrapper that fails if host-blocking .item() is invoked."""

    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data, require_grad=False)

    def item(self):
        raise AssertionError("Unexpected host-blocking .item() call")


def _make_stub_moe_mlp(
    moe_cls,
    *,
    num_logical: int = 288,
    num_redundant: int = 32,
    ep_size: int = 16,
):
    moe = moe_cls.__new__(moe_cls)
    nn.Module.__init__(moe)
    moe.n_routed_experts = num_logical
    moe.n_shared_experts = 1
    moe.n_logical_experts = num_logical
    moe.n_redundant_experts = num_redundant
    moe.n_physical_experts = num_logical + num_redundant
    moe.n_local_physical_experts = moe.n_physical_experts // ep_size
    moe.experts = SimpleNamespace(update_expert_map=MagicMock())
    return moe


def _make_stub_decoder_layer(layer_cls, mlp: nn.Module):
    layer = layer_cls.__new__(layer_cls)
    nn.Module.__init__(layer)
    layer.mlp = mlp
    return layer


def _zipf_expert_load(
    num_layers: int, num_experts: int, *, alpha: float = 1.15
) -> torch.Tensor:
    ranks = torch.arange(1, num_experts + 1, dtype=torch.float64)
    base = 10000.0 / (ranks**alpha)
    rows = [
        torch.roll(base, shifts=(layer * 17) % num_experts)
        for layer in range(num_layers)
    ]
    return torch.stack(rows, dim=0)


def _rank_imbalance_ratio(
    weight: torch.Tensor,
    phy2log: torch.Tensor,
    logcnt: torch.Tensor,
    ep_size: int,
) -> float:
    num_layers, num_phy = phy2log.shape
    per_rank = num_phy // ep_size
    phy_load = torch.gather(weight / logcnt.to(weight.dtype), 1, phy2log)
    rank_load = phy_load.view(num_layers, ep_size, per_rank).sum(dim=-1)
    max_load = rank_load.max(dim=-1).values
    mean_load = rank_load.mean(dim=-1)
    return float((max_load / mean_load).mean().item())


@pytest.mark.parametrize("num_layers", [42, 1])
def test_eplb_ep16_32_redundant_glm53_geometry(num_layers: int):
    """Validate EP16 EPLB with 288 logical + 32 redundant = 320 physical experts."""
    num_logical = 288
    num_redundant = 32
    num_physical = num_logical + num_redundant
    ep_size = 16
    num_nodes = 2
    num_groups = 1

    assert num_physical % ep_size == 0
    assert num_physical // ep_size == 20

    weight = _zipf_expert_load(num_layers, num_logical)
    policy = DefaultEplbPolicy()
    phy2log = policy.rebalance_experts(
        EplbStats(
            global_expert_load_window=weight,
            num_replicas=num_physical,
            num_groups=num_groups,
            num_nodes=num_nodes,
            num_gpus=ep_size,
        )
    )
    log2phy, logcnt = compute_logical_maps(phy2log, num_logical)

    assert phy2log.shape == (num_layers, num_physical)
    assert logcnt.shape == (num_layers, num_logical)
    assert log2phy.shape[0] == num_layers
    assert log2phy.shape[1] == num_logical

    # Every logical expert has at least 1 replica and total replicas match 320.
    assert torch.all(logcnt >= 1)
    assert torch.all(logcnt.sum(dim=-1) == num_physical)

    # phy2log and log2phy are consistent inverses for every layer.
    for layer_idx in range(num_layers):
        counts = torch.bincount(phy2log[layer_idx], minlength=num_logical)
        torch.testing.assert_close(counts.to(logcnt.dtype), logcnt[layer_idx])
        for phy_idx in range(num_physical):
            log_id = int(phy2log[layer_idx, phy_idx])
            replicas = log2phy[layer_idx, log_id, : int(logcnt[layer_idx, log_id])]
            assert phy_idx in replicas.tolist()


def test_eplb_32_redundant_improves_ep16_straggler_balance():
    """32 redundant experts strictly reduce EP16 max/mean straggler skew vs 0 & 16."""
    weight = _zipf_expert_load(num_layers=43, num_experts=288, alpha=1.2)
    policy = DefaultEplbPolicy()
    ratios = {}
    for redundant in (0, 16, 32):
        phy2log = policy.rebalance_experts(
            EplbStats(
                global_expert_load_window=weight,
                num_replicas=288 + redundant,
                num_groups=1,
                num_nodes=2,
                num_gpus=16,
            )
        )
        _, logcnt = compute_logical_maps(phy2log, 288)
        ratios[redundant] = _rank_imbalance_ratio(weight, phy2log, logcnt, ep_size=16)

    assert ratios[32] < ratios[16] < ratios[0]
    assert ratios[32] < 1.05


def test_glm5next_causal_lm_and_vlm_register_moe_parameters(monkeypatch):
    """Glm5NextForCausalLM and VLM wrapper expose EPLB MoE metadata."""
    (
        Glm5NextDecoderLayer,
        Glm5NextForCausalLM,
        Glm5NextForConditionalGeneration,
        Glm5NextMoE,
        _,
    ) = _import_glm5next_model_classes(monkeypatch)

    dense_layers = [
        _make_stub_decoder_layer(Glm5NextDecoderLayer, nn.Identity()) for _ in range(3)
    ]
    moe_layers = [
        _make_stub_decoder_layer(Glm5NextDecoderLayer, _make_stub_moe_mlp(Glm5NextMoE))
        for _ in range(42)
    ]

    lm: Any = Glm5NextForCausalLM.__new__(Glm5NextForCausalLM)
    nn.Module.__init__(lm)
    lm.config = SimpleNamespace(n_group=None)
    lm.model = SimpleNamespace(layers=nn.ModuleList(dense_layers + moe_layers))
    lm.set_moe_parameters()
    mlp_layers: list[Any] = lm.moe_mlp_layers

    assert is_mixture_of_experts(lm)
    assert lm.num_moe_layers == 42
    assert lm.num_expert_groups == 1
    assert lm.num_logical_experts == 288
    assert lm.num_redundant_experts == 32
    assert lm.num_physical_experts == 320
    assert lm.num_local_physical_experts == 20

    vlm: Any = Glm5NextForConditionalGeneration.__new__(
        Glm5NextForConditionalGeneration
    )
    nn.Module.__init__(vlm)
    vlm.language_model = lm
    vlm.set_moe_parameters()

    assert is_mixture_of_experts(vlm)
    assert vlm.num_moe_layers == 42
    assert vlm.num_physical_experts == 320
    assert vlm.num_local_physical_experts == 20

    vlm.update_physical_experts_metadata(
        num_physical_experts=320, num_local_physical_experts=20
    )
    assert mlp_layers[0].experts.update_expert_map.call_count == 1
    assert mlp_layers[-1].experts.update_expert_map.call_count == 1


def test_glm5next_mtp_layer_eplb_registration(monkeypatch):
    """GLM-5.3-Flash 45th MTP MoE layer registers cleanly with EPLBController."""
    (
        Glm5NextDecoderLayer,
        _,
        _,
        Glm5NextMoE,
        Glm5NextMTP,
    ) = _import_glm5next_model_classes(monkeypatch)

    mtp_moe = _make_stub_moe_mlp(
        Glm5NextMoE, num_logical=288, num_redundant=32, ep_size=16
    )
    mtp_layer = SimpleNamespace(
        mtp_block=_make_stub_decoder_layer(Glm5NextDecoderLayer, mtp_moe)
    )

    mtp = Glm5NextMTP.__new__(Glm5NextMTP)
    nn.Module.__init__(mtp)
    mtp.config = SimpleNamespace(num_nextn_predict_layers=1, n_group=None)
    mtp.model = SimpleNamespace(layers={"45": mtp_layer})
    mtp.set_moe_parameters()

    assert is_mixture_of_experts(mtp)
    assert mtp.num_moe_layers == 1
    assert mtp.num_expert_groups == 1
    assert mtp.num_logical_experts == 288
    assert mtp.num_redundant_experts == 32
    assert mtp.num_physical_experts == 320
    assert mtp.num_local_physical_experts == 20

    controller = eplb.EPLBController(
        parallel_config=SimpleNamespace(enable_eplb=True, enable_elastic_ep=False),
        device=torch.device("cpu"),
    )
    fake_state = MagicMock()
    controller.state = fake_state

    draft_model_config = SimpleNamespace(model="glm5.3-flash-mtp", is_moe=True)
    spec_config = SimpleNamespace(
        draft_model_config=draft_model_config,
        draft_enable_eplb=True,
        speculator_config=MTPSpeculatorConfig.__new__(MTPSpeculatorConfig),
    )
    speculator = SimpleNamespace(model=mtp, set_eplb_state=MagicMock())

    registered = controller.maybe_register_speculator(
        speculator, spec_config, load_dummy_weights=False
    )
    assert registered is True
    fake_state.add_model.assert_called_once_with(
        mtp,
        draft_model_config,
        model_name="glm5.3-flash-mtp (draft)",
    )
    speculator.set_eplb_state.assert_called_once_with(fake_state)


@pytest.mark.parametrize("model_type", ["glm5_next", "glm5_next_text"])
def test_glm5next_mtp_config_override_and_arch_convertor(model_type: str):
    """SpeculativeConfig override and ModelArchConfigConvertor support glm5_next_mtp."""

    class _FakeHFConfig:
        def __init__(self, mtype: str):
            self.model_type = mtype
            self.num_nextn_predict_layers = 1
            self.kv_lora_rank = 512
            self.architectures = ["Glm5NextForCausalLM"]

        def get_text_config(self):
            return self

        def update(self, values: dict):
            for k, v in values.items():
                setattr(self, k, v)

    hf_cfg = _FakeHFConfig(model_type)
    overridden = SpeculativeConfig.hf_config_override(hf_cfg)
    assert overridden.model_type == "glm5_next_mtp"
    assert overridden.architectures == ["Glm5NextMTPModel"]
    assert overridden.n_predict == 1

    convertor_cls = MODEL_ARCH_CONFIG_CONVERTORS["glm5_next_mtp"]
    assert convertor_cls is GLM4MoeMTPModelArchConfigConvertor
    convertor = convertor_cls(overridden, overridden)
    assert convertor.get_num_hidden_layers() == 1
    assert convertor.is_deepseek_mla() is True


def test_autoregressive_speculator_prepares_eplb_before_multi_step_decode(monkeypatch):
    """_prepare_eplb_forward runs once outside CUDA graph replay."""
    events: list[tuple[str, int]] = []

    class _ConcreteTargetDependentAR(TargetDependentARSpeculator):
        def load_draft_model(self, *args, **kwargs):
            return None

    spec: Any = _ConcreteTargetDependentAR.__new__(_ConcreteTargetDependentAR)
    spec.dp_size = 1
    spec.dp_rank = 0
    spec.decode_cudagraph_manager = None
    spec.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace())
    spec.supports_decode_metadata_update = True
    spec._prepare_decode_inputs = MagicMock()
    spec.on_multi_step_decode_begin = lambda n: events.append(("begin", n))
    spec._prepare_eplb_forward = lambda n: events.append(("eplb", n))
    spec._run_fused_multi_step_decode = lambda n, *args: events.append(("decode", n))
    spec.on_multi_step_decode_end = lambda n: events.append(("end", n))

    monkeypatch.setattr(
        "vllm.v1.worker.gpu.spec_decode.autoregressive.speculator.dispatch_cg_and_sync_dp",
        lambda *args, **kwargs: (SimpleNamespace(), None),
    )

    AutoRegressiveSpeculator._run_multi_step_decode(
        spec,
        input_batch=SimpleNamespace(),
        num_rejected=torch.zeros(5, dtype=torch.int32),
        num_reqs=5,
        skip_attn=False,
        dp_sync_state=None,
        seq_lens_cpu_upper_bound=torch.ones(5, dtype=torch.int32),
        is_profile=False,
        num_speculative_steps=3,
    )
    assert events == [("begin", 5), ("eplb", 5), ("decode", 5), ("end", 5)]

    # Verify _decode does not invoke _prepare_eplb_forward inside graph body.
    spec2: Any = _ConcreteTargetDependentAR.__new__(_ConcreteTargetDependentAR)
    spec2._prepare_eplb_forward = MagicMock(
        side_effect=AssertionError("_prepare_eplb_forward must run outside _decode")
    )
    spec2.idx_mapping = torch.arange(8, dtype=torch.int32)
    spec2.sample_src_positions = torch.zeros(8, dtype=torch.int32)
    spec2.temperature = torch.zeros(8)
    spec2.seeds = torch.zeros(8, dtype=torch.int64)
    spec2.current_draft_step = 0
    spec2.draft_logits = None
    spec2.hidden_states = torch.zeros(8, 4)
    spec2.input_buffers = SimpleNamespace(
        input_ids=torch.zeros(8, dtype=torch.int32),
        positions=torch.zeros(8, dtype=torch.int32),
    )
    spec2.draft_tokens = torch.zeros(8, 3, dtype=torch.int32)
    spec2.max_model_len_gpu = torch.tensor(2048, dtype=torch.int32)
    spec2._run_model = MagicMock(return_value=(torch.zeros(8, 4), torch.zeros(8, 4)))
    spec2.sample_draft = MagicMock(return_value=torch.zeros(5, dtype=torch.int32))
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator.update_draft_inputs",
        lambda *args, **kwargs: None,
    )
    spec2._decode(
        num_reqs=5,
        num_tokens_padded=8,
        attn_metadata=None,
        slot_mappings=None,
        num_tokens_across_dp=None,
        cudagraph_runtime_mode=SimpleNamespace(),
        num_speculative_steps=3,
    )
    spec2._prepare_eplb_forward.assert_not_called()


def test_sparse_indexer_helpers_avoid_host_sync():
    """Sparse indexer layout/prefill helpers avoid .item() via host metadata."""
    no_sync_lens = _NoSyncTensor(torch.tensor([4, 4, 4], dtype=torch.int32))

    # 1. Per-request metadata path (uniform)
    meta_per_req = SimpleNamespace(
        per_req_decode_lens=no_sync_lens,
        decode_is_uniform=True,
        write_max_decode_len=4,
        requires_padding=False,
        decode_lens=no_sync_lens,
    )
    use_uniform, group_lens, lmax = _resolve_kpool_decode_layout(meta_per_req, 3, 12)
    assert use_uniform is True
    assert group_lens is no_sync_lens
    assert lmax == 4

    # 2. Legacy path without per_req_decode_lens: uniform must NOT call .item()
    meta_legacy_uniform = SimpleNamespace(
        per_req_decode_lens=None,
        decode_is_uniform=True,
        write_max_decode_len=0,
        requires_padding=False,
        decode_lens=no_sync_lens,
    )
    use_uniform, _, lmax = _resolve_kpool_decode_layout(meta_legacy_uniform, 3, 12)
    assert use_uniform is True
    assert lmax == 4

    # 3. Legacy path with host write_max_decode_len must NOT call .item()
    meta_legacy_non_uniform = SimpleNamespace(
        per_req_decode_lens=None,
        decode_is_uniform=False,
        write_max_decode_len=4,
        requires_padding=True,
        decode_lens=no_sync_lens,
    )
    use_uniform, _, lmax = _resolve_kpool_decode_layout(meta_legacy_non_uniform, 3, 9)
    assert use_uniform is False
    assert lmax == 4

    # 4. _is_short_prefill uses host max_prefill_seq_len or max_seq_len without .item()
    no_sync_pos = _NoSyncTensor(torch.tensor([10, 11, 0, 1, 2], dtype=torch.int32))
    assert (
        _is_short_prefill(
            SimpleNamespace(max_prefill_seq_len=3),
            max_seq_len=4096,
            positions=no_sync_pos,
            num_decode_tokens=2,
            num_tokens=5,
            topk_tokens=2048,
        )
        is True
    )
    assert (
        _is_short_prefill(
            SimpleNamespace(max_prefill_seq_len=-1),
            max_seq_len=128,
            positions=no_sync_pos,
            num_decode_tokens=2,
            num_tokens=5,
            topk_tokens=2048,
        )
        is True
    )
    # Falls back to positions max when both host bounds exceed topk_tokens.
    real_pos = torch.tensor([3000, 3001, 0, 1, 2], dtype=torch.int32)
    assert (
        _is_short_prefill(
            SimpleNamespace(max_prefill_seq_len=-1),
            max_seq_len=3002,
            positions=real_pos,
            num_decode_tokens=2,
            num_tokens=5,
            topk_tokens=2048,
        )
        is True
    )


def _make_offline_mamba_vllm_config(*, num_spec: int = 3):
    """Build a minimal VllmConfig stub without network or HF hub access."""
    return SimpleNamespace(
        num_speculative_tokens=num_spec,
        additional_config={},
        model_config=SimpleNamespace(
            max_model_len=2048,
            is_hybrid=True,
            dtype=torch.bfloat16,
            hf_text_config=SimpleNamespace(
                linear_key_head_dim=128,
                linear_value_head_dim=128,
            ),
            get_num_layers_by_block_type=lambda *_args, **_kwargs: 1,
        ),
        cache_config=SimpleNamespace(
            block_size=16,
            enable_prefix_caching=False,
            mamba_cache_mode="none",
            mamba_block_size=16,
            prefix_caching_hash_algo="sha256",
            prefix_match_unit=None,
            use_replayssm=False,
            use_kda_recoverssm=False,
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=16,
            max_num_batched_tokens=256,
            async_scheduling=False,
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=SimpleNamespace(has_full_cudagraphs=lambda: False),
            static_forward_context={},
            max_cudagraph_capture_size=None,
        ),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=num_spec,
            max_num_new_slots_for_drafting=0,
            method="mtp",
            use_replayssm=False,
            enable_adaptive_verification=False,
            uses_dynamic_speculative_decoding=lambda: False,
        ),
        attention_config=SimpleNamespace(
            mamba_attention_backend=None,
            gdn_prefill_backend="fla",
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            tensor_parallel_size=1,
        ),
        kv_transfer_config=None,
    )


def test_kda_and_gdn_mixed_spec_metadata_uses_precomputed_index_select(monkeypatch):
    """Mixed spec/non-spec batches transfer int64 row indices via async_tensor_h2d."""
    if not torch.cuda.is_available():
        monkeypatch.setattr("vllm.utils.torch_utils.PIN_MEMORY", False)
        monkeypatch.setattr("vllm.v1.attention.backends.utils.PIN_MEMORY", False)
    vllm_config = _make_offline_mamba_vllm_config(num_spec=3)
    kv_cache_spec = MambaSpec(
        shapes=((2, 4), (2, 4, 4)),
        dtypes=(torch.float32, torch.float32),
        block_size=16,
    )

    common_meta = create_common_attn_metadata(
        BatchSpec(seq_lens=[4, 20, 4, 10], query_lens=[4, 6, 4, 1]),
        block_size=16,
        device=torch.device("cpu"),
    )
    # 2 spec-verify requests (rows 0, 2) + 1 prefill (row 1) + 1 plain decode (row 3)
    common_meta = common_meta.replace(
        is_prefilling=torch.tensor([False, True, False, False]),
        block_table_tensor=torch.arange(16, dtype=torch.int32).view(4, 4),
    )
    num_accepted = torch.tensor([2, 0, 3, 0], dtype=torch.int32)
    num_draft = torch.tensor([3, -1, 3, -1], dtype=torch.int32)

    kda_h2d_dtypes: list[torch.dtype | None] = []
    gdn_h2d_dtypes: list[torch.dtype | None] = []
    orig_kda_h2d = __import__(
        "vllm.models.kimi_k3.nvidia.kda_metadata", fromlist=["async_tensor_h2d"]
    ).async_tensor_h2d
    orig_gdn_h2d = __import__(
        "vllm.v1.attention.backends.gdn_attn", fromlist=["async_tensor_h2d"]
    ).async_tensor_h2d

    def _spy_kda_h2d(data, dtype=None, **kwargs):
        kda_h2d_dtypes.append(dtype)
        return orig_kda_h2d(data, dtype=dtype, **kwargs)

    def _spy_gdn_h2d(data, dtype=None, **kwargs):
        gdn_h2d_dtypes.append(dtype)
        return orig_gdn_h2d(data, dtype=dtype, **kwargs)

    monkeypatch.setattr(
        "vllm.models.kimi_k3.nvidia.kda_metadata.async_tensor_h2d",
        _spy_kda_h2d,
    )
    monkeypatch.setattr(
        "vllm.v1.attention.backends.gdn_attn.async_tensor_h2d",
        _spy_gdn_h2d,
    )

    kda_builder = KimiK3KDAMetadataBuilder(
        kv_cache_spec=kv_cache_spec,
        layer_names=["layer.0"],
        vllm_config=vllm_config,
        device=torch.device("cpu"),
    )
    gdn_builder = GDNAttentionMetadataBuilder(
        kv_cache_spec=kv_cache_spec,
        layer_names=["layer.0"],
        vllm_config=vllm_config,
        device=torch.device("cpu"),
    )

    kda_meta = kda_builder.build(
        common_prefix_len=0,
        common_attn_metadata=common_meta,
        num_accepted_tokens=num_accepted,
        num_decode_draft_tokens_cpu=num_draft,
    )
    gdn_meta = gdn_builder.build(
        common_prefix_len=0,
        common_attn_metadata=common_meta,
        num_accepted_tokens=num_accepted,
        num_decode_draft_tokens_cpu=num_draft,
    )

    assert kda_h2d_dtypes.count(torch.int64) >= 2
    assert gdn_h2d_dtypes.count(torch.int64) >= 2
    assert kda_meta.num_spec_decodes == 2
    assert gdn_meta.num_spec_decodes == 2
    torch.testing.assert_close(
        kda_meta.spec_state_indices_tensor, gdn_meta.spec_state_indices_tensor
    )
    torch.testing.assert_close(
        kda_meta.non_spec_state_indices_tensor,
        gdn_meta.non_spec_state_indices_tensor,
    )
    torch.testing.assert_close(
        kda_meta.spec_query_start_loc, gdn_meta.spec_query_start_loc
    )
    torch.testing.assert_close(
        kda_meta.non_spec_query_start_loc, gdn_meta.non_spec_query_start_loc
    )
    torch.testing.assert_close(
        kda_meta.num_accepted_tokens, gdn_meta.num_accepted_tokens
    )
    torch.testing.assert_close(kda_meta.has_initial_state, gdn_meta.has_initial_state)
    assert gdn_meta.spec_sequence_masks is not None
