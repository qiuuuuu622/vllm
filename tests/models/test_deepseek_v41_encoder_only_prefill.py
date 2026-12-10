# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file

from vllm.config import (
    AttentionConfig,
    KernelConfig,
    KVTransferConfig,
    ParallelConfig,
    VllmConfig,
)
from vllm.model_executor.model_loader.weight_snapshot_key import config_identity
from vllm.model_executor.model_loader.weight_utils import (
    filter_safetensors_files_by_weight_name,
    instanttensor_weights_iterator,
    safetensors_weights_iterator,
)
from vllm.model_executor.models.utils import PPMissingLayer
from vllm.models.deepseek_v41.attention import (
    DeepseekV4Attention,
    DeepseekV4GlobalCacheWriter,
)
from vllm.models.deepseek_v41.nvidia import model as dsv41_model
from vllm.models.deepseek_v41.nvidia.model import (
    DeepseekV4EncoderBoundaryLayer,
    is_dsv41_encoder_only_unused_weight,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


def test_official_index_sources_do_not_move_encoder_only_boundary(monkeypatch):
    """Later indexers share L20 K; they must not move the producer cut."""

    class ConstructionReached(Exception):
        pass

    def stop_after_topology_check():
        raise ConstructionReached

    monkeypatch.setattr(dsv41_model, "_use_sequence_parallel", lambda _: False)
    monkeypatch.setattr(dsv41_model.torch.cuda, "Stream", stop_after_topology_check)
    hf_config = SimpleNamespace(
        num_hidden_layers=40,
        kv_source_layer_ids=[2, 8, 14, 20],
        index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
        engram_layer_ids=[1, 14],
        vocab_size=128,
        hc_eps=1e-6,
        hc_mult=2,
        hidden_size=8,
        rms_norm_eps=1e-6,
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config),
        quant_config=None,
        parallel_config=SimpleNamespace(
            enable_expert_parallel=False,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            data_parallel_size=1,
            tensor_parallel_size=1,
            use_ubatching=False,
        ),
        kernel_config=SimpleNamespace(moe_backend="CUTLASS"),
        speculative_config=None,
        kv_transfer_config=None,
        cache_config=SimpleNamespace(
            enable_prefix_caching=True,
            swa_bounded_replay=True,
        ),
        is_dsv41_encoder_only_prefill=True,
    )

    with pytest.raises(ConstructionReached):
        dsv41_model.DeepseekV4Model(vllm_config=vllm_config)


class _Embedding(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.reduce_results = True

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return input_ids.to(torch.float32).unsqueeze(1).expand(-1, 2)


class _RecordingLayer(dsv41_model.DeepseekV4DecoderLayer):
    def __init__(self) -> None:
        torch.nn.Module.__init__(self)
        self.full_calls = 0
        self.cache_calls = 0
        self.global_cache: torch.Tensor | None = None
        self.last_group = None
        self.last_full_positions: torch.Tensor | None = None

    def forward(self, x, *args, **kwargs):
        self.full_calls += 1
        x = x + 1
        state = torch.ones_like(x)
        return x, state, state, state, state, None

    def write_global_cache(
        self, x, positions, *args, group=None, full_positions=None, **kwargs
    ):
        self.cache_calls += 1
        self.global_cache = x.clone()
        self.last_group = group
        self.last_full_positions = full_positions
        return x


def _make_stub_model(decoder_replay_start: int, *, token_parallel_step: bool = False):
    model = dsv41_model.DeepseekV4Model.__new__(dsv41_model.DeepseekV4Model)
    torch.nn.Module.__init__(model)
    layers: list[torch.nn.Module] = [_RecordingLayer() for _ in range(21)] + [
        PPMissingLayer() for _ in range(19)
    ]
    model.embed_tokens = _Embedding()
    model.layers = torch.nn.ModuleList(layers)
    model.start_layer = 0
    model.end_layer = 21
    model.use_native_mega_moe = False
    model.use_mega_gate = False
    model.engram_hash = None
    model.engram_dp_shared_memory = False
    model.use_sequence_parallel = False
    model.token_parallel_end = 20 if token_parallel_step else 0
    model.token_parallel_step = token_parallel_step
    model.parallel_config = SimpleNamespace(
        prefill_context_parallel_size=1,
        enable_expert_parallel=False,
    )
    model.aux_hidden_state_layers = set()
    model.encoder_only_prefill = True
    model.encoder_only_boundary_layer = 20
    model.decoder_replay_start = decoder_replay_start
    model.decoder_replay_layers = Mock()
    model.norm = PPMissingLayer()
    return model, layers


@pytest.mark.parametrize("decoder_replay_start", [20, 21, 40])
def test_encoder_only_prefill_stops_at_global_cache_boundary(
    monkeypatch, decoder_replay_start
):
    """The 40-layer path runs 20 full layers (L0..19) plus L20 producer only."""
    monkeypatch.setattr(
        dsv41_model,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    model, layers = _make_stub_model(decoder_replay_start)

    input_ids = torch.tensor([2, 3])
    output = model(input_ids, torch.arange(2), None)

    expected_boundary_input = model.embed_input_ids(input_ids) + 20
    torch.testing.assert_close(output, expected_boundary_input)
    boundary = layers[20]
    assert isinstance(boundary, _RecordingLayer)
    torch.testing.assert_close(boundary.global_cache, expected_boundary_input)
    assert sum(layer.full_calls for layer in layers[:21]) == 20
    assert sum(layer.cache_calls for layer in layers[:21]) == 1
    assert boundary.full_calls == 0
    assert all(isinstance(layer, PPMissingLayer) for layer in layers[21:])
    model.decoder_replay_layers.assert_not_called()


def test_encoder_only_prefill_token_parallel_hands_off_boundary_write(monkeypatch):
    """Under VLLM_DSV41_TOKEN_PARALLEL, L20 writes from token shards cleanly."""
    tp_group = object()
    monkeypatch.setattr(
        dsv41_model,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(dsv41_model, "dbo_enabled", lambda: True)
    monkeypatch.setattr(dsv41_model, "dbo_should_serialize_comm", lambda: False)
    monkeypatch.setattr(dsv41_model, "dbo_in_handoff_slot", lambda: False)
    monkeypatch.setattr(dsv41_model, "sp_reduce_scatter", lambda t: t[:1])
    monkeypatch.setattr(dsv41_model, "sp_shard", lambda t: t[:1])
    monkeypatch.setattr(dsv41_model, "get_token_parallel_group", lambda: tp_group)

    model, layers = _make_stub_model(20, token_parallel_step=True)
    positions = torch.arange(4)
    model(torch.tensor([2, 3, 4, 5]), positions, None)

    boundary = layers[20]
    assert isinstance(boundary, _RecordingLayer)
    assert boundary.cache_calls == 1
    assert boundary.last_group is tp_group
    assert boundary.last_full_positions is positions


def test_global_cache_writer_publishes_same_latent_to_main_and_indexer():
    positions = torch.arange(4)
    hidden_states = torch.randn(4, 8)
    score = torch.randn(4, 8)
    latent = torch.randn(4, 8)
    compressor = Mock(return_value=latent)
    indexer = SimpleNamespace(owns_k=True, insert_cache=Mock())
    attention = SimpleNamespace(
        compressor=compressor,
        indexer=indexer,
        is_kv_source=True,
        layer_id=20,
        aux_stream_list=None,
        ln_events=[None, None],
        indexer_rotary_emb=object(),
        rotary_emb=object(),
        _compressor_kv_score=Mock(return_value=score),
    )

    DeepseekV4Attention.write_global_cache(attention, positions, hidden_states)

    attention._compressor_kv_score.assert_called_once_with(hidden_states)
    compressor.assert_called_once_with(score, positions)
    compressor.insert_cache.assert_called_once_with(
        latent, positions, attention.rotary_emb
    )
    indexer.insert_cache.assert_called_once_with(
        latent, positions, attention.indexer_rotary_emb
    )


def test_global_cache_writer_sharded_all_gathers_and_slices_to_full_positions():
    shard_positions = torch.arange(2)
    full_positions = torch.arange(3)
    hidden_states = torch.randn(2, 8)
    score = torch.randn(2, 8)
    shard_latent = torch.randn(2, 8)
    gathered_latent = torch.randn(4, 8)
    compressor = Mock(return_value=shard_latent)
    indexer = SimpleNamespace(owns_k=True, insert_cache=Mock())
    group = SimpleNamespace(all_gather=Mock(return_value=gathered_latent))
    writer = SimpleNamespace(
        compressor=compressor,
        indexer=indexer,
        aux_stream_list=None,
        ln_events=[None, None],
        indexer_rotary_emb=object(),
        rotary_emb=object(),
        _compressor_kv_score=Mock(return_value=score),
    )

    DeepseekV4GlobalCacheWriter.write_global_cache(
        writer,
        shard_positions,
        hidden_states,
        group=group,
        full_positions=full_positions,
    )

    compressor.assert_called_once_with(score, shard_positions, group=group)
    group.all_gather.assert_called_once_with(shard_latent, dim=0)
    torch.testing.assert_close(
        compressor.insert_cache.call_args.args[0], gathered_latent[:3]
    )
    assert compressor.insert_cache.call_args.args[1] is full_positions
    torch.testing.assert_close(
        indexer.insert_cache.call_args.args[0], gathered_latent[:3]
    )
    assert indexer.insert_cache.call_args.args[1] is full_positions


@pytest.mark.parametrize(
    ("weight_name", "expected_unused"),
    [
        # Kept: embeddings, full L0..19, and L20 global-cache producer weights
        ("embed.weight", False),
        ("model.embed_tokens.weight", False),
        ("layers.0.attn.wq_b.weight", False),
        ("layers.19.ffn.experts.0.w1.weight", False),
        ("layers.20.attn_norm.weight", False),
        ("layers.20.hc_attn_fn", False),
        ("layers.20.hc_attn_base", False),
        ("layers.20.hc_attn_scale", False),
        ("layers.20.attn.compressor.wkv.weight", False),
        ("layers.20.attn.compressor.wkv.scale", False),
        ("layers.20.attn.compressor.fused_wkv_wgate.weight", False),
        ("layers.20.attn.compressor.norm.weight", False),
        ("layers.20.attn.indexer.wk.weight", False),
        ("layers.20.attn.indexer.k_norm.weight", False),
        ("language_model.model.layers.20.attn.compressor.norm.weight", False),
        # Dropped: L20 non-global-cache weights
        ("layers.20.attn.wq_a.weight", True),
        ("layers.20.attn.wkv.weight", True),
        ("layers.20.attn.wq_b.weight", True),
        ("layers.20.attn.q_norm.weight", True),
        ("layers.20.attn.kv_norm.weight", True),
        ("layers.20.attn.wo_a.weight", True),
        ("layers.20.attn.wo_b.weight", True),
        ("layers.20.attn.attn_sink", True),
        ("layers.20.attn.indexer.wq_b.weight", True),
        ("layers.20.attn.indexer.weights_proj.weight", True),
        ("layers.20.ffn.gate.weight", True),
        ("layers.20.ffn.experts.0.w1.weight", True),
        ("layers.20.ffn.shared_experts.w1.weight", True),
        ("layers.20.ffn_norm.weight", True),
        ("layers.20.hc_ffn_fn", True),
        ("layers.20.hc_ffn_base", True),
        ("layers.20.hc_ffn_scale", True),
        # Dropped: L21..39 full decoder replay layers, final norm, lm_head, mtp
        ("layers.21.attn_norm.weight", True),
        ("layers.21.ffn.experts.0.w1.weight", True),
        ("layers.39.ffn.shared_experts.w2.weight", True),
        ("model.layers.24.attn.indexer.wq_b.weight", True),
        ("language_model.model.layers.39.attn.wo_b.weight", True),
        ("norm.weight", True),
        ("model.norm.weight", True),
        ("head.weight", True),
        ("lm_head.weight", True),
        ("language_model.lm_head.weight", True),
        ("mtp.0.weight", True),
    ],
)
def test_encoder_only_unused_weight_filter_exact_boundary(weight_name, expected_unused):
    assert is_dsv41_encoder_only_unused_weight(weight_name, 20) is expected_unused


def test_encoder_only_boundary_layer_and_load_weights_skip_omitted_params(monkeypatch):
    """L21..39 / norm / lm_head allocate 0 params and load_weights ignores them."""
    model = dsv41_model.DeepseekV4Model.__new__(dsv41_model.DeepseekV4Model)
    torch.nn.Module.__init__(model)
    model.quant_config = None
    model.use_sequence_parallel = False
    model.encoder_only_prefill = True
    model.encoder_only_boundary_layer = 20

    boundary = DeepseekV4EncoderBoundaryLayer.__new__(DeepseekV4EncoderBoundaryLayer)
    torch.nn.Module.__init__(boundary)
    boundary.ffn = None
    boundary.engram = None
    boundary.token_parallel = False
    boundary.attn_norm = torch.nn.Module()
    boundary.attn_norm.weight = torch.nn.Parameter(torch.zeros(4), requires_grad=False)
    boundary.hc_attn_scale = torch.nn.Parameter(torch.zeros(3), requires_grad=False)

    dummy_full_layers = []
    for _ in range(20):
        layer = dsv41_model.DeepseekV4DecoderLayer.__new__(
            dsv41_model.DeepseekV4DecoderLayer
        )
        torch.nn.Module.__init__(layer)
        layer.engram = None
        layer.token_parallel = False
        layer.ffn = SimpleNamespace(
            defer_finalize=Mock(),
            experts=torch.nn.Module(),
        )
        dummy_full_layers.append(layer)

    model.layers = torch.nn.ModuleList(
        dummy_full_layers + [boundary] + [PPMissingLayer() for _ in range(19)]
    )
    model.start_layer = 0
    model.end_layer = 21
    model.norm = PPMissingLayer()
    model.get_expert_mapping = lambda: []  # type: ignore[method-assign]

    # Omitted layers and norm allocate zero parameters.
    omitted_params = sum(
        p.numel() for layer in model.layers[21:] for p in layer.parameters()
    )
    assert omitted_params == 0
    assert sum(p.numel() for p in model.norm.parameters()) == 0
    assert boundary.ffn is None

    # defer_moe_finalize handles DeepseekV4EncoderBoundaryLayer as L19's successor.
    monkeypatch.setattr(dsv41_model, "defers_every_moe_finalize", lambda: False)
    dsv41_model.defer_moe_finalize(
        list(model.layers[:21]), replay_start=None, fuse_mhc_all_reduce=True
    )
    for layer in dummy_full_layers:
        cast(Mock, layer.ffn.defer_finalize).assert_called_once_with()

    # load_weights loads kept L20 weights and cleanly skips omitted L20/L21..39/norm.
    loaded = model.load_weights(
        [
            ("layers.20.attn_norm.weight", torch.ones(4)),
            ("layers.20.hc_attn_scale", torch.full((3,), 2.0)),
            ("layers.20.ffn.experts.0.w1.weight", torch.randn(4, 4)),
            ("layers.20.attn.wo_b.weight", torch.randn(4, 4)),
            ("layers.20.attn.indexer.wq_b.weight", torch.randn(4, 4)),
            ("layers.21.attn_norm.weight", torch.randn(4)),
            ("layers.39.ffn.gate.weight", torch.randn(4, 4)),
            ("norm.weight", torch.randn(4)),
        ]
    )
    assert loaded == {"layers.20.attn_norm.weight", "layers.20.hc_attn_scale"}
    torch.testing.assert_close(boundary.attn_norm.weight, torch.ones(4))
    torch.testing.assert_close(boundary.hc_attn_scale, torch.full((3,), 2.0))


def test_encoder_only_loaders_skip_unused_shards_and_tensors(tmp_path, monkeypatch):
    """Both safetensors and InstantTensor drop omitted L20/L21..39 weights."""
    kept_shard = tmp_path / "model-00001-of-00002.safetensors"
    omitted_shard = tmp_path / "model-00002-of-00002.safetensors"
    save_file(
        {
            "layers.20.attn_norm.weight": torch.ones(4),
            "layers.20.attn.compressor.norm.weight": torch.ones(4),
            "layers.20.ffn.gate.weight": torch.zeros(4, 4),
            "layers.20.attn.wo_b.weight": torch.zeros(4, 4),
        },
        str(kept_shard),
    )
    save_file(
        {
            "layers.21.attn_norm.weight": torch.zeros(4),
            "layers.39.ffn.gate.weight": torch.zeros(4, 4),
            "head.weight": torch.zeros(8, 4),
        },
        str(omitted_shard),
    )
    is_unused = lambda name: is_dsv41_encoder_only_unused_weight(name, 20)

    selected = filter_safetensors_files_by_weight_name(
        [str(kept_shard), str(omitted_shard)], is_unused
    )
    assert selected == [str(kept_shard)]

    # Standard safetensors iterator skips omitted L20 tensors inside the mixed shard.
    yielded = dict(
        safetensors_weights_iterator(
            selected,
            use_tqdm_on_load=False,
            is_unused_weight=is_unused,
        )
    )
    assert set(yielded) == {
        "layers.20.attn_norm.weight",
        "layers.20.attn.compressor.norm.weight",
    }

    # InstantTensor iterator receives exact tensor_filter keeping collective PG.
    captured: dict[str, Any] = {}

    class _FakeSafeOpen:
        def __init__(self, files, **kwargs):
            captured["files"] = files
            captured.update(kwargs)
            self.total_tensor_size = 32

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def tensors(self):
            for name in captured["tensor_filter"]:
                yield name, torch.ones(4)

    fake_pg = object()
    monkeypatch.setitem(
        __import__("sys").modules,
        "instanttensor",
        SimpleNamespace(safe_open=_FakeSafeOpen),
    )
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.weight_utils.current_platform",
        SimpleNamespace(is_cuda=lambda: True, current_device=lambda: 0),
    )
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.weight_utils.get_world_group",
        lambda: SimpleNamespace(world_size=8, device_group=fake_pg),
    )
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.weight_utils.in_single_pp_stage",
        lambda: False,
    )

    it_yielded = dict(
        instanttensor_weights_iterator(
            selected,
            use_tqdm_on_load=False,
            is_unused_weight=is_unused,
        )
    )
    assert set(it_yielded) == {
        "layers.20.attn_norm.weight",
        "layers.20.attn.compressor.norm.weight",
    }
    assert captured["process_group"] is fake_pg
    assert set(captured["tensor_filter"]) == {
        "layers.20.attn_norm.weight",
        "layers.20.attn.compressor.norm.weight",
    }


def test_weight_snapshot_identity_separates_encoder_only_prefill():
    """Encoder-only P snapshots must never collide with full 40-layer D snapshots."""
    model = SimpleNamespace(
        compile_factors=lambda: {
            "hf_config": '{"architectures": ["DeepseekV41ForCausalLM"]}',
            "dtype": "torch.bfloat16",
            "quantization": "deepseek_v4_fp8",
            "max_model_len": 262144,
        },
        convert=None,
    )

    def _cfg(kv_transfer_config: KVTransferConfig | None) -> VllmConfig:
        cfg = SimpleNamespace(
            speculative_config=None,
            parallel_config=ParallelConfig(tensor_parallel_size=8),
            kernel_config=KernelConfig(),
            attention_config=AttentionConfig(),
            scheduler_config=SimpleNamespace(
                max_num_batched_tokens=16384, max_num_seqs=64
            ),
            engram_config=None,
            offload_config=None,
            cache_config=SimpleNamespace(cache_dtype="fp8_ds_mla"),
            kv_transfer_config=kv_transfer_config,
        )
        prop: Any = VllmConfig.is_dsv41_encoder_only_prefill
        cfg.is_dsv41_encoder_only_prefill = prop.fget(cfg)
        return cast(VllmConfig, cfg)

    full_d = config_identity(
        _cfg(
            KVTransferConfig(
                kv_connector="NixlConnector",
                kv_role="kv_consumer",
                dsv41_encoder_only_prefill=True,
            )
        ),
        model,
        "target",
        "",
    )
    plain_p = config_identity(
        _cfg(KVTransferConfig(kv_connector="NixlConnector", kv_role="kv_producer")),
        model,
        "target",
        "",
    )
    encoder_only_p = config_identity(
        _cfg(
            KVTransferConfig(
                kv_connector="MultiConnector",
                kv_role="kv_both",
                dsv41_encoder_only_prefill=True,
                kv_connector_extra_config={
                    "connectors": [
                        {"kv_connector": "NixlConnector", "kv_role": "kv_producer"},
                        {
                            "kv_connector": "MooncakeStoreConnector",
                            "kv_role": "kv_both",
                        },
                    ]
                },
            )
        ),
        model,
        "target",
        "",
    )

    assert full_d == plain_p
    assert "dsv41_encoder_only_prefill" not in full_d
    assert encoder_only_p != full_d
    assert encoder_only_p["dsv41_encoder_only_prefill"] is True
