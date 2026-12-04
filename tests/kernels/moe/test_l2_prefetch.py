# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MoE L2 prefetcher only warms the cache: data and results are unchanged,
and its side stream forks and joins inside CUDA graph capture."""

from types import SimpleNamespace

import pytest
import torch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import parallel_state
from vllm.model_executor.layers.fused_moe.l2_prefetch import (
    L2Prefetcher,
    get_l2_prefetcher,
    prefetch_next_attention,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import (
    FusedMoEKernelModularImpl,
)
from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts
from vllm.model_executor.models.utils import PPMissingLayer, compute_skip_topk_layers
from vllm.models.deepseek_v32.nvidia import model as deepseek_v32_model

pytestmark = pytest.mark.skipif(
    not L2Prefetcher.supported(), reason="TMA bulk prefetch needs SM90+"
)


def _make_shared_experts(layer: torch.nn.Module | None = None) -> SharedExperts:
    shared = SharedExperts.__new__(SharedExperts)
    torch.nn.Module.__init__(shared)
    shared._layer = (
        layer if layer is not None else torch.nn.Linear(64, 64, device="cuda")
    )
    shared._lora_fully_sharded = True
    shared.prefetch_after = ()
    shared._prefetch_after_table = None
    return shared


def _make_mk_impl(
    *,
    supports_async: bool,
    prefetcher,
    events: list,
) -> FusedMoEKernelModularImpl:
    def _finalize_async(*args):
        events.append("finalize_async")
        return None, lambda: events.append("receiver")

    mk_impl = object.__new__(FusedMoEKernelModularImpl)
    mk_impl.prepare_finalize = SimpleNamespace(
        supports_async=lambda: supports_async,
        supports_dbo=lambda: False,
        finalize=lambda *args: events.append("finalize"),
        finalize_async=_finalize_async,
    )
    mk_impl.fused_experts = SimpleNamespace(
        finalize_weight_and_reduce_impl=lambda: None,
    )
    mk_impl.l2_prefetcher = prefetcher
    return mk_impl


class _RecordingPrefetcher:
    """Forwards to the real L2Prefetcher while recording fork/join events."""

    def __init__(self, inner: L2Prefetcher, events: list):
        self._inner = inner
        self._events = events

    def fork(self, tensors, table=None) -> bool:
        self._events.append(("fork", tuple(tensors), table))
        return self._inner.fork(tensors, table)

    def join(self) -> None:
        self._events.append("join")
        self._inner.join()


def test_prefetch_leaves_data_unchanged():
    prefetcher = get_l2_prefetcher()
    assert prefetcher is not None
    weight = torch.randint(-128, 127, (64 << 20,), dtype=torch.int8, device="cuda")
    transposed = torch.randn(4096, 2048, device="cuda").t()
    expected = (weight.clone(), transposed.clone())
    assert prefetcher.fork((weight, None, transposed, torch.ones(4), object()))
    prefetcher.join()
    torch.accelerator.synchronize()
    assert torch.equal(weight, expected[0]) and torch.equal(transposed, expected[1])
    strided = torch.randn(64, 64, device="cuda")[:, ::2]
    assert not prefetcher.fork((None, torch.ones(4), strided))


def test_prefetch_inside_cuda_graph():
    prefetcher = get_l2_prefetcher()
    assert prefetcher is not None
    a = torch.randn(64, 4096, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    expected = a @ b
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        prefetcher.fork((b,))  # compile outside capture
        prefetcher.join()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            assert prefetcher.fork((b,))
            out = a @ b
            prefetcher.join()
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(out, expected)


def test_combine_prefetch_covers_next_attention():
    """Each MoE layer's combine stages the next layer's attention weights with
    one prebuilt launch; the last layer and dense layers stay empty."""

    def moe_layer(attn):
        shared = _make_shared_experts()
        experts = SimpleNamespace(shared_experts=shared)
        return SimpleNamespace(self_attn=attn, mlp=SimpleNamespace(experts=experts))

    attns = [torch.nn.Linear(1024, 1024, device="cuda") for _ in range(4)]
    dense = SimpleNamespace(self_attn=attns[0], mlp=torch.nn.Identity())
    layers = [dense, moe_layer(attns[1]), moe_layer(attns[2]), moe_layer(attns[3])]

    prefetch_next_attention(layers)

    first = layers[1].mlp.experts.shared_experts
    last = layers[3].mlp.experts.shared_experts
    assert first.prefetch_after == (attns[2],)
    assert last.prefetch_after == () and last.prefetch_after_table() is None
    table = first.prefetch_after_table()
    assert table is first.prefetch_after_table()
    expected = sum(
        p.untyped_storage().nbytes() // 16 * 16 for p in attns[2].parameters()
    )
    assert table.nbytes == expected
    prefetcher = get_l2_prefetcher()
    assert prefetcher is not None and prefetcher.fork((), table)
    prefetcher.join()


@pytest.mark.parametrize("supports_async", [False, True])
def test_finalize_prefetches_next_attention(supports_async: bool):
    """Both sync and async combine paths fork/join prefetch_after_table."""
    real_prefetcher = get_l2_prefetcher()
    assert real_prefetcher is not None

    events: list = []
    mk_impl = _make_mk_impl(
        supports_async=supports_async,
        prefetcher=_RecordingPrefetcher(real_prefetcher, events),
        events=events,
    )
    shared = _make_shared_experts()
    next_attn = torch.nn.Linear(256, 256, device="cuda")
    shared.prefetch_after = (next_attn,)

    buf = torch.empty((4, 64), dtype=torch.bfloat16, device="cuda")
    mk_impl._finalize(buf, buf, buf, buf, buf, False, shared, buf)

    table = shared.prefetch_after_table()
    assert table is not None and table.nbytes > 0
    if supports_async:
        assert events == [
            ("fork", tuple(shared.weights()), table),
            "finalize_async",
            "receiver",
            "join",
        ]
    else:
        assert events == [("fork", (), table), "finalize", "join"]

        # Verify CUDA graph capture and replay safety on the sync finalize path.
        events.clear()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                mk_impl._finalize(buf, buf, buf, buf, buf, False, shared, None)
        assert events == [("fork", (), table), "finalize", "join"]
        graph.replay()
        torch.accelerator.synchronize()


@pytest.mark.parametrize("supports_async", [False, True])
def test_finalize_prefetch_noop_when_disabled_or_empty(
    monkeypatch, supports_async: bool
):
    """VLLM_MOE_L2_PREFETCH=0, None table, and None shared_experts skip sync."""
    pf_stub = SimpleNamespace(num_dispatchers=lambda: 16)
    fe_stub = SimpleNamespace(
        router_weight_application=lambda: None,
        moe_config=SimpleNamespace(moe_parallel_config=None),
    )
    monkeypatch.setenv("VLLM_MOE_L2_PREFETCH", "0")
    assert FusedMoEKernelModularImpl(pf_stub, fe_stub).l2_prefetcher is None  # type: ignore[arg-type]
    monkeypatch.setenv("VLLM_MOE_L2_PREFETCH", "1")
    assert (
        FusedMoEKernelModularImpl(pf_stub, fe_stub).l2_prefetcher is get_l2_prefetcher()  # type: ignore[arg-type]
    )

    events: list = []
    disabled_mk = _make_mk_impl(
        supports_async=supports_async, prefetcher=None, events=events
    )
    shared = _make_shared_experts()
    shared.prefetch_after = (torch.nn.Linear(64, 64, device="cuda"),)
    buf = torch.empty((4, 64), dtype=torch.bfloat16, device="cuda")
    disabled_mk._finalize(buf, buf, buf, buf, buf, False, shared, buf)
    assert shared._prefetch_after_table is None

    real_prefetcher = get_l2_prefetcher()
    assert real_prefetcher is not None

    # shared_experts is None: zero fork/join calls.
    events.clear()
    enabled_mk = _make_mk_impl(
        supports_async=supports_async,
        prefetcher=_RecordingPrefetcher(real_prefetcher, events),
        events=events,
    )
    enabled_mk._finalize(buf, buf, buf, buf, buf, False, None, None)
    assert all(e != "join" and not isinstance(e, tuple) for e in events)

    if not supports_async:
        # Empty prefetch_after (last layer): None table skips fork/join.
        events.clear()
        last_shared = _make_shared_experts()
        enabled_mk._finalize(buf, buf, buf, buf, buf, False, last_shared, None)
        assert events == ["finalize"]

        # Capture before first eager warmup: skips building table and skips fork/join.
        events.clear()
        unwarmed = _make_shared_experts()
        unwarmed.prefetch_after = (torch.nn.Linear(64, 64, device="cuda"),)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                buf.zero_()
                enabled_mk._finalize(buf, buf, buf, buf, buf, False, unwarmed, None)
        assert unwarmed._prefetch_after_table is None
        assert events == ["finalize"]


@pytest.mark.parametrize(
    "pp_rank,pp_size",
    [(0, 1), (0, 2), (1, 2)],
    ids=["pp1", "pp2-stage0", "pp2-stage1"],
)
def test_deepseek_v32_model_wires_next_attention_prefetch(
    monkeypatch, pp_rank: int, pp_size: int
):
    """DeepseekV32Model wires next-attention L2 prefetch across full-indexer
    and shared-indexer layers while respecting PP stage boundaries."""
    config = SimpleNamespace(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=8,
        first_k_dense_replace=1,
        rms_norm_eps=1e-6,
        index_topk=8,
        index_topk_freq=4,
        index_skip_topk_offset=3,
    )
    skip_layers = compute_skip_topk_layers(config)
    assert skip_layers == {3, 4, 5, 7}

    class _StubV32Attention(torch.nn.Module):
        def __init__(self, has_indexer: bool):
            super().__init__()
            self.fused_qkv_a_proj = torch.nn.Linear(64, 64, bias=False, device="cuda")
            self.indexer = (
                torch.nn.Linear(64, 32, bias=False, device="cuda")
                if has_indexer
                else None
            )

    class _StubV32Layer(torch.nn.Module):
        def __init__(self, vllm_config, prefix, **kwargs):
            super().__init__()
            layer_idx = int(prefix.rsplit(".", 1)[-1])
            self.layer_idx = layer_idx
            self.self_attn = _StubV32Attention(has_indexer=layer_idx not in skip_layers)
            if layer_idx < config.first_k_dense_replace:
                self.mlp = torch.nn.Identity()
            else:
                self.mlp = SimpleNamespace(
                    experts=SimpleNamespace(shared_experts=_make_shared_experts())
                )

    pp_group = SimpleNamespace(
        rank_in_group=pp_rank,
        world_size=pp_size,
        is_first_rank=(pp_rank == 0),
        is_last_rank=(pp_rank == pp_size - 1),
    )
    monkeypatch.setattr(parallel_state, "get_pp_group", lambda: pp_group)
    monkeypatch.setattr(deepseek_v32_model, "get_pp_group", lambda: pp_group)
    monkeypatch.setattr(deepseek_v32_model, "DeepseekV32DecoderLayer", _StubV32Layer)
    monkeypatch.setattr(
        deepseek_v32_model,
        "make_input_embedding",
        lambda *args, **kwargs: torch.nn.Identity(),
    )
    monkeypatch.setattr(
        deepseek_v32_model, "has_full_vocab_on_rank", lambda *args: False
    )
    monkeypatch.setattr(
        deepseek_v32_model,
        "get_sparse_mla_index_group_max_rows",
        lambda *args: 16,
    )
    monkeypatch.setattr(
        deepseek_v32_model,
        "SparseMLAIndexGroupBuilder",
        lambda *args, **kwargs: None,
    )

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=config),
        quant_config=None,
        parallel_config=SimpleNamespace(
            use_sequence_parallel_moe=False,
            tensor_parallel_size=1,
            pipeline_parallel_size=pp_size,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            eplb_config=SimpleNamespace(num_redundant_experts=0),
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16),
        speculative_config=None,
        attention_config=SimpleNamespace(hisparse_config=None),
        lora_config=None,
    )

    with set_current_vllm_config(VllmConfig()):
        model = deepseek_v32_model.DeepseekV32Model(vllm_config=vllm_config)

    for idx in range(config.num_hidden_layers):
        layer = model.layers[idx]
        if idx < model.start_layer or idx >= model.end_layer:
            assert isinstance(layer, PPMissingLayer)
            continue
        if idx < config.first_k_dense_replace:
            assert isinstance(layer.mlp, torch.nn.Identity)
            continue

        shared = layer.mlp.experts.shared_experts
        if idx == model.end_layer - 1:
            assert shared.prefetch_after == ()
            assert shared.prefetch_after_table() is None
            continue

        next_attn = model.layers[idx + 1].self_attn
        assert shared.prefetch_after == (next_attn,)
        table = shared.prefetch_after_table()
        assert table is not None
        expected_bytes = sum(
            p.untyped_storage().nbytes() // 16 * 16 for p in next_attn.parameters()
        )
        assert table.nbytes == expected_bytes
        if (idx + 1) in skip_layers:
            assert next_attn.indexer is None
            assert table.nbytes == 64 * 64 * 4
        else:
            assert next_attn.indexer is not None
            assert table.nbytes == (64 * 64 + 64 * 32) * 4


def test_combine_prefetch_includes_next_eplb_slices():
    """Prefetch table stages only the next layer's contiguous EPLB slices."""
    eplb_map = torch.zeros((4, 256, 2), dtype=torch.int32, device="cuda")
    eplb_rep = torch.ones((4, 256), dtype=torch.int32, device="cuda")
    eplb_load = torch.zeros((4, 256), dtype=torch.int32, device="cuda")
    eplb_state = SimpleNamespace(
        logical_to_physical_map=eplb_map[2],
        logical_replica_count=eplb_rep[2],
        expert_load_view=eplb_load[2],
        should_record_tensor=torch.tensor(True, device="cuda"),
    )
    shared = _make_shared_experts()
    next_attn = torch.nn.Linear(64, 64, device="cuda")
    layers = [
        SimpleNamespace(
            self_attn=torch.nn.Linear(64, 64, device="cuda"),
            mlp=SimpleNamespace(experts=SimpleNamespace(shared_experts=shared)),
        ),
        SimpleNamespace(
            self_attn=next_attn,
            mlp=SimpleNamespace(
                experts=SimpleNamespace(shared_experts=None, eplb_state=eplb_state)
            ),
        ),
    ]
    prefetch_next_attention(layers)
    assert shared.prefetch_after_eplb is eplb_state
    table = shared.prefetch_after_table()
    assert table is not None
    attn_bytes = sum(p.numel() * p.element_size() for p in next_attn.parameters())
    eplb_bytes = (256 * 2 + 256 + 256) * 4
    assert table.nbytes == attn_bytes + eplb_bytes
    prefetcher = get_l2_prefetcher()
    assert prefetcher is not None and prefetcher.fork((), table)
    prefetcher.join()
    torch.accelerator.synchronize()
