# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Graham LPT warmup scheduler and model-generic wiring."""

from __future__ import annotations

import math
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm.distributed import parallel_state
from vllm.model_executor.warmup.scheduler import (
    WarmupCostTracker,
    estimate_shape_compile_weight,
    lpt_partition_by_rank,
    schedule_warmup_items_for_rank,
)


def _set_world(
    monkeypatch: pytest.MonkeyPatch,
    *,
    local_rank: int,
    world_size: int,
    node_count: int = 1,
) -> None:
    monkeypatch.setattr(
        parallel_state,
        "_WORLD",
        SimpleNamespace(local_rank=local_rank, world_size=world_size),
    )
    monkeypatch.setattr(parallel_state, "_NODE_COUNT", node_count)


def _makespan(bins: list[list[Any]], weights: dict[Any, float]) -> float:
    return max((sum(weights[item] for item in b) for b in bins), default=0.0)


@pytest.mark.parametrize("num_ranks", [2, 4, 8, 16])
def test_lpt_makespan_beats_strided_and_meets_graham_bound(num_ranks: int) -> None:
    """LPT strictly beats strided slicing on heavy-tailed durations and obeys
    Graham's `(4/3 - 1/(3m))` approximation ratio."""
    # Place heavy 1.8s compiles at strided indices (0, m, 2m) so fixed strided
    # slicing stacks all of them onto rank 0 while peers get 20ms compiles.
    durations: list[float] = [0.02] * (num_ranks * 3)
    durations[0] = 1.8
    durations[num_ranks] = 1.6
    durations[2 * num_ranks] = 1.4
    durations[1] = 0.7
    durations[num_ranks + 1] = 0.6
    items = list(range(len(durations)))
    weight_map = dict(zip(items, durations))

    lpt_bins = lpt_partition_by_rank(items, num_ranks, weight_fn=weight_map.__getitem__)
    strided_bins = [items[r::num_ranks] for r in range(num_ranks)]

    lpt_span = _makespan(lpt_bins, weight_map)
    strided_span = _makespan(strided_bins, weight_map)
    assert lpt_span < strided_span

    opt_lower = max(max(durations), sum(durations) / num_ranks)
    graham_ratio = 4.0 / 3.0 - 1.0 / (3.0 * num_ranks)
    assert lpt_span <= graham_ratio * opt_lower + 1e-9

    # Additional skewed geometric, bimodal, and quadratic distributions obey
    # Graham's `(4/3 - 1/(3m))` bound against a valid OPT lower bound:
    # `max(max_job, sum/m, p_m + p_{m+1})` (pigeonhole on top `m+1` jobs).
    for dist in (
        [0.01 * (1.7**i) for i in range(num_ranks * 4)],
        [2.0] * (num_ranks + 1) + [0.05] * (num_ranks * 2),
        [float(i % 7 + 1) ** 2 for i in range(num_ranks * 3 + 3)],
    ):
        seq = list(range(len(dist)))
        w = dict(zip(seq, dist))
        span = _makespan(
            lpt_partition_by_rank(seq, num_ranks, weight_fn=w.__getitem__), w
        )
        desc = sorted(dist, reverse=True)
        pigeonhole = (
            desc[num_ranks - 1] + desc[num_ranks] if len(desc) > num_ranks else 0.0
        )
        opt_lb = max(desc[0], sum(desc) / num_ranks, pigeonhole)
        assert span <= graham_ratio * opt_lb + 1e-9


@pytest.mark.parametrize("num_items", [3, 8, 25])
def test_schedule_disjoint_first_bins_and_exact_permutation(num_items: int) -> None:
    """Every rank executes an exact permutation of `items`; ranks start on
    disjoint LPT bins (wrapping evenly when `len(items) < world_size`)."""
    world_size = 8
    items = [f"k{i:02d}" for i in range(num_items)]
    weights = {k: 0.05 + ((i * 7) % 11) * 0.2 for i, k in enumerate(items)}
    num_bins = min(world_size, num_items)
    expected_bins = lpt_partition_by_rank(
        items, num_bins, weight_fn=weights.__getitem__
    )

    per_rank = [
        schedule_warmup_items_for_rank(
            items,
            weight_fn=weights.__getitem__,
            local_rank=rank,
            local_world_size=world_size,
        )
        for rank in range(world_size)
    ]

    first_slices: list[str] = []
    for rank, ordered in enumerate(per_rank):
        assert len(ordered) == len(items)
        assert set(ordered) == set(items)
        own_bin = expected_bins[rank % num_bins]
        assert ordered[: len(own_bin)] == own_bin
        expected_full = [
            x for off in range(num_bins) for x in expected_bins[(rank + off) % num_bins]
        ]
        assert ordered == expected_full
        if rank < num_bins:
            first_slices.extend(own_bin)

    assert len(first_slices) == len(items)
    assert set(first_slices) == set(items)


def test_single_rank_and_edge_cases_preserve_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    items = [100, 1, 50, 2]
    assert (
        schedule_warmup_items_for_rank(
            items, weight_fn=float, local_rank=0, local_world_size=1
        )
        == items
    )
    assert schedule_warmup_items_for_rank([], local_rank=3, local_world_size=8) == []
    assert schedule_warmup_items_for_rank([42], local_rank=3, local_world_size=8) == [
        42
    ]

    monkeypatch.setattr(parallel_state, "_WORLD", None)
    monkeypatch.setattr(parallel_state, "_NODE_COUNT", None)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    assert schedule_warmup_items_for_rank(items, weight_fn=float) == items

    with pytest.raises(ValueError, match="local_world_size"):
        lpt_partition_by_rank(items, 0)

    # Non-positive / non-finite weights sanitize safely instead of piling on bin 0.
    bad_weights = [0.0, -5.0, float("nan"), float("inf"), 0.0, -1.0]
    bins = lpt_partition_by_rank(
        list(range(len(bad_weights))),
        3,
        weight_fn=lambda i: bad_weights[i],
    )
    assert [len(b) for b in bins] == [2, 2, 2]


def test_estimate_shape_compile_weight_is_monotonic_and_rank_invariant() -> None:
    @dataclass(frozen=True)
    class _ShapeKey:
        device: torch.device
        m: int
        n: int
        flag: bool = True

    small = _ShapeKey(torch.device("cuda", 0), 16, 128)
    large = _ShapeKey(torch.device("cuda", 0), 5120, 16160)
    peer_rank = _ShapeKey(torch.device("cuda", 7), 5120, 16160)

    assert estimate_shape_compile_weight(large) > estimate_shape_compile_weight(small)
    assert estimate_shape_compile_weight(large) == estimate_shape_compile_weight(
        peer_rank
    )
    assert estimate_shape_compile_weight(4096) > estimate_shape_compile_weight(16)
    assert estimate_shape_compile_weight(
        {"a": 16, "b": torch.empty((8, 64))}
    ) == estimate_shape_compile_weight({"b": torch.empty((8, 64)), "a": 16})
    assert estimate_shape_compile_weight("opaque") == 1.0


def test_warmup_cost_tracker_measure_and_atomic_persistence(tmp_path: Path) -> None:
    cost_file = tmp_path / "nested" / "warmup_costs.json"
    tracker_a = WarmupCostTracker(cost_file)
    assert tracker_a.save() is False  # clean tracker is a no-op

    tracker_a.record("heavy", 2.0)
    tracker_a.record("heavy", 1.0)  # EMA -> 1.5
    with tracker_a.measure("measured"):
        pass
    assert tracker_a.save() is True

    # Second writer merges its own key without erasing tracker_a's keys.
    tracker_b = WarmupCostTracker(cost_file)
    tracker_b.record("peer_key", 0.75)
    assert tracker_b.save() is True

    reader = WarmupCostTracker(cost_file)
    loaded = reader.load()
    assert math.isclose(loaded["heavy"], 1.5)
    assert math.isclose(loaded["peer_key"], 0.75)
    assert loaded["measured"] > 0.0

    wfn = reader.weight_fn(key_fn=str)
    assert math.isclose(wfn("heavy"), 1.5)
    assert wfn("unseen_item") == estimate_shape_compile_weight("unseen_item")

    # Corrupt file and unwritable path fall back cleanly without raising.
    cost_file.write_text("{corrupt json", encoding="utf-8")
    assert WarmupCostTracker(cost_file).load() == {}
    bad_target = WarmupCostTracker(tmp_path)  # directory path fails os.replace
    bad_target.record("x", 0.5)
    assert bad_target.save() is False


def test_qwen_triton_warmups_shard_across_ranks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.model_executor.warmup import qwen_triton_warmup as qtw
    from vllm.model_executor.warmup import qwen_vl_triton_warmup as qvl
    from vllm.third_party.flash_linear_attention.ops import (
        fused_gdn_prefill_post_conv,
    )

    seen_lengths: list[int] = []
    monkeypatch.setattr(
        fused_gdn_prefill_post_conv,
        "fused_post_conv_prep",
        lambda conv_out, *a, **kw: seen_lengths.append(int(conv_out.shape[0])),
    )
    cfg = qtw._QwenGDNWarmupConfig(
        h=2,
        hv=2,
        k=8,
        v=8,
        conv_kernel_size=4,
        conv_state=torch.empty(1),
        conv_dtype=torch.bfloat16,
        norm_weight_dtype=torch.bfloat16,
        norm_before_gate=True,
        norm_activation="silu",
        a_log=torch.zeros(2),
        dt_bias=torch.zeros(2),
        state_stride_token=128,
        state_dtype=torch.float32,
    )

    per_rank_lengths = []
    for rank in range(3):
        seen_lengths.clear()
        _set_world(monkeypatch, local_rank=rank, world_size=3)
        qtw._warm_fused_post_conv_kernel(torch.device("cpu"), cfg)
        per_rank_lengths.append(list(seen_lengths))

    assert [seq[0] for seq in per_rank_lengths] == [16, 2, 1]
    assert all(set(seq) == {1, 2, 16} for seq in per_rank_lengths)

    # Qwen-VL M-RoPE sharding across 3 ranks.
    from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding

    class _FakeRope(MRotaryEmbedding):
        def __init__(self, sink: list[int]) -> None:
            torch.nn.Module.__init__(self)
            self.head_size = 8
            self.rotary_dim = 8
            self.mrope_section = [2, 3, 3]
            self.mrope_interleaved = False
            self.is_neox_style = True
            self._sink = sink

        def forward(self, positions, query, key):
            self._sink.append(int(positions.shape[1]))
            return query, key

    mrope_per_rank = []
    for rank in range(3):
        mrope_seen: list[int] = []

        class _Model(torch.nn.Module):
            supports_mrope = True

            def __init__(self, sink: list[int] = mrope_seen) -> None:
                super().__init__()
                self.rotary_emb = _FakeRope(sink)

            def get_mrope_input_positions(self, input_tokens, mm_features):
                raise AssertionError("warmup must not build live M-RoPE positions")

        runner = SimpleNamespace(
            model_config=SimpleNamespace(
                get_num_attention_heads=lambda _pc: 4,
                get_num_kv_heads=lambda _pc: 2,
            ),
            parallel_config=object(),
            dtype=torch.bfloat16,
            device=torch.device("cpu"),
        )
        _set_world(monkeypatch, local_rank=rank, world_size=3)
        qvl._warm_mrope(runner, _Model())  # type: ignore[arg-type]
        mrope_per_rank.append(mrope_seen)

    assert [seq[0] for seq in mrope_per_rank] == [16, 2, 1]
    assert all(set(seq) == {1, 2, 16} for seq in mrope_per_rank)


def test_kimi_k3_and_qwen4_qsa_warmups_shard_across_ranks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.model_executor.warmup import kimi_k3_triton_warmup as kkw
    from vllm.model_executor.warmup import qwen4_exp_qsa_warmup as qsa_w

    # Kimi K3 attn_res sharding via mocked ops module on CPU.
    attn_calls: list[tuple[int, bool, int, bool]] = []
    fake_attn_res_mod = types.ModuleType("vllm.models.kimi_k3.nvidia.ops.attn_res")
    fake_attn_res_mod.get_attn_res_triton_warmup_profiles = lambda max_b: tuple(  # type: ignore[attr-defined]
        (n, False, -1, True) for n in range(2, max_b + 1)
    )
    fake_attn_res_mod.attn_res = (  # type: ignore[attr-defined]
        lambda prefix, delta, blocks, nw, qw, out_norm_w, **kw: attn_calls.append(
            (
                kw["num_blocks"],
                delta is not None,
                kw["block_write_idx"],
                out_norm_w is not None,
            )
        )
    )
    monkeypatch.setitem(
        sys.modules, "vllm.models.kimi_k3.nvidia.ops.attn_res", fake_attn_res_mod
    )
    cpu_device = torch.device("cpu")
    monkeypatch.setattr(kkw.torch, "device", lambda _name: cpu_device)

    worker = SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            hf_text_config=SimpleNamespace(
                attn_res_block_size=2,
                hidden_size=16,
                num_hidden_layers=12,
                rms_norm_eps=1e-6,
            ),
        )
    )
    first_profiles = []
    for rank in range(4):
        attn_calls.clear()
        _set_world(monkeypatch, local_rank=rank, world_size=4)
        kkw._warm_attn_res(worker)  # type: ignore[arg-type]
        assert len(attn_calls) == 5
        first_profiles.append(attn_calls[0][0])
    assert len(set(first_profiles)) == 4

    # Qwen4Exp QSA sharding across 4 independent compile tasks.
    qsa_cls = type("QSAIndexer", (), {})
    attn_cls = type("Qwen4ExpQSAAttention", (), {})
    monkeypatch.setitem(
        sys.modules,
        "vllm.models.qwen4_exp.nvidia.qsa_indexer",
        SimpleNamespace(QSAIndexer=qsa_cls),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.models.qwen4_exp.nvidia.qsa",
        SimpleNamespace(Qwen4ExpQSAAttention=attn_cls),
    )
    qsa_log: list[str] = []

    def _fake_mqa_decode(*_a: Any, **_kw: Any) -> tuple[Any, ...]:
        qsa_log.append("mqa_decode")
        return ()

    def _fake_sparse_attn(
        *_a: Any, physical_indices: bool = False, **_kw: Any
    ) -> tuple[Any, ...]:
        qsa_log.append("hisparse" if physical_indices else "sparse_attn")
        return ()

    fake_ops_idx = types.ModuleType("vllm.models.qwen4_exp.nvidia.ops.qsa_indexer")
    fake_ops_idx.qsa_prefill_logits_width = lambda *a: 64  # type: ignore[attr-defined]
    fake_ops_idx.use_gvr2_topk = lambda *a: True  # type: ignore[attr-defined]
    fake_ops_idx.warmup_gvr2_topk = lambda *a, **kw: qsa_log.append("gvr2")  # type: ignore[attr-defined]
    fake_ops_idx.warmup_qsa_mqa_paged_decode = _fake_mqa_decode  # type: ignore[attr-defined]
    fake_ops_qsa = types.ModuleType("vllm.models.qwen4_exp.nvidia.ops.qsa")
    fake_ops_qsa.warmup_qsa_sparse_paged_attention = _fake_sparse_attn  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "vllm.models.qwen4_exp.nvidia.ops.qsa_indexer", fake_ops_idx
    )
    monkeypatch.setitem(
        sys.modules, "vllm.models.qwen4_exp.nvidia.ops.qsa", fake_ops_qsa
    )

    indexer = qsa_cls()
    indexer.compressed_key_cache = SimpleNamespace(
        kv_cache=torch.zeros((2, 16)), prefix="idx"
    )
    indexer.index_n_heads, indexer.index_head_dim = 4, 32
    indexer.token_topk, indexer.compress_ratio = 64, 4
    indexer.topk_backend, indexer.output_width = "gvr2", 16
    owner = attn_cls()
    owner.kv_cache = torch.zeros((2, 16))
    owner.layer_name, owner.num_heads = "attn", 8
    owner.index_group = SimpleNamespace(physical_kv_cache=lambda _i: torch.zeros(1))
    owner.impl = SimpleNamespace(kv_view=lambda t: t)
    qsa_worker = SimpleNamespace(
        get_model=lambda: SimpleNamespace(modules=lambda: iter([indexer, owner])),
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=1024)),
        model_runner=SimpleNamespace(
            decode_query_len=2,
            max_num_reqs=4,
            max_num_tokens=128,
            kv_cache_config=SimpleNamespace(
                kv_cache_groups=[SimpleNamespace(layer_names=["idx", "attn"])]
            ),
            block_tables=SimpleNamespace(
                input_block_tables=[torch.zeros((4, 8), dtype=torch.int32)]
            ),
        ),
    )

    first_tasks = []
    for rank in range(4):
        qsa_log.clear()
        _set_world(monkeypatch, local_rank=rank, world_size=4)
        qsa_w.qwen4_exp_qsa_triton_warmup(qsa_worker)  # type: ignore[arg-type]
        assert set(qsa_log) == {"mqa_decode", "gvr2", "sparse_attn", "hisparse"}
        first_tasks.append(qsa_log[0])
    assert set(first_tasks) == {"mqa_decode", "gvr2", "sparse_attn", "hisparse"}


def test_b12x_humming_minimax_deepgemm_and_watermark_warmups_shard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.model_executor.warmup import b12x_warmup as bw
    from vllm.model_executor.warmup import deep_gemm_warmup as dgw
    from vllm.model_executor.warmup import humming_warmup as hw
    from vllm.model_executor.warmup import minimax_m3_msa_warmup as mmw
    from vllm.utils.b12x import B12xWarmupUnit

    # 1. b12x_warmup._compile_warmup_units shards by unit.key shape weight.
    monkeypatch.setattr(bw.torch.accelerator, "synchronize", lambda: None)
    b12x_first = []
    import functools

    for rank in range(4):
        ran: list[int] = []
        units = [
            B12xWarmupUnit("lin", (dim, dim * 2), functools.partial(ran.append, dim))
            for dim in (128, 256, 512, 1024)
        ]
        _set_world(monkeypatch, local_rank=rank, world_size=4)
        bw._compile_warmup_units(units)
        assert set(ran) == {128, 256, 512, 1024}
        b12x_first.append(ran[0])
    assert b12x_first == [1024, 512, 256, 128]

    # 2. humming_warmup shards Triton specialization jobs across ranks.
    from vllm.model_executor.layers.fused_moe.activation import (
        ApplyMoEActivationConfig,
        MoEActivation,
    )
    from vllm.model_executor.layers.quantization.utils.humming import (
        indexed_activation_quant as iaq,
    )

    monkeypatch.setattr(
        hw,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: True,
            is_device_capability_family=lambda fam: fam == 120,
        ),
    )
    monkeypatch.setattr(hw, "has_humming", lambda: True)
    monkeypatch.setattr(hw, "HAS_TRITON", True)
    monkeypatch.setattr(hw, "compile_triton_warmup", lambda fn, _n: fn())
    monkeypatch.setattr(hw, "_warm_humming_indexed_buckets", lambda _l, _m: 0)
    monkeypatch.setattr(
        hw,
        "resolve_indexed_activation_quant",
        lambda *a, **kw: iaq.IndexedActivationQuantPlan(
            params=(False, 0.0, 1.0, 0.0), quantize_mxfp8=False
        ),
    )
    experts = SimpleNamespace(
        moe_config=SimpleNamespace(
            activation=MoEActivation.SILU,
            intermediate_size_per_partition=256,
            experts_per_token=2,
            in_dtype=torch.bfloat16,
        ),
        activation_config=ApplyMoEActivationConfig(),
        quant_config=SimpleNamespace(w2_hadamard_block_size=None),
        humming_configs={"w2": SimpleNamespace()},
        num_experts=8,
        global_num_experts=8,
    )
    layer = SimpleNamespace(
        activation=MoEActivation.SILU,
        w13_weight=torch.empty(1),
        w2_weight=torch.empty(1),
    )
    monkeypatch.setattr(
        hw, "_iter_humming_indexed_layers", lambda _models: [(layer, experts)]
    )
    humming_worker = SimpleNamespace(
        get_model=lambda: None,
        get_draft_model=lambda: None,
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=16, max_num_scheduled_tokens=16
        ),
    )

    class _FakeKernel:
        def __init__(self, sink: list[tuple[int, torch.dtype, bool]]) -> None:
            self._sink = sink

        def run(self, *, grid, warmup, **kw):
            assert grid == (1,) and warmup is True
            self._sink.append(
                (
                    kw["ROWS_PER_CTA"],
                    kw["topk_ids_ptr"].dtype,
                    kw["topk_ids_ptr"].aligned,
                )
            )

    humming_first = []
    for rank in range(4):
        seen_jobs: list[tuple[int, torch.dtype, bool]] = []
        monkeypatch.setattr(
            hw, "_indexed_gated_activation_bf16_kernel", _FakeKernel(seen_jobs)
        )
        _set_world(monkeypatch, local_rank=rank, world_size=4)
        hw.humming_warmup(humming_worker)  # type: ignore[arg-type]
        assert len(seen_jobs) == 12
        humming_first.append(seen_jobs[0])
    assert len(set(humming_first)) == 4

    # 3. minimax_m3_msa_warmup shards decode_query_lens across ranks.
    monkeypatch.setattr(mmw.torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(mmw, "uses_q8kv4_decode", lambda **_kw: False)
    fake_sparse = SimpleNamespace(
        impl=SimpleNamespace(
            topk_blocks=16,
            block_size=128,
            use_cutlass_decode=True,
            prefill_backend="cute_dsl",
        ),
        indexer=SimpleNamespace(impl=SimpleNamespace(num_index_heads=4)),
        kv_cache_dtype="bfloat16",
        indexer_kv_dtype="bfloat16",
        num_heads=32,
        num_kv_heads=8,
    )
    monkeypatch.setattr(mmw, "MiniMaxM3SparseMSABaseImpl", SimpleNamespace)
    monkeypatch.setattr(mmw, "MiniMaxM3IndexerMSAImpl", SimpleNamespace)
    vllm_cfg = SimpleNamespace(
        speculative_config=SimpleNamespace(num_speculative_tokens=3)
    )
    qlen_first = []
    for rank in range(4):
        _set_world(monkeypatch, local_rank=rank, world_size=4)
        kw = mmw._msa_prebuild_kwargs(vllm_cfg, fake_sparse)  # type: ignore[arg-type]
        assert kw is not None
        assert set(kw["decode_query_lens"]) == {1, 2, 3, 4}
        qlen_first.append(kw["decode_query_lens"][0])
    assert qlen_first == [4, 3, 2, 1]

    # 4. deep_gemm_warmup._deepgemm_fp8_gemm_nt_warmup shards M values.
    monkeypatch.setattr(
        dgw, "get_mk_alignment_for_contiguous_layout", lambda: [128, 128]
    )
    monkeypatch.setattr(
        dgw, "_get_fp8_gemm_nt_m_values", lambda _w, _max_t: [1, 8, 64, 512]
    )
    dg_first = []
    for rank in range(4):
        dgw.FP8_GEMM_NT_WARMUP_CACHE.clear()
        seen_m: list[int] = []
        monkeypatch.setattr(
            dgw, "fp8_gemm_nt", lambda a, _b, _out, _s=seen_m: _s.append(a[0].shape[0])
        )
        _set_world(monkeypatch, local_rank=rank, world_size=4)
        dgw._deepgemm_fp8_gemm_nt_warmup(
            torch.empty((128, 128), dtype=torch.float8_e4m3fn),
            torch.empty((1, 1), dtype=torch.float32),
            max_tokens=512,
        )
        assert set(seen_m) == {1, 8, 64, 512}
        dg_first.append(seen_m[0])
    dgw.FP8_GEMM_NT_WARMUP_CACHE.clear()
    assert dg_first == [512, 64, 8, 1]

    # 5. watermark_sample_warmup shards (dtype, key, skip_mask) variants.
    from vllm.config.watermarking import WatermarkConfig
    from vllm.model_executor.warmup import watermark_sample_warmup as wsw
    from vllm.v1.watermarking.factory import create_watermarker
    from vllm.v1.watermarking.gpu_sampler import GPUWatermarkSampler

    monkeypatch.setattr(wsw.current_platform, "is_cuda_alike", lambda: True)
    wm_cfg = WatermarkConfig(key=20250910, deduplicate_contexts="none")
    sampler = GPUWatermarkSampler.__new__(GPUWatermarkSampler)
    sampler.watermarker = create_watermarker(wm_cfg)
    sampler.deduplicate_contexts = "none"
    sampler.use_fp64_gumbel = False
    wm_worker = SimpleNamespace(
        device=torch.device("cpu"),
        model_runner=SimpleNamespace(sampler=sampler),
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(
                get_vocab_size=lambda: 64, dtype=torch.bfloat16
            ),
            watermark_config=wm_cfg,
        ),
    )
    wm_first = []
    for rank in range(4):
        wm_seen: list[tuple[torch.dtype, bool]] = []

        def _fake_wm_sample(
            logits: torch.Tensor,
            _ctx: Any,
            _key: int,
            *,
            _sink: list[tuple[torch.dtype, bool]] = wm_seen,
            **kw: Any,
        ) -> torch.Tensor:
            _sink.append((logits.dtype, kw.get("skip_mask") is not None))
            return torch.zeros(1, dtype=torch.int64)

        monkeypatch.setattr(
            "vllm.v1.worker.gpu.sample.watermark.philox_gumbel_sample",
            _fake_wm_sample,
        )
        _set_world(monkeypatch, local_rank=rank, world_size=4)
        wsw.watermark_sample_warmup(wm_worker)  # type: ignore[arg-type]
        assert len(wm_seen) == 4
        wm_first.append(wm_seen[0])
    assert len(set(wm_first)) == 4
