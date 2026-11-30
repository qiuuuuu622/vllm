# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for DeepseekV32Attention DCP prefill KV gather dispatch."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.attention.sparse_mla_attention import DCPPrefillGather
from vllm.models.deepseek_v32 import attention as v32_attn_mod
from vllm.models.deepseek_v32.attention import DeepseekV32Attention
from vllm.platforms import current_platform


def _make_gather(device: torch.device) -> DCPPrefillGather:
    return DCPPrefillGather(
        workspace_starts=torch.tensor([0], dtype=torch.int32, device=device),
        local_blocks=torch.zeros(64, dtype=torch.int32, device=device),
        local_offsets=torch.arange(64, dtype=torch.int32, device=device),
        num_rows=64,
        shard_rows=64,
    )


def _make_stub_attention(
    *,
    device: torch.device,
    dcp_world_size: int = 8,
    pcp_world_size: int = 1,
    use_pcp: bool = False,
    fp8_query: bool = False,
    has_gather_impl: bool = True,
    has_indexer: bool = False,
) -> tuple[DeepseekV32Attention, dict[str, list[object]]]:
    calls: dict[str, list[object]] = {
        "query_gather": [],
        "forward_mqa": [],
        "forward_mqa_dcp_gathered": [],
        "combine": [],
        "forward_impl": [],
        "handoff_slots": [],
    }
    num_local_heads = 2
    kv_lora_rank = 4
    qk_rope_head_dim = 2
    v_head_dim = 3

    attn = DeepseekV32Attention.__new__(DeepseekV32Attention)
    torch.nn.Module.__init__(attn)
    attn.layer_name = "layer0.self_attn.attn"
    attn.num_heads = num_local_heads
    attn.num_local_heads = num_local_heads
    attn.kv_lora_rank = kv_lora_rank
    attn.qk_nope_head_dim = 4
    attn.qk_rope_head_dim = qk_rope_head_dim
    attn.v_head_dim = v_head_dim
    attn.use_pcp = use_pcp
    attn.pcp_shard_decode_requests = False
    attn.kv_cache_dtype = "nvfp4_ds_mla"
    attn._k_scale = torch.ones(1, device=device)
    attn._k_scale_float = 1.0
    attn._fp8_kv_needs_view = False
    attn._fp8_query = fp8_query
    attn._dense_mha_metadata_layer_name = ""
    attn.skip_topk = False
    attn.topk_indices_buffer = torch.full((16, 4), -1, dtype=torch.int32, device=device)
    attn._vllm_config = SimpleNamespace(  # type: ignore[assignment]
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=dcp_world_size,
            cp_kv_cache_interleave_size=1,
        )
    )
    attn.register_parameter(
        "W_UV",
        torch.nn.Parameter(
            torch.ones(
                num_local_heads,
                kv_lora_rank,
                v_head_dim,
                dtype=torch.bfloat16,
                device=device,
            ),
            requires_grad=False,
        ),
    )

    if has_indexer:
        attn.indexer = SimpleNamespace(  # type: ignore[assignment]
            k_cache=SimpleNamespace(prefix="layer0.indexer", kv_cache=torch.empty(0)),
            quant_block_size=128,
            scale_fmt="ue8m0",
            topk_tokens=4,
            head_dim=16,
            max_model_len=128,
            max_total_seq_len=128,
            indexer_op=SimpleNamespace(topk_backend="auto", logits_dtype=torch.float32),
        )
    else:
        attn.indexer = None

    class _BaseImpl:
        def __init__(self) -> None:
            self.dcp_world_size = dcp_world_size
            self.pcp_world_size = pcp_world_size

        def record_logical_topk_ready(self) -> None:
            return None

        def prepare_for_batch(self, metadata: object) -> None:
            return None

        def do_kv_cache_update(self, *args: object) -> None:
            return None

        def forward_mqa(
            self,
            q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
            kv_cache: torch.Tensor,
            metadata: object,
            layer: object,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            q_tensor = torch.cat(q, dim=-1) if isinstance(q, tuple) else q
            calls["forward_mqa"].append(tuple(q_tensor.shape))
            num_tokens, heads = q_tensor.shape[0], q_tensor.shape[1]
            out = torch.full(
                (num_tokens, heads, kv_lora_rank),
                2.0,
                dtype=torch.bfloat16,
                device=device,
            )
            lse = torch.zeros((num_tokens, heads), dtype=torch.float32, device=device)
            return out, lse

    class _GatherImpl(_BaseImpl):
        def forward_mqa_dcp_gathered(
            self,
            q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
            kv_cache: torch.Tensor,
            metadata: object,
            gather: DCPPrefillGather,
            layer: object,
        ) -> torch.Tensor:
            q_tensor = torch.cat(q, dim=-1) if isinstance(q, tuple) else q
            calls["forward_mqa_dcp_gathered"].append(
                (tuple(q_tensor.shape), gather.shard_rows, layer is attn)
            )
            return torch.full(
                (q_tensor.shape[0], q_tensor.shape[1], kv_lora_rank),
                3.0,
                dtype=torch.bfloat16,
                device=device,
            )

    attn.impl = _GatherImpl() if has_gather_impl else _BaseImpl()  # type: ignore[assignment]

    def _query_gather(q: torch.Tensor) -> torch.Tensor:
        calls["query_gather"].append(tuple(q.shape))
        return q.repeat(1, dcp_world_size, 1)

    def _combine(
        out: torch.Tensor,
        lse: torch.Tensor,
        *,
        seq_lens: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        calls["combine"].append((tuple(out.shape), tuple(lse.shape)))
        return out[:, :num_local_heads, :]

    attn.dcp_manager = SimpleNamespace(  # type: ignore[assignment]
        group=SimpleNamespace(rank_in_group=0),
        query_gather=_query_gather,
        combine=_combine,
    )
    return attn, calls


def _run_step(
    monkeypatch: pytest.MonkeyPatch,
    attn: DeepseekV32Attention,
    calls: dict[str, list[object]],
    *,
    device: torch.device,
    dcp_gather: DCPPrefillGather | None,
    shardq: object = None,
    use_mha: bool = False,
    num_tokens: int = 4,
) -> torch.Tensor:
    num_heads = attn.num_local_heads
    kv_lora_rank = attn.kv_lora_rank
    rope_dim = attn.qk_rope_head_dim
    attn_metadata = SimpleNamespace(
        num_actual_tokens=num_tokens,
        num_decodes=0,
        num_decode_tokens=0,
        shardq=shardq,
        dcp_prefill_gather=dcp_gather,
        decode=None,
        seq_lens=torch.full((1,), num_tokens, dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, num_tokens], dtype=torch.int32, device=device),
    )
    kv_cache = torch.zeros((2, 64, 16), dtype=torch.uint8, device=device)
    slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device=device)

    monkeypatch.setattr(
        v32_attn_mod,
        "get_attention_context",
        lambda _name: (attn_metadata, attn, kv_cache, slot_mapping),
    )
    monkeypatch.setattr(attn, "_use_sparse_mha", lambda _meta: use_mha)

    active_slots = 0

    @contextmanager
    def _track_slot(enabled: bool = True, schedule: str = "all-reduce-overlap"):
        nonlocal active_slots
        if enabled:
            assert active_slots == 0, "DBO hand-off slots must stay non-nested"
            active_slots += 1
        calls["handoff_slots"].append(enabled)
        try:
            yield
        finally:
            if enabled:
                active_slots -= 1

    monkeypatch.setattr(v32_attn_mod, "dbo_handoff_slot", _track_slot)

    def _fake_forward_impl(*args: object, **kwargs: object) -> torch.Tensor:
        with _track_slot(True):
            calls["forward_impl"].append(True)
        return args[-1]  # type: ignore[return-value]

    monkeypatch.setattr(attn, "forward_impl", _fake_forward_impl)

    positions = torch.arange(num_tokens, dtype=torch.int64, device=device)
    q_c = torch.zeros((num_tokens, 8), dtype=torch.bfloat16, device=device)
    q_nope = torch.zeros(
        (num_tokens, num_heads, attn.qk_nope_head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    q_pe = torch.zeros(
        (num_tokens, num_heads, rope_dim), dtype=torch.bfloat16, device=device
    )
    ql_nope = torch.ones(
        (num_tokens, num_heads, kv_lora_rank), dtype=torch.bfloat16, device=device
    )
    mqa_q = (
        torch.ones(
            (num_tokens, num_heads, kv_lora_rank + rope_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        if attn._fp8_query
        else torch.ones(
            (num_tokens, num_heads, rope_dim), dtype=torch.bfloat16, device=device
        )
    )
    kv_c = torch.zeros((num_tokens, kv_lora_rank), dtype=torch.bfloat16, device=device)
    k_pe = torch.zeros((num_tokens, rope_dim), dtype=torch.bfloat16, device=device)
    output = torch.zeros(
        (num_tokens, num_heads * attn.v_head_dim), dtype=torch.bfloat16, device=device
    )

    attn._sparse_indexer_and_attn(
        positions,
        q_c,
        q_nope,
        q_pe,
        torch.zeros((num_tokens, 1, 16), device=device),
        torch.zeros((num_tokens, 16), device=device),
        torch.zeros((num_tokens, 1), device=device),
        kv_c,
        k_pe,
        ql_nope,
        mqa_q,
        output,
    )
    return output


@pytest.mark.parametrize(
    "device_type",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not current_platform.is_device_capability_family(120),
                reason="SM120 GPU required",
            ),
        ),
    ],
)
@pytest.mark.parametrize("fp8_query", [False, True])
def test_v32_attention_uses_dcp_prefill_gather_and_skips_collectives(
    monkeypatch: pytest.MonkeyPatch,
    device_type: str,
    fp8_query: bool,
) -> None:
    device = torch.device(device_type)
    attn, calls = _make_stub_attention(device=device, fp8_query=fp8_query)
    gather = _make_gather(device)

    output = _run_step(monkeypatch, attn, calls, device=device, dcp_gather=gather)

    assert calls["query_gather"] == []
    assert calls["forward_mqa"] == []
    assert calls["combine"] == []
    assert calls["forward_mqa_dcp_gathered"] == [((4, 2, 6), 64, True)]
    assert calls["handoff_slots"] == [True]
    # W_UV is all ones over kv_lora_rank=4 and attn_out is all 3.0 -> 12.0.
    assert torch.all(output == 12.0)


def test_v32_attention_falls_back_when_gather_absent_or_unsupported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = torch.device("cpu")

    # Decode / mixed step: dcp_prefill_gather is None.
    attn, calls = _make_stub_attention(device=device)
    out = _run_step(monkeypatch, attn, calls, device=device, dcp_gather=None)
    assert calls["forward_mqa_dcp_gathered"] == []
    assert calls["query_gather"] == [(4, 2, 6)]
    assert calls["forward_mqa"] == [(4, 16, 6)]
    assert calls["combine"] == [((4, 16, 4), (4, 16))]
    assert torch.all(out == 8.0)

    # Backend without forward_mqa_dcp_gathered falls back cleanly.
    attn_no_gather, calls_no = _make_stub_attention(
        device=device, has_gather_impl=False
    )
    out_no = _run_step(
        monkeypatch,
        attn_no_gather,
        calls_no,
        device=device,
        dcp_gather=_make_gather(device),
    )
    assert calls_no["forward_mqa_dcp_gathered"] == []
    assert calls_no["query_gather"] == [(4, 2, 6)]
    assert calls_no["combine"] == [((4, 16, 4), (4, 16))]
    assert torch.all(out_no == 8.0)


def test_v32_attention_falls_back_for_shardq_and_pcp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = torch.device("cpu")
    gather = _make_gather(device)

    # ShardQ bypasses dcp_prefill_gather.
    attn_sq, calls_sq = _make_stub_attention(device=device)
    shardq = SimpleNamespace(attn_metadata=SimpleNamespace(num_actual_tokens=4))
    monkeypatch.setattr(
        v32_attn_mod,
        "shard_q",
        lambda q, _sq: (q[:0], q),
    )
    monkeypatch.setattr(
        v32_attn_mod,
        "unshard_out",
        lambda out, _sq, _dec: out,
    )
    _run_step(
        monkeypatch, attn_sq, calls_sq, device=device, dcp_gather=gather, shardq=shardq
    )
    assert calls_sq["forward_mqa_dcp_gathered"] == []
    assert calls_sq["query_gather"] == [(4, 2, 6)]
    assert calls_sq["combine"] == [((4, 16, 4), (4, 16))]

    # PCP+DCP bypasses dcp_prefill_gather and uses TP query gather + PCP finalize.
    attn_pcp, calls_pcp = _make_stub_attention(
        device=device, dcp_world_size=8, pcp_world_size=2, use_pcp=True
    )
    tp_gathers: list[tuple[int, ...]] = []

    def _tp_all_gather(q: torch.Tensor, dim: int = 1) -> torch.Tensor:
        tp_gathers.append(tuple(q.shape))
        return q.repeat(1, 8, 1)

    monkeypatch.setattr(
        v32_attn_mod,
        "get_tp_group",
        lambda: SimpleNamespace(all_gather=_tp_all_gather),
    )
    monkeypatch.setattr(
        v32_attn_mod,
        "maybe_gather_mla_latent_cache_inputs",
        lambda kv_c, k_pe, slots, *args, **kwargs: (kv_c, k_pe, slots),
    )
    monkeypatch.setattr(
        v32_attn_mod,
        "finalize_mla_pcp_decode",
        lambda out, _heads: out,
    )
    _run_step(monkeypatch, attn_pcp, calls_pcp, device=device, dcp_gather=gather)
    assert calls_pcp["forward_mqa_dcp_gathered"] == []
    assert tp_gathers == [(4, 2, 6)]
    assert calls_pcp["combine"] == [((4, 16, 4), (4, 16))]


def test_v32_attention_dbo_slots_non_nested_and_topk_row_slice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = torch.device("cpu")
    attn, calls = _make_stub_attention(device=device, has_indexer=True)
    seen_topk_ptrs: list[int] = []

    monkeypatch.setattr(
        v32_attn_mod,
        "dbo_token_rows",
        lambda buf: buf[4:],
    )
    monkeypatch.setattr(
        v32_attn_mod,
        "sparse_attn_indexer",
        lambda *args, **kwargs: seen_topk_ptrs.append(args[13].data_ptr()),
    )

    _run_step(monkeypatch, attn, calls, device=device, dcp_gather=_make_gather(device))
    assert seen_topk_ptrs == [attn.topk_indices_buffer[4:].data_ptr()]  # type: ignore[index]
    # One non-nested slot for indexer, one for gathered MQA attention.
    assert calls["handoff_slots"] == [True, True]

    # MHA path invokes forward_impl without nesting an outer attention slot.
    attn_mha, calls_mha = _make_stub_attention(device=device, has_indexer=True)
    _run_step(
        monkeypatch,
        attn_mha,
        calls_mha,
        device=device,
        dcp_gather=_make_gather(device),
        use_mha=True,
    )
    assert calls_mha["forward_impl"] == [True]
    assert calls_mha["handoff_slots"] == [True, True]
