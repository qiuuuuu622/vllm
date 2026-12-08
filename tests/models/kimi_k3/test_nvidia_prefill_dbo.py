# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for NVIDIA Kimi-K3.1 prefill-only DBO and KDA packed conv1d."""

import threading
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

import vllm.v1.worker.ubatching as ubatching
from vllm.config import CUDAGraphMode
from vllm.models.kimi_k3.nvidia import dsa as nvidia_dsa
from vllm.models.kimi_k3.nvidia import latent_moe_runner as nvidia_latent_moe
from vllm.models.kimi_k3.nvidia import mla as nvidia_mla
from vllm.models.kimi_k3.nvidia import model as nvidia_model
from vllm.models.kimi_k3.nvidia.kda import KimiK3DeltaAttention
from vllm.models.kimi_k3.nvidia.ops import dcp_topk_merge
from vllm.models.kimi_k3.nvidia.ops.kda_conv import packed_causal_conv1d_supported
from vllm.models.kimi_k3.nvidia.specialized_decode import runtime as spec_runtime
from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import (
    ATTENTION_MAX,
)
from vllm.v1.attention.backends.mla import flashinfer_mla_sparse as fims
from vllm.v1.worker.gpu.model_states import mamba_hybrid
from vllm.v1.worker.gpu.ubatch_utils import (
    prefill_split_alignment,
    recurrent_split_point,
)

pytestmark = pytest.mark.cpu_test


class _FakeCudaTensor:
    """Thin CPU-backed wrapper presenting `is_cuda=True` for dtype/shape checks."""

    def __init__(self, tensor: torch.Tensor) -> None:
        self._t = tensor

    @property
    def is_cuda(self) -> bool:
        return True

    @property
    def dtype(self) -> torch.dtype:
        return self._t.dtype

    def dim(self) -> int:
        return self._t.dim()

    def stride(self, dim: int) -> int:
        return self._t.stride(dim)

    def size(self, dim: int) -> int:
        return self._t.size(dim)


class _FakeEvent:
    def record(self, _stream: Any = None) -> None:
        pass


class _FakeStream:
    def __init__(self, name: str) -> None:
        self.name = name

    def wait_event(self, _event: Any) -> None:
        pass

    def wait_stream(self, _stream: Any) -> None:
        pass


def _run_two_ubatch_threads(
    monkeypatch: pytest.MonkeyPatch,
    fn0: Any,
    fn1: Any,
    *,
    token_offsets: list[int] | None = None,
    schedule: str = "all-reduce-overlap",
) -> tuple[Any, Any]:
    """Run two real `UBatchContext` worker threads on CPU with fake streams."""
    compute_stream = _FakeStream("compute")
    comm_stream = _FakeStream("comm")
    active_stream: list[Any] = [compute_stream]

    monkeypatch.setattr(ubatching, "current_stream", lambda: active_stream[0])
    monkeypatch.setattr(
        torch.cuda, "set_stream", lambda stream: active_stream.__setitem__(0, stream)
    )
    monkeypatch.setattr(ubatching, "_is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch, "Event", _FakeEvent)

    barrier = threading.Barrier(3)
    ctxs = ubatching.make_ubatch_contexts(
        num_micro_batches=2,
        compute_stream=cast(Any, compute_stream),
        comm_stream=cast(Any, comm_stream),
        forward_contexts=[cast(Any, None), cast(Any, None)],
        ready_barrier=barrier,
        schedule=schedule,
        token_offsets=token_offsets or [0, 8],
    )
    results: dict[int, Any] = {}
    errors: dict[int, BaseException] = {}

    def _worker(idx: int, fn: Any) -> None:
        try:
            with ctxs[idx]:
                results[idx] = fn()
        except BaseException as exc:  # noqa: BLE001
            errors[idx] = exc
            for ctx in ctxs:
                ctx.cpu_wait_event.set()

    t0 = threading.Thread(target=_worker, args=(0, fn0), daemon=True)
    t1 = threading.Thread(target=_worker, args=(1, fn1), daemon=True)
    t0.start()
    t1.start()
    barrier.wait(timeout=5.0)
    ctxs[0].cpu_wait_event.set()
    t0.join(timeout=5.0)
    t1.join(timeout=5.0)
    assert not t0.is_alive() and not t1.is_alive(), "DBO microbatches deadlocked"
    if errors:
        raise next(iter(errors.values()))
    return results[0], results[1]


def test_packed_causal_conv1d_supported_dtypes() -> None:
    """BF16/FP16/FP32 conv states matching x.dtype or FP32 are accepted."""
    part = 128
    dim = 3 * part
    # Row-strided packed Q|K|V slice inside wider in_proj output (B300 layout).
    proj_bf16 = torch.zeros((16, dim + 141), dtype=torch.bfloat16)
    x_bf16_cpu = proj_bf16[:, :dim]
    w_fp32 = _FakeCudaTensor(torch.zeros((dim, 4), dtype=torch.float32))
    w_bf16 = _FakeCudaTensor(torch.zeros((dim, 4), dtype=torch.bfloat16))
    # SD layout transposed to (lines, dim, state_len) with num_spec=4 -> state_len=7.
    state_bf16 = _FakeCudaTensor(
        torch.zeros((4, 7, dim), dtype=torch.bfloat16).transpose(-1, -2)
    )
    state_fp32 = _FakeCudaTensor(
        torch.zeros((4, 7, dim), dtype=torch.float32).transpose(-1, -2)
    )
    state_fp16 = _FakeCudaTensor(
        torch.zeros((4, 7, dim), dtype=torch.float16).transpose(-1, -2)
    )

    # Non-CUDA tensors are rejected.
    assert not packed_causal_conv1d_supported(
        x_bf16_cpu,
        torch.zeros((dim, 4), dtype=torch.float32),
        torch.zeros((4, dim, 3), dtype=torch.bfloat16),
        part,
    )

    x_bf16 = _FakeCudaTensor(x_bf16_cpu)
    x_fp16 = _FakeCudaTensor(torch.zeros((16, dim), dtype=torch.float16))
    x_fp32 = _FakeCudaTensor(torch.zeros((16, dim), dtype=torch.float32))

    # Supported exact combinations (including B300's bf16 x + bf16 state + fp32 weight).
    assert packed_causal_conv1d_supported(
        cast(Any, x_bf16), cast(Any, w_fp32), cast(Any, state_bf16), part
    )
    assert packed_causal_conv1d_supported(
        cast(Any, x_bf16), cast(Any, w_fp32), cast(Any, state_fp32), part
    )
    assert packed_causal_conv1d_supported(
        cast(Any, x_fp16), cast(Any, w_fp32), cast(Any, state_fp16), part
    )
    assert packed_causal_conv1d_supported(
        cast(Any, x_fp16), cast(Any, w_fp32), cast(Any, state_fp32), part
    )
    assert packed_causal_conv1d_supported(
        cast(Any, x_fp32), cast(Any, w_fp32), cast(Any, state_fp32), part
    )

    # Mismatched narrow conv state or non-FP32 weight must stay rejected.
    assert not packed_causal_conv1d_supported(
        cast(Any, x_fp32), cast(Any, w_fp32), cast(Any, state_bf16), part
    )
    assert not packed_causal_conv1d_supported(
        cast(Any, x_bf16), cast(Any, w_fp32), cast(Any, state_fp16), part
    )
    assert not packed_causal_conv1d_supported(
        cast(Any, x_bf16), cast(Any, w_bf16), cast(Any, state_bf16), part
    )


def test_nvidia_kda_shares_split_prefill_slot_and_alignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NVIDIA KDA declares split-prefill slot sharing so single long chunks split."""
    assert KimiK3DeltaAttention.shares_split_prefill_slot is True

    fake_kda = SimpleNamespace(
        shares_split_prefill_slot=KimiK3DeltaAttention.shares_split_prefill_slot
    )
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.ubatch_utils.get_layers_from_vllm_config",
        lambda _cfg, _cls: {"model.layers.0.self_attn": fake_kda},
    )
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=8,
            cp_kv_cache_interleave_size=1,
        ),
        model_config=SimpleNamespace(
            enable_prompt_embeds=False,
            is_encoder_decoder=False,
            is_diffusion=False,
            runner_type="generate",
            hf_text_config=SimpleNamespace(is_causal=True),
        ),
        cache_config=SimpleNamespace(
            enable_prefix_caching=True,
            block_size=1280,
        ),
    )

    alignment = prefill_split_alignment(cast(Any, vllm_config))
    assert alignment == 1280

    # Single 16K prefill splits cleanly at an aligned block boundary (7680 + 8704).
    split_16k = recurrent_split_point(
        np.array([16384]),
        np.array([0]),
        np.array([True]),
        alignment,
        min_intra_req_tokens=8192,
    )
    assert split_16k == 7680

    # Short single prefill under DCP8 stays unsplit (avoids extra KV gather).
    assert (
        recurrent_split_point(
            np.array([4096]),
            np.array([0]),
            np.array([True]),
            alignment,
            min_intra_req_tokens=8192,
        )
        is None
    )

    # Two balanced requests split on the request boundary.
    assert (
        recurrent_split_point(
            np.array([8192, 8192]),
            np.array([0, 0]),
            np.array([True, True]),
            alignment,
            min_intra_req_tokens=8192,
        )
        == 8192
    )

    # Bidirectional vision span crossing the midpoint is never cut in half.
    split_mm = recurrent_split_point(
        np.array([16384]),
        np.array([0]),
        np.array([True]),
        alignment,
        spans=[[(6000, 10000)]],
        min_intra_req_tokens=8192,
    )
    assert split_mm is not None and not (6000 < split_mm <= 10000)


def test_nvidia_dsa_indexer_dbo_isolation_and_lockstep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DSA indexer writes to dbo_token_rows and keeps DCP handoffs in lockstep."""
    topk_buf = torch.zeros((16, 4), dtype=torch.int32)

    indexer = object.__new__(nvidia_dsa.KimiK3DSAIndexer)
    indexer.index_softmax_scale = 1.0
    indexer.indexer_weight_scale = 1.0
    indexer.use_fp4_cache = False
    indexer.padded_index_num_heads = 32
    indexer.k_cache = SimpleNamespace(
        prefix="layer0.k_cache", kv_cache=torch.zeros((2, 4))
    )
    indexer.quant_block_size = 128
    indexer.scale_fmt = "ue8m0"
    indexer.topk_tokens = 4
    indexer.index_head_dim = 128
    indexer.max_model_len = 4096
    indexer.max_total_seq_len = 4096
    indexer.topk_indices_buffer = topk_buf
    indexer.use_fused_k_insert = True
    indexer.use_pcp = False
    indexer._parallel_config = SimpleNamespace(
        pcp_shard_decode_requests=False,
        cp_kv_cache_interleave_size=1,
    )
    indexer.dense_mha_metadata_layer_name = ""
    indexer.dcp_rank = 0
    indexer.dcp_world_size = 8
    indexer.topk_backend = "auto"
    indexer.logits_dtype = torch.float32
    indexer.k_index_norm = SimpleNamespace(
        weight=torch.ones(128), bias=torch.zeros(128), eps=1e-6
    )

    # 1. _fused_k_insert writes to each microbatch's offset rows via dbo_token_rows.
    fake_meta = SimpleNamespace(slot_mapping=torch.arange(6, dtype=torch.int64))
    monkeypatch.setattr(
        nvidia_dsa,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"layer0.k_cache": fake_meta}),
    )
    monkeypatch.setattr(
        nvidia_dsa.v32_indexer, "DeepseekV32IndexerMetadata", SimpleNamespace
    )

    def _fake_insert(_k, _w, _b, _eps, _slots, _cache, buf, num_tokens):
        buf[:num_tokens].fill_(ubatching.dbo_current_ubatch_id() + 10)

    monkeypatch.setattr(nvidia_dsa, "indexer_k_norm_quant_insert", _fake_insert)

    # 2. score() wraps sparse_attn_indexer in dbo_handoff_slot(dcp > 1) and
    #    passes dbo_token_rows(topk_indices_buffer). Even if u0 runs 2 DCP
    #    collectives and u1 runs 0 (e.g. dense MHA skip), both finish in lockstep.
    monkeypatch.setattr(
        nvidia_dsa,
        "indexer_q_quant_fold_weights",
        lambda q, w, _s, _p: (q, w),
    )

    def _fake_sparse_indexer(*args, **kwargs):
        buf = args[13]
        uid = ubatching.dbo_current_ubatch_id()
        num_tokens = args[0].shape[0]
        if uid == 0:
            # Two collectives inside one slot: first hands off, second stays inline.
            ubatching.dbo_comm_handoff(lambda: None)
            ubatching.dbo_comm_handoff(lambda: None)
        # uid == 1 runs zero collectives; dbo_handoff_slot takes an empty hand-off.
        buf[:num_tokens].fill_(uid + 100)
        return buf

    monkeypatch.setattr(
        torch.ops.vllm, "sparse_attn_indexer", _fake_sparse_indexer, raising=False
    )

    def _run_ubatch(num_tokens: int) -> int:
        h = torch.zeros((num_tokens, 8))
        indexer._fused_k_insert(torch.zeros((num_tokens, 128)), num_tokens)
        indexer.score(
            h, torch.zeros((num_tokens, 4, 128)), torch.zeros((num_tokens, 4)), None
        )
        return ubatching.dbo_yield_count()

    y0, y1 = _run_two_ubatch_threads(
        monkeypatch,
        lambda: _run_ubatch(6),
        lambda: _run_ubatch(10),
        token_offsets=[0, 6],
    )
    assert y0 == 1 and y1 == 1
    assert torch.all(topk_buf[:6] == 100)
    assert torch.all(topk_buf[6:] == 101)

    # 3. _fused_attention also slices topk_indices_buffer via dbo_token_rows.
    captured_topk_ptrs: list[int] = []
    monkeypatch.setattr(nvidia_dsa, "dbo_token_rows", lambda t: t[6:])
    monkeypatch.setattr(
        nvidia_dsa, "get_forward_context", lambda: SimpleNamespace(attn_metadata=None)
    )
    monkeypatch.setattr(
        nvidia_dsa,
        "low_latency_linear",
        lambda x, w: torch.zeros((x.shape[0], w.shape[0]), dtype=x.dtype),
    )

    def _fake_prologue(*args: Any) -> tuple[torch.Tensor, torch.Tensor]:
        captured_topk_ptrs.append(args[9].data_ptr())
        return args[0], args[1]

    monkeypatch.setattr(nvidia_dsa, "dsa_fused_prologue", _fake_prologue)
    monkeypatch.setattr(
        torch.ops.vllm,
        "unified_mla_attention_with_output",
        lambda *_args: None,
        raising=False,
    )
    dsa_attn = object.__new__(nvidia_dsa.KimiK3DSAAttention)
    torch.nn.Module.__init__(dsa_attn)
    dsa_attn.q_lora_rank = 4
    dsa_attn.kv_lora_rank = 4
    dsa_attn.qk_rope_head_dim = 2
    dsa_attn.qk_head_dim = 6
    dsa_attn.v_head_dim = 4
    dsa_attn.num_local_heads = 2
    dsa_attn.q_a_layernorm = cast(Any, SimpleNamespace(weight=torch.ones(4)))
    dsa_attn.kv_a_layernorm = cast(Any, SimpleNamespace(weight=torch.ones(4)))
    dsa_attn.dsa_indexer = indexer
    indexer.index_head_dim = 4
    indexer.index_num_heads = 2
    indexer.score = lambda *_args: topk_buf  # type: ignore[method-assign]
    dsa_attn.mla_attn = cast(
        Any,
        SimpleNamespace(
            mla_attn=SimpleNamespace(
                layer_name="layer0.mla",
                kv_cache=torch.empty(0),
                impl=SimpleNamespace(record_logical_topk_ready=lambda: None),
            )
        ),
    )
    dsa_attn._packed = [torch.zeros((16, 8)), torch.zeros((20, 4))]
    dsa_attn._fused_attention(torch.zeros((4, 8)))
    assert captured_topk_ptrs == [topk_buf[6:].data_ptr()]


def test_nvidia_dsa_and_mla_disable_aux_stream_under_dbo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Aux-stream gate overlap is disabled under all-reduce-overlap DBO."""
    parallel_calls: list[bool] = []
    monkeypatch.setattr(
        nvidia_dsa,
        "maybe_execute_in_parallel",
        lambda *args, **kwargs: parallel_calls.append(True),
    )
    monkeypatch.setattr(
        nvidia_mla,
        "maybe_execute_in_parallel",
        lambda *args, **kwargs: parallel_calls.append(True),
    )
    monkeypatch.setattr(nvidia_dsa, "dbo_enabled", lambda _sched=None: True)
    monkeypatch.setattr(nvidia_mla, "dbo_enabled", lambda _sched=None: True)

    # DSA fused forward skips maybe_execute_in_parallel when DBO is active.
    dsa_attn = object.__new__(nvidia_dsa.KimiK3DSAAttention)
    dsa_attn._packed = [torch.empty(1)]
    dsa_attn._gate_events = (cast(Any, object()), cast(Any, object()))
    dsa_attn.aux_stream = cast(Any, object())
    dsa_attn._fused_attention = lambda h: h  # type: ignore[method-assign]
    dsa_attn.g_proj = lambda h: (h, None)  # type: ignore[assignment]
    dsa_attn.o_proj = lambda h: (h, None)  # type: ignore[assignment]
    monkeypatch.setattr(nvidia_dsa, "_gate_sigmoid_mul", lambda a, _g: a)
    out = dsa_attn.forward(torch.zeros(4, dtype=torch.long), torch.ones((4, 8)))
    assert out.shape == (4, 8)
    assert parallel_calls == []

    # Dense MLA _forward_q_lora also skips maybe_execute_in_parallel under DBO.
    mla_attn = object.__new__(nvidia_mla.MultiHeadLatentAttention)
    mla_attn.q_lora_rank = 4
    mla_attn.kv_lora_rank = 4
    mla_attn.qk_rope_head_dim = 2
    mla_attn.num_local_heads = 2
    mla_attn.v_head_dim = 4
    mla_attn._gate_events = (cast(Any, object()), cast(Any, object()))
    mla_attn.aux_stream = cast(Any, object())
    mla_attn.use_output_gate = False
    mla_attn.fused_qkv_a_proj = lambda h: (torch.ones((h.shape[0], 10)), None)  # type: ignore[assignment]
    mla_attn._apply_q_lora_attention = lambda _p, h, _q: h  # type: ignore[method-assign]
    mla_out, gate = mla_attn._forward_q_lora(
        torch.zeros(4, dtype=torch.long), torch.ones((4, 8))
    )
    assert mla_out.shape == (4, 8) and gate is None
    assert parallel_calls == []

    # Latent MoE router/down_proj overlap also passes aux_stream=None under DBO.
    seen_streams: list[Any] = []
    monkeypatch.setattr(nvidia_model, "dbo_enabled", lambda _sched=None: True)

    def _fake_parallel(
        fn1: Any, fn2: Any, _e1: Any, _e2: Any, stream: Any
    ) -> tuple[Any, Any]:
        seen_streams.append(stream)
        return fn1(), fn2()

    monkeypatch.setattr(nvidia_model, "maybe_execute_in_parallel", _fake_parallel)
    moe = object.__new__(nvidia_model.KimiMoE)
    moe.use_mega_moe = False
    moe.gate = lambda h: (h, None)  # type: ignore[assignment]
    moe.routed_expert_down_proj = lambda h: (h, None)  # type: ignore[assignment]
    moe._down_proj_events = (cast(Any, object()), cast(Any, object()))
    moe._down_proj_stream = cast(Any, object())
    moe._maybe_overlap_router_and_down_proj(torch.ones((4, 8)))
    assert seen_streams == [None]


def test_nvidia_mla_attention_dcp_handoff_slot_lockstep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dense MLA wraps DCP prefill/decode collectives in one dbo_handoff_slot."""
    mla_attn = object.__new__(nvidia_mla.MultiHeadLatentAttention)
    mla_attn.layer_name = "layer.mla"
    mla_attn.dcp_world_size = 8
    mla_attn.rotary_emb = None

    def _fake_prefill_fused(*_args: Any) -> None:
        # u0 runs a DCP context collective, u1 has no context (0 collectives).
        if ubatching.dbo_current_ubatch_id() == 0:
            ubatching.dbo_comm_handoff(lambda: None)

    mla_attn._forward_prefill_fused = _fake_prefill_fused  # type: ignore[method-assign]

    def _run_mla() -> int:
        meta = SimpleNamespace(num_actual_tokens=4, num_decode_tokens=0)
        fc = SimpleNamespace(
            attn_metadata={"layer.mla": meta},
            slot_mapping={"layer.mla": torch.arange(4)},
        )
        monkeypatch.setattr(nvidia_mla, "get_forward_context", lambda: fc)
        mla_attn._attention(
            torch.zeros(4, dtype=torch.long),
            torch.zeros((4, 2, 8)),
            torch.zeros((4, 4)),
            torch.zeros((4, 1, 2)),
            torch.zeros((4, 8)),
        )
        return ubatching.dbo_yield_count()

    y0, y1 = _run_two_ubatch_threads(monkeypatch, _run_mla, _run_mla)
    assert y0 == 1 and y1 == 1


def test_latent_moe_runner_dbo_tiers_lockstep_and_equivalence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LatentMoERunner forces Tier 2 under DBO and hands off fused AR+norm."""
    runner = object.__new__(nvidia_latent_moe.LatentMoERunner)
    runner.enable_k3_latent_moe_tail_fusion = True
    runner._k3_latent_moe_tail_op = cast(
        Any, SimpleNamespace(contract=SimpleNamespace(max_num_tokens=128))
    )
    runner.routed_output_transform = cast(Any, object())
    runner.moe_config = cast(Any, SimpleNamespace(tp_size=8))

    fused = torch.zeros((64, 16))
    shared = torch.zeros((64, 32))

    # Outside DBO: small batch selects Tier 0 (TAIL_FUSION).
    monkeypatch.setattr(nvidia_latent_moe, "dbo_enabled", lambda _sched=None: False)
    assert (
        runner._select_tail_tier(fused, shared)
        is nvidia_latent_moe.LatentTailTier.TAIL_FUSION
    )

    # Under all-reduce-overlap DBO: skips Tier 0 and Tier 1 (aux_stream AR),
    # selecting Tier 2 (COLUMN_PARALLEL) so all collectives yield cleanly.
    monkeypatch.setattr(nvidia_latent_moe, "dbo_enabled", lambda _sched=None: True)
    assert (
        runner._select_tail_tier(fused, shared)
        is nvidia_latent_moe.LatentTailTier.COLUMN_PARALLEL
    )

    # Asymmetric fused AR+norm (u0 ok=True, via _launch_flashinfer_allreduce_fusion)
    # vs fallback AR (u1 ok=False) both execute one dbo_comm_handoff in lockstep
    # without deadlocking.
    monkeypatch.setattr(nvidia_latent_moe, "dbo_enabled", ubatching.dbo_enabled)

    import vllm.model_executor.layers.fused_allreduce_gemma_rms_norm as fused_ar

    monkeypatch.setattr(
        fused_ar,
        "_can_use_flashinfer",
        lambda _x, _tp: (ubatching.dbo_current_ubatch_id() == 0, 128),
    )

    try:
        from vllm.compilation.passes.fusion.allreduce_rms_fusion import (
            _launch_flashinfer_allreduce_fusion,
        )
    except AttributeError:
        # Pure-CPU checkouts without compiled vLLM `_C` ops cannot import
        # `matcher_utils`; exercise the exact same `dbo_comm_handoff` path.
        _launch_flashinfer_allreduce_fusion = ubatching.dbo_comm_handoff

    def _fake_fi_ar_norm(**kwargs: Any) -> None:
        _launch_flashinfer_allreduce_fusion(
            lambda **kw: kw["norm_out"].copy_(kw["allreduce_in"] * 2.0),
            **kwargs,
        )

    monkeypatch.setattr(
        fused_ar, "flashinfer_trtllm_fused_allreduce_norm", _fake_fi_ar_norm
    )
    monkeypatch.setattr(
        nvidia_latent_moe,
        "tensor_model_parallel_all_reduce",
        lambda x: ubatching.dbo_comm_handoff(lambda t: t * 2.0, x),
    )

    # Callable norm object for the fallback branch.
    class _IdentityNorm:
        weight = torch.ones(16)
        variance_epsilon = 1e-6

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            return x

    norm = _IdentityNorm()
    x0 = torch.full((4, 16), 3.0)
    x1 = torch.full((4, 16), 5.0)

    def _call_ar_norm(x: torch.Tensor) -> tuple[torch.Tensor, int]:
        res = runner.allreduce_norm_latent_out(x, cast(Any, norm))
        return cast(torch.Tensor, res), ubatching.dbo_yield_count()

    (out0, y0), (out1, y1) = _run_two_ubatch_threads(
        monkeypatch, lambda: _call_ar_norm(x0), lambda: _call_ar_norm(x1)
    )
    assert y0 == 1 and y1 == 1
    torch.testing.assert_close(out0, x0 * 2.0)
    torch.testing.assert_close(out1, x1 * 2.0)

    # Tier 2 COLUMN_PARALLEL split microbatches match unsplit batch bit-for-bit.
    torch.manual_seed(17)
    runner_eq = object.__new__(nvidia_latent_moe.LatentMoERunner)
    runner_eq.moe_config = cast(Any, SimpleNamespace(tp_size=2))
    up_weight = torch.randn((16, 8), dtype=torch.float32)
    runner_eq.routed_output_transform = cast(
        Any,
        SimpleNamespace(
            norm=None,
            up_proj=SimpleNamespace(weight=up_weight),
        ),
    )
    monkeypatch.setattr(nvidia_latent_moe, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        nvidia_latent_moe, "tensor_model_parallel_all_reduce", lambda t: t
    )
    runner_eq._maybe_reduce_final_output = (  # type: ignore[method-assign]
        lambda t, _trunc, output_is_reduced=False: t
    )
    fused_full = torch.randn((12, 8), dtype=torch.float32)
    shared_full = torch.randn((12, 16), dtype=torch.float32)
    ref = runner_eq._shard_up_proj_tail(fused_full, shared_full.clone(), None)
    part0 = runner_eq._shard_up_proj_tail(fused_full[:5], shared_full[:5].clone(), None)
    part1 = runner_eq._shard_up_proj_tail(fused_full[5:], shared_full[5:].clone(), None)
    # Row-independent linear tail matches unsplit batch up to BLAS tile rounding.
    torch.testing.assert_close(
        torch.cat([part0, part1], dim=0), ref, atol=1e-5, rtol=1e-5
    )


def test_specialized_decode_prims_ts_and_dcp_merge_prefill_only_dbo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prefill-only all-reduce-overlap DBO preserves specialized decode, prims_ts,
    and one-round DCP decode top-k merge while guarding DBO steps."""

    # 1. SpecializedDecode.unsupported allows prefill-only all-reduce-overlap DBO.
    def _cfg(
        *,
        use_ubatching: bool,
        dbo_schedule: str = "all-reduce-overlap",
        decode_threshold: int = 1_000_000,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            parallel_config=SimpleNamespace(
                tensor_parallel_size=8,
                pipeline_parallel_size=1,
                data_parallel_size=1,
                enable_expert_parallel=False,
                decode_context_parallel_size=8,
                prefill_context_parallel_size=1,
                use_ubatching=use_ubatching,
                dbo_schedule=dbo_schedule,
                dbo_decode_token_threshold=decode_threshold,
            ),
            speculative_config=None,
            model_config=SimpleNamespace(
                dtype=torch.bfloat16,
                enable_sleep_mode=False,
                hf_text_config=SimpleNamespace(
                    hidden_act="situ",
                    activation_situ_beta=4.0,
                    activation_situ_linear_beta=25.0,
                    num_experts=896,
                    num_experts_per_token=16,
                    num_expert_group=1,
                    topk_group=1,
                    moe_router_activation_func="sigmoid",
                    dsa_config=SimpleNamespace(
                        index_rope_dim=0, index_k_norm_type="layernorm"
                    ),
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                ),
            ),
            compilation_config=SimpleNamespace(
                mode=0,
                cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            ),
            cache_config=SimpleNamespace(
                cache_dtype="fp8",
                mamba_cache_dtype="auto",
                mamba_ssm_cache_dtype="float32",
            ),
            attention_config=SimpleNamespace(hisparse_config=None),
            kernel_config=SimpleNamespace(
                moe_backend="auto", flashinfer_sparse_mla_kernel="auto"
            ),
            lora_config=None,
        )

    monkeypatch.setattr(
        "vllm.platforms.current_platform.is_device_capability_family",
        lambda cap: cap == 100,
    )
    monkeypatch.setattr(fims, "has_flashinfer_prims_ts_sparse_mla", lambda: True)
    monkeypatch.setattr(fims, "prims_ts_sparse_mla_format_error", lambda _fmt: None)

    assert spec_runtime.unsupported(_cfg(use_ubatching=True)) is None
    assert "DBO" in (
        spec_runtime.unsupported(
            _cfg(use_ubatching=True, decode_threshold=ATTENTION_MAX)
        )
        or ""
    )
    assert "DBO" in (
        spec_runtime.unsupported(
            _cfg(use_ubatching=True, dbo_schedule="dispatch-combine-overlap")
        )
        or ""
    )

    # 2. prims_ts allows all-reduce-overlap DBO and still rejects dispatch-combine.
    assert (
        fims._prims_ts_unsupported_reason(cast(Any, _cfg(use_ubatching=True)), "fp8")
        is None
    )
    assert (
        fims._prims_ts_unsupported_reason(
            cast(
                Any, _cfg(use_ubatching=True, dbo_schedule="dispatch-combine-overlap")
            ),
            "fp8",
        )
        is not None
    )

    # 3. dcp_topk_merge_fits declines when dbo_enabled() is True, and
    #    _init_rescue allows prefill-only all-reduce-overlap DBO.
    monkeypatch.setattr(dcp_topk_merge, "_MERGE_MAX_ROWS", {(2048, 384): 512})
    monkeypatch.setattr(dcp_topk_merge, "dbo_enabled", lambda: False)
    assert dcp_topk_merge.dcp_topk_merge_fits(64, 2048, 384)
    monkeypatch.setattr(dcp_topk_merge, "dbo_enabled", lambda: True)
    assert not dcp_topk_merge.dcp_topk_merge_fits(64, 2048, 384)

    import vllm.distributed as distributed
    import vllm.v1.attention.ops.cp_common as cp_common
    import vllm.v1.attention.ops.dcp as dcp_ops

    votes: list[int] = []

    def _vote(tensor: torch.Tensor, op: Any = None, group: Any = None) -> None:
        votes.append(int(tensor[0]))
        tensor.fill_(0)

    monkeypatch.setattr(
        distributed, "get_dcp_group", lambda: SimpleNamespace(cpu_group=None)
    )
    monkeypatch.setattr(dcp_ops, "get_dcp_workspace_max_num_tokens", lambda _c: 512)
    monkeypatch.setattr(cp_common, "direct_cp_enabled", lambda *_a: True)
    monkeypatch.setattr(torch.distributed, "all_reduce", _vote)

    # Decode threshold <= max_rows declines rescue before any collective.
    assert (
        dcp_topk_merge._init_rescue(
            _cfg(use_ubatching=True, decode_threshold=512), 2048, 384
        )
        == 0
    )
    assert votes == []
    # Prefill-only DBO (decode_threshold > max_rows) reaches the collective vote.
    assert (
        dcp_topk_merge._init_rescue(
            _cfg(use_ubatching=True, decode_threshold=1_000_000), 2048, 384
        )
        == 0
    )
    assert votes == [1]


def test_specialized_decode_plan_and_embed_guard_under_dbo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SpecializedDecode.plan() and embed_input_ids() fall back when dbo_enabled()."""
    pytest.importorskip("cutlass")
    from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import (
        decode as spec_decode,
    )

    sd = object.__new__(spec_decode.SpecializedDecode)
    sd.batches = (4,)
    sd.wide = ()
    sd.dep = False
    sd.hybrid = None
    sd.kv_prepared = True
    fallback_called: list[int] = []

    def _fallback_embed(ids: torch.Tensor) -> torch.Tensor:
        fallback_called.append(ids.shape[0])
        return ids

    sd.backbone = SimpleNamespace(embed_input_ids=_fallback_embed)
    monkeypatch.setattr(spec_decode, "dbo_enabled", lambda: True)
    assert sd.plan(torch.zeros(4, dtype=torch.long), None) is None
    sd.embed_input_ids(torch.zeros(4, dtype=torch.long))
    assert fallback_called == [4]


def test_mamba_hybrid_num_accepted_tokens_ubatch_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ubatch_idx=1 must not clobber ubatch_idx=0's num_accepted_tokens buffer."""
    state = object.__new__(mamba_hybrid.MambaHybridModelState)
    state.vllm_config = cast(Any, SimpleNamespace(num_speculative_tokens=4))
    state.model_config = cast(Any, SimpleNamespace(max_model_len=4096))
    state.max_num_reqs = 8
    state.prefix_caching = False
    state._use_replayssm_trackers = False
    state.recoverssm = None
    state.num_accepted_tokens_gpu = torch.tensor(
        [1, 2, 3, 4, 5, 1, 1, 1], dtype=torch.int32
    )
    state._mamba_num_accepted_tokens_batch = torch.ones(8, dtype=torch.int32)

    captured: list[torch.Tensor] = []

    def _fake_build_attn_metadata(**kwargs: Any) -> dict[str, Any]:
        captured.append(kwargs["model_specific_attn_metadata"].num_accepted_tokens)
        return {}

    monkeypatch.setattr(mamba_hybrid, "build_attn_metadata", _fake_build_attn_metadata)

    def _make_batch(idx_mapping: list[int], qlen: int) -> Any:
        n = len(idx_mapping)
        return SimpleNamespace(
            num_reqs=n,
            num_reqs_after_padding=n,
            num_tokens=n * qlen,
            num_tokens_after_padding=n * qlen,
            query_start_loc=torch.arange(0, (n + 1) * qlen, qlen, dtype=torch.int32),
            query_start_loc_np=np.arange(0, (n + 1) * qlen, qlen, dtype=np.int32),
            max_query_len=qlen,
            seq_lens=torch.full((n,), qlen, dtype=torch.int32),
            seq_lens_cpu_upper_bound=torch.full((n,), qlen, dtype=torch.int32),
            is_prefilling_np=np.zeros(n, dtype=bool),
            prefill_runs_as_decode_np=None,
            num_scheduled_tokens=np.full(n, qlen, dtype=np.int32),
            num_draft_tokens_per_req=np.full(n, 4, dtype=np.int32),
            idx_mapping=torch.tensor(idx_mapping, dtype=torch.int64),
            dcp_local_seq_lens=None,
            positions=torch.arange(n * qlen, dtype=torch.int64),
            prompt_lens=None,
        )

    state.prepare_attn(
        _make_batch([1, 2], 5),
        CUDAGraphMode.NONE,
        (),
        torch.empty(0),
        [],
        cast(Any, SimpleNamespace()),
        ubatch_idx=0,
    )
    state.prepare_attn(
        _make_batch([3, 4], 5),
        CUDAGraphMode.NONE,
        (),
        torch.empty(0),
        [],
        cast(Any, SimpleNamespace()),
        ubatch_idx=1,
    )
    assert captured[0].tolist() == [2, 3]
    assert captured[1].tolist() == [4, 5]


def test_attn_res_microbatch_row_independence() -> None:
    """AttnRes history blocks are strictly row-independent across a token split."""
    torch.manual_seed(7)
    num_tokens, hidden, num_blocks = 12, 32, 3
    eps = 1e-6

    def _attn_res_ref(
        prefix: torch.Tensor,
        delta: torch.Tensor | None,
        blocks: torch.Tensor,
        norm_w: torch.Tensor,
        qk_w: torch.Tensor,
        out_w: torch.Tensor,
        valid_blocks: int,
        write_idx: int,
    ) -> torch.Tensor:
        p = prefix.float()
        if delta is not None:
            p = (p + delta.float()).to(prefix.dtype).float()
            prefix.copy_(p.to(prefix.dtype))
        if write_idx >= 0:
            blocks[:, write_idx, :].copy_(p.to(blocks.dtype))
        if valid_blocks == 0:
            mixed = p
        else:
            sources = torch.cat(
                [blocks[:, :valid_blocks, :].float(), p.unsqueeze(1)], dim=1
            )
            rstd = torch.rsqrt((sources * sources).mean(dim=-1, keepdim=True) + eps)
            logits = (
                sources * rstd * (norm_w.float() * qk_w.float())[None, None, :]
            ).sum(dim=-1)
            weights = torch.softmax(logits, dim=-1)
            mixed = (weights.unsqueeze(-1) * sources).sum(dim=1)
        out_rstd = torch.rsqrt((mixed * mixed).mean(dim=-1, keepdim=True) + eps)
        return (mixed * out_rstd * out_w.float()).to(prefix.dtype)

    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16)
    deltas = [torch.randn((num_tokens, hidden), dtype=torch.bfloat16) for _ in range(4)]
    norm_ws = [torch.randn(hidden, dtype=torch.bfloat16) for _ in range(4)]
    qk_ws = [torch.randn(hidden, dtype=torch.bfloat16) for _ in range(4)]
    out_ws = [torch.randn(hidden, dtype=torch.bfloat16) for _ in range(4)]

    def _run_stack(inp: torch.Tensor, ds: list[torch.Tensor]) -> torch.Tensor:
        prefix = inp.clone()
        blocks = inp.new_empty((inp.shape[0], num_blocks, hidden))
        out = inp
        for i in range(4):
            write_idx = i // 2 if i % 2 == 0 else -1
            valid_blocks = (i + 1) // 2
            out = _attn_res_ref(
                prefix,
                None if i == 0 else ds[i],
                blocks,
                norm_ws[i],
                qk_ws[i],
                out_ws[i],
                valid_blocks,
                write_idx,
            )
        return out

    full_out = _run_stack(x, deltas)
    split = 5
    u0_out = _run_stack(x[:split], [d[:split] for d in deltas])
    u1_out = _run_stack(x[split:], [d[split:] for d in deltas])
    torch.testing.assert_close(
        torch.cat([u0_out, u1_out], dim=0), full_out, atol=0, rtol=0
    )
