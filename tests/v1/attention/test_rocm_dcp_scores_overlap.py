# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

import vllm.model_executor.layers.attention.mla_attention as mla_mod
from vllm.model_executor.layers.attention.mla_attention import MLAAttention
from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
    ROCMAiterMLASparseImpl,
)


def _make_stub_impl(
    *,
    dcp_world_size: int = 8,
    dcp_rank: int = 2,
    use_hisparse: bool = False,
    dcp_scores: torch.Tensor | None = None,
    topk_indices_buffer: torch.Tensor | None = None,
    prefill_state: list[bool] | None = None,
) -> ROCMAiterMLASparseImpl:
    impl = ROCMAiterMLASparseImpl.__new__(ROCMAiterMLASparseImpl)
    impl.use_hisparse = use_hisparse
    impl.dcp_world_size = dcp_world_size
    impl.dcp_rank = dcp_rank
    impl.dcp_scores = dcp_scores
    impl.topk_indices_buffer = topk_indices_buffer
    impl._dcp_scores_prefill_state = prefill_state
    impl.supports_quant_query_input = False
    impl.is_sparse = True
    return impl


def test_can_overlap_dcp_scores_guards() -> None:
    scores = torch.empty((128, 2048), dtype=torch.float32)
    topk = torch.empty((128, 2048), dtype=torch.int32)
    decode_meta = SimpleNamespace(num_prefills=0)
    prefill_meta = SimpleNamespace(num_prefills=1)

    impl = _make_stub_impl(
        dcp_scores=scores, topk_indices_buffer=topk, prefill_state=[False]
    )
    assert impl.can_overlap_dcp_scores(decode_meta, 128)  # type: ignore[arg-type]
    assert impl.can_overlap_dcp_scores(decode_meta, 1)  # type: ignore[arg-type]
    assert not impl.can_overlap_dcp_scores(decode_meta, 0)  # type: ignore[arg-type]
    assert not impl.can_overlap_dcp_scores(decode_meta, 129)  # type: ignore[arg-type]
    assert not impl.can_overlap_dcp_scores(prefill_meta, 64)  # type: ignore[arg-type]

    impl._dcp_scores_prefill_state = [True]
    assert impl.can_overlap_dcp_scores(prefill_meta, 64)  # type: ignore[arg-type]

    assert not _make_stub_impl(
        use_hisparse=True, dcp_scores=scores, topk_indices_buffer=topk
    ).can_overlap_dcp_scores(decode_meta, 64)  # type: ignore[arg-type]
    assert not _make_stub_impl(
        dcp_world_size=1, dcp_scores=scores, topk_indices_buffer=topk
    ).can_overlap_dcp_scores(decode_meta, 64)  # type: ignore[arg-type]
    assert not _make_stub_impl(
        dcp_scores=None, topk_indices_buffer=topk
    ).can_overlap_dcp_scores(decode_meta, 64)  # type: ignore[arg-type]
    assert not _make_stub_impl(
        dcp_scores=scores, topk_indices_buffer=None
    ).can_overlap_dcp_scores(decode_meta, 64)  # type: ignore[arg-type]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("rope_dim", [64, 0])
def test_mla_dcp_scores_overlap_serialization_and_parity_gpu(
    monkeypatch: pytest.MonkeyPatch,
    rope_dim: int,
) -> None:
    """Verify double-pipelined 2-stream overlap:
    1. Both DCP collectives execute strictly on main_stream in order
       [gather_dcp_scores, query_gather].
    2. Query absorption and score merge execute on side_stream != main_stream.
    3. Outputs (mqa_q, packed, indptr) are bit-for-bit identical to the
       sequential path in BOTH eager mode and CUDA graph capture/replay.
    """
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        pytest.skip("ROCm-specific overlap path")

    torch.manual_seed(31 + rope_dim)
    device = torch.device("cuda")
    B, N, P, L, R = 128, 12, 128, 512, rope_dim
    dcp_world_size, dcp_rank = 8, 3
    K = 2048
    page_size = 1
    num_blocks = 4096

    q = torch.randn((B, N, P + R), dtype=torch.bfloat16, device=device) * 0.2
    w_uk_t = torch.randn((N, P, L), dtype=torch.bfloat16, device=device) * 0.05
    kv_cache = torch.empty(
        (num_blocks, page_size, 656), dtype=torch.uint8, device=device
    )
    dcp_scores_local = torch.randn((B, K), dtype=torch.float32, device=device)
    all_rank_scores = torch.randn(
        (dcp_world_size, B, K), dtype=torch.float32, device=device
    )
    all_rank_scores[dcp_rank].copy_(dcp_scores_local)
    local_indices = torch.randint(0, 1024, (B, K), dtype=torch.int32, device=device)
    block_table = torch.randint(
        0, num_blocks, (B, 1024), dtype=torch.int32, device=device
    )
    req_id_per_token = torch.arange(B, dtype=torch.int32, device=device)
    attn_metadata = SimpleNamespace(
        num_prefills=0,
        block_size=page_size,
        block_table=block_table,
        req_id_per_token=req_id_per_token,
    )

    call_log: list[tuple[str, int]] = []

    def _fake_gather_dcp_scores(
        num_actual_toks: int, _attn_metadata: object = None
    ) -> torch.Tensor:
        cur = torch.cuda.current_stream(device).cuda_stream
        call_log.append(("gather_dcp_scores", cur))
        out = torch.empty(
            (dcp_world_size * num_actual_toks, K), dtype=torch.float32, device=device
        )
        out.copy_(all_rank_scores[:, :num_actual_toks, :].reshape(-1, K))
        return out

    def _fake_query_gather(mqa_q_local: torch.Tensor) -> torch.Tensor:
        cur = torch.cuda.current_stream(device).cuda_stream
        call_log.append(("query_gather", cur))
        return mqa_q_local.repeat(1, dcp_world_size, 1).contiguous()

    impl = _make_stub_impl(
        dcp_world_size=dcp_world_size,
        dcp_rank=dcp_rank,
        dcp_scores=dcp_scores_local,
        topk_indices_buffer=local_indices,
        prefill_state=[False],
    )
    impl.gather_dcp_scores = _fake_gather_dcp_scores  # type: ignore[method-assign]

    orig_merge = impl.merge_gathered_dcp_scores

    def _logged_merge(*args, **kwargs):
        cur = torch.cuda.current_stream(device).cuda_stream
        call_log.append(("merge_gathered_dcp_scores", cur))
        return orig_merge(*args, **kwargs)

    impl.merge_gathered_dcp_scores = _logged_merge  # type: ignore[method-assign]

    layer = MLAAttention.__new__(MLAAttention)
    torch.nn.Module.__init__(layer)
    layer.impl = impl  # type: ignore[assignment]
    layer.num_heads = N
    layer.kv_lora_rank = L
    layer.qk_nope_head_dim = P
    layer.qk_rope_head_dim = R
    layer.kv_cache_dtype = "fp8_ds_mla"
    layer.use_pcp = False
    layer.q_pad_num_heads = None
    layer.is_aiter_triton_fp4_bmm_enabled = False
    layer.is_aiter_triton_fp8_bmm_enabled = False
    layer.is_amx_bmm_enabled = False
    layer.is_aiter_fused_decode_query_enabled = False
    layer.W_UK_T = w_uk_t
    layer.W_UK_T_mxfp8 = None
    layer.W_UK_T_dcp_qrep = None
    layer.W_UK_T_dcp_qrep_mxfp8 = None
    layer.kv_b_proj = SimpleNamespace()  # type: ignore[assignment]
    layer.dcp_manager = SimpleNamespace(query_gather=_fake_query_gather)  # type: ignore[assignment]

    # Negative eager gate check (default off outside CUDA graph capture).
    assert not layer._can_overlap_dcp_scores_and_query(
        q,
        attn_metadata,  # type: ignore[arg-type]
        B,
        dcp_gather=None,
        gathered_context=None,
        shardq=None,
        has_mla_lora=False,
        fp8_attention=True,
        fused_q_heads=None,
    )

    # Sequential reference
    ref_mqa_q = layer._prepare_mqa_query(
        q, qrep_decode=False, gather_query=True, gather_dcp_query=True
    )
    assert isinstance(ref_mqa_q, torch.Tensor)
    ref_gathered = _fake_gather_dcp_scores(B)
    ref_packed, ref_indptr = orig_merge(
        ref_gathered,
        kv_cache,
        attn_metadata,  # type: ignore[arg-type]
        B,
    )
    torch.cuda.synchronize()

    # Eager overlap via test hook
    monkeypatch.setattr(mla_mod, "_FORCE_DCP_SCORES_OVERLAP_FOR_TEST", True)
    assert layer._can_overlap_dcp_scores_and_query(
        q,
        attn_metadata,  # type: ignore[arg-type]
        B,
        dcp_gather=None,
        gathered_context=None,
        shardq=None,
        has_mla_lora=False,
        fp8_attention=True,
        fused_q_heads=None,
    )
    monkeypatch.setattr(mla_mod.envs, "VLLM_BATCH_INVARIANT", True)
    assert not layer._can_overlap_dcp_scores_and_query(
        q,
        attn_metadata,  # type: ignore[arg-type]
        B,
        dcp_gather=None,
        gathered_context=None,
        shardq=None,
        has_mla_lora=False,
        fp8_attention=True,
        fused_q_heads=None,
    )
    monkeypatch.setattr(mla_mod.envs, "VLLM_BATCH_INVARIANT", False)

    call_log.clear()
    main_stream_ptr = torch.cuda.current_stream(device).cuda_stream
    ov_mqa_q, (ov_packed, ov_indptr) = (
        layer._prepare_mqa_query_and_dcp_scores_overlapped(
            q,
            kv_cache,
            attn_metadata,  # type: ignore[arg-type]
            B,
        )
    )
    torch.cuda.synchronize()

    assert [name for name, _ in call_log] == [
        "gather_dcp_scores",
        "query_gather",
        "merge_gathered_dcp_scores",
    ]
    assert call_log[0][1] == main_stream_ptr
    assert call_log[1][1] == main_stream_ptr
    assert call_log[2][1] != main_stream_ptr
    assert torch.equal(ov_mqa_q, ref_mqa_q)
    assert torch.equal(ov_indptr, ref_indptr)
    total_valid = int(ref_indptr[-1].item())
    assert torch.equal(ov_packed[:total_valid], ref_packed[:total_valid])

    # CUDA Graph capture + replay (production path: test hook disabled!)
    monkeypatch.setattr(mla_mod, "_FORCE_DCP_SCORES_OVERLAP_FOR_TEST", False)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        assert layer._can_overlap_dcp_scores_and_query(
            q,
            attn_metadata,  # type: ignore[arg-type]
            B,
            dcp_gather=None,
            gathered_context=None,
            shardq=None,
            has_mla_lora=False,
            fp8_attention=True,
            fused_q_heads=None,
        )
        g_mqa_q, (g_packed, g_indptr) = (
            layer._prepare_mqa_query_and_dcp_scores_overlapped(
                q,
                kv_cache,
                attn_metadata,  # type: ignore[arg-type]
                B,
            )
        )

    # Mutate inputs before replay and verify bit-exact match on updated data.
    q.normal_(0.0, 0.2)
    all_rank_scores.normal_(0.0, 1.0)
    dcp_scores_local.copy_(all_rank_scores[dcp_rank])
    g.replay()
    torch.cuda.synchronize()

    ref_mqa_q2 = layer._prepare_mqa_query(
        q, qrep_decode=False, gather_query=True, gather_dcp_query=True
    )
    assert isinstance(ref_mqa_q2, torch.Tensor)
    ref_packed2, ref_indptr2 = orig_merge(
        _fake_gather_dcp_scores(B),
        kv_cache,
        attn_metadata,  # type: ignore[arg-type]
        B,
    )
    torch.cuda.synchronize()

    assert torch.equal(g_mqa_q, ref_mqa_q2)
    assert torch.equal(g_indptr, ref_indptr2)
    total_valid2 = int(ref_indptr2[-1].item())
    assert torch.equal(g_packed[:total_valid2], ref_packed2[:total_valid2])


def test_forward_mqa_uses_precomputed_dcp_topk_without_regather(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Passing precomputed_dcp_topk to ROCMAiterMLASparseImpl.forward_mqa skips
    dcp_scores all_gather and forwards the precomputed (packed, indptr)."""
    B, N, L, R = 8, 12, 512, 64
    topk = 32
    impl = _make_stub_impl(
        dcp_world_size=8,
        dcp_rank=0,
        dcp_scores=torch.zeros((B, topk), dtype=torch.float32),
        topk_indices_buffer=torch.zeros((B, topk), dtype=torch.int32),
    )
    impl.kv_cache_dtype = "fp8_ds_mla"
    impl.kv_lora_rank = L
    impl.qk_rope_head_dim = R
    impl.scale = 1.0

    def _forbid_gather(
        _num_actual_toks: int, _attn_metadata: object = None
    ) -> torch.Tensor:
        raise AssertionError("gather_dcp_scores must not be called")

    impl.gather_dcp_scores = _forbid_gather  # type: ignore[method-assign]

    seen: dict[str, object] = {}

    def _fake_sparse_fwd(
        q, kv, out, scale, indptr, packed, **kwargs
    ) -> torch.Tensor:
        seen["indptr"] = indptr
        seen["packed"] = packed
        seen["has_invalid"] = kwargs["has_invalid"]
        return torch.zeros((q.shape[0], q.shape[1]), dtype=torch.float32)

    monkeypatch.setattr(
        "vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse."
        "rocm_aiter_ops.triton_sparse_mla_fwd",
        _fake_sparse_fwd,
    )

    q = torch.zeros((B, N * 8, L + R), dtype=torch.bfloat16)
    kv_cache = torch.zeros((16, 1, 656), dtype=torch.uint8)
    meta = SimpleNamespace(block_size=1, attn_out_dtype=torch.bfloat16)
    packed = torch.arange(B * topk, dtype=torch.int32)
    indptr = torch.arange(0, (B + 1) * topk, topk, dtype=torch.int32)

    out, lse = impl.forward_mqa(
        q,
        kv_cache,
        meta,  # type: ignore[arg-type]
        SimpleNamespace(),  # type: ignore[arg-type]
        precomputed_dcp_topk=(packed, indptr),
    )
    assert out.shape == (B, N * 8, L)
    assert lse is not None
    assert seen["packed"] is packed
    assert seen["indptr"] is indptr
    assert seen["has_invalid"] is False


def test_merge_gathered_dcp_scores_skips_transpose_when_pre_transposed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When gather_dcp_scores returns pre-transposed `(scores, score_ends)`,
    merge_gathered_dcp_scores passes them straight to merge_dcp_scores."""
    B, dcp_world_size, dcp_rank, K = 4, 8, 2, 16
    impl = _make_stub_impl(
        dcp_world_size=dcp_world_size,
        dcp_rank=dcp_rank,
        dcp_scores=torch.zeros((B, K), dtype=torch.float32),
        topk_indices_buffer=torch.zeros((B, K), dtype=torch.int32),
    )

    def _forbid_transpose(*_args, **_kwargs):
        raise AssertionError("transpose_and_bound_dcp_scores must not be called")

    captured: dict[str, object] = {}

    def _fake_merge(scores, local_indices, *_args, row_ends=None, **_kwargs):
        captured["scores"] = scores
        captured["row_ends"] = row_ends
        return (
            torch.zeros((B * K,), dtype=torch.int32),
            torch.zeros((B + 1,), dtype=torch.int32),
        )

    monkeypatch.setattr(
        "vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse."
        "transpose_and_bound_dcp_scores",
        _forbid_transpose,
    )
    monkeypatch.setattr(
        "vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse.merge_dcp_scores",
        _fake_merge,
    )

    pre_scores = torch.zeros((B, dcp_world_size * K), dtype=torch.float32)
    pre_ends = torch.zeros((B,), dtype=torch.int32)
    meta = SimpleNamespace(
        block_size=1,
        block_table=torch.zeros((B, 4), dtype=torch.int32),
        req_id_per_token=torch.arange(B, dtype=torch.int32),
    )
    kv_cache = torch.zeros((8, 1, 656), dtype=torch.uint8)
    impl.merge_gathered_dcp_scores(
        (pre_scores, pre_ends),
        kv_cache,
        meta,  # type: ignore[arg-type]
        B,
    )
    assert captured["scores"] is pre_scores
    assert captured["row_ends"] is pre_ends


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_mla_dcp_scores_single_phase_overlap_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When `uses_fast_dcp_scores_gather` is True (Lamport 1-shot gather),
    verify 1-phase overlap:
    1. `gather_dcp_scores`, Q absorption, and `query_gather` stay on main_stream.
    2. `merge_gathered_dcp_scores` runs on side_stream != main_stream.
    3. Only 2 HIP events (fork + join) are recorded instead of 4.
    4. Outputs match the sequential path bit-for-bit in eager and CUDA graph.
    """
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        pytest.skip("ROCm-specific overlap path")

    torch.manual_seed(77)
    device = torch.device("cuda")
    B, N, P, L, R = 64, 12, 128, 512, 64
    dcp_world_size, dcp_rank = 8, 2
    K = 2048
    page_size = 1
    num_blocks = 4096

    q = torch.randn((B, N, P + R), dtype=torch.bfloat16, device=device) * 0.2
    w_uk_t = torch.randn((N, P, L), dtype=torch.bfloat16, device=device) * 0.05
    kv_cache = torch.empty(
        (num_blocks, page_size, 656), dtype=torch.uint8, device=device
    )
    dcp_scores_local = torch.randn((B, K), dtype=torch.float32, device=device)
    pre_scores = torch.randn(
        (B, dcp_world_size * K), dtype=torch.float32, device=device
    )
    pre_ends = torch.full((B,), dcp_world_size * K, dtype=torch.int32, device=device)
    local_indices = torch.randint(0, 1024, (B, K), dtype=torch.int32, device=device)
    block_table = torch.randint(
        0, num_blocks, (B, 1024), dtype=torch.int32, device=device
    )
    req_id_per_token = torch.arange(B, dtype=torch.int32, device=device)
    attn_metadata = SimpleNamespace(
        num_prefills=0,
        block_size=page_size,
        block_table=block_table,
        req_id_per_token=req_id_per_token,
    )

    call_log: list[tuple[str, int]] = []
    recorded_events: list[str] = []

    class _CountingEvent:
        def __init__(self, name: str) -> None:
            self._name = name
            self._ev = torch.cuda.Event()

        def record(self, stream: torch.cuda.Stream) -> None:
            recorded_events.append(self._name)
            self._ev.record(stream)

        def __getattr__(self, item: str):
            return getattr(self._ev, item)

    side_stream = torch.cuda.Stream(device=device)
    ev_fork = _CountingEvent("ev_fork")
    ev_q_ready = _CountingEvent("ev_q_ready")
    ev_scores_ready = _CountingEvent("ev_scores_ready")
    ev_topk_merged = _CountingEvent("ev_topk_merged")

    def _fake_state(_device, _main_stream):
        return (side_stream, ev_fork, ev_q_ready, ev_scores_ready, ev_topk_merged)

    def _fake_gather(
        num_actual_toks: int, _attn_metadata: object = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cur = torch.cuda.current_stream(device).cuda_stream
        call_log.append(("gather_dcp_scores", cur))
        return pre_scores[:num_actual_toks], pre_ends[:num_actual_toks]

    def _fake_query_gather(mqa_q_local: torch.Tensor) -> torch.Tensor:
        cur = torch.cuda.current_stream(device).cuda_stream
        call_log.append(("query_gather", cur))
        return mqa_q_local.repeat(1, dcp_world_size, 1).contiguous()

    impl = _make_stub_impl(
        dcp_world_size=dcp_world_size,
        dcp_rank=dcp_rank,
        dcp_scores=dcp_scores_local,
        topk_indices_buffer=local_indices,
        prefill_state=[False],
    )
    impl.uses_fast_dcp_scores_gather = (  # type: ignore[method-assign]
        lambda *_a, **_kw: True
    )
    impl.get_dcp_scores_overlap_state = _fake_state  # type: ignore[method-assign]
    impl.gather_dcp_scores = _fake_gather  # type: ignore[method-assign]
    orig_merge = impl.merge_gathered_dcp_scores

    def _logged_merge(*args, **kwargs):
        cur = torch.cuda.current_stream(device).cuda_stream
        call_log.append(("merge_gathered_dcp_scores", cur))
        return orig_merge(*args, **kwargs)

    impl.merge_gathered_dcp_scores = _logged_merge  # type: ignore[method-assign]

    layer = MLAAttention.__new__(MLAAttention)
    torch.nn.Module.__init__(layer)
    layer.impl = impl  # type: ignore[assignment]
    layer.num_heads = N
    layer.kv_lora_rank = L
    layer.qk_nope_head_dim = P
    layer.qk_rope_head_dim = R
    layer.kv_cache_dtype = "fp8_ds_mla"
    layer.use_pcp = False
    layer.q_pad_num_heads = None
    layer.is_aiter_triton_fp4_bmm_enabled = False
    layer.is_aiter_triton_fp8_bmm_enabled = False
    layer.is_amx_bmm_enabled = False
    layer.is_aiter_fused_decode_query_enabled = False
    layer.W_UK_T = w_uk_t
    layer.W_UK_T_mxfp8 = None
    layer.W_UK_T_dcp_qrep = None
    layer.W_UK_T_dcp_qrep_mxfp8 = None
    layer.kv_b_proj = SimpleNamespace()  # type: ignore[assignment]
    layer.dcp_manager = SimpleNamespace(query_gather=_fake_query_gather)  # type: ignore[assignment]

    orig_prepare = layer._prepare_mqa_query

    def _logged_prepare(*args, **kwargs):
        cur = torch.cuda.current_stream(device).cuda_stream
        call_log.append(("prepare_mqa_query", cur))
        return orig_prepare(*args, **kwargs)

    layer._prepare_mqa_query = _logged_prepare  # type: ignore[method-assign]

    # Sequential reference
    ref_mqa_q = orig_prepare(
        q, qrep_decode=False, gather_query=True, gather_dcp_query=True
    )
    assert isinstance(ref_mqa_q, torch.Tensor)
    ref_packed, ref_indptr = orig_merge(
        (pre_scores, pre_ends),
        kv_cache,
        attn_metadata,  # type: ignore[arg-type]
        B,
    )
    torch.accelerator.synchronize()

    # Eager 1-phase overlap
    monkeypatch.setattr(mla_mod, "_FORCE_DCP_SCORES_OVERLAP_FOR_TEST", True)
    main_id = torch.cuda.current_stream(device).cuda_stream
    call_log.clear()
    recorded_events.clear()
    out_q, (out_packed, out_indptr) = (
        layer._prepare_mqa_query_and_dcp_scores_overlapped(
            q,
            kv_cache,
            attn_metadata,  # type: ignore[arg-type]
            B,
        )
    )
    torch.accelerator.synchronize()

    assert recorded_events == ["ev_fork", "ev_topk_merged"]
    assert [name for name, _ in call_log] == [
        "gather_dcp_scores",
        "prepare_mqa_query",
        "query_gather",
        "merge_gathered_dcp_scores",
    ]
    assert call_log[0][1] == main_id
    assert call_log[1][1] == main_id
    assert call_log[2][1] == main_id
    assert call_log[3][1] == side_stream.cuda_stream
    assert torch.equal(out_q, ref_mqa_q)
    assert torch.equal(out_indptr, ref_indptr)
    assert torch.equal(
        out_packed[: int(ref_indptr[-1])], ref_packed[: int(ref_indptr[-1])]
    )

    # Verify CUDA graph capture/replay parity with real torch.cuda.Event objects
    real_events = (
        side_stream,
        torch.cuda.Event(),
        torch.cuda.Event(),
        torch.cuda.Event(),
        torch.cuda.Event(),
    )
    impl.get_dcp_scores_overlap_state = lambda *_a: real_events  # type: ignore[method-assign]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_q, (g_packed, g_indptr) = layer._prepare_mqa_query_and_dcp_scores_overlapped(
            q,
            kv_cache,
            attn_metadata,  # type: ignore[arg-type]
            B,
        )
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(g_q, ref_mqa_q)
    assert torch.equal(g_indptr, ref_indptr)
    assert torch.equal(
        g_packed[: int(ref_indptr[-1])], ref_packed[: int(ref_indptr[-1])]
    )
