# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline unit tests for B300 sub-60s cold-restart optimizations:
1. Communicator aliasing (_DCP == _TP, singleton _PCP/_PP/_DP, _NODE_RANKS fast-path).
2. KV cache sizing warmup skip under VLLM_FAST_TUNE_WARMUP=1.
3. Weight-snapshot skeleton restore fast-paths (NVFP4 & MXFP4/MXFP8 post-processing).
4. Zero CuTe DSL AOT cache invalidation across modified files.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm.model_executor.utils import (
    is_restoring_weight_snapshot,
    weight_snapshot_restore_context,
)


# ---------------------------------------------------------------------------
# 1. Communicator aliasing & _NODE_RANKS fast-path in parallel_state.py
# ---------------------------------------------------------------------------


def _run_init_mp(
    monkeypatch: pytest.MonkeyPatch,
    *,
    world_size: int,
    tp_size: int,
    pp_size: int = 1,
    pcp_size: int = 1,
    dcp_size: int = 1,
    dp_size: int = 1,
    enable_elastic_ep: bool = False,
    use_all2all: bool = False,
):
    from vllm.distributed import parallel_state as ps

    created: list[tuple[str, list[list[int]]]] = []
    destroyed: list[str] = []

    class _FakeGroup:
        def __init__(self, group_ranks: list[list[int]], name: str):
            self.group_ranks = group_ranks
            self.name = name
            self.rank_in_group = 0
            self.ranks = group_ranks[0]
            self.world_size = len(group_ranks[0])
            self.device_communicator = (
                SimpleNamespace(_is_dcp=(name == "dcp")) if self.world_size > 1 else None
            )

        def destroy(self):
            destroyed.append(self.name)

    def _fake_init_group(
        group_ranks,
        local_rank,
        backend,
        use_message_queue_broadcaster=False,
        group_name=None,
        use_all2all=False,
        use_device_communicator=True,
    ):
        created.append((group_name, group_ranks))
        return _FakeGroup(group_ranks, group_name)

    def _fake_init_stateless(group_ranks, group_name, *args, **kwargs):
        created.append((f"stateless:{group_name}", group_ranks))
        return _FakeGroup(group_ranks, f"stateless:{group_name}")

    fake_config = SimpleNamespace(
        model_config=SimpleNamespace(is_moe=True, architecture="KimiK3ForCausalLM"),
        engram_config=None,
        parallel_config=SimpleNamespace(
            data_parallel_size=dp_size,
            data_parallel_master_ip="127.0.0.1",
            _coord_store_port=29500,
            enable_elastic_ep=enable_elastic_ep,
            use_all2all=use_all2all,
            enable_eplb=False,
            eplb_config=SimpleNamespace(rebalance=False, communicator="nixl"),
        ),
    )

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: world_size)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda _g: "nccl")
    monkeypatch.setattr(
        ps,
        "get_world_group",
        lambda: SimpleNamespace(
            local_rank=0,
            rank=0,
            world_size=world_size,
            device_group=object(),
        ),
    )
    monkeypatch.setattr(
        ps, "get_cached_tcp_store_client", lambda *_a, **_kw: object()
    )
    monkeypatch.setattr(ps, "init_model_parallel_group", _fake_init_group)
    monkeypatch.setattr(ps, "_init_stateless_group", _fake_init_stateless)
    import vllm.config as vllm_cfg

    monkeypatch.setattr(vllm_cfg, "get_current_vllm_config", lambda: fake_config)

    attrs = (
        "_TP",
        "_TPC",
        "_ETP",
        "_ENGRAM_DP",
        "_DCP",
        "_PCP",
        "_PP",
        "_PP_SINGLE_STAGE",
        "_DP",
        "_EP",
        "_EPLB",
    )
    saved = {a: getattr(ps, a) for a in attrs}
    for a in attrs:
        setattr(ps, a, None)

    def _restore():
        for a, v in saved.items():
            setattr(ps, a, v)

    ps.initialize_model_parallel(
        tensor_model_parallel_size=tp_size,
        pipeline_model_parallel_size=pp_size,
        prefill_context_model_parallel_size=pcp_size,
        decode_context_model_parallel_size=dcp_size,
    )
    return ps, created, destroyed, _restore


def test_parallel_state_tp8_dcp8_aliases_dcp_and_singletons(
    monkeypatch: pytest.MonkeyPatch,
):
    ps, created, destroyed, restore = _run_init_mp(
        monkeypatch, world_size=8, tp_size=8, dcp_size=8
    )
    try:
        # TP, DCP, ETP, EP all share one 8-rank communicator.
        assert ps._DCP is ps._TP
        assert ps._ETP is ps._TP
        assert ps._EP is ps._TP
        # SM120 PCIe sub-floor gating still treats TP/DCP shared comm as DCP.
        assert ps._TP.device_communicator._is_dcp is True

        # PCP, PP, DP all share one singleton group (2 calls total, not 6).
        assert ps._PCP is ps._PP is ps._DP
        assert [name for name, _ in created] == ["tp", "pcp"]

        ps.destroy_model_parallel()
        assert destroyed == ["tp", "pcp"]
    finally:
        restore()


def test_parallel_state_tp8_dcp4_does_not_alias_dcp_to_tp(
    monkeypatch: pytest.MonkeyPatch,
):
    ps, created, destroyed, restore = _run_init_mp(
        monkeypatch, world_size=8, tp_size=8, dcp_size=4
    )
    try:
        assert ps._DCP is not ps._TP
        assert ps._TP.device_communicator._is_dcp is False
        assert ps._DCP.device_communicator._is_dcp is True
        assert ps._PCP is ps._PP is ps._DP
        assert [name for name, _ in created] == ["tp", "dcp", "pcp"]

        ps.destroy_model_parallel()
        # DCP must be destroyed BEFORE TP (borrowed-workspace teardown order).
        assert destroyed.index("dcp") < destroyed.index("tp")
        assert destroyed.count("tp") == 1
        assert destroyed.count("pcp") == 1
    finally:
        restore()


def test_parallel_state_tp1_all_singletons_alias_tp(
    monkeypatch: pytest.MonkeyPatch,
):
    ps, created, destroyed, restore = _run_init_mp(
        monkeypatch, world_size=1, tp_size=1, dcp_size=1, pcp_size=1, pp_size=1, dp_size=1
    )
    try:
        assert ps._DCP is ps._TP
        assert ps._PCP is ps._TP
        assert ps._PP is ps._TP
        assert ps._DP is ps._TP
        assert ps._EP is ps._TP
        assert [name for name, _ in created] == ["tp"]

        ps.destroy_model_parallel()
        assert destroyed == ["tp"]
    finally:
        restore()


def test_parallel_state_elastic_ep_keeps_stateless_dp(
    monkeypatch: pytest.MonkeyPatch,
):
    ps, created, destroyed, restore = _run_init_mp(
        monkeypatch, world_size=8, tp_size=8, dcp_size=8, enable_elastic_ep=True
    )
    try:
        assert ps._DCP is ps._TP
        assert ps._PCP is ps._PP
        assert ps._DP is not ps._PCP
        assert ps._DP.name == "stateless:dp"
        ps.destroy_model_parallel()
        assert destroyed.count("tp") == 1
        assert destroyed.count("stateless:dp") == 1
    finally:
        restore()


def test_in_the_same_node_as_uses_cached_node_ranks_fast_path(
    monkeypatch: pytest.MonkeyPatch,
):
    from vllm.distributed import parallel_state as ps

    class _FakePG(torch.distributed.ProcessGroup):
        pass

    pg = object.__new__(_FakePG)
    monkeypatch.setattr(
        torch.distributed, "get_backend", lambda _pg: torch.distributed.Backend.GLOO
    )
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 1)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 4)
    monkeypatch.setattr(
        torch.distributed, "get_process_group_ranks", lambda _pg: [0, 1, 4, 5]
    )
    # Any attempt to fall back to SHM or Gloo collectives must fail the test.
    monkeypatch.setattr(
        ps.shared_memory,
        "SharedMemory",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("SHM must not run")),
    )
    monkeypatch.setattr(
        torch.distributed,
        "barrier",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("barrier must not run")),
    )

    saved = ps._NODE_RANKS
    try:
        ps._NODE_RANKS = [[0, 1, 2, 3], [4, 5, 6, 7]]
        assert ps.in_the_same_node_as(pg, source_rank=0) == [True, True, False, False]
        assert ps.in_the_same_node_as(pg, source_rank=2) == [False, False, True, True]
    finally:
        ps._NODE_RANKS = saved


# ---------------------------------------------------------------------------
# 2. KV cache sizing warmup skip under VLLM_FAST_TUNE_WARMUP=1
# ---------------------------------------------------------------------------


def test_run_kv_cache_sizing_warmup_skipped_when_fast_tune_enabled(
    monkeypatch: pytest.MonkeyPatch,
):
    from vllm.v1.worker.gpu import warmup as warmup_mod

    mixed_mock = MagicMock()
    context_mock = MagicMock()
    monkeypatch.setattr(warmup_mod, "run_mixed_prefill_decode_warmup", mixed_mock)
    monkeypatch.setattr(warmup_mod, "run_context_prefill_warmup", context_mock)

    fake_runner = SimpleNamespace(
        is_encoder_decoder=False,
        model_config=SimpleNamespace(max_logprobs=0, use_mla=True),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=2048),
        max_model_len=4096,
        max_num_reqs=16,
    )

    monkeypatch.setenv("VLLM_FAST_TUNE_WARMUP", "1")
    warmup_mod.run_kv_cache_sizing_warmup(fake_runner, lambda x: None, lambda x: None)
    mixed_mock.assert_not_called()
    context_mock.assert_not_called()


# ---------------------------------------------------------------------------
# 3. Weight-snapshot skeleton restore fast-paths
# ---------------------------------------------------------------------------


def _desc(t: torch.Tensor) -> tuple:
    return (t.shape, t.stride(), t.dtype, t.device)


def test_trtllm_fp4_prepare_static_weights_snapshot_fast_path():
    from vllm.model_executor.layers.quantization.utils.flashinfer_fp4_moe import (
        interleave_linear_and_gate,
        prepare_static_weights_for_trtllm_fp4_moe,
        reorder_w13_to_w31_for_flashinfer_cutedsl,
        reorder_w1w3_to_w3w1,
    )
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    E, I, H = 4, 128, 256
    w13 = torch.arange(E * 2 * I * (H // 2), dtype=torch.uint8).reshape(
        E, 2 * I, H // 2
    )
    w13_orig = w13.clone()
    w13_s = torch.empty((E, 2 * I, H // 16), dtype=torch.float8_e4m3fn)
    w2 = torch.empty((E, H, I // 2), dtype=torch.uint8)
    w2_s = torch.empty((E, H, I // 16), dtype=torch.float8_e4m3fn)

    assert not is_restoring_weight_snapshot()
    with weight_snapshot_restore_context():
        assert is_restoring_weight_snapshot()

        r_w13, r_s = reorder_w1w3_to_w3w1(w13, w13_s)
        assert r_w13 is w13 and r_s is w13_s
        # In-place swap must be skipped so dummy memory is not touched.
        assert torch.equal(r_w13, w13_orig)

        il = interleave_linear_and_gate(w13, group_size=64, dim=1)
        assert _desc(il) == _desc(w13)

        c_w13, c_s = reorder_w13_to_w31_for_flashinfer_cutedsl(
            MoEActivation.SILU, w13, w13_s
        )
        assert _desc(c_w13) == _desc(w13)
        assert _desc(c_s) == _desc(w13_s)

        # Must succeed even without flashinfer installed.
        g1_w, g1_s, g2_w, g2_s = prepare_static_weights_for_trtllm_fp4_moe(
            w13,
            w2,
            w13_s,
            w2_s,
            hidden_size=H,
            intermediate_size=I,
            num_experts=E,
            is_gated_activation=True,
        )
        assert g1_w.shape == (E, 2 * I, H // 2) and g1_w.dtype == torch.uint8
        assert g1_s.shape == (E, 2 * I, H // 16) and g1_s.dtype == torch.float8_e4m3fn
        assert g2_w.shape == (E, H, I // 2) and g2_w.dtype == torch.uint8
        assert g2_s.shape == (E, H, I // 16) and g2_s.dtype == torch.float8_e4m3fn
        assert g1_w.is_contiguous() and g1_s.is_contiguous()
        assert g2_w.is_contiguous() and g2_s.is_contiguous()
        # Zero-copy storage reuse avoids empty_cache() in callers.
        assert g1_w.data_ptr() == w13.data_ptr()
        assert g2_w.data_ptr() == w2.data_ptr()
    assert not is_restoring_weight_snapshot()


def test_swizzle_helpers_snapshot_fast_path_matches_layout():
    from vllm.model_executor.layers.fused_moe.experts.cutlass_moe import (
        swizzle_mxfp4_scales,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        swizzle_mxfp8_scale,
    )
    from vllm.model_executor.layers.quantization.utils.nvfp4_utils import (
        swizzle_blockscale,
    )

    # swizzle_mxfp8_scale: aligned and unaligned shapes match exact layout.
    for M, K in ((256, 512), (100, 160)):
        sf = torch.zeros((M, K // 32), dtype=torch.uint8)
        ref = swizzle_mxfp8_scale(sf, M=M, K=K)
        with weight_snapshot_restore_context():
            fast = swizzle_mxfp8_scale(sf, M=M, K=K)
        assert _desc(fast) == _desc(ref)

    # swizzle_mxfp4_scales: aligned and unaligned shapes match exact layout.
    for N, K in ((256, 512), (100, 160)):
        sc = torch.zeros((N, K // 32), dtype=torch.uint8)
        ref = swizzle_mxfp4_scales(sc, N=N, K=K)
        with weight_snapshot_restore_context():
            fast = swizzle_mxfp4_scales(sc, N=N, K=K)
        assert _desc(fast) == _desc(ref)

    # swizzle_blockscale: 2D and 3D (aligned and unaligned).
    for shape, expected in (
        ((128, 8), (128, 8)),
        ((70, 6), (128, 8)),
        ((4, 128, 8), (4, 128, 8)),
        ((4, 70, 6), (4, 128, 8)),
    ):
        sc = torch.empty(shape, dtype=torch.float8_e4m3fn)
        with weight_snapshot_restore_context():
            fast = swizzle_blockscale(sc)
        assert fast.shape == expected
        assert fast.dtype == torch.float8_e4m3fn
        assert fast.is_contiguous()


def test_mxfp4_oracle_snapshot_fast_path_trtllm_and_cutlass():
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        _swizzle_cutlass_mxfp4_scales,
        convert_weight_to_mxfp4_moe_kernel_format,
    )

    E, I, H = 4, 128, 256
    w13 = torch.empty((E, 2 * I, H // 2), dtype=torch.uint8)
    w2 = torch.empty((E, H, I // 2), dtype=torch.uint8)
    w13_s = torch.empty((E, 2 * I, H // 32), dtype=torch.uint8)
    w2_s = torch.empty((E, H, I // 32), dtype=torch.uint8)
    b13 = torch.empty((E, 2 * I), dtype=torch.bfloat16)
    b2 = torch.empty((E, H), dtype=torch.bfloat16)

    with weight_snapshot_restore_context():
        # CUTLASS scale swizzle fast-path (no per-expert loop).
        sw = _swizzle_cutlass_mxfp4_scales(w13_s)
        assert _desc(sw) == _desc(w13_s)
        assert sw.data_ptr() == w13_s.data_ptr()

        # TRTLLM MXFP4 fast-path: works without flashinfer, exact layout.
        out = convert_weight_to_mxfp4_moe_kernel_format(
            mxfp4_backend=Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8,
            layer=SimpleNamespace(),
            w13_weight=w13,
            w2_weight=w2,
            w13_weight_scale=w13_s,
            w2_weight_scale=w2_s,
            w13_bias=b13,
            w2_bias=b2,
        )
        o_w13, o_w2, o_s13, o_s2, o_b13, o_b2 = out
        assert o_w13.shape == (E, 2 * I, H // 2) and o_w13.dtype == torch.uint8
        assert o_w2.shape == (E, H, I // 2) and o_w2.dtype == torch.uint8
        assert o_s13.shape == (E, 2 * I, H // 32) and o_s13.dtype == torch.float8_e4m3fn
        assert o_s2.shape == (E, H, I // 32) and o_s2.dtype == torch.float8_e4m3fn
        assert o_b13 is not None and o_b13.shape == (E, 2 * I) and o_b13.dtype == torch.float32
        assert o_b2 is not None and o_b2.shape == (E, H) and o_b2.dtype == torch.float32
        assert o_w13.data_ptr() == w13.data_ptr()
        assert o_w2.data_ptr() == w2.data_ptr()

        # FLASHINFER CUTLASS MXFP4_MXFP8 fast-path.
        out_c = convert_weight_to_mxfp4_moe_kernel_format(
            mxfp4_backend=Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_MXFP8,
            layer=SimpleNamespace(),
            w13_weight=w13,
            w2_weight=w2,
            w13_weight_scale=w13_s,
            w2_weight_scale=w2_s,
            w13_bias=b13,
            w2_bias=b2,
        )
        c_w13, c_w2, c_s13, c_s2, c_b13, c_b2 = out_c
        assert _desc(c_w13) == _desc(w13)
        assert c_w2 is w2
        assert _desc(c_s13) == _desc(w13_s)
        assert _desc(c_s2) == _desc(w2_s)
        assert c_b13 is not None and c_b13.dtype == torch.bfloat16
        assert c_b2 is not None and c_b2.dtype == torch.bfloat16


# ---------------------------------------------------------------------------
# 4. CuTe DSL AOT cache preservation guard
# ---------------------------------------------------------------------------


def test_modified_files_do_not_invalidate_cute_aot_cache():
    from vllm.utils.cute_dsl_aot_cache import _is_vllm_cute_relpath

    modified_vllm_relpaths = (
        "tokenizers/registry.py",
        "v1/structured_output/__init__.py",
        "distributed/parallel_state.py",
        "v1/worker/gpu/warmup.py",
        "model_executor/utils.py",
        "model_executor/model_loader/weight_snapshot.py",
        "model_executor/layers/quantization/utils/flashinfer_fp4_moe.py",
        "model_executor/layers/quantization/utils/nvfp4_utils.py",
        "model_executor/layers/quantization/utils/mxfp8_utils.py",
        "model_executor/layers/fused_moe/experts/cutlass_moe.py",
        "model_executor/layers/fused_moe/oracle/mxfp4.py",
        "model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe/compressed_tensors_moe_w4a4_mxfp4.py",
        "model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe/compressed_tensors_moe_w4a4_nvfp4.py",
        "model_executor/layers/quantization/modelopt.py",
    )
    invalidated = [p for p in modified_vllm_relpaths if _is_vllm_cute_relpath(p)]
    assert not invalidated, f"Modified files would bust CuTe AOT cache: {invalidated}"
