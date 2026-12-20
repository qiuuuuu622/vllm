# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Wave 12 unit tests:
1. B300 fp8_ds_mla DCP>1 #63 one-round merge + TopkExchange opt-in gating
   (`VLLM_KIMI_K3_B300_DCP8_TOPK_EXCHANGE`).
2. SM120/CUDA MLA DCP coalesced query gather (`VLLM_SM120_DCP_COALESCED_QGATHER`).
3. SM120/CUDA MLA DCP ag_rs v_first W_UV contraction (`VLLM_SM120_DCP_V_FIRST_AGRS`).
"""

from __future__ import annotations

import functools
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import vllm.envs as envs
from vllm.v1.attention.ops import dcp
from vllm.v1.attention.ops.dcp_comm_calibration import calibrate_dcp_combine_policy


def _install_fake_cutlass(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow importing `cutedsl/dsa/prepared.py` on CPU-only hosts without cutlass."""
    if "cutlass" in sys.modules:
        return
    fake_cutlass = types.ModuleType("cutlass")
    fake_cute = types.ModuleType("cutlass.cute")
    fake_runtime = types.ModuleType("cutlass.cute.runtime")
    fake_nvgpu = types.ModuleType("cutlass.cute.nvgpu")
    fake_pipeline = types.ModuleType("cutlass.pipeline")
    fake_utils = types.ModuleType("cutlass.utils")
    fake_bh = types.ModuleType("cutlass.utils.blackwell_helpers")

    fake_cute.jit = lambda fn=None, **_kw: fn if fn is not None else (lambda f: f)
    fake_cute.kernel = fake_cute.jit
    fake_cute.Tensor = object
    fake_cute.runtime = fake_runtime
    fake_runtime.make_fake_stream = lambda: None
    fake_nvgpu.cpasync = SimpleNamespace()
    fake_nvgpu.tcgen05 = SimpleNamespace()
    fake_cutlass.cute = fake_cute
    fake_cutlass.pipeline = fake_pipeline
    fake_cutlass.utils = fake_utils
    fake_utils.blackwell_helpers = fake_bh
    for name in (
        "BFloat16",
        "Boolean",
        "Constexpr",
        "Float16",
        "Float32",
        "Float8E4M3FN",
        "Int32",
        "Int64",
        "Uint8",
        "Uint16",
        "Uint32",
        "Uint64",
    ):
        setattr(fake_cutlass, name, object)

    for mod_name, mod in (
        ("cutlass", fake_cutlass),
        ("cutlass.cute", fake_cute),
        ("cutlass.cute.runtime", fake_runtime),
        ("cutlass.cute.nvgpu", fake_nvgpu),
        ("cutlass.pipeline", fake_pipeline),
        ("cutlass.utils", fake_utils),
        ("cutlass.utils.blackwell_helpers", fake_bh),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)


def _load_prepared_dsa_module(monkeypatch: pytest.MonkeyPatch):
    """Import `prepared.py` with stubbed CuTe submodules for CPU unit tests."""
    _install_fake_cutlass(monkeypatch)
    base = "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl"
    stubs: dict[str, dict[str, object]] = {
        f"{base}.common.host": {
            "fake": lambda *a, **k: None,
            "layout": lambda t: (tuple(t.shape), tuple(t.stride()), t.dtype),
            "stream": lambda d: None,
            "to_cute": lambda t, *_a: t,
        },
        f"{base}.mla.dcp": {"PROJECTED": "proj"},
        f"{base}.mla.prepared": {"pad_requests": lambda r, bt, sl: (bt, sl, None)},
        f"{base}.mla.query": {"resolve_mla_query_wide_tokens": lambda: 64},
        f"{base}.mla.query_wide": {"fi_heads": lambda h: h},
        f"{base}.mla.value": {
            "MlaGate": object,
            "MlaValue": object,
            "value_bmm": lambda h, b: False,
        },
        f"{base}.dsa.attn_ds_96h": {
            "DS_HEADS": 96,
            "compile_ds_mla_96h": lambda *a, **k: None,
            "run_ds_mla_96h": lambda *a, **k: None,
        },
        f"{base}.dsa.attn_fi": {
            "FlashInferCore": object,
            "dsa_on_flashinfer": lambda attn: False,
            "fi_kernels": lambda dt: (),
            "kernel_for": lambda *a: "trtllm",
        },
        f"{base}.dsa.attn_sparse": {
            "compile_sparse": lambda *a, **k: None,
            "run_sparse": lambda *a, **k: (None, None),
            "sparse_for": lambda *a: False,
        },
        f"{base}.dsa.dcp_stage": {
            "PreparedWuvFp8": object,
            "compact_fp8_scratch": lambda *a, **k: None,
            "compact_latent_rows": lambda *a, **k: None,
            "compile_dcp_value": lambda *a, **k: None,
            "local_slots": lambda *a, **k: (None, None),
            "projected_rows": lambda *a, **k: None,
            "publish_args": lambda *a, **k: (),
            "resolve_dsa_wuv_mode": lambda: ("bmm", "cublas"),
            "run_value": lambda *a, **k: None,
        },
        f"{base}.dsa.index": {
            "DIM": 128,
            "fp4_query_views": lambda q, r: (q[:r], q[:r]),
            "is_fp4_cache": lambda c: False,
        },
        f"{base}.dsa.indexer": {
            "PAGE": 64,
            "FusedIndexer": MagicMock(),
            "reserve": MagicMock(),
            "static_unsupported": lambda *a: None,
            "supports": lambda *a: None,
        },
        f"{base}.dsa.overlap": {
            "FRONT": ("front",),
            "LATE": ("late",),
            "MODES": ("serial", "fork", "front", "wait"),
            "NORM": ("fork",),
            "QUERY_OVERLAP_UNFUSED": "wait",
            "overlap_for": lambda *a, **k: "wait",
            "query_after_front": lambda *a: False,
            "side_stream": lambda *a: None,
        },
        f"{base}.dsa.query_stage": {
            "QUERY_HEADS": 64,
            "QueryStage": MagicMock(),
            "compile_front": lambda *a, **k: None,
            "compile_index": lambda *a, **k: None,
            "compile_norm": lambda *a, **k: None,
            "compile_query": lambda *a, **k: None,
            "compile_wait": lambda *a, **k: None,
            "gate_columns": lambda h: (0, h * 128),
            "runs_split": lambda *a: False,
        },
        f"{base}.dsa.topk_exchange": {
            "reserve": MagicMock(),
        },
    }
    for mod_name, attrs in stubs.items():
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            for k, v in attrs.items():
                setattr(m, k, v)
            monkeypatch.setitem(sys.modules, mod_name, m)

    import importlib

    return importlib.import_module(f"{base}.dsa.prepared")


def _make_fake_dsa_attention(
    *,
    kv_cache_dtype: str = "fp8_ds_mla",
    dcp_local_topk: int = 384,
    fp8_supports_topk_length: bool = True,
    use_pcp: bool = False,
    use_hisparse: bool = False,
    interleave: int = 1,
    quant_block_size: int = 128,
    use_fp4_cache: bool = False,
):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseImpl
    from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup

    impl = FlashMLASparseImpl.__new__(FlashMLASparseImpl)
    impl.num_heads = 12
    impl.kv_cache_dtype = kv_cache_dtype
    impl.fp8_supports_topk_length = fp8_supports_topk_length
    impl.index_group = (
        HiSparseMLAIndexGroup.__new__(HiSparseMLAIndexGroup)
        if use_hisparse
        else SimpleNamespace(num_layers=1)
    )
    impl.softmax_scale = 1.0

    indexer = SimpleNamespace(
        k_cache=SimpleNamespace(
            prefix="layers.0.idx",
            kv_cache=torch.zeros((8, 64, 132), dtype=torch.uint8),
        ),
        wq_index=SimpleNamespace(quant_method=UnquantizedLinearMethod()),
        topk_indices_buffer=torch.zeros((16, 2048), dtype=torch.int32),
        max_model_len=1_048_576,
        max_total_seq_len=1_048_576,
        topk_tokens=2048,
        dcp_local_topk=dcp_local_topk,
        dcp_rank=0,
        dcp_world_size=8,
        cp_kv_cache_interleave_size=interleave,
        use_fp4_cache=use_fp4_cache,
        quant_block_size=quant_block_size,
        index_head_dim=128,
        scale_fmt="ue8m0",
        topk_backend="auto",
        logits_dtype=torch.bfloat16,
    )
    layer = SimpleNamespace(
        impl=impl,
        kv_cache_dtype=kv_cache_dtype,
        use_pcp=use_pcp,
        W_UK_T=torch.zeros((12, 128, 512), dtype=torch.bfloat16),
        W_UV=torch.zeros((12, 512, 128), dtype=torch.bfloat16),
    )
    return SimpleNamespace(
        mla_attn=SimpleNamespace(mla_attn=layer),
        dsa_indexer=indexer,
    )


def _make_fake_dcp_box(world: int = 8, cap: int = 480, q_heads: int = 128):
    return SimpleNamespace(
        size=world,
        rank=0,
        cap=cap,
        q_heads=q_heads,
        group=object(),
        q=torch.zeros((2, cap, q_heads, 576), dtype=torch.bfloat16),
        mailbox=lambda _b: SimpleNamespace(format="bf16"),
        value_weights=lambda _w: None,
    )


# ---------------------------------------------------------------------------
# Target 1: B300 fp8_ds_mla DCP>1 #63 TopkExchange
# ---------------------------------------------------------------------------


def test_b300_fp8_ds_mla_dcp8_topk_exchange_default_off_and_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepared = _load_prepared_dsa_module(monkeypatch)
    monkeypatch.setattr(prepared, "dsa_on_flashinfer", lambda _a: False)
    monkeypatch.setattr(
        prepared,
        "QueryStage",
        lambda *a, **k: SimpleNamespace(
            weights=(torch.zeros(1),) * 5,
            index_projection=SimpleNamespace(weight=torch.zeros(1)),
            q_fp8=torch.zeros((16, 32, 128), dtype=torch.uint8),
            head_w=torch.zeros((16, 32), dtype=torch.bfloat16),
        ),
    )
    monkeypatch.setattr(prepared, "static_unsupported", lambda *a: None, raising=False)
    monkeypatch.setattr(prepared, "fused_indexer_static_unsupported", lambda *a: None)
    monkeypatch.setattr(prepared, "fused_indexer_unsupported", lambda *a: None)
    monkeypatch.setattr(prepared, "compile_core", lambda *a, **k: (None, None, None))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _d: SimpleNamespace(multi_processor_count=160),
    )

    ex_calls: list[tuple] = []
    res_calls: list[tuple] = []
    fused_calls: list[dict] = []
    monkeypatch.setattr(
        prepared,
        "reserve_exchange",
        lambda *a: (ex_calls.append(a), SimpleNamespace(world=8, rank=0))[1],
    )
    monkeypatch.setattr(
        prepared,
        "reserve_fused_indexer",
        lambda *a, **k: res_calls.append((a, k)),
    )
    monkeypatch.setattr(
        prepared,
        "FusedIndexer",
        lambda *a, **k: (
            fused_calls.append({"args": a, "kwargs": k}),
            SimpleNamespace(exchange_kernels={(16, 1): object()}),
        )[1],
    )

    # 1. Default off: stock DCP path (no #63 merge, no TopkExchange, no FusedIndexer).
    monkeypatch.setenv("VLLM_KIMI_K3_B300_DCP8_TOPK_EXCHANGE", "0")
    assert envs.VLLM_KIMI_K3_B300_DCP8_TOPK_EXCHANGE is False
    attn_off = _make_fake_dsa_attention()
    dsa_off = prepared.PreparedDsa(
        attn_off,
        {16: 4096},
        (None, None),
        dcp=_make_fake_dcp_box(),
    )
    assert dsa_off.fp8_ds_mla_dcp_merge is False
    assert dsa_off.indexer_stage.local_topk == 0
    assert dsa_off.exchange is None
    assert not ex_calls
    assert not res_calls

    # 2. Opt-in enabled: reserves TopkExchange + FusedIndexer before KV profiling
    # and constructs stage.fused with page=1152 in prepare_cache.
    monkeypatch.setenv("VLLM_KIMI_K3_B300_DCP8_TOPK_EXCHANGE", "1")
    assert envs.VLLM_KIMI_K3_B300_DCP8_TOPK_EXCHANGE is True
    attn_on = _make_fake_dsa_attention()
    dsa_on = prepared.PreparedDsa(
        attn_on,
        {16: 4096},
        (None, None),
        dcp=_make_fake_dcp_box(),
    )
    assert dsa_on.fp8_ds_mla_dcp_merge is True
    assert dsa_on.indexer_stage.local_topk == 384
    assert dsa_on.exchange is not None
    assert len(ex_calls) == 1
    assert len(res_calls) == 1

    kv_1152 = torch.zeros((4, 1152, 656), dtype=torch.uint8)
    monkeypatch.setattr(dsa_on, "compile_overlap", lambda *_a, **_k: (None, None, None))
    dsa_on.prepare_cache(kv_1152)
    assert dsa_on.fp8_ds_mla_dcp_merge is True
    assert dsa_on.indexer_stage.fused is not None
    assert len(fused_calls) == 1
    assert fused_calls[0]["kwargs"]["local_topk"] == 384
    assert fused_calls[0]["kwargs"]["packed"] is True
    assert fused_calls[0]["kwargs"]["page"] == 1152
    assert fused_calls[0]["kwargs"]["exchange"] is dsa_on.exchange


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"fp8_supports_topk_length": False},
        {"use_pcp": True},
        {"use_hisparse": True},
        {"interleave": 64},
        {"dcp_local_topk": 0},
        {"quant_block_size": 32},
        {"kv_cache_dtype": "bfloat16"},
    ],
)
def test_b300_fp8_ds_mla_dcp8_topk_exchange_guards_fail_closed(
    monkeypatch: pytest.MonkeyPatch, bad_kwargs: dict
) -> None:
    prepared = _load_prepared_dsa_module(monkeypatch)
    monkeypatch.setenv("VLLM_KIMI_K3_B300_DCP8_TOPK_EXCHANGE", "1")
    monkeypatch.setattr(prepared, "dsa_on_flashinfer", lambda _a: False)
    monkeypatch.setattr(prepared, "QueryStage", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(prepared, "fused_indexer_static_unsupported", lambda *a: None)
    monkeypatch.setattr(
        prepared,
        "reserve_exchange",
        lambda *a: pytest.fail("reserve_exchange must not run when guard fails"),
    )
    monkeypatch.setattr(
        prepared,
        "reserve_fused_indexer",
        lambda *a, **k: pytest.fail(
            "reserve_fused_indexer must not run when guard fails"
        ),
    )

    import vllm.config as vllm_cfg

    monkeypatch.setattr(
        vllm_cfg,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(
            parallel_config=SimpleNamespace(decode_context_parallel_size=8),
            cache_config=SimpleNamespace(
                block_size=1152,
                user_specified_block_size=True,
                effective_attention_block_size=1152,
                num_gpu_blocks=None,
                num_gpu_blocks_override=None,
            ),
        ),
    )

    attn = _make_fake_dsa_attention(**bad_kwargs)
    dsa = prepared.PreparedDsa(attn, {16: 4096}, (None, None), dcp=_make_fake_dcp_box())
    assert dsa.fp8_ds_mla_dcp_merge is False
    assert dsa.indexer_stage.local_topk == 0
    assert dsa.exchange is None


def test_b300_fp8_ds_mla_dcp_core_routes_merge_rows_and_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepared = _load_prepared_dsa_module(monkeypatch)
    monkeypatch.setenv("VLLM_KIMI_K3_B300_DCP8_TOPK_EXCHANGE", "1")
    monkeypatch.setattr(prepared, "dsa_on_flashinfer", lambda _a: False)
    monkeypatch.setattr(
        prepared,
        "QueryStage",
        lambda *a, **k: SimpleNamespace(
            q_fp8=torch.zeros((16, 32, 128), dtype=torch.uint8),
            head_w=torch.zeros((16, 32), dtype=torch.bfloat16),
            weights=(torch.zeros(1),) * 5,
            index_projection=SimpleNamespace(weight=torch.zeros(1)),
        ),
    )
    monkeypatch.setattr(prepared, "fused_indexer_static_unsupported", lambda *a: None)
    monkeypatch.setattr(prepared, "reserve_exchange", lambda *a: SimpleNamespace())
    monkeypatch.setattr(prepared, "reserve_fused_indexer", lambda *a, **k: None)

    attn = _make_fake_dsa_attention()
    dsa = prepared.PreparedDsa(
        attn, {16: 4096}, (None, None), queries=(1, 2), dcp=_make_fake_dcp_box()
    )

    events: list[tuple] = []
    fake_slots = torch.full((16, 2048), -1, dtype=torch.int32)
    fake_valid = torch.full((16,), 256, dtype=torch.int32)
    fallback_slots = torch.full((16, 2048), -1, dtype=torch.int32)
    fallback_valid = torch.full((16,), 128, dtype=torch.int32)

    monkeypatch.setattr(
        prepared,
        "resolve_fp8_kv_pages",
        lambda cache, bs: (cache, 64 if bs == 64 else bs + 64),
    )
    monkeypatch.setattr(
        prepared,
        "flashmla_dcp_core",
        lambda impl, q, pages, slots, valid, out, table, lens: (
            events.append(("flashmla", slots.data_ptr(), int(valid[0]))),
            (out, torch.zeros((q.shape[0], q.shape[1])), valid),
        )[1],
    )
    monkeypatch.setattr(
        prepared,
        "local_slots",
        lambda md, topk, dcp_sz, rank, inter, stride: (
            events.append(("local_slots", stride)),
            (fallback_slots, fallback_valid),
        )[1],
    )
    monkeypatch.setattr(
        dsa,
        "indexer_core",
        lambda proj, b: (
            events.append(("indexer_core", b)),
            torch.zeros((b, 2048), dtype=torch.int32),
        )[1],
    )

    # Case A: merge_rows succeeds for BS=64 (stride_rows=64, NOT None) & BS=1152.
    for bs, expected_stride in ((64, 64), (1152, 1216)):
        events.clear()
        monkeypatch.setattr(
            dsa.indexer_stage,
            "merge_rows",
            lambda q_fp8, hw, md, stride, b, q=1: (
                events.append(("merge_rows", stride, b, q)),
                (fake_slots, fake_valid),
            )[1],
        )
        md = SimpleNamespace(block_size=bs)
        dsa.dcp_core(
            torch.zeros((2, bs, 656), dtype=torch.uint8),
            None,
            md,
            16,
            projected=torch.zeros((16, 4096)),
            join=lambda: events.append(("join",)),
            q=2,
        )
        assert events == [
            ("merge_rows", expected_stride, 16, 2),
            ("join",),
            ("flashmla", fake_slots.data_ptr(), 256),
        ]

    # Case B: merge_rows returns None (e.g. mixed prefill+decode) -> stock fallback.
    events.clear()
    monkeypatch.setattr(dsa.indexer_stage, "merge_rows", lambda *a, **k: None)
    dsa.dcp_core(
        torch.zeros((2, 1152, 656), dtype=torch.uint8),
        None,
        SimpleNamespace(block_size=1152),
        16,
        projected=torch.zeros((16, 4096)),
        join=lambda: events.append(("join",)),
        q=1,
    )
    assert events == [
        ("indexer_core", 16),
        ("local_slots", 1216),
        ("join",),
        ("flashmla", fallback_slots.data_ptr(), 128),
    ]

    # Case C: unsupported KV cache layout disables merge in prepare_cache.
    monkeypatch.setattr(prepared, "compile_core", lambda *a, **k: (None, None, None))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _d: SimpleNamespace(multi_processor_count=160),
    )
    bad_kv = torch.zeros((4, 100, 656), dtype=torch.uint8)  # 100 % 64 != 0
    monkeypatch.setattr(dsa, "compile_overlap", lambda *_a, **_k: (None, None, None))
    dsa.prepare_cache(bad_kv)
    assert dsa.fp8_ds_mla_dcp_merge is False
    assert dsa.indexer_stage.fused is None


# ---------------------------------------------------------------------------
# Target 2A: SM120/CUDA coalesced DCP query gather
# ---------------------------------------------------------------------------


def test_cuda_coalesced_query_gather_gating_and_equivalence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mgr = dcp.MLADCPManager.__new__(dcp.MLADCPManager)
    mgr.padded_num_heads = None

    dispatched: dict[str, tuple] = {}

    class _FakeGroup:
        world_size = 8

        def all_gather_into(
            self, output: torch.Tensor, input_: torch.Tensor
        ) -> torch.Tensor:
            dispatched["all_gather_into"] = (tuple(output.shape), tuple(input_.shape))
            t = input_.shape[0]
            for r in range(self.world_size):
                output[r * t : (r + 1) * t].copy_(input_ + r)
            return output

        def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
            dispatched["all_gather"] = (tuple(input_.shape), dim)
            return torch.cat([input_ + r for r in range(self.world_size)], dim=dim)

    mgr.group = _FakeGroup()  # type: ignore[assignment]
    monkeypatch.setattr(dcp.current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(dcp.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(dcp.torch.cuda, "is_current_stream_capturing", lambda: False)

    fake_cuda_q = SimpleNamespace(
        is_cuda=True, ndim=3, shape=(4, 12, 576), is_contiguous=lambda: True
    )
    # Default off -> False
    monkeypatch.setenv("VLLM_SM120_DCP_COALESCED_QGATHER", "0")
    assert mgr._can_use_cuda_coalesced_query_gather(fake_cuda_q) is False  # type: ignore[arg-type]

    # Enabled -> True on contiguous CUDA; False on capture/empty/non-contig.
    monkeypatch.setenv("VLLM_SM120_DCP_COALESCED_QGATHER", "1")
    assert mgr._can_use_cuda_coalesced_query_gather(fake_cuda_q) is True  # type: ignore[arg-type]
    assert (
        mgr._can_use_cuda_coalesced_query_gather(
            SimpleNamespace(
                is_cuda=True, ndim=3, shape=(0, 12, 576), is_contiguous=lambda: True
            )  # type: ignore[arg-type]
        )
        is False
    )
    assert (
        mgr._can_use_cuda_coalesced_query_gather(
            SimpleNamespace(
                is_cuda=True, ndim=3, shape=(4, 12, 576), is_contiguous=lambda: False
            )  # type: ignore[arg-type]
        )
        is False
    )
    monkeypatch.setattr(dcp.torch.cuda, "is_current_stream_capturing", lambda: True)
    assert mgr._can_use_cuda_coalesced_query_gather(fake_cuda_q) is False  # type: ignore[arg-type]
    monkeypatch.setattr(dcp.torch.cuda, "is_current_stream_capturing", lambda: False)

    # End-to-end `_gather_query` equivalence on CPU stubbing CUDA predicate.
    q = torch.arange(3 * 4 * 8, dtype=torch.bfloat16).view(3, 4, 8)
    monkeypatch.setattr(mgr, "_can_use_cuda_coalesced_query_gather", lambda _q: True)
    monkeypatch.setattr(
        dcp,
        "_transpose_dcp_gathered_query",
        lambda raw: raw.movedim(0, 1).reshape(
            raw.shape[1], raw.shape[0] * raw.shape[2], raw.shape[3]
        ),
    )
    out = mgr._gather_query(q)
    assert dispatched == {"all_gather_into": ((24, 4, 8), (3, 4, 8))}
    expected = torch.cat([q + r for r in range(8)], dim=1)
    assert torch.equal(out, expected)


# ---------------------------------------------------------------------------
# Target 2B: SM120/CUDA ag_rs v_first W_UV contraction
# ---------------------------------------------------------------------------


def _make_agrs_manager(
    monkeypatch: pytest.MonkeyPatch,
    *,
    world_size: int = 8,
    num_heads: int = 12,
    head_dim_l: int = 512,
    v_head_dim: int | None = 128,
    use_pcp: bool = False,
    enable_jit_warmup: bool = False,
):
    group = MagicMock(
        world_size=world_size, rank_in_group=0, ranks=list(range(world_size))
    )
    monkeypatch.setattr(dcp, "get_dcp_group", lambda: group)
    monkeypatch.setattr(dcp, "get_direct_dcp_a2a_workspace", lambda *a, **k: None)
    monkeypatch.setattr(dcp, "get_direct_dcp_q_gather_workspace", lambda *a, **k: None)
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            num_ubatches=1,
            dcp_comm_backend="ag_rs",
            decode_context_parallel_size=world_size,
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=4096,
            max_num_seqs=64,
        ),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=0),
        kernel_config=SimpleNamespace(enable_jit_warmup=enable_jit_warmup),
        num_speculative_tokens=0,
        speculative_config=None,
    )
    return dcp.MLADCPManager(
        vllm_config=cfg,  # type: ignore[arg-type]
        device=torch.device("cpu"),
        num_heads=num_heads,
        query_head_dim=head_dim_l + 64,
        output_head_dim=head_dim_l,
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        padded_num_heads=None,
        is_lse_base_on_e=True,
        use_pcp=use_pcp,
        v_head_dim=v_head_dim,
    )


def test_agrs_v_first_manager_wiring_widths_warmup_and_calibration(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    warmup_dims: list[int] = []
    monkeypatch.setattr(
        dcp._CORRECT_ATTN_CP_OUT_KERNEL,
        "register_warmup",
        lambda _cfg, **kw: warmup_dims.append(kw["head_dim"]),
    )

    # Default off -> unchanged stock ag_rs
    monkeypatch.setenv("VLLM_SM120_DCP_V_FIRST_AGRS", "0")
    mgr_off = _make_agrs_manager(monkeypatch, enable_jit_warmup=True)
    assert mgr_off.v_up_proj_combine is None
    assert mgr_off.dcp_reduce_scatter_widths == ((12 * 512, torch.bfloat16),)
    assert warmup_dims == [512]

    # Enabled -> wires cp_lse_ag_out_rs_v_up_proj, adds V RS width & warmup,
    # and skips A2A calibration.
    warmup_dims.clear()
    monkeypatch.setenv("VLLM_SM120_DCP_V_FIRST_AGRS", "1")
    mgr_on = _make_agrs_manager(monkeypatch, enable_jit_warmup=True)
    assert isinstance(mgr_on.v_up_proj_combine, functools.partial)
    assert mgr_on.v_up_proj_combine.func is dcp.cp_lse_ag_out_rs_v_up_proj
    assert mgr_on.dcp_reduce_scatter_widths == (
        (12 * 512, torch.bfloat16),
        (12 * 128, torch.bfloat16),
    )
    assert warmup_dims == [512, 128]
    assert mgr_on.query_token_wire_bytes(64) < mgr_off.query_token_wire_bytes(64)

    # Calibration must NOT attempt A2A probes on an ag_rs manager.
    cal_policy = calibrate_dcp_combine_policy(
        mgr_on,
        capture_sizes=[1, 64],
        cache_dir=tmp_path,
        timer=lambda *_a: pytest.fail("A2A calibration must not run for ag_rs"),
    )
    assert not cal_policy.calibrated

    # PCP stays disabled even with env=1.
    mgr_pcp = _make_agrs_manager(monkeypatch, use_pcp=True)
    assert mgr_pcp.v_up_proj_combine is None


@pytest.mark.parametrize("is_base_e", [True, False])
@pytest.mark.parametrize("num_tokens,expected_dim", [(2, 512), (32, 128)])
def test_cp_lse_ag_out_rs_v_up_proj_exact_multi_rank_math_and_empty_nan_safety(
    monkeypatch: pytest.MonkeyPatch,
    is_base_e: bool,
    num_tokens: int,
    expected_dim: int,
) -> None:
    """Simulate all W=4 DCP ranks on CPU with real LSE scaling, empty shards,
    and poisoned NaN/Inf outputs on empty shards; verify both `v_first` (dim-0
    RS of V=128) and `latent_first` (dim-1 RS of L=512) match unsharded math."""
    world = 4
    h_local = 3
    h_total = world * h_local
    dim_l, dim_v = 512, 128

    torch.manual_seed(1234)
    # Per-rank partial outputs [W, B, H, L] and LSEs [W, B, H].
    partials = torch.randn(world, num_tokens, h_total, dim_l, dtype=torch.float32) * 0.5
    lses_all = torch.randn(world, num_tokens, h_total, dtype=torch.float32) * 2.0
    w_uv = torch.randn(h_total, dim_l, dim_v, dtype=torch.float32) * 0.05

    # Empty shard masking: rank 1 has seq_len=0 on seq 0; all ranks empty on last token.
    seq_lens_per_rank = [
        torch.tensor([16, 0], dtype=torch.int32)
        if r == 0
        else torch.tensor([0, 0], dtype=torch.int32)
        if r == 1
        else torch.tensor([24, 0], dtype=torch.int32)
        for r in range(world)
    ]
    qsl = torch.tensor([0, max(1, num_tokens - 1), num_tokens], dtype=torch.int32)
    # Poison empty-shard outputs with NaN/Inf to verify zero NaN leakage!
    partials[1, : max(1, num_tokens - 1)] = float("nan")
    partials[:, num_tokens - 1 :] = float("inf")

    # CPU stand-in for Triton `correct_attn_out` matching dcp.py:267-310.
    def _cpu_correct_attn_out(out, lses, cp_rank, ctx, is_lse_base_on_e=True):
        lse_clean = torch.where(
            torch.isnan(lses) | torch.isinf(lses),
            torch.tensor(float("-inf"), dtype=lses.dtype),
            lses,
        )
        lse_max = lse_clean.max(dim=0).values
        lse_max = torch.where(
            lse_max == float("-inf"), torch.zeros_like(lse_max), lse_max
        )
        shifted = lse_clean - lse_max.unsqueeze(0)
        if is_lse_base_on_e:
            global_lse = torch.log(torch.exp(shifted).sum(dim=0)) + lse_max
        else:
            global_lse = torch.log2(torch.pow(2.0, shifted).sum(dim=0)) + lse_max
        diff = lse_clean[cp_rank] - global_lse
        diff = torch.where(
            torch.isnan(diff) | (diff == float("inf")),
            torch.tensor(float("-inf"), dtype=diff.dtype),
            diff,
        )
        factor = torch.exp(diff) if is_lse_base_on_e else torch.pow(2.0, diff)
        scaled = out * factor.unsqueeze(-1)
        scaled = torch.where(
            factor.unsqueeze(-1) == 0.0, torch.zeros_like(scaled), scaled
        )
        out.copy_(scaled)
        return out, global_lse

    monkeypatch.setattr(dcp, "correct_attn_out", _cpu_correct_attn_out)

    # Precompute masked LSEs across all ranks for collective simulation.
    masked_lses = []
    for r in range(world):
        lse_r = lses_all[r].clone()
        dcp.mask_dcp_empty_shards_(lse_r, seq_lens_per_rank[r], qsl)
        masked_lses.append(lse_r)
    gathered_lses = torch.cat(masked_lses, dim=0)  # [W * B, H]

    # Reference: exact LSE combine in latent space then W_UV projection.
    ref_latent = dcp._lse_weighted_combine(
        partials, torch.stack(masked_lses, dim=0), is_lse_base_on_e=is_base_e
    )
    assert isinstance(ref_latent, torch.Tensor)
    ref_full = torch.bmm(ref_latent.transpose(0, 1), w_uv).transpose(0, 1)  # [B, H, V]

    # Collect per-rank reduce_scatter payloads across all ranks, then scatter.
    rs_inputs: list[torch.Tensor] = []
    rs_dims: list[int] = []

    class _Pass1Group:
        def __init__(self, r: int):
            self.world_size = world
            self.rank_in_group = r

        def all_gather(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
            assert dim == 0
            return gathered_lses

        def reduce_scatter(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
            rs_inputs.append(x.clone())
            rs_dims.append(dim)
            # Placeholder of right shape (summed after all ranks run).
            if dim == 0:
                chunk = x.shape[0] // self.world_size
                return x[
                    self.rank_in_group * chunk : (self.rank_in_group + 1) * chunk
                ].clone()
            return x[
                :, self.rank_in_group * h_local : (self.rank_in_group + 1) * h_local
            ].clone()

    for r in range(world):
        out_dummy = torch.empty((num_tokens, h_local * dim_v), dtype=torch.float32)
        dcp.cp_lse_ag_out_rs_v_up_proj(
            partials[r].clone(),
            lses_all[r].clone(),
            w_uv,
            out_dummy,
            cp_group=_Pass1Group(r),  # type: ignore[arg-type]
            is_lse_base_on_e=is_base_e,
            seq_lens=seq_lens_per_rank[r],
            query_start_loc=qsl,
        )

    assert len(rs_inputs) == world
    assert rs_dims == [0] * world
    # Both v_first and latent_first pack into rank-major 2D
    # `[W * B, H_per_rank * expected_dim]` with `dim=0` so PCIe IPC
    # reduce_scatter hits the batch-invariant calibrated width instead of
    # falling back to NCCL on `[H, B, D]`.
    assert all(
        t.shape == (world * num_tokens, h_local * expected_dim) for t in rs_inputs
    )

    summed = torch.stack(rs_inputs, dim=0).sum(dim=0)

    # Pass 2: deliver summed reduce_scatter result to every rank and check.
    class _Pass2Group(_Pass1Group):
        def reduce_scatter(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
            if dim == 0:
                chunk = summed.shape[0] // self.world_size
                return summed[
                    self.rank_in_group * chunk : (self.rank_in_group + 1) * chunk
                ].clone()
            return summed[
                :, self.rank_in_group * h_local : (self.rank_in_group + 1) * h_local
            ].clone()

    for r in range(world):
        out_r = torch.full((num_tokens, h_local * dim_v), -99.0, dtype=torch.float32)
        dcp.cp_lse_ag_out_rs_v_up_proj(
            partials[r].clone(),
            lses_all[r].clone(),
            w_uv,
            out_r,
            cp_group=_Pass2Group(r),  # type: ignore[arg-type]
            is_lse_base_on_e=is_base_e,
            seq_lens=seq_lens_per_rank[r],
            query_start_loc=qsl,
        )
        assert not torch.isnan(out_r).any(), f"NaN leaked on rank {r}"
        assert not torch.isinf(out_r).any(), f"Inf leaked on rank {r}"
        # Last token was empty on all ranks -> exact 0.
        assert torch.equal(
            out_r[num_tokens - 1], torch.zeros_like(out_r[num_tokens - 1])
        )
        expected_r = ref_full[:, r * h_local : (r + 1) * h_local, :].reshape(
            num_tokens, h_local * dim_v
        )
        torch.testing.assert_close(out_r, expected_r, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("num_tokens", [1, 5])
@pytest.mark.parametrize("return_lse", [False, True])
def test_cp_lse_ag_out_rs_packs_2d_dim0_width_and_matches_reference(
    monkeypatch: pytest.MonkeyPatch,
    num_tokens: int,
    return_lse: bool,
) -> None:
    """`cp_lse_ag_out_rs` packs `[B, W * H_per_rank, D]` to `[W * B, H_per_rank * D]`
    with `dim=0` so PCIe IPC matches `MLADCPManager.dcp_reduce_scatter_widths`
    (e.g. `12 * 512 = 6144` on Kimi-K3) and stays numerically exact."""
    from vllm.v1.attention.ops import dcp

    torch.manual_seed(17)
    world, h_local, dim_l = 8, 12, 512
    h_total = world * h_local
    partials = torch.randn((world, num_tokens, h_total, dim_l), dtype=torch.float32)
    lses_all = torch.randn((world, num_tokens, h_total), dtype=torch.float32)

    def _cpu_correct_attn_out(out, lses, rank, _ctx, is_lse_base_on_e=True):
        global_lse = torch.logsumexp(lses, dim=0)
        scale = torch.exp(lses[rank] - global_lse).unsqueeze(-1)
        out.mul_(scale)
        return out, global_lse

    monkeypatch.setattr(dcp, "correct_attn_out", _cpu_correct_attn_out)

    gathered_lses = torch.cat([lses_all[r] for r in range(world)], dim=0)
    ref_out = dcp._lse_weighted_combine(partials, lses_all, is_lse_base_on_e=True)
    ref_lse = torch.logsumexp(lses_all, dim=0)
    assert isinstance(ref_out, torch.Tensor)

    rs_payloads: list[torch.Tensor] = []
    rs_dims: list[int] = []

    class _Pass1Group:
        def __init__(self, r: int) -> None:
            self.world_size = world
            self.rank_in_group = r

        def all_gather(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
            assert dim == 0
            return gathered_lses

        def reduce_scatter(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
            rs_payloads.append(x.clone())
            rs_dims.append(dim)
            chunk = x.shape[0] // self.world_size
            return x[
                self.rank_in_group * chunk : (self.rank_in_group + 1) * chunk
            ].clone()

    for r in range(world):
        dcp.cp_lse_ag_out_rs(
            partials[r].clone(),
            lses_all[r].clone(),
            cp_group=_Pass1Group(r),  # type: ignore[arg-type]
            return_lse=return_lse,
        )

    assert rs_dims == [0] * world
    assert all(t.shape == (world * num_tokens, h_local * dim_l) for t in rs_payloads)
    assert all(t.shape[1] == 6144 and t.is_contiguous() for t in rs_payloads)

    summed = torch.stack(rs_payloads, dim=0).sum(dim=0)

    class _Pass2Group(_Pass1Group):
        def reduce_scatter(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
            assert dim == 0
            chunk = summed.shape[0] // self.world_size
            return summed[
                self.rank_in_group * chunk : (self.rank_in_group + 1) * chunk
            ].clone()

    for r in range(world):
        res = dcp.cp_lse_ag_out_rs(
            partials[r].clone(),
            lses_all[r].clone(),
            cp_group=_Pass2Group(r),  # type: ignore[arg-type]
            return_lse=return_lse,
        )
        if return_lse:
            out_r, lse_r = res
            torch.testing.assert_close(
                lse_r, ref_lse[:, r * h_local : (r + 1) * h_local]
            )
        else:
            out_r = res
        assert out_r.shape == (num_tokens, h_local, dim_l)
        torch.testing.assert_close(
            out_r,
            ref_out[:, r * h_local : (r + 1) * h_local, :],
            atol=1e-4,
            rtol=1e-4,
        )


def test_kimi_k3_dsa_indexer_declares_dcp_all_gather_widths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """KimiK3DSAIndexer must declare DCP merge all-gather widths so PCIe IPC
    all-gather calibrates and routes TopK gathers instead of falling back to NCCL."""
    from vllm.distributed.device_communicators import (
        flashinfer_pcie_ipc_all_reduce as pcie_ipc,
    )
    from vllm.models.kimi_k3.nvidia import dsa as kimi_dsa

    class _DummyLinear(torch.nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.quant_method = None
            self.bias = None

    class _DummyNorm(torch.nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

    class _DummyCache(torch.nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

    monkeypatch.setattr(kimi_dsa, "ReplicatedLinear", _DummyLinear)
    monkeypatch.setattr(kimi_dsa, "MergedColumnParallelLinear", _DummyLinear)
    monkeypatch.setattr(kimi_dsa, "KimiK3DSAIndexerKNorm", _DummyNorm)
    monkeypatch.setattr(kimi_dsa, "RMSNorm", _DummyNorm)
    monkeypatch.setattr(kimi_dsa, "KimiK3IndexerCache", _DummyCache)
    monkeypatch.setattr(kimi_dsa, "kimi_k3_indexer_uses_fp4", lambda _cfg: False)
    monkeypatch.setattr(
        kimi_dsa.v32_indexer, "get_max_prefill_buffer_size", lambda _cfg: 1024
    )
    monkeypatch.setattr(
        kimi_dsa, "_resolve_kimi_k3_indexer_logits_dtype", lambda _cfg: torch.bfloat16
    )
    monkeypatch.setattr(kimi_dsa, "init_dcp_topk_merge", lambda _cfg, _k: 0)
    monkeypatch.setattr(
        kimi_dsa, "get_dcp_group", lambda: SimpleNamespace(rank_in_group=0)
    )

    def _make_indexer(dcp_size: int) -> kimi_dsa.KimiK3DSAIndexer:
        cfg = SimpleNamespace(
            model_config=SimpleNamespace(max_model_len=8192),
            parallel_config=SimpleNamespace(
                prefill_context_parallel_size=1,
                decode_context_parallel_size=dcp_size,
                cp_kv_cache_interleave_size=1,
            ),
            kernel_config=SimpleNamespace(sparse_indexer_topk_backend="flashinfer_sm120"),
        )
        return kimi_dsa.KimiK3DSAIndexer(
            vllm_config=cfg,  # type: ignore[arg-type]
            hidden_size=7168,
            index_q_input_size=1536,
            index_head_dim=128,
            index_num_heads=64,
            index_topk=2048,
            rms_norm_eps=1e-6,
            index_rope_dim=0,
            index_k_norm_type="layernorm",
            prefix="layers.0.self_attn.dsa_indexer",
        )

    idx_no_dcp = _make_indexer(1)
    assert not hasattr(idx_no_dcp, "dcp_all_gather_widths")
    assert pcie_ipc.all_gather_widths([idx_no_dcp], torch.bfloat16, include_dcp=True) == set()

    idx_dcp = _make_indexer(8)
    assert idx_dcp.dcp_all_gather_widths == (
        (4096, torch.float32),
        (2048, torch.int32),
    )
    widths_decode = pcie_ipc.all_gather_widths(
        [idx_dcp], torch.bfloat16, include_dcp=True, include_dcp_prefill=False
    )
    assert widths_decode == {8192, 4096}
    widths_all = pcie_ipc.all_gather_widths(
        [idx_dcp], torch.bfloat16, include_dcp=True, include_dcp_prefill=True
    )
    assert {8192, 4096, 2048}.issubset(widths_all)

    # Specialized packed top-N merge (dcp_local_topk > 0) also declares its packed width.
    from vllm.models.kimi_k3.nvidia.ops.dcp_topk_merge import packed_row_words

    monkeypatch.setattr(kimi_dsa, "init_dcp_topk_merge", lambda _cfg, _k: 256)
    idx_packed = _make_indexer(8)
    packed_words = packed_row_words(256)
    assert (packed_words, torch.int32) in idx_packed.dcp_all_gather_widths
    widths_packed = pcie_ipc.all_gather_widths(
        [idx_packed], torch.bfloat16, include_dcp=True, include_dcp_prefill=False
    )
    assert packed_words * 2 in widths_packed
