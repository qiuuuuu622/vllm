# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A token-parallel DeepSeek-V4.1 MoE layer hands the rows its DMA-ring gather
brought as MXFP8 to the experts as they are, when the routed experts and the
shared expert take them; otherwise it gathers BF16 rows."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
    kMxfp8Dynamic,
)

ROWS, HIDDEN, TOP_K = 6, 64, 2


class _Runner(SimpleNamespace):
    def __call__(self, hidden_states, router_logits, input_ids):
        self.calls.append(("finalized", hidden_states))
        return hidden_states


def _moe(model, takes_mxfp8_rows: bool, defers: bool):
    """A DeepseekV4MoE with stub parts, recording where the rows go."""
    calls: list[tuple[str, object]] = []

    @contextmanager
    def given(weights, ids):
        calls.append(("given", (weights, ids)))
        yield

    def select_experts(hidden_states, **kwargs):
        rows = hidden_states.shape[0]
        return torch.ones(rows, TOP_K), torch.zeros(rows, TOP_K, dtype=torch.int32)

    moe = object.__new__(model.DeepseekV4MoE)
    torch.nn.Module.__init__(moe)
    moe.experts = _Runner(
        calls=calls, router=SimpleNamespace(top_k=TOP_K, select_experts=select_experts)
    )
    moe.gate_outside_runner = True
    moe.takes_mxfp8_rows = takes_mxfp8_rows
    moe.routing_front = SimpleNamespace(takes_given=lambda runner: True, given=given)
    moe.gate = lambda x: (torch.zeros(x.shape[0], 4), None)
    moe.defers_finalize = lambda num_tokens: defers
    moe.forward = lambda x, ids, meta=None: calls.append(("bf16", x))
    moe.forward_unfinalized = lambda x, ids, router_logits=None: calls.append(
        ("open", x)
    )
    return moe, calls


@pytest.fixture
def ring(monkeypatch):
    from vllm.models.deepseek_v41.nvidia import model

    unpacked = (
        torch.zeros(ROWS, HIDDEN, dtype=torch.float8_e4m3fn),
        torch.zeros(ROWS, HIDDEN // 32, dtype=torch.uint8),
        torch.ones(ROWS, TOP_K),
        torch.zeros(ROWS, TOP_K, dtype=torch.int32),
    )
    monkeypatch.setattr(model, "gathers_on_ring", lambda x, top_k: True)
    monkeypatch.setattr(model, "sp_all_gather", lambda t: t.repeat(2, 1))
    monkeypatch.setattr(model, "pack_rows", lambda x, weights, ids: x)
    monkeypatch.setattr(model, "unpack_rows", lambda packed, hidden, k: unpacked)
    monkeypatch.setattr(model.envs, "VLLM_MOE_SKIP_PADDING", False)
    return model, unpacked


@pytest.mark.parametrize("defers", [False, True])
def test_ring_rows_reach_the_experts_as_mxfp8(ring, defers):
    model, (codes, scales, weights, ids) = ring
    moe, calls = _moe(model, takes_mxfp8_rows=True, defers=defers)
    x = torch.randn(ROWS // 2, HIDDEN, dtype=torch.bfloat16)
    model.DeepseekV4MoE.forward_token_parallel(moe, x, ROWS, None)

    (given, (kind, rows)) = calls
    assert given == ("given", (weights, ids))
    assert kind == ("open" if defers else "finalized")
    assert isinstance(rows, QuantizedActivation)
    assert rows.quant_key == kMxfp8Dynamic
    assert rows.data is codes and rows.scale is scales
    assert rows.orig_dtype == torch.bfloat16 and rows.orig_shape == (ROWS, HIDDEN)


def test_layer_without_mxfp8_rows_gathers_bf16(ring):
    model, _ = ring
    moe, calls = _moe(model, takes_mxfp8_rows=False, defers=False)
    x = torch.randn(ROWS // 2, HIDDEN, dtype=torch.bfloat16)
    model.DeepseekV4MoE.forward_token_parallel(moe, x, ROWS, None)
    ((kind, rows),) = calls
    assert kind == "bf16" and rows.dtype == torch.bfloat16 and rows.shape[0] == ROWS


@pytest.mark.parametrize(
    ("key", "b12x", "takes"),
    [
        (kMxfp8Dynamic, True, True),
        (kMxfp8Dynamic, False, False),
        (kFp8Dynamic128Sym, True, False),
        (None, True, False),
    ],
)
def test_take_mxfp8_rows(key, b12x, takes):
    """The rows go to the experts as they are only if the routed experts take
    `kMxfp8Dynamic` input and the shared gate_up is a b12x MXFP8 linear, which
    is then marked for the warm-up of that input."""
    from vllm.model_executor.kernels.linear.mxfp8.b12x import B12xMxfp8LinearKernel
    from vllm.models.deepseek_v41.nvidia import model

    kernel = object.__new__(B12xMxfp8LinearKernel) if b12x else object()
    gate_up = SimpleNamespace(quant_method=SimpleNamespace(kernel=kernel))
    moe = SimpleNamespace(
        experts=SimpleNamespace(routed_input_quant_key=key),
        shared_experts=SimpleNamespace(gate_up_proj=gate_up),
        token_parallel_row_codec="nvfp4",
    )
    model.DeepseekV4MoE.take_mxfp8_rows(moe)
    assert moe.takes_routed_mxfp8_rows is (key == kMxfp8Dynamic)
    assert moe.takes_mxfp8_rows is takes
    assert getattr(gate_up, "prequantized_input", False) is takes


def test_decoupled_routed_mxfp8_rows_m_le_24_and_safety_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Routed MXFP8 rows unlock for M <= 24 while shared experts stay on BF16,
    and passing prequant_hidden_states with shared_experts_input=None never
    leaks compact-scale routed QuantizedActivation into shared_experts_input."""
    from vllm.models.deepseek_v41.nvidia import model

    moe = object.__new__(model.DeepseekV4MoE)
    torch.nn.Module.__init__(moe)
    moe.takes_routed_mxfp8_rows = True
    moe.takes_mxfp8_rows = True
    moe.gate_outside_runner = False
    moe.gate = SimpleNamespace(tid2eid=None, bias_vl=None)
    moe.shared_experts = object()

    recorded_calls: list[dict[str, object]] = []

    class _RecordingExperts:
        do_naive_dispatch_combine = False
        routed_input_transform = None
        moe_config = SimpleNamespace(pcp_size=1)

        def __call__(self, **kwargs):
            recorded_calls.append(kwargs)
            hs = kwargs["hidden_states"]
            shape = hs.orig_shape if isinstance(hs, QuantizedActivation) else hs.shape
            return torch.zeros(shape, dtype=torch.bfloat16)

        def _forward_impl(
            self, hidden_states, router_logits, shared_experts_input, input_ids
        ):
            recorded_calls.append(
                {
                    "hidden_states": hidden_states,
                    "router_logits": router_logits,
                    "shared_experts_input": shared_experts_input,
                }
            )
            return (
                torch.zeros((1, 1)),
                model.UnfinalizedMoEOutput(
                    gemm2_permuted=torch.zeros((1, 1)),
                    expert_weights=torch.zeros((1, 1)),
                    expanded_idx_to_permuted_idx=torch.zeros((1, 1), dtype=torch.int32),
                ),
            )

    moe.experts = _RecordingExperts()  # type: ignore[assignment]

    x_small = torch.randn((16, 128), dtype=torch.bfloat16)
    x_edge = torch.randn((24, 128), dtype=torch.bfloat16)
    x_large = torch.randn((32, 128), dtype=torch.bfloat16)

    # M <= 24: routed MXFP8 allowed, shared MXFP8 gated off (stays on BF16 GEMV).
    assert moe.can_take_prequantized_routed_mxfp8_rows(x_small) is True
    assert moe.can_take_prequantized_mxfp8_rows(x_small) is False
    assert moe.can_take_prequantized_routed_mxfp8_rows(x_edge) is True
    assert moe.can_take_prequantized_mxfp8_rows(x_edge) is False
    # M > 24: both routed and shared MXFP8 allowed.
    assert moe.can_take_prequantized_routed_mxfp8_rows(x_large) is True
    assert moe.can_take_prequantized_mxfp8_rows(x_large) is True

    # Non-b12x shared expert: routed still allowed, shared stays BF16 even for M > 24.
    moe.takes_mxfp8_rows = False
    assert moe.can_take_prequantized_routed_mxfp8_rows(x_large) is True
    assert moe.can_take_prequantized_mxfp8_rows(x_large) is False
    moe.takes_mxfp8_rows = True

    routed_q = QuantizedActivation(
        torch.zeros((16, 128), dtype=torch.float8_e4m3fn),
        torch.zeros((16, 4), dtype=torch.uint8),
        torch.bfloat16,
        x_small.shape,
        kMxfp8Dynamic,
    )

    # Safety guard: forward_prequantized(..., shared_experts_input=None) passes BF16 x.
    moe.forward_prequantized(
        x_small, prequant_hidden_states=routed_q, shared_experts_input=None
    )
    assert recorded_calls[-1]["hidden_states"] is routed_q
    assert recorded_calls[-1]["shared_experts_input"] is x_small

    # Safety guard: _forward_fused_moe(..., shared_experts_input=None) passes BF16 x.
    moe._forward_fused_moe(
        x_small, prequant_hidden_states=routed_q, shared_experts_input=None
    )
    assert recorded_calls[-1]["hidden_states"] is routed_q
    assert recorded_calls[-1]["shared_experts_input"] is x_small

    # Safety guard: forward_unfinalized(..., shared_experts_input=None) passes BF16 x.
    moe.forward_unfinalized(
        x_small, None, prequant_hidden_states=routed_q, shared_experts_input=None
    )
    assert recorded_calls[-1]["hidden_states"] is routed_q
    assert recorded_calls[-1]["shared_experts_input"] is x_small

    # Exercise the real DeepseekV4DecoderLayer.forward FFN mHC -> MoE dispatch:
    # - M=16 (<= 24): PostCollapse runs mxfp8_mode=2, routed gets compact MXFP8,
    #   shared gets BF16 x (keeps SM12X_DECODE_GEMV).
    # - M=32 (> 24, b12x shared): PostCollapse runs mxfp8_mode=2, routed gets
    #   compact MXFP8, shared gets swizzled QuantizedActivation.
    # - M=32 (> 24, non-b12x shared): PostCollapse runs mxfp8_mode=2, routed
    #   gets compact MXFP8, shared gets BF16 x.
    import sys
    import types

    fake_mhc_kernels = types.ModuleType(
        "vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.mhc.kernels"
    )
    fake_mhc_kernels.FUSED_MIN_ROWS_SINGLE_CHUNK = 1024  # type: ignore[attr-defined]
    fake_mhc_kernels._prefill_mhc_prenorm_mode = lambda: "off"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, fake_mhc_kernels.__name__, fake_mhc_kernels)
    monkeypatch.setattr(model.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        model.current_platform,
        "is_device_capability_family",
        lambda fam: fam == 120,
    )
    monkeypatch.setattr(model, "dbo_enabled", lambda: False)
    monkeypatch.setattr(model, "has_pending_chunk_combine", lambda: False)
    monkeypatch.setenv("VLLM_DSV41_MHC_FUSE_MXFP8", "1")
    monkeypatch.setenv("VLLM_DSV41_TP_MHC_FFN_MXFP8", "0")
    monkeypatch.setenv("VLLM_DSV41_MHC_ASYNC_POST_FIRST", "0")
    monkeypatch.setenv("VLLM_DSV41_OVERLAP_QKV_COMBINE", "0")
    monkeypatch.setenv("VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE", "0")
    monkeypatch.setenv("VLLM_DSV41_MHC_POST_V2_PREFETCH", "0")

    for m_rows, takes_shared, expect_shared_quant in (
        (16, True, False),
        (32, True, True),
        (32, False, False),
    ):
        moe.takes_routed_mxfp8_rows = True
        moe.takes_mxfp8_rows = takes_shared

        layer = object.__new__(model.DeepseekV4DecoderLayer)
        torch.nn.Module.__init__(layer)
        layer.weight_prefetch = None
        layer.mhc_stream = None
        layer.mhc_overlap_max_tokens = 0
        layer.ampere_mhc = True
        layer._mhc_fuse_attn_mxfp8 = False
        layer.use_sequence_parallel = False
        layer.token_parallel_step = False
        layer.token_parallel = False
        layer.fuse_mhc_all_reduce = False
        layer.reduce_attn_in_boundary = False
        layer.engram = None
        layer.hc_attn_fn = None
        layer.hc_attn_scale = None
        layer.hc_attn_base = None
        layer.hc_attn_boundary_weight = None
        layer.hc_ffn_fn = None
        layer.hc_ffn_scale = None
        layer.hc_ffn_base = None
        layer.hc_ffn_boundary_weight = None
        layer.rms_norm_eps = 1e-6
        layer.hc_eps = 1e-6
        layer.hc_post_alpha = 1.0
        layer.hc_sinkhorn_iters = 1
        layer.attn_norm = SimpleNamespace(weight=None, variance_epsilon=1e-6)
        layer.ffn_norm = SimpleNamespace(weight=None, variance_epsilon=1e-6)
        layer.attn = lambda positions, hidden_states, residual, **kw: hidden_states  # type: ignore[assignment]
        layer._ffn_uses_expert_pipeline = lambda: False  # type: ignore[method-assign]

        prequant_calls: list[dict[str, object]] = []

        def _record_prequant(
            x,
            ids,
            meta,
            *,
            prequant_hidden_states,
            shared_experts_input,
            _calls=prequant_calls,
        ):
            del ids, meta
            _calls.append(
                {
                    "x": x,
                    "routed": prequant_hidden_states,
                    "shared": shared_experts_input,
                }
            )
            return x

        ffn_stub = SimpleNamespace(
            use_native_mega_moe=False,
            shared_experts=object(),
            defers_finalize=lambda _n: False,
            can_take_prequantized_routed_mxfp8_rows=moe.can_take_prequantized_routed_mxfp8_rows,
            can_take_prequantized_mxfp8_rows=moe.can_take_prequantized_mxfp8_rows,
            forward_prequantized=_record_prequant,
        )
        layer.ffn = ffn_stub  # type: ignore[assignment]

        seen_modes: list[int] = []
        created_scales: list[tuple[torch.Tensor, torch.Tensor]] = []

        def _fake_mhc_post_pre(
            x_in,
            residual,
            post_mix,
            res_mix,
            *args,
            mxfp8_mode=0,
            mxfp8_out=None,
            _modes=seen_modes,
            _scales=created_scales,
            **kwargs,
        ):
            del args, kwargs
            _modes.append(mxfp8_mode)
            if mxfp8_mode == 2 and mxfp8_out is not None:
                codes = torch.zeros(x_in.shape, dtype=torch.float8_e4m3fn)
                compact = torch.zeros(
                    (x_in.shape[0], x_in.shape[1] // 32), dtype=torch.uint8
                )
                swiz = torch.zeros((512,), dtype=torch.uint8)
                _scales.append((compact, swiz))
                mxfp8_out.append((codes, compact, swiz))
            return residual, post_mix, res_mix, x_in, torch.zeros((1,)), None

        monkeypatch.setattr(model, "mhc_shifted_post_pre", _fake_mhc_post_pre)

        positions = torch.arange(m_rows, dtype=torch.long)
        x_cur = torch.randn((m_rows, 128), dtype=torch.bfloat16)
        res_cur = torch.zeros((m_rows, 4, 128), dtype=torch.bfloat16)
        dummy = torch.zeros((1,))
        layer.forward(
            x=x_cur,
            positions=positions,
            input_ids=None,
            pre_mix=dummy,
            post_mix=dummy,
            res_mix=dummy,
            residual=res_cur,
        )
        # Second mhc_shifted_post_pre call is the FFN boundary -> mxfp8_mode=2.
        assert seen_modes == [0, 2]
        assert len(prequant_calls) == 1
        compact_s, swiz_s = created_scales[0]
        routed_seen = prequant_calls[0]["routed"]
        shared_seen = prequant_calls[0]["shared"]
        assert isinstance(routed_seen, QuantizedActivation)
        assert routed_seen.scale is compact_s
        if expect_shared_quant:
            assert isinstance(shared_seen, QuantizedActivation)
            assert shared_seen.scale is swiz_s
        else:
            assert shared_seen is x_cur


def test_gathers_on_ring_keeps_mxfp8_packing_across_calibrated_nccl_notch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`gathers_on_ring` stays True when packed MXFP8 hits an interior NCCL
    curve notch while the ~2x larger BF16 payload would still hit the DMA ring,
    without packing small sub-floor batches."""
    from vllm.distributed.device_communicators.pcie_dma_ring import PcieDmaRing
    from vllm.distributed.device_communicators.pcie_ipc_envelope import StrategyCurve
    from vllm.distributed.device_communicators.pcie_transport import (
        PcieCollectiveRouter,
        TransportContext,
    )
    from vllm.models.deepseek_v41.nvidia.ops import mxfp8_row_gather

    ws, hidden, top_k = 8, 5120, 6
    ring = PcieDmaRing.__new__(PcieDmaRing)
    ring.disabled = False
    ring.world_size = ws
    ring.device = torch.device("cpu")
    ring.sharded_min_bytes = 2 << 20
    ring.all_reduce_min_bytes = 0
    ring.max_numel = (256 << 20) // 2
    ring.alignment = ws * 128
    # Reproduces the real Pro 6000 curve: 7.5-9.4 MiB dip + 37.5 MiB outlier.
    ring.curves = {
        "all_gather": StrategyCurve.from_items(
            [
                (2_621_440, "dma_ring"),
                (7_864_320, "nccl"),
                (9_830_400, "nccl"),
                (15_728_640, "dma_ring"),
                (31_457_280, "dma_ring"),
                (39_321_600, "nccl"),
                (61_603_840, "dma_ring"),
            ]
        )
    }
    router = PcieCollectiveRouter(ws, ring)
    tp_group = SimpleNamespace(
        world_size=ws, device_communicator=SimpleNamespace(pcie=router)
    )
    monkeypatch.setattr(mxfp8_row_gather, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(
        TransportContext, "current", classmethod(lambda cls: cls.SM_FREE)
    )

    # Small batch (M=16, shard=2): below sharded floor -> keep BF16.
    assert not mxfp8_row_gather.gathers_on_ring(
        torch.empty((2, hidden), dtype=torch.bfloat16), top_k
    )
    # Sub-floor packed batch (M=320, shard=40 -> packed 1.63 MiB < 2 MiB): keep BF16.
    assert not mxfp8_row_gather.gathers_on_ring(
        torch.empty((40, hidden), dtype=torch.bfloat16), top_k
    )
    # Packed lands in 7.5-9.4 MiB NCCL dip (M=1600 -> 8.13 MiB), BF16 is 15.6 MiB DMA.
    assert mxfp8_row_gather.gathers_on_ring(
        torch.empty((200, hidden), dtype=torch.bfloat16), top_k
    )
    # Packed lands on 39.3 MB outlier (M=7696 -> 39.1 MiB), BF16 is 75.2 MiB DMA.
    assert mxfp8_row_gather.gathers_on_ring(
        torch.empty((962, hidden), dtype=torch.bfloat16), top_k
    )
    # When DMA loses everywhere, keep BF16 (do not force MXFP8).
    ring.curves["all_gather"] = StrategyCurve.from_items(
        [(2_621_440, "nccl"), (61_603_840, "nccl")]
    )
    assert not mxfp8_row_gather.gathers_on_ring(
        torch.empty((962, hidden), dtype=torch.bfloat16), top_k
    )
