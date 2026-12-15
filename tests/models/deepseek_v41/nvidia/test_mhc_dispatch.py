# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which DeepSeek-V4.1 mHC boundaries take the SM80 CuTe DSL kernels: up to
`AMPERE_MHC_MAX_TOKENS` on SM80, `SM12X_MHC_MAX_TOKENS` on SM12x, those of up
to `SM90_MHC_MAX_TOKENS` rows on SM90, none elsewhere; which deployments fuse
the TP all-reduce into the boundaries, and up to how many rows on SM90; which
SM80 deployments reduce at the boundaries with the two-shot kernel, and up to
how many rows, with the MoE's top-k reduction where the MoE leaves it open;
which layers leave it open, and which open outputs the SM12x fused all-reduce
takes."""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.deepseek_v41.nvidia.ops import mhc
from vllm.models.deepseek_v41.nvidia.specialized_decode import ampere


@pytest.fixture
def capability(monkeypatch):
    def set_capability(value: int, cuda: bool = True) -> None:
        monkeypatch.setattr(ampere, "is_ampere", lambda: cuda and value == 80)
        monkeypatch.setattr(
            mhc,
            "current_platform",
            SimpleNamespace(
                is_cuda=lambda: cuda,
                is_device_capability=lambda c: c == value,
                is_device_capability_family=lambda f: f == value // 10 * 10,
            ),
        )
        mhc.ampere_mhc_max_tokens.cache_clear()

    yield set_capability
    mhc.ampere_mhc_max_tokens.cache_clear()


@pytest.mark.parametrize(
    ("value", "cuda", "expected"),
    [
        (80, True, mhc.AMPERE_MHC_MAX_TOKENS),
        (90, True, mhc.SM90_MHC_MAX_TOKENS),
        (120, True, mhc.SM12X_MHC_MAX_TOKENS),
        (100, True, 0),
        # A ROCm GPU can also report capability 9.x.
        (90, False, 0),
    ],
)
def test_ampere_mhc_max_tokens(capability, value, cuda, expected):
    capability(value, cuda)
    assert mhc.ampere_mhc_max_tokens() == expected
    assert mhc.use_ampere_mhc() == (expected > 0)


@pytest.mark.parametrize("value", [80, 90, 120])
def test_boundary_rows(capability, value):
    capability(value)
    norm_weight = torch.ones(4096)

    def takes(rows: int) -> bool:
        return mhc._ampere_mhc(torch.empty(rows, 4, 4096), norm_weight)

    limit = mhc.ampere_mhc_max_tokens()
    if value == 120:
        assert limit == mhc.SM12X_MHC_MAX_TOKENS == 1024
        assert mhc.AMPERE_MHC_MAX_TOKENS <= limit
    assert takes(1) and takes(limit)
    assert not takes(limit + 1)
    assert not mhc._ampere_mhc(torch.empty(1, 4, 4096), None)


@pytest.mark.parametrize("use_ubatching", [False, True])
def test_sm12x_supports_ampere_mhc_overlap(capability, use_ubatching):
    capability(120)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(use_ubatching=use_ubatching),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(hidden_size=5120)),
    )
    assert mhc.supports_ampere_mhc_overlap(config) is (not use_ubatching)


@pytest.mark.parametrize("rows", [64, 128, 256, 384, 512, 768, 1024, 1025])
def test_sm12x_shifted_post_pre_dispatch_across_threshold(
    capability, monkeypatch, rows
):
    """SM12x dispatches `mhc_shifted_post_pre` to CuTe DSL `mhc_post_pre` with
    the side stream up to `SM12X_MHC_MAX_TOKENS` (1024), and falls back to
    TileLang above it."""
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.mhc import (
        ops as ampere_mhc,
    )

    capability(120)
    calls: list[tuple[str, object]] = []
    side = SimpleNamespace()
    monkeypatch.setattr(mhc, "_all_reduce_mhc", None)
    monkeypatch.setattr(mhc, "_ampere_all_reduce", None)
    monkeypatch.setattr(mhc, "can_use_mega_mhc", lambda *a, **k: False)
    monkeypatch.setattr(mhc, "is_deep_gemm_supported", lambda: False)
    monkeypatch.setattr(
        ampere_mhc,
        "mhc_post_pre",
        lambda *a, stream=None, **k: calls.append(("cute", stream)),
    )
    monkeypatch.setattr(
        mhc,
        "mhc_fused_post_pre_delayed_tilelang",
        lambda *a, **k: calls.append(("tilelang", None)),
    )
    # Above `mhc_overlap_max_tokens`, the caller drops `stream` to None.
    stream_arg = side if rows <= mhc.SM12X_MHC_MAX_TOKENS else None
    mhc.mhc_shifted_post_pre(
        torch.zeros(rows, 5120),
        torch.zeros(rows, 4, 5120),
        torch.zeros(rows, 4, 1),
        torch.zeros(rows, 4, 4),
        None,
        None,
        None,
        1e-20,
        1e-6,
        1e-6,
        2.0,
        20,
        pre_mix=torch.zeros(rows, 4),
        norm_weight=torch.ones(5120),
        stream=stream_arg,
        reduce_results=False,
    )
    expected = (
        [("cute", side)] if rows <= mhc.SM12X_MHC_MAX_TOKENS else [("tilelang", None)]
    )
    assert calls == expected


@pytest.mark.parametrize(
    ("cap", "deep_gemm", "rows", "has_norm", "expected"),
    [
        (120, True, 512, True, "cute"),
        (120, True, 768, True, "cute"),
        (120, True, 1024, True, "cute"),
        (120, True, 1025, True, "sm12x_prefill"),
        (120, True, 1438, True, "sm12x_prefill"),
        (120, False, 1438, True, "tilelang"),
        (120, True, 1438, False, "tilelang"),
        (120, True, 256, True, "cute"),
        (90, True, 1438, True, "tilelang"),
        (100, True, 1438, True, "tilelang"),
    ],
)
def test_sm12x_prefill_shifted_post_pre_dispatch(
    capability, monkeypatch, cap, deep_gemm, rows, has_norm, expected
):
    """Above `SM12X_MHC_MAX_TOKENS` on SM12x with DeepGEMM and a norm weight,
    `mhc_shifted_post_pre` routes to `_sm12x_prefill_shifted_post_pre`
    (`PostCollapse` + `tf32_hc_prenorm_gemm` + `StatsFinish`)."""
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.mhc import (
        ops as ampere_mhc,
    )

    capability(cap)
    calls: list[str] = []
    monkeypatch.setattr(mhc, "_all_reduce_mhc", None)
    monkeypatch.setattr(mhc, "_ampere_all_reduce", None)
    monkeypatch.setattr(mhc, "can_use_mega_mhc", lambda *a, **k: False)
    monkeypatch.setattr(mhc, "is_deep_gemm_supported", lambda: deep_gemm)
    monkeypatch.setattr(
        ampere_mhc, "mhc_post_pre", lambda *a, **k: calls.append("cute")
    )
    monkeypatch.setattr(
        mhc,
        "_sm12x_prefill_shifted_post_pre",
        lambda *a, **k: calls.append("sm12x_prefill"),
    )
    monkeypatch.setattr(
        mhc,
        "mhc_fused_post_pre_delayed_tilelang",
        lambda *a, **k: calls.append("tilelang"),
    )
    mhc.mhc_shifted_post_pre(
        torch.zeros(rows, 5120),
        torch.zeros(rows, 4, 5120),
        torch.zeros(rows, 4, 1),
        torch.zeros(rows, 4, 4),
        None,
        None,
        None,
        1e-20,
        1e-6,
        1e-6,
        2.0,
        20,
        pre_mix=torch.zeros(rows, 4),
        norm_weight=torch.ones(5120) if has_norm else None,
        stream=None,
        reduce_results=False,
    )
    assert calls == [expected]


@pytest.mark.parametrize(
    ("value", "tp", "multicast", "expected"),
    [
        # H100 at TP8, with NVLink multicast.
        (90, 8, 1, True),
        (90, 4, 1, False),
        (90, 8, 0, False),
        # GB300 keeps its TP4 overlap path.
        (103, 4, 1, True),
        (103, 8, 1, False),
        # A100 has no NVLink multicast.
        (80, 8, 1, False),
    ],
)
def test_supports_mhc_all_reduce(monkeypatch, value, tp, multicast, expected):
    """Which TP deployments fuse the all-reduce into the mHC boundaries."""
    monkeypatch.setattr(
        mhc,
        "current_platform",
        SimpleNamespace(
            is_device_capability=lambda c: c == value,
            is_device_capability_family=lambda f: f == value // 10 * 10,
        ),
    )
    comm = SimpleNamespace(
        ca_comm=SimpleNamespace(mnnvl_lamport_ag_multicast_ptr=multicast)
    )
    monkeypatch.setattr(
        mhc, "get_tp_group", lambda: SimpleNamespace(device_communicator=comm)
    )
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp, enable_expert_parallel=False
        ),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(hidden_size=5120, hc_mult=4)
        ),
    )
    assert mhc.supports_mhc_all_reduce(config) == expected


@pytest.mark.parametrize(
    ("value", "tp", "custom", "expected"),
    [
        # A100 at TP8, 4 and 2 with vLLM's custom all-reduce.
        (80, 8, "on", True),
        (80, 4, "on", True),
        (80, 2, "on", True),
        (80, 6, "on", False),
        # Without full peer access the custom all-reduce is off or absent.
        (80, 8, "disabled", False),
        (80, 8, "partial", False),
        (80, 8, None, False),
        # H100 fuses the all-reduce into the boundaries instead.
        (90, 8, "on", False),
    ],
)
def test_supports_ampere_all_reduce(monkeypatch, value, tp, custom, expected):
    """Which TP deployments reduce at the SM80 boundaries with their own
    two-shot kernel."""
    monkeypatch.setattr(
        mhc,
        "current_platform",
        SimpleNamespace(is_device_capability=lambda c: c == value),
    )
    ca_comm = None
    if custom is not None:
        ca_comm = SimpleNamespace(
            disabled=custom == "disabled", fully_connected=custom != "partial"
        )
    comm = SimpleNamespace(ca_comm=ca_comm)
    monkeypatch.setattr(
        mhc, "get_tp_group", lambda: SimpleNamespace(device_communicator=comm)
    )
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp, enable_expert_parallel=False
        ),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(hidden_size=5120)),
    )
    assert mhc.supports_ampere_all_reduce(config) == expected


@pytest.mark.parametrize("over", [False, True])
def test_sm80_boundary_all_reduce(capability, monkeypatch, over):
    """SM80 boundaries that take the all-reduce fuse the two-shot kernel with
    the post-mix and collapse for the rows it takes, then compute the next
    coefficients; above them, the TP group's all-reduce and the SM80 mHC
    kernels."""
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.mhc import (
        ops as ampere_mhc,
    )

    capability(80)
    rows = 3
    calls: list[str] = []

    def all_reduce(x):
        calls.append("group")
        return x

    def two_shot(x):
        calls.append("two_shot")
        return x

    def post_collapse(x, streams, *args):
        calls.append("fused")
        return streams, x, x

    def coefficients(*args, **kwargs):
        calls.append("coefficients")
        return (torch.zeros(rows, 4),) * 3

    two_shot.supports = lambda x: not over  # type: ignore[attr-defined]
    two_shot.post_collapse = post_collapse  # type: ignore[attr-defined]
    monkeypatch.setattr(
        mhc, "get_tp_group", lambda: SimpleNamespace(all_reduce=all_reduce)
    )
    monkeypatch.setattr(mhc, "_ampere_all_reduce", two_shot)
    monkeypatch.setattr(mhc, "_all_reduce_mhc", None)
    monkeypatch.setattr(
        ampere_mhc, "mhc_post_pre", lambda *a, **k: calls.append("post_pre")
    )
    monkeypatch.setattr(ampere_mhc, "mhc_coefficients", coefficients)
    mhc.mhc_shifted_post_pre(
        torch.zeros(rows, 4096),
        torch.zeros(rows, 4, 4096),
        torch.zeros(rows, 4, 1),
        torch.zeros(rows, 4, 4),
        None,
        None,
        None,
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        pre_mix=torch.zeros(rows, 4),
        norm_weight=torch.ones(4096),
        stream=SimpleNamespace(),
        reduce_results=True,
    )
    assert calls == (["group", "post_pre"] if over else ["fused", "coefficients"])


def test_sm80_boundary_finalize(capability, monkeypatch):
    """On SM80 a MoE may leave its top-k reduction open up to the two-shot
    kernel's rows; the next boundary's kernel then finalizes it with the
    all-reduce, post-mix and collapse, and the next coefficients follow."""
    from vllm.model_executor.layers.fused_moe.moe_output import (
        MoEOutput,
        UnfinalizedMoEOutput,
    )
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.mhc import (
        ops as ampere_mhc,
    )

    capability(80)
    rows, top_k = 3, 6
    calls: list[str] = []

    def finalize(routes, route_weights, shared, streams, *args):
        calls.append("finalize")
        assert routes.shape == (rows * top_k, 4096)
        assert route_weights.shape == (rows, top_k)
        return streams, shared, shared

    def coefficients(*args, **kwargs):
        calls.append("coefficients")
        return (torch.zeros(rows, 4),) * 3

    two_shot = SimpleNamespace(capacity=128, finalize_post_collapse=finalize)
    monkeypatch.setattr(mhc, "_ampere_all_reduce", two_shot)
    monkeypatch.setattr(mhc, "_all_reduce_mhc", None)
    monkeypatch.setattr(ampere_mhc, "mhc_coefficients", coefficients)
    assert mhc.mhc_all_reduce_max_tokens() == 128
    routed = UnfinalizedMoEOutput(
        gemm2_permuted=torch.zeros(rows * top_k, 4096),
        expert_weights=torch.zeros(rows, top_k),
        expanded_idx_to_permuted_idx=torch.zeros(rows, top_k, dtype=torch.int32),
        route_major=True,
    )
    mhc.mhc_shifted_post_pre(
        MoEOutput(routed=routed, shared_output=torch.zeros(rows, 4096)),
        torch.zeros(rows, 4, 4096),
        torch.zeros(rows, 4, 1),
        torch.zeros(rows, 4, 4),
        None,
        None,
        None,
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        pre_mix=torch.zeros(rows, 4),
        norm_weight=torch.ones(4096),
        stream=SimpleNamespace(),
        reduce_results=True,
    )
    assert calls == ["finalize", "coefficients"]


@pytest.mark.parametrize("over", [False, True])
def test_sm90_fused_all_reduce_rows(capability, monkeypatch, over):
    """SM90 boundaries in FULL graphs fuse the all-reduce up to its one-shot
    rows; larger boundaries of the SM80 kernels all-reduce first."""
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.mhc import (
        ops as ampere_mhc,
    )

    capability(90)
    limit = mhc.mhc_all_reduce_max_tokens()
    assert limit == mhc.SM90_MHC_ALL_REDUCE_MAX_TOKENS < mhc.SM90_MHC_MAX_TOKENS
    rows = limit + 1 if over else limit
    residual = torch.zeros(rows, 4, 4096)
    calls: list[str] = []

    def all_reduce(x):
        calls.append("all_reduce")
        return x

    def post_pre(*args, **kwargs):
        calls.append("post_pre")

    def fused(*args):
        calls.append("fused")
        return residual, residual[:, 0]

    monkeypatch.setattr(
        mhc, "get_tp_group", lambda: SimpleNamespace(all_reduce=all_reduce)
    )
    monkeypatch.setattr(ampere_mhc, "mhc_post_pre", post_pre)
    monkeypatch.setattr(mhc, "_all_reduce_mhc", fused)
    monkeypatch.setattr(
        ampere_mhc, "mhc_coefficients", lambda *a, **k: (torch.zeros(rows, 4),) * 3
    )
    mhc.mhc_shifted_post_pre(
        torch.zeros(rows, 4096),
        residual,
        torch.zeros(rows, 4, 1),
        torch.zeros(rows, 4, 4),
        None,
        None,
        None,
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        pre_mix=torch.zeros(rows, 4),
        norm_weight=torch.ones(4096),
        stream=SimpleNamespace(),
        reduce_results=True,
    )
    assert calls == (["all_reduce", "post_pre"] if over else ["fused"])


@pytest.mark.parametrize(
    ("rows", "ipc", "route_ids", "fused"),
    [
        (mhc.MOE_ALL_REDUCE_MAX_TOKENS, True, True, True),
        (mhc.MOE_ALL_REDUCE_MAX_TOKENS + 1, True, True, False),
        (8, False, True, False),
        (8, True, False, False),
    ],
)
def test_moe_all_reduce_paths(monkeypatch, rows, ipc, route_ids, fused):
    """An open MoE output all-reduces in FlashInfer's fused PCIe IPC kernel up
    to its rows; otherwise its partial is finalized in one kernel and the TP
    group all-reduces it."""
    from vllm.model_executor.layers.fused_moe.moe_output import (
        MoEOutput,
        UnfinalizedMoEOutput,
    )

    top_k, hidden = 6, 64
    calls: list[str] = []
    workspace = SimpleNamespace(all_reduce_moe=lambda *a: calls.append("fused"))
    comm = SimpleNamespace(should_use=lambda x: True, workspace=workspace)
    monkeypatch.setattr(
        mhc,
        "get_tp_group",
        lambda: SimpleNamespace(
            device_communicator=SimpleNamespace(
                fi_pcie_ipc_ar_comm=comm if ipc else None
            ),
            all_reduce=lambda x: calls.append("all_reduce"),
        ),
    )
    monkeypatch.setattr(mhc, "finalize_moe_output", lambda x: calls.append("finalize"))
    routed = UnfinalizedMoEOutput(
        gemm2_permuted=torch.zeros(rows * top_k, hidden),
        expert_weights=torch.zeros(rows, top_k),
        expanded_idx_to_permuted_idx=torch.zeros(rows, top_k, dtype=torch.int32),
        route_major=True,
        route_ids=torch.zeros(rows, top_k, dtype=torch.int32) if route_ids else None,
    )
    mhc.moe_all_reduce(
        MoEOutput(routed=routed, shared_output=torch.zeros(rows, hidden))
    )
    assert calls == (["fused"] if fused else ["finalize", "all_reduce"])


@pytest.mark.parametrize("supports_moe", [None, True, False])
def test_moe_all_reduce_supports_gate(monkeypatch, supports_moe):
    """`moe_all_reduce` honors `workspace.supports_all_reduce_moe(shared)` when
    provided, falling back to `finalize_moe_output` + TP all-reduce when False
    and preserving dispatch when the workspace lacks the method."""
    from vllm.model_executor.layers.fused_moe.moe_output import (
        MoEOutput,
        UnfinalizedMoEOutput,
    )

    rows, top_k, hidden = 64, 6, 64
    calls: list[str] = []
    checked: list[torch.Tensor] = []

    def _supports_all_reduce_moe(t: torch.Tensor) -> bool:
        checked.append(t)
        return bool(supports_moe)

    ws_attrs: dict[str, object] = {"all_reduce_moe": lambda *a: calls.append("fused")}
    if supports_moe is not None:
        ws_attrs["supports_all_reduce_moe"] = _supports_all_reduce_moe
    comm = SimpleNamespace(
        should_use=lambda x: True, workspace=SimpleNamespace(**ws_attrs)
    )
    monkeypatch.setattr(
        mhc,
        "get_tp_group",
        lambda: SimpleNamespace(
            device_communicator=SimpleNamespace(fi_pcie_ipc_ar_comm=comm),
            all_reduce=lambda x: calls.append("all_reduce"),
        ),
    )
    monkeypatch.setattr(mhc, "finalize_moe_output", lambda x: calls.append("finalize"))
    routed = UnfinalizedMoEOutput(
        gemm2_permuted=torch.zeros(rows * top_k, hidden),
        expert_weights=torch.zeros(rows, top_k),
        expanded_idx_to_permuted_idx=torch.zeros(rows, top_k, dtype=torch.int32),
        route_major=True,
        route_ids=torch.zeros(rows, top_k, dtype=torch.int32),
    )
    shared = torch.zeros(rows, hidden)
    mhc.moe_all_reduce(MoEOutput(routed=routed, shared_output=shared))

    if supports_moe is None:
        assert checked == []
        assert calls == ["fused"]
    elif supports_moe:
        assert checked == [shared]
        assert calls == ["fused"]
    else:
        assert checked == [shared]
        assert calls == ["finalize", "all_reduce"]


@pytest.mark.parametrize(
    ("rows", "resolved_codec", "expected_calls"),
    [
        (8, "bf16", ["fused:bf16"]),
        (mhc.MOE_ALL_REDUCE_MAX_TOKENS + 96, "int8", ["fused:int8"]),
        (mhc.MOE_ALL_REDUCE_MAX_TOKENS + 96, None, ["finalize", "all_reduce"]),
    ],
)
def test_moe_all_reduce_int8_and_bf16_codec_dispatch(
    monkeypatch, rows, resolved_codec, expected_calls
):
    """`moe_all_reduce` delegates codec selection to `comm.resolve_moe_codec`
    so INT8 fused MoE lifts the BF16 `MOE_ALL_REDUCE_MAX_TOKENS` ceiling."""
    from vllm.model_executor.layers.fused_moe.moe_output import (
        MoEOutput,
        UnfinalizedMoEOutput,
    )

    top_k, hidden = 6, 128
    calls: list[str] = []
    seen_caps: list[int] = []

    def _resolve_moe_codec(shared, *, max_bf16_tokens, context=None):
        seen_caps.append(max_bf16_tokens)
        return resolved_codec

    def _all_reduce_moe(routes, weights, route_ids, shared, *, codec):
        calls.append(f"fused:{codec}")
        return shared

    comm = SimpleNamespace(
        resolve_moe_codec=_resolve_moe_codec,
        all_reduce_moe=_all_reduce_moe,
    )
    monkeypatch.setattr(
        mhc,
        "get_tp_group",
        lambda: SimpleNamespace(
            device_communicator=SimpleNamespace(fi_pcie_ipc_ar_comm=comm),
            all_reduce=lambda x: calls.append("all_reduce"),
        ),
    )
    monkeypatch.setattr(mhc, "finalize_moe_output", lambda x: calls.append("finalize"))
    routed = UnfinalizedMoEOutput(
        gemm2_permuted=torch.zeros(rows * top_k, hidden),
        expert_weights=torch.zeros(rows, top_k),
        expanded_idx_to_permuted_idx=torch.zeros(rows, top_k, dtype=torch.int32),
        route_major=True,
        route_ids=torch.zeros(rows, top_k, dtype=torch.int32),
    )
    mhc.moe_all_reduce(
        MoEOutput(routed=routed, shared_output=torch.zeros(rows, hidden))
    )
    assert seen_caps == [mhc.MOE_ALL_REDUCE_MAX_TOKENS]
    assert calls == expected_calls


@pytest.mark.parametrize("sm12x", [False, True])
def test_defer_moe_finalize(monkeypatch, sm12x):
    """A layer leaves its MoE finalize to the next boundary unless that layer
    is an Engram layer or the first replay layer, or it is token-parallel or
    the last one; on SM12x those layers leave it to their own tail, elsewhere
    (with the fused boundary kernels) they finalize it themselves."""
    from vllm.models.deepseek_v41.nvidia import model

    monkeypatch.setattr(model, "defers_every_moe_finalize", lambda: sm12x)

    def layer(engram=None, token_parallel=False):
        calls: list[bool] = []
        ffn = SimpleNamespace(
            calls=calls,
            defer_finalize=lambda finalize_in_layer=False: calls.append(
                finalize_in_layer
            ),
        )
        return SimpleNamespace(engram=engram, token_parallel=token_parallel, ffn=ffn)

    layers = [layer(token_parallel=True), layer(), layer(engram=object())]
    layers += [layer(), layer(), layer()]
    model.defer_moe_finalize(layers, layers[4], fuse_mhc_all_reduce=not sm12x)
    own = [True] if sm12x else []
    assert [lyr.ffn.calls for lyr in layers] == [own, own, [False], own, [False], own]


@pytest.mark.parametrize(
    ("piecewise", "has_capture", "capturing", "ampere_mhc", "tokens", "expect_active"),
    [
        # FULL CUDA graph capture: always active within max_tokens.
        (False, False, True, True, 128, True),
        (False, False, True, False, 16, True),
        # Breakable PIECEWISE capture (DecoderReplayLayers L20..L39): active
        # for CuTe DSL mHC within max_tokens, disabled off-ampere or non-breakable.
        (True, True, True, True, 256, True),
        (True, True, True, True, 257, False),
        (True, True, True, False, 16, False),
        (True, False, True, True, 256, False),
        # Eager / non-capturing: always disabled.
        (True, True, False, True, 256, False),
        (False, False, False, True, 128, False),
    ],
)
def test_resolve_layer_mhc_stream_breakable_piecewise(
    monkeypatch, piecewise, has_capture, capturing, ampere_mhc, tokens, expect_active
):
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    from vllm.models.deepseek_v41.nvidia import model

    side = object()
    fake_cap = SimpleNamespace(_capturing=capturing) if has_capture else None
    monkeypatch.setattr(model, "in_piecewise_cudagraph", lambda: piecewise)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(BreakableCUDAGraphCapture, "current", lambda: fake_cap)
    got_stream, got_cap = model._resolve_layer_mhc_stream(
        side,  # type: ignore[arg-type]
        ampere_mhc=ampere_mhc,
        num_tokens=tokens,
        max_tokens=256 if ampere_mhc else 16,
    )
    assert got_cap is fake_cap
    assert got_stream is (side if expect_active else None)
