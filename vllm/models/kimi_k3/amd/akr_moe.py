# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The amd_kernels `moe` / `gemm` routes for the Kimi-K3.1 latent MoE decode step (TP8,
M <= 192).

One MoE layer (`KimiMoE.forward`) on the kdamoe kernels:

  router GEMM + sigmoid/bias top-k + BM=16 sort aux
     (moe/latent_moe_common.router_sigmoid_bias_topk)
  -> latent down projection + MXFP4 quant
     (gemm/bf16_common.bf16_latent_down_mxfp4_quant)
  -> shared experts fork (stock KimiMLP, aux stream)   [see `shared_mode`]
  -> own routed experts on the aiter weight layouts
     (moe/latent_moe_common.mxfp4_moe_experts)
  -> shared experts join
  -> latent all-reduce + RMSNorm + up_proj shard
     (moe/latent_moe_common.allreduce_latent_rmsnorm_up_proj)
     (the 16-slot sum folded in for M <= 64)
  -> [M, 7168] TP partial (shared + this rank's up-projected columns); the final
     all-reduce is left to the next layer's fused all-reduce + AttnRes (akr_attnres) or
     done here.

Sub-switches (akr_switch.SWITCHES): ROUTER, DOWN_QUANT, EXPERTS, LATENT_AR, SLOT_FOLD. A
step that is off, or whose entry rejects the layer (the `*_weight_reason` /
`*_unsupported_reason` of each entry, checked at load on the layer's weights at 1 and
`max_rows()` rows), is replaced by its stock counterpart inside the same chain;
`EXPERTS=0` hands the whole layer back to the stock runner, whose tail can still take
the latent AR kernel (`tail_stock_experts`).

Weights: no copies. The router and down-projection weights stay in the checkpoint (row)
layout (measured within 0-4% of the load-time shuffled layout; a shuffled copy would
cost 0.9 GB / 4.7 GB per rank and break the stock fallbacks); the experts' weights are
views of vLLM's aiter-layout parameters (`moe_weights`).

Extra memory per rank (measured, akr/moe_layer_ranks8.py): ~170 MiB of main-stream
workspaces (experts slot buffer 118 MB + q 30 MB, router slabs, aux tuples per row
count), lent to each graph-capture stream (`swap_stream_workspaces`,
akr_runtime.register_stream_workspaces) instead of a set per stream, plus the 8-rank
comm buffers (AttnRes mailboxes 14 MiB, latent tail 3.5 MiB).
"""

import dataclasses
import os
import re
import sys
from typing import Any

import torch

import vllm.envs as envs
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import RoutedScaleMode
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.model_executor.layers.fused_moe.router.routing_simulator_router import (
    RoutingSimulatorRouter,
)
from vllm.model_executor.layers.fused_moe.router.zero_expert_router import (
    ZeroExpertRouter,
)
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExpertsOrder,
)
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp4Dynamic,
)
from vllm.models.kimi_k3.amd import akr_config, akr_runtime, akr_switch
from vllm.utils.torch_utils import aux_stream, current_stream
from vllm.v1.worker.ubatching import dbo_current_ubatch_id

logger = init_logger(__name__)

MAX_M = 192
ROUTER_MAX_M = 320  # widened router_sigmoid_bias_topk ceiling (aux=None)
DOWN_QUANT_MAX_M = 320  # widened bf16_latent_down_mxfp4_quant ceiling
_LEGACY_ROUTER_MAX_M = MAX_M  # fail-safe fallback on unpatched / unknown wrappers
_LEGACY_DOWN_QUANT_MAX_M = MAX_M  # fail-safe fallback on unpatched / unknown wrappers
STOCK_DOWN_QUANT_MIN_M = 129  # M<=128 uses AITER _f16in inline-quant kernels
_ROUTER_DEFAULT_KEY = (896, 7168, 16)
_DOWN_QUANT_DEFAULT_KEY = (3584, 7168)
_RANGE_HI_RE = re.compile(r"\b1\.\.(\d+)\)")
SLOT_FOLD_MAX_M = 64


def _moe():
    from amd_kernels.moe import latent_moe_common

    return latent_moe_common


def _gemm():
    from amd_kernels.gemm import bf16_common

    return bf16_common


@dataclasses.dataclass
class LayerState:
    weights: object  # latent_moe_common.moe_weights
    router_ok: bool
    down_ok: bool
    tail_ok: bool
    norm_weight: torch.Tensor | None
    up_weight: torch.Tensor | None
    eps: float
    hidden: int
    topk: int
    # Pre-allocated per-ubatch (ev_input_ready, ev_router_done, ev_shared_done)
    # for VLLM_KIMI_K3_ROUTER_OVERLAP_STREAM so HIP graph capture never allocates.
    overlap_events: tuple[tuple[Any, Any, Any], tuple[Any, Any, Any]] | None = None


def _topk(moe) -> int:
    return moe.experts.moe_config.experts_per_token


# (device index, M) -> aux tuple of the router (shared by all layers: they run in order)
_AUX: dict = {}
# (device index, M) warmed for router_sigmoid_bias_topk on aux_stream()
_WARMED_AUX_ROUTER: set[tuple[int, int]] = set()
# (device index, stream handle, mt) warmed for router_sigmoid_bias_topk(..., aux=None)
_WARMED_STOCK_ROUTER: set[tuple[int | None, int, int]] = set()
# (device index, stream handle, mt) warmed for bf16_latent_down_mxfp4_quant (stock path)
_WARMED_STOCK_DOWN_QUANT: set[tuple[int | None, int, int]] = set()
# (padded_m, model_dim, inter_dim, num_experts, topk) -> whether AITER tuned BF16 FMoE
# accepts prequantized fp4x2 input without discarding an inline-quant `_f16in` config.
_STOCK_PREQUANT_ACCEPT: dict[tuple[int, int, int, int, int], bool] = {}


def _router_key(moe: Any | None = None) -> tuple[int, int, int]:
    if moe is not None:
        gate = getattr(moe, "gate", None)
        weight = getattr(gate, "weight", None)
        experts = getattr(moe, "experts", None)
        moe_cfg = getattr(experts, "moe_config", None)
        topk = getattr(moe_cfg, "experts_per_token", None)
        if (
            weight is not None
            and getattr(weight, "ndim", 0) == 2
            and isinstance(topk, int)
            and topk > 0
        ):
            return (int(weight.shape[0]), int(weight.shape[1]), topk)
    return _ROUTER_DEFAULT_KEY


def _host_max_m(host: Any) -> int | None:
    if host is None:
        return None
    for candidate in (host, getattr(host, "host", None)):
        if candidate is None:
            continue
        for attr in ("MAX_M", "MAX_ROWS"):
            val = getattr(candidate, attr, None)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return val
        mt_max = getattr(candidate, "MT_MAX", None)
        if isinstance(mt_max, int) and not isinstance(mt_max, bool) and mt_max > 0:
            return 16 * mt_max
    return None


def _route_host(mod: Any, key: tuple[int, ...]) -> Any:
    routes = getattr(mod, "_ROUTES", None)
    host_fn = getattr(routes, "host", None)
    if callable(host_fn):
        try:
            host = host_fn(key)
            if host is not None:
                return host
        except KeyError:
            pass
    shape_host = getattr(mod, "_shape_host", None)
    if callable(shape_host):
        try:
            host = shape_host(key)
            if host is not None:
                return host
        except KeyError:
            pass
    return None


def _down_quant_key(moe: Any | None = None) -> tuple[int, int]:
    if moe is not None:
        experts = getattr(moe, "experts", None)
        down = getattr(experts, "routed_input_transform", None)
        weight = getattr(down, "weight", None)
        if weight is not None and getattr(weight, "ndim", 0) == 2:
            return (int(weight.shape[0]), int(weight.shape[1]))
    return _DOWN_QUANT_DEFAULT_KEY


def _down_quant_max_rows(
    moe: Any | None = None,
    *,
    key: tuple[int, int] | None = None,
    reason: str | None = None,
) -> int:
    """Live row ceiling of the installed amd_kernels `bf16_latent_down_mxfp4_quant`
    kernel, probed across `_ROUTES` / `_shape_host` / `MAX_M` / `MT_MAX`, capped
    at `DOWN_QUANT_MAX_M` (320) with fail-safe fallback `192`."""
    shape_key = _down_quant_key(moe) if key is None else key
    try:
        lib = _gemm()
    except ImportError:
        return min(DOWN_QUANT_MAX_M, _LEGACY_DOWN_QUANT_MAX_M)
    fn = getattr(lib, "bf16_latent_down_mxfp4_quant", None)
    fn_mod_name = getattr(fn, "__module__", "")
    fn_mod = (
        sys.modules.get(fn_mod_name)
        if isinstance(fn_mod_name, str) and fn_mod_name.startswith("amd_kernels.")
        else None
    )
    for mod in (
        getattr(lib, "latent_down", None),
        fn_mod,
        getattr(lib, "host", None),
        lib,
    ):
        if mod is None:
            continue
        cap = _host_max_m(_route_host(mod, shape_key))
        if cap is not None:
            return min(DOWN_QUANT_MAX_M, cap)
        cap = _host_max_m(mod)
        if cap is not None:
            return min(DOWN_QUANT_MAX_M, cap)
    if reason:
        m = _RANGE_HI_RE.search(reason)
        if m:
            return min(DOWN_QUANT_MAX_M, int(m.group(1)))
    return min(DOWN_QUANT_MAX_M, _LEGACY_DOWN_QUANT_MAX_M)


def down_quant_max_rows(moe: Any | None = None) -> int:
    """Effective row ceiling for the stock-experts prequantized down-proj path.

    Honors `VLLM_KIMI_AKR_DOWN_QUANT_MAX_M` (0 disables; positive values clamp
    to the live kernel cap from `_down_quant_max_rows(moe)`).
    """
    live = _down_quant_max_rows(moe)
    raw = os.environ.get("VLLM_KIMI_AKR_DOWN_QUANT_MAX_M")
    if raw is None or not raw.strip():
        return live
    try:
        override = int(raw)
    except ValueError:
        return live
    if override <= 0:
        return 0
    return min(live, override)


def _router_max_rows(
    moe: Any | None = None,
    *,
    key: tuple[int, int, int] | None = None,
    reason: str | None = None,
) -> int:
    """Live row ceiling of the installed amd_kernels `router_sigmoid_bias_topk`
    kernel, probed across both newer `_ROUTES` and legacy `_shape_host` / `MAX_M`
    wrappers, capped at `ROUTER_MAX_M` (320) with fail-safe fallback `192`."""
    shape_key = _router_key(moe) if key is None else key
    try:
        lib = _moe()
    except ImportError:
        return min(ROUTER_MAX_M, _LEGACY_ROUTER_MAX_M)
    fn = getattr(lib, "router_sigmoid_bias_topk", None)
    fn_mod_name = getattr(fn, "__module__", "")
    fn_mod = (
        sys.modules.get(fn_mod_name)
        if isinstance(fn_mod_name, str) and fn_mod_name.startswith("amd_kernels.")
        else None
    )
    for mod in (getattr(lib, "router", None), fn_mod, getattr(lib, "host", None), lib):
        if mod is None:
            continue
        cap = _host_max_m(_route_host(mod, shape_key))
        if cap is not None:
            return min(ROUTER_MAX_M, cap)
        cap = _host_max_m(mod)
        if cap is not None:
            return min(ROUTER_MAX_M, cap)
    if reason:
        m = _RANGE_HI_RE.search(reason)
        if m:
            return min(ROUTER_MAX_M, int(m.group(1)))
    return min(ROUTER_MAX_M, _LEGACY_ROUTER_MAX_M)


def router_max_rows(moe: Any | None = None) -> int:
    """Effective row ceiling for the stock-experts fused router path.

    Honors `VLLM_KIMI_AKR_ROUTER_MAX_M` (0 disables; positive values clamp to the
    live kernel cap from `_router_max_rows(moe)` so an env override never exceeds
    the installed amd_kernels ceiling).
    """
    live = _router_max_rows(moe)
    raw = os.environ.get("VLLM_KIMI_AKR_ROUTER_MAX_M")
    if raw is None or not raw.strip():
        return live
    try:
        override = int(raw)
    except ValueError:
        return live
    if override <= 0:
        return 0
    return min(live, override)


def router_overlap_enabled() -> bool:
    """Whether `router_sigmoid_bias_topk` runs on `aux_stream()` concurrently
    with `bf16_latent_down_mxfp4_quant` on the main stream.

    Gated by `VLLM_KIMI_K3_ROUTER_OVERLAP_STREAM=1`, disabled under
    `VLLM_BATCH_INVARIANT`, and disabled when `VLLM_KIMI_AKR_SHARED_AT=start`
    (which already occupies `aux_stream()` from layer start).
    """
    return (
        envs.VLLM_KIMI_K3_ROUTER_OVERLAP_STREAM
        and not envs.VLLM_BATCH_INVARIANT
        and akr_switch.on("ROUTER")
        and akr_switch.on("DOWN_QUANT")
        and akr_switch.shared_mode() != "start"
    )


def _record_stream(tensor: torch.Tensor | None, stream: Any) -> None:
    if tensor is not None and tensor.is_cuda and stream is not None:
        tensor.record_stream(stream)


def _make_overlap_events() -> tuple[tuple[Any, Any, Any], tuple[Any, Any, Any]]:
    return (
        (torch.cuda.Event(), torch.cuda.Event(), torch.cuda.Event()),
        (torch.cuda.Event(), torch.cuda.Event(), torch.cuda.Event()),
    )


def _aux(moe, m: int, device, topk: int) -> dict:
    key = (device.index, m)
    aux = _AUX.get(key)
    if aux is None:
        aux = _AUX[key] = _moe().router_aux(
            moe.gate.weight.data, m, device, topk=topk, zero_moe_buf=False
        )
    return aux


def static_unsupported_reason(moe, config) -> str | None:
    """Config-level reasons (known at construction) this layer cannot run the chain: the
    routing / activation semantics the kernels implement, and an experts shape the entry
    covers."""
    if moe.routed_scaling_factor != 1.0 or not config.moe_renormalize:
        return "needs renormalised top-k with scale 1.0"
    if config.moe_router_activation_func != "sigmoid":
        return "needs the sigmoid router"
    if (
        config.hidden_act != "situ"
        or config.activation_situ_beta != 4.0
        or config.activation_situ_linear_beta != 25.0
    ):
        return "needs SiTU beta 4 / linear beta 25"
    if moe.shared_experts is None or moe.routed_expert_norm is None:
        return "needs shared experts and the latent norm"
    if config.num_expert_group != 1 or config.topk_group != 1:
        return "needs ungrouped routing"
    lib = _moe()
    if not lib.available():
        return "needs gfx950 with FlyDSL"
    w13 = (
        config.num_experts,
        2 * (moe.padded_moe_intermediate_size // moe.tp_size),
        moe.moe_hidden_size // 2,
    )
    if w13 not in lib.mxfp4_moe_experts_shapes():
        return f"no mxfp4_moe_experts for w13 {w13}"
    return None


def setup(moe, config) -> bool:
    """Whether `moe` (KimiMoE) may run the chain or stock-experts fused router /
    prequantized down-proj; call at the end of KimiMoE.__init__."""
    if not (
        akr_switch.on("EXPERTS")
        or akr_switch.on("LATENT_AR")
        or akr_switch.on("ROUTER")
        or akr_switch.on("DOWN_QUANT")
    ):
        return False
    return not akr_config.unsupported_reason(
        "moe", static_unsupported_reason(moe, config)
    )


def _expert_weights(runner):
    r = runner.routed_experts
    w13 = getattr(r, "w13_weight", None)
    if w13 is None:
        w13 = r.w13_weight_packed
    w2 = getattr(r, "w2_weight", None)
    if w2 is None:
        w2 = r.w2_weight_packed
    return w13.data, r.w13_weight_scale.data, w2.data, r.w2_weight_scale.data


# (device index, rows, width) -> zeros for the load-time reason checks
_DUMMY: dict = {}


def _zeros(m: int, n: int, device) -> torch.Tensor:
    key = (device.index, m, n)
    t = _DUMMY.get(key)
    if t is None:
        t = _DUMMY[key] = torch.zeros(m, n, dtype=torch.bfloat16, device=device)
    return t


def _chain_reason(
    moe, weights, router_ok: bool, down_ok: bool
) -> tuple[str | None, bool, bool]:
    """The entries' reasons for this layer's chain at 1 and `max_rows()` rows (zeros on
    the layer's weights): (experts reason, router_ok, down_ok)."""
    lib, gl = _moe(), _gemm()
    runner = moe.experts
    dev = weights.w13.device
    hidden = moe.gate.weight.shape[1]
    latent = moe.moe_hidden_size
    topk = _topk(moe)
    for m in (1, max_rows()):
        x = _zeros(m, hidden, dev)
        if router_ok:
            why = lib.router_sigmoid_bias_topk_unsupported_reason(
                x,
                moe.gate.weight.data,
                moe.gate.e_score_correction_bias.data,
                1.0,
                topk=topk,
                shuffled=False,
                aux=_aux(moe, m, dev, topk),
            ) or lib.moe_sort_from_aux_unsupported_reason(
                _aux(moe, m, dev, topk), weights=weights
            )
            router_ok = not akr_config.unsupported_reason("moe", why)
        if down_ok:
            why = gl.bf16_latent_down_mxfp4_quant_unsupported_reason(
                x, runner.routed_input_transform.weight.data, shuffled=False
            )
            down_ok = not akr_config.unsupported_reason("gemm", why)
        y = _zeros(m, latent, dev)
        why = lib.quantize_moe_activations_unsupported_reason(y, weights=weights)
        if why is None:
            codes, scales = lib.quantize_moe_activations(y, weights=weights)
            ids = torch.zeros(m, topk, dtype=torch.int32, device=dev)
            sort = lib.moe_sort(ids, torch.zeros(m, topk, device=dev), weights=weights)
            why = lib.mxfp4_moe_experts_unsupported_reason(codes, scales, weights, sort)
        if why is not None:
            return why, router_ok, down_ok
    return None, router_ok, down_ok


def _tail_reason(moe, norm_w, up_w, eps) -> str | None:
    """The latent tail entry's reasons for this layer's weights at 1 row, the fused and
    the slot-folded form."""
    lib = _moe()
    comm = akr_runtime.latent_comm
    dev = up_w.device
    shared = _zeros(1, up_w.shape[0], dev)
    partial = _zeros(1, up_w.shape[1], dev)
    return lib.allreduce_latent_rmsnorm_up_proj_unsupported_reason(
        comm, partial, norm_w, up_w, shared, None, eps
    )


def _stock_router_runner_ok(moe) -> bool:
    """Whether `moe.experts` can consume precomputed `(topk_weights fp32,
    topk_ids int32)` from `router_sigmoid_bias_topk(..., aux=None)`."""
    runner = getattr(moe, "experts", None)
    if runner is None or not hasattr(runner, "given_routing"):
        return False
    if getattr(runner, "gate", None) is not None:
        return False
    moe_cfg = getattr(runner, "moe_config", None)
    if moe_cfg is None:
        return False
    if (
        getattr(moe_cfg, "is_lora_enabled", False)
        or getattr(moe_cfg, "is_sequence_parallel", False)
        or getattr(moe_cfg, "ep_size", 1) > 1
        or getattr(moe_cfg, "dp_size", 1) > 1
        or getattr(moe_cfg, "pcp_size", 1) > 1
    ):
        return False
    if getattr(runner, "do_naive_dispatch_combine", False):
        return False
    routed_experts = getattr(runner, "routed_experts", None)
    quant_method = getattr(routed_experts, "quant_method", None)
    if (
        quant_method is None
        or getattr(quant_method, "is_monolithic", True)
        or getattr(quant_method, "topk_indices_dtype", None) not in (None, torch.int32)
    ):
        return False
    scale_mode = getattr(runner, "routed_scale_mode", RoutedScaleMode.ROUTER)
    scale = float(getattr(moe, "routed_scaling_factor", 1.0))
    if scale_mode != RoutedScaleMode.ROUTER and scale != 1.0:
        return False
    router = getattr(runner, "router", None)
    if router is None:
        return False
    if (
        getattr(router, "eplb_state", None) is not None
        or getattr(router, "capture_fn", None) is not None
        or getattr(router, "_routing_replay_out", None) is not None
        or getattr(router, "num_fused_shared_experts", 0) != 0
        or getattr(router, "scoring_func", None) != "sigmoid"
        or not getattr(router, "renormalize", False)
        or getattr(router, "num_expert_group", 1) != 1
        or getattr(router, "topk_group", 1) != 1
    ):
        return False
    if isinstance(router, (RoutingSimulatorRouter, ZeroExpertRouter)):
        return False
    routing_front = getattr(runner, "routing_front", None)
    consume_fn = getattr(runner, "_consume_given_routing", None)
    if routing_front is not None and routing_front != consume_fn:
        return False
    gate = getattr(moe, "gate", None)
    return not (
        gate is None
        or getattr(gate, "bias", None) is not None
        or getattr(gate, "e_score_correction_bias", None) is None
    )


def _prepare_stock_router(moe) -> bool:
    """Validate `router_sigmoid_bias_topk(..., aux=None)` at load time for the
    stock-experts path (M up to `router_max_rows(moe)`)."""
    if not akr_switch.on("ROUTER") or not _stock_router_runner_ok(moe):
        return False
    cap = router_max_rows(moe)
    if cap <= 0:
        return False
    lib = _moe()
    gate_w = moe.gate.weight.data
    bias = moe.gate.e_score_correction_bias.data
    topk = _topk(moe)
    if akr_config.unsupported_reason(
        "moe",
        lib.router_sigmoid_bias_topk_weight_reason(gate_w, bias, topk=topk),
    ):
        return False
    scale = float(getattr(moe, "routed_scaling_factor", 1.0))
    dev = gate_w.device
    hidden = gate_w.shape[1]
    for m in sorted({1, cap}):
        why = lib.router_sigmoid_bias_topk_unsupported_reason(
            _zeros(m, hidden, dev),
            gate_w,
            bias,
            scale,
            topk=topk,
            shuffled=False,
            aux=None,
        )
        if akr_config.unsupported_reason("moe", why):
            return False
    runner = moe.experts
    if getattr(runner, "routing_front", None) is None and hasattr(
        runner, "_consume_given_routing"
    ):
        runner.routing_front = runner._consume_given_routing
    return True


def _stock_down_quant_runner_ok(moe) -> bool:
    """Whether `moe.experts` can consume prequantized MXFP4 activations
    `(codes fp4x2 [M, N//2], scales e8m0 [M, N//32])` from
    `bf16_latent_down_mxfp4_quant`."""
    runner = getattr(moe, "experts", None)
    if runner is None:
        return False
    moe_cfg = getattr(runner, "moe_config", None)
    if moe_cfg is None:
        return False
    if (
        getattr(moe_cfg, "is_lora_enabled", False)
        or getattr(moe_cfg, "is_sequence_parallel", False)
        or getattr(moe_cfg, "ep_size", 1) > 1
        or getattr(moe_cfg, "dp_size", 1) > 1
        or getattr(moe_cfg, "pcp_size", 1) > 1
    ):
        return False
    if getattr(runner, "do_naive_dispatch_combine", False):
        return False
    if getattr(runner, "apply_router_weight_on_input", False):
        return False
    routed_experts = getattr(runner, "routed_experts", None)
    quant_method = getattr(routed_experts, "quant_method", None)
    if quant_method is None or getattr(quant_method, "is_monolithic", True):
        return False
    down = getattr(runner, "routed_input_transform", None)
    if down is None or getattr(down, "bias", None) is not None:
        return False
    down_w = getattr(down, "weight", None)
    if down_w is None or getattr(down_w, "ndim", 0) != 2:
        return False
    if down_w.dtype != torch.bfloat16:
        return False
    hidden_dim = getattr(moe_cfg, "hidden_dim", None)
    if isinstance(hidden_dim, int) and hidden_dim != int(down_w.shape[0]):
        return False
    hidden_dim_unpadded = getattr(moe_cfg, "hidden_dim_unpadded", None)
    if isinstance(hidden_dim_unpadded, int) and hidden_dim_unpadded != int(
        down_w.shape[0]
    ):
        return False
    return getattr(runner, "_expected_routed_input_quant_key", None) == kMxfp4Dynamic


def _prepare_stock_down_quant(moe) -> bool:
    """Validate `bf16_latent_down_mxfp4_quant` at load time for the stock-experts
    path (M in `[STOCK_DOWN_QUANT_MIN_M, down_quant_max_rows(moe)]`)."""
    if not akr_switch.on("DOWN_QUANT") or not _stock_down_quant_runner_ok(moe):
        return False
    cap = down_quant_max_rows(moe)
    if cap < STOCK_DOWN_QUANT_MIN_M:
        return False
    gl = _gemm()
    down = moe.experts.routed_input_transform
    down_w = down.weight.data
    if akr_config.unsupported_reason(
        "gemm",
        gl.bf16_latent_down_mxfp4_quant_weight_reason(
            down_w, getattr(down, "bias", None)
        ),
    ):
        return False
    dev = down_w.device
    hidden = down_w.shape[1]
    for m in sorted({1, cap}):
        why = gl.bf16_latent_down_mxfp4_quant_unsupported_reason(
            _zeros(m, hidden, dev),
            down_w,
            shuffled=False,
        )
        if akr_config.unsupported_reason("gemm", why):
            return False
    return True


def prepare(moe) -> bool:
    """After the weights are loaded and processed: build the layer state (views only);
    returns whether the layer runs the chain (`moe._akr_state`) and/or the stock-experts
    latent tail / fused router / prequantized down-proj."""
    runner = moe.experts
    moe._akr_state = None
    moe._akr_stock_router = False
    moe._akr_stock_down_quant = False
    transform = runner.routed_output_transform
    up = getattr(transform, "up_proj", None)
    tail_ok = (
        akr_switch.on("LATENT_AR")
        and akr_runtime.latent_comm is not None
        and runner._tail_shardable
        and runner._up_proj_preshard
        and up is not None
        and transform.norm is not None
    )
    norm_w: torch.Tensor | None = None
    up_w: torch.Tensor | None = None
    eps = 0.0
    if tail_ok:
        assert up is not None and transform.norm is not None  # checked above
        norm_w = transform.norm.weight.data
        up_w = up.weight.data
        eps = float(transform.norm.variance_epsilon)
        tail_ok = not akr_config.unsupported_reason(
            "moe", _tail_reason(moe, norm_w, up_w, eps)
        )
    if not tail_ok:
        norm_w = up_w = None
        eps = 0.0
    runner._akr_tail = (norm_w, up_w, eps) if tail_ok else None
    moe._akr_stock_router = _prepare_stock_router(moe)
    moe._akr_stock_down_quant = _prepare_stock_down_quant(moe)
    if not akr_switch.on("EXPERTS"):
        return False
    lib, gl = _moe(), _gemm()
    if runner.moe_config.is_sequence_parallel or runner.moe_config.ep_size > 1:
        akr_config.unsupported_reason("moe", "needs plain TP (no EP / SP)")
        return False
    try:
        w = _expert_weights(runner)
    except AttributeError as e:
        akr_config.unsupported_reason("moe", f"experts weights not found ({e!r})")
        return False
    if akr_config.unsupported_reason("moe", lib.moe_weights_unsupported_reason(*w)):
        return False
    weights = lib.moe_weights(*w)
    gate_w, bias = moe.gate.weight, moe.gate.e_score_correction_bias
    router_ok = akr_switch.on("ROUTER") and not akr_config.unsupported_reason(
        "moe",
        lib.router_sigmoid_bias_topk_weight_reason(
            gate_w.data, bias.data, topk=_topk(moe)
        ),
    )
    down = runner.routed_input_transform
    down_ok = (
        akr_switch.on("DOWN_QUANT")
        and down is not None
        and not akr_config.unsupported_reason(
            "gemm",
            gl.bf16_latent_down_mxfp4_quant_weight_reason(
                down.weight.data, getattr(down, "bias", None)
            ),
        )
    )
    router_overlap = router_ok and down_ok and router_overlap_enabled()
    if down_ok and (akr_switch.shared_mode() == "start" or router_overlap):
        # Concurrent kernel beside the down projection (shared experts or router):
        # its XCC-local slab exchange assumes the dispatcher's workgroup -> XCC
        # mapping, which a concurrent kernel can shift.
        gl.latent_down_xcd_local(
            torch.accelerator.current_device_index(), False, w=down.weight.data
        )
    why, router_ok, down_ok = _chain_reason(moe, weights, router_ok, down_ok)
    if akr_config.unsupported_reason("moe", why):
        return False
    overlap_events = (
        _make_overlap_events()
        if (router_ok and down_ok and router_overlap_enabled())
        else None
    )
    moe._akr_state = LayerState(
        weights,
        router_ok,
        down_ok,
        tail_ok,
        norm_w,
        up_w,
        eps,
        gate_w.shape[1],
        _topk(moe),
        overlap_events=overlap_events,
    )
    return True


def max_rows() -> int:
    """Rows up to which the layer runs the chain (default 192, checked against the
    entries at load: `prepare`).

    The own experts tie the stock stages at 192 rows (0.97-1.00x with skewed routing,
    1.0x uniform) and win up to 128 (1.1-1.4x), so `VLLM_KIMI_AKR_MOE_MAX_M=128` hands
    129..192 rows to the stock experts (their latent all-reduce tail still runs the akr
    kernel)."""
    try:
        return max(1, min(MAX_M, int(os.environ.get("VLLM_KIMI_AKR_MOE_MAX_M", MAX_M))))
    except ValueError:
        return MAX_M


def eligible(moe, x: torch.Tensor) -> bool:
    return (
        getattr(moe, "_akr_state", None) is not None
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.shape[1] == moe._akr_state.hidden
        and 1 <= x.shape[0] <= max_rows()
    )


def _shared(moe, x):
    """Start the shared experts like the stock runner: on the aux stream below
    `VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD` (`VLLM_KIMI_AKR_SHARED_AUX=0`: inline).

    Co-residency: the aux kernels never wait on anything, so the spinning router /
    down-projection / experts kernels on the main stream only ever wait for work that is
    eventually scheduled; the 8-rank tail kernels are launched after `sx.wait()` (see
    `forward`)."""
    sx = moe.experts._shared_experts
    if (
        sx is not None
        and akr_switch.shared_mode() != "inline"
        and sx.maybe_forward_async(x)
    ):
        return sx, None
    return sx, moe.shared_experts(x)


def _should_chain_shared_on_aux(sx: Any, x: torch.Tensor, mode: str, aux: Any) -> bool:
    return (
        sx is not None
        and mode != "inline"
        and sx._stream is aux
        and sx._determine_shared_experts_order(x)
        == SharedExpertsOrder.MULTI_STREAM_OVERLAPPED
    )


def forward(moe, x: torch.Tensor) -> torch.Tensor:
    """The routed + shared output of one layer, [M, hidden] bf16: TP partial when
    `runner._akr_defer_final` (the next layer's fused all-reduce + AttnRes sums it), the
    all-reduced sum otherwise. Caller checked `eligible`."""
    st: LayerState = moe._akr_state
    runner = moe.experts
    defer_reduce = runner._akr_defer_final
    lib, gl = _moe(), _gemm()
    m = x.shape[0]
    x = x.contiguous()
    dev = x.device

    mode = akr_switch.shared_mode()
    sx, shared = runner._shared_experts, None
    aux = (
        aux_stream()
        if (
            st.router_ok
            and st.down_ok
            and st.overlap_events is not None
            and mode != "start"
            and router_overlap_enabled()
            and not BreakableCUDAGraphCapture.is_active()
        )
        else None
    )

    if aux is not None:
        # Single-fork 2-stream DAG (HIP Graph capture safe):
        #   aux : wait(ev_in) -> router(x) -> record(ev_router)
        #         [-> shared(x) -> record(ev_shared)]
        #   main: record(ev_in) -> down_quant(x) -> wait(ev_router)
        #         -> experts -> wait(ev_shared) -> tail
        # Chaining shared_experts right after router on aux_stream avoids a
        # second stream fork/join gap (~10-15 us/layer on MI350X).
        main = current_stream()
        assert st.overlap_events is not None
        ubatch_idx = (
            dbo_current_ubatch_id()
            if (sx is not None and getattr(sx, "enable_dbo", False))
            else 0
        )
        ev_in, ev_router, ev_shared = st.overlap_events[ubatch_idx]
        aux_buf = _aux(moe, m, dev, st.topk)
        chain_shared = _should_chain_shared_on_aux(sx, x, mode, aux)

        ev_in.record(main)
        _record_stream(x, aux)
        with torch.cuda.stream(aux):
            ev_in.wait(aux)
            lib.router_sigmoid_bias_topk(
                x,
                moe.gate.weight.data,
                moe.gate.e_score_correction_bias.data,
                1.0,
                topk=st.topk,
                shuffled=False,
                aux=aux_buf,
            )
            ev_router.record(aux)

        codes, scales = gl.bf16_latent_down_mxfp4_quant(
            x, runner.routed_input_transform.weight.data, shuffled=False
        )
        if chain_shared:
            with torch.cuda.stream(aux):
                shared = moe.shared_experts(x)
                _record_stream(shared, main)
                ev_shared.record(aux)

        ev_router.wait(main)
        sort = lib.moe_sort_from_aux(aux_buf, weights=st.weights)
        if not chain_shared:
            sx, shared = _shared(moe, x)

        fold = st.tail_ok and akr_switch.on("SLOT_FOLD") and m <= SLOT_FOLD_MAX_M
        exp_out = lib.mxfp4_moe_experts(
            codes, scales, st.weights, sort, reduce=not fold
        )

        if chain_shared:
            ev_shared.wait(main)
        elif shared is None:
            sx.wait()
            shared = sx.output
    else:
        if mode == "start":
            sx, shared = _shared(moe, x)

        # router + sort
        if st.router_ok:
            aux_buf = _aux(moe, m, dev, st.topk)
            lib.router_sigmoid_bias_topk(
                x,
                moe.gate.weight.data,
                moe.gate.e_score_correction_bias.data,
                1.0,
                topk=st.topk,
                shuffled=False,
                aux=aux_buf,
            )
            sort = lib.moe_sort_from_aux(aux_buf, weights=st.weights)
        else:
            logits, _ = moe.gate(x)
            topk_w, topk_ids = runner.router.select_experts(
                hidden_states=x,
                router_logits=logits,
                topk_indices_dtype=runner._quant_method.topk_indices_dtype,
            )
            sort = lib.moe_sort(topk_ids, topk_w, weights=st.weights)

        # latent down projection (+ MXFP4 quant)
        if st.down_ok:
            codes, scales = gl.bf16_latent_down_mxfp4_quant(
                x, runner.routed_input_transform.weight.data, shuffled=False
            )
        else:
            y = runner.routed_input_transform(x)
            y = y[0] if isinstance(y, tuple) else y
            codes, scales = lib.quantize_moe_activations(
                y.contiguous(), weights=st.weights
            )

        if mode != "start":
            # the shared experts fork here (aux stream) so that the placement-sensitive
            # down-projection kernel (and the router) never run beside them
            sx, shared = _shared(moe, x)

        # routed experts
        fold = st.tail_ok and akr_switch.on("SLOT_FOLD") and m <= SLOT_FOLD_MAX_M
        exp_out = lib.mxfp4_moe_experts(
            codes, scales, st.weights, sort, reduce=not fold
        )

        # Join the shared experts BEFORE the persistent 8-rank tail kernel: no
        # aux-stream kernel may be in flight while it spins (co-residency), and
        # it needs shared_output anyway.
        if shared is None:
            sx.wait()
            shared = sx.output

    assert shared is not None

    if st.tail_ok:
        comm = akr_runtime.latent_comm
        cols = runner._up_proj_shard_size
        view = shared.narrow(1, comm.rank * cols, cols)
        if fold:
            lib.allreduce_slots_rmsnorm_up_proj(
                comm,
                exp_out,
                sort.reverse_sorted,
                st.norm_weight,
                st.up_weight,
                view,
                None,
                st.eps,
            )
        else:
            lib.allreduce_latent_rmsnorm_up_proj(
                comm, exp_out, st.norm_weight, st.up_weight, view, None, st.eps
            )
        return shared if defer_reduce else tensor_model_parallel_all_reduce(shared)
    # stock tail (latent AR + norm + up-projection); it honours runner._akr_defer_final
    return runner._shard_up_proj_tail(exp_out, shared, None)


def route_stock_experts(
    moe, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Run widened `router_sigmoid_bias_topk(..., aux=None)` on the stock-experts
    MoE path to directly produce `(topk_weights fp32 [M, topk], topk_ids int32
    [M, topk])`, skipping unfused `gate(x)` + `select_experts`.

    Returns None when ineligible or unsupported so the caller falls back cleanly
    to stock `gate(x)` + `select_experts`.
    """
    if not getattr(moe, "_akr_stock_router", False) or not akr_switch.on("ROUTER"):
        return None
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        return None
    m = x.shape[0]
    cap = router_max_rows(moe)
    if not 1 <= m <= cap:
        return None
    router = moe.experts.router
    if (
        getattr(router, "eplb_state", None) is not None
        or getattr(router, "capture_fn", None) is not None
        or getattr(router, "_routing_replay_out", None) is not None
    ):
        return None
    x_c = x if x.is_contiguous() else x.contiguous()
    gate_w = moe.gate.weight.data
    bias = moe.gate.e_score_correction_bias.data
    topk = _topk(moe)
    scale = float(getattr(moe, "routed_scaling_factor", 1.0))
    lib = _moe()
    reason = lib.router_sigmoid_bias_topk_unsupported_reason(
        x_c,
        gate_w,
        bias,
        scale,
        topk=topk,
        shuffled=False,
        aux=None,
    )
    if akr_config.call_unsupported("moe", reason):
        return None
    topk_weights, topk_ids = lib.router_sigmoid_bias_topk(
        x_c,
        gate_w,
        bias,
        scale,
        topk=topk,
        shuffled=False,
        aux=None,
    )
    if getattr(router, "masks_padding", False):
        is_padding = get_moe_padding_mask(m)
        if is_padding is not None:
            topk_weights = topk_weights.masked_fill(is_padding.unsqueeze(1), 0)
            topk_ids = topk_ids.masked_fill(is_padding.unsqueeze(1), -1)
    return topk_weights, topk_ids


def _stock_experts_accepts_prequant(moe: Any, m: int) -> bool:
    """Return False when AITER's tuned BF16 FMoE stage-1 kernel for `m` uses
    inline BF16 quantization (`_f16in`, e.g. `pad=256` `16x256x256_f16in`).

    Passing prequantized `fp4x2` to an `_f16in` config forces AITER to discard
    the tuned CSV entry and fall back to an untuned heuristic (`bm=64`).
    """
    model_dim = getattr(moe, "moe_hidden_size", None)
    padded_inter = getattr(moe, "padded_moe_intermediate_size", None)
    tp_size = getattr(moe, "tp_size", None)
    gate = getattr(moe, "gate", None)
    gate_w = getattr(gate, "weight", None)
    if (
        not isinstance(model_dim, int)
        or not isinstance(padded_inter, int)
        or not isinstance(tp_size, int)
        or tp_size <= 0
        or gate_w is None
        or getattr(gate_w, "ndim", 0) != 2
    ):
        return True
    inter_dim = padded_inter // tp_size
    num_experts = int(gate_w.shape[0])
    topk = _topk(moe)
    try:
        import aiter.fused_moe as fm
        from aiter import ActivationType, QuantType, dtypes
    except ImportError:
        return True
    padded_m = int(fm.get_padded_M(m))
    cache_key = (padded_m, model_dim, inter_dim, num_experts, topk)
    cached = _STOCK_PREQUANT_ACCEPT.get(cache_key)
    if cached is not None:
        return cached
    try:
        cfg = fm.get_2stage_cfgs(
            padded_m,
            model_dim,
            inter_dim,
            num_experts,
            topk,
            dtypes.bf16,
            dtypes.fp4x2,
            dtypes.fp4x2,
            QuantType.per_1x32,
            True,
            ActivationType.Situv2,
            False,
            0,
            0,
            True,
            input_dtype=dtypes.bf16,
            _has_input_activation_scales=False,
        )
    except Exception:
        return True
    stage1_kw = getattr(cfg.stage1, "keywords", None) or {}
    k1 = str(stage1_kw.get("kernelName1") or stage1_kw.get("kernelName") or "")
    accept = "_f16in" not in k1
    _STOCK_PREQUANT_ACCEPT[cache_key] = accept
    return accept


def down_quant_stock_experts(moe, x: torch.Tensor) -> QuantizedActivation | None:
    """Run widened `bf16_latent_down_mxfp4_quant` on the stock-experts MoE path
    for `M in [STOCK_DOWN_QUANT_MIN_M, down_quant_max_rows(moe)]` to directly
    produce prequantized MXFP4 activations `(codes fp4x2, scales e8m0)`,
    skipping the unfused BF16 down-projection write and `per_1x32_mx_quant_hip`.

    Returns None when ineligible, unsupported, or when AITER's tuned FMoE stage-1
    kernel for `M` is an inline-quant `_f16in` kernel so the caller falls back
    cleanly to stock `routed_input_transform(x)` (BF16).
    """
    if not getattr(moe, "_akr_stock_down_quant", False) or not akr_switch.on(
        "DOWN_QUANT"
    ):
        return None
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        return None
    m = x.shape[0]
    cap = down_quant_max_rows(moe)
    if not STOCK_DOWN_QUANT_MIN_M <= m <= cap:
        return None
    if not _stock_experts_accepts_prequant(moe, m):
        return None
    runner = moe.experts
    if getattr(runner, "_expected_routed_input_quant_key", None) != kMxfp4Dynamic:
        return None
    down = getattr(runner, "routed_input_transform", None)
    if down is None or getattr(down, "bias", None) is not None:
        return None
    x_c = x if x.is_contiguous() else x.contiguous()
    down_w = down.weight.data
    gl = _gemm()
    reason = gl.bf16_latent_down_mxfp4_quant_unsupported_reason(
        x_c, down_w, shuffled=False
    )
    if akr_config.call_unsupported("gemm", reason):
        return None
    codes, scales = gl.bf16_latent_down_mxfp4_quant(x_c, down_w, shuffled=False)
    return QuantizedActivation(
        data=codes,
        scale=scales,
        orig_dtype=x_c.dtype,
        orig_shape=torch.Size((m, down_w.shape[0])),
        quant_key=kMxfp4Dynamic,
    )


def tail_stock_experts(
    runner, fused_output: torch.Tensor, shared_output: torch.Tensor
) -> bool:
    """The latent AR + RMSNorm + up-projection kernel for the stock-experts path
    (`ROCmLatentMoERunner._shard_up_proj_tail`): True when it ran (shared_output updated
    in place), False to let the stock tail run."""
    tail = getattr(runner, "_akr_tail", None)
    comm = akr_runtime.latent_comm
    if tail is None or comm is None:
        return False
    lib = _moe()
    norm_w, up_w, eps = tail
    cols = runner._up_proj_shard_size
    if shared_output.dim() != 2 or shared_output.shape[1] < (comm.rank + 1) * cols:
        return False
    args = (
        comm,
        fused_output,
        norm_w,
        up_w,
        shared_output.narrow(1, comm.rank * cols, cols),
        None,
        eps,
    )
    if akr_config.call_unsupported(
        "moe", lib.allreduce_latent_rmsnorm_up_proj_unsupported_reason(*args)
    ):
        return False
    lib.allreduce_latent_rmsnorm_up_proj(*args)
    return True


def swap_stream_workspaces(dev: int, a: int, b: int) -> None:
    """Exchange the router / experts / down-projection workspaces of streams `a` and
    `b` on device `dev` (the entries' dict keys only: nothing allocated or copied)."""
    _moe().swap_stream_workspaces(dev, a, b)
    _gemm().latent_down_swap_stream_workspaces(dev, a, b)


def _prewarm_one(moe, m: int, dev: torch.device) -> None:
    st = getattr(moe, "_akr_state", None)
    if st is None:
        return
    runner = moe.experts
    lib, gl = _moe(), _gemm()
    n_experts = moe.gate.weight.shape[0]
    x = torch.zeros(m, st.hidden, dtype=torch.bfloat16, device=dev)
    aux = _aux(moe, m, dev, st.topk)
    if st.router_ok:
        lib.router_sigmoid_bias_topk(
            x,
            moe.gate.weight.data,
            moe.gate.e_score_correction_bias.data,
            1.0,
            topk=st.topk,
            shuffled=False,
            aux=aux,
        )
        if router_overlap_enabled():
            key = (dev.index, m)
            overlap_aux = aux_stream()
            if overlap_aux is not None and key not in _WARMED_AUX_ROUTER:
                # Pre-allocate the persistent router slab workspace on aux_stream()
                # outside any HIP graph capture.
                main = current_stream()
                overlap_aux.wait_stream(main)
                _record_stream(x, overlap_aux)
                with torch.cuda.stream(overlap_aux):
                    lib.router_sigmoid_bias_topk(
                        x,
                        moe.gate.weight.data,
                        moe.gate.e_score_correction_bias.data,
                        1.0,
                        topk=st.topk,
                        shuffled=False,
                        aux=aux,
                    )
                main.wait_stream(overlap_aux)
                _WARMED_AUX_ROUTER.add(key)
        sort = lib.moe_sort_from_aux(aux, weights=st.weights)
    else:
        ids = (
            torch.arange(m * st.topk, device=dev, dtype=torch.int32) % n_experts
        ).view(m, st.topk)
        sort = lib.moe_sort(
            ids,
            torch.full((m, st.topk), 1.0 / st.topk, device=dev),
            weights=st.weights,
        )
    if st.down_ok:
        codes, scales = gl.bf16_latent_down_mxfp4_quant(
            x, runner.routed_input_transform.weight.data, shuffled=False
        )
    else:
        codes, scales = lib.quantize_moe_activations(
            torch.zeros(m, moe.moe_hidden_size, dtype=torch.bfloat16, device=dev),
            weights=st.weights,
        )
    fold = st.tail_ok and akr_switch.on("SLOT_FOLD") and m <= SLOT_FOLD_MAX_M
    lib.mxfp4_moe_experts(codes, scales, st.weights, sort, reduce=not fold)


def _stream_handle() -> int:
    stream = current_stream()
    return int(getattr(stream, "cuda_stream", 0)) if stream is not None else 0


def _prewarm_stock_router_one(moe, m: int, dev: torch.device) -> None:
    if not getattr(moe, "_akr_stock_router", False) or not akr_switch.on("ROUTER"):
        return
    mt = (m + 15) // 16
    key = (dev.index, _stream_handle(), mt)
    if key in _WARMED_STOCK_ROUTER:
        return
    gate_w = moe.gate.weight.data
    bias = moe.gate.e_score_correction_bias.data
    topk = _topk(moe)
    scale = float(getattr(moe, "routed_scaling_factor", 1.0))
    x = torch.zeros(m, gate_w.shape[1], dtype=torch.bfloat16, device=dev)
    lib = _moe()
    reason = lib.router_sigmoid_bias_topk_unsupported_reason(
        x,
        gate_w,
        bias,
        scale,
        topk=topk,
        shuffled=False,
        aux=None,
    )
    if akr_config.call_unsupported("moe", reason):
        return
    lib.router_sigmoid_bias_topk(
        x,
        gate_w,
        bias,
        scale,
        topk=topk,
        shuffled=False,
        aux=None,
    )
    _WARMED_STOCK_ROUTER.add(key)


def _prewarm_stock_down_quant_one(moe, m: int, dev: torch.device) -> None:
    if not getattr(moe, "_akr_stock_down_quant", False) or not akr_switch.on(
        "DOWN_QUANT"
    ):
        return
    mt = (m + 15) // 16
    key = (dev.index, _stream_handle(), mt)
    if key in _WARMED_STOCK_DOWN_QUANT:
        return
    down_w = moe.experts.routed_input_transform.weight.data
    x = torch.zeros(m, down_w.shape[1], dtype=torch.bfloat16, device=dev)
    gl = _gemm()
    reason = gl.bf16_latent_down_mxfp4_quant_unsupported_reason(
        x, down_w, shuffled=False
    )
    if akr_config.call_unsupported("gemm", reason):
        return
    gl.bf16_latent_down_mxfp4_quant(x, down_w, shuffled=False)
    _WARMED_STOCK_DOWN_QUANT.add(key)


def prewarm_for_tokens(moe, num_tokens: int) -> None:
    """Ensure per-M router aux buffers and stock-router / stock-down-quant
    workspaces exist eagerly before FULL capture."""
    st = getattr(moe, "_akr_state", None)
    stock_router = getattr(moe, "_akr_stock_router", False)
    stock_down_quant = getattr(moe, "_akr_stock_down_quant", False)
    if st is None and not stock_router and not stock_down_quant:
        return
    dev = torch.device("cuda", torch.accelerator.current_device_index())
    if st is not None and 1 <= num_tokens <= max_rows():
        key = (dev.index, num_tokens)
        if key in _AUX and (not router_overlap_enabled() or key in _WARMED_AUX_ROUTER):
            return
        _prewarm_one(moe, num_tokens, dev)
        return
    if stock_router and 1 <= num_tokens <= router_max_rows(moe):
        _prewarm_stock_router_one(moe, num_tokens, dev)
    if stock_down_quant and STOCK_DOWN_QUANT_MIN_M <= num_tokens <= down_quant_max_rows(
        moe
    ):
        _prewarm_stock_down_quant_one(moe, num_tokens, dev)


def prewarm_capture_stream(moe) -> None:
    """One eager call of the stream-keyed kernels on the CURRENT stream.

    Covers router slabs / aux ids per row count, experts slots and down-projection
    partials for every graph size <= max rows, plus `aux=None` router slabs up to
    `router_max_rows(moe)` and `bf16_latent_down_mxfp4_quant` up to
    `down_quant_max_rows(moe)` on the stock-experts path: it allocates their
    workspaces and compiles every variant outside a capture. Run once on the main
    stream at load and once on the graph-capture stream when `graph_capture` is
    entered (akr_runtime.install_capture_hook); the weights are the layer's own,
    the inputs zeros."""
    st = getattr(moe, "_akr_state", None)
    stock_router = getattr(moe, "_akr_stock_router", False)
    stock_down_quant = getattr(moe, "_akr_stock_down_quant", False)
    if st is None and not stock_router and not stock_down_quant:
        return
    dev = torch.device("cuda", torch.accelerator.current_device_index())
    from vllm.config import get_current_vllm_config_or_none

    cfg = get_current_vllm_config_or_none()
    capture_sizes = cfg.compilation_config.cudagraph_capture_sizes if cfg else []
    hi = max_rows() if st is not None else 0
    if st is not None:
        sizes = [m for m in capture_sizes if 1 <= m <= hi]
        sizes = sorted(set(sizes) | {min(16, hi), hi})
        for m in sizes:
            _prewarm_one(moe, m, dev)
    if stock_router:
        router_hi = router_max_rows(moe)
        if router_hi > hi:
            router_sizes = [m for m in capture_sizes if hi < m <= router_hi]
            router_sizes = sorted(set(router_sizes) | {router_hi})
            for m in router_sizes:
                _prewarm_stock_router_one(moe, m, dev)
    if stock_down_quant:
        dq_lo = max(hi + 1, STOCK_DOWN_QUANT_MIN_M)
        dq_hi = down_quant_max_rows(moe)
        if dq_hi >= dq_lo:
            dq_sizes = [m for m in capture_sizes if dq_lo <= m <= dq_hi]
            dq_sizes = sorted(set(dq_sizes) | {dq_hi})
            for m in dq_sizes:
                _prewarm_stock_down_quant_one(moe, m, dev)


def warm_tail(moe) -> None:
    """Dummy calls of the latent tail entries (compile + first launch on zeros,
    collective: every rank at the same point)."""
    st = getattr(moe, "_akr_state", None)
    comm = akr_runtime.latent_comm
    runner = moe.experts
    tail = getattr(runner, "_akr_tail", None)
    if comm is None or tail is None:
        return
    lib = _moe()
    norm_w, up_w, eps = tail
    dev = norm_w.device
    cols = runner._up_proj_shard_size
    hidden, latent = moe.gate.weight.shape[1], moe.moe_hidden_size
    for m in (16, 64):
        shared = torch.zeros(m, hidden, dtype=torch.bfloat16, device=dev)
        view = shared.narrow(1, comm.rank * cols, cols)
        lib.allreduce_latent_rmsnorm_up_proj(
            comm,
            torch.zeros(m, latent, dtype=torch.bfloat16, device=dev),
            norm_w,
            up_w,
            view,
            None,
            eps,
        )
        if st is not None and akr_switch.on("SLOT_FOLD") and m <= SLOT_FOLD_MAX_M:
            cap = lib.moe_sort_capacity(m, weights=st.weights)
            lib.allreduce_slots_rmsnorm_up_proj(
                comm,
                torch.zeros(cap, latent, dtype=torch.bfloat16, device=dev),
                torch.zeros(m * st.topk, dtype=torch.int32, device=dev),
                norm_w,
                up_w,
                view,
                None,
                eps,
            )
    torch.accelerator.synchronize()
