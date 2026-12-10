# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The amd_kernels `kda` route: the K3 KDA spec-verify decode step (f_b GEMM + causal
conv + delta-rule recurrence + gated RMSNorm) as one launch, entry
`attention/kda_common.kda_decode_fb_gate_spec`.

Replaces, on a spec-only decode batch, `kimi_k3_kda_fb_proj` / `f_b_proj`
(KimiK3DeltaAttention.forward) and AITER `kda_fused_recurrent_spec_decode`
(KimiK3DeltaAttention._forward). A call the entry's
`kda_decode_fb_gate_spec_unsupported_reason` rejects keeps the stock chain: the caller
then computes g1 itself.
Sub-switch: VLLM_KIMI_AKR_KDA_DECODE=0 turns it off.
"""

import inspect
import os
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.models.kimi_k3.amd import akr_config, akr_switch

logger = init_logger(__name__)

KDA_IN_PROJ_MAX_M = 320


def _lib():
    from amd_kernels.attention import kda_common

    return kda_common


def layer_unsupported_reason(layer) -> str | None:
    """None when this KDA layer can run the kernel (static properties), else why not."""
    lib = _lib()
    if not lib.available():
        return "needs gfx950 with FlyDSL"
    key = (layer.local_num_heads, layer.head_dim)
    if key not in lib.kda_decode_fb_gate_spec_shapes():
        return f"no kda_decode_fb_gate_spec for (heads, head_dim)={key}"
    if layer.conv_size != 4:
        return f"needs conv width 4 (got {layer.conv_size})"
    if layer.decode_conv1d_weight is None:
        return "no width-major decode conv weight"
    if layer.gate_lower_bound is None:
        return "needs the safe-gate lower bound"
    if not getattr(layer, "use_full_rank_gate", True):
        return "needs the full-rank gate"
    return None


def setup(layer) -> bool:
    """Whether `layer` (KimiK3DeltaAttention) runs the route; call once at
    construction."""
    if not akr_switch.on("KDA_DECODE"):
        return False
    if akr_config.unsupported_reason("kda", layer_unsupported_reason(layer)):
        return False
    logger.info_once(
        "amd_kernels kda: spec decode runs on kda_common.kda_decode_fb_gate_spec"
    )
    return True


def pad_spec_state_indices(
    spec_state_indices: torch.Tensor,
    n_seq: int | None = None,
) -> torch.Tensor:
    """Ensure trailing storage past the last row for amd_kernels' 16-byte loads.

    ``kda_decode_fb_gate_spec`` reads each sequence's ``t`` state indices with
    unbounded ``vec_width=4`` (16-byte) scalar buffer loads. When ``t % 4 != 0``
    and ``spec_state_indices`` has exact-sized backing storage (for example, a
    mixed-batch ``index_select`` of shape ``(51, 5)``), the final sequence's
    last load reads up to 12 bytes past the tensor end, causing a GPU memory
    access fault whenever that allocation sits at a 2 MiB HIP segment boundary.
    """
    rows = spec_state_indices.shape[0] if n_seq is None else n_seq
    idx = spec_state_indices[:rows]
    if rows <= 0 or idx.dim() != 2:
        return idx
    cols = idx.shape[1]
    if cols <= 0:
        return idx
    need_elems = (
        idx.storage_offset() + (rows - 1) * idx.stride(0) + ((cols + 3) // 4) * 4
    )
    if need_elems * idx.element_size() <= idx.untyped_storage().nbytes():
        return idx
    extra_rows = (3 + cols - 1) // cols
    padded = torch.empty((rows + extra_rows, cols), dtype=idx.dtype, device=idx.device)
    padded[:rows].copy_(idx)
    return padded[:rows]


def deferred_supported() -> bool:
    """Live-probe whether installed amd_kernels supports deferred RecoverSSM."""
    try:
        lib = _lib()
    except Exception:
        return False
    if not lib.available():
        return False
    params = inspect.signature(lib.kda_decode_fb_gate_spec).parameters
    return all(
        name in params for name in ("correction", "key_gate", "record_rows", "pending")
    )


def run(
    layer,
    proj: torch.Tensor,
    conv_state: torch.Tensor,
    recurrent_state: torch.Tensor,
    m,
    num_accepted_tokens: torch.Tensor | None,
    core_attn_out: torch.Tensor,
    spec_slice: slice | None = None,
    deferred: Any = None,
) -> bool:
    """Run the kernel for a spec-decode batch (or the contiguous spec slice of a
    mixed batch when `spec_slice` is provided); False (nothing launched) when this
    call does not fit it. `proj` is the fused in_proj output [rows, >= 6288]
    (q|k|v|gate|f_a|beta); the results land in `core_attn_out` [1, rows, 12, 128]
    (gate, norm and all) and the conv / recurrent states in place.

    When `deferred` is provided (ROCm RecoverSSM deferred mode), uses the single
    canonical slot `spec_state_indices[:, :1]` and passes compact recovery
    records (`correction`, `key_gate`), `record_rows`, and `pending`."""
    spec_state_indices = m.spec_state_indices_tensor
    spec_cu = m.spec_query_start_loc
    n_seq = m.num_spec_decodes
    if spec_state_indices is None or spec_cu is None or n_seq <= 0:
        return False
    if deferred is None and num_accepted_tokens is None:
        return False
    lib = _lib()
    if spec_slice is None:
        n_rows = m.num_actual_tokens
        proj_slice = proj[:n_rows]
        out_slice = core_attn_out[0, :n_rows]
    else:
        n_rows = m.num_spec_decode_tokens
        if (
            spec_slice.step not in (None, 1)
            or spec_slice.start is None
            or spec_slice.stop is None
            or spec_slice.start < 0
            or spec_slice.stop - spec_slice.start != n_rows
            or n_rows <= 0
            or spec_slice.stop > proj.shape[0]
            or spec_slice.stop > core_attn_out.shape[1]
        ):
            return False
        proj_slice = proj[spec_slice]
        out_slice = core_attn_out[0, spec_slice]
    if deferred is not None:
        records = getattr(layer, "recoverssm_records", None)
        if records is None or not deferred_supported():
            return False
        t = records.correction.shape[2]
        uniform = m.uniform_spec_sequence_length == t and n_rows == n_seq * t
        acc_arg = (
            num_accepted_tokens[:n_seq] if num_accepted_tokens is not None else None
        )
        args = (
            proj_slice,
            layer.f_b_proj.weight,
            layer.A_log,
            layer.dt_bias,
            layer.gate_lower_bound,
            layer.decode_conv1d_weight,
            conv_state,
            recurrent_state,
            spec_cu[: n_seq + 1],
            spec_state_indices[:n_seq, :1],
            acc_arg,
            layer.o_norm.weight,
            layer.o_norm.eps,
            out_slice,
        )
        kwargs = {
            "uniform": uniform,
            "correction": records.correction,
            "key_gate": records.key_gate,
            "record_rows": deferred.record_rows[:n_seq],
            "pending": deferred.pending,
        }
        reason = lib.kda_decode_fb_gate_spec_unsupported_reason(*args, **kwargs)
        if akr_config.call_unsupported("kda", reason):
            return False
        lib.kda_decode_fb_gate_spec(*args, **kwargs)
        return True
    assert num_accepted_tokens is not None
    t = spec_state_indices.shape[1]
    uniform = m.uniform_spec_sequence_length == t and n_rows == n_seq * t
    args = (
        proj_slice,  # (graph padding rows past the step's tokens are not read)
        layer.f_b_proj.weight,
        layer.A_log,
        layer.dt_bias,
        layer.gate_lower_bound,
        layer.decode_conv1d_weight,
        conv_state,
        recurrent_state,
        spec_cu[: n_seq + 1],
        pad_spec_state_indices(spec_state_indices, n_seq),
        num_accepted_tokens[:n_seq],
        layer.o_norm.weight,
        layer.o_norm.eps,
        out_slice,
    )
    reason = lib.kda_decode_fb_gate_spec_unsupported_reason(*args, uniform=uniform)
    if akr_config.call_unsupported("kda", reason):
        return False
    lib.kda_decode_fb_gate_spec(*args, uniform=uniform)
    return True


def warm_up(layer, tokens_per_seq: int) -> None:
    """Compile the kernel variants a spec decode step of `tokens_per_seq` rows per
    request can take (uniform / ragged) and launch each once on a padding sequence
    (state slot 0: nothing is read or written), outside any CUDA graph capture."""
    if not 1 <= tokens_per_seq <= 8:
        return
    lib = _lib()
    dev = layer.decode_conv1d_weight.device
    t = tokens_per_seq
    h, d = layer.local_num_heads, layer.head_dim
    rows, ncols = t, 6288 + (-6288 % 16)
    proj = torch.zeros(rows, ncols, dtype=torch.bfloat16, device=dev)
    conv = torch.zeros(2, t + 2, 3 * h * d, dtype=torch.bfloat16, device=dev).transpose(
        -1, -2
    )
    state = torch.zeros(2, h, d, d, dtype=torch.float32, device=dev)
    acc = torch.ones(1, dtype=torch.int32, device=dev)
    cu = torch.tensor([0, t], dtype=torch.int32, device=dev)
    out = torch.empty(rows, h, d, dtype=torch.bfloat16, device=dev)
    if getattr(layer, "use_recoverssm", False):
        if not (
            getattr(layer, "use_deferred_recoverssm", False) and deferred_supported()
        ):
            return
        idx = torch.zeros(1, 1, dtype=torch.int32, device=dev)
        corr = torch.zeros(1, h, t, d, dtype=torch.float32, device=dev)
        kg = torch.zeros(1, h, t, 2 * d, dtype=torch.bfloat16, device=dev)
        rec = torch.full((1,), -1, dtype=torch.int32, device=dev)
        pend = torch.zeros(1, dtype=torch.int32, device=dev)
        for uniform in (False, True):
            lib.kda_decode_fb_gate_spec(
                proj,
                layer.f_b_proj.weight,
                layer.A_log,
                layer.dt_bias,
                layer.gate_lower_bound,
                layer.decode_conv1d_weight,
                conv,
                state,
                cu,
                idx,
                acc,
                layer.o_norm.weight,
                layer.o_norm.eps,
                out,
                uniform=uniform,
                correction=corr,
                key_gate=kg,
                record_rows=rec,
                pending=pend,
            )
        torch.accelerator.synchronize()
        return
    idx = pad_spec_state_indices(torch.zeros(1, t, dtype=torch.int32, device=dev))
    for uniform in (False, True):
        lib.kda_decode_fb_gate_spec(
            proj,
            layer.f_b_proj.weight,
            layer.A_log,
            layer.dt_bias,
            layer.gate_lower_bound,
            layer.decode_conv1d_weight,
            conv,
            state,
            cu,
            idx,
            acc,
            layer.o_norm.weight,
            layer.o_norm.eps,
            out,
            uniform=uniform,
        )
    torch.accelerator.synchronize()


def _in_proj_lib() -> Any | None:
    try:
        from amd_kernels.gemm import bf16_kda_in_proj_n6288_k7168
    except ImportError:
        return None
    return bf16_kda_in_proj_n6288_k7168


def in_proj_min_rows() -> int:
    """Minimum token count routed to `bf16_kda_in_proj_n6288_k7168` (default 1)."""
    raw = os.environ.get("VLLM_KIMI_AKR_KDA_IN_PROJ_MIN_M")
    if raw is None or not raw.strip():
        return 1
    try:
        return max(1, int(raw))
    except ValueError:
        return 1


def in_proj_max_rows(lib: Any | None = None) -> int:
    """Effective row ceiling for `bf16_kda_in_proj_n6288_k7168` (0 disables)."""
    mod = _in_proj_lib() if lib is None else lib
    if mod is None:
        return 0
    live = int(getattr(mod, "MAX_M", KDA_IN_PROJ_MAX_M))
    live = min(KDA_IN_PROJ_MAX_M, live) if live > 0 else 0
    raw = os.environ.get("VLLM_KIMI_AKR_KDA_IN_PROJ_MAX_M")
    if raw is None or not raw.strip():
        return live
    try:
        override = int(raw)
    except ValueError:
        return live
    if override <= 0:
        return 0
    return min(live, override)


def in_proj_variant(lib: Any | None = None) -> str:
    """Variant (`auto`, `tn256_s8`, `tn128_s4`) for `bf16_kda_in_proj_n6288_k7168`."""
    raw = os.environ.get("VLLM_KIMI_AKR_KDA_IN_PROJ_VARIANT", "").strip().lower()
    if not raw:
        return "auto"
    mod = _in_proj_lib() if lib is None else lib
    variants = getattr(mod, "VARIANTS", ("auto",)) if mod is not None else ("auto",)
    return raw if raw in variants else "auto"


def in_proj_layer_unsupported_reason(layer: Any) -> str | None:
    """None when `layer.in_proj_qkvgfab` can run split-K KDA in_proj, else why not."""
    lib = _in_proj_lib()
    if lib is None:
        return "amd_kernels missing gemm/bf16_kda_in_proj_n6288_k7168"
    if not lib.available():
        return "needs gfx950 with FlyDSL"
    if in_proj_max_rows(lib) < in_proj_min_rows():
        return "disabled by row range"
    linear = getattr(layer, "in_proj_qkvgfab", None)
    if linear is None:
        return "missing in_proj_qkvgfab"
    if not isinstance(getattr(linear, "quant_method", None), UnquantizedLinearMethod):
        return "in_proj_qkvgfab is quantized"
    if getattr(linear, "bias", None) is not None:
        return "in_proj_qkvgfab has bias"
    if getattr(linear, "gather_output", False):
        return "in_proj_qkvgfab gathers output"
    w = getattr(linear, "weight", None)
    if w is None or not lib.supports(w):
        shape = None if w is None else tuple(w.shape)
        dtype = None if w is None else w.dtype
        return f"in_proj_qkvgfab weight ({shape}, {dtype}) not supported"
    return None


def setup_in_proj(layer: Any) -> bool:
    """Whether `layer` (KimiK3DeltaAttention) runs `bf16_kda_in_proj_n6288_k7168`."""
    if not akr_switch.on("KDA_IN_PROJ"):
        return False
    if akr_config.unsupported_reason("gemm", in_proj_layer_unsupported_reason(layer)):
        return False
    lib = _in_proj_lib()
    logger.info_once(
        "amd_kernels gemm: KDA in_proj runs on bf16_kda_in_proj_n6288_k7168 "
        "(M=%d..%d, variant=%s)",
        in_proj_min_rows(),
        in_proj_max_rows(lib),
        in_proj_variant(lib),
    )
    return True


def run_in_proj(layer: Any, hidden_states: Any) -> torch.Tensor | None:
    """Run row-major split-K BF16 GEMM for `in_proj_qkvgfab` when eligible."""
    if not isinstance(hidden_states, torch.Tensor) or hidden_states.ndim != 2:
        return None
    linear = layer.in_proj_qkvgfab
    # Respect temporary forward overrides (e.g. sequence-parallel pipelined all-gather).
    if "forward" in linear.__dict__:
        return None
    lib = _in_proj_lib()
    if lib is None:
        return None
    m, k = hidden_states.shape
    if not (in_proj_min_rows() <= m <= in_proj_max_rows(lib)):
        return None
    w = linear.weight
    if (
        k != w.shape[1]
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_contiguous()
        or hidden_states.device != w.device
        or not lib.supports(w)
    ):
        return None
    variant = in_proj_variant(lib)
    if variant == "auto":
        return lib.bf16_kda_in_proj_n6288_k7168(hidden_states, w)
    return lib.bf16_kda_in_proj_n6288_k7168(hidden_states, w, variant=variant)


def warm_up_in_proj(layer: Any) -> None:
    """Pre-allocate split-K workspace and compile every band before capture."""
    lib = _in_proj_lib()
    if lib is None:
        return
    w = layer.in_proj_qkvgfab.weight
    if not lib.supports(w):
        return
    cap = in_proj_max_rows(lib)
    lo = in_proj_min_rows()
    if cap < lo:
        return
    lib.prepare(w.device)
    rows = min(16, cap)
    if rows < lo:
        rows = lo
    x = torch.zeros(rows, w.shape[1], dtype=torch.bfloat16, device=w.device)
    variant = in_proj_variant(lib)
    if variant == "auto":
        lib.bf16_kda_in_proj_n6288_k7168(x, w)
    else:
        lib.bf16_kda_in_proj_n6288_k7168(x, w, variant=variant)
    torch.accelerator.synchronize()
