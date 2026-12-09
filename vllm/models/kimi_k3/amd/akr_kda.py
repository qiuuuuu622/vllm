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
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.models.kimi_k3.amd import akr_config, akr_switch

logger = init_logger(__name__)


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
