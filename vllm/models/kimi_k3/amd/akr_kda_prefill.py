# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""amd_kernels KDA prefill (entry `attention/kda_common.kda_prefill`) for
`KimiK3DeltaAttention._forward`.

One call replaces, for the prefill tokens of a layer: the fused qkv causal conv + SiLU,
the gate / beta / q-k L2-norm computation, `chunk_kda_prefill` and the gated RMSNorm
(`self.o_norm`). Route `kda` of `akr_config`, sub-switch `VLLM_KIMI_AKR_KDA_PREFILL`
(default on; `=0` / false / off / no keeps the stock path), and mixed spec+prefill
sub-switch `VLLM_ROCM_KDA_MIXED_PREFILL_AKR` (default on when
`VLLM_KIMI_AKR_KDA_PREFILL` is enabled).

Constraints (any failure falls back to the stock path before anything is written):
- The entry serves the call (`kda_prefill_unsupported_reason`: the (heads, head_dim) of
  the recurrent state, bf16 activations, fp32 state, a row stride of the in_proj output
  divisible by 8, the gate / state / index layouts) and the output destination slice is
  contiguous (required by `gated_norm` on the staged path).
- A mixed non-spec step (length-1 decodes first, then prefills, `spec_sequence_masks is
  None`) needs at least `MIXED_MIN_PREFILL_TOKENS` prefill tokens; below that it takes
  the stock path (see the constant).
- A mixed spec-decode + prefill step (`spec_sequence_masks is not None`) already runs
  the spec slice separately and folds any 1-token non-spec decodes into the prefill
  metadata (`m.num_decodes == 0`), so it has no decode-peel overhead and is not gated by
  `MIXED_MIN_PREFILL_TOKENS`.
Numerics: prefill rounds conv+SiLU and o to bf16 like stock; decode keeps fp32 (about 1
bf16 ulp apart). Mixed non-spec steps (decode-first batch): the length-1 decodes take
the stock `causal_conv1d_update` + packed decode recurrence (+ gated norm); the prefill
sequences take this kernel.
"""

import os

import torch

from vllm.logger import init_logger

from . import akr_config

logger = init_logger(__name__)

_ATTR_W = "_akr_kda_conv_w"
_STEP = "_akr_kda_table"
_SIDX = "_akr_kda_sidx"

# Mixed steps (decodes + prefills, no spec rows) run the decodes as three more stock
# launches (conv update, packed decode, gated norm) ahead of the kernel, while stock
# folds them into its prefill conv; that fixed cost is mostly host time. Speed vs stock
# per layer call (eager, MI355X, the shapes of amd_prefill/check_kda_prefill.py), 1-32
# decodes plus: 1024-5000 prefill tokens 0.73-0.94x, 8192 0.92-1.03x, 10240
# 1.05-1.09x, 12000-16000 1.11-1.33x. Pure prefill steps are 1.2-1.9x faster at every
# size and are not gated.
MIXED_MIN_PREFILL_TOKENS = 10240


def _env_on() -> bool:
    """VLLM_KIMI_AKR_KDA_PREFILL: on unless set to 0/false/off/no/none."""
    v = os.environ.get("VLLM_KIMI_AKR_KDA_PREFILL", "").strip().lower()
    return v not in ("0", "false", "off", "no", "none")


def mixed_prefill_enabled() -> bool:
    """VLLM_ROCM_KDA_MIXED_PREFILL_AKR: on unless set to 0/false/off/no/none.

    Allows `akr_kda_prefill` to run on the prefill slice of a mixed
    spec-decode + prefill batch when `akr_config.on("kda")` and
    `VLLM_KIMI_AKR_KDA_PREFILL` are also enabled.
    """
    v = os.environ.get("VLLM_ROCM_KDA_MIXED_PREFILL_AKR", "").strip().lower()
    return v not in ("0", "false", "off", "no", "none")


def is_supported(m) -> bool:
    """Host-only check before preparing non-spec views for `try_prefill`."""
    return _unsupported(m) is None


def _impl() -> str | None:
    """VLLM_KIMI_AKR_KDA_PREFILL_IMPL: auto (default: the kernel's uses_mega choice),
    mega or staged."""
    v = os.environ.get("VLLM_KIMI_AKR_KDA_PREFILL_IMPL", "auto").strip().lower()
    return v if v in ("mega", "staged") else None


def chunk_counts_of(query_lens_cpu: torch.Tensor, chunk: int = 64) -> list[int]:
    return ((query_lens_cpu + (chunk - 1)) // chunk).tolist()


def attach_chunk_counts(attn_metadata, query_start_loc_cpu: torch.Tensor) -> None:
    """Host chunk counts of the sequences the chunk metadata was built for (metadata
    builder hook)."""
    if attn_metadata.num_prefills <= 0 or attn_metadata.chunk_indices is None:
        return
    lens = query_start_loc_cpu[1:] - query_start_loc_cpu[:-1]
    if attn_metadata.spec_sequence_masks_cpu is not None:
        lens = lens[~attn_metadata.spec_sequence_masks_cpu]
    elif attn_metadata.num_decodes > 0:
        lens = lens[attn_metadata.num_decodes :]
    attn_metadata.akr_chunk_counts = chunk_counts_of(lens)


def _unsupported(m) -> str | None:
    if not akr_config.on("kda") or not _env_on():
        return "off"
    if m.spec_sequence_masks is not None:
        if not mixed_prefill_enabled():
            return "mixed spec off"
        if m.num_decodes > 0 or m.num_decode_tokens > 0:
            return "mixed spec with decodes"
    if m.num_decodes > 0 and m.num_prefill_tokens < MIXED_MIN_PREFILL_TOKENS:
        return "short mixed"
    chunk_counts = getattr(m, "akr_chunk_counts", None)
    if chunk_counts is None or m.chunk_indices is None or m.chunk_offsets is None:
        return "no chunk counts"
    if not chunk_counts or sum(chunk_counts) <= 0:
        return "no chunks"
    return None


def _conv_weight(layer) -> torch.Tensor:
    w = getattr(layer, _ATTR_W, None)
    if w is None:
        w = (
            layer.conv1d.weight.detach()
            .view(3, layer.local_projection_size, layer.conv_size)
            .transpose(1, 2)
            .contiguous()
            .float()
        )
        setattr(layer, _ATTR_W, w)
    return w


def _state_indices(m) -> torch.Tensor | None:
    """`prefill_state_indices` with unit stride, once per step: the builder's is the
    column view `block_table[:, 0]` (row stride 1 + speculative blocks)."""
    s = getattr(m, _SIDX, None)
    if s is None:
        s = m.prefill_state_indices
        if s is not None:
            s = s.contiguous()
        setattr(m, _SIDX, s)
    return s


def _table(m, prefill_state_indices, prefill_has_initial_state, cu, state_cache):
    from amd_kernels.attention.kda_common import kda_prefill_chunk_table

    t = getattr(m, _STEP, None)
    if t is None:
        t = kda_prefill_chunk_table(
            cu,
            m.chunk_indices,
            prefill_state_indices,
            prefill_has_initial_state,
            state_cache=state_cache,
        )
        setattr(m, _STEP, t)
    return t


def try_prefill(
    layer,
    m,
    mixed_qkv_ns: torch.Tensor,
    g1_ns: torch.Tensor,
    beta_ns: torch.Tensor,
    g2_ns: torch.Tensor,
    conv_state: torch.Tensor,
    recurrent_state: torch.Tensor,
    out_ns: torch.Tensor,
    num_actual_tokens: int | None = None,
) -> bool:
    """Run the non-spec part (decode-first decodes + prefills, or the prefill
    slice of a mixed spec-decode batch) of a layer. Writes already gated-normed
    outputs into `out_ns[:, :n_ns]` (where `n_ns` is `mixed_qkv_ns.shape[0]` or
    `num_actual_tokens` when provided). Returns False, touching nothing, when
    the stock path must run."""
    if _unsupported(m) is not None:
        return False
    if layer.gate_lower_bound is None:
        return False
    try:
        from amd_kernels.attention.kda_common import (
            kda_prefill,
            kda_prefill_unsupported_reason,
        )
    except ImportError:
        return False

    is_spec_mixed = m.spec_sequence_masks is not None
    nd = 0 if is_spec_mixed else m.num_decodes
    nd_tok = 0 if is_spec_mixed else m.num_decode_tokens
    n_ns = mixed_qkv_ns.shape[0] if num_actual_tokens is None else num_actual_tokens
    if (
        nd_tok < 0
        or n_ns <= nd_tok
        or mixed_qkv_ns.shape[0] < n_ns
        or g1_ns.shape[1] < n_ns
        or beta_ns.shape[1] < n_ns
        or g2_ns.shape[0] < n_ns
        or out_ns.shape[1] < n_ns
    ):
        return False
    if is_spec_mixed and n_ns != m.num_prefill_tokens:
        return False
    if nd > 0 and (
        m.non_spec_state_indices_tensor is None
        or m.non_spec_state_indices_tensor.numel() < nd
    ):
        return False

    cu = m.prefill_query_start_loc
    sidx = _state_indices(m)
    has = m.prefill_has_initial_state
    if cu is None or sidx is None or has is None:
        return False
    n_seqs = cu.numel() - 1
    if n_seqs < 1 or m.chunk_offsets.numel() < n_seqs + 1:
        return False
    if m.chunk_indices.shape[0] != sum(m.akr_chunk_counts):
        return False
    if (
        m.prefill_query_start_loc_cpu is not None
        and m.prefill_query_start_loc_cpu.numel() > 0
    ):
        cu_last = int(m.prefill_query_start_loc_cpu[-1].item())
        if is_spec_mixed and cu_last != n_ns:
            return False
        if cu_last > n_ns - nd_tok:
            return False

    out_prefill = out_ns[0, nd_tok:n_ns]
    if not out_prefill.is_contiguous():
        return False

    checkpoint = getattr(m, "checkpoint", None)
    ck: dict[str, object] = {}
    if checkpoint is not None:
        if (
            checkpoint.checkpoint_offsets.numel() < n_seqs
            or checkpoint.state_indices.numel() < n_seqs
        ):
            return False
        if checkpoint.offsets is not None and any(
            o < 0 or o % 64 != 0 for o in checkpoint.offsets
        ):
            return False
        ck = dict(
            checkpoint_state=recurrent_state,
            checkpoint_offsets=checkpoint.checkpoint_offsets,
            checkpoint_rows=checkpoint.state_indices,
        )

    mixed_prefill = mixed_qkv_ns[nd_tok:n_ns]
    args = (
        mixed_prefill,
        g1_ns[0, nd_tok:n_ns],
        beta_ns[0, nd_tok:n_ns],
        g2_ns[nd_tok:n_ns],
        layer.A_log,
        layer.dt_bias,
        _conv_weight(layer),
        conv_state,
        recurrent_state,
        sidx,
        has,
        cu,
        m.chunk_indices,
        m.chunk_offsets,
        layer.o_norm.weight,
        layer.o_norm.eps,
        out_prefill,
        layer.gate_lower_bound,
    )
    kw = dict(chunk_counts=m.akr_chunk_counts, impl=_impl(), **ck)
    if akr_config.call_unsupported("kda", kda_prefill_unsupported_reason(*args, **kw)):
        return False

    if nd:
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
            causal_conv1d_update,
        )
        from vllm.models.kimi_k3.amd.ops.third_party.kda import (
            fused_recurrent_kda_packed_decode,
        )

        idx = m.non_spec_state_indices_tensor[:nd]
        conv_weights = layer.conv1d.weight.view(
            layer.conv1d.weight.size(0), layer.conv1d.weight.size(2)
        )
        dec_in = mixed_qkv_ns[:nd_tok]
        conv_out = torch.empty_like(dec_in)
        dec_in = causal_conv1d_update(
            dec_in,
            conv_state,
            conv_weights,
            layer.conv1d.bias,
            activation="silu",
            conv_state_indices=idx,
            validate_data=True,
            out=conv_out,
        )
        dec_out, _ = fused_recurrent_kda_packed_decode(
            mixed_qkv=dec_in,
            raw_g=g1_ns[:, :nd_tok],
            raw_beta=beta_ns[:, :nd_tok],
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            lower_bound=layer.gate_lower_bound,
            initial_state=recurrent_state,
            state_indices=idx,
        )
        out_ns[0, :nd_tok] = dec_out[0, :nd_tok]
        out_ns[:, :nd_tok] = layer.o_norm(out_ns[:, :nd_tok], g2_ns[:nd_tok])

    kda_prefill(*args, table=_table(m, sidx, has, cu, recurrent_state), **kw)
    if checkpoint is not None:
        # conv_state is final (post-conv) exactly as when stock exports after its conv
        # launch.
        layer._checkpoint_exporter.export(
            checkpoint,
            raw_qkv=mixed_prefill,
            conv_state=conv_state,
            cu_seqlens=cu,
        )
    return True
