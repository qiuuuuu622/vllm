# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DCP routes the fork adds to the MQA step of `MLAAttention`: decode on a
latent query gathered ahead of the layer, and prefill tokens attending the
all-gathered prefill context with this rank's heads."""

from typing import TYPE_CHECKING, Any, cast

import torch

from vllm.model_executor.layers.attention.mla_projection import concat_query
from vllm.v1.attention.ops.rocm_mla_bmm import apply_output_sigmoid_gate_inplace

if TYPE_CHECKING:
    from vllm.model_executor.layers.attention.mla_attention import (
        MLAAttention,
        MLACommonMetadata,
    )


def prefill_all_gather_widths(
    layer: "MLAAttention",
) -> tuple[tuple[int, torch.dtype], ...]:
    """Row widths the DCP prefill KV gather all-gathers, for the communicators
    that size their buffers from the model's layers."""
    if layer.impl.dcp_world_size <= 1:
        return ()
    workspace = getattr(layer.impl, "dcp_gather_workspace", ())
    return ((workspace[0][0].shape[1], torch.uint8),) if workspace else ()


def forward_mqa_route(
    layer: "MLAAttention",
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    attn_metadata: "MLACommonMetadata",
    output: torch.Tensor,
    output_gate: torch.Tensor | None,
    num_mqa_tokens: int,
    *,
    use_mha: bool,
    shardq: Any,
    mqa_q_prepared: torch.Tensor | None,
    q_dcp_replicated: torch.Tensor | None,
) -> bool:
    """Write the leading `num_mqa_tokens` rows of `output` on a fork DCP route
    of this step, if it has one; False leaves them to the stock MQA path."""
    # The prefill gather needs the step's own MQA query of every token.
    own_query = (
        not use_mha
        and shardq is None
        and mqa_q_prepared is None
        and q_dcp_replicated is None
    )
    dcp_gather = _prefill_gather(layer, attn_metadata, num_mqa_tokens, own_query)
    # Consumed every pass, so a query left from one pass never reaches another.
    decode_q = layer.projection.take_decode_query(num_mqa_tokens)
    if num_mqa_tokens == 0:
        return False
    if decode_q is not None:
        mqa_output = output[:num_mqa_tokens]
        _forward_gathered_query(
            layer, decode_q, kv_cache, attn_metadata, mqa_output, output_gate
        )
        return True
    if dcp_gather is None:
        return False
    route = (
        _forward_mixed_prefill_gather
        if dcp_gather.num_decode_tokens > 0
        else _forward_prefill_gather
    )
    route(
        layer,
        q,
        kv_cache,
        attn_metadata,
        dcp_gather,
        output,
        output_gate,
        num_mqa_tokens,
    )
    return True


def _prefill_gather(
    layer: "MLAAttention",
    attn_metadata: "MLACommonMetadata",
    num_mqa_tokens: int,
    own_query: bool,
) -> Any:
    """The DCP prefill gather of this step, if its prefill tokens attend the
    all-gathered prefill context with this rank's heads (no query all-gather,
    no LSE combine for them)."""
    if layer.impl.dcp_world_size <= 1 or layer.use_pcp or not own_query:
        return None
    dcp_gather = getattr(attn_metadata, "dcp_prefill_gather", None)
    if dcp_gather is not None and dcp_gather.num_decode_tokens >= num_mqa_tokens:
        return None
    return dcp_gather


def _local_query(
    layer: "MLAAttention", q: torch.Tensor, attn_metadata: "MLACommonMetadata"
) -> torch.Tensor:
    """The concatenated MQA query of this rank's heads (no DCP gather)."""
    mqa_q = layer._prepare_mqa_query(
        q,
        qrep_decode=False,
        fused_q_heads=layer._fused_decode_query_heads(attn_metadata),
        gather_query=True,
        gather_dcp_query=False,
    )
    return concat_query(mqa_q) if isinstance(mqa_q, tuple) else mqa_q


def _forward_prefill_gather(
    layer: "MLAAttention",
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    attn_metadata: "MLACommonMetadata",
    dcp_gather: Any,
    output: torch.Tensor,
    output_gate: torch.Tensor | None,
    num_mqa_tokens: int,
) -> None:
    """Prefill tokens only: local heads over the gathered prefill KV."""
    mqa_q = _local_query(layer, q[:num_mqa_tokens], attn_metadata)
    if not layer.impl.is_sparse:
        assert attn_metadata.decode is not None
    attn_out = cast(Any, layer.impl).forward_mqa_dcp_gathered(
        mqa_q, kv_cache, attn_metadata, dcp_gather, layer
    )
    del mqa_q
    _v_up_proj_gated(layer, attn_out, output, output_gate, 0, num_mqa_tokens)


def _forward_mixed_prefill_gather(
    layer: "MLAAttention",
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    attn_metadata: "MLACommonMetadata",
    dcp_gather: Any,
    output: torch.Tensor,
    output_gate: torch.Tensor | None,
    num_mqa_tokens: int,
) -> None:
    """Split a mixed DCP step into decode MQA + prefill gathered-KV MQA.

    Leading decode tokens keep the small DCP query-gather + LSE-combine
    path, while trailing prefill tokens attend the gathered prefill KV
    workspace with local heads (avoiding gigabyte-scale query all-gather
    and all-to-all combine on mixed batches).
    """
    dcp_manager = layer.dcp_manager
    assert dcp_manager is not None
    assert dcp_manager.query_gather is not None
    n_dec = int(dcp_gather.num_decode_tokens)
    assert 0 < n_dec < num_mqa_tokens
    mqa_q = _local_query(layer, q[:num_mqa_tokens], attn_metadata)
    impl = cast(Any, layer.impl)

    # 1. Decode slice: gather only decode query tokens and combine via DCP.
    dec_q = dcp_manager.query_gather(mqa_q[:n_dec])
    dec_out, dec_lse = impl.forward_mqa(dec_q, kv_cache, attn_metadata, layer)
    del dec_q
    assert dec_lse is not None
    dec_seq_lens = _decode_seq_lens(attn_metadata)
    dec_qsl = attn_metadata.query_start_loc[: attn_metadata.num_decodes + 1]
    has_mla_lora = hasattr(layer.kv_b_proj, "apply_mla_absorbed_kv_b_lora")
    if layer.W_UV_dcp is not None and not has_mla_lora:
        assert dcp_manager.v_up_proj_combine is not None
        dcp_manager.v_up_proj_combine(
            dec_out,
            dec_lse,
            layer.W_UV_dcp,
            output[:n_dec],
            seq_lens=dec_seq_lens,
            query_start_loc=dec_qsl,
        )
        if output_gate is not None:
            apply_output_sigmoid_gate_inplace(output[:n_dec], output_gate[:n_dec])
    else:
        dec_out = dcp_manager.combine(
            dec_out, dec_lse, seq_lens=dec_seq_lens, query_start_loc=dec_qsl
        )
        _v_up_proj_gated(layer, dec_out, output, output_gate, 0, n_dec)
    del dec_out, dec_lse

    # 2. Prefill slice: local heads over gathered prefill KV (no query gather).
    prefill_out = impl.forward_mqa_dcp_gathered(
        mqa_q[n_dec:], kv_cache, attn_metadata, dcp_gather, layer
    )
    del mqa_q
    _v_up_proj_gated(layer, prefill_out, output, output_gate, n_dec, num_mqa_tokens)


def _forward_gathered_query(
    layer: "MLAAttention",
    mqa_q: torch.Tensor,
    kv_cache: torch.Tensor,
    attn_metadata: "MLACommonMetadata",
    mqa_output_slice: torch.Tensor,
    output_gate: torch.Tensor | None,
) -> None:
    """DCP decode on a latent query the projection gathered ahead of the
    layer: sparse MLA, then the DCP combine (+ W_UV) into `mqa_output_slice`."""
    dcp_manager = layer.dcp_manager
    assert dcp_manager is not None
    attn_out, lse = layer.impl.forward_mqa(  # type: ignore[attr-defined]
        mqa_q, kv_cache, attn_metadata, layer
    )
    del mqa_q
    assert lse is not None
    seq_lens = _decode_seq_lens(attn_metadata)
    query_start_loc = attn_metadata.query_start_loc[: attn_metadata.num_decodes + 1]
    num_rows = mqa_output_slice.shape[0]
    gate = output_gate[:num_rows] if output_gate is not None else None
    if layer.projection.v_up_proj_combine(
        layer, attn_out, lse, mqa_output_slice, seq_lens, query_start_loc
    ):
        gate_applied = False
    else:
        attn_out = dcp_manager.combine(
            attn_out, lse, seq_lens=seq_lens, query_start_loc=query_start_loc
        )
        gate_applied = layer._v_up_proj(
            attn_out, out=mqa_output_slice, output_gate=gate
        )
    if gate is not None and not gate_applied:
        apply_output_sigmoid_gate_inplace(mqa_output_slice, gate)


def _v_up_proj_gated(
    layer: "MLAAttention",
    attn_out: torch.Tensor,
    output: torch.Tensor,
    output_gate: torch.Tensor | None,
    start: int,
    end: int,
) -> None:
    """W_UV of `attn_out` into rows [start, end) of `output`, then their
    sigmoid output gate unless the up-projection kernel applied it (it
    cannot with kv_b_proj adapters)."""
    out = output[start:end]
    gate = None if output_gate is None else output_gate[start:end]
    fuse_gate = not hasattr(layer.kv_b_proj, "apply_mla_absorbed_kv_b_lora")
    gate_applied = layer._v_up_proj(
        attn_out, out=out, output_gate=gate if fuse_gate else None
    )
    if gate is not None and not gate_applied:
        apply_output_sigmoid_gate_inplace(out, gate)


def _seq_lens(attn_metadata: Any) -> torch.Tensor:
    # The metadata of a sparse / DCP MLA step carries the request lengths.
    return attn_metadata.seq_lens


def _decode_seq_lens(attn_metadata: "MLACommonMetadata") -> torch.Tensor:
    decode = attn_metadata.decode
    if decode is not None:
        return decode.seq_lens
    return _seq_lens(attn_metadata)[: attn_metadata.num_decodes]
