# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DBO hand-offs and the attention-free KV cache write the fork adds to
`MLAAttention`."""

import functools
from typing import TYPE_CHECKING, cast

import torch

from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.attention.kv_transfer_utils import (
    maybe_transfer_kv_layer,
)
from vllm.utils.torch_utils import LayerNameType, _resolve_layer_name
from vllm.v1.attention.ops.shardq import shardq_exchange_handoff
from vllm.v1.worker.ubatching import dbo_handoff_slot

if TYPE_CHECKING:
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention


def dcp_handoff_slot(forward_impl):
    """Under DBO a microbatch that attends without a DCP attention collective
    (an MHA prefill, an empty slice) still takes the layer's hand-off."""

    @functools.wraps(forward_impl)
    def wrapper(self, *args, **kwargs):
        with dbo_handoff_slot(self.impl.dcp_world_size > 1 and not self.use_pcp):
            return forward_impl(self, *args, **kwargs)

    return wrapper


def finish_shardq_handoffs(layer: "MLAAttention", exchanged: bool) -> None:
    """Under DBO a microbatch that ran a ShardQ layer without the two ShardQ
    exchanges still takes their hand-offs."""
    if layer.use_shardq and not exchanged:
        for _ in range(2):
            with shardq_exchange_handoff():
                pass


@maybe_transfer_kv_layer
def update_kv_cache_only(
    layer_name: LayerNameType,
    kv_c_normed: torch.Tensor,
    k_pe: torch.Tensor,
) -> None:
    """Write a layer's KV cache entries (with the KV connector hooks) without
    running attention."""
    resolved_name = _resolve_layer_name(layer_name)
    attn_metadata, attn_layer, kv_cache, layer_slot_mapping = get_attention_context(
        resolved_name
    )
    layer = cast("MLAAttention", attn_layer)
    layer.prepare_kv_cache_update(attn_metadata)
    if layer.kv_sharing_target_layer_name is None and layer_slot_mapping is not None:
        layer.update_kv_cache(
            kv_c_normed,
            k_pe,
            kv_cache,
            layer_slot_mapping,
            attn_metadata,
            layer.kv_cache_dtype,
            cast(torch.Tensor, layer._k_scale),
        )
    if layer.hisparse_cache is not None:
        layer.hisparse_cache.finish_kv_update()
