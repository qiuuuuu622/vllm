# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fork steps on the W_UK / W_UV path of `MLAAttention`.

The decode (MQA) path absorbs W_UK into the query (q_nope -> latent) and
applies W_UV to the latent attention output (latent -> value heads).
`MLAAttention` keeps the stock code for every weight format (BF16, AITER
FP8 / MXFP4, AMX) and calls the layer's `MLAProjection` at its edges:

| hook                                | stock code it extends             |
| ----------------------------------- | --------------------------------- |
| `restore_weights`, `rotate_latent`, | `process_weights_after_loading`   |
| `after_weights`                     |                                   |
| `absorb_query`                      | `_prepare_mqa_query`, BF16 branch |
| `gated_v_up_proj`                   | `_v_up_proj`                      |
| `kv_cache_written`,                 | `update_kv_cache`, DCP decode of  |
| `take_decode_query`,                | `forward_impl`                    |
| `v_up_proj_combine`                 |                                   |

`MLAAttention` builds the projection at construction, by default with
`select_mla_projection` over `MLA_PROJECTIONS`; a model passes a
`projection_factory` to wrap it (Kimi-K3.1 DSA on ROCm: `AkrProjection`).
"""

from collections.abc import Callable
from typing import TYPE_CHECKING

from vllm.model_executor.layers.attention.mla_projection.base import (
    MLAProjection,
    concat_query,
)
from vllm.model_executor.layers.attention.mla_projection.rocm import (
    RocmBf16Projection,
    mla_bmm,
)
from vllm.model_executor.layers.attention.mla_projection.sm120_mxfp8 import (
    Sm120Mxfp8Projection,
)

if TYPE_CHECKING:
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention

# Builds a layer's projection at the end of `MLAAttention.__init__`.
MLAProjectionFactory = Callable[["MLAAttention"], MLAProjection]

# The first projection that applies to a layer serves it.
MLA_PROJECTIONS: tuple[type[MLAProjection], ...] = (
    RocmBf16Projection,
    Sm120Mxfp8Projection,
    MLAProjection,
)


def select_mla_projection(layer: "MLAAttention") -> MLAProjection:
    """The registered projection for `layer`'s platform and weight format."""
    return next(cls() for cls in MLA_PROJECTIONS if cls.applies(layer))


__all__ = [
    "MLA_PROJECTIONS",
    "MLAProjection",
    "MLAProjectionFactory",
    "RocmBf16Projection",
    "Sm120Mxfp8Projection",
    "concat_query",
    "mla_bmm",
    "select_mla_projection",
]
