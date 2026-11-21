# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The FP8 GEMV (`cute_dsl/fp8_gemv.py`) beside a linear layer's own kernel.

A layer whose MXFP8 weight the GEMV takes keeps a GEMV-packed copy of it
(`N x K` bytes, taken from the KV cache) and runs decode steps of a few rows
on the GEMV, larger steps on its own kernel. The choice depends on the row
count, so it is made at run time in a custom op, which compiled graphs keep
whole.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from vllm.utils.torch_utils import direct_register_custom_op, eager_bypass_custom_op

# A work split `(warps_n, warps_k, groups)`, None for `default_config`.
Split = tuple[int, int, int] | None
# The layer's own kernel: `(layer, x [M, K], bias) -> [M, N]`, without bias.
Fallback = Callable[[torch.nn.Module, torch.Tensor, None], torch.Tensor]


@dataclass(frozen=True)
class DecodeGemvPolicy:
    """Which steps of which weights run on the GEMV.

    `splits` maps a weight shape `(N, K)` to `(most rows, split)` bounds in
    increasing rows; rows past a shape's last bound stay on the layer's own
    kernel.
    """

    max_rows: int
    max_weight_bytes: int | None = None
    splits: dict[tuple[int, int], tuple[tuple[int, Split], ...]] = field(
        default_factory=dict
    )


# RTX PRO 6000 against b12x, graph replay, per call: wq_b 7.1 -> 3.3 us at
# 6 rows and 8.6 -> 5.3 us at 24, a 576 x 5120 weight 5.2 -> 3.1 us at 6.
# Larger weights keep b12x alone: it streams them near full bandwidth (a
# 157 MB weight at 1.4 TB/s). The splits beat `default_config` on SM12x; past
# their last bound b12x is faster (1792 x 5120: 10.9 vs 11.6 us at 24 rows).
SM12X_DECODE_GEMV = DecodeGemvPolicy(
    max_rows=24,
    max_weight_bytes=32 << 20,
    splits={
        (1792, 5120): ((6, (2, 4, 8)), (12, (4, 4, 8))),
        (576, 5120): ((6, (2, 2, 10)), (12, (2, 4, 4)), (24, None)),
    },
)


@dataclass
class _DecodeGemv:
    """A layer's packed copy, its own ticket counters (projections of one
    layer can run on several streams at once) and its policy."""

    blocks: torch.Tensor
    factors: torch.Tensor
    counters: torch.Tensor
    policy: DecodeGemvPolicy
    fallback: Fallback
    layer: weakref.ref[torch.nn.Module]
    # The custom op's argument: this copy's slot in `_GEMVS`.
    index: int

    @property
    def out_features(self) -> int:
        from .cute_dsl.fp8_gemv import TILE_ROWS

        return self.blocks.shape[0] * TILE_ROWS

    def split(self, x: torch.Tensor) -> tuple[bool, Split]:
        """Whether the GEMV takes the step `x`, and its split."""
        rows = x.shape[0]
        if not (
            0 < rows <= self.policy.max_rows
            and x.dtype == torch.bfloat16
            and x.stride(1) == 1
            and x.stride(0) % 8 == 0
            and x.data_ptr() % 16 == 0
        ):
            return False, None
        bounds = self.policy.splits.get((self.out_features, x.shape[1]))
        if bounds is None:
            return True, None
        for max_rows, split in bounds:
            if rows <= max_rows:
                return True, split
        return False, None

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        from .cute_dsl.fp8_gemv import GemvConfig, mxfp8_gemv

        takes, split = self.split(x)
        if takes:
            config = None if split is None else GemvConfig(*split)
            return mxfp8_gemv(
                x, self.blocks, self.factors, config=config, counters=self.counters
            )
        layer = self.layer()
        assert layer is not None
        return self.fallback(layer, x, None)


# The layers' copies, by `_DecodeGemv.index`; each layer holds its own.
_GEMVS: list[weakref.ref[_DecodeGemv]] = []


def pack_mxfp8_weight(
    weight: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The GEMV's copy of an MXFP8 weight `[N, K]` with row-expanded UE8M0
    scales `[N, K / 32]`, or None for a weight it cannot take: a shape that
    is not whole 32 x 32 blocks, scales that differ within a block's rows, or
    a scale above `2^7`."""
    from .cute_dsl.fp8_gemv import GROUP, MAX_SCALE_CODE, pack_weight

    n, k = weight.shape
    if weight.element_size() != 1 or n % GROUP or k % GROUP:
        return None
    codes = scales[:n, : k // GROUP].contiguous().view(torch.uint8)
    blocks = codes.view(n // GROUP, GROUP, k // GROUP)
    if not torch.equal(blocks, blocks[:, :1].expand_as(blocks)):
        return None
    if int(codes.max()) > MAX_SCALE_CODE:
        return None
    return pack_weight(weight, codes)


def attach_decode_gemv(
    layer: torch.nn.Module,
    weight: torch.Tensor,
    scales: torch.Tensor,
    policy: DecodeGemvPolicy,
    fallback: Fallback,
) -> None:
    """Give `layer` the GEMV for its MXFP8 weight, if the GEMV takes it. Call
    at load, before the layer's kernel converts or drops the weight. A reload
    writes the new weights into the first copy, which captured CUDA graphs
    read by its address."""
    if not weight.is_cuda:
        return
    packed = None
    if policy.max_weight_bytes is None or weight.nbytes <= policy.max_weight_bytes:
        packed = pack_mxfp8_weight(weight, scales)
    gemv: _DecodeGemv | None = getattr(layer, "decode_gemv", None)
    if gemv is not None:
        if packed is None:
            raise RuntimeError("reloaded MXFP8 weights no longer fit the FP8 GEMV")
        gemv.blocks.copy_(packed[0])
        gemv.factors.copy_(packed[1])
    elif packed is not None:
        blocks, factors = packed
        counters = torch.zeros(blocks.shape[0], dtype=torch.int32, device=blocks.device)
        gemv = _DecodeGemv(
            blocks, factors, counters, policy, fallback, weakref.ref(layer), len(_GEMVS)
        )
        _GEMVS.append(weakref.ref(gemv))
        layer.decode_gemv = gemv


def apply_decode_gemv(layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    """`x . W^T` (no bias) on the GEMV for steps it takes and on the layer's
    own kernel otherwise, or None for a layer without the GEMV."""
    gemv: _DecodeGemv | None = getattr(layer, "decode_gemv", None)
    if gemv is None:
        return None
    out = _decode_gemv_linear(x.reshape(-1, x.shape[-1]), gemv.index)
    return out.view(*x.shape[:-1], out.shape[-1])


def _gemv(index: int) -> _DecodeGemv:
    gemv = _GEMVS[index]()
    assert gemv is not None, "the layer of this FP8 GEMV is gone"
    return gemv


def _decode_gemv_linear_impl(x: torch.Tensor, index: int) -> torch.Tensor:
    return _gemv(index)(x)


def _decode_gemv_linear_fake(x: torch.Tensor, index: int) -> torch.Tensor:
    return x.new_empty((x.shape[0], _gemv(index).out_features))


direct_register_custom_op(
    op_name="decode_gemv_linear",
    op_func=_decode_gemv_linear_impl,
    fake_impl=_decode_gemv_linear_fake,
)
_decode_gemv_linear = eager_bypass_custom_op(
    "decode_gemv_linear", _decode_gemv_linear_impl
)
