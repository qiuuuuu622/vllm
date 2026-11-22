# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The FP8 GEMV (`cute_dsl/fp8_gemv.py`) beside a linear layer's own kernel.

A layer whose FP8 weight the GEMV takes (MXFP8 with block-uniform scales,
or 128 x 128 block-FP8) keeps a GEMV-packed copy of it (`N x K` bytes, taken
from the KV cache) and runs decode steps of a few rows on the GEMV, larger
steps on its own kernel; a grouped layer (`[T, G, K] -> [T, G, N]`) keeps
one copy per group. The choice depends on the row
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


# RTX PRO 6000 against b12x MXFP8, graph replay, per call: wq_b 7.1 -> 3.3 us
# at 6 rows and 8.6 -> 5.3 us at 24, a 576 x 5120 weight 5.2 -> 3.1 us at 6.
# Larger weights keep b12x alone: it streams them near full bandwidth (a
# 157 MB weight at 1.4 TB/s). The splits beat `default_config` on SM12x. From
# DRAM, b12x edges out the GEMV on 1792 x 5120 at 24 rows (10.9 vs 11.6 us),
# but DeepSeek-V4.1 decode prefetches the GEMV copy into L2 for every step up
# to `max_rows`, where the GEMV wins (C4 decode step 13.84 -> 13.67 ms).
SM12X_DECODE_GEMV = DecodeGemvPolicy(
    max_rows=24,
    max_weight_bytes=32 << 20,
    splits={
        (1792, 5120): ((6, (2, 4, 8)), (12, (4, 4, 8)), (24, None)),
        (576, 5120): ((6, (2, 2, 10)), (12, (2, 4, 4)), (24, None)),
        (1024, 4096): ((6, (2, 8, 4)), (12, (2, 4, 8)), (24, None)),
    },
)


# RTX PRO 6000 against b12x block-FP8 (activation quantization and GEMM),
# graph replay, per call at 6 rows: 1152 x 4096 13.2 -> 3.8 us, 1024 x 3072
# 10.7 -> 3.5 us, 1792 x 5120 19.7 -> 9.1 us, 5120 x 1536 10.4 -> 7.7 us;
# ahead on every shape up to 24 rows, `default_config` within 5% of the best
# split on most.
SM12X_BLOCK_FP8_DECODE_GEMV = DecodeGemvPolicy(max_rows=24, max_weight_bytes=32 << 20)


@dataclass
class _DecodeGemv:
    """A layer's packed copies (one per group, stacked), their own ticket
    counters (projections of one layer can run on several streams at once)
    and its policy."""

    blocks: torch.Tensor
    # The int32 factors of 32 x 32 blocks or the FP32 scales of 128 x 128.
    scales: torch.Tensor
    counters: torch.Tensor
    # Whether the layer is grouped: `x [T, G, K]`, output `[T, G, N]`.
    grouped: bool
    policy: DecodeGemvPolicy
    fallback: Fallback
    layer: weakref.ref[torch.nn.Module]
    # The custom op's argument: this copy's slot in `_GEMVS`.
    index: int

    @property
    def out_features(self) -> int:
        from .cute_dsl.fp8_gemv import TILE_ROWS

        return self.blocks.shape[1] * TILE_ROWS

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
        from .cute_dsl.fp8_gemv import GemvConfig, fp8_gemv

        groups = self.blocks.shape[0]
        takes, split = self.split(x[:, 0] if self.grouped else x)
        if takes and (not self.grouped or x.stride(1) % 8 == 0):
            config = None if split is None else GemvConfig(*split)
            if not self.grouped:
                return fp8_gemv(
                    x,
                    self.blocks[0],
                    self.scales[0],
                    config=config,
                    counters=self.counters[0],
                    pdl=True,
                )
            out = x.new_empty((x.shape[0], groups, self.out_features))
            for g in range(groups):
                fp8_gemv(
                    x[:, g],
                    self.blocks[g],
                    self.scales[g],
                    out=out[:, g],
                    config=config,
                    counters=self.counters[g],
                    pdl=True,
                )
            return out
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


def pack_block_fp8_weight(
    weight: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The GEMV's copy of a block-FP8 weight `[N, K]` with FP32 scales
    `[N / 128, K / 128]`, or None for a shape that is not whole blocks."""
    from .cute_dsl.fp8_gemv import SCALE_BLOCK, pack_codes

    n, k = weight.shape
    blocks = (n // SCALE_BLOCK, k // SCALE_BLOCK)
    if weight.element_size() != 1 or n % SCALE_BLOCK or k % SCALE_BLOCK:
        return None
    if tuple(scales.shape) != blocks or scales.dtype != torch.float32:
        return None
    return pack_codes(weight), scales.clone(memory_format=torch.contiguous_format)


def _pack_groups(
    weight: torch.Tensor, scales: torch.Tensor, groups: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The GEMV's copies of a weight whose rows hold `groups` stacked `[N, K]`
    weights (and so do the scales' rows), stacked; None if any is declined."""
    pack = pack_block_fp8_weight if scales.dtype == torch.float32 else pack_mxfp8_weight
    if weight.shape[0] % groups or scales.shape[0] % groups:
        return None
    n, s = weight.shape[0] // groups, scales.shape[0] // groups
    packed = []
    for g in range(groups):
        copy = pack(weight[g * n : (g + 1) * n], scales[g * s : (g + 1) * s])
        if copy is None:
            return None
        packed.append(copy)
    return torch.stack([p[0] for p in packed]), torch.stack([p[1] for p in packed])


def attach_decode_gemv(
    layer: torch.nn.Module,
    weight: torch.Tensor,
    scales: torch.Tensor,
    policy: DecodeGemvPolicy,
    fallback: Fallback,
    groups: int | None = None,
) -> None:
    """Give `layer` the GEMV for its FP8 weight, if the GEMV takes it: UE8M0
    `scales` `[N, K / 32]` for MXFP8, FP32 `[N / 128, K / 128]` for
    block-FP8; with `groups`, the rows of both hold that many stacked groups
    of a grouped layer. Call at load, before the layer's kernel converts or
    drops the weight. A reload writes the new weights into the first copy,
    which captured CUDA graphs read by its address."""
    if not weight.is_cuda:
        return
    packed = None
    if policy.max_weight_bytes is None or weight.nbytes <= policy.max_weight_bytes:
        packed = _pack_groups(weight, scales, groups or 1)
    gemv: _DecodeGemv | None = getattr(layer, "decode_gemv", None)
    if gemv is not None:
        if packed is None:
            raise RuntimeError("reloaded FP8 weights no longer fit the FP8 GEMV")
        gemv.blocks.copy_(packed[0])
        gemv.scales.copy_(packed[1])
    elif packed is not None:
        blocks, block_scales = packed
        counters = torch.zeros(
            blocks.shape[:2], dtype=torch.int32, device=blocks.device
        )
        gemv = _DecodeGemv(
            blocks,
            block_scales,
            counters,
            groups is not None,
            policy,
            fallback,
            weakref.ref(layer),
            len(_GEMVS),
        )
        _GEMVS.append(weakref.ref(gemv))
        layer.decode_gemv = gemv


def apply_decode_gemv(layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    """`x . W^T` (no bias) on the GEMV for steps it takes and on the layer's
    own kernel otherwise, or None for a layer without the GEMV."""
    gemv: _DecodeGemv | None = getattr(layer, "decode_gemv", None)
    if gemv is None:
        return None
    if gemv.grouped:
        return _decode_gemv_linear(x, gemv.index)
    out = _decode_gemv_linear(x.reshape(-1, x.shape[-1]), gemv.index)
    return out.view(*x.shape[:-1], out.shape[-1])


def _gemv(index: int) -> _DecodeGemv:
    gemv = _GEMVS[index]()
    assert gemv is not None, "the layer of this FP8 GEMV is gone"
    return gemv


def _decode_gemv_linear_impl(x: torch.Tensor, index: int) -> torch.Tensor:
    return _gemv(index)(x)


def _decode_gemv_linear_fake(x: torch.Tensor, index: int) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], _gemv(index).out_features))


direct_register_custom_op(
    op_name="decode_gemv_linear",
    op_func=_decode_gemv_linear_impl,
    fake_impl=_decode_gemv_linear_fake,
)
_decode_gemv_linear = eager_bypass_custom_op(
    "decode_gemv_linear", _decode_gemv_linear_impl
)
