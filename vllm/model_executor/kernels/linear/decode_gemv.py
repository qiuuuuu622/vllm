# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The FP8 GEMV (`cute_dsl/fp8_gemv.py`) beside a linear layer's own kernel.

A layer whose FP8 weight the GEMV takes (MXFP8 with block-uniform scales,
or 128 x 128 block-FP8) keeps a GEMV-packed copy of it (`N x K` bytes, taken
from the KV cache) and runs decode steps of a few rows on the GEMV, larger
steps on its own kernel. The choice depends on the row
count, so it is made at run time in a custom op, which compiled graphs keep
whole. A merged `[gate; up]` projection followed by `SiluAndMulWithClamp`
can keep its copy in gate/up pairs (`pair_gate_up`), so that the GEMV writes
the activation (`apply_gated_silu`).
"""

from __future__ import annotations

import os
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.model_executor.utils import is_weights_pre_processed
from vllm.utils.torch_utils import direct_register_custom_op, eager_bypass_custom_op

from .cute_dsl._fp8_gemv_layout import GemvConfig, default_config
from .tactic_pins import Pin, pinned

if TYPE_CHECKING:
    from .cute_dsl.fp8_gemv import GatedSilu, InverseRope

# A work split, None for `default_config`.
Split = GemvConfig | None
# The layer's own kernel: `(layer, x [M, K], bias) -> [M, N]`, without bias.
Fallback = Callable[[torch.nn.Module, torch.Tensor, None], torch.Tensor]


@dataclass(frozen=True)
class DecodeGemvPolicy:
    """Which steps of which weights run on the GEMV.

    Steps of at most `max_rows` rows of a weight of at most
    `max_weight_bytes` take the GEMV, at the split `default_config` picks.
    `pins` maps `(N, K, gated)` to splits held over that choice
    (`tactic_pins`); gated keys are the paired copies.
    """

    max_rows: int
    max_weight_bytes: int | None = None
    pins: Mapping[tuple[int, int, bool], tuple[Pin[GemvConfig], ...]] = field(
        default_factory=dict
    )
    tp8_opt_pins: Mapping[tuple[int, int, bool], tuple[Pin[GemvConfig], ...]] = field(
        default_factory=dict
    )

    def split(
        self, n: int, k: int, rows: int, gated: bool, model: Callable[[], GemvConfig]
    ) -> tuple[bool, Split]:
        """Whether a step of `rows` rows of an `n x k` weight takes the GEMV,
        and its pinned split; `model()` is the split `default_config` picks."""
        if not 0 < rows <= self.max_rows:
            return False, None
        key = (n, k, gated)
        pins = self.pins.get(key, ())
        if self.tp8_opt_pins and _tp8_gemv_pins_enabled():
            opt = self.tp8_opt_pins.get(key)
            if opt is not None:
                pins = opt
        return True, pinned("decode GEMV", key, rows, pins, model)


def _tp8_gemv_pins_enabled() -> bool:
    return envs.VLLM_DECODE_GEMV_TP8_PINS


_B12X_ZERO_COPY_DECODE_GEMV_DEFAULT_MAX_M = 12


def _b12x_zero_copy_gemv_env_enabled() -> bool:
    """Whether FlashInfer `B12X_ZERO_COPY_DECODE_GEMV` is enabled."""
    raw = os.environ.get("B12X_ZERO_COPY_DECODE_GEMV", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def _b12x_zero_copy_gemv_env_max_m() -> int:
    """Effective FlashInfer `B12X_ZERO_COPY_DECODE_GEMV_MAX_M` cap (0..12)."""
    raw = os.environ.get("B12X_ZERO_COPY_DECODE_GEMV_MAX_M", "").strip()
    if not raw:
        return _B12X_ZERO_COPY_DECODE_GEMV_DEFAULT_MAX_M
    try:
        return max(0, min(_B12X_ZERO_COPY_DECODE_GEMV_DEFAULT_MAX_M, int(raw)))
    except ValueError:
        return _B12X_ZERO_COPY_DECODE_GEMV_DEFAULT_MAX_M


def sm120_decode_gemv_use_b12x_zcgemv_mode() -> str:
    """Resolve `VLLM_SM120_DECODE_GEMV_USE_B12X_ZCGEMV`:
    `"off"` (default), `"ungated"` (plain linears only, keeps fused gated_silu),
    or `"all"` (also bypasses fused gated_silu for large TP1 shared_gu A/B)."""
    raw = str(envs.VLLM_SM120_DECODE_GEMV_USE_B12X_ZCGEMV).strip().lower()
    if not raw or raw in ("0", "false", "no", "off", "none"):
        return "off"
    if raw in ("1", "true", "yes", "on", "ungated"):
        return "ungated"
    if raw in ("all", "gated"):
        return "all"
    raise ValueError(
        f"Unknown VLLM_SM120_DECODE_GEMV_USE_B12X_ZCGEMV={raw!r}; "
        "expected off, ungated, or all"
    )


def sm120_decode_gemv_b12x_zcgemv_max_m() -> int:
    """Effective inclusive token ceiling for bypassing `SM12X_DECODE_GEMV` to
    FlashInfer b12x ZeroCopy MXFP8 GEMV v2 (`0` when disabled or when
    `B12X_ZERO_COPY_DECODE_GEMV` is off)."""
    if sm120_decode_gemv_use_b12x_zcgemv_mode() == "off":
        return 0
    if not _b12x_zero_copy_gemv_env_enabled():
        return 0
    fi_max_m = _b12x_zero_copy_gemv_env_max_m()
    if fi_max_m <= 0:
        return 0
    override = int(envs.VLLM_SM120_DECODE_GEMV_B12X_ZCGEMV_MAX_M)
    if override > 0:
        return min(override, fi_max_m)
    return fi_max_m


def _layer_has_eligible_b12x_zcgemv_weight(
    layer: torch.nn.Module | None,
    *,
    input_k: int | None = None,
) -> bool:
    """Match FlashInfer `_zero_copy_mxfp8_gemv_eligible`: unpadded MXFP8 packed
    weight (`in_features == padded_in_features`, `K % 32 == 0`, `N % 8 == 0`)."""
    if layer is None:
        return False
    packed = getattr(layer, "b12x_mxfp8_packed_weight", None)
    if packed is None:
        return False
    in_features = getattr(packed, "in_features", None)
    padded_in_features = getattr(packed, "padded_in_features", None)
    out_features = getattr(packed, "out_features", None)
    if not (
        isinstance(in_features, int)
        and isinstance(padded_in_features, int)
        and isinstance(out_features, int)
    ):
        return False
    if input_k is not None and int(input_k) != in_features:
        return False
    return (
        in_features > 0
        and in_features == padded_in_features
        and in_features % 32 == 0
        and out_features > 0
        and out_features % 8 == 0
    )


def decode_gemv_bypasses_layer_to_b12x_zcgemv(
    layer: torch.nn.Module | None,
    rows: int | None = None,
    *,
    gated: bool | None = None,
    rope: bool = False,
    input_k: int | None = None,
) -> bool:
    """Whether `layer`'s `SM12X_DECODE_GEMV` should bypass to FlashInfer b12x
    ZeroCopy MXFP8 GEMV v2 (shared by runtime dispatch and L2 weight prefetch)."""
    if rope or layer is None:
        return False
    mode = sm120_decode_gemv_use_b12x_zcgemv_mode()
    if mode == "off":
        return False
    max_m = sm120_decode_gemv_b12x_zcgemv_max_m()
    if max_m <= 0:
        return False
    if rows is not None and not (0 < rows <= max_m):
        return False
    gemv: _DecodeGemv | None = getattr(layer, "decode_gemv", None)
    if (
        gemv is None
        or gemv.policy is not SM12X_DECODE_GEMV
        or gemv.scales.dtype != torch.int32
    ):
        return False
    is_gated = gemv.pairs if gated is None else gated
    if is_gated and mode != "all":
        return False
    return _layer_has_eligible_b12x_zcgemv_weight(layer, input_k=input_k)


# RTX PRO 6000 against b12x MXFP8, graph replay, per call: wq_b 7.1 -> 3.3 us
# at 6 rows and 8.6 -> 5.3 us at 24, a 576 x 5120 weight 5.2 -> 3.1 us at 6.
# Larger weights keep b12x alone: it streams them near full bandwidth (a
# 157 MB weight at 1.4 TB/s). The pinned splits beat `default_config` on
# SM12x. From DRAM, b12x edges out the GEMV on 1792 x 5120 at 24 rows (10.9 vs
# 11.6 us), but DeepSeek-V4.1 decode prefetches the GEMV copy into L2 for
# every step up to `max_rows`, where the GEMV wins (C4 decode step 13.84 ->
# 13.67 ms).
SM12X_DECODE_GEMV = DecodeGemvPolicy(
    max_rows=24,
    max_weight_bytes=32 << 20,
    pins={
        (1792, 5120, False): (
            Pin(1, 6, GemvConfig(2, 4, 8)),
            Pin(7, 12, GemvConfig(4, 4, 8)),
        ),
        (576, 5120, False): (
            Pin(1, 6, GemvConfig(2, 2, 10)),
            Pin(7, 12, GemvConfig(2, 4, 4)),
        ),
        (1024, 4096, False): (
            Pin(1, 6, GemvConfig(2, 8, 4)),
            Pin(7, 12, GemvConfig(2, 4, 8)),
        ),
    },
    # Opt-in SM120 Pure-TP8 pin table (`VLLM_DECODE_GEMV_TP8_PINS=1`, default OFF):
    # - (1792, 5120, False) fused_wqa_wkv: extend 1-wave 5-split (4,2,16) across
    #   both x_tiles=1..2 (rows 1..16), eliminating the M=13..16 cliff to 560-CTA
    #   (2,8,2) and cutting L2-hot latency across M=1..16.
    # - (4096, 1280, False) wq_b & indexer.wq_b: hold 2-split (4,4,5) across all
    #   of x_tiles=3 (rows 17..24) instead of dropping to 5-split (4,4,2) at 17..23.
    # - (576, 5120, True) shared_w13_gated (TP8): pin the paired gated key to
    #   10-split (4,2,8) across rows 1..24.
    # - (5120, 288, False) shared_w2 (TP8): pin 1-split 80-CTA (4,1,9) over
    #   160-CTA (2,1,9) across rows 1..24 to halve L2 activation reread traffic.
    # - (4608, 5120, True) shared_w13_gated (TP1 DP8+EP8): pin 288-CTA (8,2,10)
    #   for rows 1..8 (strictly 2 waves on 172-SM GreenCtx vs 3-wave 360-CTA
    #   default, halving x reread) and 576-CTA (4,4,5) for rows 17..24 vs
    #   720-CTA 10-split default.
    # - (5120, 2304, False) shared_w2 (TP1 DP8+EP8): pin 1-wave 160-CTA (4,4,9)
    #   for rows 1..8 (vs 720-CTA 9-split default at rows 1..7!), 1-wave 160-CTA
    #   (8,2,9) for rows 9..16, and 2-wave 320-CTA (4,2,9) for rows 17..24 (vs
    #   480-CTA 6-split default).
    tp8_opt_pins={
        (1792, 5120, False): (Pin(1, 16, GemvConfig(4, 2, 16)),),
        (4096, 1280, False): (Pin(17, 24, GemvConfig(4, 4, 5)),),
        (576, 5120, True): (Pin(1, 24, GemvConfig(4, 2, 8)),),
        (5120, 288, False): (Pin(1, 24, GemvConfig(4, 1, 9)),),
        (4608, 5120, True): (
            Pin(1, 8, GemvConfig(8, 2, 10)),
            Pin(17, 24, GemvConfig(4, 4, 5)),
        ),
        (5120, 2304, False): (
            Pin(1, 8, GemvConfig(4, 4, 9)),
            Pin(9, 16, GemvConfig(8, 2, 9)),
            Pin(17, 24, GemvConfig(4, 2, 9)),
        ),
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
    """A layer's packed copy, its own ticket counters (projections of one
    layer can run on several streams at once) and its policy."""

    blocks: torch.Tensor
    # The int32 factors of 32 x 32 blocks or the FP32 scales of 128 x 128.
    scales: torch.Tensor
    counters: torch.Tensor
    policy: DecodeGemvPolicy
    fallback: Fallback
    layer: weakref.ref[torch.nn.Module]
    # The custom op's argument: this copy's slot in `_GEMVS`.
    index: int
    # Rows in gate/up pairs (`pair_gate_up`): only `gated_silu` reads them.
    pairs: bool = False
    # The (rope, gated) forms steps ran, whose row counts `warm_decode_gemv_rows`
    # compiles.
    forms: set[tuple[InverseRope | None, bool]] = field(default_factory=set)

    @property
    def out_features(self) -> int:
        from .cute_dsl.fp8_gemv import TILE_ROWS

        return self.blocks.shape[0] * TILE_ROWS

    @property
    def in_features(self) -> int:
        from .cute_dsl.fp8_gemv import GROUP

        return self.blocks.shape[1] * GROUP

    def split(self, x: torch.Tensor, gated: bool = False) -> tuple[bool, Split]:
        """Whether the GEMV takes the step `x`, and its split."""
        if not (
            x.dtype == torch.bfloat16
            and x.stride(1) == 1
            and x.stride(0) % 8 == 0
            and x.data_ptr() % 16 == 0
        ):
            return False, None
        return self.rows_split(x.shape[0], x.shape[1], gated)

    def rows_split(self, rows: int, k: int, gated: bool = False) -> tuple[bool, Split]:
        """Whether the GEMV takes a step of `rows` rows of `k` columns, and its
        pinned split."""
        n = self.out_features
        block_scales = self.scales.dtype == torch.float32
        return self.policy.split(
            n,
            k,
            rows,
            gated,
            lambda: default_config(n, k, rows, self.blocks.device, block_scales, gated),
        )

    def _bypasses_to_b12x_zcgemv(
        self,
        rows: int,
        *,
        gated: bool,
        input_k: int | None = None,
    ) -> bool:
        return decode_gemv_bypasses_layer_to_b12x_zcgemv(
            self.layer(),
            rows,
            gated=gated,
            rope=False,
            input_k=input_k,
        )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        from .cute_dsl.fp8_gemv import fp8_gemv

        gemv_x = x[:, : self.in_features] if x.shape[-1] > self.in_features else x
        if not self.pairs and self._bypasses_to_b12x_zcgemv(
            gemv_x.shape[0], gated=False, input_k=x.shape[-1]
        ):
            layer = self.layer()
            assert layer is not None
            return self.fallback(layer, x, None)
        takes, split = self.split(gemv_x)
        if takes and not self.pairs:
            self.forms.add((None, False))
            return fp8_gemv(
                gemv_x,
                self.blocks,
                self.scales,
                config=split,
                counters=self.counters,
                pdl=True,
            )
        layer = self.layer()
        assert layer is not None
        return self.fallback(layer, x, None)

    def inverse_rope(
        self,
        o: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        rope_dim: int,
        rotate: Callable[[], torch.Tensor],
        *,
        fused_fallback: Callable[[torch.nn.Module], torch.Tensor | None] | None = None,
    ) -> torch.Tensor:
        """`x . W^T` for `x` the heads of `o [M, heads, head_dim]` with each
        head's last `rope_dim` GPT-J pairs rotated back by `positions`: in
        the GEMV for steps it takes, otherwise `fused_fallback(layer)` when
        provided and supported, falling back to the layer's own kernel on
        `rotate()`, the rotated `x [M, K]`."""
        from .cute_dsl.fp8_gemv import InverseRope, fp8_gemv

        rows, heads, head_dim = o.shape
        x = o.as_strided((rows, heads * head_dim), (o.stride(0), 1))
        takes, split = self.split(x)
        if (
            takes
            and not self.pairs
            and o.stride(2) == 1
            and o.stride(1) == head_dim
            and positions.dtype == torch.int64
            and cos_sin_cache.dtype == torch.float32
        ):
            rope = InverseRope(head_dim, rope_dim)
            self.forms.add((rope, False))
            return fp8_gemv(
                x,
                self.blocks,
                self.scales,
                config=split,
                counters=self.counters,
                pdl=True,
                rope=rope,
                positions=positions,
                cos_sin_cache=cos_sin_cache,
            )
        layer = self.layer()
        assert layer is not None
        if fused_fallback is not None and (out := fused_fallback(layer)) is not None:
            return out
        return self.fallback(layer, rotate(), None)

    def gated_silu(
        self, x: torch.Tensor, act: GatedSilu, *, padded_width: int = 0
    ) -> torch.Tensor:
        """`act` of `x . W^T`: in the GEMV's output stage for steps it takes
        (a paired copy), otherwise the layer's own kernel and the activation
        kernel (optionally zero-padded to `padded_width`)."""
        from vllm.model_executor.layers.activation import silu_and_mul_with_clamp

        from .cute_dsl.fp8_gemv import fp8_gemv

        if self.pairs and self._bypasses_to_b12x_zcgemv(
            x.shape[0], gated=True, input_k=x.shape[-1]
        ):
            layer = self.layer()
            assert layer is not None
            gate_up = self.fallback(layer, x, None)
            return silu_and_mul_with_clamp(
                gate_up, act.limit, act.alpha, act.beta, padded_width=padded_width
            )
        takes, split = self.split(x, gated=True)
        if takes and self.pairs:
            self.forms.add((None, True))
            return fp8_gemv(
                x,
                self.blocks,
                self.scales,
                config=split,
                counters=self.counters,
                pdl=True,
                gated=act,
            )
        layer = self.layer()
        assert layer is not None
        gate_up = self.fallback(layer, x, None)
        return silu_and_mul_with_clamp(
            gate_up, act.limit, act.alpha, act.beta, padded_width=padded_width
        )


# The layers' copies, by `_DecodeGemv.index`; each layer holds its own.
_GEMVS: list[weakref.ref[_DecodeGemv]] = []

_DECODE_GEMV_BLOCKS_BUFFER = "_decode_gemv_blocks"
_DECODE_GEMV_SCALES_BUFFER = "_decode_gemv_scales"


def _register_decode_gemv(
    layer: torch.nn.Module,
    blocks: torch.Tensor,
    block_scales: torch.Tensor,
    policy: DecodeGemvPolicy,
    fallback: Fallback,
) -> _DecodeGemv:
    layer.register_buffer(_DECODE_GEMV_BLOCKS_BUFFER, blocks, persistent=False)
    layer.register_buffer(_DECODE_GEMV_SCALES_BUFFER, block_scales, persistent=False)
    counters = torch.zeros(blocks.shape[0], dtype=torch.int32, device=blocks.device)
    gemv = _DecodeGemv(
        blocks,
        block_scales,
        counters,
        policy,
        fallback,
        weakref.ref(layer),
        len(_GEMVS),
    )
    _GEMVS.append(weakref.ref(gemv))
    layer.decode_gemv = gemv
    return gemv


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


def attach_decode_gemv(
    layer: torch.nn.Module,
    weight: torch.Tensor,
    scales: torch.Tensor,
    policy: DecodeGemvPolicy,
    fallback: Fallback,
) -> None:
    """Give `layer` the GEMV for its FP8 weight, if the GEMV takes it: UE8M0
    `scales` `[N, K / 32]` for MXFP8, FP32 `[N / 128, K / 128]` for
    block-FP8. Call at load, before the layer's kernel converts or drops the
    weight. A reload writes the new weights into the first copy, which
    captured CUDA graphs read by its address."""
    if not weight.is_cuda:
        return
    pack = pack_block_fp8_weight if scales.dtype == torch.float32 else pack_mxfp8_weight
    packed = None
    if policy.max_weight_bytes is None or weight.nbytes <= policy.max_weight_bytes:
        packed = pack(weight, scales)
    gemv: _DecodeGemv | None = getattr(layer, "decode_gemv", None)
    if gemv is not None:
        if packed is None:
            raise RuntimeError("reloaded FP8 weights no longer fit the FP8 GEMV")
        gemv.blocks.copy_(packed[0])
        gemv.scales.copy_(packed[1])
        # The new copy is in weight order until `pair_gate_up` runs again.
        gemv.pairs = False
    elif packed is not None:
        blocks, block_scales = packed
        _register_decode_gemv(layer, blocks, block_scales, policy, fallback)


def restore_decode_gemv(
    layer: torch.nn.Module,
    policy: DecodeGemvPolicy,
    fallback: Fallback,
) -> bool:
    """Rebuild `layer.decode_gemv` from pre-processed buffers exported by a
    weight cache daemon, without repacking or allocating weight copies."""
    blocks = layer._buffers.get(_DECODE_GEMV_BLOCKS_BUFFER)
    block_scales = layer._buffers.get(_DECODE_GEMV_SCALES_BUFFER)
    if blocks is None or block_scales is None:
        return False
    _register_decode_gemv(layer, blocks, block_scales, policy, fallback)
    return True


def apply_decode_gemv(layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    """`x . W^T` (no bias) on the GEMV for steps it takes and on the layer's
    own kernel otherwise, or None for a layer without the GEMV."""
    gemv: _DecodeGemv | None = getattr(layer, "decode_gemv", None)
    if gemv is None:
        return None
    out = _decode_gemv_linear(x.reshape(-1, x.shape[-1]), gemv.index)
    return out.view(*x.shape[:-1], out.shape[-1])


def linear_uses_decode_gemv(
    layer: torch.nn.Module | None,
    num_tokens: int,
    *,
    gated: bool = False,
) -> bool:
    """Whether `apply_decode_gemv(layer, x)` would dispatch to the FP8 decode
    GEMV (rather than falling back to the layer's own kernel) for a contiguous
    `[num_tokens, K]` BF16 input. Purely shape/policy based (CUDA-Graph safe)."""
    gemv: _DecodeGemv | None = getattr(layer, "decode_gemv", None)
    if gemv is None or gemv.pairs != gated:
        return False
    if not (0 < num_tokens <= gemv.policy.max_rows):
        return False
    return not gemv._bypasses_to_b12x_zcgemv(num_tokens, gated=gated)


def pair_gate_up(layer: torch.nn.Module) -> bool:
    """Keep `layer`'s copy of a merged `[gate; up]` MXFP8 weight in gate/up
    pairs for `apply_gated_silu`; call after each load. Returns whether the
    layer has such a copy (two halves of whole 32-row blocks)."""
    from .cute_dsl.fp8_gemv import GROUP, pair_rows

    gemv: _DecodeGemv | None = getattr(layer, "decode_gemv", None)
    if (
        gemv is None
        or gemv.scales.dtype != torch.int32
        or gemv.out_features % (2 * GROUP)
    ):
        return False
    if not gemv.pairs:
        if is_weights_pre_processed():
            gemv.pairs = True
            return True
        blocks, scales = pair_rows(gemv.blocks, gemv.scales)
        gemv.blocks.copy_(blocks)
        gemv.scales.copy_(scales)
        gemv.pairs = True
    return True


def apply_gated_silu(
    layer: torch.nn.Module,
    x: torch.Tensor,
    limit: float,
    alpha: float = 1.0,
    beta: float = 0.0,
    *,
    padded_width: int = 0,
) -> torch.Tensor:
    """`SiluAndMulWithClamp(limit, alpha, beta)` of `x . W^T` for a layer
    `pair_gate_up` accepted."""
    gemv: _DecodeGemv = layer.decode_gemv
    if padded_width > 0:
        from .cute_dsl.fp8_gemv import GatedSilu

        out = gemv.gated_silu(
            x.reshape(-1, x.shape[-1]),
            GatedSilu(limit, alpha, beta),
            padded_width=padded_width,
        )
        return out.view(*x.shape[:-1], out.shape[-1])
    out = _decode_gemv_gated(x.reshape(-1, x.shape[-1]), gemv.index, limit, alpha, beta)
    return out.view(*x.shape[:-1], out.shape[-1])


def apply_gated_silu_mlp(
    gate_up_layer: torch.nn.Module,
    down_layer: torch.nn.Module,
    x: torch.Tensor,
    limit: float,
    alpha: float = 1.0,
    beta: float = 0.0,
    padded_width: int = 0,
) -> torch.Tensor:
    """`down_layer(SiluAndMulWithClamp(limit, alpha, beta)(gate_up_layer(x)))`
    for paired decode-GEMV layers, zero-padding the intermediate width on the
    fallback GEMM path while keeping a static output shape for compilation."""
    gate_up_gemv: _DecodeGemv = gate_up_layer.decode_gemv
    down_gemv: _DecodeGemv = down_layer.decode_gemv
    out = _decode_gemv_gated_mlp(
        x.reshape(-1, x.shape[-1]),
        gate_up_gemv.index,
        down_gemv.index,
        limit,
        alpha,
        beta,
        padded_width,
    )
    return out.view(*x.shape[:-1], out.shape[-1])


def decode_gemv_of(index: int) -> _DecodeGemv:
    """The layer copy at `index` (`layer.decode_gemv.index`), for a custom op
    that takes the index in place of the layer."""
    return _gemv(index)


def warm_decode_gemv_rows() -> int:
    """Compile each form the steps ran at every row count its policy takes;
    returns the number of kernels compiled.

    Steps outside CUDA graphs reach any row count up to `max_rows`, and the
    kernel is compiled per row tile count and split.
    """
    if not _GEMVS:
        return 0
    from vllm.platforms import current_platform

    if not current_platform.is_cuda():
        return 0
    from .cute_dsl import fp8_gemv

    before = fp8_gemv.compiled_kernels()
    for ref in _GEMVS:
        gemv = ref()
        if gemv is None:
            continue
        n, k = gemv.out_features, gemv.in_features
        block_scales = gemv.scales.dtype == torch.float32
        # Layers skipped during short-context warmup (e.g. sparse indexer wq_b
        # when max_seq_len <= index_topk) keep an empty `forms` set; fall back
        # to their static default form so small prefix-hit batches stay warm.
        forms = gemv.forms or ((None, gemv.pairs),)
        for rope, gated in forms:
            for rows in range(1, gemv.policy.max_rows + 1):
                takes, split = gemv.rows_split(rows, k, gated)
                if takes:
                    fp8_gemv.prepare_fp8_gemv(
                        n,
                        k,
                        rows,
                        gemv.blocks.device,
                        split,
                        block_scales,
                        pdl=True,
                        rope=rope,
                        gated=gated,
                    )
    return fp8_gemv.compiled_kernels() - before


def _gemv(index: int) -> _DecodeGemv:
    gemv = _GEMVS[index]()
    assert gemv is not None, "the layer of this FP8 GEMV is gone"
    return gemv


def _decode_gemv_linear_impl(x: torch.Tensor, index: int) -> torch.Tensor:
    return _gemv(index)(x)


def _decode_gemv_linear_fake(x: torch.Tensor, index: int) -> torch.Tensor:
    return x.new_empty((x.shape[0], _gemv(index).out_features))


def _decode_gemv_gated_impl(
    x: torch.Tensor, index: int, limit: float, alpha: float, beta: float
) -> torch.Tensor:
    from .cute_dsl.fp8_gemv import GatedSilu

    return _gemv(index).gated_silu(x, GatedSilu(limit, alpha, beta))


def _decode_gemv_gated_fake(
    x: torch.Tensor, index: int, limit: float, alpha: float, beta: float
) -> torch.Tensor:
    return x.new_empty((x.shape[0], _gemv(index).out_features // 2))


def _decode_gemv_gated_mlp_impl(
    x: torch.Tensor,
    gate_up_index: int,
    down_index: int,
    limit: float,
    alpha: float,
    beta: float,
    padded_width: int,
) -> torch.Tensor:
    from .cute_dsl.fp8_gemv import GatedSilu

    mid = _gemv(gate_up_index).gated_silu(
        x, GatedSilu(limit, alpha, beta), padded_width=padded_width
    )
    return _gemv(down_index)(mid)


def _decode_gemv_gated_mlp_fake(
    x: torch.Tensor,
    gate_up_index: int,
    down_index: int,
    limit: float,
    alpha: float,
    beta: float,
    padded_width: int,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], _gemv(down_index).out_features))


direct_register_custom_op(
    op_name="decode_gemv_linear",
    op_func=_decode_gemv_linear_impl,
    fake_impl=_decode_gemv_linear_fake,
)
_decode_gemv_linear = eager_bypass_custom_op(
    "decode_gemv_linear", _decode_gemv_linear_impl
)
direct_register_custom_op(
    op_name="decode_gemv_gated",
    op_func=_decode_gemv_gated_impl,
    fake_impl=_decode_gemv_gated_fake,
)
_decode_gemv_gated = eager_bypass_custom_op(
    "decode_gemv_gated", _decode_gemv_gated_impl
)
direct_register_custom_op(
    op_name="decode_gemv_gated_mlp",
    op_func=_decode_gemv_gated_mlp_impl,
    fake_impl=_decode_gemv_gated_mlp_fake,
)
_decode_gemv_gated_mlp = eager_bypass_custom_op(
    "decode_gemv_gated_mlp", _decode_gemv_gated_mlp_impl
)
