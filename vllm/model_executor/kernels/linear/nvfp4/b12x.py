# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch

from vllm._custom_ops import scaled_fp4_quant
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.b12x import (
    B12xWarmupUnit,
    plan_b12x_blockscaled,
    reuse_packed_weight_storage,
)
from vllm.utils.b12x import (
    get_b12x_blockscaled as _import_b12x_blockscaled,
)
from vllm.utils.b12x import get_b12x_intrinsics as _import_b12x_intrinsics
from vllm.utils.math_utils import next_power_of_2

from .base import NvFp4LinearKernel, NvFp4LinearLayerConfig


def _apply_b12x_nvfp4_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_storage: torch.Tensor,
    input_global_scale_inv: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    blockscaled = _import_b12x_blockscaled()
    assert blockscaled is not None

    output_size = int(weight.shape[0])
    output_shape = [*x.shape[:-1], output_size]
    x_2d = x.reshape(-1, x.shape[-1])
    x_packed, x_scale_swizzled = scaled_fp4_quant(
        x_2d,
        input_global_scale_inv,
        is_sf_swizzled_layout=True,
    )
    output = blockscaled.mm_nvfp4(
        x_packed,
        x_scale_swizzled,
        weight,
        weight_scale_storage,
        alpha,
        out_dtype=x.dtype,
    )
    if bias is not None:
        output = output + bias
    return output.view(*output_shape)


class B12xNvFp4LinearKernel(NvFp4LinearKernel):
    """ModelOpt NVFP4 linear through the native B12X SM120 dense GEMM."""

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        del compute_capability
        if not current_platform.is_cuda():
            return False, "B12X NVFP4 kernels are only available on CUDA"
        if not current_platform.is_device_capability_family(120):
            return False, "B12X NVFP4 kernels require a Blackwell 12x device"
        blockscaled = _import_b12x_blockscaled()
        if blockscaled is None or _import_b12x_intrinsics() is None:
            return False, "The b12x backend requires flashinfer-python>=0.7.2"
        if not blockscaled.is_supported():
            return False, "b12x native NVFP4 GEMM is not supported"
        return True, None

    @classmethod
    def can_implement(cls, config: NvFp4LinearLayerConfig) -> tuple[bool, str | None]:
        del config
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        intrinsics = _import_b12x_intrinsics()
        assert intrinsics is not None
        replace_parameter(
            layer,
            "weight_scale",
            intrinsics.swizzle_block_scale(layer.weight_scale.data),
        )
        layer.b12x_warmup_provider = self

    def get_b12x_warmup_unit(
        self,
        layer: torch.nn.Module,
        token_counts: tuple[int, ...],
        output_dtype: torch.dtype,
    ) -> B12xWarmupUnit:
        weight = layer.weight
        weight_scale = layer.weight_scale
        n, packed_k = map(int, weight.shape)
        k = packed_k * 2

        def compile() -> None:
            for tokens in token_counts:
                source = torch.zeros(
                    (tokens, k), dtype=output_dtype, device=weight.device
                )
                _apply_b12x_nvfp4_linear(
                    source,
                    weight,
                    weight_scale,
                    layer.input_global_scale_inv,
                    layer.alpha,
                    None,
                )

        return B12xWarmupUnit(
            name="NVFP4",
            key=(
                type(self),
                weight.device,
                n,
                k,
                weight.dtype,
                weight_scale.dtype,
                output_dtype,
            ),
            compile=compile,
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _apply_b12x_nvfp4_linear(
            x,
            layer.weight,
            layer.weight_scale,
            layer.input_global_scale_inv,
            layer.alpha,
            bias,
        )


_NVFP4_GLOBAL_SCALE_MAX = 6.0 * 448.0
_NVFP4_GLOBAL_SCALE_MIN = 1e-12
_DEFAULT_DYNAMIC_A4_MIN_TOKENS = 32
_MAX_AMAX_REDUCE_CTAS = 384

_FALLBACK_NVFP4_AMAX_STATE: dict[torch.device, torch.Tensor] = {}
_PRECOMPUTED_SCALE_STATE = threading.local()


@triton.jit
def _reduce_cta_amax_to_nvfp4_scale_inv(
    cta_amax,
    state_ptr,
    out_scale_ptr,
    num_progs,
    NVFP4_GLOBAL_SCALE_MAX: tl.constexpr,
    NVFP4_GLOBAL_SCALE_MIN: tl.constexpr,
):
    """Single-kernel self-resetting GPU reduction of per-CTA FP32 amax to
    `(6*448) / clamp(amax / (6*448), min=1e-12)`.

    Non-negative IEEE 754 FP32 bit patterns are strictly monotonic as signed
    int32, so `atomic_max` on `bits & 0x7fffffff` computes the exact global
    amax. The `acq_rel` atomic counter guarantees every CTA's `atomic_max`
    happens-before the last CTA reads and resets `[amax_bits, done_counter]`
    back to `[0, 0]` for the next CUDA Graph replay.
    """
    bits = cta_amax.to(tl.int32, bitcast=True) & 0x7FFFFFFF
    tl.atomic_max(state_ptr, bits, sem="relaxed", scope="gpu")
    prev = tl.atomic_add(state_ptr + 1, 1, sem="acq_rel", scope="gpu")
    if prev == num_progs - 1:
        final_bits = tl.atomic_xchg(state_ptr, 0, sem="relaxed", scope="gpu")
        tl.atomic_xchg(state_ptr + 1, 0, sem="relaxed", scope="gpu")
        amax = final_bits.to(tl.float32, bitcast=True)
        scale_max = tl.full((), NVFP4_GLOBAL_SCALE_MAX, dtype=tl.float32)
        scale_min = tl.full((), NVFP4_GLOBAL_SCALE_MIN, dtype=tl.float32)
        one = tl.full((), 1.0, dtype=tl.float32)
        act_global_scale = tl.maximum(tl.div_rn(amax, scale_max), scale_min)
        tl.store(out_scale_ptr, tl.div_rn(one, act_global_scale))


@triton.jit
def _dynamic_nvfp4_act_scale_inv_kernel(
    x_ptr,
    state_ptr,
    out_scale_ptr,
    M,
    K,
    stride_m,
    BLOCK_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    NVFP4_GLOBAL_SCALE_MAX: tl.constexpr,
    NVFP4_GLOBAL_SCALE_MIN: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs_k = tl.arange(0, BLOCK_K)
    local_amax = tl.zeros((BLOCK_K,), dtype=tl.float32)

    for row in range(pid, M, num_progs):
        row_ptr = x_ptr + row.to(tl.int64) * stride_m
        for k_start in range(0, K, BLOCK_K):
            cols = k_start + offs_k
            if EVEN_K:
                x = tl.load(row_ptr + cols)
            else:
                x = tl.load(row_ptr + cols, mask=cols < K, other=0.0)
            local_amax = tl.maximum(local_amax, tl.abs(x.to(tl.float32)))

    cta_amax = tl.max(local_amax, axis=0)
    _reduce_cta_amax_to_nvfp4_scale_inv(
        cta_amax,
        state_ptr,
        out_scale_ptr,
        num_progs,
        NVFP4_GLOBAL_SCALE_MAX=NVFP4_GLOBAL_SCALE_MAX,
        NVFP4_GLOBAL_SCALE_MIN=NVFP4_GLOBAL_SCALE_MIN,
    )


@triton.jit
def _gather_and_nvfp4_act_scale_inv_kernel(
    src_ptr,
    indices_ptr,
    out_ptr,
    state_ptr,
    out_scale_ptr,
    M,
    src_rows,
    K,
    stride_src_m,
    stride_out_m,
    BLOCK_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    NVFP4_GLOBAL_SCALE_MAX: tl.constexpr,
    NVFP4_GLOBAL_SCALE_MIN: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs_k = tl.arange(0, BLOCK_K)
    local_amax = tl.zeros((BLOCK_K,), dtype=tl.float32)

    for row in range(pid, M, num_progs):
        row_i64 = row.to(tl.int64)
        src_row = tl.load(indices_ptr + row_i64).to(tl.int64)
        src_row = tl.where(src_row < 0, src_row + src_rows, src_row)
        src_row_ptr = src_ptr + src_row * stride_src_m
        out_row_ptr = out_ptr + row_i64 * stride_out_m
        for k_start in range(0, K, BLOCK_K):
            cols = k_start + offs_k
            if EVEN_K:
                x = tl.load(src_row_ptr + cols)
                tl.store(out_row_ptr + cols, x)
            else:
                mask = cols < K
                x = tl.load(src_row_ptr + cols, mask=mask, other=0.0)
                tl.store(out_row_ptr + cols, x, mask=mask)
            local_amax = tl.maximum(local_amax, tl.abs(x.to(tl.float32)))

    cta_amax = tl.max(local_amax, axis=0)
    _reduce_cta_amax_to_nvfp4_scale_inv(
        cta_amax,
        state_ptr,
        out_scale_ptr,
        num_progs,
        NVFP4_GLOBAL_SCALE_MAX=NVFP4_GLOBAL_SCALE_MAX,
        NVFP4_GLOBAL_SCALE_MIN=NVFP4_GLOBAL_SCALE_MIN,
    )


def _select_amax_block_k(k: int) -> tuple[int, int]:
    if k >= 1024:
        return 1024, 4
    block_k = max(128, next_power_of_2(k))
    return block_k, 4 if block_k >= 512 else 2


def _get_nvfp4_amax_state(
    layer: torch.nn.Module | None, device: torch.device
) -> torch.Tensor:
    if layer is not None:
        state = getattr(layer, "b12x_nvfp4_amax_state", None)
        if state is not None and state.device == device:
            return state
        state = torch.zeros((2,), dtype=torch.int32, device=device)
        if not (device.type == "cuda" and torch.cuda.is_current_stream_capturing()):
            layer.b12x_nvfp4_amax_state = state  # type: ignore[assignment]
        return state
    state = _FALLBACK_NVFP4_AMAX_STATE.get(device)
    if state is not None:
        return state
    state = torch.zeros((2,), dtype=torch.int32, device=device)
    if not (device.type == "cuda" and torch.cuda.is_current_stream_capturing()):
        _FALLBACK_NVFP4_AMAX_STATE[device] = state
    return state


@contextmanager
def precomputed_nvfp4_act_scale_inv(
    layer: torch.nn.Module,
    tensor: torch.Tensor,
    act_scale_inv: torch.Tensor,
) -> Iterator[None]:
    """Attach a precomputed dynamic NVFP4 `act_scale_inv` to the next matching
    `B12xNvFp4W4A16LinearKernel.apply_weights(layer, tensor)` call.

    Consumed only when `(layer, data_ptr, shape)` all match identically, so
    intervening transforms (e.g. an unfused final RMSNorm) safely bypass it.
    """
    prev = getattr(_PRECOMPUTED_SCALE_STATE, "entry", None)
    _PRECOMPUTED_SCALE_STATE.entry = (
        layer,
        tensor.data_ptr(),
        tensor.shape,
        act_scale_inv,
    )
    try:
        yield
    finally:
        _PRECOMPUTED_SCALE_STATE.entry = prev


def _consume_precomputed_nvfp4_act_scale_inv(
    layer: torch.nn.Module, x_2d: torch.Tensor
) -> torch.Tensor | None:
    entry = getattr(_PRECOMPUTED_SCALE_STATE, "entry", None)
    if (
        entry is not None
        and entry[0] is layer
        and entry[1] == x_2d.data_ptr()
        and entry[2] == x_2d.shape
    ):
        _PRECOMPUTED_SCALE_STATE.entry = None
        return entry[3]
    return None


def _compute_dynamic_nvfp4_act_scale_inv(
    x_2d: torch.Tensor,
    *,
    state_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute dynamic NVFP4 inverse activation global scale `(6*448)/amax`.

    Zero CPU sync and CUDA-Graph / `torch.compile` safe. On CUDA, fuses the
    `abs().amax()` reduction and scalar reciprocal chain into a single
    self-resetting Triton kernel. Returns a contiguous 1-element FP32 tensor on
    `x_2d.device` matching b12x `activation_global_scale` semantics.
    """
    if (
        HAS_TRITON
        and x_2d.is_cuda
        and not torch.compiler.is_compiling()
        and x_2d.ndim == 2
        and x_2d.numel() > 0
    ):
        if x_2d.stride(1) != 1:
            x_2d = x_2d.contiguous()
        m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
        block_k, num_warps = _select_amax_block_k(k)
        num_progs = min(m, _MAX_AMAX_REDUCE_CTAS)
        out_scale = torch.empty((1,), dtype=torch.float32, device=x_2d.device)
        state = (
            state_buf
            if state_buf is not None
            else _get_nvfp4_amax_state(None, x_2d.device)
        )
        _dynamic_nvfp4_act_scale_inv_kernel[(num_progs,)](
            x_2d,
            state,
            out_scale,
            m,
            k,
            x_2d.stride(0),
            BLOCK_K=block_k,
            EVEN_K=(k % block_k == 0),
            NVFP4_GLOBAL_SCALE_MAX=_NVFP4_GLOBAL_SCALE_MAX,
            NVFP4_GLOBAL_SCALE_MIN=_NVFP4_GLOBAL_SCALE_MIN,
            num_warps=num_warps,
        )
        return out_scale

    act_global_scale = (x_2d.abs().amax().float() / _NVFP4_GLOBAL_SCALE_MAX).clamp(
        min=_NVFP4_GLOBAL_SCALE_MIN
    )
    return (1.0 / act_global_scale).reshape((1,))


def gather_and_compute_dynamic_nvfp4_act_scale_inv(
    hidden_states: torch.Tensor,
    indices: torch.Tensor,
    *,
    state_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused row gather `hidden_states[indices]` + dynamic NVFP4 `act_scale_inv`.

    Replaces the 8-kernel unfused sequence (`vectorized_gather` + `abs` +
    `amax` + cast + 4× 1-CTA scalar ops) before b12x NVFP4 quantization with a
    single pass over `hidden_states`. CUDA-Graph safe with zero host sync.
    """
    m = int(indices.shape[0])
    k = int(hidden_states.shape[1])
    if m == 0 or k == 0:
        return (
            hidden_states.new_empty((m, k)),
            torch.full(
                (1,),
                1.0 / _NVFP4_GLOBAL_SCALE_MIN,
                dtype=torch.float32,
                device=hidden_states.device,
            ),
        )
    if (
        HAS_TRITON
        and hidden_states.is_cuda
        and not torch.compiler.is_compiling()
        and hidden_states.ndim == 2
        and hidden_states.stride(1) == 1
        and indices.ndim == 1
    ):
        idx_1d = indices.contiguous()
        out_hidden = torch.empty(
            (m, k), dtype=hidden_states.dtype, device=hidden_states.device
        )
        out_scale = torch.empty((1,), dtype=torch.float32, device=hidden_states.device)
        state = (
            state_buf
            if state_buf is not None
            else _get_nvfp4_amax_state(None, hidden_states.device)
        )
        block_k, num_warps = _select_amax_block_k(k)
        num_progs = min(m, _MAX_AMAX_REDUCE_CTAS)
        _gather_and_nvfp4_act_scale_inv_kernel[(num_progs,)](
            hidden_states,
            idx_1d,
            out_hidden,
            state,
            out_scale,
            m,
            int(hidden_states.shape[0]),
            k,
            hidden_states.stride(0),
            out_hidden.stride(0),
            BLOCK_K=block_k,
            EVEN_K=(k % block_k == 0),
            NVFP4_GLOBAL_SCALE_MAX=_NVFP4_GLOBAL_SCALE_MAX,
            NVFP4_GLOBAL_SCALE_MIN=_NVFP4_GLOBAL_SCALE_MIN,
            num_warps=num_warps,
        )
        return out_hidden, out_scale

    out_hidden = hidden_states[indices].contiguous()
    return out_hidden, _compute_dynamic_nvfp4_act_scale_inv(
        out_hidden, state_buf=state_buf
    )


class B12xNvFp4W4A16LinearKernel(B12xNvFp4LinearKernel):
    """BF16 x NVFP4 GEMM, with opt-in dynamic W4A4 fast path for large batches."""

    @classmethod
    def can_implement(cls, config: NvFp4LinearLayerConfig) -> tuple[bool, str | None]:
        act_dtype = config.act_dtype if config is not None else None
        if act_dtype not in (None, torch.bfloat16):
            return False, f"requires BF16 activations, got {act_dtype}"
        return True, None

    @classmethod
    def executed_activation_key(
        cls, activation_quant_key: QuantKey | None
    ) -> QuantKey | None:
        return None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        blockscaled = _import_b12x_blockscaled()
        assert blockscaled is not None
        packed = blockscaled.pack_weight(
            layer.weight,
            layer.weight_scale,
            recipe="nvfp4",
            global_scale=layer.weight_global_scale,
        )
        layer.b12x_nvfp4_packed_weight = reuse_packed_weight_storage(
            getattr(layer, "b12x_nvfp4_packed_weight", None), packed
        )
        use_dynamic_a4 = bool(
            getattr(layer, "b12x_nvfp4_dynamic_a4", False)
            and packed.padded_in_features % 128 == 0
            and packed.out_features % 8 == 0
        )
        min_a4_tokens = int(
            getattr(
                layer,
                "b12x_nvfp4_dynamic_a4_min_tokens",
                _DEFAULT_DYNAMIC_A4_MIN_TOKENS,
            )
        )
        a16_max_tokens = max(0, min_a4_tokens - 1) if use_dynamic_a4 else 0
        query_fields: dict[str, Any] = {
            "recipe": "nvfp4",
            "in_features": packed.in_features,
            "padded_in_features": packed.padded_in_features,
            "out_features": packed.out_features,
            "activation_mode": "quantized" if use_dynamic_a4 else "a16",
            "global_scale_kind": packed.global_scale_kind,
        }
        plan_kwargs: dict[str, int] = {}
        if use_dynamic_a4:
            query_fields["activation_scale_available"] = True
            plan_kwargs["a16_max_tokens"] = a16_max_tokens
        # A weight reload keeps the prepared plan when the shapes are unchanged.
        planned = getattr(layer, "b12x_nvfp4_plan_query", None)
        planned_a16_max = getattr(layer, "b12x_nvfp4_a16_max_tokens", None)
        if (
            planned is None
            or planned_a16_max != a16_max_tokens
            or any(
                getattr(planned, name, None) != value
                for name, value in query_fields.items()
            )
        ):
            query, plan = plan_b12x_blockscaled(
                blockscaled, get_current_vllm_config(), query_fields, **plan_kwargs
            )
            layer.b12x_nvfp4_plan = plan
            layer.b12x_nvfp4_plan_query = query
            layer.b12x_nvfp4_a16_max_tokens = a16_max_tokens  # type: ignore[assignment]
        if use_dynamic_a4:
            weight = layer.weight
            assert isinstance(weight, torch.Tensor)
            dummy = getattr(layer, "b12x_nvfp4_dummy_act_scale", None)
            if dummy is None or dummy.device != weight.device:
                layer.b12x_nvfp4_dummy_act_scale = torch.ones(
                    (1,), dtype=torch.float32, device=weight.device
                )
            amax_state = getattr(layer, "b12x_nvfp4_amax_state", None)
            if amax_state is None or amax_state.device != weight.device:
                layer.b12x_nvfp4_amax_state = torch.zeros(
                    (2,), dtype=torch.int32, device=weight.device
                )
            else:
                amax_state.zero_()
        layer.b12x_nvfp4_use_dynamic_a4 = use_dynamic_a4  # type: ignore[assignment]

    def get_b12x_warmup_unit(
        self,
        layer: torch.nn.Module,
        token_counts: tuple[int, ...],
        output_dtype: torch.dtype,
    ) -> B12xWarmupUnit:
        plan = layer.b12x_nvfp4_plan
        use_dynamic_a4 = bool(getattr(layer, "b12x_nvfp4_use_dynamic_a4", False))
        plan_query = getattr(layer, "b12x_nvfp4_plan_query", None)
        capacity = int(plan_query.num_tokens) if plan_query is not None else None

        def compile() -> None:
            warmup_counts = set(token_counts) | set(plan.token_counts)
            if capacity is not None:
                warmup_counts = {t for t in warmup_counts if t <= capacity}
            if use_dynamic_a4:
                # Warm both A16 (<= a16_max_tokens) and quantized (> a16_max_tokens)
                # regimes before CUDA Graph capture so zero runtime JIT occurs.
                a16_max = int(getattr(layer, "b12x_nvfp4_a16_max_tokens", 0))
                if a16_max > 0 and (capacity is None or a16_max <= capacity):
                    warmup_counts.add(a16_max)
                if capacity is None or a16_max + 1 <= capacity:
                    warmup_counts.add(a16_max + 1)
                if capacity is not None:
                    warmup_counts.add(capacity)
            for tokens in sorted(warmup_counts):
                source = torch.zeros(
                    (tokens, layer.weight.shape[1] * 2),
                    dtype=output_dtype,
                    device=layer.weight.device,
                )
                self.apply_weights(layer, source)
            if (
                use_dynamic_a4
                and HAS_TRITON
                and layer.weight.is_cuda
                and output_dtype == torch.bfloat16
            ):
                # Warm the fused gather+amax+scale Triton kernel once before
                # CUDA Graph capture (its constexprs depend only on K, not M).
                a16_max = int(getattr(layer, "b12x_nvfp4_a16_max_tokens", 0))
                warmup_m = max(a16_max + 1, 1)
                if capacity is not None:
                    warmup_m = min(warmup_m, capacity)
                if warmup_m > 0:
                    source = torch.zeros(
                        (warmup_m, layer.weight.shape[1] * 2),
                        dtype=output_dtype,
                        device=layer.weight.device,
                    )
                    warmup_idx = torch.zeros(
                        (warmup_m,), dtype=torch.int64, device=layer.weight.device
                    )
                    gather_and_compute_dynamic_nvfp4_act_scale_inv(
                        source,
                        warmup_idx,
                        state_buf=_get_nvfp4_amax_state(layer, layer.weight.device),
                    )

        return B12xWarmupUnit(
            name="NVFP4 W4A4/W4A16" if use_dynamic_a4 else "NVFP4 W4A16",
            # Every layer owns a plan that must be prepared before capture.
            key=(type(self), plan.handle, output_dtype),
            compile=compile,
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.dtype != torch.bfloat16:
            raise ValueError(f"b12x NVFP4 W4A16 requires BF16 input, got {x.dtype}")
        blockscaled = _import_b12x_blockscaled()
        assert blockscaled is not None
        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        # The plan covers every row count the scheduler can send, and b12x
        # rejects a larger call instead of preparing a new plan. Explain it in
        # eager mode only: branching on the token count fails to compile with
        # unbacked dynamic shapes.
        capacity = layer.b12x_nvfp4_plan_query.num_tokens
        if not torch.compiler.is_compiling() and x_2d.shape[0] > capacity:
            raise ValueError(
                f"b12x NVFP4 W4A16 got {x_2d.shape[0]} rows, above the planned "
                f"capacity of {capacity} (the scheduler's token budget). Inputs "
                "outside the language model, such as vision-encoder linears, are "
                "not supported on this backend: keep them unquantized or use "
                "another --linear-backend."
            )
        if getattr(layer, "b12x_nvfp4_use_dynamic_a4", False):
            a16_max = int(getattr(layer, "b12x_nvfp4_a16_max_tokens", 0))
            if not torch.compiler.is_compiling() and x_2d.shape[0] <= a16_max:
                # A16 regime ignores activation_global_scale; avoid an extra amax
                # reduction on small batches (and guard M == 0).
                act_scale_inv = layer.b12x_nvfp4_dummy_act_scale
            else:
                act_scale_inv = (
                    None
                    if torch.compiler.is_compiling()
                    else _consume_precomputed_nvfp4_act_scale_inv(layer, x_2d)
                )
                if act_scale_inv is None:
                    act_scale_inv = _compute_dynamic_nvfp4_act_scale_inv(
                        x_2d,
                        state_buf=(
                            None
                            if torch.compiler.is_compiling()
                            else _get_nvfp4_amax_state(layer, x_2d.device)
                        ),
                    )
            output = blockscaled.mm(
                x_2d,
                layer.b12x_nvfp4_packed_weight,
                plan=layer.b12x_nvfp4_plan,
                activation_global_scale=act_scale_inv,
            )
        else:
            output = blockscaled.mm(
                x_2d,
                layer.b12x_nvfp4_packed_weight,
                plan=layer.b12x_nvfp4_plan,
                required_mode="a16",
            )
        if bias is not None:
            output = output + bias
        return output.view(*x.shape[:-1], layer.weight.shape[0])


__all__ = [
    "B12xNvFp4LinearKernel",
    "B12xNvFp4W4A16LinearKernel",
    "gather_and_compute_dynamic_nvfp4_act_scale_inv",
    "precomputed_nvfp4_act_scale_inv",
]
