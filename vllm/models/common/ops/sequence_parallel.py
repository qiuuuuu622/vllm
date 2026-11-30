# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import lru_cache
from typing import TYPE_CHECKING

import torch

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_reduce_scatter,
)
from vllm.v1.worker.ubatching import dbo_enabled

if TYPE_CHECKING:
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )


def _custom_collective(name: str, x: torch.Tensor) -> torch.Tensor | None:
    # During DBO, use the collective on the coordinator's comm stream.
    if dbo_enabled("all-reduce-overlap"):
        return None
    device_communicator = get_tp_group().device_communicator
    if device_communicator is None:
        return None
    collective = getattr(device_communicator, name, None)
    return None if collective is None else collective(x)


@lru_cache
def is_sequence_parallel_active(
    is_enabled: bool, num_tokens: int, min_tokens: int = 0
) -> bool:
    """Whether a batch of `num_tokens` shards the stream along the sequence.

    Below one token per rank the shards are mostly padding, so the batch
    stays replicated. A model may raise this lower bound with `min_tokens`.
    """
    return is_enabled and num_tokens >= max(
        get_tensor_model_parallel_world_size(), min_tokens
    )


def tp_all_gather(x: torch.Tensor) -> torch.Tensor:
    """Dim-0 TP all-gather that prefers the custom (CUDA IPC) collective."""
    output = _custom_collective("custom_all_gather", x)
    if output is not None:
        return output
    return tensor_model_parallel_all_gather(x, 0)


def _reduce_scatter(x: torch.Tensor) -> torch.Tensor:
    output = _custom_collective("custom_reduce_scatter", x)
    if output is not None:
        return output
    return tensor_model_parallel_reduce_scatter(x, 0)


def sp_all_gather(x: torch.Tensor) -> torch.Tensor:
    return tp_all_gather(x)


# Bytes after each FP8 row of a packed gather: the row's fp32 scale, padded to
# the 16-byte packs of the PCIe IPC all-gather.
FP8_ROW_SCALE_BYTES = 16


def takes_fp8_token_rows(consumer: torch.nn.Module) -> bool:
    """Whether linear `consumer` takes its dynamic per-token FP8 input
    pre-quantized."""
    from vllm.model_executor.layers.fusion.quant_activation import (
        get_input_quant_key,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8DynamicTokenSym,
    )

    return (
        get_input_quant_key(consumer) == kFp8DynamicTokenSym
        and getattr(consumer, "input_scale_ub", None) is None
    )


def fp8_token_quant_runs_cuda_kernel() -> bool:
    """Whether dynamic per-token FP8 quantization (`QuantFP8`) runs the CUDA
    kernel. Custom ops resolve their implementation when the model is built,
    so callers decide this then, under the model's config."""
    from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
    from vllm.platforms import current_platform

    return current_platform.is_cuda() and QuantFP8.enabled()


def sp_all_gather_packed_fp8(
    packed: torch.Tensor,
    hidden: int,
    num_tokens: int,
    orig_dtype: torch.dtype,
) -> "QuantizedActivation":
    """All-gather pre-packed `[rows, hidden + FP8_ROW_SCALE_BYTES]` uint8 FP8
    rows and unpack into a `QuantizedActivation`."""
    from vllm import envs
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8DynamicTokenSym,
    )
    from vllm.platforms import current_platform
    from vllm.triton_utils import HAS_TRITON

    gathered = tp_all_gather(packed)[:num_tokens]
    if HAS_TRITON and current_platform.is_cuda() and not envs.VLLM_BATCH_INVARIANT:
        from vllm.models.common.ops.fp8_token_quant import unpack_sp_fp8_rows_pdl

        return unpack_sp_fp8_rows_pdl(gathered, hidden, orig_dtype)
    fp8_dtype = current_platform.fp8_dtype()
    return QuantizedActivation(
        data=gathered[:, :hidden].view(fp8_dtype).contiguous(),
        scale=gathered[:, hidden : hidden + 4].view(torch.float32).contiguous(),
        orig_dtype=orig_dtype,
        orig_shape=torch.Size((num_tokens, hidden)),
        quant_key=kFp8DynamicTokenSym,
    )


def sp_all_gather_input(
    x: torch.Tensor,
    consumer: torch.nn.Module,
    num_tokens: int,
    fp8_rows: bool,
) -> "torch.Tensor | QuantizedActivation":
    """`sp_all_gather(x)[:num_tokens]` as the input of linear `consumer`.

    Dynamic per-token FP8 quantization is row-local, so when the consumer
    takes it pre-quantized and `fp8_rows` (the quantization runs the CUDA
    kernel, `fp8_token_quant_runs_cuda_kernel`) the shard is quantized before
    the gather: each row travels as FP8 followed by its scale, about half the
    BF16 bytes, and the consumer receives exactly the activation it would have
    quantized.
    """
    if not (fp8_rows and takes_fp8_token_rows(consumer)):
        return sp_all_gather(x)[:num_tokens]
    from vllm import _custom_ops as ops
    from vllm.platforms import current_platform

    fp8_dtype = current_platform.fp8_dtype()
    rows, hidden = x.shape
    packed = torch.empty(
        (rows, hidden + FP8_ROW_SCALE_BYTES), dtype=torch.uint8, device=x.device
    )
    _, scale = ops.scaled_fp8_quant(
        x, use_per_token_if_dynamic=True, output=packed[:, :hidden].view(fp8_dtype)
    )
    packed[:, hidden : hidden + 4].view(torch.float32).copy_(scale)
    return sp_all_gather_packed_fp8(packed, hidden, num_tokens, x.dtype)


# Below this many tokens per rank the pipelined copy-engine all-gather costs
# more than it hides behind the GEMM (B300 TP4, K=8192).
_FUSED_AG_MATMUL_MIN_TOKENS_PER_RANK = 1024


@lru_cache
def _has_fused_all_gather_matmul() -> bool:
    try:
        import torch.distributed._symmetric_memory  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch.ops.symm_mem, "fused_all_gather_matmul")


def can_sp_all_gather_matmul(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether `sp_all_gather_matmul` applies to this shard and weight."""
    return (
        x.shape[0] >= _FUSED_AG_MATMUL_MIN_TOKENS_PER_RANK
        and x.dtype == weight.dtype == torch.bfloat16
        and weight.ndim == 2
        and not torch.cuda.is_current_stream_capturing()
        and _has_fused_all_gather_matmul()
    )


def sp_all_gather_matmul(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """`sp_all_gather(x) @ weight.T`, overlapping the gather with the GEMM."""
    _, outputs = torch.ops.symm_mem.fused_all_gather_matmul(
        x.contiguous(),
        [weight.t()],
        gather_dim=0,
        group_name=get_tp_group().device_group.group_name,
    )
    return outputs[0]


def sp_reduce_scatter(x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 2
    tp_size = get_tensor_model_parallel_world_size()
    sp_pad = (-x.shape[0]) % tp_size
    if sp_pad > 0:
        x = torch.nn.functional.pad(x, (0, 0, 0, sp_pad))
    return _reduce_scatter(x)


def sp_shard(x: torch.Tensor) -> torch.Tensor:
    tp_size = get_tensor_model_parallel_world_size()
    tp_rank = get_tensor_model_parallel_rank()
    sp_pad = (-x.shape[0]) % tp_size
    if sp_pad > 0:
        pad = (0, 0) * (x.ndim - 1) + (0, sp_pad)
        x = torch.nn.functional.pad(x, pad)
    chunk = x.shape[0] // tp_size
    return x[tp_rank * chunk : (tp_rank + 1) * chunk]


def sp_padding_mask(
    is_padding: torch.Tensor | None,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    num_tokens = hidden_states.shape[0]
    if is_padding is None:
        is_padding = hidden_states.new_zeros(num_tokens, dtype=torch.bool)
    assert is_padding.shape[0] == num_tokens

    tp_size = get_tensor_model_parallel_world_size()
    sp_pad = (-num_tokens) % tp_size
    if sp_pad > 0:
        is_padding = torch.nn.functional.pad(is_padding, (0, sp_pad), value=True)
    chunk = is_padding.shape[0] // tp_size
    tp_rank = get_tensor_model_parallel_rank()
    return is_padding[tp_rank * chunk : (tp_rank + 1) * chunk]
