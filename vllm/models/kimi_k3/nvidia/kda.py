# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from typing import Literal

import torch
from einops import rearrange
from torch import nn
from torch.nn.parameter import Parameter

from vllm import _custom_ops as ops
from vllm import envs
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import VllmConfig
from vllm.distributed import divide, get_tensor_model_parallel_rank
from vllm.forward_context import get_forward_context, in_cudagraph_capture_or_warmup
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.mamba.gdn.base import GatedDeltaNetAttention
from vllm.model_executor.layers.mamba.kda_checkpoint import (
    FLASHINFER_KDA_PREFILL_KERNEL,
    FlashKDAPrefillCheckpointExporter,
    TritonKDACheckpointSpec,
    get_triton_kda_checkpoint_buffer,
    kda_prefill_checkpoint_alignment,
    reserve_triton_kda_checkpoint_buffer,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.model_executor.layers.mamba.ops.gather_initial_states import (
    gather_initial_states,
)
from vllm.model_executor.layers.mamba.ops.scatter_states import (
    scatter_states,
)
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptMixedPrecisionConfig,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    sharded_weight_loader,
)
from vllm.model_executor.parameter import BasevLLMParameter, BlockQuantScaleParameter
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.kimi_k3.nvidia.kda_metadata import (
    KimiK3KDAAttentionBackend,
    KimiK3KDAMetadata,
)
from vllm.models.kimi_k3.nvidia.ops.kda_conv import (
    packed_causal_conv1d_fn,
    packed_causal_conv1d_supported,
)
from vllm.models.kimi_k3.nvidia.ops.recoverssm import (
    KDARecoverSSMRecords,
    kda_recoverssm_verify,
)
from vllm.models.kimi_k3.nvidia.recoverssm.kernels import (
    CuteRecoverSSMVerify,
    can_use_cute_recoverssm,
    compile_state_commit,
)
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated
from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig
from vllm.utils.flashinfer import (
    flashinfer_fused_kda_decode,
    flashinfer_packed_fused_kda_decode,
    flashinfer_recurrent_kda,
    has_flashinfer_fused_kda_decode,
    has_flashinfer_packed_fused_kda_decode,
    has_flashinfer_recurrent_kda,
)
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_manager_initialized,
)

logger = init_logger(__name__)

_KDA_GATE_LOGBOUND_MIN = -5.0


def a_log_weight_loader(
    shard_axis: int,
) -> Callable[[torch.Tensor, torch.Tensor], None]:
    """Load KDA A_log stored as either old 4D or current 1D weights."""

    def loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        tp_rank = get_tensor_model_parallel_rank()
        shard_size = param.data.shape[shard_axis]
        start_idx = tp_rank * shard_size

        if loaded_weight.dim() == 4:
            assert loaded_weight.shape[:2] == (1, 1), (
                f"Expected old A_log shape (1, 1, H, 1), got {loaded_weight.shape}"
            )
            assert loaded_weight.shape[-1] == 1, (
                f"Expected old A_log last dim to be 1, got {loaded_weight.shape}"
            )
            loaded_weight = loaded_weight.view(loaded_weight.shape[2])

        loaded_weight = loaded_weight.narrow(shard_axis, start_idx, shard_size)
        return default_weight_loader(param, loaded_weight)

    return loader


class _KimiGDNMergedColumnParallelLinear(MergedColumnParallelLinear):
    """Merged projection with one output replicated across TP ranks."""

    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        replicated_shard_id: int,
        tp_size: int,
        **kwargs,
    ) -> None:
        self.replicated_shard_id = replicated_shard_id
        output_sizes = output_sizes.copy()
        output_sizes[replicated_shard_id] *= tp_size
        super().__init__(input_size, output_sizes, **kwargs)

    def weight_loader(
        self,
        param: Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: tuple[int, ...] | int | None = None,
    ) -> None:
        tp_rank = self.tp_rank
        param_tp_rank = getattr(param, "tp_rank", None)
        replicate_block_scale = (
            isinstance(param, BlockQuantScaleParameter)
            and loaded_weight.shape[param.output_dim] < self.tp_size
        )
        if loaded_shard_id == self.replicated_shard_id or replicate_block_scale:
            self.tp_rank = 0
            if param_tp_rank is not None:
                param.tp_rank = 0
        try:
            super().weight_loader(param, loaded_weight, loaded_shard_id)
        finally:
            self.tp_rank = tp_rank
            if param_tp_rank is not None:
                param.tp_rank = param_tp_rank

    def weight_loader_v2(
        self,
        param: BasevLLMParameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: tuple[int, ...] | int | None = None,
    ) -> None:
        tp_rank = self.tp_rank
        param_tp_rank = getattr(param, "tp_rank", None)
        replicate_block_scale = (
            isinstance(param, BlockQuantScaleParameter)
            and loaded_weight.shape[param.output_dim] < self.tp_size
        )
        if loaded_shard_id == self.replicated_shard_id or replicate_block_scale:
            self.tp_rank = 0
            if param_tp_rank is not None:
                param.tp_rank = 0
        try:
            super().weight_loader_v2(param, loaded_weight, loaded_shard_id)
        finally:
            self.tp_rank = tp_rank
            if param_tp_rank is not None:
                param.tp_rank = param_tp_rank


def is_fused_kda_decode_supported(
    num_heads: int,
    head_dim: int,
    conv_width: int,
    num_spec: int,
    input_dtype: torch.dtype,
    conv_state_dtype: torch.dtype,
    recurrent_state_dtype: torch.dtype,
) -> bool:
    # The fused kernel handles both conv-state cache layouts (SD and DS); the
    # inner strides are selected from the tensor at launch time.
    if (
        num_heads not in (12, 24, 48, 96)
        or head_dim != 128
        or conv_width != 4
        or num_spec != 0
        or input_dtype != torch.bfloat16
        or conv_state_dtype != torch.bfloat16
        or recurrent_state_dtype != torch.float32
        or not hasattr(torch.ops._C, "fused_kda_decode")
    ):
        return False
    # SM90 is architecture-specific; SM10x and SM12x use family binaries.
    return (
        current_platform.is_device_capability(90)
        or current_platform.is_device_capability_family(100)
        or current_platform.is_device_capability_family(120)
    )


def is_flashinfer_fused_kda_decode_supported(
    num_heads: int,
    head_dim: int,
    conv_width: int,
    num_spec: int,
    input_dtype: torch.dtype,
    conv_state_dtype: torch.dtype,
    recurrent_state_dtype: torch.dtype,
) -> bool:
    if not has_flashinfer_fused_kda_decode():
        return False
    capability = current_platform.get_device_capability()
    if capability is None:
        return False
    return (
        current_platform.is_device_capability_family(100)
        and num_heads in (12, 24, 32, 48, 96)
        and head_dim == 128
        and conv_width == 4
        and num_spec == 0
        and input_dtype == torch.bfloat16
        and conv_state_dtype == torch.bfloat16
        and recurrent_state_dtype in (torch.float32, torch.bfloat16)
        and not is_conv_state_dim_first()
    )


def is_flashinfer_fused_kda_spec_decode_supported(
    num_heads: int,
    head_dim: int,
    conv_width: int,
    num_spec: int,
    input_dtype: torch.dtype,
    conv_state_dtype: torch.dtype,
    recurrent_state_dtype: torch.dtype,
    lower_bound: float | None,
    use_recoverssm: bool,
) -> bool:
    return (
        has_flashinfer_packed_fused_kda_decode()
        and current_platform.is_device_capability_family(100)
        and num_heads in (12, 24, 32, 48, 96)
        and head_dim == 128
        and conv_width == 4
        and 1 <= num_spec <= 7
        and input_dtype == torch.bfloat16
        and conv_state_dtype == torch.bfloat16
        and recurrent_state_dtype in (torch.float32, torch.bfloat16)
        and lower_bound is not None
        and lower_bound < 0
        and not use_recoverssm
        and not is_conv_state_dim_first()
    )


def resolve_kda_spec_decode_backend(
    backend: str,
    num_heads: int,
    head_dim: int,
    conv_width: int,
    num_spec: int,
    input_dtype: torch.dtype,
    conv_state_dtype: torch.dtype,
    recurrent_state_dtype: torch.dtype,
    lower_bound: float | None,
    use_recoverssm: bool,
) -> str:
    if backend not in ("auto", "native", "flashinfer"):
        raise ValueError(f"Unsupported KDA speculative decode backend: {backend}")
    supported = is_flashinfer_fused_kda_spec_decode_supported(
        num_heads,
        head_dim,
        conv_width,
        num_spec,
        input_dtype,
        conv_state_dtype,
        recurrent_state_dtype,
        lower_bound,
        use_recoverssm,
    )
    if backend == "flashinfer" and not supported:
        raise RuntimeError(
            "FlashInfer packed fused KDA decode requires its "
            "packed_fused_kda_decode API, CUDA SM10x, bfloat16 inputs and "
            "convolution state, float32 or bfloat16 recurrent state, D=128, "
            "W=4, a bounded gate, 1-7 speculative tokens, a supported head "
            "count, the SD convolution-state layout, and RecoverSSM disabled."
        )
    if supported and backend != "native":
        logger.info_once("Using FlashInfer packed fused KDA speculative decode.")
        return "flashinfer"
    return "native"


def resolve_kda_decode_backend(
    backend: str,
    num_heads: int,
    head_dim: int,
    conv_width: int,
    num_spec: int,
    input_dtype: torch.dtype,
    conv_state_dtype: torch.dtype,
    recurrent_state_dtype: torch.dtype,
) -> str:
    if backend not in ("auto", "native", "flashinfer", "triton"):
        raise ValueError(f"Unsupported KDA decode backend: {backend}")
    if backend == "triton":
        return "triton"

    native_supported = is_fused_kda_decode_supported(
        num_heads,
        head_dim,
        conv_width,
        num_spec,
        input_dtype,
        conv_state_dtype,
        recurrent_state_dtype,
    )
    if native_supported and backend in ("auto", "native"):
        logger.info_once("Using native fused KDA decode backend.")
        return "native"
    if backend == "native":
        raise RuntimeError(
            "Native fused KDA decode requires a supported CUDA architecture, "
            "bfloat16 activations and convolution state, float32 recurrent "
            "state, head_dim=128, convolution width 4, and no speculation."
        )

    flashinfer_supported = is_flashinfer_fused_kda_decode_supported(
        num_heads,
        head_dim,
        conv_width,
        num_spec,
        input_dtype,
        conv_state_dtype,
        recurrent_state_dtype,
    )
    if flashinfer_supported and backend == "flashinfer":
        logger.info_once("Using FlashInfer fused KDA decode backend.")
        return "flashinfer"
    if backend == "flashinfer":
        raise RuntimeError(
            "FlashInfer fused KDA decode requires CUDA SM100 family, "
            "bfloat16 activations and convolution state, bfloat16 or float32 "
            "recurrent state, head_dim=128, convolution width 4, no speculation."
        )
    return "triton"


def is_flashkda_supported(
    head_dim: int,
    input_dtype: torch.dtype,
    recurrent_state_dtype: torch.dtype,
    lower_bound: float | None,
) -> bool:
    if not current_platform.is_cuda():
        return False
    capability = current_platform.get_device_capability()
    return (
        capability is not None
        and capability.major in (9, 10, 12)
        and head_dim == 128
        and input_dtype == torch.bfloat16
        and recurrent_state_dtype in (torch.bfloat16, torch.float32)
        and lower_bound is not None
    )


def is_flashinfer_recurrent_kda_prefill_supported(
    head_dim: int,
    input_dtype: torch.dtype,
    recurrent_state_dtype: torch.dtype,
    lower_bound: float | None,
) -> bool:
    if not current_platform.is_cuda() or not has_flashinfer_recurrent_kda():
        return False
    capability = current_platform.get_device_capability()
    if capability is None:
        return False
    compute_capability = (capability.major, capability.minor)
    return (
        compute_capability in ((10, 0), (10, 3))
        and head_dim == 128
        and input_dtype == torch.bfloat16
        and recurrent_state_dtype == torch.bfloat16
        and lower_bound is not None
    )


def _flashkda_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    out: torch.Tensor,
    final_state: torch.Tensor,
    workspace: torch.Tensor,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    import vllm._flashkda_C  # noqa: F401

    # FlashKDA hardcodes dense Q/K/V/G strides. Beta may be row-strided because
    # FlashKDA consumes it directly (FLASHKDA_DIRECT_BETA=1) or transposes it
    # internally. `initial_state=None` zero-initializes in registers on cold
    # prefill while preserving FP32 state via `final_state`.
    torch.ops._flashkda_C.fwd(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        g.contiguous(),
        beta,
        q.shape[-1] ** -0.5,
        out,
        workspace,
        A_log.contiguous(),
        dt_bias.view(-1, q.shape[-1]).contiguous(),
        lower_bound,
        cu_seqlens=cu_seqlens.contiguous(),
        initial_state=(
            initial_state.contiguous() if initial_state is not None else None
        ),
        final_state=final_state,
        checkpoint_state=checkpoint_state,
        checkpoint_offsets=(
            checkpoint_offsets.contiguous() if checkpoint_offsets is not None else None
        ),
    )
    return out, final_state


_FLASHKDA_FUSED_CONV1D_OP_UNSET = object()
_FLASHKDA_FUSED_CONV1D_OP_CACHE: Callable[..., None] | None | object = (
    _FLASHKDA_FUSED_CONV1D_OP_UNSET
)


def _resolve_flashkda_fused_conv1d_op() -> Callable[..., None] | None:
    """Resolve and cache K1 inline conv1d op from _flashkda_C or flash_kda."""
    global _FLASHKDA_FUSED_CONV1D_OP_CACHE
    if _FLASHKDA_FUSED_CONV1D_OP_CACHE is not _FLASHKDA_FUSED_CONV1D_OP_UNSET:
        assert _FLASHKDA_FUSED_CONV1D_OP_CACHE is None or callable(
            _FLASHKDA_FUSED_CONV1D_OP_CACHE
        )
        return _FLASHKDA_FUSED_CONV1D_OP_CACHE
    resolved: Callable[..., None] | None = None
    try:
        import vllm._flashkda_C  # noqa: F401

        op = getattr(torch.ops._flashkda_C, "fwd_fused_conv1d", None)
        if op is not None:
            resolved = op
    except Exception:
        pass
    if resolved is None:
        try:
            import flash_kda  # noqa: F401

            op = getattr(torch.ops.flash_kda, "fwd_fused_conv1d", None)
            if op is not None:
                resolved = op
        except Exception:
            pass
    _FLASHKDA_FUSED_CONV1D_OP_CACHE = resolved
    return resolved


def _flashkda_fused_conv1d_supported(
    mixed_qkv: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    conv_state: torch.Tensor,
    local_projection_size: int,
    head_dim: int,
    min_tokens: int | None = None,
) -> bool:
    """Whether FlashKDA K1 fused width-4 causal conv1d + SiLU can run."""
    if min_tokens is None:
        min_tokens = int(
            getattr(
                globals().get("envs"),
                "VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D_MIN_TOKENS",
                8192,
            )
        )
    return (
        head_dim == 128
        and mixed_qkv.is_cuda
        and mixed_qkv.dim() == 2
        and mixed_qkv.size(0) >= max(1, int(min_tokens))
        and mixed_qkv.stride(1) == 1
        and (
            mixed_qkv.size(0) <= 1
            or mixed_qkv.stride(0) >= 3 * local_projection_size
        )
        and mixed_qkv.dtype == torch.bfloat16
        and mixed_qkv.size(1) == 3 * local_projection_size
        and conv_weight.is_cuda
        and conv_weight.dtype == torch.float32
        and conv_weight.dim() == 2
        and conv_weight.size(0) == 3 * local_projection_size
        and conv_weight.size(1) == 4
        and conv_state.is_cuda
        and conv_state.dtype in (torch.bfloat16, torch.float32)
        and conv_state.dim() == 3
        and conv_state.size(1) == 3 * local_projection_size
        and conv_state.size(2) >= 3
        and not (conv_state.size(0) > 1 and conv_state.stride(0) == 0)
        and (
            conv_bias is None
            or (
                conv_bias.is_cuda
                and conv_bias.dtype == torch.float32
                and conv_bias.dim() == 1
                and conv_bias.size(0) == 3 * local_projection_size
            )
        )
    )


def _flashkda_prefill_fused_conv1d(
    fused_op: Callable[..., None],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    conv_state_indices: torch.Tensor,
    conv_bias: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    out: torch.Tensor,
    v_conv_out: torch.Tensor,
    final_state: torch.Tensor,
    workspace: torch.Tensor,
    null_block_id: int = NULL_BLOCK_ID,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    fused_op(
        q,
        k,
        v,
        g.contiguous(),
        beta,
        q.shape[-1] ** -0.5,
        out,
        v_conv_out,
        workspace,
        A_log.contiguous(),
        dt_bias.view(-1, q.shape[-1]).contiguous(),
        lower_bound,
        cu_seqlens=cu_seqlens.contiguous(),
        conv_weight=conv_weight,
        conv_state=conv_state,
        conv_state_indices=conv_state_indices,
        conv_bias=(conv_bias.contiguous() if conv_bias is not None else None),
        has_initial_state=has_initial_state,
        null_block_id=int(null_block_id),
        initial_state=(
            initial_state.contiguous() if initial_state is not None else None
        ),
        final_state=final_state,
        checkpoint_state=checkpoint_state,
        checkpoint_offsets=(
            checkpoint_offsets.contiguous() if checkpoint_offsets is not None else None
        ),
    )
    return out, final_state


def _flashinfer_kda_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    out: torch.Tensor,
    seq_order: torch.Tensor | None = None,
    prefill_workspace: object | None = None,
    state_checkpoints: torch.Tensor | None = None,
    checkpoint_cu_starts: torch.Tensor | None = None,
    checkpoint_every_n_tokens: int = 0,
    checkpoint_state_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    result = flashinfer_recurrent_kda(
        q=q.contiguous(),
        k=k.contiguous(),
        v=v.contiguous(),
        g=raw_g.contiguous(),
        beta=raw_beta.contiguous(),
        A_log=A_log.contiguous(),
        dt_bias=dt_bias.contiguous(),
        scale=q.shape[-1] ** -0.5,
        initial_state=initial_state.contiguous(),
        output_final_state=False,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        lower_bound=lower_bound,
        cu_seqlens=cu_seqlens.contiguous(),
        output=out,
        beta_is_logit=True,
        seq_order=seq_order,
        prefill_workspace=prefill_workspace,
        state_checkpoints=state_checkpoints,
        checkpoint_cu_starts=checkpoint_cu_starts,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        checkpoint_state_indices=checkpoint_state_indices,
        backend="auto",
    )
    return result[0], initial_state


def resolve_kda_prefill_backend(
    backend: str,
    head_dim: int,
    input_dtype: torch.dtype,
    recurrent_state_dtype: torch.dtype,
    lower_bound: float | None,
) -> str:
    if backend not in ("auto", "triton", "flashkda", "flashinfer"):
        raise ValueError(f"Unsupported KDA prefill backend: {backend}")
    flashinfer_supported = is_flashinfer_recurrent_kda_prefill_supported(
        head_dim,
        input_dtype,
        recurrent_state_dtype,
        lower_bound,
    )
    flashkda_supported = is_flashkda_supported(
        head_dim,
        input_dtype,
        recurrent_state_dtype,
        lower_bound,
    )
    if backend == "flashinfer" and not flashinfer_supported:
        raise RuntimeError(
            "FlashInfer KDA prefill requires CUDA SM100 or SM103, bfloat16 "
            "activations and recurrent state, head_dim=128, a bounded KDA "
            "gate, and flashinfer-python 0.6.18 or newer."
        )
    if backend == "flashkda" and not flashkda_supported:
        raise RuntimeError(
            "FlashKDA requires CUDA SM90/SM10x/SM12x, bfloat16 input, "
            "bfloat16 or float32 recurrent state, head_dim=128, and a bounded "
            "KDA gate."
        )
    if flashinfer_supported and backend == "flashinfer":
        logger.info_once("Using FlashInfer KDA prefill backend.")
        return "flashinfer"
    if flashkda_supported and backend in ("auto", "flashkda"):
        logger.info_once("Using FlashKDA KDA prefill backend.")
        return "flashkda"
    return "triton"


def _make_decode_conv1d_weight_loader(
    dims: list[int],
    tp_size: int,
    tp_rank: int,
    decode_conv1d_weight: torch.Tensor | None,
) -> Callable[..., None]:
    sharded_dims = [dim // tp_size for dim in dims]

    def weight_loader(
        param: torch.Tensor,
        loaded_weight: torch.Tensor,
        loaded_shard_id: int,
    ) -> None:
        if loaded_weight.dim() == 2:
            loaded_weight = loaded_weight.unsqueeze(1)
        shard_size = sharded_dims[loaded_shard_id]
        source_start = tp_rank * shard_size
        target_start = sum(sharded_dims[:loaded_shard_id])
        loaded_shard = loaded_weight[source_start : source_start + shard_size]
        param.data[target_start : target_start + shard_size].copy_(loaded_shard)
        if decode_conv1d_weight is not None and not param.is_meta:
            decode_conv1d_weight[loaded_shard_id].copy_(
                loaded_shard.squeeze(1).transpose(0, 1)
            )

    return weight_loader


def _make_decode_norm_weight_loader(
    decode_norm_weight: torch.Tensor,
) -> Callable[..., None]:
    def weight_loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        default_weight_loader(param, loaded_weight)
        if not param.is_meta:
            decode_norm_weight.copy_(param.data)

    return weight_loader


class KimiK3DeltaAttention(GatedDeltaNetAttention):
    _supports_preallocated_core_attn_out: bool = True

    def get_attn_backend(self) -> type[AttentionBackend]:
        return KimiK3KDAAttentionBackend

    def get_state_dtype(
        self,
    ) -> tuple[torch.dtype, ...]:
        if self.model_config is None or self.cache_config is None:
            raise ValueError("model_config and cache_config must be set")
        return MambaStateDtypeCalculator.kda_state_dtype(
            self.model_config.dtype,
            self.cache_config.mamba_cache_dtype,
            self.cache_config.mamba_ssm_cache_dtype,
        )

    def get_state_shape(
        self,
    ) -> tuple[tuple[int, ...], ...]:
        return MambaStateShapeCalculator.kda_state_shape(
            self.tp_size,
            self.num_heads,
            self.head_dim,
            conv_kernel_size=self.conv_size,
            num_spec=self.num_spec,
        )

    def __init__(
        self,
        config: KimiLinearConfig,
        vllm_config: VllmConfig,
        prefix: str = "",
        aux_stream: torch.cuda.Stream | None = None,
        run_gemm_rs_ar: bool = False,
    ) -> None:
        super().__init__(config, vllm_config, prefix)
        self.use_recoverssm = self.cache_config.use_kda_recoverssm
        if self.cache_config.use_replayssm and not self.use_recoverssm:
            raise ValueError(
                "Kimi-K3 supports --use-replayssm only with speculative decoding"
            )
        self.spec_query_len = 1 + self.num_spec

        kda_config = config.linear_attn_config  # type: ignore[attr-defined]
        assert kda_config is not None, "linear_attn_config must be set"
        self.head_dim = kda_config["head_dim"]
        self.num_heads = kda_config["num_heads"]
        assert self.num_heads % self.tp_size == 0
        self.local_num_heads = divide(self.num_heads, self.tp_size)
        self.projection_size = self.head_dim * self.num_heads
        self.local_projection_size = divide(self.projection_size, self.tp_size)
        self.conv_size = kda_config["short_conv_kernel_size"]
        self.gate_lower_bound: float | None = kda_config.get("gate_lower_bound", None)
        if self.gate_lower_bound is not None:
            assert _KDA_GATE_LOGBOUND_MIN <= self.gate_lower_bound < 0, (
                "KDA gate lower bound must be in "
                f"[{_KDA_GATE_LOGBOUND_MIN}, 0). "
                f"Got {self.gate_lower_bound}."
            )
        assert kda_config.get("use_full_rank_gate", False), (
            "KimiK3DeltaAttention requires a full-rank gate"
        )
        self._projection_aux_stream = aux_stream
        self._projection_events = (
            (torch.cuda.Event(), torch.cuda.Event()) if aux_stream is not None else None
        )
        self._projection_overlap_max_tokens = 0

        # Keep f_a before the narrow beta shard, then align each TP-local row.
        qkvg_output_sizes = [self.projection_size] * 4
        in_proj_output_sizes = qkvg_output_sizes + [
            self.head_dim,
            self.num_heads,
        ]
        local_output_size = (
            4 * self.local_projection_size + self.head_dim + self.local_num_heads
        )
        in_proj_prefix = f"{prefix}.in_proj_qkvgfab"
        alignment = (
            128
            if isinstance(self.quant_config, ModelOptMixedPrecisionConfig)
            and self.quant_config._resolve_quant_algo(in_proj_prefix) == "FP8_PB_WO"
            else 16
        )
        self.in_proj_padding = -local_output_size % alignment
        self.in_proj_qkvgfab = _KimiGDNMergedColumnParallelLinear(
            self.hidden_size,
            in_proj_output_sizes,
            replicated_shard_id=4,
            tp_size=self.tp_size,
            padding_size=self.in_proj_padding,
            bias=False,
            quant_config=self.quant_config,
            prefix=in_proj_prefix,
        )

        self.f_b_proj = ColumnParallelLinear(
            self.head_dim,
            self.projection_size,
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.f_b_proj",
        )
        self.dt_bias = nn.Parameter(
            torch.empty(self.local_projection_size, dtype=torch.float32)
        )
        set_weight_attrs(self.dt_bias, {"weight_loader": sharded_weight_loader(0)})

        # One packed parameter and cache let decode run a single conv update.
        # Prefill slices them back into Q/K/V to obtain dense outputs cheaply.
        self.conv1d = ColumnParallelLinear(
            input_size=self.conv_size,
            output_size=3 * self.projection_size,
            bias=False,
            params_dtype=torch.float32,
            prefix=f"{prefix}.conv1d",
        )
        self.conv1d.weight.data = self.conv1d.weight.data.unsqueeze(1)
        # Keep a width-major copy for fused decode without changing the layout
        # consumed by the prefill and fallback decode kernels.
        conv_state_dtype, recurrent_state_dtype = self.get_state_dtype()[:2]
        additional_config = vllm_config.additional_config
        decode_backend = (
            additional_config.get("kda_decode_backend", "auto")
            if isinstance(additional_config, dict)
            else "auto"
        )
        self.kda_decode_backend = resolve_kda_decode_backend(
            decode_backend,
            self.local_num_heads,
            self.head_dim,
            self.conv_size,
            self.num_spec,
            vllm_config.model_config.dtype,
            conv_state_dtype,
            recurrent_state_dtype,
        )
        spec_decode_backend = (
            additional_config.get("kda_spec_decode_backend", "auto")
            if isinstance(additional_config, dict)
            else "auto"
        )
        self.kda_spec_decode_backend = resolve_kda_spec_decode_backend(
            spec_decode_backend,
            self.local_num_heads,
            self.head_dim,
            self.conv_size,
            self.num_spec,
            vllm_config.model_config.dtype,
            conv_state_dtype,
            recurrent_state_dtype,
            self.gate_lower_bound,
            self.use_recoverssm,
        )
        # RecoverSSM: this layer's verify records of a speculative step, and its
        # verify and commit kernels: "cute" (SM10x, the short convolution fused
        # into the verify) where they can run, else "triton".
        self.recoverssm_backend: Literal["cute", "triton"] | None = None
        self.recoverssm_records: KDARecoverSSMRecords | None = None
        self.recoverssm_verify: CuteRecoverSSMVerify | None = None
        self._recoverssm_max_num_seqs = vllm_config.scheduler_config.max_num_seqs
        self._recoverssm_num_kda_layers = len(kda_config["kda_layers"])
        self._recoverssm_activation_dtype = vllm_config.model_config.dtype
        if self.use_recoverssm:
            supported, reason = can_use_cute_recoverssm(
                head_dim=self.head_dim,
                window=self.spec_query_len,
                conv_width=self.conv_size,
                has_conv_bias=self.conv1d.bias is not None,
                activation_dtype=vllm_config.model_config.dtype,
                conv_state_dtype=conv_state_dtype,
                state_dtype=recurrent_state_dtype,
                conv_weight_dtype=self.conv1d.weight.dtype,
                lower_bound=self.gate_lower_bound,
            )
            self.recoverssm_backend = "cute" if supported else "triton"
            if self.recoverssm_backend == "triton":
                logger.info_once(
                    "Using the Triton KDA RecoverSSM verify and commit: the CuTe "
                    "kernels cannot run (%s).",
                    reason,
                )
            else:
                logger.info_once("Using the CuTe KDA RecoverSSM verify and commit.")
            self._init_recoverssm_device_state(self.conv1d.weight.device)
        decode_conv1d_weight = None
        if (
            self.kda_decode_backend != "triton"
            or self.kda_spec_decode_backend == "flashinfer"
        ):
            decode_conv1d_weight = torch.empty(
                3,
                self.conv_size,
                self.local_projection_size,
                dtype=self.conv1d.weight.dtype,
                device=self.conv1d.weight.device,
            )
        self.register_buffer(
            "decode_conv1d_weight", decode_conv1d_weight, persistent=False
        )
        delattr(self.conv1d.weight, "weight_loader")
        set_weight_attrs(
            self.conv1d.weight,
            {
                "weight_loader": _make_decode_conv1d_weight_loader(
                    [self.projection_size] * 3,
                    self.tp_size,
                    self.tp_rank,
                    decode_conv1d_weight,
                )
            },
        )

        self.A_log = nn.Parameter(
            torch.empty(self.local_num_heads, dtype=torch.float32)
        )
        set_weight_attrs(self.A_log, {"weight_loader": a_log_weight_loader(0)})

        backend = (
            additional_config.get("kda_prefill_backend", "auto")
            if isinstance(additional_config, dict)
            else "auto"
        )
        self.kda_prefill_backend = resolve_kda_prefill_backend(
            backend,
            self.head_dim,
            vllm_config.model_config.dtype,
            recurrent_state_dtype,
            self.gate_lower_bound,
        )
        self._flashkda_buffer_specs: (
            tuple[tuple[tuple[int, ...], torch.dtype], ...] | None
        ) = None
        self._flashinfer_buffer_specs: (
            tuple[tuple[tuple[int, ...], torch.dtype], ...] | None
        ) = None
        self._triton_checkpoint_spec: TritonKDACheckpointSpec | None = None
        self._checkpoint_exporter: FlashKDAPrefillCheckpointExporter | None = None
        if kda_prefill_checkpoint_alignment(self.kda_prefill_backend) is not None:
            self._checkpoint_exporter = FlashKDAPrefillCheckpointExporter(
                state_len=self.conv_size - 1
            )
        _, recurrent_state_shape = self.get_state_shape()
        scatter_states.register_warmup(
            state_shape=recurrent_state_shape,
            state_dtype=recurrent_state_dtype,
            indices_dtype=torch.int32,
            max_num_tokens=vllm_config.scheduler_config.max_num_seqs,
        )
        if self.kda_prefill_backend == "flashkda":
            T = vllm_config.scheduler_config.max_num_batched_tokens
            N = vllm_config.scheduler_config.max_num_seqs
            H, D = self.local_num_heads, self.head_dim
            import vllm._flashkda_C  # noqa: F401

            workspace_size = torch.ops._flashkda_C.get_workspace_size(T, H, N)
            use_fused_conv1d = (
                envs.VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D
                and _resolve_flashkda_fused_conv1d_op() is not None
            )
            conv_buf_spec = (
                ((1, T, H, D), self.model_config.dtype)
                if use_fused_conv1d
                else ((3, T, self.local_projection_size), self.model_config.dtype)
            )
            self._flashkda_buffer_specs = (
                ((1, T, H, D), self.model_config.dtype),
                ((N, H, D, D), self.get_state_dtype()[1]),
                ((N, H, D, D), self.get_state_dtype()[1]),
                ((workspace_size,), torch.uint8),
                conv_buf_spec,
            )
        elif self.kda_prefill_backend == "flashinfer":
            assert self.gate_lower_bound is not None
            T = vllm_config.scheduler_config.max_num_batched_tokens
            N = vllm_config.scheduler_config.max_num_seqs
            H, D = self.local_num_heads, self.head_dim
            state_dtype = self.get_state_dtype()[1]
            enable_prefix_caching = vllm_config.cache_config.enable_prefix_caching
            specs: list[tuple[tuple[int, ...], torch.dtype]] = [
                ((1, T, H, D), self.model_config.dtype)
            ]
            if enable_prefix_caching:
                specs.append(((N, H, D, D), state_dtype))
            self._flashinfer_buffer_specs = tuple(specs)
            FLASHINFER_KDA_PREFILL_KERNEL.register_warmup(
                lower_bound=self.gate_lower_bound,
                state_dtype=state_dtype,
                has_state_indices=False,
                enable_prefix_caching=enable_prefix_caching,
            )
        elif self.kda_prefill_backend == "triton":
            self._triton_checkpoint_spec = reserve_triton_kda_checkpoint_buffer(
                vllm_config,
                self.local_num_heads,
                self.head_dim,
                self.get_state_dtype()[1],
            )

        # Profiling skips attention, so reserve its runtime layout before the
        # KV cache is sized. Layers share the manager's grow-only allocation.
        if is_workspace_manager_initialized():
            if self._flashkda_buffer_specs is not None:
                current_workspace_manager().get_simultaneous(
                    *self._flashkda_buffer_specs
                )
            elif self._flashinfer_buffer_specs is not None:
                current_workspace_manager().get_simultaneous(
                    *self._flashinfer_buffer_specs
                )

        self.o_norm = FusedRMSNormGated(self.head_dim, activation="sigmoid")
        decode_norm_weight = None
        if decode_conv1d_weight is not None:
            decode_norm_weight = torch.empty(
                self.head_dim,
                dtype=torch.float32,
                device=self.o_norm.weight.device,
            )
        self.register_buffer("decode_norm_weight", decode_norm_weight, persistent=False)
        if decode_norm_weight is not None:
            # Upcast once while loading; direct BF16 norm weights slow the
            # fully fused decode kernel.
            if hasattr(self.o_norm.weight, "weight_loader"):
                delattr(self.o_norm.weight, "weight_loader")
            set_weight_attrs(
                self.o_norm.weight,
                {"weight_loader": _make_decode_norm_weight_loader(decode_norm_weight)},
            )
        self.o_proj = RowParallelLinear(
            self.projection_size,
            self.hidden_size,
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.gemm_rs_ar = None
        if run_gemm_rs_ar:
            from vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar import (
                get_gemm_rs_ar,
            )

            gemm_rs_ar = get_gemm_rs_ar()
            if gemm_rs_ar.can_run(self.o_proj):
                self.gemm_rs_ar = gemm_rs_ar
            else:
                gemm_rs_ar.warn_incompatible_projection()
        self._can_fuse_o_norm_o_proj_mxfp8 = False
        self._can_fuse_in_proj_mxfp8 = False
        compilation_config = vllm_config.compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    def _init_recoverssm_device_state(self, device: torch.device) -> None:
        if not self.use_recoverssm or device.type == "meta":
            return
        if (
            self.recoverssm_records is None
            or self.recoverssm_records.correction.device != device
            or self.recoverssm_records.key_gate.device != device
        ):
            max_num_seqs = self._recoverssm_max_num_seqs
            self.recoverssm_records = KDARecoverSSMRecords.allocate(
                max_num_seqs,
                self.local_num_heads,
                self.spec_query_len,
                self.head_dim,
                self._recoverssm_activation_dtype,
                device,
            )
            records_bytes = self._recoverssm_num_kda_layers * sum(
                t.numel() * t.element_size()
                for t in (
                    self.recoverssm_records.correction,
                    self.recoverssm_records.key_gate,
                )
            )
            logger.info_once(
                "Allocated the KDA RecoverSSM verify records: %.2f GiB in total "
                "for %d requests (%.2f MiB per request).",
                records_bytes / 2**30,
                max_num_seqs,
                records_bytes / max_num_seqs / 2**20,
            )
        if self.recoverssm_backend == "cute" and (
            self.recoverssm_verify is None
            or self.recoverssm_verify.device != device
            or self.recoverssm_verify.counter.device != device
        ):
            self.recoverssm_verify = CuteRecoverSSMVerify(
                num_heads=self.local_num_heads,
                window=self.spec_query_len,
                conv_dim_first=is_conv_state_dim_first(),
                conv_weight_dtype=self.conv1d.weight.dtype,
                device=device,
            )
            self.recoverssm_verify.compile()
            compile_state_commit(
                self.local_num_heads,
                self.spec_query_len,
                device,
                align=self.cache_config.enable_prefix_caching,
            )

    def process_weights_after_loading(self) -> None:
        self._init_recoverssm_device_state(self.conv1d.weight.device)
        self._can_fuse_o_norm_o_proj_mxfp8 = False
        self._can_fuse_in_proj_mxfp8 = False
        decode_attn_res_fuse = bool(
            getattr(envs, "VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE", False)
            or getattr(envs, "VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE", False)
        )
        sp_ag_mxfp8 = getattr(envs, "VLLM_KIMI_K3_SM120_SP_AG_MXFP8", False)
        defer_last_combine = int(getattr(envs, "VLLM_KIMI_K3_DEFER_LAST_COMBINE", 0))
        if (
            not (envs.VLLM_PREFILL_QUANT_FUSION or decode_attn_res_fuse or sp_ag_mxfp8)
            or not current_platform.is_cuda()
            or not current_platform.is_device_capability_family(120)
        ):
            return
        from vllm.model_executor.layers.fusion.mxfp8_swizzled import (
            swizzled_mxfp8_in_features,
        )

        allow_flashinfer_cutlass = getattr(
            envs, "VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE", None
        )

        # Detect whether in_proj_qkvgfab can consume prequantized MXFP8 rows
        # directly (used when VLLM_KIMI_K3_RING_HOP_OVERLAP=1,
        # VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE=1,
        # VLLM_KIMI_K3_SM120_SP_AG_MXFP8=1, or
        # VLLM_KIMI_K3_DEFER_LAST_COMBINE>=3).
        if (
            getattr(envs, "VLLM_KIMI_K3_RING_HOP_OVERLAP", False)
            or decode_attn_res_fuse
            or sp_ag_mxfp8
            or defer_last_combine >= 3
        ):
            in_proj = getattr(self, "in_proj_qkvgfab", None)
            hidden_size = int(getattr(self, "hidden_size", 0))
            if (
                hidden_size > 0
                and swizzled_mxfp8_in_features(
                    in_proj,
                    allow_flashinfer_cutlass=allow_flashinfer_cutlass,
                )
                == hidden_size
            ):
                assert in_proj is not None
                in_proj.prequantized_input = True
                self._can_fuse_in_proj_mxfp8 = True

        if not envs.VLLM_PREFILL_QUANT_FUSION or self.gemm_rs_ar is not None:
            return

        if (
            self.head_dim != 128
            or self.o_norm.bias is not None
            or self.o_norm.weight is None
            or self.o_norm.activation not in ("sigmoid", "silu", "swish")
            or getattr(self.o_proj, "bias", None) is not None
            or not getattr(self.o_proj, "input_is_parallel", True)
            or getattr(self.o_proj, "requires_unquantized_input", False)
        ):
            return

        expected_o_in = self.local_num_heads * self.head_dim
        if (
            expected_o_in > 0
            and swizzled_mxfp8_in_features(
                self.o_proj,
                allow_flashinfer_cutlass=allow_flashinfer_cutlass,
            )
            == expected_o_in
        ):
            self.o_proj.prequantized_input = True
            self._can_fuse_o_norm_o_proj_mxfp8 = True

    def get_cache_checkpoint_alignment(self) -> int | None:
        return kda_prefill_checkpoint_alignment(self.kda_prefill_backend)

    def can_consume_prequantized_mxfp8(self, hidden_states: torch.Tensor) -> bool:
        """Whether `_pre_attn_norm` may fuse swizzled MXFP8 quantization into
        AttnRes and hand the resulting `QuantizedActivation` straight into
        `in_proj_qkvgfab` (CUDA-Graph safe on SM120 decode)."""
        if not (
            (
                envs.VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE
                or getattr(envs, "VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE", False)
            )
            and getattr(self, "_can_fuse_in_proj_mxfp8", False)
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.ndim == 2
            and 0 < hidden_states.shape[0] <= 256
            and hidden_states.shape[1] == 7168
            and hidden_states.is_contiguous()
            and current_platform.is_cuda()
            and current_platform.is_device_capability(120)
            and not torch.compiler.is_compiling()
            and not envs.VLLM_BATCH_INVARIANT
        ):
            return False
        num_tokens = hidden_states.shape[0]
        if (
            self._projection_events is not None
            and self._projection_aux_stream is not None
            and num_tokens <= self._projection_overlap_max_tokens
        ):
            return False
        from vllm.model_executor.kernels.linear.decode_gemv import (
            linear_uses_decode_gemv,
        )

        return not linear_uses_decode_gemv(self.in_proj_qkvgfab, num_tokens)

    def can_consume_sp_ag_mxfp8(
        self,
        shard_hidden: torch.Tensor,
        full_num_tokens: int,
    ) -> bool:
        """Whether SP pre-attn norm may fuse packed MXFP8 quantization, gather
        packed int32 rows across TP, and feed `QuantizedActivation(kMxfp8Dynamic)`
        directly into `in_proj_qkvgfab` without BF16 materialization
        (CUDA-Graph safe on SM120 decode)."""
        if not (
            envs.VLLM_KIMI_K3_SM120_SP_AG_MXFP8
            and getattr(self, "_can_fuse_in_proj_mxfp8", False)
            and shard_hidden.is_cuda
            and shard_hidden.dtype == torch.bfloat16
            and shard_hidden.ndim == 2
            and 0 < shard_hidden.shape[0] <= 256
            and shard_hidden.shape[1] == 7168
            and shard_hidden.is_contiguous()
            and full_num_tokens > 0
            and current_platform.is_cuda()
            and current_platform.is_device_capability(120)
            and not torch.compiler.is_compiling()
            and not envs.VLLM_BATCH_INVARIANT
        ):
            return False
        if (
            self._projection_events is not None
            and self._projection_aux_stream is not None
            and full_num_tokens <= self._projection_overlap_max_tokens
        ):
            return False
        from vllm.model_executor.kernels.linear.decode_gemv import (
            linear_uses_decode_gemv,
        )

        return not linear_uses_decode_gemv(self.in_proj_qkvgfab, full_num_tokens)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        *,
        prequantized_mxfp8: QuantizedActivation | None = None,
    ) -> torch.Tensor:
        if prequantized_mxfp8 is not None:
            num_tokens = int(prequantized_mxfp8.orig_shape[0])
            out_dtype = prequantized_mxfp8.orig_dtype
            out_device = prequantized_mxfp8.data.device
        else:
            num_tokens = hidden_states.size(0)
            out_dtype = hidden_states.dtype
            out_device = hidden_states.device
        projection_events = self._projection_events
        projection_aux_stream = self._projection_aux_stream
        if (
            prequantized_mxfp8 is None
            and 0 < num_tokens <= self._projection_overlap_max_tokens
            and hidden_states.stride() == (self.hidden_size, 1)
            and projection_events is not None
            and projection_aux_stream is not None
            and torch.cuda.is_current_stream_capturing()
        ):
            from vllm.models.kimi_k3.nvidia.low_latency_gemm import (
                run_kda_projection_overlap,
            )

            projected_qkvg, g1, beta = run_kda_projection_overlap(
                hidden_states,
                self.in_proj_qkvgfab.weight,
                self.f_b_proj.weight,
                projection_aux_stream,
                projection_events,
            )
            mixed_qkv, g_proj_states = projected_qkvg.split(
                [3 * self.local_projection_size, self.local_projection_size],
                dim=-1,
            )
        else:
            in_proj_in: torch.Tensor | QuantizedActivation = (
                prequantized_mxfp8 if prequantized_mxfp8 is not None else hidden_states
            )
            projected_qkvgfab = self.in_proj_qkvgfab(in_proj_in)[0]
            split_sizes = [
                3 * self.local_projection_size,
                self.local_projection_size,
                self.head_dim,
                self.local_num_heads,
            ]
            if self.in_proj_padding:
                split_sizes.append(self.in_proj_padding)
            projected = projected_qkvgfab.split(split_sizes, dim=-1)
            mixed_qkv, g_proj_states, f_a, beta = projected[:4]
            g1 = self.f_b_proj(f_a)[0]

        beta = beta.unsqueeze(0)
        g1 = g1.reshape(1, num_tokens, self.local_num_heads, self.head_dim)
        g2 = g_proj_states.reshape(num_tokens, self.local_num_heads, self.head_dim)
        core_attn_out = torch.empty(
            (1, num_tokens, self.local_num_heads, self.head_dim),
            dtype=out_dtype,
            device=out_device,
        )
        fuse_o_norm_mxfp8 = False
        if (
            self._can_fuse_o_norm_o_proj_mxfp8
            and envs.VLLM_PREFILL_QUANT_FUSION
            and self.gemm_rs_ar is None
            and core_attn_out.is_cuda
            and g2.is_cuda
            and core_attn_out.dtype == torch.bfloat16
            and g2.dtype == torch.bfloat16
            and g2.ndim == 3
            and g2.stride(2) == 1
            and not torch.compiler.is_compiling()
            and not envs.VLLM_BATCH_INVARIANT
        ):
            from vllm.model_executor.kernels.linear.decode_gemv import (
                SM12X_DECODE_GEMV,
            )

            # Eager steps only: a CUDA graph keeps the BF16 o_proj input in its
            # capture and in the warmup before it, which prepares the b12x
            # plans the capture launches.
            fuse_o_norm_mxfp8 = (
                num_tokens > SM12X_DECODE_GEMV.max_rows
                and not in_cudagraph_capture_or_warmup()
            )
        skipped_o_norm_tokens = self._forward(
            mixed_qkv=mixed_qkv,
            g1=g1,
            g2=g2,
            beta=beta,
            core_attn_out=core_attn_out,
            skip_o_norm=fuse_o_norm_mxfp8,
        )
        if skipped_o_norm_tokens is not None:
            from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (  # noqa: E501
                rms_norm_gated_mxfp8_swizzled,
            )

            assert self.o_norm.weight is not None
            o_in = rms_norm_gated_mxfp8_swizzled(
                core_attn_out[0],
                g2,
                self.o_norm.weight,
                self.o_norm.eps,
                activation=self.o_norm.activation,
                num_valid_tokens=skipped_o_norm_tokens,
            )
            return self.o_proj(o_in)[0]
        core_attn_out = core_attn_out.reshape(num_tokens, self.local_projection_size)
        if self.gemm_rs_ar is not None and self.gemm_rs_ar.should_run(core_attn_out):
            return self.gemm_rs_ar.apply(core_attn_out, self.o_proj)
        return self.o_proj(core_attn_out)[0]

    def forward_preprojected_core(
        self,
        projected_qkvgfab: torch.Tensor,
        g1_flat: torch.Tensor,
        *,
        skip_o_norm: bool,
        core_attn_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int | None]:
        """Run KDA conv1d + recurrence from precomputed ``in_proj_qkvgfab`` and
        ``f_b_proj`` outputs, returning ``(core_attn_out, g2, skipped_o_norm_tokens)``
        so callers can pipeline ``(o_norm + o_proj)`` with reduce-scatter hops."""
        num_tokens = int(projected_qkvgfab.size(0))
        split_sizes = [
            3 * self.local_projection_size,
            self.local_projection_size,
            self.head_dim,
            self.local_num_heads,
        ]
        if self.in_proj_padding:
            split_sizes.append(self.in_proj_padding)
        projected = projected_qkvgfab.split(split_sizes, dim=-1)
        mixed_qkv, g_proj_states, _f_a, beta = projected[:4]
        beta = beta.unsqueeze(0)
        g1 = g1_flat.reshape(1, num_tokens, self.local_num_heads, self.head_dim)
        g2 = g_proj_states.reshape(num_tokens, self.local_num_heads, self.head_dim)
        expected_core_shape = (1, num_tokens, self.local_num_heads, self.head_dim)
        if core_attn_out is None:
            core_attn_out = torch.empty(
                expected_core_shape,
                dtype=projected_qkvgfab.dtype,
                device=projected_qkvgfab.device,
            )
        else:
            assert core_attn_out.shape == expected_core_shape
            assert core_attn_out.dtype == projected_qkvgfab.dtype
            assert core_attn_out.device == projected_qkvgfab.device
        skipped_o_norm_tokens = self._forward(
            mixed_qkv=mixed_qkv,
            g1=g1,
            g2=g2,
            beta=beta,
            core_attn_out=core_attn_out,
            skip_o_norm=skip_o_norm,
        )
        if (
            skipped_o_norm_tokens is None
            and get_forward_context().attn_metadata is None
        ):
            # Dummy/profile runs leave core_attn_out unwritten; zero it so
            # downstream streamed o_proj + FP4 RS never consumes uninitialized NaNs.
            core_attn_out.zero_()
        return core_attn_out, g2, skipped_o_norm_tokens

    def _recoverssm_verify(
        self,
        m: KimiK3KDAMetadata,
        mixed_qkv: torch.Tensor,
        raw_g: torch.Tensor,
        raw_beta: torch.Tensor,
        conv_weight: torch.Tensor,
        query_start_loc: torch.Tensor,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        """RecoverSSM verify of the speculative requests: the short convolution
        and the KDA recurrence from each request's checkpoint, which is left
        unchanged. The verify records it writes let the commit after sampling
        fold the accepted tokens in (KimiK3KDAMetadata.commit_recoverssm_state).
        """
        num_tokens = mixed_qkv.shape[0]
        if out is None:
            out = mixed_qkv.new_empty(
                (1, num_tokens, self.local_num_heads, self.head_dim)
            )
        assert m.spec_state_indices_tensor is not None
        assert m.num_accepted_tokens is not None
        state_indices = m.spec_state_indices_tensor[: m.num_spec_decodes, 0]
        records = self.recoverssm_records
        assert records is not None
        conv_state, state = self.kv_cache[:2]
        if self.recoverssm_backend == "cute":
            assert self.recoverssm_verify is not None
            assert self.gate_lower_bound is not None
            if self.recoverssm_verify(
                mixed_qkv=mixed_qkv,
                raw_gate=raw_g[0].flatten(-2),
                raw_beta=raw_beta[0],
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                lower_bound=self.gate_lower_bound,
                state=state,
                records=records,
                query_start_loc=query_start_loc,
                state_indices=state_indices,
                num_accepted_tokens=m.num_accepted_tokens,
                conv_state=conv_state,
                conv_weight=conv_weight,
                out=out[0].flatten(-2),
            ):
                return out
            # The CuTe verify declined misaligned activations: a mixed batch's
            # speculative tokens can start at an odd row of a projection whose
            # rows are not 16-byte aligned (e.g. the beta of the projection
            # overlap path under graph capture). The Triton verify runs instead,
            # leaving the same conv state, records and SSM state.

        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)
        mixed_qkv = causal_conv1d_update(
            mixed_qkv,
            conv_state,
            conv_weight,
            self.conv1d.bias,
            activation="silu",
            conv_state_indices=state_indices,
            num_accepted_tokens=m.num_accepted_tokens,
            query_start_loc=query_start_loc,
            max_query_len=self.spec_query_len,
            validate_data=False,
            out=torch.empty_like(mixed_qkv),
        )
        q, k, v = (
            rearrange(x, "n (h d) -> 1 n h d", d=self.head_dim)
            for x in mixed_qkv.split(self.local_projection_size, dim=-1)
        )
        return kda_recoverssm_verify(
            q=q,
            k=k,
            v=v,
            raw_g=raw_g,
            raw_beta=raw_beta,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            lower_bound=self.gate_lower_bound,
            checkpoint_state=state,
            records=records,
            query_start_loc=query_start_loc,
            state_indices=state_indices,
            spec_query_len=self.spec_query_len,
            out=out,
        )

    @eager_break_during_capture
    def _forward(
        self,
        mixed_qkv: torch.Tensor,
        g1: torch.Tensor,
        g2: torch.Tensor,
        beta: torch.Tensor,
        core_attn_out: torch.Tensor,
        skip_o_norm: bool = False,
    ) -> int | None:
        forward_context = get_forward_context()
        attn_metadata_raw = forward_context.attn_metadata
        if attn_metadata_raw is None:
            return None

        from vllm.models.kimi_k3.nvidia.ops.third_party.kda import (
            chunk_kda_with_fused_gate,
            fused_recurrent_kda,
            fused_recurrent_kda_packed_decode,
        )

        assert isinstance(attn_metadata_raw, dict)
        attn_metadata_narrowed = attn_metadata_raw.get(self.prefix)
        if attn_metadata_narrowed is None:
            return None
        assert isinstance(attn_metadata_narrowed, KimiK3KDAMetadata)
        m = attn_metadata_narrowed
        has_initial_state = m.has_initial_state
        non_spec_query_start_loc = m.non_spec_query_start_loc
        non_spec_state_indices_tensor = m.non_spec_state_indices_tensor
        spec_token_indx = m.spec_token_indx
        non_spec_token_indx = m.non_spec_token_indx
        spec_token_start = m.spec_token_start
        non_spec_token_start = m.non_spec_token_start
        spec_state_indices_tensor = m.spec_state_indices_tensor
        spec_query_start_loc = m.spec_query_start_loc
        num_accepted_tokens = m.num_accepted_tokens
        num_actual_tokens = m.num_actual_tokens
        checkpoint = m.checkpoint
        has_spec_decode = m.num_spec_decodes > 0
        mixed_qkv = mixed_qkv[:num_actual_tokens]
        g1 = g1[:, :num_actual_tokens]
        beta = beta[:, :num_actual_tokens]

        conv_state, recurrent_state = self.kv_cache[:2]
        # The convolution kernels consume (..., dim, width - 1).
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)

        if (
            self.kda_spec_decode_backend == "flashinfer"
            and has_spec_decode
            and m.num_prefills == 0
            and m.num_decodes == 0
        ):
            assert self.decode_conv1d_weight is not None
            assert self.decode_norm_weight is not None
            assert spec_state_indices_tensor is not None
            assert spec_query_start_loc is not None
            assert num_accepted_tokens is not None
            assert self.gate_lower_bound is not None
            # "Packed" is FlashInfer's name for the varlen T>1 speculative path.
            flashinfer_packed_fused_kda_decode(
                x=mixed_qkv,
                weight=self.decode_conv1d_weight,
                conv_state=conv_state,
                raw_gate=g1,
                raw_beta=beta,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                state_indices=spec_state_indices_tensor,
                query_start_loc=spec_query_start_loc,
                num_accepted_tokens=num_accepted_tokens,
                state=recurrent_state,
                output_gate=g2[:num_actual_tokens],
                norm_weight=self.decode_norm_weight,
                lower_bound=self.gate_lower_bound,
                norm_eps=self.o_norm.eps,
                output=core_attn_out[:, :num_actual_tokens],
            )
            return None

        if (
            self.kda_decode_backend != "triton"
            and self.decode_conv1d_weight is not None
            and self.decode_norm_weight is not None
            and not has_spec_decode
            and m.num_prefills == 0
            and m.num_decodes > 0
        ):
            assert non_spec_state_indices_tensor is not None
            state_indices = non_spec_state_indices_tensor[:num_actual_tokens]
            if self.kda_decode_backend == "flashinfer":
                flashinfer_fused_kda_decode(
                    x=mixed_qkv,
                    weight=self.decode_conv1d_weight,
                    conv_state=conv_state,
                    raw_gate=g1,
                    raw_beta=beta,
                    A_log=self.A_log,
                    dt_bias=self.dt_bias,
                    state_indices=state_indices,
                    state=recurrent_state,
                    output_gate=g2[:num_actual_tokens],
                    norm_weight=self.decode_norm_weight,
                    lower_bound=self.gate_lower_bound,
                    norm_eps=self.o_norm.eps,
                    output=core_attn_out[:, :num_actual_tokens],
                )
            else:
                ops.fused_kda_decode(
                    x=mixed_qkv,
                    weight=self.decode_conv1d_weight,
                    bias=self.conv1d.bias,
                    conv_state=conv_state,
                    raw_g=g1,
                    raw_beta=beta,
                    A_log=self.A_log,
                    dt_bias=self.dt_bias,
                    state_indices=state_indices,
                    state=recurrent_state,
                    out=core_attn_out[:, :num_actual_tokens],
                    lower_bound=self.gate_lower_bound,
                    output_gate=g2[:num_actual_tokens],
                    norm_weight=self.decode_norm_weight,
                    norm_eps=self.o_norm.eps,
                )
            return None

        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )
        q_conv_weight, k_conv_weight, v_conv_weight = conv_weights.split(
            self.local_projection_size, dim=0
        )
        q_conv_state, k_conv_state, v_conv_state = conv_state.split(
            self.local_projection_size, dim=-2
        )

        # Separate multi-query speculative tokens from prefill/plain decode.
        if has_spec_decode:
            if m.num_prefills == 0 and m.num_decodes == 0:
                mixed_qkv_spec = mixed_qkv
                g1_spec, beta_spec = g1, beta
                mixed_qkv_ns = g1_ns = beta_ns = None
            elif spec_token_start is not None:
                assert non_spec_token_start is not None
                spec_end = spec_token_start + m.num_spec_decode_tokens
                non_spec_end = (
                    non_spec_token_start + m.num_prefill_tokens + m.num_decode_tokens
                )
                spec_slice = slice(spec_token_start, spec_end)
                non_spec_slice = slice(non_spec_token_start, non_spec_end)
                mixed_qkv_spec = mixed_qkv[spec_slice]
                g1_spec, beta_spec = g1[:, spec_slice], beta[:, spec_slice]
                mixed_qkv_ns = mixed_qkv[non_spec_slice]
                g1_ns, beta_ns = g1[:, non_spec_slice], beta[:, non_spec_slice]
            else:
                assert spec_token_indx is not None
                assert non_spec_token_indx is not None
                mixed_qkv_spec = mixed_qkv.index_select(0, spec_token_indx)
                g1_spec = g1.index_select(1, spec_token_indx)
                beta_spec = beta.index_select(1, spec_token_indx)
                mixed_qkv_ns = mixed_qkv.index_select(0, non_spec_token_indx)
                g1_ns = g1.index_select(1, non_spec_token_indx)
                beta_ns = beta.index_select(1, non_spec_token_indx)
        else:
            mixed_qkv_spec = g1_spec = beta_spec = None
            mixed_qkv_ns, g1_ns, beta_ns = mixed_qkv, g1, beta

        # Spec-decode multi-query path.
        core_attn_out_spec = None
        if has_spec_decode:
            assert spec_state_indices_tensor is not None
            assert spec_query_start_loc is not None
            spec_cu_seqlens = spec_query_start_loc[: m.num_spec_decodes + 1]
            spec_out = (
                core_attn_out[:, : mixed_qkv_spec.shape[0]]
                if m.num_prefills == 0 and m.num_decodes == 0
                else None
            )
            if spec_token_start is not None:
                spec_out = core_attn_out[:, spec_slice]
            if self.use_recoverssm:
                core_attn_out_spec = self._recoverssm_verify(
                    m,
                    mixed_qkv_spec,
                    g1_spec,
                    beta_spec,
                    conv_weights,
                    spec_cu_seqlens,
                    spec_out,
                )
            else:
                mixed_qkv_spec = causal_conv1d_update(
                    mixed_qkv_spec,
                    conv_state,
                    conv_weights,
                    self.conv1d.bias,
                    activation="silu",
                    conv_state_indices=spec_state_indices_tensor[:, 0][
                        : m.num_spec_decodes
                    ],
                    num_accepted_tokens=num_accepted_tokens,
                    query_start_loc=spec_query_start_loc,
                    max_query_len=spec_state_indices_tensor.size(-1),
                    validate_data=False,
                    out=torch.empty_like(mixed_qkv_spec),
                )
                q_spec, k_spec, v_spec = (
                    rearrange(x, "n (h d) -> 1 n h d", d=self.head_dim)
                    for x in mixed_qkv_spec.split(self.local_projection_size, dim=-1)
                )
                core_attn_out_spec, _ = fused_recurrent_kda(
                    q=q_spec,
                    k=k_spec,
                    v=v_spec,
                    raw_g=g1_spec,
                    raw_beta=beta_spec,
                    A_log=self.A_log,
                    dt_bias=self.dt_bias,
                    lower_bound=self.gate_lower_bound,
                    initial_state=recurrent_state,
                    cu_seqlens=spec_cu_seqlens,
                    ssm_state_indices=spec_state_indices_tensor,
                    num_accepted_tokens=num_accepted_tokens,
                    out=spec_out,
                )

        # Prefill or plain-decode path.
        core_attn_out_non_spec = None
        if mixed_qkv_ns is not None:
            assert g1_ns is not None and beta_ns is not None
            non_spec_out = None
            if non_spec_token_start is not None:
                non_spec_out = core_attn_out[:, non_spec_slice]
            if m.num_prefills > 0:
                flashkda_ws: tuple[torch.Tensor, ...] | None = None
                conv_out_buf: torch.Tensor | None = None
                v_conv_buf: torch.Tensor | None = None
                fused_conv_op: Callable[..., None] | None = None
                if (
                    self.kda_prefill_backend == "flashkda"
                    and getattr(
                        globals().get("envs"),
                        "VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D",
                        False,
                    )
                ):
                    fused_conv_op = _resolve_flashkda_fused_conv1d_op()
                    if fused_conv_op is None:
                        logger.warning_once(
                            "VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D=1 requested, "
                            "but fwd_fused_conv1d is unavailable in "
                            "_flashkda_C/flash_kda; falling back to "
                            "packed_causal_conv1d_fn."
                        )

                use_fused_conv1d = (
                    fused_conv_op is not None
                    and has_initial_state is not None
                    and non_spec_query_start_loc is not None
                    and non_spec_state_indices_tensor is not None
                    and _flashkda_fused_conv1d_supported(
                        mixed_qkv_ns,
                        conv_weights,
                        self.conv1d.bias,
                        conv_state,
                        self.local_projection_size,
                        self.head_dim,
                    )
                )
                if (
                    self.kda_prefill_backend == "flashkda"
                    and self._flashkda_buffer_specs is not None
                    and is_workspace_manager_initialized()
                ):
                    flashkda_ws = tuple(
                        current_workspace_manager().get_simultaneous(
                            *self._flashkda_buffer_specs
                        )
                    )
                    if len(flashkda_ws) >= 5:
                        conv_ws = flashkda_ws[4]
                        n_conv = int(mixed_qkv_ns.size(0))
                        if (
                            conv_ws.dtype == mixed_qkv_ns.dtype
                            and conv_ws.device == mixed_qkv_ns.device
                        ):
                            if use_fused_conv1d and conv_ws.numel() >= (
                                n_conv * self.local_projection_size
                            ):
                                v_conv_buf = conv_ws.reshape(-1)[
                                    : n_conv * self.local_projection_size
                                ].view(1, n_conv, self.local_num_heads, self.head_dim)
                            elif (
                                not use_fused_conv1d
                                and conv_ws.ndim == 3
                                and conv_ws.size(0) == 3
                                and n_conv <= int(conv_ws.size(1))
                            ):
                                conv_out_buf = conv_ws.reshape(-1)[
                                    : 3 * n_conv * self.local_projection_size
                                ].view(3, n_conv, self.local_projection_size)

                q_ns, k_ns, v_ns = mixed_qkv_ns.split(
                    self.local_projection_size, dim=-1
                )

                # Separate convolution calls accept row-strided packed inputs
                # and produce dense Q/K/V without an additional V copy.
                def _prefill_conv(
                    x: torch.Tensor,
                    state: torch.Tensor,
                    weight: torch.Tensor,
                ) -> torch.Tensor:
                    return causal_conv1d_fn(
                        x.transpose(0, 1),
                        weight,
                        None,
                        activation="silu",
                        conv_states=state,
                        has_initial_state=has_initial_state,
                        cache_indices=non_spec_state_indices_tensor,
                        query_start_loc=non_spec_query_start_loc,
                        metadata=m,
                    ).transpose(0, 1)

                n_ns = q_ns.size(0)
                if use_fused_conv1d:
                    # Zero-copy raw strided views into mixed_qkv_ns; K1 runs
                    # width-4 causal conv1d + SiLU inline into shared memory
                    # for Q/K and dense v_conv_buf for K2.
                    q_ns = q_ns.view(1, n_ns, self.local_num_heads, self.head_dim)
                    k_ns = k_ns.view(1, n_ns, self.local_num_heads, self.head_dim)
                    v_ns = v_ns.view(1, n_ns, self.local_num_heads, self.head_dim)
                elif (
                    has_initial_state is not None
                    and non_spec_query_start_loc is not None
                    and non_spec_state_indices_tensor is not None
                    and packed_causal_conv1d_supported(
                        mixed_qkv_ns,
                        conv_weights,
                        conv_state,
                        self.local_projection_size,
                    )
                ):
                    # One launch over the packed Q|K|V columns: no FP32 copies of
                    # the inputs, same FP32 math and conv state as the stock calls.
                    q_ns, k_ns, v_ns = packed_causal_conv1d_fn(
                        mixed_qkv_ns,
                        conv_weights,
                        None,
                        conv_state,
                        non_spec_query_start_loc,
                        non_spec_state_indices_tensor,
                        has_initial_state,
                        self.local_projection_size,
                        out=conv_out_buf,
                    ).unbind(0)
                    q_ns = q_ns.reshape(1, n_ns, self.local_num_heads, self.head_dim)
                    k_ns = k_ns.reshape(1, n_ns, self.local_num_heads, self.head_dim)
                    v_ns = v_ns.reshape(1, n_ns, self.local_num_heads, self.head_dim)
                else:
                    q_ns = _prefill_conv(q_ns, q_conv_state, q_conv_weight)
                    k_ns = _prefill_conv(k_ns, k_conv_state, k_conv_weight)
                    v_ns = _prefill_conv(v_ns, v_conv_state, v_conv_weight)
                    q_ns = q_ns.reshape(1, n_ns, self.local_num_heads, self.head_dim)
                    k_ns = k_ns.reshape(1, n_ns, self.local_num_heads, self.head_dim)
                    v_ns = v_ns.reshape(1, n_ns, self.local_num_heads, self.head_dim)

                assert non_spec_state_indices_tensor is not None
                assert has_initial_state is not None
                num_sequences = int(non_spec_state_indices_tensor.shape[0])
                skip_cold_gather = (
                    self.kda_prefill_backend == "flashkda"
                    and not getattr(m, "any_has_initial_state", True)
                )
                initial_state: torch.Tensor | None = (
                    None
                    if skip_cold_gather
                    else gather_initial_states(
                        recurrent_state,
                        non_spec_state_indices_tensor,
                        has_initial_state,
                    )
                )
                if self.kda_prefill_backend == "flashkda":
                    assert self.gate_lower_bound is not None
                    assert self._flashkda_buffer_specs is not None
                    if flashkda_ws is None:
                        flashkda_ws = tuple(
                            current_workspace_manager().get_simultaneous(
                                *self._flashkda_buffer_specs
                            )
                        )
                    workspace_out, final_state, checkpoint_state, workspace = (
                        flashkda_ws[:4]
                    )
                    if use_fused_conv1d and v_conv_buf is None:
                        if (
                            len(flashkda_ws) >= 5
                            and flashkda_ws[4].dtype == mixed_qkv_ns.dtype
                            and flashkda_ws[4].device == mixed_qkv_ns.device
                            and flashkda_ws[4].numel()
                            >= n_ns * self.local_projection_size
                        ):
                            v_conv_buf = flashkda_ws[4].reshape(-1)[
                                : n_ns * self.local_projection_size
                            ].view(1, n_ns, self.local_num_heads, self.head_dim)
                        else:
                            v_conv_buf = torch.empty(
                                (1, n_ns, self.local_num_heads, self.head_dim),
                                dtype=mixed_qkv_ns.dtype,
                                device=mixed_qkv_ns.device,
                            )
                    flashkda_out = (
                        workspace_out if has_spec_decode else core_attn_out
                    )[:, : q_ns.shape[1]]
                    if non_spec_out is not None:
                        flashkda_out = non_spec_out
                    if checkpoint is not None:
                        assert non_spec_query_start_loc is not None
                        assert checkpoint.checkpoint_offsets.shape == (num_sequences,)
                        final_state = final_state[:num_sequences]
                        checkpoint_state = checkpoint_state[:num_sequences]
                        checkpoint_offsets = checkpoint.checkpoint_offsets
                        if use_fused_conv1d:
                            assert fused_conv_op is not None
                            assert v_conv_buf is not None
                            _flashkda_prefill_fused_conv1d(
                                fused_op=fused_conv_op,
                                q=q_ns,
                                k=k_ns,
                                v=v_ns,
                                g=g1_ns,
                                beta=beta_ns,
                                A_log=self.A_log,
                                dt_bias=self.dt_bias,
                                lower_bound=self.gate_lower_bound,
                                conv_weight=conv_weights,
                                conv_state=conv_state,
                                conv_state_indices=non_spec_state_indices_tensor,
                                conv_bias=self.conv1d.bias,
                                has_initial_state=(
                                    None if skip_cold_gather else has_initial_state
                                ),
                                initial_state=initial_state,
                                cu_seqlens=non_spec_query_start_loc,
                                out=flashkda_out,
                                v_conv_out=v_conv_buf,
                                final_state=final_state,
                                workspace=workspace,
                                null_block_id=NULL_BLOCK_ID,
                                checkpoint_state=checkpoint_state,
                                checkpoint_offsets=checkpoint_offsets,
                            )
                        else:
                            _flashkda_prefill(
                                q=q_ns,
                                k=k_ns,
                                v=v_ns,
                                g=g1_ns,
                                beta=beta_ns,
                                A_log=self.A_log,
                                dt_bias=self.dt_bias,
                                lower_bound=self.gate_lower_bound,
                                initial_state=initial_state,
                                cu_seqlens=non_spec_query_start_loc,
                                out=flashkda_out,
                                final_state=final_state,
                                workspace=workspace,
                                checkpoint_state=checkpoint_state,
                                checkpoint_offsets=checkpoint_offsets,
                            )
                        core_attn_out_non_spec = flashkda_out
                        last_recurrent_state = final_state
                        assert self._checkpoint_exporter is not None
                        self._checkpoint_exporter.export(
                            checkpoint,
                            raw_qkv=mixed_qkv_ns,
                            conv_state=conv_state,
                            recurrent_checkpoint=checkpoint_state,
                            recurrent_state=recurrent_state,
                            cu_seqlens=non_spec_query_start_loc,
                        )
                    else:
                        if use_fused_conv1d:
                            assert fused_conv_op is not None
                            assert v_conv_buf is not None
                            (
                                core_attn_out_non_spec,
                                last_recurrent_state,
                            ) = _flashkda_prefill_fused_conv1d(
                                fused_op=fused_conv_op,
                                q=q_ns,
                                k=k_ns,
                                v=v_ns,
                                g=g1_ns,
                                beta=beta_ns,
                                A_log=self.A_log,
                                dt_bias=self.dt_bias,
                                lower_bound=self.gate_lower_bound,
                                conv_weight=conv_weights,
                                conv_state=conv_state,
                                conv_state_indices=non_spec_state_indices_tensor,
                                conv_bias=self.conv1d.bias,
                                has_initial_state=(
                                    None if skip_cold_gather else has_initial_state
                                ),
                                initial_state=initial_state,
                                cu_seqlens=non_spec_query_start_loc,
                                out=flashkda_out,
                                v_conv_out=v_conv_buf,
                                final_state=final_state[:num_sequences],
                                workspace=workspace,
                                null_block_id=NULL_BLOCK_ID,
                            )
                        else:
                            (
                                core_attn_out_non_spec,
                                last_recurrent_state,
                            ) = _flashkda_prefill(
                                q=q_ns,
                                k=k_ns,
                                v=v_ns,
                                g=g1_ns,
                                beta=beta_ns,
                                A_log=self.A_log,
                                dt_bias=self.dt_bias,
                                lower_bound=self.gate_lower_bound,
                                initial_state=initial_state,
                                cu_seqlens=non_spec_query_start_loc,
                                out=flashkda_out,
                                final_state=final_state[:num_sequences],
                                workspace=workspace,
                            )
                elif self.kda_prefill_backend == "flashinfer":
                    assert initial_state is not None
                    assert self.gate_lower_bound is not None
                    assert m.flashinfer_prefill_query_start_loc is not None
                    if q_ns.shape[1] > num_sequences:
                        assert m.flashinfer_prefill_seq_order is not None
                    need_workspace_out = non_spec_out is None and has_spec_decode
                    flashinfer_out = (
                        core_attn_out[:, : q_ns.shape[1]]
                        if non_spec_out is None
                        else non_spec_out
                    )
                    plan = (
                        m.flashinfer_checkpoint_plan if checkpoint is not None else None
                    )
                    state_checkpoints = None
                    if need_workspace_out or checkpoint is not None:
                        assert self._flashinfer_buffer_specs is not None
                        bufs = current_workspace_manager().get_simultaneous(
                            *self._flashinfer_buffer_specs
                        )
                        if need_workspace_out:
                            flashinfer_out = bufs[0][:, : q_ns.shape[1]]
                        if checkpoint is not None:
                            assert plan is not None and plan.slots is not None
                            state_checkpoints = bufs[1][: plan.num_checkpoints]
                    (
                        core_attn_out_non_spec,
                        last_recurrent_state,
                    ) = _flashinfer_kda_prefill(
                        q=q_ns,
                        k=k_ns,
                        v=v_ns,
                        raw_g=g1_ns,
                        raw_beta=beta_ns,
                        A_log=self.A_log,
                        dt_bias=self.dt_bias,
                        lower_bound=self.gate_lower_bound,
                        initial_state=initial_state,
                        cu_seqlens=m.flashinfer_prefill_query_start_loc,
                        out=flashinfer_out,
                        seq_order=m.flashinfer_prefill_seq_order,
                        state_checkpoints=state_checkpoints,
                        checkpoint_cu_starts=(
                            plan.cu_starts if plan is not None else None
                        ),
                        checkpoint_every_n_tokens=(
                            plan.every_n_tokens if plan is not None else 0
                        ),
                        checkpoint_state_indices=(
                            plan.slots if plan is not None else None
                        ),
                    )
                    if checkpoint is not None:
                        assert self._checkpoint_exporter is not None
                        assert non_spec_query_start_loc is not None and plan is not None
                        self._checkpoint_exporter.export(
                            checkpoint,
                            raw_qkv=mixed_qkv_ns,
                            conv_state=conv_state,
                            recurrent_checkpoint=state_checkpoints,
                            recurrent_state=recurrent_state,
                            cu_seqlens=non_spec_query_start_loc,
                            recurrent_rows=plan.rows,
                        )
                else:
                    assert initial_state is not None
                    checkpoint_state, checkpoint_offsets = (
                        get_triton_kda_checkpoint_buffer(
                            checkpoint,
                            self._triton_checkpoint_spec,
                            num_sequences,
                        )
                    )
                    (
                        core_attn_out_non_spec,
                        last_recurrent_state,
                    ) = chunk_kda_with_fused_gate(
                        q=q_ns,
                        k=k_ns,
                        v=v_ns,
                        raw_g=g1_ns,
                        raw_beta=beta_ns,
                        A_log=self.A_log,
                        g_bias=self.dt_bias,
                        lower_bound=self.gate_lower_bound,
                        initial_state=initial_state,
                        output_final_state=True,
                        use_qk_l2norm_in_kernel=True,
                        cu_seqlens=non_spec_query_start_loc,
                        out=non_spec_out,
                        checkpoint_state=checkpoint_state,
                        checkpoint_offsets=checkpoint_offsets,
                    )
                    if checkpoint is not None:
                        assert self._checkpoint_exporter is not None
                        self._checkpoint_exporter.export(
                            checkpoint,
                            raw_qkv=mixed_qkv_ns,
                            conv_state=conv_state,
                            recurrent_checkpoint=checkpoint_state,
                            recurrent_state=recurrent_state,
                            cu_seqlens=non_spec_query_start_loc,
                        )
                if num_sequences > 0:
                    src_state = (
                        last_recurrent_state
                        if last_recurrent_state.dtype == recurrent_state.dtype
                        else last_recurrent_state.to(recurrent_state.dtype)
                    )
                    if (
                        (recurrent_state.is_cuda or recurrent_state.is_xpu)
                        and non_spec_state_indices_tensor is not None
                        and non_spec_state_indices_tensor.dtype
                        in (torch.int32, torch.int64)
                        and recurrent_state[0].is_contiguous()
                        and src_state[0].is_contiguous()
                        and (
                            recurrent_state.storage_offset()
                            * recurrent_state.element_size()
                            % 16
                            == 0
                        )
                        and (
                            recurrent_state.stride(0)
                            * recurrent_state.element_size()
                            % 16
                            == 0
                        )
                    ):
                        scatter_states(
                            recurrent_state,
                            src_state,
                            non_spec_state_indices_tensor,
                        )
                    else:
                        recurrent_state[non_spec_state_indices_tensor] = src_state
            else:
                # Pure non-speculative decode.
                assert non_spec_state_indices_tensor is not None
                decode_conv_indices = non_spec_state_indices_tensor[
                    : mixed_qkv_ns.size(0)
                ]
                packed_conv_out = torch.empty_like(mixed_qkv_ns)
                mixed_qkv_ns = causal_conv1d_update(
                    mixed_qkv_ns,
                    conv_state,
                    conv_weights,
                    self.conv1d.bias,
                    activation="silu",
                    conv_state_indices=decode_conv_indices,
                    validate_data=True,
                    out=packed_conv_out,
                )
                (
                    core_attn_out_non_spec,
                    _,
                ) = fused_recurrent_kda_packed_decode(
                    mixed_qkv=mixed_qkv_ns,
                    raw_g=g1_ns,
                    raw_beta=beta_ns,
                    A_log=self.A_log,
                    dt_bias=self.dt_bias,
                    lower_bound=self.gate_lower_bound,
                    initial_state=recurrent_state,
                    state_indices=decode_conv_indices,
                    out=non_spec_out,
                )

        # Restore the scheduler's original token order for mixed batches.
        if core_attn_out_spec is not None and core_attn_out_non_spec is not None:
            if spec_token_start is None:
                assert spec_token_indx is not None
                assert non_spec_token_indx is not None
                core_attn_out.index_copy_(1, spec_token_indx, core_attn_out_spec)
                core_attn_out.index_copy_(
                    1, non_spec_token_indx, core_attn_out_non_spec
                )
        elif core_attn_out_non_spec is not None:
            if (
                self.kda_prefill_backend not in ("flashkda", "flashinfer")
                or m.num_prefills == 0
            ):
                # TODO: decode kernels write directly to core_attn_out
                core_attn_out[0, :num_actual_tokens] = core_attn_out_non_spec[
                    0, :num_actual_tokens
                ]
        else:
            assert core_attn_out_spec is not None
        if skip_o_norm:
            return int(num_actual_tokens)
        # Triton normalizes in place, so this is a self-copy with no device
        # work. Keep it for the out-of-place native implementation.
        core_attn_out.copy_(self.o_norm(core_attn_out, g2))
        return None
