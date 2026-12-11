# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

import vllm.envs as envs
from vllm.config import get_current_vllm_config
from vllm.distributed import (
    GroupCoordinator,
    get_ep_group,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import (
    FusedMoEPrepareAndFinalize,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize import (
    AllToAllBatchedPrepareAndFinalize,
    BatchedPrepareAndFinalize,
    make_moe_prepare_and_finalize_naive_dp_ep,
    make_moe_prepare_and_finalize_no_dp_ep,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.passthrough import (
    PassThroughPrepareAndFinalize,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.platforms import current_platform
from vllm.utils import cuda_green_ctx
from vllm.utils.cuda_green_ctx import (
    get_or_create_comm_green_streams,
    get_or_create_compute_aux_stream,
)
from vllm.utils.math_utils import cdiv

if TYPE_CHECKING:
    from flashinfer.fused_moe import QuantFormat


@dataclass(frozen=True, slots=True)
class FlashInferOneSidedDispatchLayout:
    dispatch_format: "QuantFormat"
    extra_payload_bytes_per_token: int = 0


def flashinfer_one_sided_dispatch_layout(
    hidden_dim: int,
    quant_config: FusedMoEQuantConfig,
    input_dtype: torch.dtype | None = None,
) -> FlashInferOneSidedDispatchLayout:
    """Return the one-sided activation payload layout."""
    if input_dtype is not None and input_dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(
            "flashinfer_nvlink_one_sided unpacked inputs must be float16 "
            f"or bfloat16, got {input_dtype}"
        )

    from flashinfer.fused_moe import QuantFormat

    if input_dtype is not None:
        return FlashInferOneSidedDispatchLayout(
            QuantFormat.FP16 if input_dtype == torch.float16 else QuantFormat.BF16
        )
    if quant_config.quant_dtype is None:
        return FlashInferOneSidedDispatchLayout(QuantFormat.BF16)
    if quant_config.quant_dtype == "nvfp4":
        return FlashInferOneSidedDispatchLayout(QuantFormat.NVFP4)
    if quant_config.quant_dtype == "mxfp8":
        align = quant_config.mx_alignment
        padded_k = (
            ((hidden_dim + align - 1) // align) * align if align > 0 else hidden_dim
        )
        # FI accounts for the logical row's scales; include vLLM's padding.
        extra_scale_bytes = padded_k // 32 - (hidden_dim + 31) // 32
        return FlashInferOneSidedDispatchLayout(
            QuantFormat.MXFP8, max(0, extra_scale_bytes)
        )
    if (
        quant_config.use_fp8_w8a8
        and quant_config.quant_dtype == current_platform.fp8_dtype()
        and quant_config.block_shape == [128, 128]
    ):
        if hidden_dim % 128 != 0:
            raise NotImplementedError(
                "flashinfer_nvlink_one_sided DeepSeek Blockwise FP8 dispatch "
                f"requires hidden_dim divisible by 128; got {hidden_dim}"
            )
        return FlashInferOneSidedDispatchLayout(QuantFormat.DeepSeekFp8)
    raise NotImplementedError(
        "flashinfer_nvlink_one_sided dispatch supports nvfp4, mxfp8, "
        "DeepSeek Blockwise FP8 (E4M3 with FP32 1x128 scales), and bf16 "
        "(quant_dtype=None) today; got "
        f"quant_dtype={quant_config.quant_dtype!r}, "
        f"use_fp8_w8a8={quant_config.use_fp8_w8a8!r}, "
        f"block_shape={quant_config.block_shape!r}"
    )


logger = init_logger(__name__)


def get_ep_all2all_manager(
    ep_group: GroupCoordinator | None = None,
) -> Any:
    if ep_group is None:
        ep_group = get_ep_group()
    device_communicator = ep_group.device_communicator
    assert device_communicator is not None
    all2all_manager = device_communicator.all2all_manager
    assert all2all_manager is not None
    return all2all_manager


def maybe_roundup_layer_hidden_size(
    hidden_size: int,
    act_dtype: torch.dtype,
    moe_parallel_config: FusedMoEParallelConfig,
) -> int:
    """Given layer hidden size and MoE configurations, round up hidden_size
    if necessary.

    Args:
        hidden_size: Layer hidden-size
        act_dtype: Data type of the layer activations.
        moe_parallel_config: Fused MoE parallelization strategy configuration.

    Return:
        Rounded up hidden_size if rounding up is required based on the configs
        and all2all backend.
        Original hidden size otherwise.

    """
    if moe_parallel_config.use_deepep_ht_kernels:
        from .prepare_finalize.deepep_ht import DeepEPHTPrepareAndFinalize

        hidden_size = DeepEPHTPrepareAndFinalize.maybe_roundup_layer_hidden_size(
            hidden_size, act_dtype
        )

    if moe_parallel_config.use_deepep_ll_kernels:
        from .prepare_finalize.deepep_ll import DeepEPLLPrepareAndFinalize

        hidden_size = DeepEPLLPrepareAndFinalize.maybe_roundup_layer_hidden_size(
            hidden_size
        )

    if moe_parallel_config.use_deepep_v2_kernels:
        from .prepare_finalize.deepep_v2 import DeepEPV2PrepareAndFinalize

        hidden_size = DeepEPV2PrepareAndFinalize.maybe_roundup_layer_hidden_size(
            hidden_size, act_dtype
        )

    if moe_parallel_config.use_nixl_ep_kernels:
        from .prepare_finalize.nixl_ep import NixlEPPrepareAndFinalize

        hidden_size = NixlEPPrepareAndFinalize.maybe_roundup_layer_hidden_size(
            hidden_size
        )

    if moe_parallel_config.use_fi_rdma_kernels:
        from .prepare_finalize.flashinfer_rdma import FlashInferRdmaPrepareAndFinalize

        hidden_size = FlashInferRdmaPrepareAndFinalize.maybe_roundup_layer_hidden_size(
            hidden_size
        )

    if moe_parallel_config.use_fi_ep_ll_kernels:
        from .prepare_finalize.flashinfer_ep_ll import (
            FlashInferEPLLPrepareAndFinalize,
        )

        hidden_size = FlashInferEPLLPrepareAndFinalize.maybe_roundup_layer_hidden_size(
            hidden_size
        )

    return hidden_size


# Elements per E8M0 exponent in AITER's per_1x32 MXFP8 activation quant.
MXFP8_GROUP_SIZE = 32


def maybe_make_prepare_finalize(
    moe: FusedMoEConfig,
    quant_config: FusedMoEQuantConfig | None,
    routing_tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    allow_new_interface: bool = False,
    use_monolithic: bool = False,
    all2all_manager: Any | None = None,
    input_dtype: torch.dtype | None = None,
    expert_input_alignment: int = 1,
) -> FusedMoEPrepareAndFinalize | None:
    if moe.moe_parallel_config.use_passthrough_all2all:
        # The experts dispatch and combine themselves, in every EP topology.
        return PassThroughPrepareAndFinalize()

    if not moe.moe_parallel_config.use_all2all_kernels:
        if not allow_new_interface:
            return None

        # Opt-in XPU batched path: reorganize tokens into E x T x K locally
        # (no all-to-all) so BatchedTritonExperts (moe_mmk TD) can run.
        if current_platform.is_xpu() and moe.moe_backend == "batched_triton":
            return BatchedPrepareAndFinalize(
                max_num_tokens=moe.max_num_tokens,
                num_local_experts=moe.num_local_experts,
                num_dispatchers=1,
                rank=moe.moe_parallel_config.ep_rank,
            )

        # For DP/TP case, fall back to naive P/F.
        if moe.moe_parallel_config.dp_size > 1:
            logger.info_once(
                "Detected DP deployment with no --enable-expert-parallel. "
                "Falling back to AllGather+ReduceScatter dispatch/combine."
            )
            if all2all_manager is None:
                all2all_manager = get_ep_all2all_manager()
            return make_moe_prepare_and_finalize_naive_dp_ep(
                is_sequence_parallel=moe.moe_parallel_config.is_sequence_parallel,
                num_dispatchers=all2all_manager.world_size,
                use_monolithic=use_monolithic,
            )
        else:
            return make_moe_prepare_and_finalize_no_dp_ep(use_monolithic)

    if all2all_manager is None:
        all2all_manager = get_ep_all2all_manager()

    prepare_finalize: FusedMoEPrepareAndFinalize | None = None

    if moe.use_deepep_ht_kernels:
        from .prepare_finalize.deepep_ht import DeepEPHTPrepareAndFinalize

        assert moe.dp_size == all2all_manager.dp_world_size

        all_to_all_args: dict[str, Any] = dict()
        handle = all2all_manager.get_handle(all_to_all_args)
        prepare_finalize = DeepEPHTPrepareAndFinalize(
            handle,
            num_dispatchers=all2all_manager.world_size,
            dp_size=all2all_manager.dp_world_size,
            rank_expert_offset=all2all_manager.rank * moe.num_local_experts,
        )

    elif moe.use_deepep_ll_kernels:
        from .prepare_finalize.deepep_ll import (
            DEEPEP_QUANT_BLOCK_SHAPE,
            DeepEPLLPrepareAndFinalize,
        )

        assert quant_config is not None
        global_to_physical = physical_to_global = local_expert_global_ids = None
        if routing_tables is not None:
            (
                global_to_physical,
                physical_to_global,
                local_expert_global_ids,
            ) = routing_tables
        all_to_all_args = dict(
            max_num_tokens_per_dp_rank=moe.max_num_tokens,
            token_hidden_size=moe.hidden_dim,
            num_ep_ranks=all2all_manager.world_size,
            num_global_experts=moe.num_experts,
            num_local_experts=moe.num_experts // all2all_manager.world_size,
        )
        handle = all2all_manager.get_handle(all_to_all_args)

        # Note: We may want to use FP8 dispatch just to reduce
        # data movement.
        use_fp8_dispatch = (
            quant_config.quant_dtype == current_platform.fp8_dtype()
            and quant_config.block_shape == DEEPEP_QUANT_BLOCK_SHAPE
        )

        prepare_finalize = DeepEPLLPrepareAndFinalize(
            handle,
            max_tokens_per_rank=moe.max_num_tokens,
            num_dispatchers=all2all_manager.world_size,
            use_fp8_dispatch=use_fp8_dispatch,
            global_to_physical=global_to_physical,
            physical_to_global=physical_to_global,
            local_expert_global_ids=local_expert_global_ids,
        )
    elif moe.use_deepep_v2_kernels:
        from .prepare_finalize.deepep_v2 import (
            FP8_WIRE_GROUP,
            DeepEPV2PrepareAndFinalize,
        )

        assert moe.dp_size == all2all_manager.dp_world_size

        use_fp8_dispatch = (
            quant_config is not None
            and quant_config.quant_dtype == current_platform.fp8_dtype()
            and quant_config.is_block_quantized
        )
        fp8_wire = (
            envs.VLLM_DEEPEP_V2_DISPATCH_DTYPE == "fp8"
            and (input_dtype or moe.in_dtype) == torch.bfloat16
            and moe.hidden_dim % FP8_WIRE_GROUP == 0
            and quant_config is not None
            and not quant_config.is_quantized
        )
        use_fp8_dispatch = use_fp8_dispatch or fp8_wire
        # With sequence parallelism, each EP rank dispatches at most a
        # ceil(max_num_tokens / sp_size) shard of its DP rank's batch.
        sp_size = moe.moe_parallel_config.sp_size
        max_tokens_per_rank = cdiv(moe.max_num_tokens, sp_size)
        all_to_all_args = dict(
            num_max_tokens_per_rank=max_tokens_per_rank,
            hidden=moe.hidden_dim,
            num_topk=moe.experts_per_token,
            num_experts=moe.num_experts,
            use_fp8_dispatch=use_fp8_dispatch,
        )
        handle = all2all_manager.get_handle(all_to_all_args)
        kernel_config = get_current_vllm_config().kernel_config
        prepare_finalize = DeepEPV2PrepareAndFinalize(
            buffer=handle,
            num_dispatchers=all2all_manager.world_size,
            dp_size=all2all_manager.dp_world_size,
            rank_expert_offset=all2all_manager.rank * moe.num_local_experts,
            num_experts=moe.num_experts,
            num_topk=moe.experts_per_token,
            use_fp8_dispatch=use_fp8_dispatch,
            sp_size=sp_size,
            fp8_wire=fp8_wire,
            do_expand=kernel_config.deepep_v2_do_expand,
            do_cpu_sync=kernel_config.deepep_v2_do_cpu_sync,
            expert_alignment=expert_input_alignment,
        )

    elif moe.use_moonep_kernels:
        from .prepare_finalize.moonep import (
            MOONEP_DEFAULT_NUM_PREFETCH_SLOTS,
            MOONEP_DEFAULT_NUM_SMS,
            MOONEP_DEFAULT_TOKEN_PADDING,
            MoonEPPrepareAndFinalize,
        )

        all_to_all_args = dict(
            max_num_tokens_per_dp_rank=moe.max_num_tokens,
            token_hidden_size=moe.hidden_dim,
            num_topk=moe.experts_per_token,
            num_global_experts=moe.num_experts,
            num_prefetch_slots=MOONEP_DEFAULT_NUM_PREFETCH_SLOTS,
            token_padding=MOONEP_DEFAULT_TOKEN_PADDING,
            num_sms=MOONEP_DEFAULT_NUM_SMS,
        )
        handle = all2all_manager.get_handle(all_to_all_args)

        # The [E+B] weight layout is picked up from the experts (their
        # process_weights_after_loading hook) once the layer has loaded and
        # converted its weights.
        prepare_finalize = MoonEPPrepareAndFinalize(
            buffer_pool=handle,
            max_tokens_per_rank=moe.max_num_tokens,
            num_dispatchers=all2all_manager.world_size,
            num_global_experts=moe.num_experts,
        )

    elif moe.use_mori_epv2_kernels:
        from .prepare_finalize.mori_epv2 import MoriEPv2PrepareAndFinalize

        num_local_experts = moe.num_experts // all2all_manager.world_size
        # MORI EPv2 routes expert e to rank e // num_local_experts, so every rank
        # must hold the same number of experts.
        if num_local_experts * all2all_manager.world_size != moe.num_experts:
            raise ValueError(
                f"MORI EPv2 needs the {moe.num_experts} experts to split evenly "
                f"over {all2all_manager.world_size} expert-parallel ranks"
            )
        all_to_all_args = dict(
            hidden_dim=moe.hidden_dim,
            max_num_inp_token_per_rank=moe.max_num_tokens,
            num_experts_per_rank=num_local_experts,
            num_experts_per_token=moe.experts_per_token,
        )
        handle = all2all_manager.get_handle(all_to_all_args)
        prepare_finalize = MoriEPv2PrepareAndFinalize(
            handle,
            max_tokens_per_rank=moe.max_num_tokens,
            num_dispatchers=all2all_manager.world_size,
            num_local_experts=num_local_experts,
            rank_expert_offset=all2all_manager.rank * num_local_experts,
        )

    elif moe.use_mori_epv1_kernels:
        from .prepare_finalize.mori import MoriPrepareAndFinalize

        assert quant_config is not None

        # MXFP4 activations are dispatched as packed FP4 with their e8m0
        # block scales, which the experts consume without re-quantizing.
        use_fp4_dispatch = quant_config.use_mxfp4_w4a4
        # Experts that quantize their BF16 input to group-32 MXFP8 themselves
        # say so in the quant config. Doing that in prepare() instead means a
        # token is quantized once by the rank that owns it rather than once
        # per rank it was replicated to, and halves the dispatch payload.
        use_mxfp8_dispatch = (
            not use_fp4_dispatch
            and quant_config.deferred_activation_key == kMxfp8Dynamic
        )
        # Note: We may want to use FP8 dispatch just to reduce
        # data movement.
        use_fp8_dispatch = not (use_fp4_dispatch or use_mxfp8_dispatch) and (
            quant_config.is_per_act_token
            or quant_config.is_block_quantized
            or quant_config.is_per_tensor
        )
        if use_mxfp8_dispatch:
            # One e8m0 scale per 32-element block, one byte each, not the fp32
            # the per-token/per-tensor FP8 paths below assume.
            quant_dtype = current_platform.fp8_dtype()
            scale_dim = moe.hidden_dim // MXFP8_GROUP_SIZE
            scale_type_size = torch.float8_e8m0fnu.itemsize
        elif use_fp4_dispatch:
            # One e8m0 scale per 32-element block. token_hidden_size stays
            # the unpacked hidden size: mori sizes its token buffers by the
            # BF16 input type, which also covers the BF16 combine.
            quant_dtype = torch.float4_e2m1fn_x2
            scale_dim = moe.hidden_dim // 32
            scale_type_size = torch.float8_e8m0fnu.itemsize
        elif use_fp8_dispatch:
            # For PTPC (per token per channel) or per-tensor quant,
            # scale dim is 1. For 1x128 quant, scale dim is
            # hidden_dim // 128
            quant_dtype = quant_config.quant_dtype
            scale_dim = (
                1
                if (quant_config.is_per_act_token or quant_config.is_per_tensor)
                else moe.hidden_dim // 128
            )
            scale_type_size = torch.float32.itemsize
        else:
            # Unquantized dispatch (e.g. AITER with defer_input_quant):
            # dispatch raw BF16/FP16 data, no scales needed.
            quant_dtype = moe.in_dtype
            scale_dim = 0
            scale_type_size = 0
        all_to_all_args = dict(
            rank=all2all_manager.rank,
            num_ep_ranks=all2all_manager.world_size,
            quant_dtype=quant_dtype,
            token_hidden_size=moe.hidden_dim,
            scale_dim=scale_dim,
            scale_type_size=scale_type_size,
            max_num_tokens_per_dp_rank=moe.max_num_tokens,
            input_dtype=moe.in_dtype,
            num_local_experts=moe.num_experts // all2all_manager.world_size,
            num_experts_per_token=moe.experts_per_token,
        )
        handle = all2all_manager.get_handle(all_to_all_args)

        prepare_finalize = MoriPrepareAndFinalize(
            handle,
            max_tokens_per_rank=moe.max_num_tokens,
            num_dispatchers=all2all_manager.world_size,
            use_fp8_dispatch=use_fp8_dispatch,
            use_fp4_dispatch=use_fp4_dispatch,
            use_mxfp8_dispatch=use_mxfp8_dispatch,
        )

    elif moe.use_fi_nvl_two_sided_kernels:
        from .prepare_finalize.flashinfer_nvlink_two_sided import (
            FlashInferNVLinkTwoSidedPrepareAndFinalize,
        )

        assert quant_config is not None
        prepare_finalize = FlashInferNVLinkTwoSidedPrepareAndFinalize(
            max_num_tokens=(
                get_current_vllm_config().scheduler_config.max_num_batched_tokens
            ),
            top_k=moe.experts_per_token,
            num_experts=moe.num_experts,
            hidden_size=moe.hidden_dim,
            num_dispatchers=all2all_manager.world_size,
        )

    elif moe.use_fi_nvl_one_sided_kernels:
        from .prepare_finalize.flashinfer_nvlink_one_sided import (
            FlashInferNVLinkOneSidedPrepareAndFinalize,
        )

        assert quant_config is not None
        max_num_tokens = (
            get_current_vllm_config().scheduler_config.max_num_batched_tokens
        )
        dispatch_layout = flashinfer_one_sided_dispatch_layout(
            moe.hidden_dim, quant_config, input_dtype=input_dtype
        )
        prepare_finalize = FlashInferNVLinkOneSidedPrepareAndFinalize(
            max_num_tokens=max_num_tokens,
            top_k=moe.experts_per_token,
            num_experts=moe.num_experts,
            hidden_size=moe.hidden_dim,
            num_dispatchers=all2all_manager.world_size,
            dispatch_format=dispatch_layout.dispatch_format,
            extra_payload_bytes_per_token=dispatch_layout.extra_payload_bytes_per_token,
        )

    elif moe.use_fi_ep_ll_kernels:
        from .prepare_finalize.flashinfer_ep_ll import FlashInferEPLLPrepareAndFinalize

        max_tokens_per_rank = cdiv(moe.max_num_tokens, moe.moe_parallel_config.sp_size)
        fleet = all2all_manager.get_handle(
            dict(
                num_experts=moe.num_experts,
                max_tokens_per_rank=max_tokens_per_rank,
                hidden=moe.hidden_dim,
            )
        )
        prepare_finalize = FlashInferEPLLPrepareAndFinalize(
            fleet=fleet,
            max_tokens_per_rank=max_tokens_per_rank,
            num_dispatchers=all2all_manager.world_size,
            top_k=moe.experts_per_token,
            hidden=moe.hidden_dim,
            device=torch.device("cuda", torch.accelerator.current_device_index()),
            enable_eplb=moe.moe_parallel_config.enable_eplb,
        )

    elif moe.use_fi_rdma_kernels:
        from .prepare_finalize.flashinfer_rdma import (
            FlashInferRdmaPrepareAndFinalize,
            supports_rdma_mxfp8_dispatch,
        )

        global_to_physical = None
        if routing_tables is not None:
            global_to_physical, _, _ = routing_tables

        sp_size = moe.moe_parallel_config.sp_size
        raw_capacity = cdiv(moe.max_num_tokens, sp_size)
        max_chunk_tokens = envs.VLLM_FLASHINFER_RDMA_MAX_CHUNK_TOKENS
        if max_chunk_tokens < 0:
            raise ValueError(
                "VLLM_FLASHINFER_RDMA_MAX_CHUNK_TOKENS must be >= 0, "
                f"got {max_chunk_tokens}."
            )
        if 0 < max_chunk_tokens < raw_capacity:
            logger.info_once(
                "Capping FlashInfer RDMA MoE per-rank capacity from %d to %d "
                "tokens via VLLM_FLASHINFER_RDMA_MAX_CHUNK_TOKENS (large "
                "batches will execute in DP/DBO-lockstep chunks).",
                raw_capacity,
                max_chunk_tokens,
            )
            raw_capacity = max_chunk_tokens
        capacity = FlashInferRdmaPrepareAndFinalize.align_capacity(
            raw_capacity, all2all_manager.world_size
        )
        allow_mxfp8_opaque = supports_rdma_mxfp8_dispatch(
            capacity=capacity,
            hidden=moe.hidden_dim,
            num_experts=moe.num_experts,
            comm_mode=envs.VLLM_FLASHINFER_RDMA_COMM_MODE,
            combine_reduction=envs.VLLM_FLASHINFER_RDMA_COMBINE_REDUCTION,
        )
        use_ubatching = get_current_vllm_config().parallel_config.use_ubatching
        dispatch_dtype = FlashInferRdmaPrepareAndFinalize.resolve_dispatch_dtype(
            envs.VLLM_FLASHINFER_RDMA_DISPATCH_DTYPE,
            quant_config,
            allow_mxfp8_opaque=allow_mxfp8_opaque,
        )
        base_args = dict(
            num_max_dispatch_tokens_per_rank=capacity,
            hidden=moe.hidden_dim,
            num_experts=moe.num_experts,
            dispatch_dtype=dispatch_dtype,
            use_ubatching=use_ubatching,
        )
        use_expert_pipeline = False
        use_chunk_pipeline = False
        pipeline_comm_stream = None
        pipeline_comm_stream_wave1 = None
        pipeline_combine_stream = None
        pipeline_moe_stream = None
        pipeline_moe_green_sms: int | None = None
        pipeline_last_combine_stream = None
        pipeline_dispatch_out_cache = None
        chunk_pipeline_comm_sms: tuple[int, int] | None = None
        if envs.VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE:
            if use_ubatching:
                logger.warning_once(
                    "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE=1 is incompatible "
                    "with DBO (use_ubatching=True); falling back to monolithic "
                    "FlashInfer RDMA."
                )
            elif (
                moe.num_local_experts < 2
                or moe.num_local_experts % 2 != 0
                or moe.num_experts % 2 != 0
            ):
                logger.warning_once(
                    "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE=1 requires an even "
                    "num_local_experts >= 2 (got num_experts=%d, "
                    "num_local_experts=%d); falling back to monolithic "
                    "FlashInfer RDMA.",
                    moe.num_experts,
                    moe.num_local_experts,
                )
            elif not FlashInferRdmaPrepareAndFinalize.supports_combine_accumulate():
                logger.warning_once(
                    "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE=1 requires FlashInfer "
                    "RdmaMoeAlltoAll.combine(..., accumulate=True); falling "
                    "back to monolithic FlashInfer RDMA."
                )
            else:
                use_expert_pipeline = True

        if envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE:
            chunk_comm_sms = envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_COMM_SMS
            if chunk_comm_sms <= 0:
                raise ValueError(
                    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_COMM_SMS must be > 0, "
                    f"got {chunk_comm_sms}."
                )
            if use_ubatching:
                logger.warning_once(
                    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE=1 is incompatible "
                    "with DBO (use_ubatching=True); falling back to standard "
                    "FlashInfer RDMA."
                )
            elif use_expert_pipeline:
                logger.warning_once(
                    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE=1 is incompatible "
                    "with VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE=1; keeping "
                    "2-wave expert pipeline."
                )
            else:
                use_chunk_pipeline = True

        if use_expert_pipeline:
            wave_experts = moe.num_experts // 2
            full_sms = envs.VLLM_FLASHINFER_RDMA_PIPELINE_FULL_SMS
            overlap_sms = envs.VLLM_FLASHINFER_RDMA_PIPELINE_OVERLAP_SMS
            ep_green_req = envs.VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_GREEN_CTX
            ep_green_ctx = (
                cuda_green_ctx.maybe_create_comm_compute_green_ctx(
                    comm_sms=ep_green_req,
                    force_enable=True,
                )
                if ep_green_req > 0
                else None
            )
            if ep_green_ctx is not None:
                if "VLLM_FLASHINFER_RDMA_PIPELINE_OVERLAP_SMS" in os.environ:
                    overlap_sms = min(overlap_sms, ep_green_ctx.comm_sms)
                else:
                    overlap_sms = ep_green_ctx.comm_sms
            wave_args = {**base_args, "num_experts": wave_experts}
            # D0 overlaps shared_experts on compute_stream (and rank-packet
            # dispatch launches up to 4 CTAs/SM), so keep D0 at overlap_sms to
            # avoid saturating all SMs and starving shared_experts; reserve
            # full_sms for the solo C1 tail.
            buffers: Any = (
                all2all_manager.get_handle(
                    {
                        **wave_args,
                        "slot_id": 0,
                        "use_ubatching": False,
                        "dispatch_num_sms": overlap_sms,
                        "combine_num_sms": overlap_sms,
                    }
                ),
                all2all_manager.get_handle(
                    {
                        **wave_args,
                        "slot_id": 1,
                        "use_ubatching": False,
                        "dispatch_num_sms": overlap_sms,
                        "combine_num_sms": full_sms,
                    }
                ),
            )
            get_stream = getattr(all2all_manager, "get_pipeline_comm_stream", None)
            if ep_green_ctx is not None:
                # Eagerly pre-create the compute GreenCtx aux stream outside
                # CUDA Graph capture so FULL CG Engram prefetch can isolate
                # _engram_lookup_kernel onto compute SMs with zero driver calls.
                get_or_create_compute_aux_stream()
                comm_streams = get_or_create_comm_green_streams(count=2, priority=-1)
                if comm_streams is not None and len(comm_streams) == 2:
                    pipeline_comm_stream, pipeline_comm_stream_wave1 = comm_streams
                else:
                    pipeline_comm_stream = ep_green_ctx.comm_stream
                    pipeline_comm_stream_wave1 = ep_green_ctx.comm_stream
                pipeline_moe_stream = ep_green_ctx.compute_stream
                pipeline_moe_green_sms = ep_green_ctx.compute_sms
                if callable(get_stream):
                    try:
                        pipeline_last_combine_stream = get_stream(priority=-1, slot=2)
                    except TypeError:
                        pipeline_last_combine_stream = torch.cuda.Stream(priority=-1)
                else:
                    pipeline_last_combine_stream = torch.cuda.Stream(priority=-1)
            elif callable(get_stream):
                try:
                    pipeline_comm_stream = get_stream(priority=-1, slot=0)
                    pipeline_comm_stream_wave1 = get_stream(priority=-1, slot=1)
                except TypeError:
                    pipeline_comm_stream = get_stream()
            get_out_cache = getattr(
                all2all_manager, "get_dispatch_out_cache", None
            ) or getattr(all2all_manager, "get_pipeline_dispatch_out_cache", None)
            if callable(get_out_cache):
                pipeline_dispatch_out_cache = get_out_cache()
            logger.info_once(
                "Enabled FlashInfer RDMA 2-wave expert pipeline "
                "(E_wave=%d, E_local_wave=%d, buf0 D=%d/C=%d SMs, "
                "buf1 D=%d/C=%d SMs, %s).",
                wave_experts,
                moe.num_local_experts // 2,
                overlap_sms,
                overlap_sms,
                overlap_sms,
                full_sms,
                (
                    f"hardware GreenCtx comm={ep_green_ctx.comm_sms}/"
                    f"compute={ep_green_ctx.compute_sms} SMs + full-SM C1"
                    if ep_green_ctx is not None
                    else "dual high-priority comm streams"
                ),
            )
        elif use_chunk_pipeline:
            chunk_comm_sms = envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_COMM_SMS
            dispatch_sms = (
                envs.VLLM_FLASHINFER_RDMA_DISPATCH_NUM_SMS
                if envs.VLLM_FLASHINFER_RDMA_DISPATCH_NUM_SMS is not None
                else chunk_comm_sms
            )
            combine_sms = (
                envs.VLLM_FLASHINFER_RDMA_COMBINE_NUM_SMS
                if envs.VLLM_FLASHINFER_RDMA_COMBINE_NUM_SMS is not None
                else chunk_comm_sms
            )
            if dispatch_sms <= 0 or combine_sms <= 0:
                raise ValueError(
                    "FlashInfer RDMA chunk pipeline SM budgets must be > 0, "
                    f"got dispatch_num_sms={dispatch_sms}, "
                    f"combine_num_sms={combine_sms}."
                )
            full_duplex = envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FULL_DUPLEX
            num_slots = 3 if full_duplex else 2
            chunk_green_req = envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_GREEN_CTX
            chunk_green_ctx = None
            if chunk_green_req > 0 and not full_duplex:
                chunk_green_ctx = cuda_green_ctx.maybe_create_comm_compute_green_ctx(
                    comm_sms=chunk_green_req,
                    force_enable=True,
                )
                if chunk_green_ctx is not None:
                    dispatch_sms = min(dispatch_sms, chunk_green_ctx.comm_sms)
                    combine_sms = min(combine_sms, chunk_green_ctx.comm_sms)
            buffers = tuple(
                all2all_manager.get_handle(
                    {
                        **base_args,
                        "slot_id": slot_id,
                        "use_ubatching": False,
                        "dispatch_num_sms": dispatch_sms,
                        "combine_num_sms": combine_sms,
                    }
                )
                for slot_id in range(num_slots)
            )
            buf0_cfg = getattr(buffers[0], "config", None)
            eff_dispatch_sms = getattr(buf0_cfg, "dispatch_num_sms", None)
            eff_combine_sms = getattr(buf0_cfg, "combine_num_sms", None)
            chunk_pipeline_comm_sms = (
                int(eff_dispatch_sms)
                if isinstance(eff_dispatch_sms, int) and eff_dispatch_sms > 0
                else dispatch_sms,
                int(eff_combine_sms)
                if isinstance(eff_combine_sms, int) and eff_combine_sms > 0
                else combine_sms,
            )
            get_stream = getattr(all2all_manager, "get_pipeline_comm_stream", None)
            if chunk_green_ctx is not None:
                pipeline_comm_stream = chunk_green_ctx.comm_stream
                pipeline_moe_stream = chunk_green_ctx.compute_stream
                pipeline_moe_green_sms = chunk_green_ctx.compute_sms
                if callable(get_stream) and envs.VLLM_DSV41_OVERLAP_QKV_COMBINE <= 0:
                    pipeline_last_combine_stream = get_stream(priority=-1)
                logger.info_once(
                    "Chunk pipeline hardware GreenCtx active: "
                    "comm=%d SMs, moe=%d SMs (lost=%d, backend=%s).",
                    chunk_green_ctx.comm_sms,
                    chunk_green_ctx.compute_sms,
                    chunk_green_ctx.lost_sms,
                    chunk_green_ctx.backend,
                )
            elif callable(get_stream):
                pipeline_comm_stream = get_stream(priority=-1)
                if full_duplex:
                    pipeline_combine_stream = get_stream(priority=-1, channel=1)
            get_out_cache = getattr(
                all2all_manager, "get_pipeline_dispatch_out_cache", None
            )
            if callable(get_out_cache):
                pipeline_dispatch_out_cache = get_out_cache()
            logger.info_once(
                "Enabled FlashInfer RDMA cross-chunk %s pipeline "
                "(capacity=%d, num_experts=%d, slots=%d, D=%d/C=%d SMs, "
                "high-priority %s, no static GreenCtx).",
                "full-duplex 3-slot" if full_duplex else "double-buffer",
                capacity,
                moe.num_experts,
                num_slots,
                chunk_pipeline_comm_sms[0],
                chunk_pipeline_comm_sms[1],
                "disp_stream+comb_stream" if full_duplex else "comm_stream",
            )
        elif use_ubatching:
            buffers = (
                all2all_manager.get_handle(
                    {**base_args, "slot_id": 0, "use_ubatching": True}
                ),
                all2all_manager.get_handle(
                    {**base_args, "slot_id": 1, "use_ubatching": True}
                ),
            )
            get_out_cache = getattr(
                all2all_manager, "get_dispatch_out_cache", None
            ) or getattr(all2all_manager, "get_pipeline_dispatch_out_cache", None)
            if callable(get_out_cache):
                pipeline_dispatch_out_cache = get_out_cache()
        else:
            buffers = all2all_manager.get_handle(
                {**base_args, "slot_id": 0, "use_ubatching": False}
            )

        prealloc_output_dtype = FlashInferRdmaPrepareAndFinalize.resolve_output_dtype(
            dispatch_dtype, quant_config
        )

        prepare_finalize = FlashInferRdmaPrepareAndFinalize(
            buffers=buffers,
            max_tokens_per_rank=capacity,
            num_dispatchers=all2all_manager.world_size,
            nvfp4_global_scale=envs.VLLM_FLASHINFER_RDMA_NVFP4_GLOBAL_SCALE,
            global_to_physical=global_to_physical,
            expert_pipeline=use_expert_pipeline,
            chunk_pipeline=use_chunk_pipeline,
            pipeline_comm_stream=pipeline_comm_stream,
            pipeline_comm_stream_wave1=pipeline_comm_stream_wave1,
            pipeline_combine_stream=pipeline_combine_stream,
            pipeline_moe_stream=pipeline_moe_stream,
            pipeline_moe_green_sms=pipeline_moe_green_sms,
            pipeline_last_combine_stream=pipeline_last_combine_stream,
            pipeline_dispatch_out_cache=pipeline_dispatch_out_cache,
            chunk_pipeline_comm_sms=chunk_pipeline_comm_sms,
            prealloc_output_dtype=prealloc_output_dtype,
        )

    elif moe.use_alltoall_batched_kernels and allow_new_interface:
        if current_platform.is_xpu() and not use_monolithic:
            prepare_finalize = AllToAllBatchedPrepareAndFinalize(
                max_num_tokens=moe.max_num_tokens,
                num_local_experts=moe.num_local_experts,
                num_dispatchers=all2all_manager.world_size,
                rank=moe.moe_parallel_config.ep_rank,
                is_sequence_parallel=moe.moe_parallel_config.is_sequence_parallel,
            )
            logger.info_once("XPU MoE EP: using AllToAllBatchedPrepareAndFinalize.")
        else:
            prepare_finalize = make_moe_prepare_and_finalize_naive_dp_ep(
                use_monolithic=use_monolithic,
                is_sequence_parallel=moe.moe_parallel_config.is_sequence_parallel,
                num_dispatchers=all2all_manager.world_size,
            )

    elif moe.use_ag_rs_all2all_kernels and allow_new_interface:
        prepare_finalize = make_moe_prepare_and_finalize_naive_dp_ep(
            use_monolithic=use_monolithic,
            is_sequence_parallel=moe.moe_parallel_config.is_sequence_parallel,
            num_dispatchers=all2all_manager.world_size,
        )

    elif moe.use_mooncake_ep_kernels:
        from .prepare_finalize.mooncake_ep import (
            MOONCAKE_EP_QUANT_BLOCK_SHAPE,
            MooncakeEPPrepareAndFinalize,
        )

        assert quant_config is not None
        global_to_physical = physical_to_global = local_expert_global_ids = None
        if routing_tables is not None:
            (
                global_to_physical,
                physical_to_global,
                local_expert_global_ids,
            ) = routing_tables
        all_to_all_args = dict(
            max_num_tokens_per_dp_rank=moe.max_num_tokens,
            token_hidden_size=moe.hidden_dim,
            num_local_experts=moe.num_local_experts,
        )
        handle = all2all_manager.get_handle(all_to_all_args)

        # Note: We may want to use FP8 dispatch just to reduce
        # data movement.
        use_fp8_dispatch = (
            quant_config.quant_dtype == current_platform.fp8_dtype()
            and quant_config.block_shape == MOONCAKE_EP_QUANT_BLOCK_SHAPE
        )

        prepare_finalize = MooncakeEPPrepareAndFinalize(
            handle,
            max_tokens_per_rank=moe.max_num_tokens,
            num_dispatchers=all2all_manager.max_num_ep_ranks,
            expert_capacity=moe.num_local_experts * all2all_manager.max_num_ep_ranks,
            use_fp8_dispatch=use_fp8_dispatch,
            global_to_physical=global_to_physical,
        )

    elif moe.use_nixl_ep_kernels:
        from .prepare_finalize.nixl_ep import (
            NIXL_EP_QUANT_BLOCK_SHAPE,
            NixlEPPrepareAndFinalize,
        )

        assert quant_config is not None
        global_to_physical = physical_to_global = local_expert_global_ids = None
        if routing_tables is not None:
            (
                global_to_physical,
                physical_to_global,
                local_expert_global_ids,
            ) = routing_tables
        all_to_all_args = dict(
            max_num_tokens_per_dp_rank=moe.max_num_tokens,
            token_hidden_size=moe.hidden_dim,
            num_local_experts=moe.num_local_experts,
        )
        handle = all2all_manager.get_handle(all_to_all_args)

        # Note: We may want to use FP8 dispatch just to reduce
        # data movement.
        use_fp8_dispatch = (
            quant_config.quant_dtype == current_platform.fp8_dtype()
            and quant_config.block_shape == NIXL_EP_QUANT_BLOCK_SHAPE
        )

        prepare_finalize = NixlEPPrepareAndFinalize(
            handle,
            max_tokens_per_rank=moe.max_num_tokens,
            num_dispatchers=all2all_manager.max_num_ep_ranks,
            expert_capacity=(moe.num_local_experts * all2all_manager.max_num_ep_ranks),
            use_fp8_dispatch=use_fp8_dispatch,
            global_to_physical=global_to_physical,
            physical_to_global=physical_to_global,
            local_expert_global_ids=local_expert_global_ids,
        )

    return prepare_finalize
