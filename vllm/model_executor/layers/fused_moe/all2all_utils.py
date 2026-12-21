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




def _plan_expert_pipeline_waves(
    *,
    num_local_experts: int,
    num_experts: int,
    world_size: int,
    experts_per_token: int,
    target_waves: int,
    draft_mode: str,
    allow_uneven_target: bool = False,
) -> tuple[int, ...] | None:
    """Plan per-wave local expert counts for FlashInfer RDMA expert pipeline.

    - When `draft_mode` is disabled (`"0"`/`"off"`): exact D13 behavior
      (uniform `target_waves` iff `num_local_experts` divides evenly), unless
      `allow_uneven_target=True` (opt-in
      `VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ALLOW_UNEVEN=1`),
      which partitions non-divisible target counts into balanced `target_waves`
      (e.g. EP16 `E_local=26` + `WAVES=3` -> `(9, 9, 8)`, `E_local=27` + `WAVES=2`
      -> `(14, 13)`).
    - When `draft_mode` is enabled (`"1"`/`"2"`/`"auto"` -> 2 waves; `"3"` -> 3 waves):
      keeps Target layers (`num_local_experts > 8` and divisible by `target_waves`)
      on uniform `target_waves` (or balanced `target_waves` when
      `allow_uneven_target=True`), while unlocking balanced 2-wave (or 3-wave)
      partitions for Draft 3L (`experts_per_token <= 4 and num_local_experts <= 8`)
      and non-divisible local expert counts (e.g. EP24 Draft `E_local=7 -> (4, 3)`,
      `E_local=6 -> (3, 3)`, `E_local=8 -> (4, 4)`).
    """
    if (
        num_local_experts < 2
        or world_size <= 0
        or num_experts != num_local_experts * world_size
    ):
        return None
    mode = draft_mode.strip().lower()
    draft_enabled = mode not in ("", "0", "false", "no", "off")
    is_draft_layer = experts_per_token <= 4 and num_local_experts <= 18
    uniform_ok = (
        num_local_experts >= target_waves
        and num_local_experts % target_waves == 0
        and num_experts % target_waves == 0
    )
    if allow_uneven_target and not is_draft_layer and not uniform_ok:
        eff_waves = min(target_waves, num_local_experts)
        if eff_waves < 2:
            return None
        q, r = divmod(num_local_experts, eff_waves)
        if q < 1:
            return None
        return tuple(q + (1 if i < r else 0) for i in range(eff_waves))
    if not draft_enabled:
        if not uniform_ok:
            return None
        w = num_local_experts // target_waves
        return (w,) * target_waves

    is_draft_like = (not uniform_ok) or is_draft_layer
    if not is_draft_like and uniform_ok:
        w = num_local_experts // target_waves
        return (w,) * target_waves

    desired_waves = 3 if mode == "3" else 2
    eff_waves = min(desired_waves, num_local_experts)
    if eff_waves < 2:
        return None
    q, r = divmod(num_local_experts, eff_waves)
    if q < 1:
        return None
    return tuple(q + (1 if i < r else 0) for i in range(eff_waves))


def _ep_disjoint_legacy_sm_floor_exceeded(
    *,
    wave_global_counts: tuple[int, ...],
    disjoint_req: tuple[int, int],
    capacity: int,
    dispatch_dtype: str,
    comm_mode: str | None,
    dispatch_mode: str | None,
    combine_mode: str | None,
    combine_reduction: str | None,
) -> tuple[str, int, tuple[int, ...], int] | None:
    """Check whether N-wave expert-pipeline legacy expert-tiled kernels require
    more SMs than a hardware-aligned disjoint ``(disp_sms, comb_sms)`` GreenCtx.

    Mirrors ``FlashInferRdmaAll2AllManager._build_config``:
    - Combine enforces ``ceil(E / sms) < 15`` on waves ``0..N-2`` when combine
      runs in legacy mode with a non-``nvfp4_local_partial*`` reduction.
    - Dispatch uses rank-packet (exempt from the legacy SM floor) only for
      ``fp8``/``mxfp8`` in legacy mode with ``capacity > 32``. When
      ``capacity <= 32`` (low-cap non-rank-packet fallback) or using other
      dispatch dtypes in legacy mode, dispatch falls back to expert-tiled
      legacy and enforces the same floor across all waves (except ``mxfp8``
      with ``comm_mode="auto"``, ``dispatch_mode=None``, ``capacity <= 32``,
      which ``_build_config`` promotes to ``"coalesced"``).

    Returns ``(op, min_sms, checked_counts, partition_sms)`` if exceeded, else
    ``None``.
    """
    comm_mode_raw = (comm_mode or "auto").strip().lower() or "auto"
    effective_comm_mode = "legacy" if comm_mode_raw == "auto" else comm_mode_raw
    disp_mode_override = (dispatch_mode or "").strip().lower() or None
    comb_mode_override = (combine_mode or "").strip().lower() or None
    combine_red = (combine_reduction or "").strip().lower()

    comb_mode_eff = comb_mode_override or effective_comm_mode
    combine_legacy_tiled = comb_mode_eff in (
        "",
        "auto",
        "legacy",
    ) and combine_red not in (
        "nvfp4_local_partial",
        "nvfp4_local_partial_planned",
    )
    if combine_legacy_tiled and len(wave_global_counts) >= 2:
        comb_counts = tuple(wave_global_counts[:-1])
        min_legacy_comb_sms = max(
            (
                cuda_green_ctx.min_comm_sms_for_rdma_legacy(e)
                for e in comb_counts
                if e >= 2
            ),
            default=0,
        )
        if min_legacy_comb_sms > disjoint_req[1]:
            return ("combine", min_legacy_comb_sms, comb_counts, disjoint_req[1])

    opaque_small_cap = (
        dispatch_dtype == "mxfp8"
        and capacity <= 32
        and comm_mode_raw == "auto"
        and disp_mode_override is None
    )
    disp_mode_eff = (
        "coalesced"
        if opaque_small_cap
        else (disp_mode_override or effective_comm_mode)
    )
    dispatch_rank_packet = (
        dispatch_dtype in ("fp8", "mxfp8")
        and disp_mode_eff == "legacy"
        and capacity > 32
    )
    dispatch_legacy_tiled = (
        disp_mode_eff in ("", "auto", "legacy") and not dispatch_rank_packet
    )
    if dispatch_legacy_tiled and len(wave_global_counts) >= 1:
        disp_counts = tuple(wave_global_counts)
        min_legacy_disp_sms = max(
            (
                cuda_green_ctx.min_comm_sms_for_rdma_legacy(e)
                for e in disp_counts
                if e >= 2
            ),
            default=0,
        )
        if min_legacy_disp_sms > disjoint_req[0]:
            return ("dispatch", min_legacy_disp_sms, disp_counts, disjoint_req[0])

    return None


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
            _DEFAULT_1WAVE_SP_COMBINE_SMS,
            _DEFAULT_1WAVE_SP_DISPATCH_SMS,
            FlashInferRdmaPrepareAndFinalize,
            resolve_1wave_shared_overlap_mode,
            supports_rdma_mxfp8_dispatch,
        )

        global_to_physical = None
        if routing_tables is not None:
            global_to_physical, _, _ = routing_tables

        sp_size = moe.moe_parallel_config.sp_size
        raw_unclamped_capacity = cdiv(moe.max_num_tokens, sp_size)
        raw_capacity = raw_unclamped_capacity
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
        expert_pipeline_allow_sp_sharded_shared = False
        use_chunk_pipeline = False
        use_one_wave_split_shared = False
        one_wave_overlap_mode = resolve_1wave_shared_overlap_mode()
        one_wave_shared_overlap_mode = "split"
        one_wave_allow_sp_sharded_shared = False
        one_wave_dispatch_stream = None
        one_wave_combine_stream = None
        one_wave_combine_green_sms: int | None = None
        pipeline_comm_stream = None
        pipeline_comm_stream_wave1 = None
        pipeline_combine_stream = None
        pipeline_moe_stream = None
        pipeline_moe_green_sms: int | None = None
        pipeline_comm_green_sms: int | None = None
        pipeline_comb_green_sms: int | None = None
        pipeline_comm_last_buffer: Any = None
        pipeline_last_combine_stream = None
        low_m_single_wave_buffer: Any = None
        low_m_single_wave_max_tokens = 0
        pipeline_dispatch_out_cache = None
        chunk_pipeline_comm_sms: tuple[int, int] | None = None
        chunk_pipeline_buffers: tuple[Any, ...] | None = None
        chunk_pipeline_comm_stream = None
        chunk_pipeline_combine_stream = None
        chunk_pipeline_moe_stream = None
        chunk_pipeline_moe_green_sms: int | None = None
        chunk_pipeline_last_combine_stream = None
        chunk_pipeline_comm_disjoint = False
        num_expert_waves = max(2, envs.VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_WAVES)
        pipeline_wave_local_counts: tuple[int, ...] | None = None
        pipeline_comm_disjoint = False
        pipeline_disp_can_run_combine = True
        draft_pipe_mode = envs.VLLM_FLASHINFER_RDMA_DRAFT_EXPERT_PIPELINE
        allow_uneven_target = envs.VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ALLOW_UNEVEN
        if envs.VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE:
            planned_waves = _plan_expert_pipeline_waves(
                num_local_experts=moe.num_local_experts,
                num_experts=moe.num_experts,
                world_size=all2all_manager.world_size,
                experts_per_token=moe.experts_per_token,
                target_waves=num_expert_waves,
                draft_mode=draft_pipe_mode,
                allow_uneven_target=allow_uneven_target,
            )
            max_rdma_top_k = FlashInferRdmaPrepareAndFinalize.runtime_max_rdma_top_k()
            if use_ubatching:
                logger.warning_once(
                    "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE=1 is incompatible "
                    "with DBO (use_ubatching=True); falling back to monolithic "
                    "FlashInfer RDMA."
                )
            elif moe.experts_per_token > max_rdma_top_k:
                logger.warning_once(
                    "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE=1 requires "
                    "experts_per_token <= %d (got %d); falling back from "
                    "expert pipeline.",
                    max_rdma_top_k,
                    moe.experts_per_token,
                )
            elif planned_waves is None:
                logger.warning_once(
                    "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE=1 (waves=%d, "
                    "draft_mode=%s) cannot partition num_experts=%d, "
                    "num_local_experts=%d; falling back to monolithic "
                    "FlashInfer RDMA.",
                    num_expert_waves,
                    draft_pipe_mode,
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
                expert_pipeline_allow_sp_sharded_shared = bool(
                    envs.VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_SP_SHARED_OVERLAP
                )
                pipeline_wave_local_counts = planned_waves
                num_expert_waves = len(planned_waves)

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

        if (
            one_wave_overlap_mode != "off"
            and (use_expert_pipeline or use_chunk_pipeline or use_ubatching)
        ):
            logger.warning_once(
                "VLLM_FLASHINFER_RDMA_1WAVE_SHARED_OVERLAP_MODE=%s is "
                "incompatible with expert_pipeline=%s, chunk_pipeline=%s, or "
                "DBO (use_ubatching=%s); keeping existing pipeline mode.",
                one_wave_overlap_mode,
                use_expert_pipeline,
                use_chunk_pipeline,
                use_ubatching,
            )

        if use_expert_pipeline:
            assert pipeline_wave_local_counts is not None
            is_draft_layer = moe.experts_per_token <= 4 and moe.num_local_experts <= 18
            has_chunk_split_policy = (
                (0 < max_chunk_tokens < raw_unclamped_capacity)
                or envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_ADAPTIVE_CHUNKS
                or envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FIRST_CHUNK_RATIO != 0.0
                or envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FIRST_CHUNK_MAX_TOKENS != 0
            )
            want_hybrid_chunk_pipeline = (
                envs.VLLM_FLASHINFER_RDMA_HYBRID_CHUNK_PIPELINE
                and not use_ubatching
                and not is_draft_layer
                and has_chunk_split_policy
            )
            wave_global_counts = tuple(
                c * all2all_manager.world_size for c in pipeline_wave_local_counts
            )
            full_sms = envs.VLLM_FLASHINFER_RDMA_PIPELINE_FULL_SMS
            c_last_split_sms = envs.VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS
            use_c_last_split_sms = (
                envs.VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS and c_last_split_sms > 0
            )
            if use_c_last_split_sms:
                full_sms = c_last_split_sms
            overlap_sms = envs.VLLM_FLASHINFER_RDMA_PIPELINE_OVERLAP_SMS
            ep_green_req = envs.VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_GREEN_CTX
            disp_sms_override = envs.VLLM_FLASHINFER_RDMA_PIPELINE_DISPATCH_SMS
            comb_sms_override = envs.VLLM_FLASHINFER_RDMA_PIPELINE_COMBINE_SMS
            want_hybrid_disjoint_comm_ctx = (
                want_hybrid_chunk_pipeline
                and ep_green_req > 0
                and envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FULL_DUPLEX
                and envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_DISJOINT_GREEN_CTX
            )
            want_ep_disjoint_comm_ctx = (
                num_expert_waves >= 3
                and envs.VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_DISJOINT_COMM_GREEN_CTX
            )
            want_disjoint_comm_ctx = ep_green_req > 0 and (
                want_ep_disjoint_comm_ctx or want_hybrid_disjoint_comm_ctx
            )
            ep_green_ctx = None
            prefer_exact_asym_shared = envs.VLLM_FLASHINFER_RDMA_EXACT_ASYM_SHARED_COMM
            if ep_green_req > 0:
                if want_disjoint_comm_ctx:
                    disjoint_disp_req = (
                        disp_sms_override
                        if disp_sms_override is not None
                        else (
                            envs.VLLM_FLASHINFER_RDMA_DISPATCH_NUM_SMS
                            if want_hybrid_disjoint_comm_ctx
                            else None
                        )
                    )
                    disjoint_comb_req = (
                        comb_sms_override
                        if comb_sms_override is not None
                        else (
                            envs.VLLM_FLASHINFER_RDMA_COMBINE_NUM_SMS
                            if want_hybrid_disjoint_comm_ctx
                            else None
                        )
                    )
                    disjoint_req = cuda_green_ctx.resolve_disjoint_comm_group_sms(
                        ep_green_req,
                        disp_sms=disjoint_disp_req,
                        comb_sms=disjoint_comb_req,
                    )
                    exact_asym_clamped = (
                        prefer_exact_asym_shared
                        and disjoint_req is not None
                        and disp_sms_override is not None
                        and comb_sms_override is not None
                        and disp_sms_override > 0
                        and comb_sms_override > 0
                        and disp_sms_override + comb_sms_override <= ep_green_req
                        and (
                            disp_sms_override > disjoint_req[0]
                            or comb_sms_override > disjoint_req[1]
                        )
                    )
                    if exact_asym_clamped:
                        logger.info_once(
                            "D25-C: exact asymmetric comm split D=%d/C=%d within "
                            "%d SMs would clamp under hardware-aligned disjoint "
                            "partitions %s; using shared %d-SM comm GreenCtx.",
                            disp_sms_override,
                            comb_sms_override,
                            ep_green_req,
                            disjoint_req,
                            ep_green_req,
                        )
                        disjoint_req = None
                    legacy_floor_downgraded = False
                    if (
                        disjoint_req is not None
                        and want_ep_disjoint_comm_ctx
                        and not want_hybrid_disjoint_comm_ctx
                    ):
                        _legacy_floor_hit = _ep_disjoint_legacy_sm_floor_exceeded(
                            wave_global_counts=wave_global_counts,
                            disjoint_req=disjoint_req,
                            capacity=capacity,
                            dispatch_dtype=dispatch_dtype,
                            comm_mode=envs.VLLM_FLASHINFER_RDMA_COMM_MODE,
                            dispatch_mode=envs.VLLM_FLASHINFER_RDMA_DISPATCH_MODE,
                            combine_mode=envs.VLLM_FLASHINFER_RDMA_COMBINE_MODE,
                            combine_reduction=envs.VLLM_FLASHINFER_RDMA_COMBINE_REDUCTION,
                        )
                        if _legacy_floor_hit is not None:
                            (
                                _floor_op,
                                _floor_min_sms,
                                _floor_counts,
                                _floor_part_sms,
                            ) = _legacy_floor_hit
                            logger.warning_once(
                                "N-wave expert pipeline legacy %s SM floor "
                                "(%d SMs for wave_global_counts=%s, "
                                "capacity=%d, dispatch_dtype=%s, "
                                "combine_reduction=%s) exceeds disjoint %s "
                                "GreenCtx (%d SMs); using shared %d-SM comm "
                                "GreenCtx instead of disjoint %s.",
                                _floor_op,
                                _floor_min_sms,
                                _floor_counts,
                                capacity,
                                dispatch_dtype,
                                (
                                    envs.VLLM_FLASHINFER_RDMA_COMBINE_REDUCTION or ""
                                )
                                .strip()
                                .lower()
                                or "default",
                                _floor_op,
                                _floor_part_sms,
                                ep_green_req,
                                disjoint_req,
                            )
                            disjoint_req = None
                            legacy_floor_downgraded = True
                    if disjoint_req is not None:
                        ep_green_ctx = (
                            cuda_green_ctx.maybe_create_comm_compute_green_ctx(
                                comm_sms=ep_green_req,
                                comm_group_sms=disjoint_req,
                                force_enable=True,
                            )
                        )
                    elif not exact_asym_clamped and not legacy_floor_downgraded:
                        logger.warning_once(
                            "Cannot partition comm GreenCtx (%d SMs, disp=%s, "
                            "comb=%s) into two hardware-aligned disjoint comm "
                            "GreenCtxs; falling back to a single shared comm "
                            "GreenCtx.",
                            ep_green_req,
                            disp_sms_override,
                            comb_sms_override,
                        )
                if ep_green_ctx is None:
                    ep_green_ctx = cuda_green_ctx.maybe_create_comm_compute_green_ctx(
                        comm_sms=ep_green_req,
                        force_enable=True,
                    )
            if ep_green_ctx is not None:
                pipeline_comm_green_sms = ep_green_ctx.comm_sms
            if ep_green_ctx is not None:
                if "VLLM_FLASHINFER_RDMA_PIPELINE_OVERLAP_SMS" in os.environ:
                    overlap_sms = min(overlap_sms, ep_green_ctx.comm_sms)
                else:
                    overlap_sms = ep_green_ctx.comm_sms
            if num_expert_waves >= 3:
                if ep_green_ctx is not None and ep_green_ctx.has_disjoint_comm_ctxs:
                    disp_ctx_sms, comb_ctx_sms = ep_green_ctx.disjoint_comm_sms[:2]
                    disp_sms = (
                        disp_sms_override
                        if disp_sms_override is not None
                        else disp_ctx_sms
                    )
                    comb_sms = (
                        comb_sms_override
                        if comb_sms_override is not None
                        else comb_ctx_sms
                    )
                    if disp_sms > disp_ctx_sms:
                        logger.warning_once(
                            "N-wave expert pipeline disp_sms (%d) exceeds disjoint "
                            "disp GreenCtx (%d SMs); clamping disp_sms to %d.",
                            disp_sms,
                            disp_ctx_sms,
                            disp_ctx_sms,
                        )
                        disp_sms = disp_ctx_sms
                    if comb_sms > comb_ctx_sms:
                        logger.warning_once(
                            "N-wave expert pipeline comb_sms (%d) exceeds disjoint "
                            "comb GreenCtx (%d SMs); clamping comb_sms to %d.",
                            comb_sms,
                            comb_ctx_sms,
                            comb_ctx_sms,
                        )
                        comb_sms = comb_ctx_sms
                    disp_sms = max(1, disp_sms)
                    comb_sms = max(1, comb_sms)
                else:
                    comm_budget = (
                        ep_green_ctx.comm_sms
                        if ep_green_ctx is not None
                        else overlap_sms
                    )
                    default_fd_sms = max(1, comm_budget // 2)
                    disp_sms = (
                        disp_sms_override
                        if disp_sms_override is not None
                        else default_fd_sms
                    )
                    comb_sms = (
                        comb_sms_override
                        if comb_sms_override is not None
                        else default_fd_sms
                    )
                    if ep_green_ctx is not None:
                        disp_sms = max(1, min(disp_sms, ep_green_ctx.comm_sms))
                        comb_sms = max(1, min(comb_sms, ep_green_ctx.comm_sms))
                        if disp_sms + comb_sms > ep_green_ctx.comm_sms:
                            clamped_comb = max(1, ep_green_ctx.comm_sms - disp_sms)
                            logger.warning_once(
                                "N-wave expert pipeline disp_sms (%d) + comb_sms (%d) "
                                "exceeds comm GreenCtx (%d SMs); clamping "
                                "comb_sms to %d to guarantee deadlock-free "
                                "full-duplex overlap.",
                                disp_sms,
                                comb_sms,
                                ep_green_ctx.comm_sms,
                                clamped_comb,
                            )
                            comb_sms = clamped_comb
            else:
                if ep_green_ctx is not None and ep_green_ctx.has_disjoint_comm_ctxs:
                    disp_ctx_sms, comb_ctx_sms = ep_green_ctx.disjoint_comm_sms[:2]
                    disp_sms = (
                        disp_sms_override
                        if disp_sms_override is not None
                        else disp_ctx_sms
                    )
                    comb_sms = (
                        comb_sms_override
                        if comb_sms_override is not None
                        else comb_ctx_sms
                    )
                    disp_sms = max(1, min(disp_sms, disp_ctx_sms))
                    comb_sms = max(1, min(comb_sms, comb_ctx_sms))
                else:
                    disp_sms = (
                        disp_sms_override
                        if disp_sms_override is not None
                        else overlap_sms
                    )
                    comb_sms = (
                        comb_sms_override
                        if comb_sms_override is not None
                        else overlap_sms
                    )
                    if ep_green_ctx is not None:
                        disp_sms = max(1, min(disp_sms, ep_green_ctx.comm_sms))
                        comb_sms = max(1, min(comb_sms, ep_green_ctx.comm_sms))
            c_last_stream_mode = envs.VLLM_FLASHINFER_RDMA_C_LAST_STREAM
            last_wave_comb_sms = full_sms
            if (
                c_last_stream_mode == "comm"
                and not use_c_last_split_sms
                and ep_green_ctx is not None
            ):
                comm_c_last_cap = (
                    int(ep_green_ctx.disjoint_comm_sms[1])
                    if ep_green_ctx.has_disjoint_comm_ctxs
                    else int(ep_green_ctx.comm_sms)
                )
                if full_sms > comm_c_last_cap:
                    logger.info_once(
                        "Capping tail-wave C(last) combine_num_sms from %d to %d "
                        "to fit hardware comm GreenCtx under "
                        "VLLM_FLASHINFER_RDMA_C_LAST_STREAM=comm.",
                        full_sms,
                        comm_c_last_cap,
                    )
                last_wave_comb_sms = max(1, min(full_sms, comm_c_last_cap))
            # buf[0..N-2] use overlapped (disp_sms, comb_sms); buf[N-1] keeps
            # disp_sms for D(N-1) and reserves last_wave_comb_sms for C(N-1).
            # Each wave may hold a distinct expert count (e.g. Draft 4+3 -> 96 & 72).
            buffers: Any = tuple(
                all2all_manager.get_handle(
                    {
                        **base_args,
                        "num_experts": wave_global_counts[slot_id],
                        "slot_id": slot_id,
                        "use_ubatching": False,
                        "dispatch_num_sms": disp_sms,
                        "combine_num_sms": (
                            last_wave_comb_sms
                            if slot_id == num_expert_waves - 1
                            else comb_sms
                        ),
                    }
                )
                for slot_id in range(num_expert_waves)
            )
            low_m_req = envs.VLLM_FLASHINFER_RDMA_LOW_M_SINGLE_WAVE_MAX_TOKENS
            low_m_cap = 0
            low_m_sms = 0
            low_m_disp_ctx = 0
            if low_m_req > 0:
                # FlashInfer opaque MXFP8 / rank-packet legacy dispatch strictly
                # requires `capacity > 32` (`compact_rank_arena_` also drops the
                # symmetric arena from E*C to W*C). Floor low_m_cap at 36 while
                # preserving the user's exact `low_m_single_wave_max_tokens`.
                low_m_min_cap = (
                    36
                    if dispatch_dtype in ("mxfp8", "fp8", "nvfp4") and capacity > 32
                    else low_m_req
                )
                low_m_cap = FlashInferRdmaPrepareAndFinalize.align_capacity(
                    min(max(low_m_req, low_m_min_cap), capacity),
                    all2all_manager.world_size,
                )
                low_m_sms = envs.VLLM_FLASHINFER_RDMA_LOW_M_SMS
                if low_m_sms <= 0:
                    low_m_sms = 16
                # Bound exclusive GIN contexts to <=8 (matching FlashInfer's
                # kNvfp4PartialDefaultContexts=8) so full-E handles (e.g. E=400,
                # local_experts=50) never request 50 exclusive GIN contexts
                # (400 QPs) and exhaust CX8/GDAKI resources in ncclDevCommCreate.
                low_m_ctx_cap = min(8, max(1, moe.num_local_experts))
                env_d_ctx = envs.VLLM_FLASHINFER_RDMA_DISPATCH_NUM_CONTEXTS
                env_c_ctx = envs.VLLM_FLASHINFER_RDMA_COMBINE_NUM_CONTEXTS
                low_m_disp_ctx = (
                    min(env_d_ctx, low_m_ctx_cap)
                    if env_d_ctx is not None and env_d_ctx > 0
                    else low_m_ctx_cap
                )
                low_m_comb_ctx = (
                    min(env_c_ctx, low_m_ctx_cap)
                    if env_c_ctx is not None and env_c_ctx > 0
                    else low_m_ctx_cap
                )
                low_m_single_wave_buffer = all2all_manager.get_handle(
                    {
                        **base_args,
                        "num_max_dispatch_tokens_per_rank": low_m_cap,
                        "num_experts": moe.num_experts,
                        "slot_id": num_expert_waves + 1,
                        "use_ubatching": False,
                        "dispatch_num_sms": low_m_sms,
                        "combine_num_sms": low_m_sms,
                        "dispatch_num_contexts": low_m_disp_ctx,
                        "combine_num_contexts": low_m_comb_ctx,
                    }
                )
                low_m_single_wave_max_tokens = min(low_m_req, low_m_cap)
            actual_disp_sms = disp_sms
            for _b in buffers:
                _b_disp = getattr(getattr(_b, "config", None), "dispatch_num_sms", None)
                if (
                    isinstance(_b_disp, int)
                    and not isinstance(_b_disp, bool)
                    and _b_disp > 0
                ):
                    actual_disp_sms = max(actual_disp_sms, _b_disp)
            actual_comb_sms = comb_sms
            for _b in buffers[:-1]:
                _b_comb = getattr(getattr(_b, "config", None), "combine_num_sms", None)
                if (
                    isinstance(_b_comb, int)
                    and not isinstance(_b_comb, bool)
                    and _b_comb > 0
                ):
                    actual_comb_sms = max(actual_comb_sms, _b_comb)
            get_stream = getattr(all2all_manager, "get_pipeline_comm_stream", None)
            full_duplex_comm = False
            disjoint_comm_active = False
            if ep_green_ctx is not None:
                # Eagerly pre-create the compute GreenCtx aux stream outside
                # CUDA Graph capture so FULL CG Engram prefetch can isolate
                # _engram_lookup_kernel onto compute SMs with zero driver calls.
                get_or_create_compute_aux_stream()
                comm_streams = get_or_create_comm_green_streams(count=2, priority=-1)
                if ep_green_ctx.has_disjoint_comm_ctxs:
                    if comm_streams is None or len(comm_streams) != 2:
                        comm_streams = ep_green_ctx.disjoint_comm_streams[:2]
                    disp_ctx_sms, comb_ctx_sms = ep_green_ctx.disjoint_comm_sms[:2]
                    fits_disjoint = (
                        actual_disp_sms <= disp_ctx_sms
                        and actual_comb_sms <= comb_ctx_sms
                    )
                    if len(comm_streams) == 2 and fits_disjoint:
                        pipeline_comm_stream, pipeline_comm_stream_wave1 = comm_streams
                        pipeline_combine_stream = comm_streams[1]
                        full_duplex_comm = True
                        disjoint_comm_active = True
                        pipeline_disp_can_run_combine = actual_comb_sms <= disp_ctx_sms
                    else:
                        logger.warning_once(
                            "Post-clamp N-wave comm SMs (D=%d, C=%d) exceed "
                            "disjoint comm GreenCtx partitions (%d, %d SMs); "
                            "falling back to high-priority primary comm streams "
                            "to avoid cudaErrorCooperativeLaunchTooLarge.",
                            actual_disp_sms,
                            actual_comb_sms,
                            disp_ctx_sms,
                            comb_ctx_sms,
                        )
                        ep_green_ctx = None
                        pipeline_comm_green_sms = None
                        if callable(get_stream):
                            try:
                                pipeline_comm_stream = get_stream(priority=-1, slot=0)
                                pipeline_comm_stream_wave1 = get_stream(
                                    priority=-1, slot=1
                                )
                                pipeline_combine_stream = pipeline_comm_stream_wave1
                                if num_expert_waves >= 3 or use_c_last_split_sms:
                                    pipeline_last_combine_stream = get_stream(
                                        priority=-1, slot=2
                                    )
                                full_duplex_comm = (
                                    pipeline_combine_stream is not pipeline_comm_stream
                                )
                            except TypeError:
                                pipeline_comm_stream = get_stream()
                                pipeline_comm_stream_wave1 = pipeline_comm_stream
                                pipeline_combine_stream = pipeline_comm_stream
                        else:
                            pipeline_comm_stream = torch.cuda.Stream(priority=-1)
                            pipeline_comm_stream_wave1 = torch.cuda.Stream(priority=-1)
                            pipeline_combine_stream = pipeline_comm_stream_wave1
                            full_duplex_comm = True
                else:
                    fits_shared = (
                        actual_disp_sms <= ep_green_ctx.comm_sms
                        and actual_comb_sms <= ep_green_ctx.comm_sms
                    )
                    if not fits_shared:
                        logger.warning_once(
                            "Post-clamp N-wave comm SMs (D=%d, C=%d) exceed "
                            "shared comm GreenCtx (%d SMs); falling back to "
                            "high-priority primary comm streams to avoid "
                            "cudaErrorCooperativeLaunchTooLarge.",
                            actual_disp_sms,
                            actual_comb_sms,
                            ep_green_ctx.comm_sms,
                        )
                        ep_green_ctx = None
                        pipeline_comm_green_sms = None
                        if callable(get_stream):
                            try:
                                pipeline_comm_stream = get_stream(priority=-1, slot=0)
                                pipeline_comm_stream_wave1 = get_stream(
                                    priority=-1, slot=1
                                )
                                pipeline_combine_stream = pipeline_comm_stream_wave1
                                if num_expert_waves >= 3 or use_c_last_split_sms:
                                    pipeline_last_combine_stream = get_stream(
                                        priority=-1, slot=2
                                    )
                                full_duplex_comm = (
                                    pipeline_combine_stream is not pipeline_comm_stream
                                )
                            except TypeError:
                                pipeline_comm_stream = get_stream()
                                pipeline_comm_stream_wave1 = pipeline_comm_stream
                                pipeline_combine_stream = pipeline_comm_stream
                        else:
                            pipeline_comm_stream = torch.cuda.Stream(priority=-1)
                            pipeline_comm_stream_wave1 = torch.cuda.Stream(priority=-1)
                            pipeline_combine_stream = pipeline_comm_stream_wave1
                            full_duplex_comm = True
                    else:
                        can_full_duplex = (
                            actual_disp_sms + actual_comb_sms <= ep_green_ctx.comm_sms
                        )
                        if comm_streams is not None and len(comm_streams) == 2:
                            pipeline_comm_stream, pipeline_comm_stream_wave1 = (
                                comm_streams
                            )
                            if can_full_duplex:
                                pipeline_combine_stream = comm_streams[1]
                                full_duplex_comm = True
                            else:
                                if num_expert_waves >= 3:
                                    logger.warning_once(
                                        "Post-clamp N-wave comm SMs (%d + %d > %d comm "
                                        "GreenCtx SMs); serializing D/C onto one comm "
                                        "GreenCtx stream to guarantee zero cooperative "
                                        "deadlock.",
                                        actual_disp_sms,
                                        actual_comb_sms,
                                        ep_green_ctx.comm_sms,
                                    )
                                pipeline_combine_stream = pipeline_comm_stream
                        else:
                            pipeline_comm_stream = ep_green_ctx.comm_stream
                            pipeline_comm_stream_wave1 = ep_green_ctx.comm_stream
                            pipeline_combine_stream = ep_green_ctx.comm_stream
                        pipeline_disp_can_run_combine = (
                            actual_comb_sms <= ep_green_ctx.comm_sms
                        )
                if ep_green_ctx is not None:
                    pipeline_moe_stream = ep_green_ctx.compute_stream
                    pipeline_moe_green_sms = ep_green_ctx.compute_sms
                    if callable(get_stream):
                        try:
                            pipeline_last_combine_stream = get_stream(
                                priority=-1, slot=2
                            )
                        except TypeError:
                            pipeline_last_combine_stream = torch.cuda.Stream(
                                priority=-1
                            )
                    else:
                        pipeline_last_combine_stream = torch.cuda.Stream(priority=-1)
            elif callable(get_stream):
                try:
                    pipeline_comm_stream = get_stream(priority=-1, slot=0)
                    pipeline_comm_stream_wave1 = get_stream(priority=-1, slot=1)
                    pipeline_combine_stream = pipeline_comm_stream_wave1
                    if num_expert_waves >= 3 or use_c_last_split_sms:
                        pipeline_last_combine_stream = get_stream(priority=-1, slot=2)
                    full_duplex_comm = (
                        pipeline_combine_stream is not pipeline_comm_stream
                    )
                except TypeError:
                    pipeline_comm_stream = get_stream()
                    pipeline_combine_stream = pipeline_comm_stream
            pipeline_comm_disjoint = disjoint_comm_active
            if ep_green_ctx is not None:
                if disjoint_comm_active and ep_green_ctx.has_disjoint_comm_ctxs:
                    pipeline_comb_green_sms = int(ep_green_ctx.disjoint_comm_sms[1])
                else:
                    pipeline_comb_green_sms = int(ep_green_ctx.comm_sms)
            last_buf_cfg = getattr(buffers[-1], "config", None)
            last_buf_comb_sms = getattr(last_buf_cfg, "combine_num_sms", None)
            actual_last_comb_sms = (
                int(last_buf_comb_sms)
                if isinstance(last_buf_comb_sms, int) and last_buf_comb_sms > 0
                else last_wave_comb_sms
            )
            if (
                envs.VLLM_FLASHINFER_RDMA_PRE_ENGRAM_C_LAST_COMM_CTX
                and ep_green_ctx is not None
                and pipeline_comb_green_sms is not None
                and pipeline_combine_stream is not None
                and comb_sms <= pipeline_comb_green_sms
            ):
                if actual_last_comb_sms <= pipeline_comb_green_sms:
                    pipeline_comm_last_buffer = buffers[-1]
                else:
                    pre_engram_comb_sms = max(
                        1, min(full_sms, pipeline_comb_green_sms)
                    )
                    cand_comm_last = all2all_manager.get_handle(
                        {
                            **base_args,
                            "num_experts": wave_global_counts[num_expert_waves - 1],
                            "slot_id": num_expert_waves,
                            "use_ubatching": False,
                            "dispatch_num_sms": disp_sms,
                            "combine_num_sms": pre_engram_comb_sms,
                        }
                    )
                    cand_cfg = getattr(cand_comm_last, "config", None)
                    cand_comb_sms = getattr(cand_cfg, "combine_num_sms", None)
                    eff_cand_comb_sms = (
                        int(cand_comb_sms)
                        if isinstance(cand_comb_sms, int) and cand_comb_sms > 0
                        else pre_engram_comb_sms
                    )
                    if eff_cand_comb_sms <= pipeline_comb_green_sms:
                        pipeline_comm_last_buffer = cand_comm_last
                    else:
                        logger.warning_once(
                            "Pre-Engram C(last) comm handle combine_num_sms "
                            "(%d) exceeds comm GreenCtx combine partition (%d SMs); "
                            "skipping comm GreenCtx isolation for Pre-Engram C(last).",
                            eff_cand_comb_sms,
                            pipeline_comb_green_sms,
                        )
            if (
                low_m_single_wave_buffer is not None
                and pipeline_last_combine_stream is None
                and callable(get_stream)
            ):
                try:
                    pipeline_last_combine_stream = get_stream(priority=-1, slot=2)
                except TypeError:
                    pipeline_last_combine_stream = None
            get_out_cache = getattr(
                all2all_manager, "get_dispatch_out_cache", None
            ) or getattr(all2all_manager, "get_pipeline_dispatch_out_cache", None)
            if callable(get_out_cache):
                pipeline_dispatch_out_cache = get_out_cache()
            if want_hybrid_chunk_pipeline:
                chunk_full_duplex = envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FULL_DUPLEX
                chunk_comm_env_set = (
                    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_COMM_SMS" in os.environ
                )
                if ep_green_ctx is not None and ep_green_ctx.has_disjoint_comm_ctxs:
                    disp_ctx_sms, comb_ctx_sms = ep_green_ctx.disjoint_comm_sms[:2]
                    chunk_disp_sms = (
                        envs.VLLM_FLASHINFER_RDMA_DISPATCH_NUM_SMS
                        if envs.VLLM_FLASHINFER_RDMA_DISPATCH_NUM_SMS is not None
                        else (
                            envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_COMM_SMS
                            if chunk_comm_env_set
                            else disp_ctx_sms
                        )
                    )
                    chunk_comb_sms = (
                        envs.VLLM_FLASHINFER_RDMA_COMBINE_NUM_SMS
                        if envs.VLLM_FLASHINFER_RDMA_COMBINE_NUM_SMS is not None
                        else (
                            envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_COMM_SMS
                            if chunk_comm_env_set
                            else comb_ctx_sms
                        )
                    )
                else:
                    chunk_comm_default = (
                        envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_COMM_SMS
                        if chunk_comm_env_set
                        else (
                            ep_green_ctx.comm_sms
                            if ep_green_ctx is not None
                            else envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_COMM_SMS
                        )
                    )
                    chunk_disp_sms = (
                        envs.VLLM_FLASHINFER_RDMA_DISPATCH_NUM_SMS
                        if envs.VLLM_FLASHINFER_RDMA_DISPATCH_NUM_SMS is not None
                        else chunk_comm_default
                    )
                    chunk_comb_sms = (
                        envs.VLLM_FLASHINFER_RDMA_COMBINE_NUM_SMS
                        if envs.VLLM_FLASHINFER_RDMA_COMBINE_NUM_SMS is not None
                        else chunk_comm_default
                    )
                if chunk_disp_sms <= 0 or chunk_comb_sms <= 0:
                    raise ValueError(
                        "Hybrid FlashInfer RDMA chunk pipeline SM budgets must be > 0, "
                        f"got dispatch_num_sms={chunk_disp_sms}, "
                        f"combine_num_sms={chunk_comb_sms}."
                    )
                if ep_green_ctx is not None:
                    if chunk_full_duplex and ep_green_ctx.has_disjoint_comm_ctxs:
                        disp_ctx_sms, comb_ctx_sms = ep_green_ctx.disjoint_comm_sms[:2]
                        chunk_disp_sms = max(1, min(chunk_disp_sms, disp_ctx_sms))
                        chunk_comb_sms = max(1, min(chunk_comb_sms, comb_ctx_sms))
                    elif chunk_full_duplex:
                        if chunk_disp_sms + chunk_comb_sms > ep_green_ctx.comm_sms:
                            logger.warning_once(
                                "Hybrid RDMA full-duplex chunk pipeline comm SMs "
                                "(D=%d + C=%d) exceed shared comm GreenCtx (%d SMs); "
                                "falling back to 2-slot double-buffer chunk pipeline "
                                "to guarantee deadlock-free overlap.",
                                chunk_disp_sms,
                                chunk_comb_sms,
                                ep_green_ctx.comm_sms,
                            )
                            chunk_full_duplex = False
                            chunk_disp_sms = max(
                                1, min(chunk_disp_sms, ep_green_ctx.comm_sms)
                            )
                            chunk_comb_sms = max(
                                1, min(chunk_comb_sms, ep_green_ctx.comm_sms)
                            )
                    else:
                        comm_cap = (
                            int(ep_green_ctx.disjoint_comm_sms[0])
                            if ep_green_ctx.has_disjoint_comm_ctxs
                            else int(ep_green_ctx.comm_sms)
                        )
                        chunk_disp_sms = max(1, min(chunk_disp_sms, comm_cap))
                        chunk_comb_sms = max(1, min(chunk_comb_sms, comm_cap))

                chunk_num_slots = 3 if chunk_full_duplex else 2
                chunk_ctx_extra: dict[str, int] = {}
                if envs.VLLM_FLASHINFER_RDMA_DISPATCH_NUM_CONTEXTS is None:
                    # Bound full-E dispatch contexts at
                    # min(local_experts, max(24, D_sms)) to halve CX8 QP usage
                    # on E=400 while avoiding the 8-ctx lock cliff.
                    chunk_disp_ctx = min(
                        max(1, moe.num_local_experts), max(24, chunk_disp_sms)
                    )
                    if chunk_disp_ctx < moe.num_local_experts:
                        chunk_ctx_extra["dispatch_num_contexts"] = chunk_disp_ctx

                chunk_pipeline_buffers = tuple(
                    all2all_manager.get_handle(
                        {
                            **base_args,
                            "num_experts": moe.num_experts,
                            "slot_id": num_expert_waves + 2 + slot_idx,
                            "use_ubatching": False,
                            "dispatch_num_sms": chunk_disp_sms,
                            "combine_num_sms": chunk_comb_sms,
                            **chunk_ctx_extra,
                        }
                    )
                    for slot_idx in range(chunk_num_slots)
                )
                cbuf0_cfg = getattr(chunk_pipeline_buffers[0], "config", None)
                ceff_d = getattr(cbuf0_cfg, "dispatch_num_sms", None)
                ceff_c = getattr(cbuf0_cfg, "combine_num_sms", None)
                chunk_pipeline_comm_sms = (
                    int(ceff_d)
                    if isinstance(ceff_d, int) and ceff_d > 0
                    else chunk_disp_sms,
                    int(ceff_c)
                    if isinstance(ceff_c, int) and ceff_c > 0
                    else chunk_comb_sms,
                )
                if ep_green_ctx is not None:
                    if chunk_full_duplex and ep_green_ctx.has_disjoint_comm_ctxs:
                        c_streams = get_or_create_comm_green_streams(
                            count=2, priority=-1
                        )
                        if c_streams is None or len(c_streams) != 2:
                            c_streams = ep_green_ctx.disjoint_comm_streams[:2]
                        disp_ctx_sms, comb_ctx_sms = ep_green_ctx.disjoint_comm_sms[:2]
                        if (
                            len(c_streams) == 2
                            and chunk_pipeline_comm_sms[0] <= disp_ctx_sms
                            and chunk_pipeline_comm_sms[1] <= comb_ctx_sms
                        ):
                            chunk_pipeline_comm_stream = c_streams[0]
                            chunk_pipeline_combine_stream = c_streams[1]
                            chunk_pipeline_moe_stream = ep_green_ctx.compute_stream
                            chunk_pipeline_moe_green_sms = ep_green_ctx.compute_sms
                            chunk_pipeline_comm_disjoint = True
                        else:
                            logger.warning_once(
                                "Post-clamp hybrid chunk comm SMs (D=%d, C=%d) exceed "
                                "disjoint GreenCtx partitions (%d, %d SMs); falling "
                                "back to high-priority primary comm streams.",
                                chunk_pipeline_comm_sms[0],
                                chunk_pipeline_comm_sms[1],
                                disp_ctx_sms,
                                comb_ctx_sms,
                            )
                            if callable(get_stream):
                                try:
                                    chunk_pipeline_comm_stream = get_stream(
                                        priority=-1, slot=0
                                    )
                                    chunk_pipeline_combine_stream = get_stream(
                                        priority=-1, slot=1
                                    )
                                except TypeError:
                                    chunk_pipeline_comm_stream = get_stream(priority=-1)
                                    chunk_pipeline_combine_stream = get_stream(
                                        priority=-1, channel=1
                                    )
                    elif chunk_full_duplex:
                        c_streams = get_or_create_comm_green_streams(
                            count=2, priority=-1
                        )
                        if (
                            c_streams is not None
                            and len(c_streams) == 2
                            and chunk_pipeline_comm_sms[0] + chunk_pipeline_comm_sms[1]
                            <= ep_green_ctx.comm_sms
                        ):
                            chunk_pipeline_comm_stream = c_streams[0]
                            chunk_pipeline_combine_stream = c_streams[1]
                            chunk_pipeline_moe_stream = ep_green_ctx.compute_stream
                            chunk_pipeline_moe_green_sms = ep_green_ctx.compute_sms
                            chunk_pipeline_comm_disjoint = True
                        else:
                            logger.warning_once(
                                "Post-clamp hybrid full-duplex chunk comm SMs "
                                "(D=%d + C=%d) exceed shared comm GreenCtx (%d SMs); "
                                "downgrading hybrid chunk pipeline to 2-slot mode.",
                                chunk_pipeline_comm_sms[0],
                                chunk_pipeline_comm_sms[1],
                                ep_green_ctx.comm_sms,
                            )
                            chunk_full_duplex = False
                            chunk_pipeline_buffers = chunk_pipeline_buffers[:2]
                            chunk_pipeline_comm_stream = ep_green_ctx.comm_stream
                            chunk_pipeline_combine_stream = None
                            chunk_pipeline_moe_stream = ep_green_ctx.compute_stream
                            chunk_pipeline_moe_green_sms = ep_green_ctx.compute_sms
                    else:
                        comm_cap = (
                            int(ep_green_ctx.disjoint_comm_sms[0])
                            if ep_green_ctx.has_disjoint_comm_ctxs
                            else int(ep_green_ctx.comm_sms)
                        )
                        if (
                            chunk_pipeline_comm_sms[0] <= comm_cap
                            and chunk_pipeline_comm_sms[1] <= comm_cap
                        ):
                            chunk_pipeline_comm_stream = (
                                ep_green_ctx.disjoint_comm_streams[0]
                                if ep_green_ctx.has_disjoint_comm_ctxs
                                else ep_green_ctx.comm_stream
                            )
                            chunk_pipeline_moe_stream = ep_green_ctx.compute_stream
                            chunk_pipeline_moe_green_sms = ep_green_ctx.compute_sms
                            keep_c_last_in_green_ctx = (
                                envs.VLLM_DSV41_OVERLAP_QKV_COMBINE > 0
                                or envs.VLLM_KIMI_K3_DEFER_LAST_COMBINE > 0
                                or envs.VLLM_MOE_SHARED_EXPERT_OVERLAP_TAIL_COMBINE
                                or envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SPLIT_SHARED
                            )
                            if not keep_c_last_in_green_ctx:
                                chunk_pipeline_last_combine_stream = (
                                    pipeline_last_combine_stream
                                )
                        elif callable(get_stream):
                            try:
                                chunk_pipeline_comm_stream = get_stream(
                                    priority=-1, slot=0
                                )
                            except TypeError:
                                chunk_pipeline_comm_stream = get_stream(priority=-1)
                else:
                    chunk_pipeline_comm_stream = pipeline_comm_stream
                    if chunk_full_duplex:
                        chunk_pipeline_combine_stream = (
                            pipeline_combine_stream
                            if pipeline_combine_stream is not pipeline_comm_stream
                            else None
                        )
                logger.info_once(
                    "Enabled FlashInfer RDMA hybrid prefill chunk pipeline "
                    "(E=%d, capacity=%d, slots=%d, full_duplex=%s, D=%d/C=%d SMs, "
                    "disp_ctx=%s, green_moe=%s, disjoint=%s).",
                    moe.num_experts,
                    capacity,
                    len(chunk_pipeline_buffers),
                    chunk_full_duplex,
                    chunk_pipeline_comm_sms[0],
                    chunk_pipeline_comm_sms[1],
                    chunk_ctx_extra.get("dispatch_num_contexts", "default"),
                    chunk_pipeline_moe_green_sms,
                    chunk_pipeline_comm_disjoint,
                )
            c_last_desc = (
                f"comm-GreenCtx C{num_expert_waves - 1}={actual_last_comb_sms}"
                if c_last_stream_mode == "comm"
                and pipeline_comb_green_sms is not None
                and actual_last_comb_sms <= pipeline_comb_green_sms
                else f"full-SM C{num_expert_waves - 1}"
            )
            logger.info_once(
                "Enabled FlashInfer RDMA %d-wave expert pipeline "
                "(E_waves=%s, E_local_waves=%s, buf[0..%d] D=%d/C=%d SMs, "
                "buf[%d] D=%d/C=%d SMs, full_duplex=%s, unchain=%s, c_last=%s, "
                "d0_first=%s, low_m_1wave=%d(cap=%d,sms=%d,ctx=%d), %s).",
                num_expert_waves,
                wave_global_counts,
                pipeline_wave_local_counts,
                num_expert_waves - 2,
                actual_disp_sms,
                actual_comb_sms,
                num_expert_waves - 1,
                actual_disp_sms,
                actual_last_comb_sms,
                full_duplex_comm,
                envs.VLLM_FLASHINFER_RDMA_UNCHAIN_COMBINE,
                c_last_stream_mode,
                envs.VLLM_FLASHINFER_RDMA_DISPATCH_BEFORE_SHARED,
                low_m_single_wave_max_tokens,
                low_m_cap,
                low_m_sms,
                low_m_disp_ctx,
                (
                    f"hardware disjoint GreenCtx "
                    f"disp={ep_green_ctx.disjoint_comm_sms[0]}/"
                    f"comb={ep_green_ctx.disjoint_comm_sms[1]}/"
                    f"compute={ep_green_ctx.compute_sms} SMs + {c_last_desc}"
                    if ep_green_ctx is not None and disjoint_comm_active
                    else (
                        f"hardware GreenCtx comm={ep_green_ctx.comm_sms}/"
                        f"compute={ep_green_ctx.compute_sms} SMs + {c_last_desc}"
                        if ep_green_ctx is not None
                        else "high-priority comm streams"
                    )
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
            want_disjoint_green_ctx = (
                chunk_green_req > 0
                and full_duplex
                and envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_DISJOINT_GREEN_CTX
            )
            chunk_green_ctx = None
            chunk_disjoint_active = False
            if chunk_green_req > 0 and not full_duplex:
                chunk_green_ctx = cuda_green_ctx.maybe_create_comm_compute_green_ctx(
                    comm_sms=chunk_green_req,
                    force_enable=True,
                )
                if chunk_green_ctx is not None:
                    dispatch_sms = min(dispatch_sms, chunk_green_ctx.comm_sms)
                    combine_sms = min(combine_sms, chunk_green_ctx.comm_sms)
            elif want_disjoint_green_ctx:
                disjoint_req = cuda_green_ctx.resolve_disjoint_comm_group_sms(
                    chunk_green_req,
                    disp_sms=envs.VLLM_FLASHINFER_RDMA_DISPATCH_NUM_SMS,
                    comb_sms=envs.VLLM_FLASHINFER_RDMA_COMBINE_NUM_SMS,
                )
                if disjoint_req is not None:
                    chunk_green_ctx = (
                        cuda_green_ctx.maybe_create_comm_compute_green_ctx(
                            comm_sms=chunk_green_req,
                            comm_group_sms=disjoint_req,
                            force_enable=True,
                        )
                    )
                if (
                    chunk_green_ctx is not None
                    and chunk_green_ctx.has_disjoint_comm_ctxs
                ):
                    disp_ctx_sms, comb_ctx_sms = chunk_green_ctx.disjoint_comm_sms[:2]
                    dispatch_sms = min(dispatch_sms, disp_ctx_sms)
                    combine_sms = min(combine_sms, comb_ctx_sms)
                    chunk_disjoint_active = True
                else:
                    logger.warning_once(
                        "Requested 3-way disjoint GreenCtx for full-duplex chunk "
                        "pipeline (green_ctx=%d SMs) was unavailable; falling back "
                        "to high-priority primary comm streams.",
                        chunk_green_req,
                    )
                    chunk_green_ctx = None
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
            if chunk_green_ctx is not None and chunk_disjoint_active:
                comm_streams = get_or_create_comm_green_streams(count=2, priority=-1)
                if comm_streams is None or len(comm_streams) != 2:
                    comm_streams = chunk_green_ctx.disjoint_comm_streams[:2]
                disp_ctx_sms, comb_ctx_sms = chunk_green_ctx.disjoint_comm_sms[:2]
                if (
                    len(comm_streams) == 2
                    and chunk_pipeline_comm_sms[0] <= disp_ctx_sms
                    and chunk_pipeline_comm_sms[1] <= comb_ctx_sms
                ):
                    pipeline_comm_stream = comm_streams[0]
                    pipeline_combine_stream = comm_streams[1]
                    pipeline_moe_stream = chunk_green_ctx.compute_stream
                    pipeline_moe_green_sms = chunk_green_ctx.compute_sms
                    pipeline_comm_green_sms = chunk_green_ctx.comm_sms
                    pipeline_comm_disjoint = True
                    logger.info_once(
                        "Chunk pipeline 3-way disjoint hardware GreenCtx active: "
                        "disp=%d SMs, comb=%d SMs, moe=%d SMs (lost=%d, backend=%s).",
                        disp_ctx_sms,
                        comb_ctx_sms,
                        chunk_green_ctx.compute_sms,
                        chunk_green_ctx.lost_sms,
                        chunk_green_ctx.backend,
                    )
                else:
                    logger.warning_once(
                        "Post-clamp chunk pipeline comm SMs (D=%d, C=%d) exceed "
                        "disjoint GreenCtx partitions (%d, %d SMs); falling back "
                        "to high-priority primary comm streams.",
                        chunk_pipeline_comm_sms[0],
                        chunk_pipeline_comm_sms[1],
                        disp_ctx_sms,
                        comb_ctx_sms,
                    )
                    chunk_green_ctx = None
                    chunk_disjoint_active = False
                    if callable(get_stream):
                        pipeline_comm_stream = get_stream(priority=-1)
                        pipeline_combine_stream = get_stream(priority=-1, channel=1)
            elif chunk_green_ctx is not None:
                pipeline_comm_stream = chunk_green_ctx.comm_stream
                pipeline_moe_stream = chunk_green_ctx.compute_stream
                pipeline_moe_green_sms = chunk_green_ctx.compute_sms
                pipeline_comm_green_sms = chunk_green_ctx.comm_sms
                keep_c_last_in_green_ctx = (
                    envs.VLLM_DSV41_OVERLAP_QKV_COMBINE > 0
                    or envs.VLLM_KIMI_K3_DEFER_LAST_COMBINE > 0
                    or envs.VLLM_MOE_SHARED_EXPERT_OVERLAP_TAIL_COMBINE
                    or envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SPLIT_SHARED
                )
                if callable(get_stream) and not keep_c_last_in_green_ctx:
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
                "high-priority %s, %s).",
                "full-duplex 3-slot" if full_duplex else "double-buffer",
                capacity,
                moe.num_experts,
                num_slots,
                chunk_pipeline_comm_sms[0],
                chunk_pipeline_comm_sms[1],
                "disp_stream+comb_stream" if full_duplex else "comm_stream",
                (
                    "3-way disjoint GreenCtx "
                    f"disp={chunk_green_ctx.disjoint_comm_sms[0]}/"
                    f"comb={chunk_green_ctx.disjoint_comm_sms[1]}/"
                    f"moe={chunk_green_ctx.compute_sms} SMs"
                    if chunk_green_ctx is not None and chunk_disjoint_active
                    else (
                        f"hardware GreenCtx comm={chunk_green_ctx.comm_sms}/"
                        f"moe={chunk_green_ctx.compute_sms} SMs"
                        if chunk_green_ctx is not None
                        else "no static GreenCtx"
                    )
                ),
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
            one_wave_req = (
                envs.VLLM_FLASHINFER_RDMA_1WAVE_SPLIT_SHARED_COMBINE
                or one_wave_overlap_mode != "off"
            )
            if one_wave_overlap_mode == "combine":
                one_wave_shared_overlap_mode = "combine_only"
                one_wave_allow_sp_sharded_shared = True
            elif one_wave_overlap_mode == "split":
                one_wave_shared_overlap_mode = "split"
                one_wave_allow_sp_sharded_shared = True
            elif one_wave_overlap_mode == "hook_split":
                one_wave_shared_overlap_mode = "hook_split"
                one_wave_allow_sp_sharded_shared = True
            elif one_wave_overlap_mode == "hook_combine":
                one_wave_shared_overlap_mode = "hook_combine"
                one_wave_allow_sp_sharded_shared = True
            is_one_wave_hook_mode = one_wave_shared_overlap_mode in (
                "hook_split",
                "hook_combine",
            )
            handle_args: dict[str, Any] = {
                **base_args,
                "slot_id": 0,
                "use_ubatching": False,
            }
            one_wave_combine_sms = (
                envs.VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_SMS if one_wave_req else 0
            )
            one_wave_dispatch_sms = (
                envs.VLLM_FLASHINFER_RDMA_1WAVE_DISPATCH_SMS if one_wave_req else 0
            )
            if one_wave_req and is_one_wave_hook_mode:
                # Zero-SM hook modes run SEND/RECV on the single primary
                # compute_stream (never concurrent with shared_experts or PCIe
                # IPC collectives), so dispatch and combine retain full primary
                # SMs with zero SM capping or comm GreenCtx partitioning.
                if one_wave_combine_sms > 0 or one_wave_dispatch_sms > 0:
                    logger.info_once(
                        "Ignoring VLLM_FLASHINFER_RDMA_1WAVE_{DISPATCH,COMBINE}_SMS "
                        "(%d/%d) under VLLM_FLASHINFER_RDMA_1WAVE_SHARED_OVERLAP_MODE="
                        "%s (zero-SM hook modes retain full primary SMs on "
                        "compute_stream).",
                        one_wave_dispatch_sms,
                        one_wave_combine_sms,
                        one_wave_overlap_mode,
                    )
                    one_wave_combine_sms = 0
                    one_wave_dispatch_sms = 0
            else:
                if (
                    one_wave_req
                    and one_wave_allow_sp_sharded_shared
                    and one_wave_combine_sms <= 0
                    and envs.VLLM_FLASHINFER_RDMA_COMBINE_NUM_SMS is None
                ):
                    one_wave_combine_sms = _DEFAULT_1WAVE_SP_COMBINE_SMS
                    logger.info_once(
                        "Auto-capping 1-wave combine_num_sms=%d for "
                        "VLLM_FLASHINFER_RDMA_1WAVE_SHARED_OVERLAP_MODE=%s "
                        "(reserves SMs for concurrent shared_experts / PCIe IPC "
                        "without cutting dispatch or routed_experts SMs).",
                        one_wave_combine_sms,
                        one_wave_overlap_mode,
                    )
                if one_wave_req and one_wave_combine_sms > 0:
                    handle_args["combine_num_sms"] = one_wave_combine_sms

                if one_wave_req:
                    if one_wave_shared_overlap_mode == "combine_only":
                        if one_wave_dispatch_sms > 0:
                            logger.info_once(
                                "Ignoring VLLM_FLASHINFER_RDMA_1WAVE_DISPATCH_SMS=%d "
                                "under VLLM_FLASHINFER_RDMA_1WAVE_SHARED_OVERLAP_MODE="
                                "combine (dispatch runs uncontended on full primary "
                                "SMs).",
                                one_wave_dispatch_sms,
                            )
                            one_wave_dispatch_sms = 0
                    else:
                        if (
                            one_wave_allow_sp_sharded_shared
                            and one_wave_dispatch_sms <= 0
                            and envs.VLLM_FLASHINFER_RDMA_DISPATCH_NUM_SMS is None
                        ):
                            one_wave_dispatch_sms = _DEFAULT_1WAVE_SP_DISPATCH_SMS
                            logger.info_once(
                                "Auto-capping 1-wave dispatch_num_sms=%d for "
                                "VLLM_FLASHINFER_RDMA_1WAVE_SHARED_OVERLAP_MODE=split "
                                "(prevents cooperative dispatch SM contention with "
                                "concurrent SP-sharded shared_experts Phase 1).",
                                one_wave_dispatch_sms,
                            )
                        if one_wave_dispatch_sms > 0:
                            handle_args["dispatch_num_sms"] = one_wave_dispatch_sms

            buffers = all2all_manager.get_handle(handle_args)
            if one_wave_req:
                use_one_wave_split_shared = True
                buf_cfg = getattr(buffers, "config", None)
                actual_comb_sms = getattr(buf_cfg, "combine_num_sms", None)
                actual_disp_sms = getattr(buf_cfg, "dispatch_num_sms", None)
                if is_one_wave_hook_mode:
                    one_wave_dispatch_stream = None
                    one_wave_combine_stream = None
                    one_wave_combine_green_sms = None
                    backend_info_fn = getattr(buffers, "backend_info", None)
                    if callable(backend_info_fn):
                        try:
                            binfo = backend_info_fn()
                        except Exception:
                            binfo = None
                        if isinstance(binfo, dict) and not binfo.get(
                            "gin_hook_defer_flush", False
                        ):
                            logger.warning_once(
                                "VLLM_FLASHINFER_RDMA_1WAVE_SHARED_OVERLAP_MODE=%s "
                                "is active without FlashInfer "
                                "FLASHINFER_RDMA_HOOK_DEFER_FLUSH=1 "
                                "(backend_info['gin_hook_defer_flush']=%r): "
                                "SEND_PHASE will still block on outbound RC ACK "
                                "flushes. Set FLASHINFER_RDMA_HOOK_DEFER_FLUSH=1 "
                                "on an updated FlashInfer GIN build for zero-SM "
                                "wire-RTT overlap.",
                                one_wave_overlap_mode,
                                binfo.get("gin_hook_defer_flush", None),
                            )
                else:
                    if (
                        one_wave_combine_sms <= 0
                        and envs.VLLM_FLASHINFER_RDMA_COMBINE_NUM_SMS is None
                    ):
                        logger.warning_once(
                            "VLLM_FLASHINFER_RDMA_1WAVE_SPLIT_SHARED_COMBINE=1 "
                            "with uncapped combine SMs "
                            "(VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_SMS=0): cooperative "
                            "low_precision_combine may occupy nearly all SMs (e.g. "
                            "180/188 CTAs for E=896 on SM120) and starve concurrent "
                            "shared_experts.forward_down_proj(). Set "
                            "VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_SMS (e.g. 64..96) "
                            "to reserve SMs for down_proj without cutting dispatch "
                            "or routed_experts SMs."
                        )
                    get_stream = getattr(
                        all2all_manager, "get_pipeline_comm_stream", None
                    )
                    primary_comm_stream = None
                    if callable(get_stream):
                        try:
                            primary_comm_stream = get_stream(priority=-1, slot=0)
                        except TypeError:
                            try:
                                primary_comm_stream = get_stream(priority=-1)
                            except TypeError:
                                primary_comm_stream = get_stream()
                    if one_wave_shared_overlap_mode == "combine_only":
                        one_wave_dispatch_stream = None
                        one_wave_combine_stream = primary_comm_stream
                    else:
                        one_wave_dispatch_stream = primary_comm_stream
                        one_wave_combine_stream = primary_comm_stream
                    effective_comb_sms = (
                        one_wave_combine_sms
                        if one_wave_combine_sms > 0
                        else (
                            int(actual_comb_sms)
                            if isinstance(actual_comb_sms, int) and actual_comb_sms > 0
                            else 0
                        )
                    )
                    if (
                        envs.VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_GREEN_CTX
                        and effective_comb_sms > 0
                    ):
                        req_green_sms = (
                            int(actual_comb_sms)
                            if isinstance(actual_comb_sms, int) and actual_comb_sms > 0
                            else effective_comb_sms
                        )
                        comm_only = cuda_green_ctx.maybe_create_comm_only_green_stream(
                            comm_sms=req_green_sms,
                            comm_priority=-1,
                        )
                        if comm_only is not None:
                            g_stream, g_sms = comm_only
                            if (
                                isinstance(actual_comb_sms, int)
                                and actual_comb_sms > g_sms
                            ):
                                logger.warning_once(
                                    "Post-clamp 1-wave combine_num_sms (%d) exceeds "
                                    "comm-only GreenCtx (%d SMs); falling back to "
                                    "high-priority primary combine stream to avoid "
                                    "cudaErrorCooperativeLaunchTooLarge.",
                                    actual_comb_sms,
                                    g_sms,
                                )
                            else:
                                one_wave_combine_stream = g_stream
                                one_wave_combine_green_sms = g_sms
                    get_out_cache = getattr(
                        all2all_manager, "get_dispatch_out_cache", None
                    ) or getattr(
                        all2all_manager, "get_pipeline_dispatch_out_cache", None
                    )
                    if callable(get_out_cache):
                        pipeline_dispatch_out_cache = get_out_cache()
                logger.info_once(
                    "Enabled FlashInfer RDMA 1-wave shared-expert overlap "
                    "(mode=%s, sp_sharded=%s, E=%d, capacity=%d, D_sms=%s, "
                    "C_sms=%s, combine_ctx=%s; routed_experts & dense GEMMs "
                    "retain full primary SMs).",
                    one_wave_shared_overlap_mode,
                    one_wave_allow_sp_sharded_shared,
                    moe.num_experts,
                    capacity,
                    actual_disp_sms if actual_disp_sms is not None else "full",
                    actual_comb_sms if actual_comb_sms is not None else "full",
                    (
                        "primary compute_stream (zero-SM hook)"
                        if is_one_wave_hook_mode
                        else (
                            f"comm-only GreenCtx({one_wave_combine_green_sms} SMs)"
                            if one_wave_combine_green_sms is not None
                            else "primary priority=-1"
                        )
                    ),
                )

        prealloc_output_dtype = FlashInferRdmaPrepareAndFinalize.resolve_output_dtype(
            dispatch_dtype, quant_config
        )
        use_compact_dispatch = False
        if envs.VLLM_FLASHINFER_RDMA_COMPACT_PREFILL_DISPATCH:
            if not use_chunk_pipeline:
                logger.warning_once(
                    "VLLM_FLASHINFER_RDMA_COMPACT_PREFILL_DISPATCH=1 requires "
                    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE=1; ignoring."
                )
            elif not FlashInferRdmaPrepareAndFinalize.supports_compact_dispatch():
                logger.warning_once(
                    "VLLM_FLASHINFER_RDMA_COMPACT_PREFILL_DISPATCH=1 requires "
                    "FlashInfer RdmaMoeAlltoAll.dispatch(..., compact=True); "
                    "falling back to padded dispatch layout."
                )
            elif prealloc_output_dtype == "bf16" and dispatch_dtype in (
                "fp8",
                "nvfp4",
            ):
                logger.warning_once(
                    "VLLM_FLASHINFER_RDMA_COMPACT_PREFILL_DISPATCH=1 requires "
                    "wire-format or BF16 dispatch (got dispatch_dtype=%s, "
                    "output_dtype=%s); falling back to padded dispatch layout.",
                    dispatch_dtype,
                    prealloc_output_dtype,
                )
            else:
                use_compact_dispatch = True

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
            pipeline_comm_green_sms=pipeline_comm_green_sms,
            pipeline_comb_green_sms=pipeline_comb_green_sms,
            pipeline_comm_last_buffer=pipeline_comm_last_buffer,
            pipeline_last_combine_stream=pipeline_last_combine_stream,
            low_m_single_wave_buffer=low_m_single_wave_buffer,
            low_m_single_wave_max_tokens=low_m_single_wave_max_tokens,
            pipeline_dispatch_out_cache=pipeline_dispatch_out_cache,
            chunk_pipeline_comm_sms=chunk_pipeline_comm_sms,
            chunk_pipeline_buffers=chunk_pipeline_buffers,
            chunk_pipeline_comm_stream=chunk_pipeline_comm_stream,
            chunk_pipeline_combine_stream=chunk_pipeline_combine_stream,
            chunk_pipeline_moe_stream=chunk_pipeline_moe_stream,
            chunk_pipeline_moe_green_sms=chunk_pipeline_moe_green_sms,
            chunk_pipeline_last_combine_stream=chunk_pipeline_last_combine_stream,
            chunk_pipeline_comm_disjoint=chunk_pipeline_comm_disjoint,
            prealloc_output_dtype=prealloc_output_dtype,
            pipeline_wave_local_counts=pipeline_wave_local_counts,
            pipeline_comm_disjoint=pipeline_comm_disjoint,
            pipeline_disp_can_run_combine=pipeline_disp_can_run_combine,
            compact_dispatch=use_compact_dispatch,
            experts_per_token=moe.experts_per_token,
            one_wave_split_shared=use_one_wave_split_shared,
            one_wave_dispatch_stream=one_wave_dispatch_stream,
            one_wave_combine_stream=one_wave_combine_stream,
            one_wave_combine_green_sms=one_wave_combine_green_sms,
            one_wave_shared_overlap_mode=one_wave_shared_overlap_mode,
            one_wave_allow_sp_sharded_shared=one_wave_allow_sp_sharded_shared,
            expert_pipeline_allow_sp_sharded_shared=(
                expert_pipeline_allow_sp_sharded_shared
            ),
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
