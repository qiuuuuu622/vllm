# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

import vllm.envs as envs
from vllm.model_executor.layers.fused_moe.eplb_triton import (
    REPLICA_ROUTING_ATOMIC_RR,
    REPLICA_ROUTING_LEGACY,
    parse_replica_routing_mode,
)
from vllm.model_executor.layers.fused_moe.eplb_triton import (
    eplb_map_and_record as _eplb_map_and_record,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

_TOPK = 6

# Adapted from:
# https://github.com/sgl-project/sglang/blob/main/python/sglang/jit_kernel/moe_fused_gate.py


def dsv4_topk_platform_supported() -> bool:
    """CUDA, and on ROCm only gfx950, the one ROCm arch it is validated on."""
    if current_platform.is_cuda():
        return True
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx950

        return on_gfx950()
    return False


def can_use_dsv4_topk(
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor | None,
    topk: int,
    renormalize: bool,
    indices_dtype: torch.dtype,
) -> bool:
    return (
        dsv4_topk_platform_supported()
        and gating_output.dtype == torch.float32
        and gating_output.ndim == 2
        and gating_output.shape[1] in (256, 384)
        and gating_output.is_contiguous()
        and correction_bias is not None
        and correction_bias.dtype == torch.float32
        and correction_bias.shape == (gating_output.shape[1],)
        and correction_bias.is_contiguous()
        and topk == _TOPK
        and renormalize
        and indices_dtype in (torch.int32, torch.int64)
    )


if dsv4_topk_platform_supported():

    @triton.jit
    def _dsv4_topk_kernel(
        gating_output_ptr,
        correction_bias_ptr,
        is_padding_ptr,
        topk_weights_ptr,
        topk_ids_ptr,
        routed_scaling_factor,
        input_ids_ptr,
        bias_vl_ptr,
        image_sentinel_lo,
        NUM_EXPERTS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_PADDING: tl.constexpr,
        HAS_VL: tl.constexpr,
        launch_pdl: tl.constexpr,
    ):
        row = tl.program_id(0)
        expert_offsets = tl.arange(0, BLOCK_N)
        expert_mask = expert_offsets < NUM_EXPERTS
        bias = tl.load(
            correction_bias_ptr + expert_offsets, mask=expert_mask, other=0.0
        ).to(tl.float32)
        if HAS_VL:
            # Image tokens carry five consecutive in-vocab sentinel ids
            # starting at image_sentinel_lo and use bias_vl for expert
            # selection instead of the regular correction bias. Ids above the
            # sentinel block are regular special tokens and must not match.
            token_id = tl.load(input_ids_ptr + row).to(tl.int64)
            bias_vl = tl.load(
                bias_vl_ptr + expert_offsets, mask=expert_mask, other=0.0
            ).to(tl.float32)
            is_image = (token_id >= image_sentinel_lo) & (
                token_id < image_sentinel_lo + 5
            )
            bias = tl.where(is_image, bias_vl, bias)

        if launch_pdl:
            tl.extra.cuda.gdc_wait()

        logits = tl.load(
            gating_output_ptr + row * NUM_EXPERTS + expert_offsets,
            mask=expert_mask,
            other=0.0,
        ).to(tl.float32)
        weights = tl.sqrt(tl.where(logits > 20.0, logits, tl.log(1.0 + tl.exp(logits))))
        current = tl.where(expert_mask, weights + bias, -float("inf"))
        current = tl.where(current == current, current, -1e30)

        topk_offsets = tl.arange(0, 8)
        selected_weights = tl.zeros([8], dtype=tl.float32)
        selected_ids = tl.zeros([8], dtype=tl.int32)
        for slot in tl.static_range(6):
            max_value = tl.max(current, axis=0)
            candidate = tl.where(current == max_value, expert_offsets, NUM_EXPERTS)
            expert_id = tl.min(candidate, axis=0).to(tl.int32)
            selected_weight = tl.sum(
                tl.where(expert_offsets == expert_id, weights, 0.0), axis=0
            )
            is_slot = topk_offsets == slot
            selected_weights = tl.where(is_slot, selected_weight, selected_weights)
            selected_ids = tl.where(is_slot, expert_id, selected_ids)
            current = tl.where(expert_offsets == expert_id, -float("inf"), current)

        weight_sum = tl.sum(selected_weights, axis=0)
        selected_weights *= routed_scaling_factor / tl.where(
            weight_sum > 0.0, weight_sum, 1.0
        )
        output_mask = topk_offsets < 6
        output_offsets = row * 6 + topk_offsets

        if HAS_PADDING:
            is_padding = tl.load(is_padding_ptr + row)
            selected_weights = tl.where(is_padding, 0.0, selected_weights)
            selected_ids = tl.where(is_padding, -1, selected_ids)

        if launch_pdl:
            tl.extra.cuda.gdc_launch_dependents()

        tl.store(topk_weights_ptr + output_offsets, selected_weights, mask=output_mask)
        tl.store(topk_ids_ptr + output_offsets, selected_ids, mask=output_mask)


def dsv4_topk(
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    indices_dtype: torch.dtype,
    routed_scaling_factor: float,
    is_padding: torch.Tensor | None = None,
    input_ids: torch.Tensor | None = None,
    bias_vl: torch.Tensor | None = None,
    image_sentinel_lo: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_tokens, num_experts = gating_output.shape
    if is_padding is not None:
        assert is_padding.dtype == torch.bool
        assert is_padding.shape == (num_tokens,)
        assert is_padding.device == gating_output.device
        assert is_padding.is_contiguous()
        assert indices_dtype in (torch.int32, torch.int64), (
            "Padding requires a signed indices dtype for the -1 sentinel."
        )
    has_vl = bias_vl is not None and image_sentinel_lo > 0
    if bias_vl is not None:
        assert input_ids is not None, "bias_vl routing requires input_ids"
        assert bias_vl.dtype == torch.float32 and bias_vl.is_contiguous()
        assert bias_vl.shape == (num_experts,)
        assert input_ids.is_contiguous()
    shape = (num_tokens, _TOPK)
    topk_weights = gating_output.new_empty(shape, dtype=torch.float32)
    topk_ids = gating_output.new_empty(shape, dtype=indices_dtype)
    if num_tokens > 0:
        _dsv4_topk_kernel[(num_tokens,)](
            gating_output,
            correction_bias,
            is_padding,
            topk_weights,
            topk_ids,
            routed_scaling_factor,
            input_ids,
            bias_vl,
            image_sentinel_lo,
            NUM_EXPERTS=num_experts,
            BLOCK_N=triton.next_power_of_2(num_experts),
            HAS_PADDING=is_padding is not None,
            HAS_VL=has_vl,
            num_warps=1,
            launch_pdl=current_platform.is_arch_support_pdl(),
        )
    return topk_weights, topk_ids


# --- VLLM_DSV4_FUSED_TOPK_EPLB_SPLIT ---


def fused_topk_eplb_split_enabled() -> bool:
    return envs.VLLM_DSV4_FUSED_TOPK_EPLB_SPLIT


if dsv4_topk_platform_supported():

    @triton.jit(do_not_specialize=["ep_rank"])
    def _dsv4_topk_eplb_split_kernel(
        gating_output_ptr,
        correction_bias_ptr,
        is_padding_ptr,
        topk_weights_ptr,
        topk_ids_ptr,
        routed_scaling_factor,
        input_ids_ptr,
        bias_vl_ptr,
        image_sentinel_lo,
        # EPLB pointers (unused when HAS_EPLB=False)
        logical_replica_count_ptr,
        logical_to_physical_ptr,
        expert_load_ptr,
        record_enabled_ptr,
        num_unpadded_tokens_ptr,
        num_logical_experts,
        map_slots,
        num_physical_experts,
        local_replica_count_ptr,
        local_logical_to_physical_ptr,
        local_map_slots,
        ep_rank,
        rr_cursor_ptr,
        # N-wave split pointers (unused when NUM_WAVES < 2)
        g2p_ptr,
        wave_out_ptr,
        numel,
        num_local_experts: tl.constexpr,
        wave_local: tl.constexpr,
        NUM_EXPERTS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_PADDING: tl.constexpr,
        HAS_VL: tl.constexpr,
        HAS_EPLB: tl.constexpr,
        HAS_NUM_UNPADDED: tl.constexpr,
        HAS_LOCAL_EPLB: tl.constexpr,
        LOCAL_SPILLOVER_PCT: tl.constexpr,
        HAS_RR_CURSOR: tl.constexpr,
        REPLICA_ROUTING_MODE: tl.constexpr,
        NUM_WAVES: tl.constexpr,
        HAS_G2P: tl.constexpr,
        launch_pdl: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        expert_offsets = tl.arange(0, BLOCK_N)
        expert_mask = expert_offsets < NUM_EXPERTS
        bias = tl.load(
            correction_bias_ptr + expert_offsets, mask=expert_mask, other=0.0
        ).to(tl.float32)
        if HAS_VL:
            token_id = tl.load(input_ids_ptr + row).to(tl.int64)
            bias_vl = tl.load(
                bias_vl_ptr + expert_offsets, mask=expert_mask, other=0.0
            ).to(tl.float32)
            is_image = (token_id >= image_sentinel_lo) & (
                token_id < image_sentinel_lo + 5
            )
            bias = tl.where(is_image, bias_vl, bias)

        if launch_pdl:
            tl.extra.cuda.gdc_wait()

        logits = tl.load(
            gating_output_ptr + row * NUM_EXPERTS + expert_offsets,
            mask=expert_mask,
            other=0.0,
        ).to(tl.float32)
        weights = tl.sqrt(tl.where(logits > 20.0, logits, tl.log(1.0 + tl.exp(logits))))
        current = tl.where(expert_mask, weights + bias, -float("inf"))
        current = tl.where(current == current, current, -1e30)

        topk_offsets = tl.arange(0, 8)
        selected_weights = tl.zeros([8], dtype=tl.float32)
        selected_ids = tl.zeros([8], dtype=tl.int32)
        for slot in tl.static_range(6):
            max_value = tl.max(current, axis=0)
            candidate = tl.where(current == max_value, expert_offsets, NUM_EXPERTS)
            expert_id = tl.min(candidate, axis=0).to(tl.int32)
            selected_weight = tl.sum(
                tl.where(expert_offsets == expert_id, weights, 0.0), axis=0
            )
            is_slot = topk_offsets == slot
            selected_weights = tl.where(is_slot, selected_weight, selected_weights)
            selected_ids = tl.where(is_slot, expert_id, selected_ids)
            current = tl.where(expert_offsets == expert_id, -float("inf"), current)

        weight_sum = tl.sum(selected_weights, axis=0)
        selected_weights *= routed_scaling_factor / tl.where(
            weight_sum > 0.0, weight_sum, 1.0
        )
        output_mask = topk_offsets < 6
        output_offsets = row * 6 + topk_offsets

        if HAS_PADDING:
            is_padding = tl.load(is_padding_ptr + row)
            selected_weights = tl.where(is_padding, 0.0, selected_weights)
            selected_ids = tl.where(is_padding, -1, selected_ids)

        # Stage 2 (fused in registers): EPLB logical->physical map + load record.
        if HAS_EPLB:
            phys_ids = _eplb_map_and_record(
                selected_ids.to(tl.int64),
                row,
                output_mask,
                logical_to_physical_ptr,
                logical_replica_count_ptr,
                num_logical_experts,
                map_slots,
                expert_load_ptr,
                num_physical_experts,
                record_enabled_ptr,
                num_unpadded_tokens_ptr if HAS_NUM_UNPADDED else None,
                local_logical_to_physical_ptr if HAS_LOCAL_EPLB else None,
                local_replica_count_ptr if HAS_LOCAL_EPLB else None,
                local_map_slots if HAS_LOCAL_EPLB else 0,
                LOCAL_SPILLOVER_PCT,
                ep_rank,
                rr_cursor_ptr if HAS_RR_CURSOR else None,
                REPLICA_ROUTING_MODE,
            ).to(tl.int32)
        else:
            phys_ids = selected_ids

        if launch_pdl:
            tl.extra.cuda.gdc_launch_dependents()

        tl.store(topk_weights_ptr + output_offsets, selected_weights, mask=output_mask)
        tl.store(
            topk_ids_ptr + output_offsets,
            phys_ids.to(topk_ids_ptr.dtype.element_ty),
            mask=output_mask,
        )

        # Stage 3 (fused in registers): N-wave RDMA expert-pipeline split.
        if NUM_WAVES >= 2:
            raw_valid = phys_ids >= 0
            if HAS_G2P:
                safe_id = tl.where(raw_valid, phys_ids, 0)
                mapped_phys = tl.load(
                    g2p_ptr + safe_id, mask=output_mask & raw_valid, other=-1
                ).to(tl.int32)
                mapped_phys = tl.where(raw_valid, mapped_phys, -1)
            else:
                mapped_phys = phys_ids
            phys_valid = mapped_phys >= 0
            rank_id = mapped_phys // num_local_experts
            local_e = mapped_phys - rank_id * num_local_experts
            wave_id = local_e // wave_local
            slot_in_wave = local_e - wave_id * wave_local
            mapped = rank_id * wave_local + slot_in_wave
            numel_i64 = tl.cast(numel, tl.int64)
            for w in tl.static_range(NUM_WAVES):
                val = tl.where(phys_valid & (wave_id == w), mapped, -1)
                tl.store(
                    wave_out_ptr + tl.cast(w, tl.int64) * numel_i64 + output_offsets,
                    val,
                    mask=output_mask,
                )


def dsv4_topk_eplb_split(
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    indices_dtype: torch.dtype,
    routed_scaling_factor: float,
    *,
    is_padding: torch.Tensor | None = None,
    input_ids: torch.Tensor | None = None,
    bias_vl: torch.Tensor | None = None,
    image_sentinel_lo: int = 0,
    logical_to_physical_map: torch.Tensor | None = None,
    logical_replica_count: torch.Tensor | None = None,
    local_logical_to_physical_map: torch.Tensor | None = None,
    local_replica_count: torch.Tensor | None = None,
    local_spillover_pct: int = 0,
    ep_rank: int = 0,
    replica_routing_mode: int = REPLICA_ROUTING_LEGACY,
    replica_rr_cursor: torch.Tensor | None = None,
    expert_load_view: torch.Tensor | None = None,
    record_enabled: torch.Tensor | None = None,
    num_unpadded_tokens: torch.Tensor | None = None,
    num_waves: int = 0,
    num_local_experts: int = 1,
    global_to_physical: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Single-kernel fused DSv4 top-6 + optional EPLB mapping/recording +
    optional N-wave RDMA split (100% bit-exact, CUDA-Graph safe)."""
    num_tokens, num_experts = gating_output.shape
    has_vl = bias_vl is not None and image_sentinel_lo > 0
    has_eplb = logical_to_physical_map is not None
    has_local_eplb = False
    has_rr_cursor = False
    spill_pct = 0
    routing_mode = (
        parse_replica_routing_mode(replica_routing_mode)
        if has_eplb
        else REPLICA_ROUTING_LEGACY
    )
    if has_eplb:
        assert logical_to_physical_map is not None
        assert logical_replica_count is not None
        assert expert_load_view is not None and expert_load_view.is_contiguous()
        assert record_enabled is not None
        l2p = logical_to_physical_map.contiguous()
        lrc = logical_replica_count.contiguous()
        num_logical = int(lrc.shape[0])
        map_slots = int(l2p.shape[1])
        num_physical = int(expert_load_view.shape[0])
        if local_logical_to_physical_map is not None:
            assert local_replica_count is not None
            local_l2p = local_logical_to_physical_map.contiguous()
            local_lrc = local_replica_count.contiguous()
            local_map_slots = int(local_l2p.shape[1])
            has_local_eplb = True
            spill_pct = max(0, min(100, int(local_spillover_pct)))
        else:
            local_l2p = l2p
            local_lrc = lrc
            local_map_slots = 1
        if routing_mode == REPLICA_ROUTING_ATOMIC_RR and replica_rr_cursor is not None:
            assert replica_rr_cursor.ndim == 1 and replica_rr_cursor.is_contiguous()
            assert replica_rr_cursor.dtype == torch.int32
            assert replica_rr_cursor.shape[0] == num_logical
            rr_cur = replica_rr_cursor
            has_rr_cursor = True
        else:
            rr_cur = expert_load_view
    else:
        l2p = lrc = expert_load_view = record_enabled = gating_output
        local_l2p = local_lrc = rr_cur = gating_output
        num_logical = map_slots = num_physical = local_map_slots = 1

    shape = (num_tokens, _TOPK)
    topk_weights = gating_output.new_empty(shape, dtype=torch.float32)
    topk_ids = gating_output.new_empty(shape, dtype=indices_dtype)
    if num_waves >= 2:
        assert num_local_experts >= num_waves and num_local_experts % num_waves == 0
        wave_local = num_local_experts // num_waves
        waves_buf: torch.Tensor | None = gating_output.new_empty(
            (num_waves, num_tokens, _TOPK), dtype=torch.int32
        )
        g2p = (
            global_to_physical.to(
                dtype=torch.int32, device=gating_output.device
            ).contiguous()
            if global_to_physical is not None
            else topk_ids
        )
    else:
        num_waves = 0
        wave_local = 1
        waves_buf = None
        g2p = topk_ids

    if num_tokens > 0:
        _dsv4_topk_eplb_split_kernel[(num_tokens,)](
            gating_output,
            correction_bias,
            is_padding,
            topk_weights,
            topk_ids,
            routed_scaling_factor,
            input_ids,
            bias_vl,
            image_sentinel_lo,
            lrc,
            l2p,
            expert_load_view,
            record_enabled,
            num_unpadded_tokens,
            num_logical,
            map_slots,
            num_physical,
            local_lrc,
            local_l2p,
            local_map_slots,
            int(ep_rank) if has_eplb else 0,
            rr_cur,
            g2p,
            waves_buf if waves_buf is not None else topk_ids,
            num_tokens * _TOPK,
            num_local_experts=num_local_experts,
            wave_local=wave_local,
            NUM_EXPERTS=num_experts,
            BLOCK_N=triton.next_power_of_2(num_experts),
            HAS_PADDING=is_padding is not None,
            HAS_VL=has_vl,
            HAS_EPLB=has_eplb,
            HAS_NUM_UNPADDED=has_eplb and (num_unpadded_tokens is not None),
            HAS_LOCAL_EPLB=has_local_eplb,
            LOCAL_SPILLOVER_PCT=spill_pct,
            HAS_RR_CURSOR=has_rr_cursor,
            REPLICA_ROUTING_MODE=routing_mode,
            NUM_WAVES=num_waves,
            HAS_G2P=num_waves >= 2 and (global_to_physical is not None),
            num_warps=1,
            launch_pdl=current_platform.is_arch_support_pdl(),
        )
    return topk_weights, topk_ids, waves_buf
