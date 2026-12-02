# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer SM12x CuTe-DSL fused NVFP4 MoE experts.

Consumes pre-quantized NVFP4 activations with linear FP8 block scales so EP
AllGather stays packed in NVFP4. Routes tokens via `nvfp4_route_meta_triton`,
scatters into 128x4-swizzled TMA tiles for prefill (or gathers directly for
decode), fuses activation + NVFP4 requantization in
`cute_dsl_sm12x_fc1_act_q1_nvfp4`, and fuses weighted reduction in
`cute_dsl_sm12x_fc2_finalize_nvfp4`.
"""

import functools
import math
from typing import Any

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kNvfp4Dynamic,
    kNvfp4Static,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.flashinfer import has_flashinfer_cutedsl_sm12x_moe_nvfp4
from vllm.v1.worker.ubatching import dbo_enabled

_TMA_ROWS_PER_EXPERT_THRESHOLD = 64
_MIN_WORKLIST_BM = 8
_ALIGN_BYTES = 16
# SMs left free for high-priority PCIe DMA ring flag/reduce kernels when
# persistent MoE CTAs (1 CTA/SM via 83 KB smem) overlap DBO comm_stream.
_DBO_COMM_RESERVED_SMS = 8


@functools.cache
def _sm12x_modules() -> tuple[Any, Any, Any]:
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import (
        moe_fp4_fc1_act_q1 as fc1_mod,
    )
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import (
        moe_fp4_fc2_finalize as fc2_mod,
    )
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import (
        moe_fp4_q0_route_triton as q0_mod,
    )

    return fc1_mod, fc2_mod, q0_mod


def _align16(nbytes: int) -> int:
    return (nbytes + _ALIGN_BYTES - 1) & ~(_ALIGN_BYTES - 1)


def _worklist_capacity(total_pairs: int, num_experts: int, bm: int) -> int:
    nonempty = min(total_pairs, num_experts)
    return max(1, (total_pairs + (bm - 1) * max(nonempty - 1, 0) + bm - 1) // bm)


def _ws2_specs(
    m: int, topk: int, inter: int, local_num_experts: int, fc1_mod: Any
) -> tuple[tuple[str, tuple[int, ...], torch.dtype], ...]:
    total_pairs = m * topk
    wl_cap = _worklist_capacity(total_pairs, local_num_experts, _MIN_WORKLIST_BM)
    sf_inter_shape = fc1_mod.out_sf_shape(total_pairs, inter, local_num_experts)
    return (
        ("counts", (local_num_experts,), torch.int32),
        ("offsets", (local_num_experts + 1,), torch.int32),
        ("cursor", (local_num_experts,), torch.int32),
        ("token_map", (total_pairs,), torch.int32),
        ("token_weights", (total_pairs,), torch.float32),
        ("dst_rows", (m, topk), torch.int32),
        ("sf_dst_rows", (m, topk), torch.int32),
        ("local_ids", (m, topk), torch.int32),
        ("weights", (m, topk), torch.float32),
        ("worklist", (3, wl_cap), torch.int32),
        ("workcount", (1,), torch.int32),
        ("q_inter", (total_pairs, inter // 2), torch.uint8),
        ("sf_inter", sf_inter_shape, torch.uint8),
    )


def _slice_specs(
    raw: torch.Tensor,
    specs: tuple[tuple[str, tuple[int, ...], torch.dtype], ...],
) -> dict[str, torch.Tensor]:
    views: dict[str, torch.Tensor] = {}
    cur = 0
    for name, shape, dtype in specs:
        cur = _align16(cur)
        nbytes = math.prod(shape) * dtype.itemsize
        views[name] = raw[cur : cur + nbytes].view(dtype).view(shape)
        cur += nbytes
    return views


@triton.jit
def _scatter_prequant_nvfp4_kernel(
    x_q_ptr,
    x_sf_ptr,
    dst_rows_ptr,
    sf_dst_rows_ptr,
    q_out_ptr,
    sf_out_ptr,
    total_pairs,
    top_k: tl.constexpr,
    packed_k: tl.constexpr,
    sf_k: tl.constexpr,
    sf_col_tiles: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= total_pairs:
        return
    dst_row = tl.load(dst_rows_ptr + pid)
    if dst_row < 0:
        return
    sf_dst_row = tl.load(sf_dst_rows_ptr + pid)
    tok = pid // top_k
    k_offs = tl.arange(0, BLOCK_K)
    for k0 in range(0, packed_k, BLOCK_K):
        idx = k0 + k_offs
        mask = idx < packed_k
        val = tl.load(x_q_ptr + tok * packed_k + idx, mask=mask)
        tl.store(q_out_ptr + dst_row * packed_k + idx, val, mask=mask)

    row_tile = sf_dst_row // 128
    row_in = sf_dst_row - row_tile * 128
    row_blk = row_in // 32
    row_grp = row_in - row_blk * 32
    base_tile = row_tile * sf_col_tiles
    row_sub = row_grp * 16 + row_blk * 4
    for s0 in range(0, sf_k, BLOCK_K):
        col = s0 + k_offs
        sm = col < sf_k
        sv = tl.load(x_sf_ptr + tok * sf_k + col, mask=sm)
        col_tile = col // 4
        col_in = col - col_tile * 4
        sf_idx = (base_tile + col_tile) * 512 + row_sub + col_in
        tl.store(sf_out_ptr + sf_idx, sv, mask=sm)


def _fi_activation(fc1_mod: Any, activation: MoEActivation) -> Any:
    return {
        MoEActivation.SILU: fc1_mod.ActivationType.Swiglu,
        MoEActivation.SITU: fc1_mod.ActivationType.Situ,
        MoEActivation.RELU2_NO_MUL: fc1_mod.ActivationType.Relu2,
    }[activation]


class FlashInferCuteDSLSm12xExperts(mk.FusedMoEExpertsModular):
    """SM12x CuTe-DSL NVFP4 MoE experts consuming pre-quantized FP4 inputs."""

    def __init__(self, moe_config: FusedMoEConfig, quant_config: FusedMoEQuantConfig):
        super().__init__(moe_config=moe_config, quant_config=quant_config)
        assert quant_config.quant_dtype == "nvfp4"
        self.ep_size = max(1, moe_config.moe_parallel_config.ep_size)
        self.gemm1_clamp_limit = quant_config.gemm1_clamp_limit
        self.situ_beta = moe_config.activation_situ_beta
        self.situ_linear_beta = moe_config.activation_situ_linear_beta
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(torch.device(moe_config.device))
            self.num_sms = props.multi_processor_count
            self._sm_version = f"sm_{props.major}{props.minor}"
        else:
            self.num_sms = 1
            self._sm_version = "sm_120"

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        p = current_platform
        return (
            p.is_cuda()
            and p.is_device_capability_family(120)
            and has_flashinfer_cutedsl_sm12x_moe_nvfp4()
        )

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> bool:
        return (weight_key, activation_key) == (kNvfp4Static, kNvfp4Dynamic)

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation in (
            MoEActivation.SILU,
            MoEActivation.SITU,
            MoEActivation.RELU2_NO_MUL,
        )

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return True

    @staticmethod
    def _supports_shape(hidden_dim: int) -> bool:
        return hidden_dim >= 128 and hidden_dim % 128 == 0

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        ok, reason = mk.FusedMoEExperts.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )
        if not ok:
            return False, reason
        if moe_config.in_dtype != torch.bfloat16:
            return False, f"requires bfloat16 activations, got {moe_config.in_dtype}"
        if moe_config.has_bias:
            return False, "requires bias-free experts"
        if moe_config.swiglu_alpha is not None or moe_config.swiglu_beta is not None:
            return False, "requires standard SwiGLU alpha/beta"
        if (
            moe_config.swiglu_limit is not None
            and moe_config.activation != MoEActivation.SILU
        ):
            return False, "swiglu_limit requires SILU activation"
        if (
            moe_config.activation == MoEActivation.SITU
            and moe_config.activation_situ_beta is None
        ):
            return False, "SITU requires activation_situ_beta"
        inter = moe_config.intermediate_size_per_partition
        if inter < 128 or inter % 128 != 0:
            return False, f"intermediate_size_per_partition={inter} must align to 128"
        return True, None

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def _select_tiles(
        self,
        m: int,
        topk: int,
        inter: int,
        hidden_dim: int,
        local_num_experts: int,
        activation: MoEActivation,
    ) -> tuple[tuple[int, int, int], bool, tuple[int, int, int]]:
        fc1_mod, fc2_mod, _ = _sm12x_modules()
        est_local_rows = max(1, (m * topk + self.ep_size - 1) // self.ep_size)
        if est_local_rows >= _TMA_ROWS_PER_EXPERT_THRESHOLD * local_num_experts:
            return (128, 128, 128), False, (128, 128, 128)
        fi_act = _fi_activation(fc1_mod, activation)
        fc1_tile, gather = fc1_mod.select_tactic(
            total_rows=est_local_rows,
            n=inter,
            k=hidden_dim,
            num_experts=local_num_experts,
            num_sms=self.num_sms,
            activation=fi_act,
        )
        fc2_tile = fc2_mod.select_tile(
            total_rows=est_local_rows,
            n=hidden_dim,
            k=inter,
            num_experts=local_num_experts,
            num_sms=self.num_sms,
        )
        return fc1_tile, gather, fc2_tile

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        fc1_mod, _, q0_mod = _sm12x_modules()
        hidden_dim = K * 2
        inter = self.adjust_N_for_activation(N, activation)
        total_pairs = M * topk
        _, gather, _ = self._select_tiles(
            M, topk, inter, hidden_dim, local_num_experts, activation
        )
        if gather or total_pairs == 0:
            ws13_shape: tuple[int, ...] = (0,)
        else:
            padded_rows = q0_mod.compute_padded_offset(
                total_pairs, local_num_experts, 128
            )
            ws13_bytes = _align16(total_pairs * K) + _align16(
                padded_rows * (hidden_dim // 16)
            )
            ws13_shape = ((ws13_bytes + 1) // 2,)

        ws2_bytes = 0
        for _, shape, dtype in _ws2_specs(M, topk, inter, local_num_experts, fc1_mod):
            ws2_bytes = _align16(ws2_bytes) + math.prod(shape) * dtype.itemsize
        return ws13_shape, ((_align16(ws2_bytes) + 1) // 2,), (M, hidden_dim)

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        m = int(hidden_states.shape[0])
        if m == 0:
            return
        assert a1q_scale is not None
        assert self.w1_scale is not None and self.w2_scale is not None
        assert self.g1_alphas is not None and self.g2_alphas is not None
        assert self.a1_gscale is not None and self.a2_gscale is not None

        fc1_mod, fc2_mod, q0_mod = _sm12x_modules()
        e_local, packed_k, topk = (
            int(w1.shape[0]),
            int(hidden_states.shape[1]),
            int(topk_ids.shape[1]),
        )
        total_pairs, hidden_dim = m * topk, packed_k * 2
        inter = self.adjust_N_for_activation(int(w1.shape[1]), activation)
        fi_act = _fi_activation(fc1_mod, activation)

        fc1_tile, gather, fc2_tile = self._select_tiles(
            m, topk, inter, hidden_dim, e_local, activation
        )
        fc1_swap, fc2_swap = fc1_mod.is_swapab(fc1_tile), fc2_mod.is_swapab(fc2_tile)

        ws = _slice_specs(
            workspace2.view(torch.uint8).reshape(-1),
            _ws2_specs(m, topk, inter, e_local, fc1_mod),
        )
        if expert_map is not None:
            flat_ids = topk_ids.reshape(-1)
            map_size = int(expert_map.shape[0])
            valid = (flat_ids >= 0) & (flat_ids < map_size)
            safe_ids = flat_ids.clamp(0, map_size - 1)
            mapped = torch.index_select(expert_map, 0, safe_ids)
            ws["local_ids"].reshape(-1).copy_(torch.where(valid, mapped, -1))
            routed_ids = ws["local_ids"]
        elif topk_ids.dtype == torch.int32 and topk_ids.is_contiguous():
            routed_ids = topk_ids
        else:
            ws["local_ids"].copy_(topk_ids)
            routed_ids = ws["local_ids"]

        if apply_router_weight_on_input:
            ws["weights"].fill_(1.0)
            routed_weights = ws["weights"]
        elif topk_weights.dtype == torch.float32 and topk_weights.is_contiguous():
            routed_weights = topk_weights
        else:
            ws["weights"].copy_(topk_weights)
            routed_weights = ws["weights"]

        base_meta = (
            ws["counts"],
            ws["offsets"],
            ws["cursor"],
            ws["token_map"],
            ws["token_weights"],
            ws["dst_rows"],
            ws["sf_dst_rows"],
        )
        route_ws = (
            q0_mod.Nvfp4DecodeRouteMetaWorkspace(
                *base_meta, ws["worklist"], ws["workcount"]
            )
            if fc1_swap
            else q0_mod.Nvfp4RouteMetaWorkspace(*base_meta)
        )
        q0_mod.nvfp4_route_meta_triton(
            routed_ids,
            routed_weights,
            e_local,
            workspace=route_ws,
            tile_m=fc1_tile[0] if fc1_swap else None,
        )

        x_q = hidden_states.contiguous()
        x_sf = a1q_scale.view(torch.uint8).reshape(m, hidden_dim // 16).contiguous()
        if gather:
            fc1_a_q, fc1_a_sf = x_q, x_sf
        else:
            padded_rows = q0_mod.compute_padded_offset(total_pairs, e_local, 128)
            s13 = _slice_specs(
                workspace13.view(torch.uint8).reshape(-1),
                (
                    ("q_out", (total_pairs, packed_k), torch.uint8),
                    ("scale_out", (padded_rows, hidden_dim // 16), torch.uint8),
                ),
            )
            _scatter_prequant_nvfp4_kernel[(total_pairs,)](
                x_q,
                x_sf,
                ws["dst_rows"],
                ws["sf_dst_rows"],
                s13["q_out"],
                s13["scale_out"],
                total_pairs,
                topk,
                packed_k,
                hidden_dim // 16,
                hidden_dim // 64,
                BLOCK_K=256,
            )
            fc1_a_q, fc1_a_sf = s13["q_out"], s13["scale_out"]

        dbo_eff_sms = (
            self.num_sms - _DBO_COMM_RESERVED_SMS
            if dbo_enabled() and self.num_sms > _DBO_COMM_RESERVED_SMS + 16
            else 0
        )

        a1_gs, a2_gs = self.a1_gscale.reshape(-1)[:1], self.a2_gscale.reshape(-1)[:1]
        if dbo_eff_sms > 0 and not fc1_swap:
            swiglu_limit = (
                self.gemm1_clamp_limit if activation == MoEActivation.SILU else None
            )
            situ_beta = (
                self.situ_beta
                if activation == MoEActivation.SITU and self.situ_beta is not None
                else 4.0
            )
            situ_linear_beta = (
                self.situ_linear_beta
                if activation == MoEActivation.SITU
                and self.situ_linear_beta is not None
                else 25.0
            )
            with torch.accelerator.device_index(fc1_a_q.device.index):
                fc1_op = fc1_mod._op(
                    inter,
                    hidden_dim,
                    tuple(fc1_tile),
                    torch.uint8,
                    fi_act,
                    None,
                    False,
                    swiglu_limit,
                    situ_beta,
                    situ_linear_beta,
                    gather=gather,
                )
                fc1_args = fc1_mod.make_args(
                    fc1_a_q,
                    fc1_a_sf,
                    w1,
                    self.w1_scale,
                    ws["q_inter"],
                    ws["sf_inter"],
                    ws["offsets"],
                    self.g1_alphas,
                    a1_gs,
                    a2_gs,
                    fc1_op.cfg.epi,
                    fc1_op.cfg.TILE,
                    token_map=ws["token_map"] if gather else None,
                    worklist=None,
                    workcount=None,
                )
                fc1_mod.compiled_kernel(
                    fc1_args,
                    op=fc1_op,
                    grid_x=dbo_eff_sms,
                    sm_version=self._sm_version,
                )(*fc1_args)
        else:
            fc1_kwargs: dict[str, Any] = {
                "token_map": ws["token_map"] if gather else None,
                "activation": fi_act,
                "tile": fc1_tile,
                "out_q": ws["q_inter"],
                "out_sf": ws["sf_inter"],
                "worklist": ws["worklist"] if fc1_swap else None,
                "workcount": ws["workcount"] if fc1_swap else None,
            }
            if activation == MoEActivation.SILU and self.gemm1_clamp_limit is not None:
                fc1_kwargs["swiglu_limit"] = self.gemm1_clamp_limit
            elif activation == MoEActivation.SITU:
                fc1_kwargs["situ_beta"] = self.situ_beta
                if self.situ_linear_beta is not None:
                    fc1_kwargs["situ_linear_beta"] = self.situ_linear_beta

            fc1_mod.cute_dsl_sm12x_fc1_act_q1_nvfp4(
                fc1_a_q,
                fc1_a_sf,
                w1,
                self.w1_scale,
                ws["offsets"],
                self.g1_alphas,
                a1_gs,
                a2_gs,
                **fc1_kwargs,
            )

        # Stage 2 writes `output` (which may alias `workspace13`) while reading
        # only disjoint `workspace2` tensors.
        output.zero_()
        if fc2_swap:
            if not (fc1_swap and fc2_tile[0] == fc1_tile[0]):
                q0_mod.build_nvfp4_worklist(
                    ws["offsets"],
                    ws["worklist"],
                    ws["workcount"],
                    fc2_tile[0],
                    total_rows=total_pairs,
                )
            fc2_wl, fc2_wc = ws["worklist"], ws["workcount"]
        else:
            fc2_wl, fc2_wc = None, None

        if dbo_eff_sms > 0 and not fc2_swap:
            with torch.accelerator.device_index(ws["q_inter"].device.index):
                fc2_op = fc2_mod.CuteDslSm120GroupedNvfp4Fc2FinalizeOp(
                    hidden_dim,
                    inter,
                    tuple(fc2_tile),
                    fc2_mod.EpiMethod.WG_SCATTER,
                    False,
                )
                fc2_args = fc2_mod.make_args(
                    ws["q_inter"],
                    ws["sf_inter"],
                    w2,
                    self.w2_scale,
                    output,
                    ws["token_map"].to(torch.int32),
                    ws["token_weights"].to(torch.float32),
                    ws["offsets"].to(torch.int32),
                    self.g2_alphas,
                    a2_gs,
                    fc2_op.cfg.epi,
                    fc2_op.cfg.TILE,
                    worklist=None,
                    workcount=None,
                )
                fc2_mod.compiled_kernel(
                    fc2_args,
                    op=fc2_op,
                    grid_x=dbo_eff_sms,
                    sm_version=self._sm_version,
                )(*fc2_args)
        else:
            fc2_mod.cute_dsl_sm12x_fc2_finalize_nvfp4(
                ws["q_inter"],
                ws["sf_inter"],
                w2,
                self.w2_scale,
                ws["offsets"],
                ws["token_map"],
                ws["token_weights"],
                self.g2_alphas,
                a2_gs,
                m,
                tile=fc2_tile,
                out=output,
                worklist=fc2_wl,
                workcount=fc2_wc,
            )
