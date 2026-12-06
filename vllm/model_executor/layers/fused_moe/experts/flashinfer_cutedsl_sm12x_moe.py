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
import weakref
from typing import Any

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.config import get_current_vllm_config_or_none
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
from vllm.model_executor.warmup.cutedsl_warmup import (
    CuTeDSLCompileUnit,
    register_cutedsl_warmup_provider,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.flashinfer import has_flashinfer_cutedsl_sm12x_moe_nvfp4
from vllm.utils.math_utils import next_power_of_2
from vllm.v1.worker.ubatching import dbo_enabled

_TMA_ROWS_PER_EXPERT_THRESHOLD = 64
# Heuristic `m_per_expert` regime anchors across FlashInfer SM12x FC1/FC2
# tile selection (`<=8`, `<=16`, `<=24`, `<=32`, `(32, 48)`, `[48, 64)`,
# plus pre-TMA `64` and `>=64` TMA handled via `_TMA_ROWS_PER_EXPERT_THRESHOLD`).
_HEURISTIC_ROWS_PER_EXPERT_BANDS: tuple[int, ...] = (1, 8, 16, 24, 32, 40, 48)
_PERSISTENT_WARMUP_TOKENS = 2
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


def _min_tokens_for_local_rows(local_rows: int, topk: int, ep_size: int) -> int:
    """Smallest positive `m` with `ceil(m * topk / ep_size) >= local_rows`."""
    if local_rows <= 1:
        return 1
    return ((local_rows - 1) * ep_size) // topk + 1


def _max_tokens_for_local_rows(local_rows: int, topk: int, ep_size: int) -> int:
    """Largest positive `m` with `ceil(m * topk / ep_size) <= local_rows`."""
    return max(1, (local_rows * ep_size) // topk)


def sm12x_moe_warmup_token_counts(
    local_num_experts: int,
    topk: int,
    ep_size: int = 1,
    max_num_tokens: int | None = None,
) -> tuple[int, ...]:
    """Derive sorted token counts spanning every SM12x MoE `m_per_expert` band.

    Computes representative token counts `M` from `(local_num_experts, topk,
    ep_size)` and `_TMA_ROWS_PER_EXPERT_THRESHOLD` so startup warmup probes
    every FlashInfer SM12x heuristic tile regime (`<=8`, `<=16`, `<=24`,
    `<=32`, `(32, 48)`, `[48, 64)`, pre-TMA `m_per_expert == 64`, and
    `>= 64` TMA).
    """
    if local_num_experts <= 0 or topk <= 0 or ep_size <= 0:
        raise ValueError(
            "local_num_experts, topk, and ep_size must be positive, got "
            f"({local_num_experts}, {topk}, {ep_size})"
        )
    if max_num_tokens is not None and max_num_tokens <= 0:
        return ()

    tma_rows = _TMA_ROWS_PER_EXPERT_THRESHOLD * local_num_experts
    tma_m = _min_tokens_for_local_rows(tma_rows, topk, ep_size)
    candidates: set[int] = {1, tma_m}
    if tma_m > 1:
        # Largest non-TMA token count (hits `m_per_expert == 64` with `gather=True`).
        candidates.add(tma_m - 1)
    for band in _HEURISTIC_ROWS_PER_EXPERT_BANDS:
        if band < _TMA_ROWS_PER_EXPERT_THRESHOLD:
            candidates.add(
                _max_tokens_for_local_rows(band * local_num_experts, topk, ep_size)
            )
    # First token count strictly above `m_per_expert == 32` to capture FC1/FC2
    # wave-balance transitions immediately after the decode regime.
    above_32_rows = 32 * local_num_experts + 1
    if above_32_rows < tma_rows:
        candidates.add(_min_tokens_for_local_rows(above_32_rows, topk, ep_size))

    if max_num_tokens is not None:
        candidates = {m for m in candidates if m <= max_num_tokens}
        candidates.add(max_num_tokens)

    return tuple(sorted(candidates))


def _specs_nbytes(
    specs: tuple[tuple[str, tuple[int, ...], torch.dtype], ...],
) -> int:
    total = 0
    for _, shape, dtype in specs:
        total = _align16(total) + math.prod(shape) * dtype.itemsize
    return _align16(total)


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


@triton.jit(do_not_specialize=("num_tokens", "x_q_stride", "x_sf_stride"))
def _scatter_prequant_nvfp4_kernel(
    x_q_ptr,
    x_sf_ptr,
    dst_rows_ptr,
    sf_dst_rows_ptr,
    q_out_ptr,
    sf_out_ptr,
    num_tokens,
    x_q_stride,
    x_sf_stride,
    top_k: tl.constexpr,
    packed_k: tl.constexpr,
    sf_k: tl.constexpr,
    sf_col_tiles: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_SF: tl.constexpr,
    VEC_Q: tl.constexpr,
    VEC_SF: tl.constexpr,
    ALIGN16_Q: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    if tok >= num_tokens:
        return
    pair_base = tok * top_k
    has_valid = False
    for k in range(top_k):
        has_valid = has_valid | (tl.load(dst_rows_ptr + pair_base + k) >= 0)
    if not has_valid:
        return

    if VEC_Q:
        packed_k_u32: tl.constexpr = packed_k // 4
        x_q_u32 = x_q_ptr.to(tl.pointer_type(tl.uint32))
        q_out_u32 = q_out_ptr.to(tl.pointer_type(tl.uint32))
        x_q_row_off = tok * (x_q_stride // 4)
        if ALIGN16_Q:
            x_q_row_off = tl.multiple_of(x_q_row_off, 4)
        k_offs = tl.arange(0, BLOCK_K)
        for k0 in range(0, packed_k_u32, BLOCK_K):
            idx = k0 + k_offs
            mask = idx < packed_k_u32
            val = tl.load(
                x_q_u32 + x_q_row_off + idx,
                mask=mask,
                eviction_policy="evict_first",
            )
            for k in range(top_k):
                dst_row = tl.load(dst_rows_ptr + pair_base + k)
                if dst_row >= 0:
                    dst_off = dst_row.to(tl.int64) * packed_k_u32
                    if ALIGN16_Q:
                        dst_off = tl.multiple_of(dst_off, 4)
                    tl.store(q_out_u32 + dst_off + idx, val, mask=mask)
    else:
        k_offs = tl.arange(0, BLOCK_K)
        x_q_row_off = tok * x_q_stride
        for k0 in range(0, packed_k, BLOCK_K):
            idx = k0 + k_offs
            mask = idx < packed_k
            val = tl.load(
                x_q_ptr + x_q_row_off + idx,
                mask=mask,
                eviction_policy="evict_first",
            )
            for k in range(top_k):
                dst_row = tl.load(dst_rows_ptr + pair_base + k)
                if dst_row >= 0:
                    tl.store(
                        q_out_ptr + dst_row.to(tl.int64) * packed_k + idx,
                        val,
                        mask=mask,
                    )

    if VEC_SF:
        sf_k_u32: tl.constexpr = sf_k // 4
        x_sf_u32 = x_sf_ptr.to(tl.pointer_type(tl.uint32))
        sf_out_u32 = sf_out_ptr.to(tl.pointer_type(tl.uint32))
        x_sf_row_off = tok * (x_sf_stride // 4)
        sf_offs = tl.arange(0, BLOCK_SF)
        for s0 in range(0, sf_k_u32, BLOCK_SF):
            col_tile = s0 + sf_offs
            sm = col_tile < sf_k_u32
            sv = tl.load(
                x_sf_u32 + x_sf_row_off + col_tile,
                mask=sm,
                eviction_policy="evict_first",
            )
            for k in range(top_k):
                dst_row = tl.load(dst_rows_ptr + pair_base + k)
                if dst_row >= 0:
                    sf_dst_row = tl.load(sf_dst_rows_ptr + pair_base + k).to(tl.int64)
                    row_tile = sf_dst_row // 128
                    row_in = sf_dst_row - row_tile * 128
                    row_blk = row_in // 32
                    row_grp = row_in - row_blk * 32
                    base_tile = row_tile * sf_col_tiles
                    row_sub_u32 = row_grp * 4 + row_blk
                    sf_idx = (base_tile + col_tile) * 128 + row_sub_u32
                    tl.store(sf_out_u32 + sf_idx, sv, mask=sm)
    else:
        sf_offs = tl.arange(0, BLOCK_SF)
        x_sf_row_off = tok * x_sf_stride
        for s0 in range(0, sf_k, BLOCK_SF):
            col = s0 + sf_offs
            sm = col < sf_k
            sv = tl.load(
                x_sf_ptr + x_sf_row_off + col,
                mask=sm,
                eviction_policy="evict_first",
            )
            col_tile = col // 4
            col_in = col - col_tile * 4
            for k in range(top_k):
                dst_row = tl.load(dst_rows_ptr + pair_base + k)
                if dst_row >= 0:
                    sf_dst_row = tl.load(sf_dst_rows_ptr + pair_base + k).to(tl.int64)
                    row_tile = sf_dst_row // 128
                    row_in = sf_dst_row - row_tile * 128
                    row_blk = row_in // 32
                    row_grp = row_in - row_blk * 32
                    base_tile = row_tile * sf_col_tiles
                    row_sub = row_grp * 16 + row_blk * 4
                    sf_idx = (base_tile + col_tile) * 512 + row_sub + col_in
                    tl.store(sf_out_ptr + sf_idx, sv, mask=sm)


def scatter_prequant_nvfp4(
    x_q: torch.Tensor,
    x_sf: torch.Tensor,
    dst_rows: torch.Tensor,
    sf_dst_rows: torch.Tensor,
    q_out: torch.Tensor,
    sf_out: torch.Tensor,
    *,
    x_q_stride: int | None = None,
    x_sf_stride: int | None = None,
    sf_col_tiles: int | None = None,
) -> None:
    """Scatter pre-quantized NVFP4 codes and linear E4M3 block scales into
    expert-grouped TMA rows and 128x4-swizzled scale tiles.

    Supports strided row-major inputs (`stride(1) == 1`) such as zero-copy
    views of the packed NVFP4 all-gather buffer, loading each token once and
    scattering to all valid (`dst_row >= 0`) routes.
    """
    assert x_q.ndim == 2 and x_q.stride(1) == 1, (
        f"x_q must be 2D with contiguous last dim, got shape={tuple(x_q.shape)} "
        f"stride={x_q.stride()}"
    )
    assert x_sf.ndim == 2 and x_sf.stride(1) == 1, (
        f"x_sf must be 2D with contiguous last dim, got shape={tuple(x_sf.shape)} "
        f"stride={x_sf.stride()}"
    )
    assert dst_rows.ndim == 2 and dst_rows.is_contiguous()
    assert sf_dst_rows.shape == dst_rows.shape and sf_dst_rows.is_contiguous()
    assert q_out.ndim == 2 and q_out.is_contiguous()
    assert sf_out.is_contiguous()

    num_tokens, packed_k = int(x_q.shape[0]), int(x_q.shape[1])
    sf_k = int(x_sf.shape[1])
    top_k = int(dst_rows.shape[1])
    assert x_sf.shape[0] == num_tokens and dst_rows.shape[0] == num_tokens
    assert q_out.shape[1] == packed_k
    if num_tokens == 0 or top_k == 0:
        return

    q_stride = int(x_q.stride(0)) if x_q_stride is None else int(x_q_stride)
    sf_stride = int(x_sf.stride(0)) if x_sf_stride is None else int(x_sf_stride)
    col_tiles = (sf_k + 3) // 4 if sf_col_tiles is None else int(sf_col_tiles)

    vec_q = (
        packed_k % 4 == 0
        and q_stride % 4 == 0
        and x_q.data_ptr() % 4 == 0
        and q_out.data_ptr() % 4 == 0
    )
    align16_q = (
        vec_q
        and packed_k % 16 == 0
        and q_stride % 16 == 0
        and x_q.data_ptr() % 16 == 0
        and q_out.data_ptr() % 16 == 0
    )
    vec_sf = (
        sf_k % 4 == 0
        and sf_stride % 4 == 0
        and x_sf.data_ptr() % 4 == 0
        and sf_out.data_ptr() % 4 == 0
    )
    block_k = min(512, max(16, next_power_of_2(packed_k // 4))) if vec_q else 256
    block_sf = min(256, max(16, next_power_of_2(sf_k // 4))) if vec_sf else 256

    _scatter_prequant_nvfp4_kernel[(num_tokens,)](
        x_q,
        x_sf,
        dst_rows,
        sf_dst_rows,
        q_out,
        sf_out,
        num_tokens,
        q_stride,
        sf_stride,
        top_k,
        packed_k,
        sf_k,
        col_tiles,
        BLOCK_K=block_k,
        BLOCK_SF=block_sf,
        VEC_Q=vec_q,
        VEC_SF=vec_sf,
        ALIGN16_Q=align16_q,
        num_warps=4,
    )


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
        else:
            self.num_sms = 1

        vllm_config = get_current_vllm_config_or_none()
        parallel_cfg = getattr(vllm_config, "parallel_config", None)
        self._dbo_configured = bool(
            parallel_cfg is not None
            and (parallel_cfg.enable_dbo or parallel_cfg.ubatch_size > 1)
        )
        kernel_cfg = getattr(vllm_config, "kernel_config", None)
        self._enable_cutedsl_warmup = (
            bool(kernel_cfg.enable_cutedsl_warmup) if kernel_cfg is not None else True
        )
        self._warmup_layer_ref: weakref.ReferenceType[torch.nn.Module] | None = None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self._warmup_layer_ref = weakref.ref(layer)
        register_cutedsl_warmup_provider(self)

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
        if inter <= 0 or inter % 16 != 0:
            return (
                False,
                (
                    f"intermediate_size_per_partition={inter} must be a positive "
                    "multiple of 16"
                ),
            )
        return True, None

    def input_quant_key(self) -> QuantKey | None:
        """`kNvfp4Dynamic`: packed NVFP4 codes `[M, K/2]` uint8 and row-major
        E4M3 block scales `[M, K/16]` quantized with the layer's `a1_gscale`."""
        return kNvfp4Dynamic

    def output_hidden_dim(self, hidden_dim: int) -> int:
        del hidden_dim
        return self.moe_config.hidden_dim

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def supports_accumulate_into_output(self) -> bool:
        return True

    def uses_scatter_input(self, num_tokens: int) -> bool:
        """Whether `apply` scatters pre-quantized inputs (`gather=False`) for
        `num_tokens`, allowing strided zero-copy NVFP4 views."""
        if num_tokens <= 0:
            return True
        topk = int(self.moe_config.experts_per_token)
        e_local = int(self.moe_config.num_local_experts)
        est_local_rows = max(1, (num_tokens * topk + self.ep_size - 1) // self.ep_size)
        return est_local_rows >= _TMA_ROWS_PER_EXPERT_THRESHOLD * e_local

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

        ws2_bytes = _specs_nbytes(
            _ws2_specs(M, topk, inter, local_num_experts, fc1_mod)
        )
        return ws13_shape, ((ws2_bytes + 1) // 2,), (M, hidden_dim)

    def _route_tokens(
        self,
        routed_ids: torch.Tensor,
        routed_weights: torch.Tensor,
        e_local: int,
        ws: dict[str, torch.Tensor],
        swap_tile_m: int | None,
        q0_mod: Any,
    ) -> None:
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
            if swap_tile_m is not None
            else q0_mod.Nvfp4RouteMetaWorkspace(*base_meta)
        )
        q0_mod.nvfp4_route_meta_triton(
            routed_ids,
            routed_weights,
            e_local,
            workspace=route_ws,
            tile_m=swap_tile_m,
        )

    def _scatter_inputs(
        self,
        x_q: torch.Tensor,
        x_sf: torch.Tensor,
        ws: dict[str, torch.Tensor],
        workspace13_raw: torch.Tensor,
        total_pairs: int,
        e_local: int,
        topk: int,
        packed_k: int,
        hidden_dim: int,
        q0_mod: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        padded_rows = q0_mod.compute_padded_offset(total_pairs, e_local, 128)
        s13 = _slice_specs(
            workspace13_raw,
            (
                ("q_out", (total_pairs, packed_k), torch.uint8),
                ("scale_out", (padded_rows, hidden_dim // 16), torch.uint8),
            ),
        )
        del topk
        scatter_prequant_nvfp4(
            x_q,
            x_sf,
            ws["dst_rows"],
            ws["sf_dst_rows"],
            s13["q_out"],
            s13["scale_out"],
            sf_col_tiles=hidden_dim // 64,
        )
        return s13["q_out"], s13["scale_out"]

    def _launch_fc1(
        self,
        fc1_a_q: torch.Tensor,
        fc1_a_sf: torch.Tensor,
        w1: torch.Tensor,
        ws: dict[str, torch.Tensor],
        activation: MoEActivation,
        fc1_tile: tuple[int, int, int],
        gather: bool,
        fc1_swap: bool,
        reserved_sms: int | None,
        fc1_mod: Any,
    ) -> None:
        assert self.w1_scale is not None
        assert self.g1_alphas is not None
        assert self.a1_gscale is not None and self.a2_gscale is not None
        a1_gs, a2_gs = self.a1_gscale.reshape(-1)[:1], self.a2_gscale.reshape(-1)[:1]
        fc1_kwargs: dict[str, Any] = {
            "token_map": ws["token_map"] if gather else None,
            "activation": _fi_activation(fc1_mod, activation),
            "tile": fc1_tile,
            "out_q": ws["q_inter"],
            "out_sf": ws["sf_inter"],
            "worklist": ws["worklist"] if fc1_swap else None,
            "workcount": ws["workcount"] if fc1_swap else None,
        }
        if activation == MoEActivation.SILU and self.gemm1_clamp_limit is not None:
            fc1_kwargs["swiglu_limit"] = self.gemm1_clamp_limit
        elif activation == MoEActivation.SITU:
            if self.situ_beta is not None:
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
            reserved_sms=reserved_sms,
            **fc1_kwargs,
        )

    def _launch_fc2(
        self,
        w2: torch.Tensor,
        ws: dict[str, torch.Tensor],
        m: int,
        fc2_tile: tuple[int, int, int],
        fc2_swap: bool,
        reserved_sms: int | None,
        output: torch.Tensor,
        fc2_mod: Any,
    ) -> None:
        assert self.w2_scale is not None
        assert self.g2_alphas is not None
        assert self.a2_gscale is not None
        a2_gs = self.a2_gscale.reshape(-1)[:1]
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
            reserved_sms=reserved_sms,
            out=output,
            worklist=ws["worklist"] if fc2_swap else None,
            workcount=ws["workcount"] if fc2_swap else None,
        )

    def _cutedsl_warmup_enabled(self) -> bool:
        vllm_config = get_current_vllm_config_or_none()
        kernel_cfg = getattr(vllm_config, "kernel_config", None)
        if kernel_cfg is not None:
            return bool(kernel_cfg.enable_cutedsl_warmup)
        return self._enable_cutedsl_warmup

    def _warmup_reserved_sms_variants(self) -> tuple[int | None, ...]:
        vllm_config = get_current_vllm_config_or_none()
        parallel_cfg = getattr(vllm_config, "parallel_config", None)
        dbo_configured = (
            bool(parallel_cfg.enable_dbo or parallel_cfg.ubatch_size > 1)
            if parallel_cfg is not None
            else self._dbo_configured
        )
        if dbo_configured and self.num_sms > _DBO_COMM_RESERVED_SMS + 16:
            return (None, _DBO_COMM_RESERVED_SMS)
        return (None,)

    def _live_warmup_weights(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, MoEActivation] | None:
        layer = self._warmup_layer_ref() if self._warmup_layer_ref is not None else None
        if layer is None:
            return None
        w1 = getattr(layer, "w13_weight", None)
        w2 = getattr(layer, "w2_weight", None)
        require_cuda = current_platform.is_cuda()
        if not (
            isinstance(w1, torch.Tensor)
            and isinstance(w2, torch.Tensor)
            and (not require_cuda or (w1.is_cuda and w2.is_cuda))
            and not w1.is_meta
            and not w2.is_meta
            and w1.dim() == 3
            and w2.dim() == 3
            and w1.numel() > 0
            and w2.numel() > 0
        ):
            return None
        for tensor in (
            self.w1_scale,
            self.w2_scale,
            self.g1_alphas,
            self.g2_alphas,
            self.a1_gscale,
            self.a2_gscale,
        ):
            if not (
                isinstance(tensor, torch.Tensor)
                and (not require_cuda or tensor.is_cuda)
                and not tensor.is_meta
                and tensor.numel() > 0
            ):
                return None
        activation = getattr(layer, "activation", None) or self.moe_config.activation
        return w1, w2, activation

    def _make_warmup_routed_ws(
        self,
        probe_m: int,
        topk: int,
        inter: int,
        e_local: int,
        device: torch.device,
        swap_tile_m: int | None,
        fc1_mod: Any,
        q0_mod: Any,
    ) -> dict[str, torch.Tensor]:
        specs = _ws2_specs(probe_m, topk, inter, e_local, fc1_mod)
        ws2_raw = torch.zeros(_specs_nbytes(specs), dtype=torch.uint8, device=device)
        ws = _slice_specs(ws2_raw, specs)
        topk_ids = (
            torch.arange(topk, device=device, dtype=torch.int32)
            .unsqueeze(0)
            .expand(probe_m, -1)
            .remainder(e_local)
            .contiguous()
        )
        topk_weights = torch.full(
            (probe_m, topk), 1.0 / topk, dtype=torch.float32, device=device
        )
        self._route_tokens(topk_ids, topk_weights, e_local, ws, swap_tile_m, q0_mod)
        return ws

    def _warmup_fc1(
        self,
        fc1_tile: tuple[int, int, int],
        gather: bool,
        probe_m: int,
        reserved_sms: int | None,
    ) -> None:
        live = self._live_warmup_weights()
        if live is None:
            return
        w1, _, activation = live
        e_local, packed_k = int(w1.shape[0]), int(w1.shape[2])
        hidden_dim = packed_k * 2
        inter = self.adjust_N_for_activation(int(w1.shape[1]), activation)
        topk = int(self.moe_config.experts_per_token)
        device = w1.device
        fc1_mod, _, q0_mod = _sm12x_modules()
        fc1_swap = fc1_mod.is_swapab(fc1_tile)
        ws = self._make_warmup_routed_ws(
            probe_m,
            topk,
            inter,
            e_local,
            device,
            fc1_tile[0] if fc1_swap else None,
            fc1_mod,
            q0_mod,
        )
        x_q = torch.zeros((probe_m, packed_k), dtype=torch.uint8, device=device)
        x_sf = torch.zeros(
            (probe_m, hidden_dim // 16), dtype=torch.uint8, device=device
        )
        if gather:
            fc1_a_q, fc1_a_sf = x_q, x_sf
        else:
            total_pairs = probe_m * topk
            padded_rows = q0_mod.compute_padded_offset(total_pairs, e_local, 128)
            ws13_bytes = _align16(total_pairs * packed_k) + _align16(
                padded_rows * (hidden_dim // 16)
            )
            ws13_raw = torch.zeros(ws13_bytes, dtype=torch.uint8, device=device)
            fc1_a_q, fc1_a_sf = self._scatter_inputs(
                x_q,
                x_sf,
                ws,
                ws13_raw,
                total_pairs,
                e_local,
                topk,
                packed_k,
                hidden_dim,
                q0_mod,
            )
        self._launch_fc1(
            fc1_a_q,
            fc1_a_sf,
            w1,
            ws,
            activation,
            fc1_tile,
            gather,
            fc1_swap,
            reserved_sms,
            fc1_mod,
        )

    def _warmup_fc2(
        self,
        fc2_tile: tuple[int, int, int],
        probe_m: int,
        reserved_sms: int | None,
    ) -> None:
        live = self._live_warmup_weights()
        if live is None:
            return
        _, w2, _ = live
        e_local, hidden_dim, inter = (
            int(w2.shape[0]),
            int(w2.shape[1]),
            int(w2.shape[2]) * 2,
        )
        topk = int(self.moe_config.experts_per_token)
        device = w2.device
        fc1_mod, fc2_mod, q0_mod = _sm12x_modules()
        fc2_swap = fc2_mod.is_swapab(fc2_tile)
        ws = self._make_warmup_routed_ws(
            probe_m, topk, inter, e_local, device, None, fc1_mod, q0_mod
        )
        if fc2_swap:
            q0_mod.build_nvfp4_worklist(
                ws["offsets"],
                ws["worklist"],
                ws["workcount"],
                fc2_tile[0],
                total_rows=probe_m * topk,
            )
        output = torch.zeros((probe_m, hidden_dim), dtype=torch.bfloat16, device=device)
        self._launch_fc2(
            w2, ws, probe_m, fc2_tile, fc2_swap, reserved_sms, output, fc2_mod
        )

    def get_cutedsl_warmup_compile_units(self) -> tuple[CuTeDSLCompileUnit, ...]:
        """Expose deduplicated FC1/FC2 CuTe-DSL warmup units across heuristic bands."""
        if not self._cutedsl_warmup_enabled():
            return ()
        live = self._live_warmup_weights()
        if live is None:
            return ()
        w1, w2, activation = live
        e_local, packed_k = int(w1.shape[0]), int(w1.shape[2])
        hidden_dim = packed_k * 2
        inter = self.adjust_N_for_activation(int(w1.shape[1]), activation)
        topk = int(self.moe_config.experts_per_token)
        token_counts = sm12x_moe_warmup_token_counts(
            local_num_experts=e_local,
            topk=topk,
            ep_size=self.ep_size,
        )
        if not token_counts:
            return ()

        fc1_mod, fc2_mod, _ = _sm12x_modules()
        fc1_regimes: dict[tuple[tuple[int, int, int], bool], int] = {}
        fc2_regimes: dict[tuple[int, int, int], int] = {}
        for m in token_counts:
            fc1_tile, gather, fc2_tile = self._select_tiles(
                m, topk, inter, hidden_dim, e_local, activation
            )
            fc1_regimes.setdefault((fc1_tile, gather), m)
            fc2_regimes.setdefault(fc2_tile, m)

        reserved_variants = self._warmup_reserved_sms_variants()
        units: list[CuTeDSLCompileUnit] = []
        clamp_key = self.gemm1_clamp_limit if activation == MoEActivation.SILU else None
        situ_key = (
            (self.situ_beta, self.situ_linear_beta)
            if activation == MoEActivation.SITU
            else None
        )
        for (fc1_tile, gather), rep_m in fc1_regimes.items():
            fc1_swap = fc1_mod.is_swapab(fc1_tile)
            # Persistent tiles use `grid_x = effective_sms` independent of M,
            # so a tiny probe compiles the exact kernel without large scratch.
            probe_m = rep_m if fc1_swap else _PERSISTENT_WARMUP_TOKENS
            sms_options: tuple[int | None, ...] = (
                (None,) if fc1_swap else reserved_variants
            )
            for reserved_sms in sms_options:
                units.append(
                    CuTeDSLCompileUnit(
                        name="flashinfer_cutedsl_sm12x_moe_fc1",
                        key=(
                            "flashinfer_cutedsl_sm12x_moe_fc1",
                            str(w1.device),
                            fc1_tile,
                            gather,
                            activation,
                            clamp_key,
                            situ_key,
                            reserved_sms,
                            e_local,
                            inter,
                            hidden_dim,
                            topk,
                            probe_m if fc1_swap else 0,
                        ),
                        compile=functools.partial(
                            self._warmup_fc1,
                            fc1_tile,
                            gather,
                            probe_m,
                            reserved_sms,
                        ),
                    )
                )

        for fc2_tile, rep_m in fc2_regimes.items():
            fc2_swap = fc2_mod.is_swapab(fc2_tile)
            probe_m = rep_m if fc2_swap else _PERSISTENT_WARMUP_TOKENS
            sms_options = (None,) if fc2_swap else reserved_variants
            for reserved_sms in sms_options:
                units.append(
                    CuTeDSLCompileUnit(
                        name="flashinfer_cutedsl_sm12x_moe_fc2",
                        key=(
                            "flashinfer_cutedsl_sm12x_moe_fc2",
                            str(w2.device),
                            fc2_tile,
                            reserved_sms,
                            e_local,
                            inter,
                            hidden_dim,
                            topk,
                            probe_m if fc2_swap else 0,
                        ),
                        compile=functools.partial(
                            self._warmup_fc2,
                            fc2_tile,
                            probe_m,
                            reserved_sms,
                        ),
                    )
                )
        return tuple(units)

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
        accumulate_output: bool = False,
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

        self._route_tokens(
            routed_ids,
            routed_weights,
            e_local,
            ws,
            fc1_tile[0] if fc1_swap else None,
            q0_mod,
        )

        x_q = hidden_states
        x_sf = a1q_scale.view(torch.uint8)
        if x_sf.shape != (m, hidden_dim // 16):
            x_sf = x_sf.reshape(m, hidden_dim // 16)
        if gather:
            fc1_a_q = x_q.contiguous()
            fc1_a_sf = x_sf.contiguous()
        else:
            if accumulate_output and mk._tensors_overlap(output, workspace13):
                raise ValueError(
                    "accumulate_output=True requires `output` disjoint from "
                    "`workspace13` when scattering FC1 inputs."
                )
            if x_q.stride(1) != 1:
                x_q = x_q.contiguous()
            if x_sf.stride(1) != 1:
                x_sf = x_sf.contiguous()
            fc1_a_q, fc1_a_sf = self._scatter_inputs(
                x_q,
                x_sf,
                ws,
                workspace13.view(torch.uint8).reshape(-1),
                total_pairs,
                e_local,
                topk,
                packed_k,
                hidden_dim,
                q0_mod,
            )

        dbo_reserved_sms = (
            _DBO_COMM_RESERVED_SMS
            if dbo_enabled() and self.num_sms > _DBO_COMM_RESERVED_SMS + 16
            else None
        )

        self._launch_fc1(
            fc1_a_q,
            fc1_a_sf,
            w1,
            ws,
            activation,
            fc1_tile,
            gather,
            fc1_swap,
            dbo_reserved_sms,
            fc1_mod,
        )

        # Stage 2 writes `output` (which may alias `workspace13` when
        # `accumulate_output=False`) while reading only disjoint `workspace2`
        # tensors. When `accumulate_output=True`, `output` already holds the
        # base values (e.g. shared experts) and `Fc2Finalize` atomically adds
        # into it via `red.global.add.noftz.v4.bf16x2`.
        if not accumulate_output:
            output.zero_()
        if fc2_swap and not (fc1_swap and fc2_tile[0] == fc1_tile[0]):
            q0_mod.build_nvfp4_worklist(
                ws["offsets"],
                ws["worklist"],
                ws["workcount"],
                fc2_tile[0],
                total_rows=total_pairs,
            )

        self._launch_fc2(
            w2, ws, m, fc2_tile, fc2_swap, dbo_reserved_sms, output, fc2_mod
        )
