# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

import vllm.envs as envs
from vllm.config import CacheConfig
from vllm.forward_context import in_cudagraph_capture_or_warmup
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.attention import MLAAttention
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.models.common.ops import (
    fused_q_kv_rmsnorm,
    fused_q_kv_rmsnorm_fp8_quant,
)
from vllm.models.common.ops.fp8_token_quant import (
    can_pdl_fp8_token_quant,
    per_token_fp8_quant_pdl,
)
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.model_executor.layers.attention.mla_projection import (
        MLAProjectionFactory,
    )
    from vllm.v1.attention.backends.mla.index_group import (
        SparseMLAIndexGroupBuilder,
    )


@dataclass(slots=True)
class MLAModules:
    """Modules used in MLA."""

    kv_a_layernorm: torch.nn.Module
    kv_b_proj: torch.nn.Module
    rotary_emb: torch.nn.Module | None
    o_proj: torch.nn.Module
    fused_qkv_a_proj: torch.nn.Module | None
    kv_a_proj_with_mqa: torch.nn.Module | None
    q_a_layernorm: torch.nn.Module | None
    q_b_proj: torch.nn.Module | None
    q_proj: torch.nn.Module | None
    indexer: torch.nn.Module | None
    is_sparse: bool
    topk_indices_buffer: torch.Tensor | None
    indexer_rotary_emb: torch.nn.Module | None = None
    g_proj: torch.nn.Module | None = None
    index_group_builder: "SparseMLAIndexGroupBuilder | None" = None


def _mla_linear_supports_cublas_mxfp8(
    linear: torch.nn.Module | None,
    *,
    prefer_cublas_mxfp8: bool = False,
) -> bool:
    if (
        linear is None
        or getattr(linear, "bias", None) is not None
        or getattr(linear, "reduce_results", False)
        or getattr(linear, "gather_output", False)
        or getattr(linear, "requires_unquantized_input", False)
    ):
        return False
    if getattr(linear, "b12x_mxfp8_packed_weight", None) is not None:
        return True
    if prefer_cublas_mxfp8 and getattr(
        envs, "VLLM_SM120_DEFER_COMBINE_CUBLAS_MXFP8", False
    ):
        from vllm.model_executor.layers.fusion.mxfp8_swizzled import (
            supports_cublas_mxfp8_cutlass_linear,
        )

        return supports_cublas_mxfp8_cutlass_linear(linear)
    return False


def _mla_linear_direct_out(
    linear: torch.nn.Module,
    x: torch.Tensor | QuantizedActivation,
    out: torch.Tensor,
    *,
    prefer_cublas_mxfp8: bool = False,
) -> None:
    """Write ``linear(x)`` into contiguous ``out``, preferring non-persistent
    cuBLASLt MXFP8 (safe concurrently with 32-SM GreenCtx RDMA combine) or
    zero-copy FlashInfer CUTLASS MXFP8 ``out=`` when opted in."""
    if prefer_cublas_mxfp8 and getattr(
        envs, "VLLM_SM120_DEFER_COMBINE_CUBLAS_MXFP8", False
    ):
        from vllm.model_executor.layers.fusion.mxfp8_swizzled import (
            apply_cublas_mxfp8_overlap_out,
        )

        if apply_cublas_mxfp8_overlap_out(linear, x, out):
            return
    if _mla_linear_supports_cublas_mxfp8(linear):
        from vllm.model_executor.kernels.linear.mxfp8.b12x import (
            apply_cublas_mxfp8_packed_linear_out,
        )

        if apply_cublas_mxfp8_packed_linear_out(linear, x, out):
            return
    if getattr(envs, "VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE", False):
        from vllm.model_executor.layers.fusion.mxfp8_swizzled import (
            run_flashinfer_cutlass_mxfp8_out,
        )

        if run_flashinfer_cutlass_mxfp8_out(linear, x, out):
            return
    out.copy_(linear(x)[0])


# --8<-- [start:multi_head_latent_attention]
@PluggableLayer.register("multi_head_latent_attention")
class MultiHeadLatentAttentionWrapper(PluggableLayer):
    """Pluggable MLA layer which allows OOT backends to add
    custom implementations of the outer MLA layer (including rope & o_proj).
    Note that currently oot platforms can still use CustomOp.register_oot to
    replace MLA layer entirely, although we use PluggableLayer to register
    this layer now.

    This class takes positions and hidden_states as input.
    The input tensors can either contain prefill tokens or decode tokens.
    The class does the following:

    1. MLA Preprocess.
    2. Perform multi-head attention to prefill tokens and
       multi-query attention to decode tokens separately.
    3. Return the output tensor.
    """

    # --8<-- [end:multi_head_latent_attention]

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        scale: float,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        q_lora_rank: int | None,
        kv_lora_rank: int,
        mla_modules: MLAModules,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        skip_topk: bool = False,
        non_causal_multi_token_decode: bool = False,
        allow_short_prefill_indexer_scoring_skip: bool = False,
        fuse_qkv_rmsnorm: bool = False,
        shardq_eligible: bool = False,
        *,
        projection_factory: "MLAProjectionFactory | None" = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.num_heads = num_heads
        self.fused_qkv_a_proj = mla_modules.fused_qkv_a_proj
        self.kv_a_proj_with_mqa = mla_modules.kv_a_proj_with_mqa
        self.q_a_layernorm = mla_modules.q_a_layernorm
        self.q_b_proj = mla_modules.q_b_proj
        self.q_proj = mla_modules.q_proj
        self.kv_a_layernorm = mla_modules.kv_a_layernorm
        self.kv_b_proj = mla_modules.kv_b_proj
        self.rotary_emb = mla_modules.rotary_emb
        self.o_proj = mla_modules.o_proj
        self.indexer = mla_modules.indexer
        self.indexer_rope_emb = mla_modules.indexer_rotary_emb
        self.is_sparse = mla_modules.is_sparse
        self.g_proj = mla_modules.g_proj

        # Whether to skip top-k token selection computation in this layer.
        # When True, the indexer will not be called, and the layer will reuse
        # the topk_tokens buffer written by a previous layer in the same pass.
        # Refer: https://arxiv.org/abs/2603.12201 for more details.
        self.skip_topk = skip_topk
        # When True, fuse the q_a and kv_a RMSNorms into a single kernel launch
        # (MLA layers with q-LoRA). Opt-in; default False preserves other models.
        self.fuse_qkv_rmsnorm = fuse_qkv_rmsnorm
        # qrep is active when the query projection is a DCP-group-sharded layer
        # that materializes the full group head set locally.
        q_proj_layer = self.q_b_proj if self.q_lora_rank is not None else self.q_proj
        self.dcp_q_replicate = getattr(q_proj_layer, "qrep_active", False)
        if self.indexer is not None:
            assert hasattr(self.indexer, "topk_tokens")
            self.topk_tokens = self.indexer.topk_tokens
            self.topk_indices_buffer = mla_modules.topk_indices_buffer

        self.mla_attn = MLAAttention(
            num_heads=self.num_heads,
            scale=scale,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            v_head_dim=self.v_head_dim,
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            kv_b_proj=self.kv_b_proj,
            dcp_q_replicate=self.dcp_q_replicate,
            use_sparse=self.is_sparse,
            indexer=self.indexer,
            topk_indices_buffer=mla_modules.topk_indices_buffer,
            index_group_builder=mla_modules.index_group_builder,
            non_causal_multi_token_decode=non_causal_multi_token_decode,
            shardq_eligible=shardq_eligible,
            projection_factory=projection_factory,
        )
        indexer_op = getattr(self.indexer, "indexer_op", None)
        if indexer_op is not None and hasattr(
            indexer_op, "dense_mha_metadata_layer_name"
        ):
            enable_short_prefill_scoring_skip = (
                allow_short_prefill_indexer_scoring_skip
                and not self.skip_topk
                and not getattr(indexer_op, "use_pcp", False)
                and current_platform.is_cuda()
            )
            # The indexer and main MLA use independent decode thresholds and
            # may classify the same short extend differently. Bind the main
            # MLA layer name so the eager indexer op can check whether the
            # batch's top-k indices will be consumed.
            # PCP is excluded because indexer cache/scoring ownership differs
            # across ranks and the no-consumer invariant has not been
            # established there.
            indexer_op.dense_mha_metadata_layer_name = (
                self.mla_attn.layer_name if enable_short_prefill_scoring_skip else ""
            )
        self.prefix = prefix
        self._can_fuse_gate_o_proj_mxfp8 = False
        self._can_share_qkv_g_mxfp8_input = False
        self._can_fuse_wkv_index_mxfp8_input = False
        self._can_fuse_qkv_a_mxfp8_input = False

    def process_weights_after_loading(self) -> None:
        self._can_fuse_gate_o_proj_mxfp8 = False
        self._can_share_qkv_g_mxfp8_input = False
        self._can_fuse_wkv_index_mxfp8_input = False
        self._can_fuse_qkv_a_mxfp8_input = False
        decode_attn_res_fuse = bool(
            getattr(envs, "VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE", False)
            or getattr(envs, "VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE", False)
        )
        sp_ag_mxfp8 = getattr(envs, "VLLM_KIMI_K3_SM120_SP_AG_MXFP8", False)
        if (
            not (
                envs.VLLM_PREFILL_QUANT_FUSION
                or decode_attn_res_fuse
                or sp_ag_mxfp8
            )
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

        def _swizzled_mxfp8_unpadded_in_features(
            linear: torch.nn.Module | None,
        ) -> int | None:
            return swizzled_mxfp8_in_features(
                linear,
                allow_flashinfer_cutlass=allow_flashinfer_cutlass,
            )

        if (
            self.g_proj is not None
            and getattr(self.o_proj, "input_is_parallel", True)
            and _swizzled_mxfp8_unpadded_in_features(self.o_proj) is not None
        ):
            self.o_proj.prequantized_input = True
            self._can_fuse_gate_o_proj_mxfp8 = True

        if self.q_lora_rank is not None:
            qkv_in = _swizzled_mxfp8_unpadded_in_features(self.fused_qkv_a_proj)
            if qkv_in is not None:
                if decode_attn_res_fuse or sp_ag_mxfp8:
                    assert self.fused_qkv_a_proj is not None
                    self.fused_qkv_a_proj.prequantized_input = True
                    self._can_fuse_qkv_a_mxfp8_input = True
                if (
                    self.g_proj is not None
                    and _swizzled_mxfp8_unpadded_in_features(self.g_proj) == qkv_in
                ):
                    assert self.fused_qkv_a_proj is not None
                    self.fused_qkv_a_proj.prequantized_input = True
                    self.g_proj.prequantized_input = True
                    self._can_share_qkv_g_mxfp8_input = True
                if (
                    self.is_sparse
                    and not self.skip_topk
                    and self.indexer is not None
                    and getattr(self.indexer, "supports_precomputed_wkv", False)
                ):
                    wkv_linear = getattr(self.indexer, "wkv_index", None)
                    wkv_weight = getattr(wkv_linear, "weight", None)
                    if (
                        isinstance(wkv_weight, torch.Tensor)
                        and wkv_weight.is_cuda
                        and wkv_weight.dtype == torch.bfloat16
                        and wkv_weight.ndim == 2
                        and int(wkv_weight.shape[1]) == qkv_in
                    ):
                        assert self.fused_qkv_a_proj is not None
                        self.fused_qkv_a_proj.prequantized_input = True
                        self._can_fuse_wkv_index_mxfp8_input = True

    def can_consume_prequantized_mxfp8(self, hidden_states: torch.Tensor) -> bool:
        """Whether `_pre_attn_norm` may fuse swizzled MXFP8 quantization into
        AttnRes and hand the resulting `QuantizedActivation` straight into
        `fused_qkv_a_proj` (and shared `g_proj`) on SM120 decode (CUDA-Graph safe)."""
        can_qkv = getattr(self, "_can_fuse_qkv_a_mxfp8_input", False)
        can_share_g = getattr(self, "_can_share_qkv_g_mxfp8_input", False)
        if not (
            (
                envs.VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE
                or getattr(envs, "VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE", False)
            )
            and self.q_lora_rank is not None
            and self.fused_qkv_a_proj is not None
            and (can_qkv or can_share_g)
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
        from vllm.model_executor.kernels.linear.decode_gemv import (
            linear_uses_decode_gemv,
        )

        num_tokens = hidden_states.shape[0]
        qkv_wants_mxfp8 = (can_qkv or can_share_g) and not linear_uses_decode_gemv(
            self.fused_qkv_a_proj, num_tokens
        )
        g_wants_mxfp8 = (
            can_share_g
            and self.g_proj is not None
            and not linear_uses_decode_gemv(self.g_proj, num_tokens)
        )
        return qkv_wants_mxfp8 or g_wants_mxfp8

    def sp_ag_mxfp8_extra_wkv_cols(
        self,
        shard_hidden: torch.Tensor,
        full_num_tokens: int,
    ) -> int | None:
        """Whether this MLA wrapper can run completely without BF16
        `hidden_states` after SP all-gather, consuming `prequantized_mxfp8`
        for `fused_qkv_a_proj` (+ `g_proj`) and optional exact-BF16
        `precomputed_wkv` packed into the same SP all-gather payload.

        Returns:
          - `None`: not eligible (fall back to BF16 `sp_all_gather`).
          - `0`: eligible with zero BF16 tail (non-sparse or `skip_topk`).
          - `wkv_dim > 0`: eligible sparse DSA layer needing local BF16
            `wkv_index` packed as `wkv_dim` BF16 cols (`wkv_dim % 8 == 0`).

        """
        can_qkv = getattr(self, "_can_fuse_qkv_a_mxfp8_input", False)
        can_share_g = getattr(self, "_can_share_qkv_g_mxfp8_input", False)
        if not (
            envs.VLLM_KIMI_K3_SM120_SP_AG_MXFP8
            and self.q_lora_rank is not None
            and self.fused_qkv_a_proj is not None
            and (can_qkv or can_share_g)
            and (self.g_proj is None or can_share_g)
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
            return None
        from vllm.model_executor.kernels.linear.decode_gemv import (
            linear_uses_decode_gemv,
        )

        if linear_uses_decode_gemv(self.fused_qkv_a_proj, full_num_tokens):
            return None
        if self.g_proj is not None and linear_uses_decode_gemv(
            self.g_proj, full_num_tokens
        ):
            return None

        if self.indexer is not None and self.is_sparse and not self.skip_topk:
            if not getattr(self.indexer, "supports_precomputed_wkv", False):
                return None
            wkv_linear = getattr(self.indexer, "wkv_index", None)
            wkv_weight = getattr(wkv_linear, "weight", None)
            if not (
                isinstance(wkv_weight, torch.Tensor)
                and wkv_weight.is_cuda
                and wkv_weight.dtype == torch.bfloat16
                and wkv_weight.ndim == 2
                and int(wkv_weight.shape[1]) == 7168
            ):
                return None
            wkv_dim = int(wkv_weight.shape[0])
            if wkv_dim <= 0 or wkv_dim % 8 != 0:
                return None
            return wkv_dim
        return 0

    def _uses_fused_q_fp8_quant(self) -> bool:
        if not self.fuse_qkv_rmsnorm or self.q_lora_rank is None:
            return False
        assert self.q_b_proj is not None
        use_indexer = bool(self.indexer and self.is_sparse and not self.skip_topk)
        indexer_wq_b = getattr(self.indexer, "wq_b", None) if use_indexer else None
        return can_pdl_fp8_token_quant(self.q_b_proj, self.q_lora_rank) and (
            not use_indexer
            or (
                getattr(self.indexer, "accepts_quantized_qr", False)
                and indexer_wq_b is not None
                and can_pdl_fp8_token_quant(indexer_wq_b, self.q_lora_rank)
            )
        )

    def can_precompute_q_prep_slice(self) -> bool:
        """Whether ``q_a_layernorm``/``kv_a_layernorm`` + ``q_b_proj`` (and
        optional ``indexer.wq_index``) can execute on a contiguous row slice
        ahead of full-sequence attention (used by DEFER_LAST_COMBINE>=3)."""
        return (
            self.q_lora_rank is not None
            and self.q_b_proj is not None
            and self.q_a_layernorm is not None
            and self.kv_a_layernorm is not None
            and not self._uses_fused_q_fp8_quant()
            and not in_cudagraph_capture_or_warmup()
            and not torch.compiler.is_compiling()
            and not envs.VLLM_BATCH_INVARIANT
        )

    def project_q_prep_slice(
        self,
        qkv_lora_slice: torch.Tensor,
        *,
        q_out_slice: torch.Tensor,
        kv_c_normed_slice: torch.Tensor,
        q_c_out_slice: torch.Tensor | None = None,
        index_q_out_slice: torch.Tensor | None = None,
        index_rel_range: tuple[int, int] | None = None,
        prefer_cublas_mxfp8: bool = False,
        deferred_q_b: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> None:
        """Run ``q_a/kv_a`` RMSNorm, ``q_b_proj``, and optional
        ``indexer.wq_index`` on a contiguous token slice into pre-allocated
        output buffers (zero extra ``torch.cat``)."""
        assert self.q_lora_rank is not None
        assert self.q_b_proj is not None
        assert self.q_a_layernorm is not None
        assert self.kv_a_layernorm is not None
        q_c_raw, kv_lora = qkv_lora_slice.split(
            [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
            dim=-1,
        )
        kv_c_raw = kv_lora[:, : self.kv_lora_rank]
        if self.fuse_qkv_rmsnorm:
            qr_s, _ = fused_q_kv_rmsnorm(
                q_c_raw,
                kv_c_raw,
                self.q_a_layernorm.weight.data,
                self.kv_a_layernorm.weight.data,
                self.q_a_layernorm.variance_epsilon,
                qr_out=q_c_out_slice,
                kv_out=kv_c_normed_slice,
            )
        else:
            qr_s = self.q_a_layernorm(q_c_raw)
            if q_c_out_slice is not None:
                q_c_out_slice.copy_(qr_s)
            kv_c_normed_slice.copy_(self.kv_a_layernorm(kv_c_raw))

        wq_index = (
            getattr(self.indexer, "wq_index", None)
            if index_q_out_slice is not None and index_rel_range is not None
            else None
        )
        num_rows = int(qr_s.shape[0])
        # Share one swizzled MXFP8 quantization across q_b_proj and wq_index
        # when both project the exact same slice via cuBLASLt MXFP8.
        if (
            deferred_q_b is None
            and wq_index is not None
            and index_rel_range == (0, num_rows)
            and _mla_linear_supports_cublas_mxfp8(
                self.q_b_proj, prefer_cublas_mxfp8=prefer_cublas_mxfp8
            )
            and _mla_linear_supports_cublas_mxfp8(
                wq_index, prefer_cublas_mxfp8=prefer_cublas_mxfp8
            )
            and envs.VLLM_PREFILL_QUANT_FUSION
            and qr_s.is_cuda
            and qr_s.dtype == torch.bfloat16
            and qr_s.is_contiguous()
            and num_rows >= 16
            and (int(qr_s.shape[1]) % 128) == 0
            and not in_cudagraph_capture_or_warmup()
            and not torch.compiler.is_compiling()
            and not envs.VLLM_BATCH_INVARIANT
        ):
            from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
                quantize_mxfp8_rows_swizzled_activation,
            )

            qr_q = quantize_mxfp8_rows_swizzled_activation(qr_s)
            if prefer_cublas_mxfp8 and getattr(
                envs, "VLLM_SM120_DEFER_COMBINE_CUBLAS_MXFP8", False
            ):
                from vllm.model_executor.layers.fusion.mxfp8_swizzled import (
                    apply_cublas_mxfp8_overlap_out,
                )

                if not apply_cublas_mxfp8_overlap_out(
                    self.q_b_proj, qr_q, q_out_slice
                ):
                    _mla_linear_direct_out(
                        self.q_b_proj,
                        qr_s,
                        q_out_slice,
                        prefer_cublas_mxfp8=prefer_cublas_mxfp8,
                    )
                assert index_q_out_slice is not None
                if not apply_cublas_mxfp8_overlap_out(
                    wq_index, qr_q, index_q_out_slice
                ):
                    _mla_linear_direct_out(
                        wq_index,
                        qr_s,
                        index_q_out_slice,
                        prefer_cublas_mxfp8=prefer_cublas_mxfp8,
                    )
                return

            from vllm.model_executor.kernels.linear.mxfp8.b12x import (
                apply_cublas_mxfp8_packed_linear_out,
            )

            if not apply_cublas_mxfp8_packed_linear_out(
                self.q_b_proj, qr_q, q_out_slice
            ):
                _mla_linear_direct_out(self.q_b_proj, qr_s, q_out_slice)
            assert index_q_out_slice is not None
            if not apply_cublas_mxfp8_packed_linear_out(
                wq_index, qr_q, index_q_out_slice
            ):
                _mla_linear_direct_out(wq_index, qr_s, index_q_out_slice)
            return

        if deferred_q_b is not None:
            deferred_q_b.append((qr_s, q_out_slice))
        else:
            _mla_linear_direct_out(
                self.q_b_proj,
                qr_s,
                q_out_slice,
                prefer_cublas_mxfp8=prefer_cublas_mxfp8,
            )
        if wq_index is not None:
            assert index_q_out_slice is not None and index_rel_range is not None
            rel0, rel1 = index_rel_range
            qr_idx = qr_s[rel0:rel1]
            _mla_linear_direct_out(
                wq_index,
                qr_idx,
                index_q_out_slice,
                prefer_cublas_mxfp8=prefer_cublas_mxfp8,
            )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        llama_4_scaling: torch.Tensor | None = None,
        skip_o_proj: bool = False,
        *,
        precomputed_qkv_lora: torch.Tensor | None = None,
        precomputed_gate: torch.Tensor | None = None,
        precomputed_wkv: torch.Tensor | None = None,
        prequantized_mxfp8: QuantizedActivation | None = None,
        return_gate_with_skip_o_proj: bool = False,
        precomputed_q: torch.Tensor | None = None,
        precomputed_kv_c_normed: torch.Tensor | None = None,
        precomputed_index_q: torch.Tensor | None = None,
        precomputed_index_q_span: tuple[int, int] | None = None,
        precomputed_q_c: torch.Tensor | None = None,
        precomputed_row_range: tuple[int, int] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        q_c = None
        kv_lora = None
        pending_mla_kv = None
        deferred_q_b: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        deferred_q_input: torch.Tensor | QuantizedActivation | None = None
        can_overlap_mla_kv = (
            envs.VLLM_SM120_DSA_OVERLAP_MLA_KV_GATHER
            and self.is_sparse
            and not self.skip_topk
            and self.indexer is not None
            and self.rotary_emb is None
            and not self.dcp_q_replicate
            and hidden_states.shape[0] > 0
            and not in_cudagraph_capture_or_warmup()
            and not torch.compiler.is_compiling()
            and hasattr(self.mla_attn.impl, "prepare_overlapped_dcp_kv_gather")
        )

        if precomputed_row_range is not None:
            assert self.q_lora_rank is not None
            assert self.q_b_proj is not None
            assert precomputed_qkv_lora is not None
            assert precomputed_q is not None
            assert precomputed_kv_c_normed is not None
            r_start, r_end = precomputed_row_range
            num_tokens = int(precomputed_qkv_lora.shape[0])
            k_pe = precomputed_qkv_lora[
                :, self.q_lora_rank + self.kv_lora_rank :
            ].unsqueeze(1)
            impl: Any = self.mla_attn.impl
            if can_overlap_mla_kv and impl.can_overlap_dcp_kv_gather(self.mla_attn):
                deferred_q_b = []
            for s, e in ((0, r_start), (r_end, num_tokens)):
                if e <= s:
                    continue
                idx_dst: torch.Tensor | None = None
                idx_rel: tuple[int, int] | None = None
                if (
                    precomputed_index_q is not None
                    and precomputed_index_q_span is not None
                ):
                    idx0, idx1 = precomputed_index_q_span
                    is0, ie0 = max(s, idx0), min(e, idx1)
                    if ie0 > is0:
                        idx_dst = precomputed_index_q[is0 - idx0 : ie0 - idx0]
                        idx_rel = (is0 - s, ie0 - s)
                self.project_q_prep_slice(
                    precomputed_qkv_lora[s:e],
                    q_out_slice=precomputed_q[s:e],
                    kv_c_normed_slice=precomputed_kv_c_normed[s:e],
                    q_c_out_slice=(
                        None if precomputed_q_c is None else precomputed_q_c[s:e]
                    ),
                    index_q_out_slice=idx_dst,
                    index_rel_range=idx_rel,
                    deferred_q_b=deferred_q_b,
                )
            q_proj_layer = self.q_b_proj
            q = precomputed_q
            kv_c_normed = precomputed_kv_c_normed
            q_c = precomputed_q_c
            if deferred_q_b is not None:
                pending_mla_kv = impl.prepare_overlapped_dcp_kv_gather(
                    self.mla_attn, kv_c_normed, k_pe
                )
        else:
            if self.q_lora_rank is not None:
                assert self.fused_qkv_a_proj is not None, (
                    "fused_qkv_a_proj is required when q_lora_rank is not None"
                )
                assert self.q_a_layernorm is not None, (
                    "q_a_layernorm is required when q_lora_rank is not None"
                )
                assert self.q_b_proj is not None, (
                    "q_b_proj is required when q_lora_rank is not None"
                )

                if precomputed_qkv_lora is not None:
                    qkv_lora = precomputed_qkv_lora
                elif prequantized_mxfp8 is not None:
                    from vllm.model_executor.kernels.linear.decode_gemv import (
                        linear_uses_decode_gemv,
                    )

                    num_tokens = hidden_states.shape[0]
                    qkv_in: torch.Tensor | QuantizedActivation = (
                        hidden_states
                        if linear_uses_decode_gemv(self.fused_qkv_a_proj, num_tokens)
                        else prequantized_mxfp8
                    )
                    qkv_lora = self.fused_qkv_a_proj(qkv_in)[0]
                    if (
                        precomputed_gate is None
                        and self._can_share_qkv_g_mxfp8_input
                        and self.g_proj is not None
                        and not linear_uses_decode_gemv(self.g_proj, num_tokens)
                    ):
                        precomputed_gate = self.g_proj(prequantized_mxfp8)[0]
                else:
                    use_shared_input_mxfp8 = (
                        (
                            self._can_share_qkv_g_mxfp8_input
                            or self._can_fuse_wkv_index_mxfp8_input
                        )
                        and envs.VLLM_PREFILL_QUANT_FUSION
                        and hidden_states.is_cuda
                        and hidden_states.dtype == torch.bfloat16
                        and hidden_states.ndim == 2
                        and hidden_states.stride(1) == 1
                        and hidden_states.shape[1] % 128 == 0
                        and not torch.compiler.is_compiling()
                        and not envs.VLLM_BATCH_INVARIANT
                    )
                    if use_shared_input_mxfp8:
                        from vllm.model_executor.kernels.linear.decode_gemv import (
                            SM12X_DECODE_GEMV,
                        )
                        from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (  # noqa: E501
                            quantize_mxfp8_rows_swizzled_activation,
                            quantize_mxfp8_rows_swizzled_with_linear,
                        )

                        # Eager steps only: a CUDA graph keeps the BF16 inputs in
                        # its capture and in the warmup before it, which prepares
                        # the b12x plans the capture launches.
                        if (
                            hidden_states.shape[0] > SM12X_DECODE_GEMV.max_rows
                            and not in_cudagraph_capture_or_warmup()
                        ):
                            if (
                                self._can_fuse_wkv_index_mxfp8_input
                                and self.indexer is not None
                                and self.is_sparse
                                and not self.skip_topk
                            ):
                                qkv_in, precomputed_wkv = (
                                    quantize_mxfp8_rows_swizzled_with_linear(
                                        hidden_states,
                                        self.indexer.wkv_index.weight,
                                    )
                                )
                            else:
                                qkv_in = quantize_mxfp8_rows_swizzled_activation(
                                    hidden_states
                                )
                            qkv_lora = self.fused_qkv_a_proj(qkv_in)[0]
                            if (
                                self._can_share_qkv_g_mxfp8_input
                                and self.g_proj is not None
                            ):
                                precomputed_gate = self.g_proj(qkv_in)[0]
                            del qkv_in
                        else:
                            qkv_lora = self.fused_qkv_a_proj(hidden_states)[0]
                    else:
                        qkv_in = (
                            per_token_fp8_quant_pdl(hidden_states)
                            if hidden_states.ndim == 2
                            and hidden_states.stride(1) == 1
                            and can_pdl_fp8_token_quant(
                                self.fused_qkv_a_proj, hidden_states.shape[1]
                            )
                            else hidden_states
                        )
                        qkv_lora = self.fused_qkv_a_proj(qkv_in)[0]
                q_c, kv_lora = qkv_lora.split(
                    [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                    dim=-1,
                )
                q_proj_layer = self.q_b_proj
                if not self.fuse_qkv_rmsnorm:
                    q_c = self.q_a_layernorm(q_c)
                q_proj_input = q_c
            else:
                assert self.kv_a_proj_with_mqa is not None, (
                    "kv_a_proj_with_mqa is required when q_lora_rank is None"
                )
                assert self.q_proj is not None, (
                    "q_proj is required when q_lora_rank is None"
                )
                kv_lora = self.kv_a_proj_with_mqa(hidden_states)[0]
                q_proj_layer = self.q_proj
                q_proj_input = hidden_states

            kv_c, k_pe = kv_lora.split(
                [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
            )
            if self.fuse_qkv_rmsnorm and q_c is not None:
                # Fuse q_a + kv_a RMSNorm into one kernel launch (q_c is still the
                # pre-norm projection output here). When q_b_proj (and sparse
                # indexer.wq_b, if active) accept dynamic per-token FP8 inputs,
                # emit q_c quantized once and share it across both projections.
                assert self.q_a_layernorm is not None
                fuse_q_fp8 = self._uses_fused_q_fp8_quant()
                if fuse_q_fp8:
                    q_proj_input, kv_c_normed = fused_q_kv_rmsnorm_fp8_quant(
                        q_c,
                        kv_c,
                        self.q_a_layernorm.weight.data,
                        self.kv_a_layernorm.weight.data,
                        self.q_a_layernorm.variance_epsilon,
                    )
                else:
                    q_proj_input, kv_c_normed = fused_q_kv_rmsnorm(
                        q_c,
                        kv_c,
                        self.q_a_layernorm.weight.data,
                        self.kv_a_layernorm.weight.data,
                        self.q_a_layernorm.variance_epsilon,
                    )
                q_c = q_proj_input
            else:
                kv_c_normed = self.kv_a_layernorm(kv_c)
            # Add head dim of 1 to k_pe
            k_pe = k_pe.unsqueeze(1)

            if can_overlap_mla_kv:
                impl_obj: Any = self.mla_attn.impl
                pending_mla_kv = impl_obj.prepare_overlapped_dcp_kv_gather(
                    self.mla_attn, kv_c_normed, k_pe
                )
            if pending_mla_kv is not None:
                deferred_q_input = q_proj_input
                q = None
            else:
                q = q_proj_layer(q_proj_input)[0]
        heads = self.num_heads
        if self.dcp_q_replicate:
            heads *= q_proj_layer.group_size
        if q is not None:
            q = q.view(-1, heads, self.qk_head_dim)
            if self.rotary_emb is not None:
                q[..., self.qk_nope_head_dim :], k_pe = self.rotary_emb(
                    positions, q[..., self.qk_nope_head_dim :], k_pe
                )

        try:
            if self.indexer and self.is_sparse and not self.skip_topk:
                indexer_kwargs: dict[str, torch.Tensor] = {}
                if precomputed_wkv is not None:
                    indexer_kwargs["precomputed_wkv"] = precomputed_wkv
                if precomputed_index_q is not None:
                    indexer_kwargs["precomputed_index_q"] = precomputed_index_q
                if pending_mla_kv is not None:
                    from vllm.v1.attention.backends.mla import (
                        flashinfer_mla_sparse_sm120 as _fi_sm120,
                    )

                    scope = _fi_sm120.sm120_mla_kv_gather_scope(pending_mla_kv)
                else:
                    scope = nullcontext()
                with scope:
                    self.indexer(
                        hidden_states,
                        q_c,
                        positions,
                        self.indexer_rope_emb,
                        **indexer_kwargs,
                    )
            if self.is_sparse:
                mla_impl: Any = self.mla_attn.impl
                mla_impl.record_logical_topk_ready()

            if pending_mla_kv is not None and not pending_mla_kv.started:
                pending_mla_kv.start()
            if deferred_q_b is not None:
                assert self.q_b_proj is not None
                for qr_s, q_out_slice in deferred_q_b:
                    _mla_linear_direct_out(self.q_b_proj, qr_s, q_out_slice)
            elif deferred_q_input is not None:
                q = q_proj_layer(deferred_q_input)[0].view(-1, heads, self.qk_head_dim)
            assert q is not None

            if llama_4_scaling is not None:
                q *= llama_4_scaling

            q_dcp_replicated = None
            if self.dcp_q_replicate:
                q_dcp_replicated, q = q, q_proj_layer._local_view(q)

            attn_out = self.mla_attn(
                q,
                kv_c_normed,
                k_pe,
                output_shape=(hidden_states.shape[0], self.num_heads * self.v_head_dim),
                q_dcp_replicated=q_dcp_replicated,
                skip_kv_cache_update=pending_mla_kv is not None,
            )
        finally:
            if pending_mla_kv is not None:
                pending_mla_kv.cleanup()

        if self.g_proj is not None:
            gate = (
                precomputed_gate
                if precomputed_gate is not None
                else self.g_proj(hidden_states)[0]
            )
            if skip_o_proj and return_gate_with_skip_o_proj:
                return attn_out, gate
            if (
                not skip_o_proj
                and self._can_fuse_gate_o_proj_mxfp8
                and envs.VLLM_PREFILL_QUANT_FUSION
                and attn_out.is_cuda
                and gate.is_cuda
                and attn_out.dtype == torch.bfloat16
                and gate.dtype == torch.bfloat16
                and attn_out.ndim == 2
                and gate.shape == attn_out.shape
                and attn_out.stride(1) == 1
                and gate.stride(1) == 1
                and attn_out.shape[1] % 128 == 0
                and not torch.compiler.is_compiling()
                and not envs.VLLM_BATCH_INVARIANT
            ):
                from vllm.model_executor.kernels.linear.decode_gemv import (
                    SM12X_DECODE_GEMV,
                )
                from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (  # noqa: E501
                    gate_sigmoid_mul_mxfp8_swizzled,
                    is_gate_sigmoid_mul_mxfp8_swizzled_warmed,
                )

                if attn_out.shape[0] > SM12X_DECODE_GEMV.max_rows and (
                    not torch.cuda.is_current_stream_capturing()
                    or is_gate_sigmoid_mul_mxfp8_swizzled_warmed(
                        attn_out.device, attn_out.shape[1]
                    )
                ):
                    return self.o_proj(gate_sigmoid_mul_mxfp8_swizzled(attn_out, gate))[
                        0
                    ]
            attn_out = attn_out * gate.sigmoid()

        if skip_o_proj:
            if return_gate_with_skip_o_proj:
                return attn_out, None
            return attn_out
        o_in = (
            per_token_fp8_quant_pdl(attn_out)
            if attn_out.ndim == 2
            and attn_out.stride(1) == 1
            and getattr(self.o_proj, "input_is_parallel", True)
            and can_pdl_fp8_token_quant(self.o_proj, attn_out.shape[1])
            else attn_out
        )
        return self.o_proj(o_in)[0]
