# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import typing
from collections.abc import Callable, Iterable
from itertools import islice

import numpy as np
import regex as re
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.config.kernel import MEGA_MOE_BACKENDS, NATIVE_MEGA_MOE_BACKENDS
from vllm.distributed import (
    get_ep_group,
    get_pp_group,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.eplb import initial_placement
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.kernels.linear.decode_gemv import (
    apply_gated_silu,
    apply_gated_silu_mlp,
    pair_gate_up,
)
from vllm.model_executor.kernels.mhc.tilelang import (
    hc_head_fused_kernel_tilelang,
    mhc_fused_post_pre_tilelang,
    mhc_fused_post_pre_tilelang_reuse_residual,
    mhc_post_tilelang,
    mhc_pre_broadcast_tilelang,
    mhc_pre_tilelang,
)
from vllm.model_executor.layers.activation import (
    SiluAndMul,
    SiluAndMulWithClamp,
    silu_and_mul_with_clamp,
)
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    MEGA_MOE_MXFP4,
    DeepGemmMegaMoEExperts,
    MegaMoEActivation,
)
from vllm.model_executor.layers.fused_moe.layer import expert_params_lookup
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
    fused_topk_bias,
)
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    MixtureOfExperts,
    SupportsEagle3,
    SupportsLoRA,
    SupportsPP,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    extract_layer_index,
    is_pp_missing_parameter,
    make_layers,
    maybe_prefix,
    spec_decode_needs_target_embed,
)
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_padding_mask,
    sp_reduce_scatter,
    sp_shard,
)
from vllm.models.deepseek_v4.attention import DeepseekV4Attention
from vllm.models.deepseek_v4.common.eplb_util import collect_moe_layers
from vllm.models.deepseek_v4.common.spec_decode import needs_mtp_hidden_buffer
from vllm.models.deepseek_v4.nvidia.flashinfer_sparse import (
    DeepseekV4FlashInferMLAAttention,
    DeepseekV4FlashInferSM120Attention,
)
from vllm.models.deepseek_v4.nvidia.flashmla import DeepseekV4FlashMLAAttention
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.deep_gemm import bf16_mega_gate
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from ..common.mm_preprocess import IMAGE_SENTINEL_BASE_ID


class MegaGateRoutingMetadata(typing.NamedTuple):
    safe_hash_input_ids: torch.Tensor | None
    image_token_mask: torch.Tensor | None
    hash_token_mask: torch.Tensor | None


def prepare_mega_gate_routing_metadata(
    input_ids: torch.Tensor,
    *,
    has_hash_routing: bool,
    image_sentinel_base_id: int | None,
) -> MegaGateRoutingMetadata:
    if image_sentinel_base_id is None:
        return MegaGateRoutingMetadata(
            input_ids if has_hash_routing else None,
            None,
            torch.ones_like(input_ids, dtype=torch.bool) if has_hash_routing else None,
        )

    image_token_mask = (input_ids >= image_sentinel_base_id) & (
        input_ids < image_sentinel_base_id + 5
    )
    if not has_hash_routing:
        return MegaGateRoutingMetadata(None, image_token_mask, None)
    return MegaGateRoutingMetadata(
        torch.where(image_token_mask, 0, input_ids),
        image_token_mask,
        ~image_token_mask,
    )


def _use_mega_gate(vllm_config: VllmConfig) -> bool:
    """Whether MegaMoE layers route with `bf16_mega_gate`, which is SM100-only."""
    return (
        vllm_config.kernel_config.moe_backend in NATIVE_MEGA_MOE_BACKENDS
        and current_platform.is_device_capability_family(100)
    )


class DeepseekV4MLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        swiglu_limit: float | None = None,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        is_sequence_parallel: bool = False,
        prefix: str = "",
    ) -> None:
        super().__init__()

        # If is_sequence_parallel, the input and output tensors are sharded
        # across the ranks within the tp_group. In this case the weights are
        # replicated and no collective ops are needed.
        # Otherwise we use standard TP with an allreduce at the end.
        #
        # Block-FP8 shards in whole 128-blocks; cdiv rounds the per-rank block
        # count up so the linear's even TP split stays block-aligned, with the
        # trailing ranks zero-filled by load_weights.
        block_size = getattr(quant_config, "weight_block_size", None)
        if block_size is not None and not is_sequence_parallel:
            tp_size = get_tensor_model_parallel_world_size()
            n_local = cdiv(intermediate_size // block_size[0], tp_size)
            intermediate_size = n_local * block_size[0] * tp_size
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            disable_tp=is_sequence_parallel,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            disable_tp=is_sequence_parallel,
            prefix=f"{prefix}.down_proj",
        )
        if hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {hidden_act}. Only silu is supported for now."
            )
        if swiglu_limit is not None:
            self.act_fn = SiluAndMulWithClamp(swiglu_limit)
        else:
            self.act_fn = SiluAndMul()
        # (limit, alpha, beta) when the FP8 decode GEMV of gate_up_proj writes
        # the activation.
        self.gated_silu: tuple[float, float, float] | None = None
        # Padded K width expected by b12x MXFP8 down_proj (0 when unpadded).
        self._down_proj_padded_k: int = 0
        self._fused_gated_mlp: bool = False
        self._can_fuse_down_proj_mxfp8: bool = False

    def _d18_shared_silu_mxfp8_enabled(self) -> bool:
        # D18_PREFILL_QUANT_FUSION
        import os

        if os.environ.get("VLLM_D18_PREFILL_QUANT_FUSION", "1").strip().lower() in (
            "0",
            "false",
            "no",
            "off",
        ):
            return False
        return os.environ.get("VLLM_D18_SHARED_SILU_MXFP8", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )

    def process_weights_after_loading(self) -> None:
        act = self.act_fn
        self.gated_silu = None
        if isinstance(act, SiluAndMulWithClamp) and pair_gate_up(self.gate_up_proj):
            self.gated_silu = (act.swiglu_limit, act.alpha, act.beta)
        padded_k_weight = getattr(self.down_proj, "b12x_mxfp8_padded_k_weight", None)
        self._down_proj_padded_k = (
            int(padded_k_weight.in_features) if padded_k_weight is not None else 0
        )
        self._fused_gated_mlp = (
            self.gated_silu is not None
            and self._down_proj_padded_k > 0
            and type(self.down_proj) is RowParallelLinear
            and self.down_proj.input_is_parallel
            and self.down_proj.bias is None
            and getattr(self.down_proj, "decode_gemv", None) is not None
        )
        self._can_fuse_down_proj_mxfp8 = False
        allow_padded_k_mxfp8 = (
            envs.VLLM_D19_TP8_SHARED_SILU_MXFP8
            and self._down_proj_padded_k > 0
            and padded_k_weight is not None
        )
        if (
            self._d18_shared_silu_mxfp8_enabled()
            and (self._down_proj_padded_k == 0 or allow_padded_k_mxfp8)
            and type(self.down_proj) is RowParallelLinear
            and self.down_proj.input_is_parallel
            and self.down_proj.bias is None
            and not getattr(self.down_proj, "requires_unquantized_input", False)
            and isinstance(act, (SiluAndMul, SiluAndMulWithClamp))
            and current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
        ):
            from vllm.model_executor.kernels.linear.mxfp8.b12x import (
                B12xMxfp8LinearKernel,
            )

            packed_down = getattr(self.down_proj, "b12x_mxfp8_packed_weight", None)
            down_kernel = getattr(
                getattr(self.down_proj, "quant_method", None), "kernel", None
            )
            down_in = int(getattr(packed_down, "in_features", 0))
            down_padded_in = int(getattr(packed_down, "padded_in_features", 0))
            unpadded_ok = down_in == down_padded_in and down_in % 128 == 0
            padded_ok = (
                allow_padded_k_mxfp8
                and down_in > 0
                and down_in % 32 == 0
                and self._down_proj_padded_k >= down_in
                and self._down_proj_padded_k % 128 == 0
                and int(getattr(padded_k_weight, "in_features", 0))
                == self._down_proj_padded_k
                and int(getattr(padded_k_weight, "padded_in_features", 0))
                == self._down_proj_padded_k
            )
            if (
                packed_down is not None
                and type(down_kernel) is B12xMxfp8LinearKernel
                and (unpadded_ok or padded_ok)
            ):
                setattr(self.down_proj, "prequantized_input", True)
                self._can_fuse_down_proj_mxfp8 = True

    def supports_split_forward(self) -> bool:
        """Whether this MLP can split into `forward_gate_up_act` (w13 + act)
        and `forward_down_proj` (w2) with identical kernels, 1.0x weight reads,
        and no cross-rank TP collective inside `forward_down_proj`."""
        return not (
            getattr(self.down_proj, "reduce_results", False)
            and getattr(self.down_proj, "tp_size", 1) > 1
        )

    def _resolve_mxfp8_act_flags(
        self, x: torch.Tensor | QuantizedActivation
    ) -> tuple[int, bool, bool]:
        from vllm.model_executor.kernels.linear.decode_gemv import SM12X_DECODE_GEMV

        num_rows = (
            int(x.data.shape[0])
            if isinstance(x, QuantizedActivation)
            else int(x.shape[0])
        )
        padded_k_mxfp8 = (
            self._down_proj_padded_k > 0 and envs.VLLM_D19_TP8_SHARED_SILU_MXFP8
        )
        use_fused_silu_mxfp8 = (
            self._can_fuse_down_proj_mxfp8
            and self._d18_shared_silu_mxfp8_enabled()
            and (self._down_proj_padded_k == 0 or padded_k_mxfp8)
            and num_rows > SM12X_DECODE_GEMV.max_rows
            and not torch.compiler.is_compiling()
            and not envs.VLLM_BATCH_INVARIANT
        )
        return num_rows, padded_k_mxfp8, use_fused_silu_mxfp8

    def _forward_gate_up_act_core(
        self,
        x: torch.Tensor | QuantizedActivation,
        *,
        num_rows: int,
        padded_k_mxfp8: bool,
        use_fused_silu_mxfp8: bool,
    ) -> torch.Tensor | QuantizedActivation:
        # The decode GEMV takes BF16 rows; MXFP8 rows go to the GEMM.
        if (
            self.gated_silu is not None
            and isinstance(x, torch.Tensor)
            and not use_fused_silu_mxfp8
        ):
            return apply_gated_silu(self.gate_up_proj, x, *self.gated_silu)
        fused_padded_w = self._down_proj_padded_k if padded_k_mxfp8 else 0
        striped_act: QuantizedActivation | None = None
        if (
            envs.VLLM_D26_PREFILL_QUANT_OPT
            and use_fused_silu_mxfp8
            and num_rows >= 9216
            and not getattr(
                self.gate_up_proj, "requires_unquantized_input", False
            )
            and not getattr(self.gate_up_proj, "gather_output", False)
        ):
            from vllm.model_executor.kernels.linear.mxfp8.b12x import (
                try_d26_l2_striped_gate_up_silu_mxfp8,
            )

            if isinstance(self.act_fn, SiluAndMulWithClamp):
                striped_act = try_d26_l2_striped_gate_up_silu_mxfp8(
                    self.gate_up_proj,
                    x,
                    clamped=True,
                    limit=self.act_fn.swiglu_limit,
                    alpha=self.act_fn.alpha,
                    beta=self.act_fn.beta,
                    padded_width=fused_padded_w,
                )
            else:
                striped_act = try_d26_l2_striped_gate_up_silu_mxfp8(
                    self.gate_up_proj,
                    x,
                    clamped=False,
                    padded_width=fused_padded_w,
                )
        if striped_act is not None:
            return striped_act
        gate_up, _ = self.gate_up_proj(x)
        valid_fused_width = (
            gate_up.ndim == 2
            and gate_up.shape[1] % 64 == 0
            and self._down_proj_padded_k >= gate_up.shape[1] // 2
            and self._down_proj_padded_k % 128 == 0
            if padded_k_mxfp8
            else (gate_up.ndim == 2 and gate_up.shape[1] % 256 == 0)
        )
        if (
            use_fused_silu_mxfp8
            and gate_up.is_cuda
            and gate_up.dtype == torch.bfloat16
            and gate_up.is_contiguous()
            and valid_fused_width
        ):
            from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
                silu_and_mul_mxfp8_swizzled,
            )

            if isinstance(self.act_fn, SiluAndMulWithClamp):
                return silu_and_mul_mxfp8_swizzled(
                    gate_up,
                    clamped=True,
                    limit=self.act_fn.swiglu_limit,
                    alpha=self.act_fn.alpha,
                    beta=self.act_fn.beta,
                    padded_width=fused_padded_w,
                )
            return silu_and_mul_mxfp8_swizzled(
                gate_up,
                clamped=False,
                padded_width=fused_padded_w,
            )
        if self._down_proj_padded_k > 0 and isinstance(
            self.act_fn, SiluAndMulWithClamp
        ):
            return silu_and_mul_with_clamp(
                gate_up,
                self.act_fn.swiglu_limit,
                self.act_fn.alpha,
                self.act_fn.beta,
                padded_width=self._down_proj_padded_k,
            )
        return self.act_fn(gate_up)

    def forward_gate_up_act(
        self, x: torch.Tensor | QuantizedActivation
    ) -> torch.Tensor | QuantizedActivation:
        """Phase 1 of split shared-expert overlap: `gate_up_proj` + activation
        (+ fused MXFP8 pre-quantization when eligible)."""
        num_rows, padded_k_mxfp8, use_fused_silu_mxfp8 = self._resolve_mxfp8_act_flags(
            x
        )
        if (
            self._fused_gated_mlp
            and isinstance(x, torch.Tensor)
            and not use_fused_silu_mxfp8
        ):
            assert self.gated_silu is not None
            return apply_gated_silu(
                self.gate_up_proj,
                x,
                *self.gated_silu,
                padded_width=self._down_proj_padded_k,
            )
        return self._forward_gate_up_act_core(
            x,
            num_rows=num_rows,
            padded_k_mxfp8=padded_k_mxfp8,
            use_fused_silu_mxfp8=use_fused_silu_mxfp8,
        )

    def forward_down_proj(
        self, x: torch.Tensor | QuantizedActivation
    ) -> torch.Tensor:
        """Phase 2 of split shared-expert overlap: `down_proj` (w2)."""
        out, _ = self.down_proj(x)
        return out

    def forward(self, x: torch.Tensor | QuantizedActivation) -> torch.Tensor:
        num_rows, padded_k_mxfp8, use_fused_silu_mxfp8 = self._resolve_mxfp8_act_flags(
            x
        )
        if (
            self._fused_gated_mlp
            and isinstance(x, torch.Tensor)
            and not use_fused_silu_mxfp8
        ):
            assert self.gated_silu is not None
            out = apply_gated_silu_mlp(
                self.gate_up_proj,
                self.down_proj,
                x,
                *self.gated_silu,
                padded_width=self._down_proj_padded_k,
            )
            if self.down_proj.reduce_results and self.down_proj.tp_size > 1:
                out = tensor_model_parallel_all_reduce(out)
            return out
        mid = self._forward_gate_up_act_core(
            x,
            num_rows=num_rows,
            padded_k_mxfp8=padded_k_mxfp8,
            use_fused_silu_mxfp8=use_fused_silu_mxfp8,
        )
        return self.forward_down_proj(mid)


def make_deepseek_v4_expert_params_mapping(
    num_experts: int,
) -> list[tuple[str, str, int, str]]:
    return [
        (
            "experts.w13_" if shard_id in ("w1", "w3") else "experts.w2_",
            f"experts.{expert_id}.{weight_name}.",
            expert_id,
            shard_id,
        )
        for expert_id in range(num_experts)
        for shard_id, weight_name in [
            ("w1", "w1"),
            ("w2", "w2"),
            ("w3", "w3"),
        ]
    ]


def build_deepseek_v4_expert_mapping_lookup(
    model: nn.Module,
    layers: nn.ModuleList,
    start_layer: int,
    end_layer: int,
    num_routed_experts: int,
) -> Callable[[str], list[tuple[str, str, int, str]]]:
    """Build a checkpoint-name -> expert-mapping lookup for DeepSeek V4/V4.1.

    Uses a single lookup when layers share the default placement, or per-layer
    lookups when `EPLBConfig.initial_placement` assigns distinct `phys2log` rows.
    """
    first_moe = next(
        (
            layer.ffn
            for layer in islice(layers, start_layer, end_layer)
            if hasattr(layer, "ffn")
        ),
        None,
    )
    if first_moe is None:
        return lambda _name: []
    if first_moe.use_native_mega_moe:
        return expert_params_lookup(
            make_deepseek_v4_expert_params_mapping(num_routed_experts)
        )

    has_initial_placement = any(
        getattr(getattr(layers[i], "ffn", None), "phys2log", None) is not None
        for i in range(start_layer, end_layer)
    )
    if not has_initial_placement:
        return expert_params_lookup(
            fused_moe_make_expert_params_mapping(
                model,
                ckpt_gate_proj_name="w1",
                ckpt_down_proj_name="w2",
                ckpt_up_proj_name="w3",
                num_experts=num_routed_experts,
                num_redundant_experts=first_moe.n_redundant_experts,
            )
        )

    layer_lookups: dict[int, Callable[[str], list[tuple[str, str, int, str]]]] = {}
    for layer_idx in range(start_layer, end_layer):
        ffn = getattr(layers[layer_idx], "ffn", None)
        if ffn is None or not hasattr(ffn, "n_redundant_experts"):
            continue
        phys2log = getattr(ffn, "phys2log", None)
        layer_lookups[layer_idx] = expert_params_lookup(
            fused_moe_make_expert_params_mapping(
                model,
                ckpt_gate_proj_name="w1",
                ckpt_down_proj_name="w2",
                ckpt_up_proj_name="w3",
                num_experts=num_routed_experts,
                num_redundant_experts=ffn.n_redundant_experts,
                physical_to_logical_map=(
                    phys2log.tolist() if phys2log is not None else None
                ),
            )
        )

    def lookup(name: str) -> list[tuple[str, str, int, str]]:
        layer_idx = extract_layer_index(name.partition(".experts.")[0])
        layer_lookup = layer_lookups.get(layer_idx)
        return layer_lookup(name) if layer_lookup is not None else []

    return lookup


class DeepseekV4MoE(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        use_sequence_parallel: bool = False,
        *,
        num_hash_layers: int,
        reduce_results: bool = True,
        n_routed_experts: int | None = None,
        n_activated_experts: int | None = None,
        image_sentinel_lo: int = IMAGE_SENTINEL_BASE_ID,
        gate_outside_runner: bool = False,
    ):
        """`gate_outside_runner`: the caller computes the router logits (the
        fused experts take them instead of applying the gate)."""
        super().__init__()

        self.tp_size = get_tensor_model_parallel_world_size()
        self.gate_outside_runner = gate_outside_runner
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.prefix = prefix
        self.use_sequence_parallel = use_sequence_parallel
        self.reduce_results = reduce_results
        moe_backend = vllm_config.kernel_config.moe_backend
        self.use_native_mega_moe = moe_backend in NATIVE_MEGA_MOE_BACKENDS
        self.use_mega_gate = _use_mega_gate(vllm_config)
        if (
            self.use_native_mega_moe
            and not vllm_config.parallel_config.enable_expert_parallel
        ):
            raise NotImplementedError(
                "DeepSeek V4 MegaMoE currently requires expert parallel. "
                "Enable it with --enable-expert-parallel, or pick a different "
                "moe backend."
            )

        self.routed_scaling_factor = getattr(config, "routed_scaling_factor", 1.0)
        self.hidden_size = config.hidden_size

        self.n_routed_experts = (
            config.n_routed_experts if n_routed_experts is None else n_routed_experts
        )
        self.n_activated_experts = (
            config.num_experts_per_tok
            if n_activated_experts is None
            else n_activated_experts
        )
        self.moe_intermediate_size = config.moe_intermediate_size
        self.swiglu_limit = config.swiglu_limit
        self.renormalize = config.norm_topk_prob
        self.scoring_func = getattr(config, "scoring_func", "sqrtsoftplus")
        if self.use_native_mega_moe and self.scoring_func != "sqrtsoftplus":
            raise NotImplementedError(
                "DeepSeek V4 MegaMoE currently supports sqrtsoftplus routing only."
            )
        if self.use_native_mega_moe and not self.renormalize:
            raise NotImplementedError(
                "DeepSeek V4 MegaMoE requires normalized top-k probabilities."
            )
        if self.use_native_mega_moe and getattr(config, "expert_dtype", "fp4") != "fp4":
            raise NotImplementedError(
                "DeepSeek V4 MegaMoE only supports fp4 experts; got expert_dtype="
                f"{config.expert_dtype!r}. Drop --kernel-config moe_backend="
                f"{moe_backend} for this checkpoint."
            )

        self.gate = GateLinear(
            input_size=config.hidden_size,
            output_size=self.n_routed_experts,
            bias=False,
            out_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )

        self.gate.e_score_correction_bias = None
        self.gate.tid2eid = None
        self.gate.bias_vl = None
        # Image tokens borrow five consecutive reserved in-vocab ids starting
        # at IMAGE_SENTINEL_BASE_ID; 0 disables vision routing (text model).
        self.image_sentinel_lo = (
            image_sentinel_lo if getattr(config, "vision_n_layers", 0) > 0 else 0
        )
        is_hash_moe = extract_layer_index(prefix) < num_hash_layers
        self.hash_indices_dtype = (
            torch.int64 if self.use_native_mega_moe else torch.int32
        )
        if is_hash_moe:
            # hash MoE doesn't use e_score_correction_bias
            # Use randint instead of empty to avoid garbage values causing
            # invalid memory access in dummy mode (--load-format="dummy")
            self.gate.tid2eid = nn.Parameter(
                torch.randint(
                    0,
                    self.n_routed_experts,
                    (config.vocab_size, self.n_activated_experts),
                    dtype=self.hash_indices_dtype,
                ),
                requires_grad=False,
            )
        if getattr(config, "topk_method", None) == "noaux_tc" and (
            not is_hash_moe or getattr(config, "vision_n_layers", 0) > 0
        ):
            # Vision checkpoints ship a gate bias on hash layers too (it is
            # unused for routing there; image tokens use bias_vl instead).
            self.gate.e_score_correction_bias = nn.Parameter(
                torch.empty(self.n_routed_experts, dtype=torch.float32),
                requires_grad=False,
            )

        if getattr(config, "vision_n_layers", 0) > 0:
            # Vision checkpoints route image sentinel tokens with bias_vl
            # instead of e_score_correction_bias / the hash table. Created on
            # every MoE layer, hash layers included.
            self.gate.bias_vl = nn.Parameter(
                torch.empty(self.n_routed_experts, dtype=torch.float32),
                requires_grad=False,
            )

        if config.n_shared_experts is None:
            self.shared_experts = None
        else:
            intermediate_size = config.moe_intermediate_size * config.n_shared_experts

            self.shared_experts = DeepseekV4MLP(
                hidden_size=config.hidden_size,
                intermediate_size=intermediate_size,
                hidden_act=config.hidden_act,
                swiglu_limit=self.swiglu_limit,
                quant_config=quant_config,
                reduce_results=self.use_native_mega_moe,
                is_sequence_parallel=use_sequence_parallel,
                prefix=f"{prefix}.shared_experts",
            )

        if self.use_native_mega_moe:
            self._init_mega_moe_experts(vllm_config, config, prefix)
        else:
            self._init_fused_moe_experts(vllm_config, config, quant_config, prefix)

    def _init_mega_moe_experts(
        self,
        vllm_config: VllmConfig,
        config,
        prefix: str,
    ) -> None:
        self.ep_group = get_ep_group()
        self.ep_size = self.ep_group.world_size
        self.ep_rank = self.ep_group.rank_in_group

        eplb_config = vllm_config.parallel_config.eplb_config
        self.n_redundant_experts = eplb_config.num_redundant_experts
        self.n_shared_experts = config.n_shared_experts or 0
        self.n_logical_experts = self.n_routed_experts
        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts
        assert self.n_physical_experts % self.ep_size == 0, (
            f"n_physical_experts={self.n_physical_experts} must be divisible by "
            f"ep_size={self.ep_size}. Adjust num_redundant_experts."
        )
        self.n_local_physical_experts = self.n_physical_experts // self.ep_size
        self.physical_expert_start = self.ep_rank * self.n_local_physical_experts
        self.physical_expert_end = (
            self.physical_expert_start + self.n_local_physical_experts
        )

        self.n_local_experts = self.n_local_physical_experts
        self.experts_start_idx = self.physical_expert_start
        self.experts_end_idx = self.physical_expert_end

        # Native DeepGEMM fusion requires each EP rank to own the complete
        # shared MLP. Sequence parallel replicates those weights while sharding
        # tokens. TP=1 is also naturally replicated. With PP+TP the shared MLP
        # remains tensor-sharded, so retain the serial path.
        fuse_shared_experts = bool(
            self.shared_experts is not None
            and not envs.VLLM_DISABLE_DSV4_MEGAMOE_SHARED_EXPERT_FUSION
            and (self.use_sequence_parallel or self.tp_size == 1)
        )

        self.experts = DeepGemmMegaMoEExperts(
            vllm_config,
            num_experts=self.n_physical_experts,
            num_local_experts=self.n_local_physical_experts,
            experts_start_idx=self.physical_expert_start,
            num_logical_experts=self.n_logical_experts,
            top_k=self.n_activated_experts,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            weight_format=MEGA_MOE_MXFP4,
            activation=MegaMoEActivation(
                "swiglu",
                clamp=None if self.swiglu_limit is None else float(self.swiglu_limit),
            ),
            shared_experts=self.shared_experts if fuse_shared_experts else None,
            prefix=f"{prefix}.experts",
        )
        if self.experts.has_fused_shared_experts:
            self.shared_experts = None

    def _init_fused_moe_experts(
        self,
        vllm_config: VllmConfig,
        config,
        quant_config,
        prefix: str,
    ) -> None:
        parallel_config = vllm_config.parallel_config
        use_ep = parallel_config.enable_expert_parallel
        if use_ep:
            ep_group = get_ep_group()
            ep_size = ep_group.world_size
            ep_rank = ep_group.rank_in_group
        else:
            ep_size = 1
            ep_rank = 0
        # When a model config explicitly disables EP and runs DP-local (e.g. a
        # DSpark draft replicated per DP rank because its expert count does not
        # divide global EP), avoid inheriting the process-global DP/PCP size
        # into FusedMoEParallelConfig (which would flatten DP into TP).
        dp_size = 1 if not use_ep and parallel_config.data_parallel_size == 1 else None
        pcp_size = (
            1
            if not use_ep and parallel_config.prefill_context_parallel_size == 1
            else None
        )

        eplb_config = parallel_config.eplb_config
        self.n_redundant_experts = eplb_config.num_redundant_experts
        self.n_shared_experts = config.n_shared_experts or 0
        self.n_logical_experts = self.n_routed_experts
        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts
        self.n_local_physical_experts = self.n_physical_experts // ep_size
        self.n_local_experts = self.n_local_physical_experts
        self.experts_start_idx = ep_rank * self.n_local_experts
        self.experts_end_idx = self.experts_start_idx + self.n_local_experts
        self.physical_expert_start = self.experts_start_idx
        self.physical_expert_end = self.experts_end_idx
        self.phys2log = initial_placement.layer_row(
            parallel_config,
            extract_layer_index(prefix),
            self.n_logical_experts,
            self.n_physical_experts,
            ep_size,
        )

        self.experts = FusedMoEFactory(
            reduce_results=self.reduce_results,
            shared_experts=self.shared_experts,
            gate=None if self.gate_outside_runner else self.gate,
            num_experts=self.n_routed_experts,
            top_k=self.n_activated_experts,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
            quant_config=quant_config,
            dp_size=dp_size,
            pcp_size=pcp_size,
            prefix=f"{prefix}.experts",
            ckpt_names=("w1", "w2", "w3"),
            scoring_func=self.scoring_func,
            routed_scaling_factor=self.routed_scaling_factor,
            e_score_correction_bias=self.gate.e_score_correction_bias,
            hash_indices_table=self.gate.tid2eid,
            bias_vl=getattr(self.gate, "bias_vl", None),
            image_sentinel_lo=self.image_sentinel_lo,
            swiglu_limit=self.swiglu_limit,
            router_logits_dtype=torch.float32,
            enable_eplb=parallel_config.enable_eplb,
            num_redundant_experts=eplb_config.num_redundant_experts,
            is_sequence_parallel=self.use_sequence_parallel,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        mega_gate_metadata: MegaGateRoutingMetadata | None = None,
    ) -> torch.Tensor:
        if self.gate.tid2eid is not None and input_ids is None:
            raise ValueError("DeepSeek V4 hash MoE routing requires input_ids.")
        # getattr for test doubles that fake the gate module.
        bias_vl = getattr(self.gate, "bias_vl", None)
        if bias_vl is not None and input_ids is None:
            raise ValueError("DeepSeek V4 vision MoE routing requires input_ids.")

        if not self.use_native_mega_moe:
            return self._forward_fused_moe(hidden_states, input_ids)

        org_shape = hidden_states.shape
        # Small local padded batches favor GateLinear; 128-expert gates cross earlier.
        gate_threshold = 1 if self.gate.weight.shape[0] == 128 else 16
        if not self.use_mega_gate or hidden_states.shape[0] <= gate_threshold:
            router_logits, _ = self.gate(hidden_states)
            topk_weights, topk_ids = fused_topk_bias(
                hidden_states=hidden_states,
                gating_output=router_logits,
                scoring_func=self.scoring_func,
                e_score_correction_bias=self.gate.e_score_correction_bias.data
                if self.gate.e_score_correction_bias is not None
                else None,
                topk=self.n_activated_experts,
                renormalize=self.renormalize,
                indices_type=self.hash_indices_dtype,
                input_tokens=input_ids,
                hash_indices_table=self.gate.tid2eid,
                routed_scaling_factor=self.routed_scaling_factor,
                bias_vl=bias_vl.data if bias_vl is not None else None,
                image_sentinel_lo=self.image_sentinel_lo if bias_vl is not None else 0,
            )
        else:
            if mega_gate_metadata is None:
                raise RuntimeError(
                    "MegaMoE routing metadata must be prepared once by the model."
                )

            unmapped_topk_idx = None
            fix_routing_mask = None
            if self.gate.tid2eid is not None:
                if mega_gate_metadata.safe_hash_input_ids is None:
                    raise RuntimeError("Hash routing requires prepared input IDs.")
                if mega_gate_metadata.hash_token_mask is None:
                    raise RuntimeError("Hash routing requires a prepared routing mask.")
                unmapped_topk_idx = self.gate.tid2eid[
                    mega_gate_metadata.safe_hash_input_ids
                ]
                fix_routing_mask = mega_gate_metadata.hash_token_mask

            topk_weights, topk_ids = bf16_mega_gate(
                hidden_states,
                self.gate.weight,
                self.n_activated_experts,
                scoring_func=self.scoring_func,
                routed_scaling_factor=self.routed_scaling_factor,
                ep_rank=self.ep_rank,
                bias=self.gate.e_score_correction_bias.data
                if self.gate.e_score_correction_bias is not None
                else None,
                image_bias=bias_vl.data if bias_vl is not None else None,
                image_token_mask=mega_gate_metadata.image_token_mask,
                fix_routing_mask=fix_routing_mask,
                unmapped_topk_idx=unmapped_topk_idx,
            )
        final_hidden_states = self.experts(
            hidden_states, topk_weights, topk_ids, self.shared_experts
        )
        return final_hidden_states.view(org_shape)

    def _forward_fused_moe(
        self, hidden_states: torch.Tensor, input_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        org_shape = hidden_states.shape
        router_logits = hidden_states
        if self.gate_outside_runner:
            router_logits, _ = self.gate(hidden_states)
        final_hidden_states = self.experts(
            hidden_states=hidden_states,
            router_logits=router_logits,
            input_ids=input_ids,
        )

        return final_hidden_states.view(org_shape)


def _select_dsv4_attn_cls(vllm_config: VllmConfig) -> type[DeepseekV4Attention]:
    """Pick the CUDA sparse-MLA attention class for the configured backend.

    The generic CUDA backend selector does not instantiate DSv4 layers directly,
    so map generic sparse-MLA choices to the DSv4-specialized attention class.
    Without an explicit backend, SM12 defaults to FlashInfer while the other
    CUDA arches keep the FlashMLA path.
    """
    backend = vllm_config.attention_config.backend
    device_capability = current_platform.get_device_capability()
    if backend in (
        AttentionBackendEnum.FLASHINFER_MLA_SPARSE,
        AttentionBackendEnum.FLASHINFER_MLA_SPARSE_SM120,
    ):
        raise ValueError(
            f"{backend.name} is not a DeepSeek V4 attention backend. "
            "Use FLASHINFER_MLA_SPARSE_DSV4 for DeepSeek V4 FlashInfer "
            "sparse MLA."
        )
    if backend == AttentionBackendEnum.FLASHINFER_MLA_SPARSE_DSV4:
        if device_capability is not None and device_capability.major == 12:
            return DeepseekV4FlashInferSM120Attention
        return DeepseekV4FlashInferMLAAttention
    if backend in (
        AttentionBackendEnum.FLASHMLA_SPARSE,
        AttentionBackendEnum.FLASHMLA_SPARSE_DSV4,
    ):
        return DeepseekV4FlashMLAAttention

    if device_capability is not None and device_capability.major == 12:
        return DeepseekV4FlashInferSM120Attention
    return DeepseekV4FlashMLAAttention


def _use_sequence_parallel(vllm_config: VllmConfig) -> bool:
    parallel_config = vllm_config.parallel_config
    use_mega_moe = vllm_config.kernel_config.moe_backend in MEGA_MOE_BACKENDS
    # SP from DP alone is not validated with PP.
    dp_sp = (
        parallel_config.data_parallel_size > 1
        and parallel_config.pipeline_parallel_size == 1
    )
    return (
        parallel_config.enable_expert_parallel
        and parallel_config.tensor_parallel_size > 1
        and (use_mega_moe or dp_sp)
    )


class DeepseekV4DecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config,
        prefix,
        topk_indices_buffer: torch.Tensor | None = None,
        aux_stream_list: list[torch.cuda.Stream] | None = None,
    ):
        super().__init__()

        config = vllm_config.model_config.hf_config
        self.hidden_size = config.hidden_size
        self.use_sequence_parallel = _use_sequence_parallel(vllm_config)

        self.rms_norm_eps = config.rms_norm_eps
        self.attn = _select_dsv4_attn_cls(vllm_config)(
            vllm_config,
            prefix=f"{prefix}.attn",
            topk_indices_buffer=topk_indices_buffer,
            aux_stream_list=aux_stream_list,
        )
        if self.use_sequence_parallel:
            self.attn.wo_b.reduce_results = False
        self.ffn = DeepseekV4MoE(
            vllm_config,
            prefix=f"{prefix}.ffn",
            use_sequence_parallel=self.use_sequence_parallel,
            num_hash_layers=config.mlp_layer_types.count("hash_moe"),
        )

        self.attn_norm = RMSNorm(self.hidden_size, self.rms_norm_eps)
        self.ffn_norm = RMSNorm(self.hidden_size, self.rms_norm_eps)
        self.hc_mult = config.hc_mult
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        self.hc_post_alpha = 2.0
        mix_hc = (2 + self.hc_mult) * self.hc_mult
        hc_dim = self.hc_mult * self.hidden_size
        self.hc_attn_fn = nn.Parameter(
            torch.empty(
                (mix_hc, hc_dim),
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_attn_fn_broadcast: torch.Tensor | None = None
        self.hc_ffn_fn = nn.Parameter(
            torch.empty(
                (mix_hc, hc_dim),
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_attn_base = nn.Parameter(
            torch.empty(
                mix_hc,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_ffn_base = nn.Parameter(
            torch.empty(
                mix_hc,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_attn_scale = nn.Parameter(
            torch.empty(
                3,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_ffn_scale = nn.Parameter(
            torch.empty(
                3,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )

        if vllm_config.kernel_config.enable_jit_warmup:
            from vllm.model_executor.kernels.mhc.tilelang_kernels import (
                _HC_PRENORM_GEMM_TILELANG_KERNEL,
                _MHC_FUSED_TILELANG_KERNEL,
                _MHC_POST_TILELANG_KERNEL,
                _MHC_PRE_BIG_FUSE_TILELANG_KERNEL,
            )
            from vllm.model_executor.kernels.mhc.warmup import (
                HC_PRENORM_GEMM_KERNEL,
                compute_mhc_num_splits,
            )
            from vllm.utils.deep_gemm import is_deep_gemm_supported

            include_pre_gemm_splits = is_deep_gemm_supported()
            include_broadcast_splits = (
                get_pp_group().is_first_rank and extract_layer_index(prefix) == 0
            )
            if include_pre_gemm_splits:
                max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
                if self.use_sequence_parallel:
                    # mHC runs on this rank's sp_shard of the step.
                    tp_size = vllm_config.parallel_config.tensor_parallel_size
                    max_tokens = cdiv(max_tokens, tp_size)
                hc_dim = self.hc_mult * self.hidden_size
                for k in (hc_dim, self.hidden_size)[: 1 + include_broadcast_splits]:
                    HC_PRENORM_GEMM_KERNEL.register_warmup(
                        max_tokens=max_tokens,
                        n=self.hc_mult * (2 + self.hc_mult),
                        k=k,
                        num_splits=compute_mhc_num_splits,
                    )
            _MHC_PRE_BIG_FUSE_TILELANG_KERNEL.register_warmup(
                vllm_config,
                hidden_size=self.hidden_size,
                hc_mult=self.hc_mult,
                use_norm_weight=True,
                include_pre_gemm_splits=include_pre_gemm_splits,
                include_broadcast_splits=include_broadcast_splits,
                rms_eps=self.rms_norm_eps,
                hc_pre_eps=self.hc_eps,
                hc_sinkhorn_eps=self.hc_eps,
                hc_post_mult_value=self.hc_post_alpha,
                sinkhorn_repeat=self.hc_sinkhorn_iters,
                norm_eps=(
                    self.attn_norm.variance_epsilon,
                    self.ffn_norm.variance_epsilon,
                ),
                broadcast_norm_eps=self.attn_norm.variance_epsilon,
            )
            if not include_pre_gemm_splits:
                _HC_PRENORM_GEMM_TILELANG_KERNEL.register_warmup(
                    vllm_config,
                    hidden_size=self.hidden_size,
                    hc_mult=self.hc_mult,
                    n_out=self.hc_mult * (2 + self.hc_mult),
                )
            _MHC_POST_TILELANG_KERNEL.register_warmup(
                hidden_size=self.hidden_size,
                hc_mult=self.hc_mult,
            )
            _MHC_FUSED_TILELANG_KERNEL.register_warmup(
                vllm_config,
                hidden_size=self.hidden_size,
                hc_mult=self.hc_mult,
            )

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        post_mix: torch.Tensor | None = None,
        res_mix: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        mega_gate_metadata: MegaGateRoutingMetadata | None = None,
        reuse_residual: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """With `reuse_residual`, the caller hands `residual` over and the
        unfused mHC post/pre writes the next residual into its storage. A first
        layer that starts from `residual = x` never overwrites `x`."""
        fused_post_pre = (
            mhc_fused_post_pre_tilelang_reuse_residual
            if reuse_residual
            else mhc_fused_post_pre_tilelang
        )
        attn_norm_weight = self.attn_norm.weight.data
        attn_norm_eps = self.attn_norm.variance_epsilon
        if residual is None:
            # Run standalone mhc_pre on first layer
            if x.dim() == 2:
                assert self.hc_attn_fn_broadcast is not None
                residual, post_mix, res_mix, x = mhc_pre_broadcast_tilelang(
                    x,
                    self.hc_attn_fn,
                    self.hc_attn_scale,
                    self.hc_attn_base,
                    self.rms_norm_eps,
                    self.hc_eps,
                    self.hc_eps,
                    self.hc_post_alpha,
                    self.hc_sinkhorn_iters,
                    norm_weight=attn_norm_weight,
                    norm_eps=attn_norm_eps,
                    fn_broadcast=self.hc_attn_fn_broadcast,
                )
            else:
                residual = x
                fused_post_pre = mhc_fused_post_pre_tilelang
                post_mix, res_mix, x = mhc_pre_tilelang(
                    x,
                    self.hc_attn_fn,
                    self.hc_attn_scale,
                    self.hc_attn_base,
                    self.rms_norm_eps,
                    self.hc_eps,
                    self.hc_eps,
                    self.hc_post_alpha,
                    self.hc_sinkhorn_iters,
                    norm_weight=attn_norm_weight,
                    norm_eps=attn_norm_eps,
                )
        else:
            residual, post_mix, res_mix, x = fused_post_pre(
                x,
                residual,
                post_mix,
                res_mix,
                self.hc_attn_fn,
                self.hc_attn_scale,
                self.hc_attn_base,
                self.rms_norm_eps,
                self.hc_eps,
                self.hc_eps,
                self.hc_post_alpha,
                self.hc_sinkhorn_iters,
                n_splits=1,
                tile_n=1,
                norm_weight=attn_norm_weight,
                norm_eps=attn_norm_eps,
            )

        if self.use_sequence_parallel:
            x = sp_all_gather(x)[: positions.shape[0]]

        x = self.attn(positions, x, None)
        if self.use_sequence_parallel:
            x = sp_reduce_scatter(x)

        ffn_norm_weight = self.ffn_norm.weight.data
        ffn_norm_eps = self.ffn_norm.variance_epsilon
        residual, post_mix, res_mix, x = fused_post_pre(
            x,
            residual,
            post_mix,
            res_mix,
            self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
            self.rms_norm_eps,
            self.hc_eps,
            self.hc_eps,
            self.hc_post_alpha,
            self.hc_sinkhorn_iters,
            n_splits=1,
            tile_n=1,
            norm_weight=ffn_norm_weight,
            norm_eps=ffn_norm_eps,
        )

        x = self.ffn(x, input_ids, mega_gate_metadata)
        return x, residual, post_mix, res_mix


class DeepseekV4Model(nn.Module, EagleModelMixin):
    supports_aux_hidden_states_over_pp = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config
        self.parallel_config = vllm_config.parallel_config
        self.use_native_mega_moe = (
            vllm_config.kernel_config.moe_backend in NATIVE_MEGA_MOE_BACKENDS
        )
        self.use_mega_gate = _use_mega_gate(vllm_config)
        self.use_sequence_parallel = _use_sequence_parallel(vllm_config)
        if (
            self.use_native_mega_moe
            and not vllm_config.parallel_config.enable_expert_parallel
        ):
            raise NotImplementedError(
                "DeepSeek V4 MegaMoE currently requires expert parallel. "
                "Enable it with --enable-expert-parallel, or pick a different "
                "moe backend."
            )
        self.vocab_size = config.vocab_size
        self.hc_eps = config.hc_eps
        self.hc_mult = config.hc_mult
        self.hc_dim = self.hc_mult * config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps

        # Three aux streams: one per non-default input GEMM in
        # DeepseekV4Attention._run_parallel_input_projections
        # (compressor kv_score, indexer.weights_proj, indexer.compressor
        # kv_score). fused_wqa_wkv stays on the default stream.
        aux_stream_list = [torch.cuda.Stream() for _ in range(3)]

        # Reserved topk indices buffer for all Indexer layers to reuse.
        self.topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            config.index_topk,
            dtype=torch.int32,
        )

        if get_pp_group().is_first_rank or spec_decode_needs_target_embed(vllm_config):
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: DeepseekV4DecoderLayer(
                vllm_config,
                prefix=prefix,
                topk_indices_buffer=self.topk_indices_buffer,
                aux_stream_list=aux_stream_list,
            ),
            prefix=f"{prefix}.layers",
        )
        self.has_local_hash_moe = self.start_layer < min(
            self.end_layer, config.mlp_layer_types.count("hash_moe")
        )

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, self.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

        self.hc_head_fn = nn.Parameter(
            torch.empty(
                self.hc_mult,
                self.hc_dim,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_head_base = nn.Parameter(
            torch.empty(
                self.hc_mult,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_head_scale = nn.Parameter(
            torch.empty(1, dtype=torch.float32),
            requires_grad=False,
        )
        spec_config = vllm_config.speculative_config
        if get_pp_group().is_last_rank and needs_mtp_hidden_buffer(spec_config):
            self._mtp_hidden_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                self.hc_dim,
                dtype=vllm_config.model_config.dtype,
            )
        else:
            self._mtp_hidden_buffer = None

        if vllm_config.kernel_config.enable_jit_warmup and get_pp_group().is_last_rank:
            from vllm.model_executor.kernels.mhc.tilelang_kernels import (
                _HC_HEAD_FUSED_TILELANG_KERNEL,
            )

            _HC_HEAD_FUSED_TILELANG_KERNEL.register_warmup(
                hidden_size=config.hidden_size,
                hc_mult=self.hc_mult,
                rms_eps=self.rms_norm_eps,
                hc_eps=self.hc_eps,
            )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def make_empty_intermediate_tensors(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> IntermediateTensors:
        # PP intermediate tensors carry the multi-stream hidden_states
        # of shape (num_tokens, hc_mult, hidden_size) — V4 expands the
        # token embedding to hc_mult streams before the first decoder
        # layer and keeps that shape until hc_head() collapses it.
        # With sequence parallelism, each TP rank receives its own rows.
        rows = batch_size
        if self.use_sequence_parallel:
            rows = cdiv(batch_size, get_tensor_model_parallel_world_size())
        return IntermediateTensors(
            {
                "hidden_states": torch.zeros(
                    (rows, self.hc_mult, self.config.hidden_size),
                    dtype=dtype,
                    device=device,
                ),
            }
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]

        if self.use_native_mega_moe:
            input_ids = input_ids.to(torch.int64)

        full_num_tokens = positions.shape[0]
        if self.use_sequence_parallel:
            if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
                forward_context = get_forward_context()
                forward_context.is_padding = sp_padding_mask(
                    forward_context.is_padding, positions
                )
            if get_pp_group().is_first_rank:
                hidden_states = sp_shard(hidden_states)
            input_ids = sp_shard(input_ids)

        mega_gate_metadata = None
        if self.use_mega_gate:
            mega_gate_metadata = prepare_mega_gate_routing_metadata(
                input_ids,
                has_hash_routing=self.has_local_hash_moe,
                image_sentinel_base_id=IMAGE_SENTINEL_BASE_ID
                if getattr(self.config, "vision_n_layers", 0) > 0
                else None,
            )

        residual, post_mix, res_mix = None, None, None
        aux_hidden_states: list[torch.Tensor] = []
        final_aux_recon: torch.Tensor | None = None  # avoid duplicate mhc_post call
        for idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer),
            start=self.start_layer,
        ):
            hidden_states, residual, post_mix, res_mix = layer(
                hidden_states,
                positions,
                input_ids,
                post_mix,
                res_mix,
                residual,
                mega_gate_metadata=mega_gate_metadata,
                reuse_residual=True,
            )
            if idx + 1 in self.aux_hidden_state_layers:
                # Reconstruct the aux hidden state for draft models
                aux_recon = mhc_post_tilelang(
                    hidden_states, residual, post_mix, res_mix
                )
                aux_hidden_state = aux_recon.mean(dim=1)
                if self.use_sequence_parallel:
                    aux_hidden_state = sp_all_gather(aux_hidden_state)[:full_num_tokens]
                aux_hidden_states.append(aux_hidden_state)
                final_aux_recon = aux_recon
        if layer is not None:
            # Reuse if the last layer was captured as an aux hidden state
            if self.end_layer in self.aux_hidden_state_layers:
                hidden_states = final_aux_recon
            else:
                hidden_states = mhc_post_tilelang(
                    hidden_states, residual, post_mix, res_mix
                )

        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {
                    "hidden_states": hidden_states,
                    **self.pack_local_aux_hidden_states(aux_hidden_states),
                }
            )

        if self.use_sequence_parallel:
            hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]

        if self._mtp_hidden_buffer is not None:
            num_tokens = hidden_states.shape[0]
            self._mtp_hidden_buffer[:num_tokens].copy_(hidden_states.flatten(1))

        hidden_states = hc_head_fused_kernel_tilelang(
            hidden_states,
            self.hc_head_fn,
            self.hc_head_scale,
            self.hc_head_base,
            self.rms_norm_eps,
            self.hc_eps,
        )
        hidden_states = self.norm(hidden_states)
        if len(aux_hidden_states) > 0:
            return hidden_states, aux_hidden_states
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("gate_up_proj", "w1", 0),
            ("gate_up_proj", "w3", 1),
            ("attn.fused_wqa_wkv", "attn.wq_a", 0),
            ("attn.fused_wqa_wkv", "attn.wkv", 1),
            ("compressor.fused_wkv_wgate", "compressor.wkv", 0),
            ("compressor.fused_wkv_wgate", "compressor.wgate", 1),
        ]
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()

        # Pre-compute expert mapping lookup ONCE (supports per-layer initial_placement).
        expert_lookup = build_deepseek_v4_expert_mapping_lookup(
            self,
            self.layers,
            self.start_layer,
            self.end_layer,
            self.config.n_routed_experts,
        )

        # Block-FP8 shared experts: pad the intermediate up to the TP-uniform
        # block count so the standard loaders below slice it evenly (trailing
        # ranks land on the zero pad). SP / unquantized ones need no padding.
        pad_shared_expert = (
            getattr(self.quant_config, "weight_block_size", None) is not None
            and not self.use_sequence_parallel
        )

        for name, loaded_weight in weights:
            if ".shared_experts." in name:
                if is_pp_missing_parameter(name, self):
                    continue
                experts = self.layers[extract_layer_index(name)].ffn.experts
                if getattr(experts, "has_fused_shared_experts", False):
                    loaded_params.add(
                        experts.load_shared_expert_weight(name, loaded_weight)
                    )
                    continue
            if pad_shared_expert and ".shared_experts." in name:
                loaded_weight = self._pad_shared_expert_weight(
                    self.quant_config, name, loaded_weight
                )
            for param_name, weight_name, shard_id in stacked_params_mapping:
                # Skip non-stacked layers and experts (experts handled below).
                if ".experts." in name:
                    continue
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)

                if is_pp_missing_parameter(name, self):
                    break
                if name not in params_dict:
                    head, _, leaf = name.rpartition(".")
                    suffixed = f"{head}.base_layer.{leaf}"
                    if suffixed in params_dict:
                        name = suffixed
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(name)
                break
            else:
                if ".experts." in name:
                    # E8M0 scales are stored as float8_e8m0fnu in
                    # checkpoints but the MoE param is uint8. copy_()
                    # would do a numeric conversion (e.g. 2^-7 → 0),
                    # destroying the raw exponent bytes.
                    if (
                        "weight_scale" in name
                        and loaded_weight.dtype == torch.float8_e8m0fnu
                    ):
                        loaded_weight = loaded_weight.view(torch.uint8)
                    name_mapped = None
                    for (
                        param_name,
                        weight_name,
                        expert_id,
                        expert_shard_id,
                    ) in expert_lookup(name):
                        if weight_name not in name:
                            continue
                        candidate_name = name.replace(weight_name, param_name)
                        if is_pp_missing_parameter(candidate_name, self):
                            continue
                        name_mapped = candidate_name
                        param = params_dict[candidate_name]
                        # Load into every local replica slot assigned to this
                        # logical expert (e.g. under a custom initial_placement).
                        weight_loader = typing.cast(
                            Callable[..., bool], param.weight_loader
                        )
                        weight_loader(
                            param,
                            loaded_weight,
                            candidate_name,
                            shard_id=expert_shard_id,
                            expert_id=expert_id,
                            return_success=True,
                        )
                    if name_mapped is not None:
                        loaded_params.add(name_mapped)
                    continue
                else:
                    if is_pp_missing_parameter(name, self):
                        continue
                    # Non-LoRA params on a LoRA-wrapped module live at
                    # ``<head>.base_layer.<leaf>``; the checkpoint is plain.
                    if name not in params_dict:
                        head, _, leaf = name.rpartition(".")
                        suffixed = f"{head}.base_layer.{leaf}"
                        if suffixed in params_dict:
                            name = suffixed
                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
                    loaded_params.add(name)
                    continue

        return loaded_params

    @staticmethod
    def _pad_shared_expert_weight(
        quant_config: QuantizationConfig | None,
        name: str,
        loaded_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-pad a block-FP8 shared-expert weight/scale on its intermediate
        axis so the standard TP loaders split it into even, block-aligned shards
        (trailing ranks get the zero pad). gate (w1)/up (w3) [I, H] pad dim 0;
        down (w2 -> down_proj) [H, I] pads dim 1.
        """
        block_size = getattr(quant_config, "weight_block_size", None)
        assert block_size is not None
        # Round the intermediate axis up to a whole number of TP shards. The axis
        # is in elements for weights (step = block) and in blocks for scales.
        step = 1 if name.endswith("weight_scale_inv") else block_size[0]
        dim = 1 if ".down_proj." in name else 0
        mult = get_tensor_model_parallel_world_size() * step
        pad = cdiv(loaded_weight.shape[dim], mult) * mult - loaded_weight.shape[dim]
        if pad == 0:
            return loaded_weight
        pad_shape = list(loaded_weight.shape)
        pad_shape[dim] = pad
        return torch.cat([loaded_weight, loaded_weight.new_zeros(pad_shape)], dim=dim)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        first_layer = next(iter(islice(self.layers, self.start_layer, self.end_layer)))
        if first_layer.ffn.use_native_mega_moe:
            return make_deepseek_v4_expert_params_mapping(self.config.n_routed_experts)
        # Params for weights, fp8 weight scales, fp8 activation scales
        # (param_name, weight_name, expert_id, shard_id)
        return fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="w1",
            ckpt_down_proj_name="w2",
            ckpt_up_proj_name="w3",
            num_experts=self.config.n_routed_experts,
            num_redundant_experts=first_layer.ffn.n_redundant_experts,
        )

    def finalize_mhc_broadcast_weights(self) -> None:
        if not get_pp_group().is_first_rank or self.start_layer >= self.end_layer:
            return
        layer = self.layers[self.start_layer]
        if isinstance(layer, DeepseekV4DecoderLayer):
            broadcast = (
                layer.hc_attn_fn.detach()
                .view(-1, layer.hc_mult, layer.hidden_size)
                .sum(dim=1)
            )
            if layer.hc_attn_fn_broadcast is None:
                layer.hc_attn_fn_broadcast = broadcast
            else:
                layer.hc_attn_fn_broadcast.copy_(broadcast)


def _make_deepseek_v4_weights_mapper(expert_dtype: str) -> WeightsMapper:
    if expert_dtype == "fp4":
        # MXFP4 experts use Mxfp4MoEMethod, which registers scales as
        # ``w{1,2,3}_weight_scale`` (no _inv suffix). FP8 linear and
        # shared experts use Fp8LinearMethod's block scales, which
        # register as ``weight_scale_inv``.
        scale_regex = {
            # ``.base_layer.``-namespace variant (LoRA-wrapped experts).
            re.compile(
                r"(\.experts\.\d+\.w[123]\.base_layer)\.scale$"
            ): r"\1.weight_scale",
            re.compile(r"(\.experts\.\d+\.w[123])\.scale$"): r"\1.weight_scale",
            re.compile(r"\.scale$"): ".weight_scale_inv",
        }
    else:
        # FP8 experts use Fp8MoEMethod (block_quant=True), which registers
        # scales as ``w{13,2}_weight_scale_inv``. Map all ``.scale`` keys
        # there.
        scale_regex = {
            # ``.base_layer.``-namespace variant of the above.
            re.compile(
                r"(\.experts\.\d+\.w[123]\.base_layer)\.scale$"
            ): r"\1.weight_scale_inv",
            re.compile(r"\.scale$"): ".weight_scale_inv",
        }
    return WeightsMapper(
        orig_to_new_prefix={
            "layers.": "model.layers.",
            "embed.": "model.embed.",
            "norm.": "model.norm.",
            "hc_head": "model.hc_head",
            "mtp.": "model.mtp.",
        },
        orig_to_new_regex=scale_regex,
        orig_to_new_suffix={
            "head.weight": "lm_head.weight",
            "embed.weight": "embed_tokens.weight",
            ".ffn.gate.bias": ".ffn.gate.e_score_correction_bias",
        },
        orig_to_new_substr={
            ".shared_experts.w2": ".shared_experts.down_proj",
            "mtp.": None,
        },
    )


class DeepseekV4MixtureOfExperts(MixtureOfExperts):
    moe_mlp_layers: list["DeepseekV4MoE"]

    def extract_moe_parameters(self, example_moe: "DeepseekV4MoE | None") -> None:
        if example_moe is None:
            self.num_moe_layers = 0
            self.num_expert_groups = 0
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_routed_experts = 0
            self.num_shared_experts = 0
            self.num_redundant_experts = 0
            return
        self.num_logical_experts = example_moe.n_logical_experts
        self.num_physical_experts = example_moe.n_physical_experts
        self.num_local_physical_experts = example_moe.n_local_physical_experts
        self.num_routed_experts = example_moe.n_routed_experts
        self.num_shared_experts = example_moe.n_shared_experts
        self.num_redundant_experts = example_moe.n_redundant_experts

    def initial_physical_to_logical_map(self) -> torch.Tensor | None:
        """The EPLB initial placement (`EPLBConfig.initial_placement`) the MoE
        layers loaded their weights in, or None for the default placement."""
        raw_rows: list[np.ndarray | None] = [
            getattr(moe, "phys2log", None) for moe in self.moe_mlp_layers
        ]
        rows = [r for r in raw_rows if r is not None]
        if not rows:
            return None
        assert len(rows) == len(raw_rows)
        return torch.from_numpy(np.stack(rows))

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for moe in self.moe_mlp_layers:
            moe.n_local_physical_experts = num_local_physical_experts
            moe.n_physical_experts = num_physical_experts
            moe.n_redundant_experts = self.num_redundant_experts
            moe.experts.update_expert_map()


class DeepseekV4ForCausalLM(
    nn.Module,
    SupportsPP,
    SupportsEagle3,
    SupportsLoRA,
    DeepseekV4MixtureOfExperts,
):
    model_cls = DeepseekV4Model
    # MegaMoE routing reads token ids on every PP stage.
    requires_raw_input_tokens = True

    # Default mapper assumes the original FP4-expert checkpoint layout.
    # Overridden per-instance in __init__ when expert_dtype != "fp4".
    hf_to_vllm_mapper = _make_deepseek_v4_weights_mapper("fp4")

    packed_modules_mapping = {
        "gate_up_proj": ["w1", "w3"],
        "fused_wqa_wkv": ["wq_a", "wkv"],
        "fused_wkv_wgate": ["wkv", "wgate"],
    }

    # The MTP draft head is not LoRA-adapted.
    lora_skip_prefixes = ["mtp."]

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        config = vllm_config.model_config.hf_config
        self.config = config
        expert_dtype = getattr(config, "expert_dtype", "fp4")
        if expert_dtype != "fp4":
            self.hf_to_vllm_mapper = _make_deepseek_v4_weights_mapper(expert_dtype)

        self.model = self.model_cls(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (  # type: ignore[method-assign]
            self.model.make_empty_intermediate_tensors
        )

        self.set_moe_parameters()

    def set_moe_parameters(self) -> None:
        collect_moe_layers(
            self,
            self.model.layers,
            self.config,
            decoder_layer_type=DeepseekV4DecoderLayer,
            moe_type=DeepseekV4MoE,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        return logits

    def compute_logits_local(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        hidden_states = self.model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )
        return hidden_states

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        """Pre-hc_head residual stream buffer (max_num_batched_tokens,
        hc_mult * hidden_size) for the MTP draft model. Populated by
        forward(); valid after each target step."""
        return getattr(self.model, "_mtp_hidden_buffer", None)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

    def process_weights_after_loading(self) -> None:
        self.model.finalize_mhc_broadcast_weights()

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.model.get_expert_mapping()
