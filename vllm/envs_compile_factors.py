# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile-cache classification of the environment variables the fork reads.

`vllm.envs.compile_factors` keys the torch.compile cache (and, through
`weight_snapshot_key.env_identity`, processed-weight snapshots). Every env var
that this fork reads and upstream vLLM does not is declared here, with the
reason, either as a compile factor (it can change a compiled graph, a kernel
baked into it, or processed weights) or as not one (it provably cannot).
Unregistered compile factors are hashed by name. When in doubt, a variable is
a compile factor: a missing factor reuses a wrong cache, an extra one only
recompiles. `tests/test_envs_compile_factors.py` fails on a fork env var read
in `vllm/` without a declaration here.
"""

from vllm.envs import KIMI_AKR_SUB_SWITCHES

COMPILE_FACTORS: dict[str, str] = {
    # DeepSeek-V4.1 model paths.
    "VLLM_DSV41_TOKEN_PARALLEL": "Token-parallel decoder layers and their "
    "process groups: changes layer construction and forward.",
    "VLLM_DSV41_TOKEN_PARALLEL_MIN_TOKENS": "Row count from which token-parallel "
    "layers shard their rows: a branch in the decoder layer forward.",
    "VLLM_DSV41_MXFP8_KV": "MXFP8 KV cache record and the sparse MLA backend "
    "it selects.",
    "VLLM_DSV41_MHC_INPLACE_RESIDUAL": "Updates the 4-stream mHC residual "
    "buffer in place inside CuTe DSL PostCollapse.",
    "VLLM_DSV41_MHC_FUSE_MXFP8": "Fuses MXFP8 activation quantization into "
    "SM12x CuTe DSL PostCollapse.",
    "VLLM_DSV41_BOUNDARY_DECODER_DENSE_CG_SIZES": "Adds dense boundary decoder "
    "CUDA graph capture sizes for DeepSeek-V4.1.",
    "VLLM_DSV41_BOUNDARY_DECODER_LOCAL_PAD": "Uses local-rank boundary decoder "
    "CUDA graph padding on TP=1 FlashInfer RDMA EP.",
    "VLLM_DSV41_ENGRAM_SHARD_WKV": "Shards the Engram `wkv` projection across "
    "TP ranks: changes layer construction.",
    "VLLM_ENGRAM_PREFETCH_MAX_CTAS": "Launch width of the Engram lookup kernel.",
    "VLLM_ENGRAM_PREFETCH_BLOCK_R": "Per-CTA row tile size for background "
    "host-offloaded Engram lookups.",
    "VLLM_ENGRAM_LOW_M_MLP_OPT": "Adaptive low-M block_r and CTA cap for SM120 "
    "background host-offloaded Engram lookups.",
    "VLLM_ENGRAM_SORT_MIN_ROWS": "Row threshold from which host-offloaded "
    "Engram lookups sort indices before gather.",
    "VLLM_ENGRAM_DEFER_MIN_TOKENS": "Minimum prefill token count to defer late "
    "Engram prefetch to max(start_layer + 2, lid - 2) entry.",
    "VLLM_SPARSE_INDEXER_TP_SPLIT": "TP-split sparse attention indexer: changes "
    "indexer construction and decode.",
    "VLLM_SPARSE_MLA_SM120_DECODE_CHUNK": "Row chunking of the SM120 sparse MLA "
    "decode kernel.",
    "VLLM_DCP_MIXED_PREFILL_GATHER": "DCP gather for mixed prefill batches in "
    "the sparse MLA metadata builder; kept as a factor conservatively.",
    # MoE and its weights.
    "VLLM_SP_MOE_WITHOUT_DP": "Sequence-parallel MoE without DP "
    "(`ParallelConfig.use_sequence_parallel_moe`): changes the MoE forward.",
    "VLLM_HUMMING_MOE_PAD_N": "Pads Humming MoE weights and the MXFP4 hidden "
    "and intermediate sizes: changes tensor shapes and processed weights.",
    "VLLM_MOE_L2_PREFETCH": "L2 prefetch in the modular MoE kernel.",
    "VLLM_MOE_SHARED_EXPERT_OVERLAP_TAIL_COMBINE": "Defers shared_experts in "
    "run_chunk_pipeline to overlap with the final RDMA combine window.",
    "VLLM_DEEPEP_V2_DISPATCH_DTYPE": "Dtype of DeepEP v2 dispatch payloads.",
    "VLLM_FLASHINFER_RDMA_DISPATCH_DTYPE": "Dtype of RDMA MoE dispatch payloads: "
    "changes the prepare path and its tensors.",
    "VLLM_FLASHINFER_RDMA_COMBINE_DTYPE": "Dtype of RDMA MoE combine payloads.",
    "VLLM_FLASHINFER_RDMA_COMM_MODE": "RDMA MoE communication mode: selects the "
    "prepare/finalize path.",
    "VLLM_FLASHINFER_RDMA_DISPATCH_MODE": "RDMA MoE dispatch mode.",
    "VLLM_FLASHINFER_RDMA_COMBINE_MODE": "RDMA MoE combine mode.",
    "VLLM_FLASHINFER_MOE_EP_NOSYNC_UNIFIED": "Enables unified P+D hybrid "
    "FlashInfer SM120 cake+nosync MegaMoE on routed experts.",
    "VLLM_FLASHINFER_MOE_EP_NOSYNC_MAX_TOKENS": "Per-rank token threshold for "
    "the nosync sublayer in unified hybrid MegaMoE mode.",
    "VLLM_FLASHINFER_MOE_EP_NOSYNC_CAKE_MAX_ROWS": "Per-rank workspace row "
    "capacity of the cake base kernel in unified hybrid MegaMoE mode.",
    "VLLM_FLASHINFER_MOE_EP_NOSYNC_CAKE_RETURN_CODEC": "Return codec of the "
    "cake base kernel in unified hybrid MegaMoE mode.",
    "VLLM_FLASHINFER_MOE_EP_NOSYNC_CAKE_TRANSPORT_TABLE": "Transport table "
    "policy of the cake base kernel in unified hybrid MegaMoE mode.",
    "VLLM_FLASHINFER_RDMA_DISPATCH_NUM_SMS": "SMs of the RDMA MoE dispatch "
    "kernels; also sizes the expert pipeline.",
    "VLLM_FLASHINFER_RDMA_COMBINE_NUM_SMS": "SMs of the RDMA MoE combine "
    "kernels; also sizes the expert pipeline.",
    "VLLM_FLASHINFER_RDMA_DISPATCH_NUM_CONTEXTS": "RDMA contexts of the "
    "dispatch, part of the all-to-all configuration the MoE path is built "
    "with; kept as a factor conservatively.",
    "VLLM_FLASHINFER_RDMA_COMBINE_NUM_CONTEXTS": "RDMA contexts of the combine, "
    "part of the all-to-all configuration the MoE path is built with; kept as "
    "a factor conservatively.",
    "VLLM_FLASHINFER_RDMA_COMBINE_REDUCTION": "Where the RDMA combine reduces: "
    "changes the finalize path.",
    "VLLM_FLASHINFER_RDMA_NVFP4_GLOBAL_SCALE": "Global scale of NVFP4 dispatch: "
    "changes the quantization of dispatched activations.",
    "VLLM_FLASHINFER_RDMA_MAX_CHUNK_TOKENS": "Chunk size of the RDMA MoE "
    "pipeline: changes buffer shapes and chunking.",
    "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE": "Expert pipeline of the RDMA MoE "
    "path, and the EPLB placement it implies.",
    "VLLM_FLASHINFER_RDMA_LOW_M_SINGLE_WAVE_MAX_TOKENS": "Token threshold for "
    "the 1-wave monolithic RDMA bypass inside expert-pipeline mode.",
    "VLLM_FLASHINFER_RDMA_LOW_M_SMS": "Dispatch/combine SM budget for the "
    "low-M 1-wave monolithic RDMA bypass handle.",
    "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_GREEN_CTX": "Hardware Green Context "
    "SM split of the RDMA expert pipeline.",
    "VLLM_DSV41_ENGRAM_CG_COMPUTE_AUX_STREAM": "Routes Engram host prefetch "
    "onto the pre-created compute Green Context aux stream during CUDA Graph "
    "capture.",
    "VLLM_DSV41_ENGRAM_CG_WKV_OVERLAP": "Overlaps next-layer Engram.wkv "
    "(non-persistent cuBLASLt) with L00/L13 expert-pipeline C1 inside CUDA "
    "Graphs.",
    "VLLM_MXFP8_CUBLAS_UNALIGNED_M": "Allows cuBLASLt MXFP8 GEMMs on unaligned "
    "M % 16 != 0 via zero-copy padding and 128-row tile splitting.",
    "VLLM_MXFP8_CUBLAS_M16_ZEROPAD": "Eliminates cuBLASLt MXFP8 unaligned-M tail "
    "splits via localized 16-row zero-padding at producers.",
    "VLLM_MXFP8_CUBLAS_IN_CUDAGRAPH": "Allows warmed and cached cuBLASLt MXFP8 "
    "GEMMs and prefill post-GEMM quant kernels inside CUDA Graph capture.",
    "VLLM_SM120_MXFP8_FLASHINFER_B12X_HYBRID": "Routes SM12x "
    "FlashInferCutlassMxfp8LinearKernel through FlashInfer's b12x_cutlass "
    "hybrid backend (narrow-N + atomic-BF16 split-K b12x at low M, CUTLASS "
    "above max_m).",
    "VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE": "Allows SM12x "
    "FlashInferCutlassMxfp8LinearKernel layers to consume pre-quantized "
    "F8_128x4 swizzled MXFP8 activations across Kimi-K3 and MLA fusion sites.",
    "VLLM_SM120_DEFER_COMBINE_CUBLAS_MXFP8": "Routes SM12x C(last)-concurrent "
    "deferred combine GEMMs through non-persistent cuBLASLt (zero-copy for "
    "both FlashInferCutlassMxfp8LinearKernel and B12xMxfp8LinearKernel) so "
    "they co-reside on the 156 free SMs alongside 32-SM GreenCtx C(last).",
    "VLLM_SM120_SITU_MXFP8_ALLOW_SMALL_M": "Unlocks SM12x fused SituAndMul "
    "and KimiMoE shared F8_128x4 swizzled MXFP8 quantization at small M "
    "(<= SM12X_DECODE_GEMV.max_rows) whenever downstream linears do not "
    "dispatch to SM12X_DECODE_GEMV.",
    "VLLM_TP8_FUSED_WO_A_MXFP8": "Fuses single-group (Pure-TP8) wo_a -> wo_b "
    "MXFP8 activation handoff in DeepSeek-V4.1 o_proj.",
    "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_SPLIT_C1": "Controls split vs "
    "monolithic C1 combine in the RDMA expert pipeline.",
    "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ACCUMULATE_SHARED": "Accumulates "
    "routed outputs directly into shared_experts output in the RDMA expert "
    "pipeline.",
    "VLLM_DSV41_MHC_ASYNC_POST_FIRST": "Runs mHC PostCollapse before "
    "side-stream mhc_coefficients(has_post=False).",
    "VLLM_DSV41_MHC_ASYNC_POST_FIRST_MIN_ROWS": "Row-count threshold below "
    "which non-deferred side-stream mHC runs PostCollapse and "
    "mhc_coefficients concurrently.",
    "VLLM_DSV41_MHC_SIDE_MAX_M_TILES": "Caps side-stream mHC CoefficientsMma "
    "row-tile parallelism.",
    "VLLM_DSV41_MHC_DEFER_TO_EXPERT_PIPELINE": "Defers Attn->FFN mHC "
    "coefficients into the RDMA expert pipeline D0 idle window.",
    "VLLM_FLASHINFER_RDMA_PIPELINE_FULL_SMS": "SM split of the RDMA expert pipeline.",
    "VLLM_FLASHINFER_RDMA_PIPELINE_OVERLAP_SMS": "SM split of the RDMA expert "
    "pipeline.",
    "VLLM_FLASHINFER_RDMA_PIPELINE_MOE_SMS": "SM split of the RDMA expert pipeline.",
    "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_WAVES": "Number of expert waves in the RDMA "
    "expert pipeline and EPLB wave balancing.",
    "VLLM_FLASHINFER_RDMA_PIPELINE_DISPATCH_SMS": "Dispatch SM budget of the RDMA "
    "expert pipeline.",
    "VLLM_FLASHINFER_RDMA_PIPELINE_COMBINE_SMS": "Overlapped combine SM budget of the "
    "RDMA expert pipeline.",
    "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_DISJOINT_COMM_GREEN_CTX": "Partitions "
    "the RDMA expert pipeline comm Green Context into disjoint dispatch and "
    "combine hardware Green Contexts for N>=3 full-duplex overlap.",
    "VLLM_FLASHINFER_RDMA_UNCHAIN_COMBINE": "Unchains RDMA expert-pipeline combine waves "
    "with per-wave BF16 staging buffers and 1-kernel reduction.",
    "VLLM_FLASHINFER_RDMA_DRAFT_EXPERT_PIPELINE": "Enables uneven/2-wave RDMA expert "
    "pipeline for Draft 3L (DSpark) and non-divisible local expert counts.",
    "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ALLOW_UNEVEN": "Allows uneven target-layer "
    "RDMA expert-pipeline wave partitions (e.g. EP16 E=26 9+9+8 or E=27 14+13) "
    "matching VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_WAVES in RDMA and EPLB.",
    "VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS": "Splits shared_experts into "
    "w13 (W0 dispatch overlap) and w2 (tail-wave C_last combine overlap) "
    "inside the RDMA expert pipeline.",
    "VLLM_FLASHINFER_RDMA_SPLIT_SHARED_W2_ON_MOE_STREAM": "Runs split "
    "shared_experts Phase 2 (w2) on compute GreenCtx moe_stream FIFO after "
    "MoE(N-1) when C(last) executes on a comm stream.",
    "VLLM_FLASHINFER_RDMA_1WAVE_SPLIT_SHARED_COMBINE": "Splits shared_experts "
    "into Phase 1 (w13+act overlapped with dispatch) and Phase 2 (down_proj "
    "overlapped with comm-stream combine) in 1-Wave monolithic FlashInfer "
    "RDMA decode without cutting routed_experts or dense GEMM SMs.",
    "VLLM_FLASHINFER_RDMA_1WAVE_SHARED_OVERLAP_MODE": "Selects 1-Wave "
    "monolithic FlashInfer RDMA shared-expert overlap schedule (combine-only, "
    "split, hook_split, or hook_combine) with support for TP-sharded "
    "sequence-parallel shared experts.",
    "VLLM_FLASHINFER_RDMA_1WAVE_DISPATCH_SMS": "Dispatch SM budget for 1-Wave "
    "monolithic FlashInfer RDMA split shared-expert overlap.",
    "VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_SMS": "Combine SM budget for 1-Wave "
    "monolithic FlashInfer RDMA split-shared-combine overlap.",
    "VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_GREEN_CTX": "Routes 1-Wave monolithic "
    "FlashInfer RDMA split-shared combine onto a comm-only hardware Green "
    "Context while keeping dispatch and compute on full primary SMs.",
    "VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS": "D28-B SM budget for tail-wave C(last) RDMA "
    "combine on primary c_last_stream when overlapping shared_experts.w2 "
    "under DISJOINT_COMM_GREEN_CTX=1.",
    "VLLM_FLASHINFER_RDMA_PRE_ENGRAM_C_LAST_COMM_CTX": "Hardware-isolated comm "
    "GreenCtx routing for Pre-Engram layers' (L0/L13) tail-wave C(last) RDMA "
    "combine using a matching <=comb_ctx_sms handle.",
    "VLLM_FLASHINFER_RDMA_DISPATCH_BEFORE_SHARED": "Isolates low-M shared_experts onto compute "
    "GreenCtx moe_stream so D0 launches unblocked on comm GreenCtx.",
    "VLLM_FLASHINFER_RDMA_MAX_TOP_K": "Caps the top-k used to size compact "
    "RDMA dispatch buffers during graph capture.",
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE": "Chunked RDMA MoE pipeline.",
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SPLIT_SHARED": "Splits shared_experts "
    "in the cross-chunk RDMA pipeline into Phase 1 (gate_up+act overlapped "
    "with D(0)) and Phase 2 (down_proj overlapped with C(last)) while "
    "preserving deferred C(last) overlap on multi-chunk batches.",
    "VLLM_FLASHINFER_RDMA_HYBRID_CHUNK_PIPELINE": "Hybrid RDMA MoE pipeline: "
    "2-wave expert pipeline for decode and full-E cross-chunk pipeline "
    "for multi-chunk prefill.",
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_COMM_SMS": "SM split of the chunked "
    "RDMA MoE pipeline.",
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MOE_SMS": "SM split of the chunked "
    "RDMA MoE pipeline.",
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FULL_DUPLEX": "Full-duplex chunked RDMA "
    "MoE pipeline.",
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_GREEN_CTX": "Hardware Green Context SM "
    "split of the chunked RDMA MoE pipeline.",
    "VLLM_FLASHINFER_RDMA_DEFER_LAST_COMBINE": "Defers the last chunk's combine "
    "in the chunked RDMA MoE pipeline.",
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SINGLE_CHUNK": "Routes single-chunk batches through "
    "the RDMA chunk pipeline side-stream path.",
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_ADAPTIVE_CHUNKS": "D26-C adaptive 128-aligned "
    "balanced chunk splitting in the RDMA chunk pipeline.",
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_TARGET_CHUNKS": "Target chunk count for D26-C "
    "adaptive RDMA chunk splitting.",
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MIN_SPLIT_TOKENS": "Minimum DP-max batch tokens "
    "for D26-C adaptive RDMA chunk splitting.",
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MIN_CHUNK_TOKENS": "Minimum per-chunk token floor "
    "for D26-C adaptive RDMA chunk splitting.",
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SPLIT_W2_MIN_TOKENS": "Chunk-size threshold gating "
    "split_w2 full-SM promotion in the RDMA chunk pipeline.",
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_DISJOINT_GREEN_CTX": "Enables 3-way hardware-disjoint "
    "GreenCtx (disp + comb + compute) for full-duplex RDMA chunk pipeline.",
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FIRST_CHUNK_RATIO": "Opt-in asymmetric "
    "chunk-0 shrink ratio (fraction of uniform chunk size) in the RDMA chunk "
    "pipeline.",
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FIRST_CHUNK_MAX_TOKENS": "Opt-in "
    "asymmetric chunk-0 token upper bound (128-aligned) in the RDMA chunk "
    "pipeline.",
    "VLLM_FLASHINFER_RDMA_COMPACT_PREFILL_DISPATCH": "Enables compact 2D RDMA dispatch "
    "outputs and Humming GROUPED_CONTIGUOUS workspaces for chunk-pipelined "
    "EP prefill.",
    "VLLM_FLASHINFER_RDMA_COMBINE_MICRO": "Selects FlashInfer SM120 planned NVFP4 "
    "combine micro-kernel mode (off, auto, all/w01, chunk4, w01_chunk8, "
    "force_chunk8) captured in RDMA MoE graphs.",
    "VLLM_FLASHINFER_RDMA_LSA_P2P": "Selects FlashInfer SM120 NCCL LSA P2P transport "
    "domain (off, intra, same_numa, same_switch, all/hybrid) for RDMA MoE buffers.",
    "VLLM_FLASHINFER_RDMA_LSA_FAST_COPY": "Enables FlashInfer D27 full-CTA LSA P2P "
    "copy and RDMA-first hybrid EP16/EP24 combine scheduling.",
    "VLLM_FLASHINFER_RDMA_LSA_MAX_LOCAL_PEERS": "Symmetric degree cap on local LSA P2P "
    "peers per rank in FlashInfer RDMA buffers to guard against cross-switch cliffs.",
    "VLLM_FLASHINFER_RDMA_GIN": "Bridges opt-in FlashInfer RDMA GIN optimization "
    "level to FLASHINFER_RDMA_GIN for RDMA MoE buffers.",
    "VLLM_DSV41_OVERLAP_QKV_COMBINE": "Overlaps next-layer mHC and QKV head "
    "projections with the deferred last chunk RDMA combine.",
    "VLLM_D16_C_LAST_L2_PREFETCH": "Gates SM120 Mode-1 TMA L2 attention weight "
    "prefetch during C(last) overlap (default enabled; 0 skips launch).",
    "VLLM_L2_PREFETCH_BLOCK_KB": "Per-CTA TMA bulk L2 prefetch block "
    "size in KiB (default 2048 KiB = 32 chunks, 1 warp).",
    "VLLM_DSV41_L2_PREFETCH_STREAM": "CG-safe side-stream offload for "
    "Mode-1 TMA L2 attention weight prefetch.",
    "VLLM_DSV41_L2_PREFETCH_MAX_ROWS": "Row threshold for SM120 TP8 decode "
    "LayerWeightPrefetch during boundary all-reduces.",
    "VLLM_DSV41_FAST_QROPE_FOOTER": "Vectorized 2D Q-RoPE and exact IEEE-754 "
    "MXFP8 footer KV insert kernel.",
    "VLLM_DSV41_QROPE_PREFILL_EVICT": "Streaming evict_first policy for large-M "
    "Prefill Q in D16 Q-RoPE footer kernel.",
    "VLLM_SM120_BF16_LMHEAD": "Pure-BF16 SM120 lm_head dispatch (NN cuBLASLt / "
    "CuTe-DSL Persistent TMA; zero quantization).",
    "VLLM_SM120_BF16_LMHEAD_AUTOTUNE": "Timed cuBLASLt autotune for pure-BF16 SM120 lm_head.",
    "VLLM_SM120_BF16_LMHEAD_REPLACE_WEIGHT": "Replaces untied lm_head weight with NN view.",
    "VLLM_SM120_GATE_GEMM": "SM120 CuTe-DSL Persistent TMA Turnstile "
    "Split-K (or pinned cuBLASLt) BF16 router gate GEMM.",
    "VLLM_SM120_GATE_GEMM_ZERO_ELIM": "In-kernel split-K output zero-elimination "
    "for SM120 atomic-FP32 gate GEMM (eliminates separate _zero_k launch).",
    "VLLM_SM120_GATE_GEMM_MIN_M": "Minimum token count for D18 SM120 gate GEMM.",
    "VLLM_SM120_GATE_GEMM_AUTOTUNE": "Timed cuBLASLt autotune for D18 gate GEMM.",
    "VLLM_SM120_GATE_GEMM_AUX": "Also route _LowBatchReplicatedLinear above "
    "ll_bf16 range through D18 SM120 gate GEMM.",
    "VLLM_SM120_GATE_GEMM_CONFIG": "Optional tile/split-K override for D18 gate GEMM.",
    "VLLM_SM120_GATE_GEMM_MAX_DECODE_M": "Upper Decode token bound for D18 SM120 gate "
    "GEMM (D19_P1_D18_UNIFIED_GATES_V1).",
    "VLLM_SM120_GATE_GEMM_MIN_PREFILL_M": "Lower Prefill token bound for D18 SM120 "
    "gate GEMM.",
    "VLLM_HUMMING_FUSED_W13_SILU_MXFP8": "D18 Humming W13 fused SiLU*Mul+MXFP8 "
    "epilogue mode.",
    "VLLM_HUMMING_FUSED_W13_AUTO_GATE": "Automatic regime gating for D18 Humming "
    "W13 fused epilogue.",
    "VLLM_HUMMING_FUSED_W13_SILU_MXFP8_MAX_M": (
        "Inclusive single-wave valid_shape_m ceiling for "
        "VLLM_HUMMING_FUSED_W13_SILU_MXFP8=auto on EP>1."
    ),
    "VLLM_HUMMING_MASKED_TUNE": "D21-1 SM120 Humming GROUPED_MASKED Track 1A + "
    "Prefill tile/stage refinement.",
    "VLLM_HUMMING_MASKED_PREFILL_2CTA": (
        "D22 SM120 Humming large-E GROUPED_MASKED / "
        "GROUPED_CONTIGUOUS Prefill 2-CTA/SM tma_c=False override."
    ),
    "VLLM_HUMMING_MASKED_LOW_M_OPT": (
        "Opt-in SM120 Humming GROUPED_MASKED low-M narrow-BN 2-CTA/SM override."
    ),
    "VLLM_HUMMING_MASKED_LOW_M_MAX_M": (
        "Inclusive valid_shape_m ceiling for VLLM_HUMMING_MASKED_LOW_M_OPT."
    ),
    "VLLM_HUMMING_MASKED_PDL": (
        "TMA-C-safe PDL launch enablement on monolithic Humming GROUPED_MASKED "
        "/ GROUPED_CONTIGUOUS W2 kernels."
    ),
    "VLLM_DSV41_MHC_POST_V2_PREFETCH": "D21-2 SM120 mHC PostCollapseV2Prefetch, StatsFinishV2, "
    "Prefill in-place residual and chunk=1024.",
    "VLLM_DSV41_TP_FAST_ROUTING": "D22 SM120 PDL-chained FastTopk + FastAlign for "
    "Pure-TP8 decode up to 256 rows.",
    "VLLM_DSV41_TP_FAST_ROUTING_FUSED": "Single-CTA fused FusedTopkAlign CuTe DSL "
    "routing+alignment for Pure-TP8 SM120 decode.",
    "VLLM_DSV41_TP_FAST_ROUTING_FUSED_MAX_ROWS": "Inclusive row ceiling for "
    "single-CTA FusedTopkAlign before falling back to multi-CTA FastTopk+FastAlign.",
    "VLLM_DSV41_MHC_POST_V2_PREFETCH_FULL_M": "D23 SM120 mHC PostCollapseV2Prefetch full-M + write_aux "
    "Decode dispatch and Prefill Engram in-place residual.",
    "VLLM_DSV41_MHC_POST_CUTE": "D24 SM120 CuTe DSL PostOnlyV2Prefetch "
    "replacement for standalone mhc_post_tilelang boundaries.",
    "VLLM_DSV41_FUSED_FINAL_MHC_NORM": "D28-B SM120 CuTe DSL single-kernel "
    "final mhc_post + hc_collapse + RMSNorm fusion without residual_out write.",
    "VLLM_DSV41_FUSE_WAVE_COMBINE_MHC": "SM120 CuTe DSL fusion of RDMA "
    "wave-combine / split-shared-experts BF16 add directly into downstream "
    "mHC post-mix kernels (eliminates _add_wave_combine_outputs_kernel).",
    "VLLM_DSV41_FUSE_AGRS_SHARED_MHC": "Extends SM120 CuTe DSL mHC extra-add "
    "fusion to AG/RS async MoE pipeline shared_out (including split-overlap "
    "prefill ready_rows > 0).",
    "VLLM_DSV41_FUSED_AR_POST_COLLAPSE": "SM120 TP8 fused FlashInfer Lamport "
    "4+4 AllReduce[_MoE] + mHC PostCollapse + RMSNorm on DeepSeek-V4.1 "
    "boundaries.",
    "VLLM_DSV41_PREFILL_MHC_PRENORM": "D26-A SM120 Prefill mHC fused "
    "PostPrenormFusedMma + CollapseNormStatsFinish / PDL BF16-MMA prenorm mode.",
    "VLLM_DSV41_PREFILL_MHC_M_TILES": "Optional row-tile override for D26-A "
    "SM120 Prefill mHC prenorm kernels.",
    "VLLM_DSV41_PREFILL_MHC_COLLAPSE_OPT": "SM120 Prefill mHC fused kernel "
    "micro-optimizations (store_u32 scale packing, min_blocks=4, late PDL).",
    "VLLM_DSV41_PREFILL_MHC_BALANCED_CHUNK": "Balanced 128-aligned chunk "
    "sizing up to FUSED_MAX_ROWS for SM120 fused prefill mHC.",
    "VLLM_DSV41_PREFILL_MHC_FUSED_MAX_ROWS": "Row ceiling (1024..2048, "
    "128-aligned) per SM120 fused prefill mHC launch.",
    "VLLM_DSV41_REPLAY_DIRECT_SCATTER": "Direct in-place scatter into "
    "DecoderReplayLayers._break_outputs inside PIECEWISE graph breaks.",
    "VLLM_PREFILL_POST_GEMM_QUANT": "D26-B SM120 Prefill post-GEMM quantization "
    "and activation fusion (1-launch Q/KV norm+quant, contiguous inv-RoPE "
    "grouped quant, swizzled row quant, L2-striped shared gate_up+SiLU, and "
    "lowered OPT16 M16 zero-pad thresholds).",
    "VLLM_EPLB_NODE_LOCALITY": "D27-A node-locality-aware multi-node EPLB "
    "placement and static per-node local replica lookup tables in fused EPLB "
    "routing kernels.",
    "VLLM_EPLB_NODE_LOCALITY_SPILLOVER_PCT": "D27-A constexpr spillover percentage "
    "compiled into node-local EPLB Triton routing kernels.",
    "VLLM_EPLB_REPLICA_ROUTING": "Replica routing mode compiled into fused "
    "EPLB Triton routing kernels (legacy, rank_hash, atomic_rr).",
    "VLLM_DSPARK_VOCAB_SHARDED_VERIFY": "Pure-TP8 DSpark vocab-sharded verification, "
    "2-launch split-row top-p, and vocab-sharded DraftLogitsCache/Markov "
    "drafting: changes DraftLogitsCache layout and draft/target sampling paths.",
    "VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE": "Decode C(last) deferral with TMA L2 "
    "attention weight prefetch and row-split mHC/QKV overlap.",
    "VLLM_SPARSE_SWA_BATCH_METADATA": "Batched 2D Triton SWA metadata build and "
    "shared token-to-request mapping.",
    "VLLM_FLASHINFER_RDMA_DBO_COMM_STREAM": "Runs RDMA MoE communication on a "
    "DBO side stream.",
    "VLLM_DBO_GREEN_CTX": "Green-context communication streams under DBO: "
    "changes the streams the MoE prepare/finalize path uses.",
    "VLLM_COMM_GREEN_CTX_SMS": "SMs of the communication green context; sizes "
    "the RDMA MoE kernels.",
    # Collectives.
    "VLLM_TP_AG_RS_USE_FLASHINFER_PCIE_IPC": "FlashInfer PCIe IPC all-gather "
    "and reduce-scatter for TP: selects the collective implementation.",
    "VLLM_DP_AG_RS_USE_FLASHINFER_PCIE_IPC": "FlashInfer PCIe IPC all-gather "
    "and reduce-scatter for single-node TP=1 DP groups.",
    "VLLM_PCIE_DMA_MAX_MB": "Capacity of the PCIe DMA ring for TP collectives; "
    "kept as a factor conservatively.",
    "VLLM_AG_RS_PCIE_DMA_MIN_MB": "Size from which TP all-gather and "
    "reduce-scatter use the PCIe DMA ring; kept as a factor conservatively.",
    "VLLM_AG_RS_PCIE_DMA_MIN_KB": "KiB floor overriding "
    "VLLM_AG_RS_PCIE_DMA_MIN_MB for PCIe DMA ring AG/RS.",
    "VLLM_AG_PCIE_DMA_DBO_MIN_KB": "DMA ring floor for all-gathers under DBO; "
    "kept as a factor conservatively.",
    "VLLM_RS_PCIE_DMA_CODEC": "Codec of DMA-ring reduce-scatters: changes "
    "collective results.",
    "VLLM_AG_PCIE_DMA_CODEC": "Codec of DMA-ring all-gathers and Track C MoE "
    "dispatch compression: changes collective wire format and results.",
    "VLLM_PCIE_DMA_AR_CODEC": "Codec of DMA-ring all-reduces: changes "
    "collective results.",
    "VLLM_PCIE_DMA_PAD_NONUNIFORM_AG_RS": "Routes non-uniform dim-0 AG/RS "
    "through padded uniform PCIe DMA ring.",
    "VLLM_PCIE_DMA_PAD_NONUNIFORM_MAX_RATIO": "Max padding expansion ratio for "
    "VLLM_PCIE_DMA_PAD_NONUNIFORM_AG_RS.",
    "VLLM_PCIE_DMA_RAGGED_AG_RS": "Routes non-uniform dim-0 AG/RS through "
    "native ragged PCIe CE-DMA when supported by FlashInfer.",
    "VLLM_PCIE_AG_FUSED_PACK": "Opt-in single-launch vectorized int64 Triton "
    "pack/unpack kernels for multi-tensor PCIe all_gatherv.",
    "VLLM_AGRS_ASYNC_PIPELINE": "Async comm-stream overlap and 2-chunk token "
    "pipeline for allgather_reducescatter MoE (shared_experts || AG/RS, "
    "2-chunk AG/MoE/RS, and deferred RS(last) overlap).",
    "VLLM_AGRS_ASYNC_PIPELINE_MIN_SPLIT_TOKENS": "Minimum total gathered DP "
    "tokens to activate 2-chunk splitting in VLLM_AGRS_ASYNC_PIPELINE.",
    "VLLM_AGRS_ASYNC_PIPELINE_SPLIT_SHARED": "Controls shared_experts w13/w2 "
    "splitting (auto/always/off) inside VLLM_AGRS_ASYNC_PIPELINE.",
    # KV cache layout.
    "VLLM_DECOUPLE_SSM_KV_PAGES": "Separate SSM state pool: changes the KV "
    "cache layout and the block size default.",
    # Kimi K3 on ROCm.
    "VLLM_K3_FUSED_INDEXER_PREP": "Fused DSA indexer prep: changes indexer "
    "construction.",
    "VLLM_K3_KDA_FB_STRIDED": "Strided KDA forward/backward layout.",
    "VLLM_K3_LATENT_NORM_UP_PROJ": "Latent MoE norm before the up projection.",
    "VLLM_K3_SP_PREFILL": "Sequence-parallel prefill.",
    "VLLM_K3_SP_PREFILL_MIN_TOKENS": "Token count from which prefill runs "
    "sequence-parallel.",
    "VLLM_K3_SP_PREFILL_OPT_BARRIERS": "Barrier placement of sequence-parallel "
    "prefill.",
    "VLLM_ROCM_DSA_MULTISTREAM": "Multi-stream DSA attention.",
    "VLLM_KIMI_K3_ROUTER_OVERLAP_STREAM": "Runs the router on an overlap stream.",
    "VLLM_KIMI_K3_MLA_BMM_MXFP8": "SM120 grouped MXFP8 BMM for MLA W_UK_T / W_UV.",
    "VLLM_KIMI_K3_DSPARK_TP_MXFP8": "TP row-split + online MXFP8 for Kimi-K3 "
    "DSpark context projection.",
    "VLLM_KIMI_K3_RING_HOP_OVERLAP": "Eager flat-ring PCIe DMA ring-hop CE<->SM "
    "overlap for Kimi-K3 sequence-parallel attention.",
    "VLLM_KIMI_K3_DSA_AG_DIRECT_MXFP8": "Opt-in single-pass dual FP4->(MXFP8+BF16) "
    "and 3-slot cyclic streamed AG for Kimi-K3 DSA/KDA ring-hop overlap.",
    "VLLM_KIMI_K3_ATTN_RES_7168": "Opt-in SM120 H=7168 7x1024 prefix-first "
    "AttnRes Triton kernel.",
    "VLLM_KIMI_K3_ATTN_RES_MXFP8_FUSE": "Opt-in SM120 dual-output BF16 + "
    "F8_128x4 swizzled MXFP8 fusion in AttnRes.",
    "VLLM_KIMI_K3_ATTN_RES_FUSE_MOE_ADD": "Opt-in Kimi-K3 prefill fusion that "
    "skips standalone deferred MoE torch.add and folds shared+routed BF16 add "
    "into the next AttnRes kernel via delta2.",
    "VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE": "Opt-in SM120 CUDA-Graph-safe "
    "small-batch decode Split-D AttnRes + fused F8_128x4 MXFP8 quantization.",
    "VLLM_KIMI_K3_SM120_SP_AG_MXFP8": "Opt-in SM120 CUDA-Graph-safe decode "
    "MXFP8-packed sequence-parallel all_gather (+ F8_128x4 swizzle unpack and "
    "PCIe IPC int32 width registration).",
    "VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE": "Opt-in SM120 CUDA-Graph-safe "
    "single-kernel lossless BF16 PCIe IPC ReduceScatter/AllReduce + AttnRes "
    "(+ RMSNorm and MXFP8/packed-MXFP8) fusion.",
    "VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D": "Opt-in FlashKDA K1 inline width-4 "
    "causal conv1d + SiLU fusion for Kimi-K3 prefill.",
    "VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D_MIN_TOKENS": "Minimum non-spec prefill "
    "token count for FlashKDA K1 inline width-4 causal conv1d fusion "
    "(default 8192).",
    "VLLM_KIMI_K3_DEFER_LAST_COMBINE": "Opt-in Kimi-K3 SP latent-MoE deferred "
    "last-chunk RDMA combine mode (0=off, 1=Phase 1, 2=Phase 1+2, "
    "3=Phase 1+2+3 next-layer attention projection overlap).",
    "VLLM_KIMI_K3_B300_WIDE_ATTENTION_MAX": "Opt-in B300 Kimi-K3 DCP=1 wide "
    "specialized attention token cap override (0 keeps default).",
    "VLLM_KIMI_K3_B300_WIDE_MOE_MAX": "Opt-in B300 Kimi-K3 DCP=1 WideMoE "
    "token cap override (0 keeps default).",
    "VLLM_KIMI_K3_B300_SHARDED_MARKOV_MAX_REQS": "Opt-in B300 Kimi-K3 DSpark "
    "ShardedMarkov max concurrent requests cap (default 64).",
    "VLLM_KIMI_K3_B300_FP8_DS_MLA_FUSED_INDEXER": "Opt-in B300 Kimi-K3 "
    "fp8_ds_mla DCP=1 2-kernel PDL FusedIndexer enablement.",
    "VLLM_KIMI_K3_B300_FP8_DS_MLA_SPLIT_QUERY": "Opt-in B300 Kimi-K3 "
    "fp8_ds_mla Split Query (QueryNorm + Q_B + MlaAbsorb) enablement.",
    "VLLM_KIMI_K3_B300_DCP_WIDE_UNLOCK": "Opt-in B300 Kimi-K3 DCP>1 unlock "
    "for WideAttention / DcpBox / WideMoE caps past ATTENTION_MAX=480.",
    "VLLM_KIMI_K3_B300_INDEXER_LOGITS_DTYPE": "Opt-in B300 Kimi-K3 DSA "
    "indexer logits dtype override (bfloat16/float32).",
    "VLLM_KIMI_K3_B300_WIDE_MOE_SHARDED_FRONT": "Opt-in B300 Kimi-K3 WideMoE "
    "trtllm sharded front + WidePublish NVLink multicast path.",
    "VLLM_KIMI_K3_B300_KDA_FUSED_WS_Q2": "Opt-in B300 Kimi-K3 KDA fused "
    "warp-specialized kernel for q=2/3 wide batches.",
    "VLLM_KIMI_K3_B300_DCP8_TOPK_EXCHANGE": "Opt-in B300 Kimi-K3 DCP=8 "
    "fp8_ds_mla single-round NVLink LL64 TopkExchange.",
    "VLLM_KIMI_K3_B300_NATIVE_96HEAD_DS_MLA": "Opt-in B300 Kimi-K3 DCP>1 "
    "native 96-head fp8_ds_mla (656 B KV) CuTeDSL tcgen05 sparse decode.",
    "VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_FUSION_MAX": "Opt-in B300 Kimi-K3 "
    "WideMoE.tail() KimiK3LatentMoETailOp fused max token cap override.",
    "VLLM_KIMI_K3_B300_WIDE_MOE_ENGINES": "Opt-in B300 Kimi-K3 WideMoE "
    "routed-expert spec/trtllm batch-range crossover table override.",
    "VLLM_KIMI_K3_B300_SHARDED_MARKOV_FUSED_SCATTER": "Opt-in B300 Kimi-K3 "
    "ShardedMarkov fused sharded logits scatter & wide Lamport exchange.",
    "VLLM_KIMI_K3_B300_PAD_SPEC_LADDER_GUARD": "Opt-in scheduler guard "
    "deferring pad_spec_decode admissions that cross dynamic_sd_lookup rungs.",
    "VLLM_KIMI_K3_B300_TOPK_EXCHANGE_DIGITS_MAX_ROWS": "Opt-in B300 Kimi-K3 "
    "DCP=8 TopkExchange 2-warp/rank digits histogram max-row cap.",
    "VLLM_KIMI_K3_B300_DCP_MERGE_LOCAL_TOPK": "Opt-in B300 Kimi-K3 DCP #63 "
    "per-rank round-1 candidate count override (e.g. 512 for block interleave).",
    "VLLM_KIMI_K3_B300_TOPK_EXCHANGE_FAST_RESCUE": "Opt-in B300 Kimi-K3 DCP "
    "#63 TopkExchange vectorized 16B push_local_topk and pipelined post-plane "
    "LL reload.",
    "VLLM_KIMI_K3_B300_TOPK_EXCHANGE_LOCAL_SPLIT_MID": "Opt-in B300 Kimi-K3 "
    "DCP=8 2-CTA/row IndexerLocalTopk cluster split for rows 41..74.",
    "VLLM_KIMI_K3_B300_TOPK_EXCHANGE_PDL_MAX_ROWS": "Opt-in B300 Kimi-K3 DCP "
    "#63 ExchangeMerge PDL max-row cap override.",
    "VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_FUSE_ATTN_RES": "Opt-in B300 Kimi-K3 "
    "WideMoE tail direct Lamport fusion into next-layer ClusterAttnRes.",
    "VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_SCHEDULE": "Optional B300 Kimi-K3 wide "
    "KimiK3LatentMoETailOp collective/GEMM tiler schedule override.",
    "VLLM_KIMI_K3_B300_WIDE_ATTN_RES": "Opt-in B300 Kimi-K3 persistent "
    "multi-row Pre-PDL WideAttnRes kernel across M=65..768 (185 sites).",
    "VLLM_KIMI_K3_B300_WIDE_OPROJ_FUSION": "Opt-in B300 Kimi-K3 FP32-exact "
    "wide o_proj + TwoShot AR + WideAttnRes fusion across M=65..768.",
    "VLLM_KIMI_K3_B300_PROJ_CUBLAS_MIN_ROWS": "Opt-in B300 Kimi-K3 "
    "DecodeProjection split-K to cuBLAS minimum-M threshold override.",
    "VLLM_KIMI_K3_B300_PROJ_SPLITK_EXACT_SMEM": "Opt-in B300 Kimi-K3 "
    "DecodeProjection SplitKGemm exact dynamic SMEM launch sizing.",
    "VLLM_KIMI_K3_B300_PROJ_SPLITK_POLICY": "Opt-in B300 Kimi-K3 "
    "DecodeProjection SplitKGemm tactic policy override (deep/splitk4/2cta).",
    "VLLM_KIMI_K3_B300_WIDE_RESIDUAL_AR_FUSION": "Opt-in B300 Kimi-K3 "
    "FP32-exact wide embedding/dense-MLP TwoShot + WideAttnRes and DSpark "
    "drafter wide embedding + RMSNorm fusion.",
    "VLLM_KIMI_K3_B300_DSA_DCP_CHAIN_FUSION": "Opt-in B300 Kimi-K3 DSA DCP "
    "unified preprojected DcpValue, SplitQuery IndexFrontMma + 2-row QueryNorm, "
    "and DsMla96Decode zero-pad-fill TopkExchange.",
    "VLLM_HUMMING_PREFILL_2CTA_MIN_M": "Opt-in SM120 Humming 2-CTA/SM prefill "
    "minimum-M cutoff override for E <= 32.",
    "VLLM_SM120_DCP_COALESCED_QGATHER": "Opt-in SM120 coalesced Triton "
    "transpose for MLA DCP query all-gather.",
    "VLLM_SM120_DCP_V_FIRST_AGRS": "Opt-in SM120 V-first DCP query gather / "
    "combine layout reducing scratch footprint.",
    "B12X_PCIE_DMA_EAGER_EPOCH": "Opt-in PCIe DMA flat-ring eager epoch mode.",
    "B12X_PCIE_DMA_EAGER_SKIP_PIECE_EVENT": "Opt-in PCIe DMA flat-ring skip "
    "per-piece event synchronization.",
    "B12X_PCIE_DMA_BIDIR_RING": "Opt-in PCIe DMA bidirectional 4+3 dual-stream "
    "ring transport affecting calibration curves.",
    "B12X_PCIE_DMA_BIDIR_MIN_WIRE_MB": "Wire-byte threshold for PCIe DMA "
    "bidirectional ring activation affecting calibration curves.",
    "VLLM_ROCM_KDA_MIXED_PREFILL_AKR": "AKR kernels for mixed KDA prefill .",
    "VLLM_ROCM_KDA_MIXED_SPEC_FUSED": "Fused KDA path for mixed spec-decode batches.",
    "VLLM_KIMI_AKR": "AKR kernel routes (unregistered; also in "
    "`AmdKernelsConfig.compile_factors`).",
    "VLLM_KIMI_AKR_DOWN_QUANT_MAX_M": "Row threshold of the AKR MoE down-proj "
    "quantization.",
    "VLLM_KIMI_AKR_DRAFT_AR_MAX_ROWS": "Row threshold of the AKR drafter all-reduce.",
    "VLLM_KIMI_AKR_KDA_IN_PROJ_MAX_M": "Row range of the AKR KDA input projection.",
    "VLLM_KIMI_AKR_KDA_IN_PROJ_MIN_M": "Row range of the AKR KDA input projection.",
    "VLLM_KIMI_AKR_KDA_IN_PROJ_VARIANT": "Kernel variant of the AKR KDA input "
    "projection.",
    "VLLM_KIMI_AKR_KDA_PREFILL": "AKR kernels for KDA prefill.",
    "VLLM_KIMI_AKR_KDA_PREFILL_IMPL": "Implementation of AKR KDA prefill .",
    "VLLM_KIMI_AKR_MOE_MAX_M": "Row threshold of the AKR MoE kernels.",
    "VLLM_KIMI_AKR_ROUTER_MAX_M": "Row threshold of the AKR router kernel .",
    "VLLM_KIMI_AKR_SCORE_TOPK_ZERO_COUNTS": "Count zeroing in the AKR DSA "
    "score top-k kernel.",
    "VLLM_KIMI_AKR_SHARED_AT": "Where AKR runs the shared expert.",
    **dict.fromkeys(
        KIMI_AKR_SUB_SWITCHES,
        "AKR per-kernel sub-switch: picks a kernel the compiled graph calls.",
    ),
    "AITER_CONFIG_FMOE": "AITER tuned fused-MoE configuration: selects the "
    "fused MoE kernel (unregistered).",
    "AITER_SITUV2_A4W4": "AITER SituV2 A4W4 MoE kernel override (unregistered).",
    "AITER_SITUV2_A4W4_FP8_INTER": "AITER SituV2 A4W4 MoE kernel with FP8 "
    "intermediates (unregistered).",
    "AITER_SITUV2_A8W4": "AITER SituV2 A8W4 MoE kernel override (unregistered).",
    # SM120 kernel selection, fusion and tuning switches of the DeepSeek-V4.1 stack.
    "B12X_PREFILL_WO_A_TILE": "Tile of the b12x prefill wo_a MXFP8 GEMM "
    "(unregistered).",
    "B12X_SPLITK_ZERO_ELIM": "Split-K zero elimination in the b12x attention "
    "projections (unregistered).",
    "B12X_ZERO_COPY_DECODE_GEMV": (
        "Zero-copy SM120 CUDA-core MXFP8 GEMV v2 in FlashInfer b12x (unregistered)."
    ),
    "B12X_ZERO_COPY_DECODE_GEMV_MAX_M": (
        "Max token count for FlashInfer b12x zero-copy SM120 MXFP8 GEMV v2 "
        "(unregistered)."
    ),
    "VLLM_BF16_SAMPLER": "BF16 top-k/top-p sampler kernels.",
    "VLLM_DSPARK_FUSED_MARKOV": "Fused DSpark Markov draft kernel on SM120.",
    "VLLM_DSPARK_MARKOV_W2_QUANT": (
        "Post-load quantization mode of DSpark markov_w2 (bf16 or per-row fp8)."
    ),
    "VLLM_DSPARK_MARKOV_L2_PERSIST": (
        "CUDA L2 persisting cache access-policy window for DSpark markov_w2 "
        "during sequential Markov sampling (captured into CUDA graphs)."
    ),
    "VLLM_DSPARK_MARKOV_LOWM_OPT": (
        "SM120 low-C (M=1..8) sub-tiled DSpark fused Markov kernel variant "
        "(BLOCK_V=256/SUB_V=32, halved select BLOCK_P, L2 eviction hints)."
    ),
    "VLLM_DSV4_FUSED_TOPK_EPLB_SPLIT": "Fused DeepSeek-V4 top-k routing with the EPLB "
    "split.",
    "VLLM_SPARSE_INDEXER_GROUPED_CANDIDATE_DECODE": "Grouped candidate path of the sparse "
    "indexer decode.",
    "VLLM_DSV41_OVERLAP_INDEXER_WQ_B": "Stream overlap of the indexer with wq_b in "
    "DeepSeek-V4.1 attention.",
    "VLLM_DSV41_OVERLAP_INDEXER_WQ_B_MAX_TOKENS": "Token bound of the indexer/wq_b stream overlap.",
    "VLLM_SPARSE_INDEXER_SKIP_REDUNDANT_TOPK_FILL": (
        "Skips the redundant top-k buffer -1 fill in SM120 fused "
        "decode-only and prefill-only indexer steps."
    ),
    "VLLM_DSV41_ENGRAM_ALWAYS_SORT": "Sorted Engram lookup.",
    "VLLM_HUMMING_SM120_TUNE": "SM120 tuning configs of the Humming MoE kernels.",
    "VLLM_DSV41_MHC_COEFF_M_TILES_9": "m-tile count of the mHC coefficient kernel.",
    "VLLM_DSV41_DECODE_MHC_POST_V2_MXFP8": "MXFP8 output of the decode mHC PostCollapse V2 "
    "kernel.",
    "VLLM_HUMMING_FUSED_W13_ROUND_BF16": "BF16 rounding in the fused W13 "
    "SiLU*Mul+MXFP8 epilogue.",
    "VLLM_DSV41_MHC_POST_V2_UNQUANT_2CTA": "Occupancy of the mHC PostCollapse V2 kernel.",
    "VLLM_DSV41_MHC_POST_V2_UNQUANT_MIN_ROWS": "Row threshold of the mHC PostCollapse V2 kernel.",
    "VLLM_DSV41_MHC_POST_V2_MXFP8_MIN_BLOCKS": "Occupancy of the MXFP8 mHC PostCollapse V2 "
    "kernel.",
    "VLLM_DSV41_PREFILL_MHC_MXFP8": "MXFP8 output of the prefill mHC kernels.",
    "VLLM_PREFILL_QUANT_FUSION": "Master switch of the prefill quantization fusions.",
    "VLLM_DSV41_Q_KV_NORM_MXFP8": "Fused Q/KV norm and MXFP8 quantization.",
    "VLLM_SHARED_EXPERTS_SILU_MXFP8": "Fused shared-expert SiLU*Mul and MXFP8 "
    "quantization.",
    "VLLM_WO_A_L2_STRIPE_QUANT": "L2-striped quantization of the wo_a GEMM input.",
    "VLLM_DSV41_BOUNDARY_LOAD_FUSED": "Fused boundary cache load kernel.",
    "VLLM_HUMMING_INDEXED_SM120_TUNE": "SM120 tuning of the INDEXED Humming MoE "
    "kernels.",
    "VLLM_PREFILL_WO_A_PLAN": "Prefill wo_a GEMM variant.",
    "VLLM_PREFILL_WQ_B_L2_STRIPE": "L2-striped prefill wq_b GEMM.",
    "VLLM_PREFILL_WQ_B_L2_STRIPE_ROWS": "Stripe rows of the L2-striped prefill "
    "wq_b GEMM.",
    "VLLM_PREFILL_WQ_B_MODE": "Prefill wq_b GEMM variant.",
    "VLLM_DSPARK_SHARDED_FUSED_MARKOV": "Vocab-sharded fused DSpark Markov kernel.",
    "VLLM_SM120_SPARSE_INDEXER_TP_SPLIT": "TP-split sparse indexer on SM120.",
    "VLLM_PCIE_IPC_ALL_GATHER_8MB": "TP8 PCIe-IPC all-gather workspace; kept as a factor "
    "conservatively.",
    "VLLM_DSV41_TP_MHC_FFN_MXFP8": "TP8 mHC/FFN MXFP8 fusion.",
    "VLLM_DSV41_TP_PREFILL_MHC_FFN_MXFP8": "Extends TP8 mHC/FFN MXFP8 fusion and "
    "inplace_residual to M > 1024 SM12x prefill boundaries.",
    "VLLM_SHARED_EXPERTS_SILU_MXFP8_PAD_K": "TP8 shared-expert SiLU*Mul and MXFP8 fusion.",
    "VLLM_DSV41_BOUNDARY_LOAD_SPLIT": "Grid split of the boundary cache load kernel.",
    "VLLM_HUMMING_INDEXED_PROFILE": "Profile of the INDEXED Humming MoE kernels.",
    "VLLM_HUMMING_INDEXED_W13_2CTA": "2-CTA INDEXED Humming W13 kernel.",
    "VLLM_HUMMING_INDEXED_W13_2CTA_MIN_M": (
        "Minimum valid_shape_m for 2-CTA INDEXED Humming W13 (prefill-only gate)."
    ),
    "VLLM_HUMMING_INDEXED_W2_2CTA": "2-CTA INDEXED Humming W2 kernel.",
    "VLLM_HUMMING_INDEXED_LOW_M_OPT": (
        "SM120 low-M SM saturation and prefill-only W13 2-CTA gate for "
        "INDEXED Humming MoE."
    ),
    "VLLM_HUMMING_INDEXED_LOW_M_MAX_M": (
        "Inclusive valid_shape_m ceiling for VLLM_HUMMING_INDEXED_LOW_M_OPT."
    ),
    "VLLM_HUMMING_W2_EXACT_PAD_K": "Exact K=288 Humming W2 weights: changes processed "
    "weights.",
    "VLLM_HUMMING_INDEXED_FUSED_W13_SILU_MXFP8": "Fused W13 SiLU*Mul+MXFP8 for INDEXED "
    "Humming MoE: changes processed weights.",
    "VLLM_DSV41_MHC_COEFF_MAX_M_TILES": "m-tile cap of the SM120 mHC coefficient kernel.",
    "VLLM_DSV41_MHC_COEFF_MMA": "SM120 mHC coefficient kernel variant.",
    "VLLM_DSV41_MHC_COEFF_PDL": "Enables PDL on main-stream SM120 CoefficientsMmaP2.",
    "VLLM_VOCAB_ALL_TO_ALL_PCIE_IPC": "PCIe-IPC vocab all-to-all for batch-sharded "
    "sampling.",
    "VLLM_PCIE_IPC_TP8_ALL_REDUCE_OPT": "TP8 PCIe-IPC workspace cap, choosing INT8 IPC or BF16 "
    "NCCL; kept as a factor conservatively.",
    "VLLM_PCIE_IPC_TP8_UNSTAGED_MAX_BYTES": "TP8 PCIe-IPC UNSTAGED tuning "
    "payload ceiling in bytes; changes selected IPC kernel and tune cache.",
    "VLLM_DECODE_GEMV_TP8_PINS": "TP8 decode GEMV configuration.",
    "VLLM_SM120_DECODE_GEMV_USE_B12X_ZCGEMV": (
        "Routes eligible SM120 MXFP8 decode_gemv linears to FlashInfer b12x "
        "ZeroCopy MXFP8 GEMV v2 (off | ungated | all)."
    ),
    "VLLM_SM120_DECODE_GEMV_B12X_ZCGEMV_MAX_M": (
        "Max token count for VLLM_SM120_DECODE_GEMV_USE_B12X_ZCGEMV "
        "(0 = auto clamped to B12X_ZERO_COPY_DECODE_GEMV_MAX_M)."
    ),
    "VLLM_CAKE_FUSED_MXFP8_MIN_TOKENS": "Token threshold of the CAKE fused "
    "inv-RoPE+MXFP8 path.",
    "VLLM_CAKE_FUSED_MXFP8_MIXED": "CAKE fused inv-RoPE+MXFP8 for mixed "
    "decode+prefill steps.",
    "VLLM_CAKE_FUSED_MXFP8_FAST_TAIL": "Single-launch vectorized Triton tail "
    "zero+scale-127 fill and zero-redundant-wipe PIECEWISE allocation for CAKE "
    "fused MXFP8Rows.",
    "VLLM_DSV41_METADATA_GRAPH_MAX_DP_KEYS": "Number of FULL decode metadata graph "
    "keys; kept as a factor conservatively.",
    "VLLM_FLASHINFER_RDMA_C_LAST_STREAM": "Stream of the last RDMA combine wave; kept as a "
    "factor conservatively.",
    "VLLM_FLASHINFER_RDMA_EXACT_ASYM_SHARED_COMM": "Exact asymmetric SM split of the shared "
    "RDMA comm green context; kept as a factor conservatively.",
    "VLLM_DSV41_MHC_POST_COLLAPSE_MIN_BLOCKS": "Occupancy of the SM120 mHC "
    "PostCollapse kernel.",
    "VLLM_DSV41_ENGRAM_MHC_CHUNK_ROWS": "Chunk rows of the fused Engram+mHC prefill kernel.",
    "VLLM_DSV41_ENGRAM_FUSED_MHC": "Engram lookup fused into the prefill mHC kernels.",
    "VLLM_DSV41_ENGRAM_HYBRID_WKV": "Hybrid Engram wkv split.",
    "VLLM_DSV41_MHC_OVERLAP_WGC": "Overlap of the mHC tail with the next layer's wgc.",
    "VLLM_DSV41_MHC_SKIP_NEXT_MIX": "Skip of the next-layer mHC mix in the fused post.",
    "VLLM_DSV41_ENGRAM_WKV_HEAD_ROWS": "Head rows of the hybrid Engram wkv split.",
    "VLLM_DSV41_WQ_B_CUBLAS": "cuBLASLt wq_b path in DeepSeek-V4.1 attention.",
    "VLLM_CAKE_FUSED_MXFP8": "CAKE fused inv-RoPE+MXFP8 attention path.",
    "VLLM_CAKE_FUSED_MXFP8_DECODE": "CAKE fused inv-RoPE+MXFP8 in decode.",
    "VLLM_CAKE_FUSED_MXFP8_SPLIT_MERGE": "CAKE fused split-K inv-RoPE+MXFP8 merge "
    "wiring when FlashInfer FLASHINFER_CAKE_FUSED_SPLIT_MERGE is active.",
    "VLLM_CAKE_FUSED_MXFP8_H8": "Opt-in SM120 H=8 (Pure-TP8) CAKE fused "
    "inv-RoPE+MXFP8 attention path for M > 24.",
}

NOT_COMPILE_FACTORS: dict[str, str] = {
    # Worker and scheduler runtime.
    "VLLM_WORKER_GC_FREEZE": "Python GC policy of the worker loop, read only by "
    "`WorkerGCController.from_env`.",
    "VLLM_WORKER_GC_INTERVAL_STEPS": "Python GC policy of the worker loop, read "
    "only by `WorkerGCController.from_env`.",
    "VLLM_DSV41_BOUNDARY_REPLAY_COALESCE_STEPS": "Scheduler coalescing of "
    "DeepSeek-V4.1 boundary replays.",
    "VLLM_DSV41_BOUNDARY_REPLAY_COALESCE_MAX_QUEUE": "Scheduler coalescing of "
    "DeepSeek-V4.1 boundary replays.",
    "VLLM_DSV41_BOUNDARY_REPLAY_SOFT_MAX_TOKENS": "Scheduler soft per-step "
    "token pacing of DeepSeek-V4.1 boundary replays.",
    "VLLM_DSV41_BOUNDARY_REPLAY_ESCALATE_QUEUE": "Scheduler queue escalation "
    "threshold for DeepSeek-V4.1 boundary replay pacing.",
    "VLLM_DSV41_BOUNDARY_REPLAY_ESCALATE_STEP_TOKENS": "Scheduler escalation "
    "step size for DeepSeek-V4.1 boundary replay pacing.",
    "VLLM_DSV41_BOUNDARY_REPLAY_WHOLE_REQUEST": "Scheduler whole-request "
    "admission for DeepSeek-V4.1 boundary replays.",
    "VLLM_SIMPLE_CPU_OFFLOAD_SETTLE_LOAD_STEPS": "Steps the scheduler lets "
    "offloaded KV loads settle.",
    "VLLM_DP_SETTLE_KV_LOAD_STEPS": "Steps the DP engine lets KV loads settle.",
    "VLLM_CPU_OFFLOAD_DEPRIORITIZE_SUPERSEDED_SSM": "Eviction order of the CPU "
    "offload scheduler.",
    "VLLM_CUDAGRAPH_WARMUP_ALL": "Warm-up policy before CUDA graph capture; "
    "compiled artifacts are per shape either way.",
    "VLLM_DSPARK_SUFFIX_MIN_N": "GPU suffix-copy overlay around DSpark "
    "`propose` and dense token history in request states, both outside the "
    "compiled target and draft models; the verify width is unchanged.",
    "VLLM_DSPARK_SUFFIX_MAX_N": "Parameter of the DSpark suffix-copy overlay, "
    "outside the compiled models.",
    "VLLM_DSPARK_SUFFIX_MAX_WINDOW": "Parameter of the DSpark suffix-copy "
    "overlay, outside the compiled models.",
    "VLLM_DSPARK_SUFFIX_SKIP_MAX_REQS": "Parameter of the DSpark suffix-copy "
    "overlay, outside the compiled models.",
    "VLLM_DSPARK_UNIFIED_SWA_TAIL_TRIM": "Runtime eager DFlash/DSpark prefill "
    "context-KV SWA tail-row trimming outside compiled/captured target and "
    "draft models.",
    "VLLM_ADAPTIVE_SPEC_LADDER": "Scheduler-only adaptive speculation depth "
    "selection over the existing CUDA-graph-captured ladder; does not alter "
    "compiled graphs, kernels, or weights.",
    "VLLM_ADAPTIVE_SPEC_LADDER_CONFIG": "Hyperparameter overrides for the "
    "scheduler-only adaptive speculation depth controller.",
    "VLLM_ADAPTIVE_VERIFICATION_MAX_VERIFY_TOKENS": "Runtime per-rank verify "
    "token budget cap for adaptive verification over existing varlen CUDA "
    "graphs; does not alter compiled graphs, kernels, or weights.",
    "VLLM_DP_SYNC_DYNAMIC_SPEC_DEPTH": "Scheduler-only cross-DP synchronization "
    "of dynamic speculative depth lookup over existing DP state sync; does not "
    "alter compiled graphs, kernels, or weights.",
    "VLLM_DP_PREFILL_PACE": "Scheduler-only cross-DP prefill chunk pacing "
    "over existing DP state sync; does not alter compiled graphs, kernels, or "
    "weights.",
    "VLLM_DP_PREFILL_PACE_CONFIG": "Hyperparameter overrides for "
    "scheduler-only cross-DP prefill chunk pacing.",
    "VLLM_PREFILL_COHORT_SYNC": "Scheduler-only equal-completion cohort "
    "prefill scheduling and cross-DP finish pacing over existing DP state "
    "sync; does not alter compiled graphs, kernels, or weights.",
    "VLLM_PREFILL_COHORT_CONFIG": "Hyperparameter overrides for "
    "scheduler-only equal-completion cohort prefill scheduling.",
    "VLLM_DP_PIECEWISE_SKEW_MIN_TOKENS": "Runtime DP piecewise CUDA-graph skew "
    "gate token threshold; selects eager vs existing captured graph without "
    "altering compiled graphs, kernels, or weights.",
    "VLLM_DP_PIECEWISE_MAX_PAD_RATIO": "Runtime DP piecewise CUDA-graph skew "
    "gate padding ratio cap; selects eager vs existing captured graph without "
    "altering compiled graphs, kernels, or weights.",
    "VLLM_SJF_ADAPTIVE_AGED": "Scheduler-only adaptive aged-lane budget "
    "escalation for residual_sjf prefill scheduling.",
    "VLLM_SJF_ADAPTIVE_AGED_CONFIG": "Hyperparameter overrides for "
    "scheduler-only residual_sjf adaptive aged-lane escalation.",
    # EPLB runtime scheduling and migration policies.
    "VLLM_EPLB_ASYNC_MIN_LAYER_GAIN": "Per-layer gain threshold for skipping "
    "Async EPLB layer weight migrations at runtime; does not alter compiled "
    "graphs, kernels, or processed weights.",
    "VLLM_EPLB_ASYNC_MAX_LAYERS_PER_CYCLE": "Top-K per-cycle layer cap for "
    "Async EPLB weight migrations at runtime; does not alter compiled graphs, "
    "kernels, or processed weights.",
    "VLLM_EPLB_ASYNC_COMMIT_POLL_INTERVAL": "Step-pacing interval for Async "
    "EPLB commit polling; does not alter compiled graphs, kernels, or "
    "processed weights.",
    "VLLM_EPLB_MIN_MIGRATION_MATCH": "Lossless Hungarian bin matching during "
    "dynamic EPLB rebalancing; does not alter compiled graphs, kernels, or "
    "processed weights.",
    "VLLM_EPLB_WAVE_MINMAX": "Cross-GPU wave-level min-max EPLB and "
    "Reverse-LPT wave shaping during dynamic rebalancing; does not alter "
    "compiled graphs, kernels, or processed weights.",
    "VLLM_EPLB_NODE_LOCALITY_HOT_EXPERTS": "CPU-side EPLB placement quota for "
    "Top-K hot experts per node; does not alter compiled graphs, kernels, or "
    "processed weights.",
    "VLLM_EPLB_GEMM_DIAG_INTERVAL": "Opt-in diagnostic sampling interval "
    "for per-layer EPLB/GEMM/CG-padding JSONL telemetry; does not alter "
    "compiled graphs, kernels, or processed weights.",
    "VLLM_EPLB_GEMM_DIAG_PATH": "Output JSONL path template for D28 "
    "EPLB/GEMM/CG-padding diagnostic telemetry; does not alter compiled "
    "graphs, kernels, or processed weights.",
    # Transfers, fabrics and timeouts.
    "VLLM_FLASHINFER_RDMA_TRAFFIC_CLASS": "InfiniBand traffic class of the RDMA "
    "all-to-all transport (`RdmaMoeAlltoAllConfig.traffic_class`): network QoS "
    "only.",
    "VLLM_MOONCAKE_SAVED_KEY_CACHE_MAX_ENTRIES": "Mooncake store saved-key "
    "cache bookkeeping.",
    "VLLM_MOONCAKE_SAVED_KEY_CACHE_TTL_S": "Mooncake store saved-key cache "
    "bookkeeping.",
    "VLLM_WEIGHT_CACHE_RDMA_HOST": "Weight cache transfer endpoint.",
    "VLLM_WEIGHT_CACHE_RDMA_DEVICE": "Weight cache transfer endpoint.",
    "VLLM_WEIGHT_CACHE_RDMA_PROTOCOL": "Weight cache transfer protocol.",
    "VLLM_IPC_CACHE_EPLB_COW": "Controls HBM D2D copy-on-write cloning of "
    "routed-expert tensors when attaching to an IPC/VMM weight cache under "
    "dynamic EPLB; does not alter compiled graphs, kernels, or weights.",
    "MC_ENABLE_DEST_DEVICE_AFFINITY": "Mooncake store transfer affinity "
    "(unregistered).",
    "NCCL_EP_TIMEOUT_MS": "Timeout of the FlashInfer EP all-to-all manager "
    "(unregistered).",
    "NCCL_IB_HCA": "NIC selection for weight-seed Mooncake transfers (unregistered).",
    "NCCL_SOCKET_IFNAME": "Fallback interface of the fast DP-sync socket (unregistered).",
    "GLOO_SOCKET_IFNAME": "Fallback interface of the fast DP-sync socket (unregistered).",
    "UCX_NET_DEVICES": "NIC selection for weight-seed Mooncake transfers "
    "(unregistered).",
    "VLLM_WARM_POOL_SOCKET": "Warm-pool control socket (unregistered).",
    # Locations and caching switches.
    "VLLM_WEIGHT_SNAPSHOT_DIR": "Where processed-weight snapshots live.",
    "VLLM_WEIGHT_SNAPSHOT_VRAM_SOCKET": "Unix domain socket of the persistent "
    "CUDA VMM VRAM weight holder; does not alter compiled graphs, kernels, or "
    "processed weights.",
    "VLLM_WEIGHT_SNAPSHOT_VRAM_CHUNK_MB": "Physical VMM chunk size in MiB for "
    "incremental VRAM weight snapshot population; does not alter compiled "
    "graphs, kernels, or processed weights.",
    "VLLM_WEIGHT_SNAPSHOT_VRAM_READONLY": "Whether mapped VRAM weight slabs "
    "use PROT_READ access protection; does not alter compiled graphs, kernels, "
    "or processed weights.",
    "VLLM_WEIGHT_SNAPSHOT_VRAM_FALLBACK": "Whether to fall back to disk or "
    "VLLM_WEIGHT_SNAPSHOT_DIR when the VRAM weight holder is unavailable; "
    "does not alter compiled graphs, kernels, or processed weights.",
    "VLLM_WEIGHT_SNAPSHOT_IGNORE_CODE_HASH": "Opt-in weight snapshot key "
    "relaxation skipping the source code walk while retaining checkpoint, "
    "config, platform, weight-shaping env vars, and layout digest checks; "
    "does not alter compiled graphs, kernels, or processed weights.",
    "VLLM_WEIGHT_SNAPSHOT_IGNORE_LIMITS": "Opt-in weight snapshot key "
    "relaxation omitting scheduler token/sequence limits while keeping model "
    "layout digest and tensor shape checks; does not alter compiled graphs, "
    "kernels, or processed weights.",
    "VLLM_WEIGHT_SNAPSHOT_READ_CHUNK_MB": "Pinned host staging chunk size in "
    "MiB for weight snapshot GPU restore I/O; does not alter compiled graphs, "
    "kernels, or processed weights.",
    "VLLM_WEIGHT_SNAPSHOT_PINNED_SLOTS": "Number of pinned host ring-buffer "
    "slots for weight snapshot GPU restore I/O; does not alter compiled "
    "graphs, kernels, or processed weights.",
    "VLLM_WEIGHT_SNAPSHOT_READ_THREADS": "Host reader thread count for weight "
    "snapshot GPU restore I/O; does not alter compiled graphs, kernels, or "
    "processed weights.",
    "VLLM_WEIGHT_SNAPSHOT_EXTRA_ENV_KEYS": "Opt-in comma-separated list of "
    "additional env var names to include in the weight snapshot identity "
    "allowlist; does not alter compiled graphs, kernels, or processed weights.",
    "VLLM_SKIP_TRITON_SPECIALIZATION_WARMUP": "Opt-in startup switch to skip "
    "TritonLaunchRecorder specialization pre-compilation during warmup; does "
    "not alter compiled graphs, kernels, or processed weights.",
    "VLLM_FAST_TUNE_WARMUP": "Opt-in startup switch to skip serving warmup, "
    "greedy rejection warmup, and extra specialization sweeps while keeping "
    "minimal prefill/decode warmup; does not alter compiled graphs, kernels, "
    "or processed weights.",
    "VLLM_RUST_HEADLESS_SKIP_TOKENIZER": "Opt-in startup switch to skip "
    "redundant Python tokenizer initialization in Rust-frontend headless "
    "EngineCore processes when no Python-side tokenizer consumer is active; "
    "does not alter compiled graphs, kernels, or processed weights.",
    "VLLM_ENGRAM_THP_COLLAPSE_TIMEOUT_S": "Time budget for collapsing Engram "
    "host tables into huge pages.",
    "VLLM_ENGRAM_CUMEM_POSIX_FD": "Whether DP-shared Engram host tables use "
    "cuMem POSIX_FD sharing instead of /dev/shm; GPU views and graphs are the same.",
    "VLLM_ENGRAM_DP_SHARED_MEMORY_PER_NUMA": "Selects per-NUMA vs node-wide "
    "/dev/shm placement for DP-shared Engram host tables at startup; does not "
    "alter compiled graphs, kernels, or processed weights.",
    "VLLM_KEEP_CHECKPOINT_PAGE_CACHE": "Controls Linux page-cache eviction of "
    "checkpoint shards during model loading; does not affect graphs or weights.",
    "VLLM_KEEP_CHECKPOINT_PAGE_CACHE_MIN_AVAIL_GIB": "Host MemAvailable GiB "
    "threshold for auto checkpoint page-cache retention during loading.",
    "VLLM_CUTE_DSL_COMPILE_CACHE": "Whether CuTe DSL compile results are "
    "cached; the kernels are the same.",
    "VLLM_CUTE_DSL_AOT_CACHE": "Whether CuTe DSL AOT results are cached; the "
    "kernels are the same.",
    "VLLM_CUTE_DSL_AOT_CACHE_DIR": "Directory override for persisted CuTe DSL "
    "AOT entries; does not alter compiled graphs, kernels, or weights.",
    "VLLM_CUTE_AOT_HASH_FULL_VLLM": "Escape hatch to hash the full vllm "
    "package instead of CuTe-DSL-relevant subtrees in CuTe DSL AOT cache "
    "code identity; does not alter compiled graphs, kernels, or weights.",
    "VLLM_AOT_COMPILE_WORKERS": "Parallel worker count for AOT CuTe-DSL "
    "compilation; does not alter compiled graphs, kernels, or weights.",
    "CMAKE_BUILD_PARALLEL_LEVEL": "Host CMake/Ninja build parallelism budget "
    "(unregistered).",
    "VLLM_KIMI_AKR_WARM_WORKERS": "Number of AKR warm-up compile workers; the "
    "kernels are the same.",
    "CUTE_DSL_CACHE_DIR": "Cache directory location (unregistered).",
    "CUTE_DSL_ARCH": "Target GPU architecture used by standalone CuTe-DSL AOT "
    "precompilation; CuTe AOT keys already hash CUTE_* env vars separately "
    "(unregistered).",
    "TILELANG_CACHE_DIR": "Cache directory location (unregistered).",
    "DG_JIT_CACHE_DIR": "Cache directory location (unregistered).",
    # Host-side DP sync, Engram RDMA transport and startup warm-up.
    "NCCL_IB_GID_INDEX": "RoCE GID index of the Engram RDMA pool (unregistered).",
    "NCCL_IB_TC": "RoCE traffic class of the Engram RDMA pool and the FlashInfer GIN "
    "transport (unregistered).",
    "NODE_IP": "Node address used to elect the Engram pool master (unregistered).",
    "UCX_IB_TRAFFIC_CLASS": "RoCE traffic class fallback of the Engram RDMA pool "
    "(unregistered).",
    "VLLM_FAST_DP_SYNC_IFNAME": "Network interface of the host-side DP sync.",
    "VLLM_FAST_DP_SYNC": "Host-side shared-memory DP sync instead of the gloo "
    "all-reduce.",
    "VLLM_FAST_DP_SYNC_FORCE_VIRTUAL_NODES": "Test knob that splits one host into "
    "virtual nodes for the host-side DP sync.",
    "VLLM_VOCAB_ALL_TO_ALL_SLOT_MB": "Slot size of the PCIe-IPC vocab all-to-all "
    "workspace.",
    "B12X_PCIE_DMA_TOPOLOGY": "FlashInfer B12X PCIe DMA topology mode used to key "
    "runtime calibration caches (unregistered).",
    "B12X_PCIE_DMA_STREAM_MEMOPS": "FlashInfer B12X and vocab all-to-all hardware "
    "stream memops toggle; does not alter torch.compile graphs or weights "
    "(unregistered).",
    "B12X_PCIE_DMA_STREAM_MEMOPS_FLUSH": "Opt-in CU_STREAM_WAIT_VALUE_FLUSH flag "
    "for PCIe DMA stream memops (unregistered).",
    "FLASHINFER_PCIE_IPC_LAMPORT_4P4": "FlashInfer TP8 BF16 Lamport 4+4 "
    "runtime kernel switch used to key PCIe IPC calibration caches; does not "
    "alter torch.compile graphs or processed weights (unregistered).",
    "FLASHINFER_PCIE_IPC_ENABLE_PDL": "FlashInfer SM90+ PCIe IPC programmatic "
    "dependent launch toggle used to key PCIe IPC calibration caches; does not "
    "alter torch.compile graphs or processed weights (unregistered).",
    "FLASHINFER_PCIE_IPC_TUNING": "FlashInfer PCIe IPC extended tuning toggle "
    "used to key PCIe IPC calibration caches; does not alter torch.compile "
    "graphs or processed weights (unregistered).",
    "VLLM_SM120_BF16_LMHEAD_WARMUP": "Startup warm-up of the BF16 lm_head kernel tiles; "
    "the kernels are the same.",
    "VLLM_ENGRAM_POOL_MASTER": "Engram pool master election.",
    "VLLM_ENGRAM_RDMA_GID_INDEX": "RoCE GID index of the Engram RDMA pool.",
    "VLLM_ENGRAM_RDMA_HCA": "HCA of the Engram RDMA pool.",
    "VLLM_ENGRAM_RDMA_TC": "RoCE traffic class of the Engram RDMA pool.",
    "VLLM_ASYNC_OUTPUT_NONBLOCKING_EVENT": "Host-side CUDA event blocking "
    "policy for AsyncOutput D2H synchronization; does not alter compiled "
    "graphs, kernels, or processed weights.",
    "VLLM_ASYNC_OUTPUT_POOLED_D2H": "Host-side pinned D2H ring-buffer and CUDA "
    "event pooling for AsyncOutput; does not alter compiled graphs, kernels, "
    "or processed weights.",
    "VLLM_UNIPROC_ASYNC_OUTPUT_POLL": "Host-side non-blocking event polling on "
    "UniProcExecutor.AsyncOutputFuture for input-queue overlap during GPU wait; "
    "does not alter compiled graphs, kernels, or processed weights.",
    "VLLM_ASYNC_OUTPUT_POLL_SLEEP_US": "Host-side poll sleep interval in "
    "microseconds for AsyncOutput CUDA event polling; does not alter compiled "
    "graphs, kernels, or processed weights.",
    "VLLM_DCP_GATHER_MAX_TOKENS": "Initial pre-allocation token cap for "
    "shared DCP prefill KV and Indexer KV gather workspaces (grows on demand "
    "via ensure_capacity); does not alter compiled graphs, kernels, or weights.",
    "VLLM_PCIE_DMA_SHARDED_EAGER_REPLAY": "Controls whether PcieDmaRing "
    "pre-captures retargeted eager sharded replay graphs and full-size eager "
    "replay staging buffers; does not alter compiled graphs, kernels, or weights.",
    "VLLM_HUMMING_COMPACT_ROW_CAP": "Opt-in row cap for D28 compact "
    "GROUPED_CONTIGUOUS Humming MoE workspaces (with dynamic fallback on "
    "overflow); does not alter compiled graphs, kernels, or processed weights.",
    "VLLM_HUMMING_COMPACT_ROW_CAP_DEVICE_GUARD": "Opt-in 1-thread GPU device "
    "assert replacing eager host .item() sync for VLLM_HUMMING_COMPACT_ROW_CAP; "
    "does not alter compiled graphs, kernels, or processed weights.",
    "VLLM_KIMI_K3_RING_HOP_MIN_SHARD_ROWS": "Eager-only minimum per-rank shard "
    "row threshold for Kimi-K3 ring-hop overlap (default 1024); never runs "
    "during torch.compile or CUDA Graph capture/warmup.",
    "VLLM_SM120_DSA_OVERLAP_MLA_KV_GATHER": "Eager-only opt-in side-stream "
    "overlap of SM120 DSA MLA KV all_gather_into on the shared PcieDmaRing; "
    "guarded out of torch.compile and CUDA Graph capture/warmup.",
    "VLLM_KIMI_K3_EMBED_STREAMED_RS": "Eager-only opt-in streamed lossless BF16 "
    "reduce-scatter for Kimi-K3 SP embed_tokens; guarded out of torch.compile "
    "and CUDA Graph capture/warmup and does not alter compiled graphs, kernels, "
    "or processed weights.",
    "VLLM_KIMI_K3_RING_HOP_M16_ZEROCOPY": "Eager-only opt-in M16 zero-pad and "
    "direct-out zero-copy dispatch inside Kimi-K3 ring-hop overlap; guarded out "
    "of torch.compile and CUDA Graph capture/warmup and does not alter compiled "
    "graphs, kernels, or processed weights.",
    "VLLM_DCP_ASYNC_LSE_AG": "Eager-only opt-in side-stream overlap of W_UV "
    "mla_bmm with DCP LSE all_gather in v_first combine; guarded out of "
    "torch.compile and CUDA Graph capture/warmup.",
    "VLLM_KIMI_K3_OVERLAP_TOPK_QUANT_WITH_DOWN_PROJ": "Opt-in runtime stream "
    "schedule overlapping Kimi-K3 grouped top-k (main stream) and packed "
    "MXFP8 activation quantization (aux stream) behind routed_expert_down_proj "
    "on non-torch.compile decode batches; guarded out of torch.compile and "
    "does not alter compiled graphs, kernels, or processed weights.",
    "VLLM_PCIE_IPC_EAGER_MAX_ROWS": "Opt-in eager-mode row cap for startup "
    "FlashInfer PCIe IPC workspace sizing/calibration when --enforce-eager "
    "has no CUDA Graph capture sizes; does not alter compiled graphs, kernels, "
    "or processed weights.",
    "VLLM_PCIE_DMA_SHARDED_CG_CALIB": "Opt-in startup calibration timing mode "
    "for PcieDmaRing sharded all_gather/reduce_scatter curves; does not alter "
    "compiled graphs, kernels, or processed weights.",
    "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_SP_SHARED_OVERLAP": "Opt-in runtime "
    "stream overlap scheduling TP-sharded SP shared_experts on compute_stream "
    "concurrently with N-wave RDMA dispatch/combine; does not alter compiled "
    "graphs, kernels, or processed weights.",
}
