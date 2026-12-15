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
    "VLLM_DEEPEP_V2_DISPATCH_DTYPE": "Dtype of DeepEP v2 dispatch payloads.",
    "VLLM_FLASHINFER_RDMA_DISPATCH_DTYPE": "Dtype of RDMA MoE dispatch payloads: "
    "changes the prepare path and its tensors.",
    "VLLM_FLASHINFER_RDMA_COMBINE_DTYPE": "Dtype of RDMA MoE combine payloads.",
    "VLLM_FLASHINFER_RDMA_COMM_MODE": "RDMA MoE communication mode: selects the "
    "prepare/finalize path.",
    "VLLM_FLASHINFER_RDMA_DISPATCH_MODE": "RDMA MoE dispatch mode.",
    "VLLM_FLASHINFER_RDMA_COMBINE_MODE": "RDMA MoE combine mode.",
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
    "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_GREEN_CTX": "Hardware Green Context "
    "SM split of the RDMA expert pipeline.",
    "VLLM_DSV41_ENGRAM_CG_COMPUTE_AUX_STREAM": "Routes Engram host prefetch "
    "onto the pre-created compute Green Context aux stream during CUDA Graph "
    "capture.",
    "VLLM_DSV41_ENGRAM_CG_WKV_OVERLAP": "Overlaps next-layer Engram.wkv "
    "(non-persistent cuBLASLt) with L00/L13 expert-pipeline C1 inside CUDA "
    "Graphs.",
    "VLLM_OPT14C_M_ALIGN": "Allows cuBLASLt MXFP8 GEMMs on unaligned "
    "M % 16 != 0 via zero-copy padding and 128-row tile splitting.",
    "VLLM_OPT16_M16_ZEROPAD": "Eliminates cuBLASLt MXFP8 unaligned-M tail "
    "splits via localized 16-row zero-padding at producers.",
    "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_SPLIT_C1": "Controls split vs "
    "monolithic C1 combine in the RDMA expert pipeline.",
    "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ACCUMULATE_SHARED": "Accumulates "
    "routed outputs directly into shared_experts output in the RDMA expert "
    "pipeline.",
    "VLLM_DSV41_MHC_ASYNC_POST_FIRST": "Runs mHC PostCollapse before "
    "side-stream mhc_coefficients(has_post=False).",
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
    "VLLM_D15_UNCHAIN_COMBINE": "Unchains RDMA expert-pipeline combine waves "
    "with per-wave BF16 staging buffers and 1-kernel reduction.",
    "VLLM_D15_DRAFT_EXPERT_PIPELINE": "Enables uneven/2-wave RDMA expert "
    "pipeline for Draft 3L (DSpark) and non-divisible local expert counts.",
    "VLLM_D24_RDMA_EXPERT_PIPELINE_ALLOW_UNEVEN": "Allows uneven target-layer "
    "RDMA expert-pipeline wave partitions (e.g. EP16 E=26 9+9+8 or E=27 14+13) "
    "matching VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_WAVES in RDMA and EPLB.",
    "VLLM_D27_SPLIT_SHARED_EXPERTS_OVERLAP": "Splits shared_experts into "
    "w13 (W0 dispatch overlap) and w2 (tail-wave C_last combine overlap) "
    "inside the RDMA expert pipeline.",
    "VLLM_D28_C_LAST_SPLIT_SMS": "D28-B SM budget for tail-wave C(last) RDMA "
    "combine on primary c_last_stream when overlapping shared_experts.w2 "
    "under DISJOINT_COMM_GREEN_CTX=1.",
    "VLLM_D15_D0_BEFORE_SHARED": "Isolates low-M shared_experts onto compute "
    "GreenCtx moe_stream so D0 launches unblocked on comm GreenCtx.",
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE": "Chunked RDMA MoE pipeline.",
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
    "VLLM_D24_CHUNK_PIPELINE_SINGLE_CHUNK": "Routes single-chunk batches through "
    "the RDMA chunk pipeline side-stream path.",
    "VLLM_D26_CHUNK_PIPELINE_ADAPTIVE_CHUNKS": "D26-C adaptive 128-aligned "
    "balanced chunk splitting in the RDMA chunk pipeline.",
    "VLLM_D26_CHUNK_PIPELINE_TARGET_CHUNKS": "Target chunk count for D26-C "
    "adaptive RDMA chunk splitting.",
    "VLLM_D26_CHUNK_PIPELINE_MIN_SPLIT_TOKENS": "Minimum DP-max batch tokens "
    "for D26-C adaptive RDMA chunk splitting.",
    "VLLM_D26_CHUNK_PIPELINE_MIN_CHUNK_TOKENS": "Minimum per-chunk token floor "
    "for D26-C adaptive RDMA chunk splitting.",
    "VLLM_D26_CHUNK_PIPELINE_SPLIT_W2_MIN_TOKENS": "Chunk-size threshold gating "
    "split_w2 full-SM promotion in the RDMA chunk pipeline.",
    "VLLM_D26_CHUNK_PIPELINE_DISJOINT_GREEN_CTX": "Enables 3-way hardware-disjoint "
    "GreenCtx (disp + comb + compute) for full-duplex RDMA chunk pipeline.",
    "VLLM_D28_COMPACT_PREFILL_DISPATCH": "Enables compact 2D RDMA dispatch "
    "outputs and Humming GROUPED_CONTIGUOUS workspaces for chunk-pipelined "
    "EP prefill.",
    "VLLM_D26_RDMA_COMBINE_MICRO_OPT": "Selects FlashInfer SM120 planned NVFP4 "
    "combine micro-kernel mode (off, auto, all/w01, chunk4, w01_chunk8, "
    "force_chunk8) captured in RDMA MoE graphs.",
    "VLLM_D26_RDMA_LSA_P2P": "Selects FlashInfer SM120 NCCL LSA P2P transport "
    "domain (off, intra, same_numa, same_switch, all/hybrid) for RDMA MoE buffers.",
    "VLLM_D27_RDMA_LSA_FAST_COPY": "Enables FlashInfer D27 full-CTA LSA P2P "
    "copy and RDMA-first hybrid EP16/EP24 combine scheduling.",
    "VLLM_D27_RDMA_LSA_MAX_LOCAL_PEERS": "Symmetric degree cap on local LSA P2P "
    "peers per rank in FlashInfer RDMA buffers to guard against cross-switch cliffs.",
    "VLLM_DSV41_OVERLAP_QKV_COMBINE": "Overlaps next-layer mHC and QKV head "
    "projections with the deferred last chunk RDMA combine.",
    "VLLM_D16_L2_PREFETCH_BLOCK_KB": "Per-CTA TMA bulk L2 prefetch block "
    "size in KiB (default 2048 KiB = 32 chunks, 1 warp).",
    "VLLM_D16_L2_PREFETCH_STREAM": "CG-safe side-stream offload for "
    "Mode-1 TMA L2 attention weight prefetch.",
    "VLLM_D16_FAST_QROPE_FOOTER": "Vectorized 2D Q-RoPE and exact IEEE-754 "
    "MXFP8 footer KV insert kernel.",
    "VLLM_D16_QROPE_PREFILL_EVICT": "Streaming evict_first policy for large-M "
    "Prefill Q in D16 Q-RoPE footer kernel.",
    "VLLM_D16_LMHEAD_BF16_NN": "Pure-BF16 SM120 lm_head dispatch (NN cuBLASLt / "
    "CuTe-DSL Persistent TMA; zero quantization).",
    "VLLM_D16_LMHEAD_AUTOTUNE": "Timed cuBLASLt autotune for pure-BF16 SM120 lm_head.",
    "VLLM_D16_LMHEAD_REPLACE_WEIGHT": "Replaces untied lm_head weight with NN view.",
    "VLLM_D18_SM120_GATE_GEMM": "SM120 CuTe-DSL Persistent TMA Turnstile "
    "Split-K (or pinned cuBLASLt) BF16 router gate GEMM.",
    "VLLM_D18_SM120_GATE_MIN_M": "Minimum token count for D18 SM120 gate GEMM.",
    "VLLM_D18_SM120_GATE_AUTOTUNE": "Timed cuBLASLt autotune for D18 gate GEMM.",
    "VLLM_D18_SM120_GATE_AUX": "Also route _LowBatchReplicatedLinear above "
    "ll_bf16 range through D18 SM120 gate GEMM.",
    "VLLM_D18_SM120_GATE_CONFIG": "Optional tile/split-K override for D18 gate GEMM.",
    "VLLM_D18_SM120_GATE_MAX_DECODE_M": "Upper Decode token bound for D18 SM120 gate GEMM (D19_P1_D18_UNIFIED_GATES_V1).",
    "VLLM_D18_SM120_GATE_MIN_PREFILL_M": "Lower Prefill token bound for D18 SM120 gate GEMM.",
    "VLLM_D18_HUMMING_FUSED_W13_SILU_MXFP8": "D18 Humming W13 fused SiLU*Mul+MXFP8 epilogue mode.",
    "VLLM_D18_HUMMING_FUSED_W13_AUTO_GATE": "Automatic regime gating for D18 Humming W13 fused epilogue.",
    "VLLM_D21_HUMMING_MASKED_TUNE": "D21-1 SM120 Humming GROUPED_MASKED Track 1A + Prefill tile/stage refinement.",
    "VLLM_D22_HUMMING_PREFILL_C2": "D22 SM120 Humming large-E GROUPED_MASKED Prefill 48x256x128 2-CTA/SM tma_c=False override.",
    "VLLM_D21_MHC_POST_OPT": "D21-2 SM120 mHC PostCollapseV2Prefetch, StatsFinishV2, Prefill in-place residual and chunk=1024.",
    "VLLM_D22_TP8_FAST_ROUTING": "D22 SM120 PDL-chained FastTopk + FastAlign for Pure-TP8 decode up to 256 rows.",
    "VLLM_D23_MHC_OPT": "D23 SM120 mHC PostCollapseV2Prefetch full-M + write_aux Decode dispatch and Prefill Engram in-place residual.",
    "VLLM_D24_MHC_POST_CUTE": "D24 SM120 CuTe DSL PostOnlyV2Prefetch "
    "replacement for standalone mhc_post_tilelang boundaries.",
    "VLLM_D28_FUSED_FINAL_MHC_NORM": "D28-B SM120 CuTe DSL single-kernel "
    "final mhc_post + hc_collapse + RMSNorm fusion without residual_out write.",
    "VLLM_D26_PREFILL_MHC_PRENORM_OPT": "D26-A SM120 Prefill mHC fused "
    "PostPrenormFusedMma + CollapseNormStatsFinish / PDL BF16-MMA prenorm mode.",
    "VLLM_D26_PREFILL_MHC_M_TILES": "Optional row-tile override for D26-A "
    "SM120 Prefill mHC prenorm kernels.",
    "VLLM_D26_PREFILL_QUANT_OPT": "D26-B SM120 Prefill post-GEMM quantization "
    "and activation fusion (1-launch Q/KV norm+quant, contiguous inv-RoPE "
    "grouped quant, swizzled row quant, L2-striped shared gate_up+SiLU, and "
    "lowered OPT16 M16 zero-pad thresholds).",
    "VLLM_D27_EPLB_NODE_LOCALITY": "D27-A node-locality-aware multi-node EPLB "
    "placement and static per-node local replica lookup tables in fused EPLB "
    "routing kernels.",
    "VLLM_D27_EPLB_LOCAL_SPILLOVER_PCT": "D27-A constexpr spillover percentage "
    "compiled into node-local EPLB Triton routing kernels.",
    "VLLM_D27_TP8_SHARDED_VERIFY": "Pure-TP8 DSpark vocab-sharded verification, "
    "2-launch split-row top-p, and vocab-sharded DraftLogitsCache/Markov "
    "drafting: changes DraftLogitsCache layout and draft/target sampling paths.",
    "VLLM_D15_FAST_MASKED_SILU_MXFP8": "Persistent exact-row SM120 CuTe-DSL / "
    "Triton replacement for masked gated activation + MXFP8 quantization.",
    "VLLM_D15_DECODE_OVERLAP_QKV_COMBINE": "Decode C(last) deferral with TMA L2 "
    "attention weight prefetch and row-split mHC/QKV overlap.",
    "VLLM_D15_BATCH_SWA_METADATA": "Batched 2D Triton SWA metadata build and "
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
    "VLLM_PCIE_DMA_MAX_MB": "Capacity of the PCIe DMA ring for TP collectives; "
    "kept as a factor conservatively.",
    "VLLM_AG_RS_PCIE_DMA_MIN_MB": "Size from which TP all-gather and "
    "reduce-scatter use the PCIe DMA ring; kept as a factor conservatively.",
    "VLLM_AG_PCIE_DMA_DBO_MIN_KB": "DMA ring floor for all-gathers under DBO; "
    "kept as a factor conservatively.",
    "VLLM_RS_PCIE_DMA_CODEC": "Codec of DMA-ring reduce-scatters: changes "
    "collective results.",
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
    "VLLM_ROCM_KDA_MIXED_PREFILL_AKR": "AKR kernels for mixed KDA prefill "
    "(unregistered).",
    "VLLM_ROCM_KDA_MIXED_SPEC_FUSED": "Fused KDA path for mixed spec-decode "
    "batches (unregistered).",
    "VLLM_KIMI_AKR": "AKR kernel routes (unregistered; also in "
    "`AmdKernelsConfig.compile_factors`).",
    "VLLM_KIMI_AKR_DOWN_QUANT_MAX_M": "Row threshold of the AKR MoE down-proj "
    "quantization (unregistered).",
    "VLLM_KIMI_AKR_DRAFT_AR_MAX_ROWS": "Row threshold of the AKR drafter "
    "all-reduce (unregistered).",
    "VLLM_KIMI_AKR_KDA_IN_PROJ_MAX_M": "Row range of the AKR KDA input "
    "projection (unregistered).",
    "VLLM_KIMI_AKR_KDA_IN_PROJ_MIN_M": "Row range of the AKR KDA input "
    "projection (unregistered).",
    "VLLM_KIMI_AKR_KDA_IN_PROJ_VARIANT": "Kernel variant of the AKR KDA input "
    "projection (unregistered).",
    "VLLM_KIMI_AKR_KDA_PREFILL": "AKR kernels for KDA prefill (unregistered).",
    "VLLM_KIMI_AKR_KDA_PREFILL_IMPL": "Implementation of AKR KDA prefill "
    "(unregistered).",
    "VLLM_KIMI_AKR_MOE_MAX_M": "Row threshold of the AKR MoE kernels (unregistered).",
    "VLLM_KIMI_AKR_ROUTER_MAX_M": "Row threshold of the AKR router kernel "
    "(unregistered).",
    "VLLM_KIMI_AKR_SCORE_TOPK_ZERO_COUNTS": "Count zeroing in the AKR DSA "
    "score top-k kernel (unregistered).",
    "VLLM_KIMI_AKR_SHARED_AT": "Where AKR runs the shared expert (unregistered).",
    "AITER_CONFIG_FMOE": "AITER tuned fused-MoE configuration: selects the "
    "fused MoE kernel (unregistered).",
    "AITER_SITUV2_A4W4": "AITER SituV2 A4W4 MoE kernel override (unregistered).",
    "AITER_SITUV2_A4W4_FP8_INTER": "AITER SituV2 A4W4 MoE kernel with FP8 "
    "intermediates (unregistered).",
    "AITER_SITUV2_A8W4": "AITER SituV2 A8W4 MoE kernel override (unregistered).",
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
    "VLLM_D23_ADAPTIVE_SPEC_LADDER": "Scheduler-only adaptive speculation depth "
    "selection over the existing CUDA-graph-captured ladder; does not alter "
    "compiled graphs, kernels, or weights.",
    "VLLM_D23_ADAPTIVE_SPEC_CONFIG": "Hyperparameter overrides for the "
    "scheduler-only adaptive speculation depth controller.",
    "VLLM_D24_DP_PREFILL_PACE": "Scheduler-only cross-DP prefill chunk pacing "
    "over existing DP state sync; does not alter compiled graphs, kernels, or "
    "weights.",
    "VLLM_D24_DP_PREFILL_PACE_CONFIG": "Hyperparameter overrides for "
    "scheduler-only cross-DP prefill chunk pacing.",
    "VLLM_D24_SJF_ADAPTIVE_AGED": "Scheduler-only adaptive aged-lane budget "
    "escalation for residual_sjf prefill scheduling.",
    "VLLM_D24_SJF_ADAPTIVE_AGED_CONFIG": "Hyperparameter overrides for "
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
    "VLLM_D27_EPLB_LOCALITY_HOT_EXPERTS": "CPU-side EPLB placement quota for "
    "Top-K hot experts per node; does not alter compiled graphs, kernels, or "
    "processed weights.",
    "VLLM_D28_EPLB_GEMM_DIAG_INTERVAL": "Opt-in diagnostic sampling interval "
    "for per-layer EPLB/GEMM/CG-padding JSONL telemetry; does not alter "
    "compiled graphs, kernels, or processed weights.",
    "VLLM_D28_EPLB_GEMM_DIAG_PATH": "Output JSONL path template for D28 "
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
    "MC_ENABLE_DEST_DEVICE_AFFINITY": "Mooncake store transfer affinity "
    "(unregistered).",
    "NCCL_EP_TIMEOUT_MS": "Timeout of the FlashInfer EP all-to-all manager "
    "(unregistered).",
    "NCCL_IB_HCA": "NIC selection for weight-seed Mooncake transfers (unregistered).",
    "UCX_NET_DEVICES": "NIC selection for weight-seed Mooncake transfers "
    "(unregistered).",
    "VLLM_WARM_POOL_SOCKET": "Warm-pool control socket (unregistered).",
    # Locations and caching switches.
    "VLLM_WEIGHT_SNAPSHOT_DIR": "Where processed-weight snapshots live.",
    "VLLM_ENGRAM_THP_COLLAPSE_TIMEOUT_S": "Time budget for collapsing Engram "
    "host tables into huge pages.",
    "VLLM_KEEP_CHECKPOINT_PAGE_CACHE": "Controls Linux page-cache eviction of "
    "checkpoint shards during model loading; does not affect graphs or weights.",
    "VLLM_KEEP_CHECKPOINT_PAGE_CACHE_MIN_AVAIL_GIB": "Host MemAvailable GiB "
    "threshold for auto checkpoint page-cache retention during loading.",
    "VLLM_CUTE_DSL_COMPILE_CACHE": "Whether CuTe DSL compile results are "
    "cached; the kernels are the same.",
    "VLLM_CUTE_DSL_AOT_CACHE": "Whether CuTe DSL AOT results are cached; the "
    "kernels are the same.",
    "VLLM_KIMI_AKR_WARM_WORKERS": "Number of AKR warm-up compile workers; the "
    "kernels are the same (unregistered).",
    "CUTE_DSL_CACHE_DIR": "Cache directory location (unregistered).",
    "TILELANG_CACHE_DIR": "Cache directory location (unregistered).",
    "DG_JIT_CACHE_DIR": "Cache directory location (unregistered).",
}
