# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import functools
import json
import logging
import math
import os
import sys
import tempfile
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    VLLM_HOST_IP: str = ""
    VLLM_PORT: int | None = None
    VLLM_RPC_BASE_PATH: str = tempfile.gettempdir()
    VLLM_USE_MODELSCOPE: bool = False
    VLLM_USE_FASTOKENS: bool = False
    VLLM_RINGBUFFER_WARNING_INTERVAL: int = 60
    VLLM_NCCL_SO_PATH: str | None = None
    LD_LIBRARY_PATH: str | None = None
    VLLM_ROCM_SLEEP_MEM_CHUNK_SIZE: int = 256
    LOCAL_RANK: int = 0
    CUDA_VISIBLE_DEVICES: str | None = None
    VLLM_ENGINE_READY_TIMEOUT_S: int = 600
    VLLM_CHAT_TEMPLATE_RENDER_TIMEOUT: float = 30.0
    VLLM_CHAT_TEMPLATE_FUEL: int = 500000
    VLLM_API_KEY: str | None = None
    VLLM_DEBUG_LOG_API_SERVER_RESPONSE: bool = False
    S3_ACCESS_KEY_ID: str | None = None
    S3_SECRET_ACCESS_KEY: str | None = None
    S3_ENDPOINT_URL: str | None = None
    AZURE_STORAGE_CONNECTION_STRING: str | None = None
    AZURE_STORAGE_ACCOUNT_NAME: str | None = None
    AZURE_STORAGE_ENDPOINT_SUFFIX: str = "blob.core.windows.net"
    AZURE_STORAGE_SAS_TOKEN: str | None = None
    AZURE_STORAGE_ACCOUNT_KEY: str | None = None
    VLLM_MODEL_REDIRECT_PATH: str | None = None
    VLLM_CACHE_ROOT: str = os.path.expanduser("~/.cache/vllm")
    VLLM_CONFIG_ROOT: str = os.path.expanduser("~/.config/vllm")
    VLLM_USAGE_STATS_SERVER: str = "https://stats.vllm.ai"
    VLLM_NO_USAGE_STATS: bool = False
    VLLM_DO_NOT_TRACK: bool = False
    VLLM_USAGE_SOURCE: str = "production"
    VLLM_CONFIGURE_LOGGING: bool = True
    VLLM_LOGGING_LEVEL: str = "INFO"
    VLLM_LOGGING_PREFIX: str = ""
    VLLM_LOGGING_STREAM: str = "ext://sys.stdout"
    VLLM_LOGGING_CONFIG_PATH: str | None = None
    VLLM_LOGGING_COLOR: str = "auto"
    NO_COLOR: bool = False
    FORCE_COLOR: bool = False
    VLLM_LOG_STATS_INTERVAL: float = 10.0
    VLLM_TRACE_FUNCTION: int = 0
    VLLM_USE_FLASHINFER_SAMPLER: bool = True
    VLLM_PP_LAYER_PARTITION: str | None = None
    VLLM_CPU_KVCACHE_SPACE: int | None = None
    VLLM_CPU_OMP_THREADS_BIND: str = "auto"
    VLLM_CPU_NUM_OF_RESERVED_CPU: int | None = None
    VLLM_CPU_CI_ENV: bool = False
    VLLM_CPU_ATTN_SPLIT_KV: bool = True
    VLLM_ZENTORCH_WEIGHT_PREPACK: bool = True
    VLLM_CPU_INT4_W4A8: bool = True
    VLLM_XLA_CACHE_PATH: str = os.path.join(VLLM_CACHE_ROOT, "xla_cache")
    VLLM_XLA_CHECK_RECOMPILATION: bool = False
    VLLM_USE_FUSED_MQA_TOPK: bool = True
    VLLM_SPARSE_INDEXER_MAX_LOGITS_MB: int = 512
    VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB: int = 2048
    VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN: int = 8192
    VLLM_ADAPTIVE_VERIFICATION_MAX_VERIFY_TOKENS: int = 0
    VLLM_XPU_PP_MICROBATCH: bool = True
    VLLM_DISTRIBUTED_USE_SPLIT_GROUP: bool = False
    VLLM_XLA_USE_SPMD: bool = False
    VLLM_WORKER_MULTIPROC_METHOD: Literal["fork", "spawn"] = "fork"
    VLLM_ASSETS_CACHE: str = os.path.join(VLLM_CACHE_ROOT, "assets")
    VLLM_ASSETS_CACHE_MODEL_CLEAN: bool = False
    VLLM_IMAGE_FETCH_TIMEOUT: int = 5
    VLLM_VIDEO_FETCH_TIMEOUT: int = 30
    VLLM_AUDIO_FETCH_TIMEOUT: int = 10
    VLLM_MEDIA_CACHE: str = ""
    VLLM_MEDIA_CACHE_MAX_SIZE_MB: int = 5120
    VLLM_MEDIA_CACHE_TTL_HOURS: float = 24
    VLLM_MEDIA_FETCH_MAX_RETRIES: int = 3
    VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB: int = 256
    VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB: int = 256
    VLLM_MEDIA_URL_ALLOW_REDIRECTS: bool = True
    VLLM_MEDIA_LOADING_THREAD_COUNT: int = 8
    VLLM_MAX_AUDIO_CLIP_FILESIZE_MB: int = 25
    VLLM_MAX_AUDIO_DECODE_DURATION_S: int = 600
    VLLM_MAX_AUDIO_DECODE_BYTES: int = 268_435_456
    VLLM_MAX_AUDIO_PREPROCESS_WORKERS: int = max(1, min(os.cpu_count() or 1, 2))
    VLLM_MAX_EMBED_DECODE_BYTES: int = 2_147_483_648
    VLLM_MAX_IMAGE_PIXELS: int = 178_956_970
    VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES: int = 715_827_880
    VLLM_MAX_MEDIA_PREPROCESSING_BYTES: int = 715_827_880
    VLLM_VIDEO_LOADER_BACKEND: str = "opencv"
    VLLM_MEDIA_CONNECTOR: str = "http"
    VLLM_TARGET_DEVICE: str = "cuda"
    VLLM_MAIN_CUDA_VERSION: str = "13.2"
    VLLM_FLOAT32_MATMUL_PRECISION: Literal["highest", "high", "medium"] = "highest"
    VLLM_BATCH_INVARIANT: bool = False
    VLLM_TRITON_USE_TD: bool | None = None
    VLLM_GPU_SYNC_CHECK: Literal["warn", "error"] | None = None
    MAX_JOBS: str | None = None
    NVCC_THREADS: str | None = None
    VLLM_USE_PRECOMPILED: bool = False
    VLLM_USE_PRECOMPILED_RUST: bool = False
    VLLM_SKIP_PRECOMPILED_VERSION_SUFFIX: bool = False
    VLLM_DOCKER_BUILD_CONTEXT: bool = False
    VLLM_BUILD_COMMIT: str = "unknown"
    VLLM_BUILD_PIPELINE: str = "local"
    VLLM_BUILD_URL: str = ""
    VLLM_IMAGE_TAG: str = ""
    VLLM_KEEP_ALIVE_ON_ENGINE_DEATH: bool = False
    CMAKE_BUILD_TYPE: Literal["Debug", "Release", "RelWithDebInfo"] | None = None
    VERBOSE: bool = False
    VLLM_ALLOW_LONG_MAX_MODEL_LEN: bool = False
    VLLM_HTTP_TIMEOUT_KEEP_ALIVE: int = 5  # seconds
    VLLM_HTTP_MAX_REQUEST_BODY_SIZE: int = 32 * 1024 * 1024  # bytes
    VLLM_MAX_N_SEQUENCES: int = 16384
    VLLM_MAX_COMPLETION_PROMPTS: int = 1024
    VLLM_MAX_STOP_STRINGS: int = 4
    VLLM_MAX_STOP_TOKEN_IDS: int = 128
    VLLM_MAX_TOKENIZE_TOKENS: int | None = None
    VLLM_MAX_NUM_BAD_WORDS: int = 128
    VLLM_MAX_BAD_WORDS_TOTAL_TOKENS: int = 1024
    VLLM_PLUGINS: list[str] | None = None
    VLLM_LORA_RESOLVER_CACHE_DIR: str | None = None
    VLLM_LORA_RESOLVER_HF_REPO_LIST: str | None = None
    VLLM_USE_AOT_COMPILE: bool = False
    VLLM_USE_BYTECODE_HOOK: bool = True
    VLLM_FORCE_AOT_LOAD: bool = False
    VLLM_USE_MEGA_AOT_ARTIFACT: bool = False
    VLLM_COMPILE_ON_ONE_RANK: bool = False
    VLLM_USE_TRITON_AWQ: bool = False
    VLLM_FASTSAFETENSORS_QUEUE_SIZE: int = 0
    VLLM_TRITON_FORCE_FIRST_CONFIG: bool = False
    VLLM_TRITON_JIT_WARMUP_NUM_THREADS: int = 4
    VLLM_ALLOW_RUNTIME_LORA_UPDATING: bool = False
    VLLM_SKIP_P2P_CHECK: bool = True
    VLLM_PP_TRANSPORT: Literal["auto", "nccl", "copy_engine"] = "auto"
    VLLM_DISABLED_KERNELS: list[str] = []
    VLLM_USE_HW_AGNOSTIC: bool = False
    VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE: bool = True
    VLLM_GDN_DECODE_KERNEL: Literal["cuda", "triton"] = "cuda"
    VLLM_DISABLE_PYNCCL: bool = False
    VLLM_USE_OINK_OPS: bool = False
    VLLM_MXFP4_EMULATION_DEQUANT_AT_LOAD: bool = False
    VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD: bool = True
    VLLM_RESIDUAL_SP_MIN_TOKENS: int = 1024
    VLLM_ROCM_USE_AITER: bool = False
    VLLM_ROCM_USE_AITER_CUSTOM_AR: bool = True
    VLLM_ROCM_MUSE_MOE_REDUCE_DTYPE: str = "fp32"
    VLLM_ROCM_MUSE_MOE_ONLINE_QUANT: str = ""
    VLLM_ROCM_MUSE_SP_MIN_TOKENS: int = 1024
    VLLM_ROCM_USE_AITER_LINEAR: bool = True
    VLLM_ROCM_USE_AITER_LINEAR_HIPBMM: bool = False
    VLLM_ROCM_USE_AITER_MOE: bool = True
    VLLM_FP8_MOE_REQUANT: Literal["none", "mxfp4"] = "none"
    VLLM_FP8_MOE_REQUANT_ACT: Literal["a8w4", "a4w4", "a16w4"] = "a8w4"
    VLLM_ROCM_AITER_MOE_DISPATCH_POLICY: int = 0
    VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4: bool | None = None
    VLLM_ROCM_USE_AITER_MOE_SITUV2: Literal["auto", "a4w4", "a8w4", "a16w4"] = "auto"
    VLLM_ROCM_USE_AITER_RMSNORM: bool = True
    VLLM_ROCM_USE_AITER_MLA: bool = True
    VLLM_ROCM_AITER_MLA_ASM_PADDING: Literal["auto", "gluon", "asm"] = "auto"
    VLLM_ROCM_USE_AITER_MHA: bool = True
    VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA: bool = False
    VLLM_ROCM_USE_AITER_FLYDSL_SPARSE_MLA: bool = False
    VLLM_ROCM_AITER_FLYDSL_SPARSE_MLA_MIN_TOKENS: int = 160
    VLLM_ROCM_USE_AITER_TRITON_ROPE: bool = False
    VLLM_ROCM_USE_AITER_FP8BMM: bool = False
    VLLM_ROCM_USE_AITER_FP4BMM: bool = False
    VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION: bool = False
    VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS: bool = False
    VLLM_ROCM_USE_AITER_TRITON_GEMM: bool = True
    VLLM_ROCM_USE_SKINNY_GEMM: bool = True
    VLLM_ROCM_FP8_PADDING: bool = True
    VLLM_ROCM_KDA_MIXED_PREFILL_AKR: str = ""
    VLLM_ROCM_KDA_MIXED_SPEC_FUSED: bool = True
    VLLM_ROCM_MOE_PADDING: bool = True
    VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT: bool = False
    VLLM_ROCM_ENGRAM_HIP_VMM: bool = False
    VLLM_ENGRAM_PREFETCH_MAX_CTAS: int = 16
    VLLM_ENGRAM_PREFETCH_BLOCK_R: int | None = None
    VLLM_ENGRAM_LOW_M_MLP_OPT: bool = True
    VLLM_ENGRAM_SORT_MIN_ROWS: int | None = None
    VLLM_ENGRAM_DEFER_MIN_TOKENS: int = 512
    VLLM_ENGRAM_DP_SHARED_MEMORY_PER_NUMA: bool = False
    VLLM_ENGRAM_POOL_MASTER: str | None = None
    VLLM_ENGRAM_THP_COLLAPSE_TIMEOUT_S: float = 5.0
    VLLM_ENGRAM_CUMEM_POSIX_FD: bool = True
    VLLM_KEEP_CHECKPOINT_PAGE_CACHE: str = "auto"
    VLLM_KEEP_CHECKPOINT_PAGE_CACHE_MIN_AVAIL_GIB: float = 512.0
    VLLM_ROCM_PARALLEL_INDEX_TOPK: bool = False
    VLLM_ENABLE_V1_MULTIPROCESSING: bool = True
    VLLM_LOG_BATCHSIZE_INTERVAL: float = -1
    VLLM_DISABLE_COMPILE_CACHE: bool = False
    VLLM_REPLICATE_EMBED: bool = False
    VLLM_USE_LAYERNAME: bool = True
    VLLM_USE_RUST_FRONTEND: bool = False
    VLLM_USE_RUST_BENCH: bool = False
    VLLM_RUST_FRONTEND_PATH: str | None = "auto"
    VLLM_SERVER_DEV_MODE: bool = False
    VLLM_WEIGHT_SNAPSHOT_DIR: str | None = None
    VLLM_V1_OUTPUT_PROC_CHUNK_SIZE: int = 128
    VLLM_MLA_DISABLE: bool = False
    VLLM_RAY_PER_WORKER_GPUS: float = 1.0
    VLLM_RAY_BUNDLE_INDICES: str = ""
    VLLM_CUDART_SO_PATH: str | None = None
    VLLM_DP_RANK: int = 0
    VLLM_DP_RANK_LOCAL: int = -1
    VLLM_DP_SIZE: int = 1
    VLLM_USE_STANDALONE_COMPILE: bool = True
    VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME: bool = False
    VLLM_USE_BREAKABLE_CUDAGRAPH: bool = False
    VLLM_DP_MASTER_IP: str = "127.0.0.1"
    VLLM_DP_MASTER_PORT: int = 0
    VLLM_RANDOMIZE_DP_DUMMY_INPUTS: bool = False
    VLLM_RAY_DP_PACK_STRATEGY: Literal["strict", "fill", "span"] = "strict"
    VLLM_RAY_DP_PLACEMENT_NODE_IPS: str = ""
    VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY: str = ""
    VLLM_RAY_EXTRA_ENV_VARS_TO_COPY: str = ""
    VLLM_MARLIN_USE_ATOMIC_ADD: bool = False
    VLLM_HUMMING_ONLINE_QUANT_CONFIG: dict[str, Any] | None = None
    VLLM_HUMMING_INPUT_QUANT_CONFIG: dict[str, Any] | None = None
    VLLM_HUMMING_USE_F16_ACCUM: bool = False
    VLLM_HUMMING_MOE_PAD_N: int = 256
    VLLM_HUMMING_MOE_GEMM_TYPE: Literal["indexed", "grouped", "auto"] | None = None
    VLLM_B12X_MOE_FP4_FORCE_A16: bool = False
    VLLM_SP_MOE_WITHOUT_DP: bool = False
    VLLM_DSV41_TOKEN_PARALLEL: bool = False
    VLLM_DSV41_TOKEN_PARALLEL_MIN_TOKENS: int | None = None
    VLLM_DSV41_MXFP8_KV: bool = False
    VLLM_DSV41_ENGRAM_SHARD_WKV: bool = True
    VLLM_STRICT_QUANT_SCHEME: bool = False
    VLLM_DEEPEPLL_NVFP4_DISPATCH: bool = False
    VLLM_V1_USE_OUTLINES_CACHE: bool = False
    VLLM_TPU_USING_PATHWAYS: bool = False
    VLLM_USE_DEEP_GEMM: bool = True
    VLLM_MOE_USE_DEEP_GEMM: bool = True
    VLLM_USE_DEEP_GEMM_E8M0: bool = True
    VLLM_USE_DEEP_GEMM_TMA_ALIGNED_SCALES: bool = True
    VLLM_DCP_Q_REPLICATE: bool = False
    VLLM_DCP_ASYNC_LSE_AG: bool = False
    VLLM_USE_DIRECT_DCP_A2A: bool | None = None
    VLLM_USE_DIRECT_DCP_Q_GATHER: bool | None = None
    VLLM_USE_DIRECT_DCP_KV_GATHER: bool | None = None
    VLLM_DEEP_GEMM_WARMUP: Literal[
        "skip",
        "full",
        "relax",
    ] = "relax"
    VLLM_USE_FUSED_MOE_GROUPED_TOPK: bool = True
    VLLM_MOE_SKIP_PADDING: bool = True
    VLLM_STEP5_SHARD_SP_SHARED_EXPERT: bool = False
    VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT: bool = False
    VLLM_KIMI_AKR: str = ""
    VLLM_KIMI_AKR_DOWN_QUANT_MAX_M: str | None = None
    VLLM_KIMI_AKR_DRAFT_AR_MAX_ROWS: str | None = None
    VLLM_KIMI_AKR_KDA_IN_PROJ_MAX_M: str | None = None
    VLLM_KIMI_AKR_KDA_IN_PROJ_MIN_M: str | None = None
    VLLM_KIMI_AKR_KDA_IN_PROJ_VARIANT: str = ""
    VLLM_KIMI_AKR_KDA_PREFILL: str = ""
    VLLM_KIMI_AKR_KDA_PREFILL_IMPL: str = "auto"
    VLLM_KIMI_AKR_MOE_MAX_M: int | None = None
    VLLM_KIMI_AKR_ROUTER_MAX_M: str | None = None
    VLLM_KIMI_AKR_SCORE_TOPK_ZERO_COUNTS: bool = True
    VLLM_KIMI_AKR_SHARED_AT: str = "experts"
    VLLM_KIMI_AKR_WARM_WORKERS: int = 8
    VLLM_KIMI_K3_HYBRID_EP_MOE: bool = False
    VLLM_KIMI_K3_LOW_LATENCY_DECODE: bool = False
    VLLM_KIMI_K3_AUX_ATTN_RES_STREAM: bool = False
    VLLM_KIMI_K3_GEMM_AR: bool = True
    VLLM_KIMI_K3_MLA_BMM_MXFP8: bool = False
    VLLM_KIMI_K3_DSPARK_TP_MXFP8: bool = False
    VLLM_KIMI_K3_RING_HOP_OVERLAP: bool = False
    VLLM_KIMI_K3_RING_HOP_MIN_SHARD_ROWS: int = 1024
    VLLM_KIMI_K3_DSA_AG_DIRECT_MXFP8: bool = False
    VLLM_KIMI_K3_ATTN_RES_7168: bool = False
    VLLM_KIMI_K3_ATTN_RES_MXFP8_FUSE: bool = False
    VLLM_KIMI_K3_ATTN_RES_FUSE_MOE_ADD: bool = False
    VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE: bool = False
    VLLM_KIMI_K3_SM120_SP_AG_MXFP8: bool = False
    VLLM_KIMI_K3_OVERLAP_TOPK_QUANT_WITH_DOWN_PROJ: bool = False
    VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D: bool = False
    VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D_MIN_TOKENS: int = 8192
    VLLM_KIMI_K3_DEFER_LAST_COMBINE: int = 0
    VLLM_KIMI_K3_B300_WIDE_ATTENTION_MAX: int = 0
    VLLM_KIMI_K3_B300_WIDE_MOE_MAX: int = 0
    VLLM_KIMI_K3_B300_SHARDED_MARKOV_MAX_REQS: int = 64
    VLLM_KIMI_K3_B300_FP8_DS_MLA_FUSED_INDEXER: bool = False
    VLLM_KIMI_K3_B300_INDEXER_LOGITS_DTYPE: str = ""
    VLLM_KIMI_K3_B300_WIDE_MOE_SHARDED_FRONT: bool = False
    VLLM_KIMI_K3_B300_KDA_FUSED_WS_Q2: bool = False
    VLLM_KIMI_K3_B300_DCP8_TOPK_EXCHANGE: bool = False
    VLLM_KIMI_K3_B300_NATIVE_96HEAD_DS_MLA: bool = False
    VLLM_KIMI_K3_B300_FP8_DS_MLA_SPLIT_QUERY: bool = False
    VLLM_KIMI_K3_B300_DCP_WIDE_UNLOCK: bool = False
    VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_FUSION_MAX: int = 0
    VLLM_KIMI_K3_B300_WIDE_MOE_ENGINES: str = ""
    VLLM_KIMI_K3_B300_SHARDED_MARKOV_FUSED_SCATTER: bool = False
    VLLM_KIMI_K3_B300_PAD_SPEC_LADDER_GUARD: bool = False
    VLLM_KIMI_K3_B300_TOPK_EXCHANGE_DIGITS_MAX_ROWS: int = 0
    VLLM_KIMI_K3_B300_DCP_MERGE_LOCAL_TOPK: int = 0
    VLLM_KIMI_K3_B300_TOPK_EXCHANGE_FAST_RESCUE: bool = False
    VLLM_KIMI_K3_B300_TOPK_EXCHANGE_LOCAL_SPLIT_MID: bool = False
    VLLM_KIMI_K3_B300_TOPK_EXCHANGE_PDL_MAX_ROWS: int = -1
    VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_FUSE_ATTN_RES: bool = False
    VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_SCHEDULE: str = ""
    VLLM_KIMI_K3_B300_WIDE_ATTN_RES: bool = False
    VLLM_KIMI_K3_B300_WIDE_OPROJ_FUSION: bool = False
    VLLM_KIMI_K3_B300_PROJ_CUBLAS_MIN_ROWS: int = 0
    VLLM_KIMI_K3_B300_PROJ_SPLITK_EXACT_SMEM: bool = False
    VLLM_KIMI_K3_B300_PROJ_SPLITK_POLICY: str = ""
    VLLM_HUMMING_PREFILL_2CTA_MIN_M: int = 4097
    VLLM_SM120_DCP_COALESCED_QGATHER: bool = False
    VLLM_SM120_DCP_V_FIRST_AGRS: bool = False
    VLLM_MOE_SHARED_EXPERT_OVERLAP_TAIL_COMBINE: bool = False
    VLLM_ENABLE_GEMM_RS: bool = False
    VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER: bool = True
    VLLM_USE_FLASHINFER_MOE_INT4: bool = False
    VLLM_USE_LOCALITY_DOMAINS: bool = False
    VLLM_MOE_LOCALIZE_BACKFILL: bool = False
    VLLM_FLASHINFER_CUTEDSL_MOE_LOCALIZE_MEMSET_OVERLAP: bool = True
    VLLM_FLASHINFER_CUTEDSL_MOE_LOCALIZE_FREE_FULL_WEIGHTS: bool = False
    VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR: str | None = None
    VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS: list[str] | None = None
    VLLM_CUTE_DSL_COMPILE_CACHE: bool = False
    VLLM_CUTE_DSL_AOT_CACHE: bool = False
    VLLM_FLASHINFER_ALLREDUCE_BACKEND: Literal["auto", "trtllm", "mnnvl"] = "auto"
    VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE: int = 394 * 1024 * 1024
    VLLM_FLASHINFER_MOE_A2A_LOW_PRECISION_COMBINE: bool = False
    VLLM_FLASHINFER_MOE_EP_NOSYNC_UNIFIED: bool = False
    VLLM_FLASHINFER_MOE_EP_NOSYNC_MAX_TOKENS: int = 64
    VLLM_FLASHINFER_MOE_EP_NOSYNC_CAKE_MAX_ROWS: int = 512
    VLLM_FLASHINFER_MOE_EP_NOSYNC_CAKE_RETURN_CODEC: Literal["bf16", "int8"] = "bf16"
    VLLM_FLASHINFER_MOE_EP_NOSYNC_CAKE_TRANSPORT_TABLE: str = ""
    VLLM_FLASHINFER_RDMA_DISPATCH_DTYPE: Literal["auto", "fp8", "nvfp4", "bf16"] = (
        "auto"
    )
    VLLM_DEEPEP_V2_DISPATCH_DTYPE: Literal["auto", "fp8"] = "auto"
    VLLM_FLASHINFER_RDMA_COMBINE_DTYPE: Literal["bf16", "fp8", "nvfp4"] = "bf16"
    VLLM_FLASHINFER_RDMA_COMM_MODE: Literal["auto", "legacy", "coalesced"] = "auto"
    VLLM_FLASHINFER_RDMA_DISPATCH_MODE: Literal["legacy", "coalesced"] | None = None
    VLLM_FLASHINFER_RDMA_COMBINE_MODE: Literal["legacy", "coalesced"] | None = None
    VLLM_FLASHINFER_RDMA_DISPATCH_NUM_SMS: int | None = None
    VLLM_FLASHINFER_RDMA_COMBINE_NUM_SMS: int | None = None
    VLLM_FLASHINFER_RDMA_DISPATCH_NUM_CONTEXTS: int | None = None
    VLLM_FLASHINFER_RDMA_COMBINE_NUM_CONTEXTS: int | None = None
    VLLM_FLASHINFER_RDMA_COMBINE_REDUCTION: Literal[
        "fp32",
        "bf16_local_partial",
        "bf16_local_partial_planned",
        "nvfp4_local_partial",
        "nvfp4_local_partial_planned",
    ] = "fp32"
    VLLM_FLASHINFER_RDMA_TRAFFIC_CLASS: int | None = None
    VLLM_FLASHINFER_RDMA_NVFP4_GLOBAL_SCALE: float = 256.0
    VLLM_FLASHINFER_RDMA_MAX_CHUNK_TOKENS: int = 0
    VLLM_FLASHINFER_RDMA_MAX_TOP_K: int = 8
    VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE: bool = False
    VLLM_FLASHINFER_RDMA_LOW_M_SINGLE_WAVE_MAX_TOKENS: int = 0
    VLLM_FLASHINFER_RDMA_LOW_M_SMS: int = 16
    VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_GREEN_CTX: int = 0
    VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_SPLIT_C1: bool = False
    VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ACCUMULATE_SHARED: bool = True
    VLLM_FLASHINFER_RDMA_PIPELINE_FULL_SMS: int = 64
    VLLM_FLASHINFER_RDMA_PIPELINE_OVERLAP_SMS: int = 24
    VLLM_FLASHINFER_RDMA_PIPELINE_MOE_SMS: int | None = None
    VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_WAVES: int = 2
    VLLM_EPLB_ASYNC_MIN_LAYER_GAIN: float = 0.0
    VLLM_EPLB_ASYNC_MAX_LAYERS_PER_CYCLE: int = 0
    VLLM_EPLB_ASYNC_COMMIT_POLL_INTERVAL: int = 1
    VLLM_EPLB_MIN_MIGRATION_MATCH: bool = False
    VLLM_EPLB_WAVE_MINMAX: bool = False
    VLLM_EPLB_GEMM_DIAG_INTERVAL: int = 0
    VLLM_EPLB_GEMM_DIAG_PATH: str = ""
    VLLM_FLASHINFER_RDMA_PIPELINE_DISPATCH_SMS: int | None = None
    VLLM_FLASHINFER_RDMA_PIPELINE_COMBINE_SMS: int | None = None
    VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_DISJOINT_COMM_GREEN_CTX: bool = True
    VLLM_FLASHINFER_RDMA_UNCHAIN_COMBINE: str = "0"
    VLLM_FLASHINFER_RDMA_DRAFT_EXPERT_PIPELINE: str = "0"
    VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ALLOW_UNEVEN: bool = False
    VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS: bool = False
    VLLM_FLASHINFER_RDMA_SPLIT_SHARED_W2_ON_MOE_STREAM: bool = False
    VLLM_FLASHINFER_RDMA_1WAVE_SPLIT_SHARED_COMBINE: bool = False
    VLLM_FLASHINFER_RDMA_1WAVE_SHARED_OVERLAP_MODE: str = ""
    VLLM_FLASHINFER_RDMA_1WAVE_DISPATCH_SMS: int = 0
    VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_SMS: int = 0
    VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_GREEN_CTX: bool = False
    VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS: int = 0
    VLLM_FLASHINFER_RDMA_PRE_ENGRAM_C_LAST_COMM_CTX: bool = False
    VLLM_FLASHINFER_RDMA_DISPATCH_BEFORE_SHARED: str = "0"
    VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE: bool = False
    VLLM_FLASHINFER_RDMA_HYBRID_CHUNK_PIPELINE: bool = False
    VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_COMM_SMS: int = 32
    VLLM_FLASHINFER_RDMA_DBO_COMM_STREAM: bool = True
    VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FULL_DUPLEX: bool = False
    VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MOE_SMS: int | None = None
    VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_GREEN_CTX: int = 0
    VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FIRST_CHUNK_RATIO: float = 0.0
    VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FIRST_CHUNK_MAX_TOKENS: int = 0
    VLLM_FLASHINFER_RDMA_DEFER_LAST_COMBINE: bool = True
    VLLM_DSV41_OVERLAP_QKV_COMBINE: int = 0
    VLLM_D16_C_LAST_L2_PREFETCH: bool = True
    VLLM_L2_PREFETCH_BLOCK_KB: int = 2048
    VLLM_DSV41_L2_PREFETCH_STREAM: bool = False
    VLLM_DSV41_L2_PREFETCH_MAX_ROWS: int = 288
    VLLM_ASYNC_OUTPUT_NONBLOCKING_EVENT: bool = False
    VLLM_ASYNC_OUTPUT_POOLED_D2H: bool = False
    VLLM_UNIPROC_ASYNC_OUTPUT_POLL: bool = False
    VLLM_ASYNC_OUTPUT_POLL_SLEEP_US: int = -1
    VLLM_DSV41_FAST_QROPE_FOOTER: int = 1
    VLLM_DSV41_QROPE_PREFILL_EVICT: bool = False
    VLLM_SM120_BF16_LMHEAD: int = 0
    VLLM_SM120_BF16_LMHEAD_AUTOTUNE: bool = False
    VLLM_SM120_BF16_LMHEAD_REPLACE_WEIGHT: bool = False
    VLLM_SM120_GATE_GEMM: str = "atomic"
    VLLM_SM120_GATE_GEMM_ZERO_ELIM: str = "off"
    VLLM_SM120_GATE_GEMM_MIN_M: int = 0
    VLLM_SM120_GATE_GEMM_MAX_DECODE_M: int = 384
    VLLM_SM120_GATE_GEMM_MIN_PREFILL_M: int = 3072
    VLLM_SM120_GATE_GEMM_AUTOTUNE: bool = False
    VLLM_SM120_GATE_GEMM_AUX: bool = False
    VLLM_SM120_GATE_GEMM_CONFIG: str = ""
    VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE: int = 0
    VLLM_SPARSE_SWA_BATCH_METADATA: bool = False
    VLLM_HUMMING_SM120_TUNE: str = "1"
    VLLM_HUMMING_FUSED_W13_SILU_MXFP8: bool = False
    VLLM_HUMMING_FUSED_W13_AUTO_GATE: bool = True
    VLLM_HUMMING_FUSED_W13_SILU_MXFP8_MAX_M: int = 288
    VLLM_HUMMING_FUSED_W13_ROUND_BF16: bool = True
    VLLM_SM120_SPARSE_INDEXER_TP_SPLIT: bool = False
    VLLM_HUMMING_INDEXED_SM120_TUNE: bool = False
    VLLM_DSV41_TP_MHC_FFN_MXFP8: bool = False
    VLLM_DSV41_TP_PREFILL_MHC_FFN_MXFP8: bool = False
    VLLM_SHARED_EXPERTS_SILU_MXFP8_PAD_K: bool = False
    VLLM_DSV41_BOUNDARY_LOAD_FUSED: bool = False
    VLLM_PCIE_IPC_ALL_GATHER_8MB: bool = False
    VLLM_DSPARK_SHARDED_FUSED_MARKOV: bool = False
    VLLM_HUMMING_INDEXED_FUSED_W13_SILU_MXFP8: bool = False
    VLLM_HUMMING_INDEXED_W13_2CTA: bool = False
    VLLM_HUMMING_INDEXED_W13_2CTA_MIN_M: int | None = None
    VLLM_HUMMING_INDEXED_W2_2CTA: str = "auto"
    VLLM_HUMMING_INDEXED_LOW_M_OPT: bool = False
    VLLM_HUMMING_INDEXED_LOW_M_MAX_M: int = 48
    VLLM_HUMMING_INDEXED_PROFILE: str = ""
    VLLM_HUMMING_W2_EXACT_PAD_K: bool = False
    VLLM_DSV41_BOUNDARY_LOAD_SPLIT: int = 0
    VLLM_VOCAB_ALL_TO_ALL_PCIE_IPC: bool = False
    VLLM_VOCAB_ALL_TO_ALL_SLOT_MB: int | None = None
    VLLM_DSV41_MHC_COEFF_MMA: str = "0"
    VLLM_DSV41_MHC_COEFF_MAX_M_TILES: int = -1
    VLLM_DSV41_MHC_COEFF_PDL: bool = False
    VLLM_HUMMING_MASKED_TUNE: bool = True
    VLLM_HUMMING_MASKED_PREFILL_2CTA: bool = False
    VLLM_HUMMING_MASKED_LOW_M_OPT: str = ""
    VLLM_HUMMING_MASKED_LOW_M_MAX_M: int = 48
    VLLM_HUMMING_MASKED_PDL: bool = False
    VLLM_HUMMING_COMPACT_ROW_CAP: int = 0
    VLLM_HUMMING_COMPACT_ROW_CAP_DEVICE_GUARD: bool = False
    VLLM_DSV41_MHC_POST_V2_PREFETCH: bool = True
    VLLM_DSV41_TP_FAST_ROUTING: bool = False
    VLLM_DSV41_TP_FAST_ROUTING_FUSED: bool = False
    VLLM_DSV41_TP_FAST_ROUTING_FUSED_MAX_ROWS: int = 32
    VLLM_DSV41_MHC_POST_V2_PREFETCH_FULL_M: bool = True
    VLLM_DSV41_MHC_POST_CUTE: bool = False
    VLLM_DSV41_FUSED_FINAL_MHC_NORM: bool = True
    VLLM_DSV41_FUSE_WAVE_COMBINE_MHC: bool = False
    VLLM_DSV41_FUSE_AGRS_SHARED_MHC: bool = False
    VLLM_DSV41_FUSED_AR_POST_COLLAPSE: bool = False
    VLLM_DSV41_PREFILL_MHC_PRENORM: str = "0"
    VLLM_DSV41_PREFILL_MHC_M_TILES: int = -1
    VLLM_DSV41_PREFILL_MHC_COLLAPSE_OPT: bool = False
    VLLM_DSV41_PREFILL_MHC_BALANCED_CHUNK: bool = False
    VLLM_DSV41_PREFILL_MHC_FUSED_MAX_ROWS: int = 1536
    VLLM_DSV41_REPLAY_DIRECT_SCATTER: bool = False
    VLLM_DSPARK_UNIFIED_SWA_TAIL_TRIM: bool = False
    VLLM_ADAPTIVE_SPEC_LADDER: bool = False
    VLLM_ADAPTIVE_SPEC_LADDER_CONFIG: str = ""
    VLLM_DP_SYNC_DYNAMIC_SPEC_DEPTH: bool = True
    VLLM_DP_PREFILL_PACE: bool = False
    VLLM_DP_PREFILL_PACE_CONFIG: str = ""
    VLLM_PREFILL_COHORT_SYNC: bool = False
    VLLM_PREFILL_COHORT_CONFIG: str = ""
    VLLM_DP_PIECEWISE_SKEW_MIN_TOKENS: int = 512
    VLLM_DP_PIECEWISE_MAX_PAD_RATIO: float = 1.5
    VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SINGLE_CHUNK: bool = False
    VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_ADAPTIVE_CHUNKS: bool = False
    VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_TARGET_CHUNKS: int = 3
    VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MIN_SPLIT_TOKENS: int = 1536
    VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MIN_CHUNK_TOKENS: int = 512
    VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SPLIT_W2_MIN_TOKENS: int = -1
    VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_DISJOINT_GREEN_CTX: bool = False
    VLLM_FLASHINFER_RDMA_COMPACT_PREFILL_DISPATCH: bool = False
    VLLM_FLASHINFER_RDMA_COMBINE_MICRO: str = "0"
    VLLM_FLASHINFER_RDMA_LSA_P2P: str = "0"
    VLLM_FLASHINFER_RDMA_LSA_FAST_COPY: bool = False
    VLLM_FLASHINFER_RDMA_LSA_MAX_LOCAL_PEERS: int = 0
    VLLM_FLASHINFER_RDMA_GIN: int = 0
    VLLM_SJF_ADAPTIVE_AGED: bool = False
    VLLM_SJF_ADAPTIVE_AGED_CONFIG: str = ""
    VLLM_PREFILL_POST_GEMM_QUANT: bool = False
    VLLM_EPLB_NODE_LOCALITY: bool = False
    VLLM_EPLB_NODE_LOCALITY_HOT_EXPERTS: int = 0
    VLLM_EPLB_NODE_LOCALITY_SPILLOVER_PCT: int = 0
    VLLM_EPLB_REPLICA_ROUTING: str = "legacy"
    VLLM_DSPARK_VOCAB_SHARDED_VERIFY: bool = False
    VLLM_BF16_SAMPLER: bool = False
    VLLM_FAST_DP_SYNC_IFNAME: str = ""
    VLLM_FAST_DP_SYNC: bool = False
    VLLM_FAST_DP_SYNC_FORCE_VIRTUAL_NODES: int = 0
    VLLM_DSPARK_FUSED_MARKOV: bool = True
    VLLM_DSPARK_MARKOV_W2_QUANT: str = ""
    VLLM_DSPARK_MARKOV_L2_PERSIST: bool = False
    VLLM_DSPARK_MARKOV_LOWM_OPT: bool = False
    VLLM_DSV4_FUSED_TOPK_EPLB_SPLIT: bool = False
    VLLM_SPARSE_INDEXER_GROUPED_CANDIDATE_DECODE: bool = True
    VLLM_DSV41_OVERLAP_INDEXER_WQ_B: int = 0
    VLLM_DSV41_OVERLAP_INDEXER_WQ_B_MAX_TOKENS: int = 1024
    VLLM_SPARSE_INDEXER_SKIP_REDUNDANT_TOPK_FILL: bool = True
    VLLM_DSV41_ENGRAM_ALWAYS_SORT: bool = True
    VLLM_DSV41_MHC_COEFF_M_TILES_9: bool = True
    VLLM_DSV41_DECODE_MHC_POST_V2_MXFP8: bool = False
    VLLM_DSV41_MHC_POST_V2_UNQUANT_2CTA: bool = True
    VLLM_DSV41_MHC_POST_V2_UNQUANT_MIN_ROWS: int = 192
    VLLM_DSV41_MHC_POST_V2_MXFP8_MIN_BLOCKS: int = 1
    VLLM_DSV41_PREFILL_MHC_MXFP8: bool = True
    VLLM_PREFILL_QUANT_FUSION: bool = True
    VLLM_DSV41_Q_KV_NORM_MXFP8: bool = True
    VLLM_SHARED_EXPERTS_SILU_MXFP8: bool = True
    VLLM_WO_A_L2_STRIPE_QUANT: bool = True
    VLLM_PREFILL_WO_A_PLAN: str = "1"
    VLLM_PREFILL_WQ_B_MODE: str = "0"
    VLLM_PREFILL_WQ_B_L2_STRIPE: str = "0"
    VLLM_PREFILL_WQ_B_L2_STRIPE_ROWS: str = "1024"
    VLLM_DECODE_GEMV_TP8_PINS: bool = False
    VLLM_SM120_DECODE_GEMV_USE_B12X_ZCGEMV: str = "off"
    VLLM_SM120_DECODE_GEMV_B12X_ZCGEMV_MAX_M: int = 0
    VLLM_PCIE_IPC_TP8_ALL_REDUCE_OPT: str = "0"
    VLLM_PCIE_IPC_TP8_UNSTAGED_MAX_BYTES: int = 40960
    VLLM_CAKE_FUSED_MXFP8_MIN_TOKENS: int = 0
    VLLM_CAKE_FUSED_MXFP8_MIXED: bool = False
    VLLM_CAKE_FUSED_MXFP8_FAST_TAIL: bool = False
    VLLM_DSV41_METADATA_GRAPH_MAX_DP_KEYS: int = 4096
    VLLM_FLASHINFER_RDMA_C_LAST_STREAM: str = "auto"
    VLLM_FLASHINFER_RDMA_EXACT_ASYM_SHARED_COMM: bool = False
    VLLM_SM120_BF16_LMHEAD_WARMUP: bool = True
    VLLM_DSV41_MHC_POST_COLLAPSE_MIN_BLOCKS: int = 1
    VLLM_ENGRAM_RDMA_GID_INDEX: str = ""
    VLLM_ENGRAM_RDMA_HCA: str | None = None
    VLLM_ENGRAM_RDMA_TC: str = ""
    VLLM_DSV41_WQ_B_CUBLAS: str = "engram"
    VLLM_DSV41_ENGRAM_MHC_CHUNK_ROWS: int | None = None
    VLLM_DSV41_ENGRAM_FUSED_MHC: bool = True
    VLLM_DSV41_ENGRAM_HYBRID_WKV: bool = True
    VLLM_DSV41_MHC_OVERLAP_WGC: bool = True
    VLLM_DSV41_MHC_SKIP_NEXT_MIX: bool = True
    VLLM_DSV41_ENGRAM_WKV_HEAD_ROWS: str = "3328"
    VLLM_CAKE_FUSED_MXFP8: bool = True
    VLLM_CAKE_FUSED_MXFP8_DECODE: bool = True
    VLLM_CAKE_FUSED_MXFP8_SPLIT_MERGE: bool = True
    VLLM_CAKE_FUSED_MXFP8_H8: bool = False
    VLLM_DSV41_ENGRAM_CG_COMPUTE_AUX_STREAM: bool = True
    VLLM_DSV41_ENGRAM_CG_WKV_OVERLAP: bool = True
    VLLM_MXFP8_CUBLAS_UNALIGNED_M: bool = True
    VLLM_MXFP8_CUBLAS_M16_ZEROPAD: bool = True
    VLLM_MXFP8_CUBLAS_IN_CUDAGRAPH: bool = True
    VLLM_SM120_MXFP8_FLASHINFER_B12X_HYBRID: bool = False
    VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE: bool = False
    VLLM_SM120_SITU_MXFP8_ALLOW_SMALL_M: bool = False
    VLLM_TP8_FUSED_WO_A_MXFP8: bool = True
    VLLM_DSV41_MHC_ASYNC_POST_FIRST: bool = True
    VLLM_DSV41_MHC_ASYNC_POST_FIRST_MIN_ROWS: int = 0
    VLLM_DSV41_MHC_SIDE_MAX_M_TILES: int = 2
    VLLM_DSV41_MHC_DEFER_TO_EXPERT_PIPELINE: bool = True
    VLLM_DSV41_MHC_INPLACE_RESIDUAL: bool = True
    VLLM_DSV41_MHC_FUSE_MXFP8: bool = True
    VLLM_XGRAMMAR_CACHE_MB: int = 512
    VLLM_REGEX_COMPILATION_TIMEOUT_S: int = 5
    VLLM_MSGPACK_ZERO_COPY_THRESHOLD: int = 256
    VLLM_ALLOW_INSECURE_SERIALIZATION: bool = False
    VLLM_DISABLE_REQUEST_ID_RANDOMIZATION: bool = False
    VLLM_NIXL_SIDE_CHANNEL_HOST: str = "localhost"
    VLLM_NIXL_SIDE_CHANNEL_PORT: int = 5600
    VLLM_P2P_SIDE_CHANNEL_HOST: str = "localhost"
    VLLM_P2P_SIDE_CHANNEL_PORT: int = 5710
    VLLM_P2P_MAX_PEERS: int = 128
    VLLM_P2P_HANDSHAKE_TIMEOUT_S: int = 30
    VLLM_P2P_IDLE_TIMEOUT_S: int = 300
    VLLM_P2P_TRANSFER_STALL_TIMEOUT_S: float = 20.0
    VLLM_EC_SIDE_CHANNEL_HOST: str = ""
    VLLM_EC_SIDE_CHANNEL_PORT: int = 0
    VLLM_MOONCAKE_BOOTSTRAP_PORT: int = 8998
    VLLM_MOONCAKE_STORE_TIER_LOG: bool = False
    VLLM_MOONCAKE_STORE_SELECTIVE_LEASE: bool = False
    VLLM_MOONCAKE_LOAD_RECV_THREADS: int = 1
    VLLM_MOONCAKE_DISK_STAGING_USABLE_RATIO: float = 0.9
    VLLM_MOONCAKE_SAVED_KEY_CACHE_MAX_ENTRIES: int = 262144
    VLLM_MOONCAKE_SAVED_KEY_CACHE_TTL_S: float = 300.0
    MOONCAKE_PREFERRED_SEGMENT: str | None = None
    MOONCAKE_REQUESTER_LOCAL_HOSTNAME: str | None = None
    VLLM_MAX_TOKENS_PER_EXPERT_FP4_MOE: int = 163840
    VLLM_TOOL_PARSE_REGEX_TIMEOUT_SECONDS: int = 1
    VLLM_ENFORCE_STRICT_TOOL_CALLING: bool = True
    VLLM_BEAM_ALWAYS_CONSTRAIN_OUTPUT: bool = True
    VLLM_MQ_MAX_CHUNK_BYTES_MB: int = 16
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS: int = 300
    VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS: int = 5
    VLLM_KV_CACHE_LAYOUT: (
        Literal["LBNHC", "LBHNC", "LHBNC", "NHD", "HND", "BLHNC", "BLNHC", "BHLNC"]
        | None
    ) = None
    VLLM_SSM_CONV_STATE_LAYOUT: Literal["SD", "DS"] | None = None
    VLLM_DECOUPLE_SSM_KV_PAGES: bool = False
    VLLM_COMPUTE_NANS_IN_LOGITS: bool = False
    VLLM_RAISE_ON_LOGIT_NANS: bool = False
    VLLM_CONFIDENTIAL_COMPUTE: str | None = None
    VLLM_ROCM_QUICK_REDUCE_QUANTIZATION: Literal[
        "FP", "INT8", "INT6", "INT4", "INT3", "NONE"
    ] = "NONE"
    VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16: bool = True
    VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB: int | None = None
    VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB: int | None = None
    VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB: int | None = None
    VLLM_ROCM_VIT_FP8_PAD_HEAD_DIM: int = 16
    VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT: int = 480
    VLLM_MOONCAKE_CONNECTOR_TIMEOUT: float = 30.0
    VLLM_ENABLE_CUDAGRAPH_GC: bool = False
    VLLM_CUDAGRAPH_WARMUP_ALL: bool = False
    VLLM_LOOPBACK_IP: str = ""
    VLLM_ALLOW_CHUNKED_LOCAL_ATTN_WITH_HYBRID_KV_CACHE: bool = True
    VLLM_ENABLE_RESPONSES_API_STORE: bool = False
    VLLM_ENABLE_COHERE_API: bool = False
    VLLM_HAS_FLASHINFER_CUBIN: bool = False
    VLLM_ROCM_FP8_MFMA_PAGE_ATTN: bool = False
    VLLM_ALLREDUCE_USE_SYMM_MEM: bool = True
    VLLM_ALLREDUCE_USE_FLASHINFER: bool = True
    VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC: bool = False
    VLLM_TP_AG_RS_USE_FLASHINFER_PCIE_IPC: bool = False
    VLLM_DP_AG_RS_USE_FLASHINFER_PCIE_IPC: bool = False
    VLLM_SPARSE_INDEXER_TP_SPLIT: bool = False
    VLLM_SPARSE_MLA_SM120_DECODE_CHUNK: int = 180
    VLLM_PCIE_DMA_MAX_MB: int = 0
    VLLM_PCIE_DMA_SHARDED_EAGER_REPLAY: bool | None = None
    VLLM_AG_RS_PCIE_DMA_MIN_MB: int = 0
    VLLM_AG_RS_PCIE_DMA_MIN_KB: int = 0
    VLLM_AG_PCIE_DMA_DBO_MIN_KB: int = 0
    VLLM_RS_PCIE_DMA_CODEC: str = ""
    VLLM_AG_PCIE_DMA_CODEC: str = ""
    VLLM_PCIE_DMA_AR_CODEC: str = ""
    VLLM_PCIE_DMA_PAD_NONUNIFORM_AG_RS: bool = False
    VLLM_PCIE_DMA_PAD_NONUNIFORM_MAX_RATIO: float = 8.0
    VLLM_PCIE_DMA_RAGGED_AG_RS: bool = True
    VLLM_PCIE_AG_FUSED_PACK: bool = False
    VLLM_AGRS_ASYNC_PIPELINE: bool = False
    VLLM_AGRS_ASYNC_PIPELINE_MIN_SPLIT_TOKENS: int = 6144
    VLLM_AGRS_ASYNC_PIPELINE_SPLIT_SHARED: str = "auto"
    VLLM_TUNED_CONFIG_FOLDER: str | None = None
    VLLM_ENABLE_STARTUP_PLAN: bool = False
    VLLM_GPT_OSS_SYSTEM_TOOL_MCP_LABELS: set[str] = set()
    VLLM_USE_EXPERIMENTAL_PARSER_CONTEXT: bool = False
    VLLM_GPT_OSS_HARMONY_SYSTEM_INSTRUCTIONS: bool = False
    VLLM_SYSTEM_START_DATE: str | None = None
    VLLM_TOOL_JSON_ERROR_AUTOMATIC_RETRY: bool = False
    VLLM_CUSTOM_SCOPES_FOR_PROFILING: bool = False
    VLLM_NVTX_SCOPES_FOR_PROFILING: bool = False
    VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES: bool = True
    VLLM_OBJECT_STORAGE_SHM_BUFFER_NAME: str | None = None
    VLLM_DEEPEP_BUFFER_SIZE_MB: int = 1024
    VLLM_DEEPEP_HIGH_THROUGHPUT_FORCE_INTRA_NODE: bool = False
    VLLM_MORI_EP_V2: bool | None = None
    VLLM_MORI_DISPATCH_INTER_KERNEL_SWITCH_THRESHOLD: int = 256
    VLLM_DEEPEP_LOW_LATENCY_USE_MNNVL: bool = False
    VLLM_DEEPEP_V2_ALLOW_HYBRID_MODE: bool = True
    VLLM_DEEPEP_V2_PREFER_OVERLAP: bool = False
    VLLM_DEEPEP_V2_ALLOW_MULTIPLE_REDUCTION: bool = False
    VLLM_DBO_COMM_SMS: int = 20
    VLLM_DBO_GREEN_CTX: bool = False
    VLLM_COMM_GREEN_CTX_SMS: int | float | None = None
    VLLM_PATTERN_MATCH_DEBUG: str | None = None
    VLLM_DEBUG_DUMP_PATH: str | None = None
    VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE: bool = True
    VLLM_ENABLE_INDUCTOR_COORDINATE_DESCENT_TUNING: bool = True
    VLLM_USE_NCCL_SYMM_MEM: bool = False
    VLLM_NCCL_INCLUDE_PATH: str | None = None
    VLLM_GC_DEBUG: str = ""
    VLLM_WORKER_GC_FREEZE: bool = False
    VLLM_WORKER_GC_INTERVAL_STEPS: int = 0
    VLLM_DEBUG_WORKSPACE: bool = False
    VLLM_DISABLE_SHARED_EXPERTS_STREAM: bool = False
    VLLM_MOE_L2_PREFETCH: bool = False
    VLLM_DISABLE_DSV4_MEGAMOE_SHARED_EXPERT_FUSION: bool = False
    VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES: int = 0
    VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD: int = 256
    VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD: int = 1024
    VLLM_COHERE2_ATTN_MOE_DUAL_STREAM_TOKEN_THRESHOLD: int = 256
    VLLM_COMPILE_CACHE_SAVE_FORMAT: Literal["binary", "unpacked"] = "binary"
    VLLM_LOG_MODEL_INSPECTION: bool = False
    VLLM_DEBUG_MFU_METRICS: bool = False
    VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY: bool = False
    VLLM_WEIGHT_OFFLOADING_DISABLE_UVA: bool = False
    VLLM_RELOAD_MODE: Literal["auto", "layerwise", "direct"] = "auto"
    VLLM_KV_OFFLOAD_MAX_BATCH_DESCRIPTORS: int = 0
    VLLM_WSL2_ENABLE_PIN_MEMORY: bool = False
    VLLM_DISABLE_LOG_LOGO: bool = False
    VLLM_LORA_DISABLE_PDL: bool = False
    VLLM_ENABLE_CUDA_COMPATIBILITY: bool = False
    VLLM_CUDA_COMPATIBILITY_PATH: str | None = None
    VLLM_SKIP_MODEL_NAME_VALIDATION: bool = False
    """If set, vLLM will skip model name validation in API requests.
    This allows any model name to be accepted in the 'model' field of requests,
    making the server model-name agnostic. Useful for proxy/gateway scenarios."""
    VLLM_ELASTIC_EP_SCALE_UP_LAUNCH: bool = False
    VLLM_ELASTIC_EP_DRAIN_REQUESTS: bool = False
    VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS: bool = True
    VLLM_XPU_SUPPORT_FP8_QUERY: bool | None = None
    VLLM_XPU_USE_SAMPLER_KERNEL: bool = True
    VLLM_XPU_INC_WNA16_BACKEND: Literal["auto", "ark", "w4a16", "w4a8"] = "auto"
    VLLM_LORA_ENABLE_DUAL_STREAM: bool = False
    VLLM_GPU_NIC_PCIE_MAPPING: str = ""
    VLLM_NIC_SELECTION_VARS: str = ""
    VLLM_WEIGHT_CACHE_RDMA_HOST: str | None = None
    VLLM_WEIGHT_CACHE_RDMA_DEVICE: str | None = None
    VLLM_WEIGHT_CACHE_RDMA_PROTOCOL: str | None = None
    VLLM_ENABLE_HPC_OPS: bool = False
    VLLM_REQUEST_BODY_LOG_LEVEL: str = "DEBUG"
    VLLM_TEST_FORCE_LOAD_FORMAT: str = "dummy"
    VLLM_MOE_ROUTING_SIMULATION_STRATEGY: str = ""
    VLLM_PROCESS_NAME_PREFIX: str = "VLLM"
    VLLM_USE_SIMPLE_KV_OFFLOAD: bool = False
    VLLM_USE_SPINLOOP_EXT: bool = False
    VLLM_SKIP_VERSION_SUFFIX: bool = False
    VLLM_DSPARK_SUFFIX_MIN_N: int = 0
    VLLM_DSPARK_SUFFIX_MAX_N: int = 16
    VLLM_DSPARK_SUFFIX_MAX_WINDOW: int = 131072
    VLLM_DSPARK_SUFFIX_SKIP_MAX_REQS: int = 0
    VLLM_K3_FUSED_INDEXER_PREP: bool = True
    VLLM_K3_KDA_FB_STRIDED: bool = True
    VLLM_K3_LATENT_NORM_UP_PROJ: bool = True
    VLLM_K3_SP_PREFILL: bool = False
    VLLM_K3_SP_PREFILL_MIN_TOKENS: int = 4096
    VLLM_K3_SP_PREFILL_OPT_BARRIERS: bool = True
    VLLM_ROCM_DSA_MULTISTREAM: bool = False
    VLLM_KIMI_K3_ROUTER_OVERLAP_STREAM: bool = False
    VLLM_DCP_MIXED_PREFILL_GATHER: bool = True
    VLLM_DCP_GATHER_MAX_TOKENS: int = 262144
    VLLM_SIMPLE_CPU_OFFLOAD_SETTLE_LOAD_STEPS: bool = False
    VLLM_DP_SETTLE_KV_LOAD_STEPS: bool = False
    VLLM_DSV41_BOUNDARY_REPLAY_COALESCE_STEPS: int = 1
    VLLM_DSV41_BOUNDARY_REPLAY_COALESCE_MAX_QUEUE: int = 0
    VLLM_DSV41_BOUNDARY_REPLAY_SOFT_MAX_TOKENS: int = 0
    VLLM_DSV41_BOUNDARY_REPLAY_ESCALATE_QUEUE: int = 3
    VLLM_DSV41_BOUNDARY_REPLAY_ESCALATE_STEP_TOKENS: int = 128
    VLLM_DSV41_BOUNDARY_REPLAY_WHOLE_REQUEST: bool = False
    VLLM_DSV41_BOUNDARY_DECODER_DENSE_CG_SIZES: bool = False
    VLLM_DSV41_BOUNDARY_DECODER_LOCAL_PAD: bool = False
    VLLM_CPU_OFFLOAD_DEPRIORITIZE_SUPERSEDED_SSM: bool = True


def get_default_cache_root():
    return os.getenv(
        "XDG_CACHE_HOME",
        os.path.join(os.path.expanduser("~"), ".cache"),
    )


def get_default_config_root():
    return os.getenv(
        "XDG_CONFIG_HOME",
        os.path.join(os.path.expanduser("~"), ".config"),
    )


def maybe_convert_int(value: str | None) -> int | None:
    if value is None:
        return None
    return int(value)


def maybe_convert_bool(value: str | None) -> bool | None:
    if value is None:
        return None
    return bool(int(value))


def maybe_convert_json_str_or_file(value: str | None) -> dict[str, Any] | None:
    if value is None:
        return None
    if os.path.exists(value):
        with open(value) as f:
            return json.load(f)
    return json.loads(value)


def disable_compile_cache() -> bool:
    return bool(int(os.getenv("VLLM_DISABLE_COMPILE_CACHE", "0")))


def use_aot_compile() -> bool:
    default_value = "0" if disable_compile_cache() else "1"

    return os.environ.get("VLLM_USE_AOT_COMPILE", default_value) == "1"


def use_mega_aot_artifact():
    default_value = "1" if use_aot_compile() else "0"

    return os.environ.get("VLLM_USE_MEGA_AOT_ARTIFACT", default_value) == "1"


def compile_on_one_rank() -> bool:
    from vllm.platforms import current_platform
    from vllm.utils.torch_utils import is_torch_equal_or_newer

    if not is_torch_equal_or_newer("2.14.0.dev"):
        return False
    # Inductor implements the mode for CUDA/ROCm and XPU only.
    if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
        return False
    return os.environ.get("VLLM_COMPILE_ON_ONE_RANK", "0") == "1"


def env_with_choices(
    env_name: str,
    default: str | None,
    choices: list[str] | Callable[[], list[str]],
    case_sensitive: bool = True,
) -> Callable[[], str | None]:
    """Create a lambda that validates environment variable against allowed choices.

    Args:
        env_name: Name of the environment variable
        default: Default value if not set (can be None)
        choices: List of valid string options or callable that returns list
        case_sensitive: Whether validation should be case sensitive

    Returns:
        Lambda function for environment_variables dict

    """

    def _get_validated_env() -> str | None:
        value = os.getenv(env_name)
        if value is None:
            return default

        # Resolve choices if it's a callable (for lazy loading)
        actual_choices = choices() if callable(choices) else choices

        if not case_sensitive:
            check_value = value.lower()
            check_choices = [choice.lower() for choice in actual_choices]
        else:
            check_value = value
            check_choices = actual_choices

        if check_value not in check_choices:
            raise ValueError(
                f"Invalid value '{value}' for {env_name}. "
                f"Valid options: {actual_choices}."
            )

        return value

    return _get_validated_env


def env_list_with_choices(
    env_name: str,
    default: list[str],
    choices: list[str] | Callable[[], list[str]],
    case_sensitive: bool = True,
) -> Callable[[], list[str]]:
    """Create a lambda that validates environment variable
    containing comma-separated values against allowed choices

    Args:
        env_name: Name of the environment variable
        default: Default list of values if not set
        choices: List of valid string options or callable that returns list
        case_sensitive: Whether validation should be case sensitive

    Returns:
        Lambda function for environment_variables
        dict that returns list of strings

    """

    def _get_validated_env_list() -> list[str]:
        value = os.getenv(env_name)
        if value is None:
            return default

        # Split comma-separated values and strip whitespace
        values = [v.strip() for v in value.split(",") if v.strip()]

        if not values:
            return default

        # Resolve choices if it's a callable (for lazy loading)
        actual_choices = choices() if callable(choices) else choices

        # Validate each value
        for val in values:
            if not case_sensitive:
                check_value = val.lower()
                check_choices = [choice.lower() for choice in actual_choices]
            else:
                check_value = val
                check_choices = actual_choices

            if check_value not in check_choices:
                raise ValueError(
                    f"Invalid value '{val}' in {env_name}. "
                    f"Valid options: {actual_choices}."
                )

        return values

    return _get_validated_env_list


def env_set_with_choices(
    env_name: str,
    default: list[str],
    choices: list[str] | Callable[[], list[str]],
    case_sensitive: bool = True,
) -> Callable[[], set[str]]:
    """Creates a lambda which that validates environment variable
    containing comma-separated values against allowed choices which
    returns choices as a set.
    """

    def _get_validated_env_set() -> set[str]:
        return set(env_list_with_choices(env_name, default, choices, case_sensitive)())

    return _get_validated_env_set


def get_vllm_port() -> int | None:
    """Get the port from VLLM_PORT environment variable.

    Returns:
        The port number as an integer if VLLM_PORT is set, None otherwise.

    Raises:
        ValueError: If VLLM_PORT is a URI, suggest k8s service discovery issue.

    """
    if "VLLM_PORT" not in os.environ:
        return None

    port = os.getenv("VLLM_PORT", "0")

    try:
        return int(port)
    except ValueError as err:
        from urllib3.util import parse_url

        parsed = parse_url(port)
        if parsed.scheme:
            raise ValueError(
                f"VLLM_PORT '{port}' appears to be a URI. "
                "This may be caused by a Kubernetes service discovery issue,"
                "check the warning in: https://docs.vllm.ai/en/latest/configuration/env_vars.html"
            ) from None
        raise ValueError(f"VLLM_PORT '{port}' must be a valid integer") from err


# The start-* and end* here are used by the documentation generator
# to extract the used env vars.

# --8<-- [start:env-vars-definition]

logger = logging.getLogger(__name__)


def _resolve_rust_cli_path() -> str | None:
    """Resolve the vllm-rs binary path.

    Returns None unless VLLM_USE_RUST_FRONTEND or VLLM_USE_RUST_BENCH is enabled.
    When enabled, resolves VLLM_RUST_FRONTEND_PATH ("auto" by default)
    to the actual binary path.
    """
    use_rust = bool(int(os.environ.get("VLLM_USE_RUST_FRONTEND", "0"))) or bool(
        int(os.environ.get("VLLM_USE_RUST_BENCH", "0"))
    )
    raw = os.environ.get("VLLM_RUST_FRONTEND_PATH", "auto")

    if not use_rust:
        if os.environ.get("VLLM_RUST_FRONTEND_PATH") is not None:
            logger.warning(
                "VLLM_RUST_FRONTEND_PATH is set without enabling "
                "VLLM_USE_RUST_FRONTEND or VLLM_USE_RUST_BENCH. "
                "Set one of them to 1 to use the vllm-rs binary."
            )
        return None

    if raw.lower() in ("auto", "1", "true"):
        pkg_dir = os.path.dirname(os.path.abspath(__file__))
        candidate = os.path.join(pkg_dir, "vllm-rs")
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate

        raise FileNotFoundError(
            "VLLM_RUST_FRONTEND_PATH=auto but the vllm-rs binary was "
            f"not found at {candidate}. "
            "Build with setuptools-rust or set the path explicitly."
        )
    return raw


def _parse_comm_green_ctx_sms() -> int | float | None:
    """Parse VLLM_COMM_GREEN_CTX_SMS as an explicit SM count or GPU fraction.

    Integer strings (e.g. "16", "24", "32", "48", "64", "80") specify an
    explicit SM count ("0" disables). Floating-point strings in (0, 1)
    (e.g. "0.15", "0.25") specify a fractional share of device SMs.
    """
    raw = os.getenv("VLLM_COMM_GREEN_CTX_SMS")
    if raw is None or not raw.strip():
        return None
    val = raw.strip()
    try:
        return int(val)
    except ValueError:
        frac = float(val)
        if not math.isfinite(frac):
            raise ValueError(
                f"VLLM_COMM_GREEN_CTX_SMS must be finite, got {raw!r}."
            ) from None
        if frac <= 0.0:
            return 0
        if frac >= 1.0:
            raise ValueError(
                "VLLM_COMM_GREEN_CTX_SMS fractional value must be in (0, 1); "
                f"use an integer for an explicit SM count, got {raw!r}."
            ) from None
        return frac


# Environment variables that were removed, mapped to a migration hint. Setting
# one is an error rather than an "unknown variable" warning.
removed_environment_variables: dict[str, str] = {
    "VLLM_MARLIN_INPUT_DTYPE": (
        "Marlin no longer supports 8-bit activations. Use "
        "`--quantization humming` and set the activation dtype with "
        'VLLM_HUMMING_INPUT_QUANT_CONFIG, e.g. \'{"dtype":"int8"}\'.'
    ),
}

# Kimi-K3.1 AMD per-kernel sub-switches (`VLLM_KIMI_AKR_<NAME>` of the akr_dsa,
# akr_nonlayer and akr_switch SWITCHES and of akr_indexer_prefill), read raw: each
# reader decides what unset means for its kernel.
KIMI_AKR_SUB_SWITCHES = (
    "VLLM_KIMI_AKR_PROLOGUE",
    "VLLM_KIMI_AKR_SCORE_TOPK",
    "VLLM_KIMI_AKR_GATHER_MERGE",
    "VLLM_KIMI_AKR_QGATHER",
    "VLLM_KIMI_AKR_SPARSE_MLA",
    "VLLM_KIMI_AKR_COMBINE",
    "VLLM_KIMI_AKR_EMBED",
    "VLLM_KIMI_AKR_LMHEAD",
    "VLLM_KIMI_AKR_SHARDED",
    "VLLM_KIMI_AKR_TOPP",
    "VLLM_KIMI_AKR_MARKOV",
    "VLLM_KIMI_AKR_CTXPROJ",
    "VLLM_KIMI_AKR_DMLP",
    "VLLM_KIMI_AKR_DMLA",
    "VLLM_KIMI_AKR_DAR",
    "VLLM_KIMI_AKR_DQKV",
    "VLLM_KIMI_AKR_DCTXKV",
    "VLLM_KIMI_AKR_FINALNORM",
    "VLLM_KIMI_AKR_KDA_DECODE",
    "VLLM_KIMI_AKR_KDA_IN_PROJ",
    "VLLM_KIMI_AKR_ROUTER",
    "VLLM_KIMI_AKR_EXPERTS",
    "VLLM_KIMI_AKR_DOWN_QUANT",
    "VLLM_KIMI_AKR_LATENT_AR",
    "VLLM_KIMI_AKR_SLOT_FOLD",
    "VLLM_KIMI_AKR_ATTNRES_AR",
    "VLLM_KIMI_AKR_SHARED_AUX",
    "VLLM_KIMI_AKR_K1",
    "VLLM_KIMI_AKR_K2",
    "VLLM_KIMI_AKR_SKINNY_GEMM",
    "VLLM_KIMI_AKR_PREFILL_TABLE_BUCKET",
    "VLLM_KIMI_AKR_INDEXER_SCORE",
    "VLLM_KIMI_AKR_INDEXER_TOPK",
)


def _lowered(name: str) -> Callable[[], str]:
    return lambda: os.environ.get(name, "").strip().lower()


environment_variables: dict[str, Callable[[], Any]] = {
    # ================== Installation Time Env Vars ==================
    # Target device of vLLM, supporting [cuda (by default),
    # rocm, cpu]
    "VLLM_TARGET_DEVICE": lambda: os.getenv("VLLM_TARGET_DEVICE", "cuda").lower(),
    # Main CUDA version of vLLM. This follows PyTorch but can be overridden.
    "VLLM_MAIN_CUDA_VERSION": lambda: (
        os.getenv("VLLM_MAIN_CUDA_VERSION", "").lower() or "13.2"
    ),
    # Controls PyTorch float32 matmul precision mode within vLLM workers.
    # Valid options mirror torch.set_float32_matmul_precision
    "VLLM_FLOAT32_MATMUL_PRECISION": env_with_choices(
        "VLLM_FLOAT32_MATMUL_PRECISION",
        "highest",
        ["highest", "high", "medium"],
        case_sensitive=False,
    ),
    # Enable batch-invariant mode: deterministic results regardless of
    # batch composition. Requires NVIDIA GPU with compute capability >= 9.0.
    "VLLM_BATCH_INVARIANT": lambda: bool(int(os.getenv("VLLM_BATCH_INVARIANT", "0"))),
    "VLLM_REPLICATE_EMBED": lambda: (
        os.getenv("VLLM_REPLICATE_EMBED", "0").strip().lower() in ("1", "true")
    ),
    # Use tensor descriptors (TD) for loads/stores in Triton kernels that
    # have a TD path: unified attention (`triton_attn` backend), the fused
    # MoE kernels (`fused_moe_kernel` for unquantized weights,
    # `fused_moe_kernel_gptq_awq` for grouped int4_w4a16 weights, batched
    # MoE), the compressed-tensors `triton_scaled_mm` and the Mamba2 SSD
    # prefill kernels (`_chunk_scan_fwd_kernel`, `_chunk_state_fwd_kernel`).
    # Enables HW 2D block reads on Intel XPU; the non-TD branch is
    # dead-code-eliminated at Triton compile time so other platforms see no
    # overhead.
    # Tri-state override: unset (default) auto-enables TD on XPU only;
    # ``1`` forces TD on (on CUDA the MoE TD paths need sm100+; the int4
    # WNA16 MoE kernel stays on the pointer path below sm100 and for shapes
    # its TD path does not cover); ``0`` forces TD off.  Useful for A/B
    # benchmarking the TD path.
    "VLLM_TRITON_USE_TD": lambda: {"1": True, "0": False}.get(
        os.getenv("VLLM_TRITON_USE_TD", "").strip()
    ),
    # If set, enable GPU<->CPU synchronization checking around the worker's
    # `execute_model` and `sample_tokens` calls, via PyTorch's sync debug mode
    # plus wrappers flagging `non_blocking` CPU<->CUDA copies that silently
    # block the host (CPU tensors that are not pinned or not densely laid out).
    # Valid values are "warn" (warn on each sync) or "error" (raise on sync).
    # Unset disables the check. See `torch.cuda.set_sync_debug_mode`.
    "VLLM_GPU_SYNC_CHECK": env_with_choices(
        "VLLM_GPU_SYNC_CHECK", None, ["warn", "error"]
    ),
    # Maximum number of compilation jobs to run in parallel.
    # By default this is the number of CPUs
    "MAX_JOBS": lambda: os.getenv("MAX_JOBS", None),
    # Number of threads to use for nvcc
    # By default this is 1.
    # If set, `MAX_JOBS` will be reduced to avoid oversubscribing the CPU.
    "NVCC_THREADS": lambda: os.getenv("NVCC_THREADS", None),
    # If set, vllm will use precompiled native binaries (*.so and vllm-rs).
    "VLLM_USE_PRECOMPILED": lambda: (
        os.environ.get("VLLM_USE_PRECOMPILED", "").strip().lower() in ("1", "true")
        or bool(os.environ.get("VLLM_PRECOMPILED_WHEEL_LOCATION"))
    ),
    # If set, vllm will use the precompiled Rust frontend binary (vllm-rs).
    "VLLM_USE_PRECOMPILED_RUST": lambda: (
        os.environ.get("VLLM_USE_PRECOMPILED_RUST", "").strip().lower() in ("1", "true")
    ),
    # If set, skip adding +precompiled suffix to version string
    "VLLM_SKIP_PRECOMPILED_VERSION_SUFFIX": lambda: bool(
        int(os.environ.get("VLLM_SKIP_PRECOMPILED_VERSION_SUFFIX", "0"))
    ),
    # Used to mark that setup.py is running in a Docker build context,
    # in order to force the use of precompiled binaries.
    "VLLM_DOCKER_BUILD_CONTEXT": lambda: (
        os.environ.get("VLLM_DOCKER_BUILD_CONTEXT", "").strip().lower() in ("1", "true")
    ),
    # Build provenance metadata embedded in official vllm-openai images.
    # Set via Docker ENV at image build time; informational only.
    "VLLM_BUILD_COMMIT": lambda: os.environ.get("VLLM_BUILD_COMMIT", "unknown"),
    "VLLM_BUILD_PIPELINE": lambda: os.environ.get("VLLM_BUILD_PIPELINE", "local"),
    "VLLM_BUILD_URL": lambda: os.environ.get("VLLM_BUILD_URL", ""),
    "VLLM_IMAGE_TAG": lambda: os.environ.get("VLLM_IMAGE_TAG", ""),
    # CMake build type
    # If not set, defaults to "Debug" or "RelWithDebInfo"
    # Available options: "Debug", "Release", "RelWithDebInfo"
    "CMAKE_BUILD_TYPE": env_with_choices(
        "CMAKE_BUILD_TYPE", None, ["Debug", "Release", "RelWithDebInfo"]
    ),
    # If set, vllm will print verbose logs during installation
    "VERBOSE": lambda: bool(int(os.getenv("VERBOSE", "0"))),
    # Root directory for vLLM configuration files
    # Defaults to `~/.config/vllm` unless `XDG_CONFIG_HOME` is set
    # Note that this not only affects how vllm finds its configuration files
    # during runtime, but also affects how vllm installs its configuration
    # files during **installation**.
    "VLLM_CONFIG_ROOT": lambda: os.path.expanduser(
        os.getenv(
            "VLLM_CONFIG_ROOT",
            os.path.join(get_default_config_root(), "vllm"),
        )
    ),
    # ================== Runtime Env Vars ==================
    # Root directory for vLLM cache files
    # Defaults to `~/.cache/vllm` unless `XDG_CACHE_HOME` is set
    "VLLM_CACHE_ROOT": lambda: os.path.expanduser(
        os.getenv(
            "VLLM_CACHE_ROOT",
            os.path.join(get_default_cache_root(), "vllm"),
        )
    ),
    # used in distributed environment to determine the ip address
    # of the current node, when the node has multiple network interfaces.
    # If you are using multi-node inference, you should set this differently
    # on each node.
    "VLLM_HOST_IP": lambda: os.getenv("VLLM_HOST_IP", ""),
    # used in distributed environment to manually set the communication port
    # Note: if VLLM_PORT is set, and some code asks for multiple ports, the
    # VLLM_PORT will be used as the first port, and the rest will be generated
    # by incrementing the VLLM_PORT value.
    "VLLM_PORT": get_vllm_port,
    # path used for ipc when the frontend api server is running in
    # multi-processing mode to communicate with the backend engine process.
    "VLLM_RPC_BASE_PATH": lambda: os.getenv(
        "VLLM_RPC_BASE_PATH", tempfile.gettempdir()
    ),
    # If true, will load models from ModelScope instead of Hugging Face Hub.
    "VLLM_USE_MODELSCOPE": lambda: (
        os.environ.get("VLLM_USE_MODELSCOPE", "False").strip().lower() in ("1", "true")
    ),
    # If true, replace the Rust BPE backend that powers HF fast tokenizers
    # with the `fastokens` (https://github.com/crusoecloud/fastokens) shim.
    # Applies to any tokenizer mode that loads an HF fast tokenizer
    # (`hf`, `deepseek_v32`, `deepseek_v4`, …). The `fastokens`
    # Python package (>= 0.3.6) must be installed.
    "VLLM_USE_FASTOKENS": lambda: bool(int(os.getenv("VLLM_USE_FASTOKENS", "0"))),
    # Interval in seconds to log a warning message when the ring buffer is full
    "VLLM_RINGBUFFER_WARNING_INTERVAL": lambda: int(
        os.environ.get("VLLM_RINGBUFFER_WARNING_INTERVAL", "60")
    ),
    # path to cudatoolkit home directory, under which should be bin, include,
    # and lib directories.
    "CUDA_HOME": lambda: os.environ.get("CUDA_HOME", None),
    # Path to the NCCL library file. It is needed because nccl>=2.19 brought
    # by PyTorch contains a bug: https://github.com/NVIDIA/nccl/issues/1234
    "VLLM_NCCL_SO_PATH": lambda: os.environ.get("VLLM_NCCL_SO_PATH", None),
    # when `VLLM_NCCL_SO_PATH` is not set, vllm will try to find the nccl
    # library file in the locations specified by `LD_LIBRARY_PATH`
    "LD_LIBRARY_PATH": lambda: os.environ.get("LD_LIBRARY_PATH", None),
    # flag to control the chunk size (in MB) for sleeping memory allocations under ROCm
    "VLLM_ROCM_SLEEP_MEM_CHUNK_SIZE": lambda: int(
        os.environ.get("VLLM_ROCM_SLEEP_MEM_CHUNK_SIZE", "256")
    ),
    # Feature flag to enable/disable Inductor standalone compile.
    "VLLM_USE_STANDALONE_COMPILE": lambda: (
        os.environ.get("VLLM_USE_STANDALONE_COMPILE", "1") == "1"
    ),
    # Experimental: set to 1 to warm up only the largest MRV2 CUDA graph
    # in each capture regime. Defaults to warming up every capture size.
    "VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME": lambda: (
        os.environ.get("VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME", "0") == "1"
    ),
    # Experimental: breakable cudagraph does not rely on torch.compile
    "VLLM_USE_BREAKABLE_CUDAGRAPH": lambda: (
        os.environ.get("VLLM_USE_BREAKABLE_CUDAGRAPH", "0") == "1"
    ),
    # Debug pattern matching inside custom passes.
    # Should be set to the fx.Node name (e.g. 'getitem_34' or 'scaled_mm_3').
    "VLLM_PATTERN_MATCH_DEBUG": lambda: os.environ.get(
        "VLLM_PATTERN_MATCH_DEBUG", None
    ),
    # Dump fx graphs to the given directory.
    # It will override CompilationConfig.debug_dump_path if set.
    "VLLM_DEBUG_DUMP_PATH": lambda: os.environ.get("VLLM_DEBUG_DUMP_PATH", None),
    # Feature flag to enable/disable AOT compilation. This will ensure
    # compilation is done in warmup phase and the compilation will be
    # reused in subsequent calls.
    "VLLM_USE_AOT_COMPILE": use_aot_compile,
    # Feature flag to enable/disable bytecode in
    # TorchCompileWithNoGuardsWrapper.
    "VLLM_USE_BYTECODE_HOOK": lambda: bool(
        int(os.environ.get("VLLM_USE_BYTECODE_HOOK", "1"))
    ),
    # Force vllm to always load AOT compiled models from disk. Failure
    # to load will result in a hard error when this is enabled.
    # Will be ignored when VLLM_USE_AOT_COMPILE is disabled.
    "VLLM_FORCE_AOT_LOAD": lambda: os.environ.get("VLLM_FORCE_AOT_LOAD", "0") == "1",
    # Enable loading compiled models directly from cached standalone compile artifacts
    # without re-splitting graph modules. This reduces overhead during model
    # loading by using reconstruct_serializable_fn_from_mega_artifact.
    "VLLM_USE_MEGA_AOT_ARTIFACT": use_mega_aot_artifact,
    # Compile with torch's compile-on-one-rank mode, which resolves the device
    # at run time instead of baking the compile-time index into the cached
    # code, so a compile cache can be reused on any device index (e.g. across
    # --device-ids). Off by default. Requires torch >= 2.14 on CUDA/ROCm or
    # XPU; not yet compatible with use_inductor_graph_partition or
    # debug_dump_path.
    "VLLM_COMPILE_ON_ONE_RANK": compile_on_one_rank,
    # local rank of the process in the distributed setting, used to determine
    # the GPU device id
    "LOCAL_RANK": lambda: int(os.environ.get("LOCAL_RANK", "0")),
    # used to control the visible devices in the distributed setting
    "CUDA_VISIBLE_DEVICES": lambda: os.environ.get("CUDA_VISIBLE_DEVICES", None),
    # Timeout in seconds for waiting for engine cores to become ready
    # during startup. Default is 600 seconds (10 minutes).
    "VLLM_ENGINE_READY_TIMEOUT_S": lambda: int(
        os.environ.get("VLLM_ENGINE_READY_TIMEOUT_S", "600")
    ),
    # Maximum wall-clock seconds allowed for a single chat template render.
    # Set to 0 to disable the timeout.
    "VLLM_CHAT_TEMPLATE_RENDER_TIMEOUT": lambda: float(
        os.environ.get("VLLM_CHAT_TEMPLATE_RENDER_TIMEOUT", "30")
    ),
    # Maximum template instructions (MiniJinja fuel) for rendering a
    # request-supplied chat template (--trust-request-chat-template) in the
    # Rust frontend; the server's own template has no limit. Set to 0 to
    # disable the limit.
    "VLLM_CHAT_TEMPLATE_FUEL": lambda: int(
        os.environ.get("VLLM_CHAT_TEMPLATE_FUEL", "500000")
    ),
    # API key for vLLM API server
    "VLLM_API_KEY": lambda: os.environ.get("VLLM_API_KEY", None),
    # Whether to log responses from API Server for debugging
    "VLLM_DEBUG_LOG_API_SERVER_RESPONSE": lambda: (
        os.environ.get("VLLM_DEBUG_LOG_API_SERVER_RESPONSE", "False").lower() == "true"
    ),
    # S3 access information, used for tensorizer to load model from S3
    "S3_ACCESS_KEY_ID": lambda: os.environ.get("S3_ACCESS_KEY_ID", None),
    "S3_SECRET_ACCESS_KEY": lambda: os.environ.get("S3_SECRET_ACCESS_KEY", None),
    "S3_ENDPOINT_URL": lambda: os.environ.get("S3_ENDPOINT_URL", None),
    # Azure Blob connection string. Takes precedence over account-based settings.
    "AZURE_STORAGE_CONNECTION_STRING": lambda: os.getenv(
        "AZURE_STORAGE_CONNECTION_STRING"
    ),
    # Azure Blob storage account name, used when there is no connection string.
    "AZURE_STORAGE_ACCOUNT_NAME": lambda: os.getenv("AZURE_STORAGE_ACCOUNT_NAME"),
    # Azure Blob endpoint suffix for the storage account.
    "AZURE_STORAGE_ENDPOINT_SUFFIX": lambda: os.getenv(
        "AZURE_STORAGE_ENDPOINT_SUFFIX", "blob.core.windows.net"
    ),
    # Azure Blob SAS token, preferred over the account key when set.
    "AZURE_STORAGE_SAS_TOKEN": lambda: os.getenv("AZURE_STORAGE_SAS_TOKEN"),
    # Azure Blob account key. Falls back to DefaultAzureCredential when unset
    # and no SAS token is provided.
    "AZURE_STORAGE_ACCOUNT_KEY": lambda: os.getenv("AZURE_STORAGE_ACCOUNT_KEY"),
    # Usage stats collection
    "VLLM_USAGE_STATS_SERVER": lambda: os.environ.get(
        "VLLM_USAGE_STATS_SERVER", "https://stats.vllm.ai"
    ),
    "VLLM_NO_USAGE_STATS": lambda: os.environ.get("VLLM_NO_USAGE_STATS", "0") == "1",
    "VLLM_DO_NOT_TRACK": lambda: (
        (
            os.environ.get("VLLM_DO_NOT_TRACK", None)
            or os.environ.get("DO_NOT_TRACK", None)
            or "0"
        )
        == "1"
    ),
    "VLLM_USAGE_SOURCE": lambda: os.environ.get("VLLM_USAGE_SOURCE", "production"),
    # Logging configuration
    # If set to 0, vllm will not configure logging
    # If set to 1, vllm will configure logging using the default configuration
    #    or the configuration file specified by VLLM_LOGGING_CONFIG_PATH
    "VLLM_CONFIGURE_LOGGING": lambda: bool(
        int(os.getenv("VLLM_CONFIGURE_LOGGING", "1"))
    ),
    "VLLM_LOGGING_CONFIG_PATH": lambda: os.getenv("VLLM_LOGGING_CONFIG_PATH"),
    # this is used for configuring the default logging level
    "VLLM_LOGGING_LEVEL": lambda: os.getenv("VLLM_LOGGING_LEVEL", "INFO").upper(),
    # this is used for configuring the default logging stream
    "VLLM_LOGGING_STREAM": lambda: os.getenv("VLLM_LOGGING_STREAM", "ext://sys.stdout"),
    # if set, VLLM_LOGGING_PREFIX will be prepended to all log messages
    "VLLM_LOGGING_PREFIX": lambda: os.getenv("VLLM_LOGGING_PREFIX", ""),
    # Controls colored logging output. Options: "auto" (default, colors when terminal),
    # "1" (always use colors), "0" (never use colors)
    "VLLM_LOGGING_COLOR": lambda: os.getenv("VLLM_LOGGING_COLOR", "auto"),
    # Standard unix flag for disabling ANSI color codes
    "NO_COLOR": lambda: os.getenv("NO_COLOR", "0") != "0",
    # De-facto standard flag for forcing ANSI color codes (e.g. non-tty case)
    "FORCE_COLOR": lambda: os.getenv("FORCE_COLOR", "0") != "0",
    # If set, vllm will log stats at this interval in seconds
    # If not set, vllm will log stats every 10 seconds.
    "VLLM_LOG_STATS_INTERVAL": lambda: (
        val
        if (val := float(os.getenv("VLLM_LOG_STATS_INTERVAL", "10."))) > 0.0
        else 10.0
    ),
    # Trace function calls
    # If set to 1, vllm will trace function calls
    # Useful for debugging
    "VLLM_TRACE_FUNCTION": lambda: int(os.getenv("VLLM_TRACE_FUNCTION", "0")),
    # Whether to use the FlashInfer top-k / top-p sampler on CUDA. Enabled
    # by default when the hardware supports it — set to 0 to opt out
    # explicitly, which forces the PyTorch-native (Triton for bs>=8) path.
    "VLLM_USE_FLASHINFER_SAMPLER": lambda: (
        bool(int(os.environ["VLLM_USE_FLASHINFER_SAMPLER"]))
        if "VLLM_USE_FLASHINFER_SAMPLER" in os.environ
        else True
    ),
    # Pipeline stage partition strategy
    "VLLM_PP_LAYER_PARTITION": lambda: os.getenv("VLLM_PP_LAYER_PARTITION", None),
    # (CPU backend only) CPU key-value cache space.
    # default is None and will be set as 4 GB
    "VLLM_CPU_KVCACHE_SPACE": lambda: (
        int(os.getenv("VLLM_CPU_KVCACHE_SPACE", "0"))
        if "VLLM_CPU_KVCACHE_SPACE" in os.environ
        else None
    ),
    # (CPU backend only) CPU core ids bound by OpenMP threads, e.g., "0-31",
    # "0,1,2", "0-31,33". CPU cores of different ranks are separated by '|'.
    "VLLM_CPU_OMP_THREADS_BIND": lambda: os.getenv("VLLM_CPU_OMP_THREADS_BIND", "auto"),
    # (CPU backend only) CPU cores not used by OMP threads .
    # Those CPU cores will not be used by OMP threads of a rank.
    "VLLM_CPU_NUM_OF_RESERVED_CPU": lambda: (
        int(os.getenv("VLLM_CPU_NUM_OF_RESERVED_CPU", "0"))
        if "VLLM_CPU_NUM_OF_RESERVED_CPU" in os.environ
        else None
    ),
    # (CPU backend only) whether vLLM is running in a CI environment.
    "VLLM_CPU_CI_ENV": lambda: bool(int(os.getenv("VLLM_CPU_CI_ENV", "0"))),
    # (CPU backend only) whether to enable attention spilt KV.
    "VLLM_CPU_ATTN_SPLIT_KV": lambda: bool(
        int(os.getenv("VLLM_CPU_ATTN_SPLIT_KV", "1"))
    ),
    # (Zen CPU backend) eagerly prepack weights into ZenDNN blocked layout
    # at model load time. Eliminates per-inference layout conversion overhead.
    "VLLM_ZENTORCH_WEIGHT_PREPACK": lambda: bool(
        int(os.getenv("VLLM_ZENTORCH_WEIGHT_PREPACK", "1"))
    ),
    # (CPU backend only) whether to use SGLang INT4 W4A8 kernels for AWQ, and on
    # Zen CPUs zentorch DA8W4 kernels for int4, and DA8W8 for grouped int8 MoE.
    "VLLM_CPU_INT4_W4A8": lambda: bool(int(os.getenv("VLLM_CPU_INT4_W4A8", "1"))),
    # Using a flag to control microbatch on XPU device, users on XPU device can
    # decide to disable it when they needed.
    "VLLM_XPU_PP_MICROBATCH": lambda: bool(
        int(os.getenv("VLLM_XPU_PP_MICROBATCH", "1"))
    ),
    # When True, GroupCoordinator constructs its CPU/device subgroups via
    # ``torch.distributed.split_group(backend=...)``
    # and ``init_distributed_environment`` initializes the default PG with
    # mixed ``cpu:gloo,cuda:nccl`` backend + eager ``device_id`` binding.
    "VLLM_DISTRIBUTED_USE_SPLIT_GROUP": lambda: bool(
        int(os.getenv("VLLM_DISTRIBUTED_USE_SPLIT_GROUP", "0"))
    ),
    # Use dedicated multiprocess context for workers.
    # Both spawn and fork work
    "VLLM_WORKER_MULTIPROC_METHOD": env_with_choices(
        "VLLM_WORKER_MULTIPROC_METHOD", "fork", ["spawn", "fork"]
    ),
    # Path to the cache for storing downloaded assets
    "VLLM_ASSETS_CACHE": lambda: os.path.expanduser(
        os.getenv(
            "VLLM_ASSETS_CACHE",
            os.path.join(get_default_cache_root(), "vllm", "assets"),
        )
    ),
    # If the env var is set, we will clean model file in
    # this path $VLLM_ASSETS_CACHE/model_streamer/$model_name
    "VLLM_ASSETS_CACHE_MODEL_CLEAN": lambda: bool(
        int(os.getenv("VLLM_ASSETS_CACHE_MODEL_CLEAN", "0"))
    ),
    # Timeout for fetching images when serving multimodal models
    # Default is 5 seconds
    "VLLM_IMAGE_FETCH_TIMEOUT": lambda: int(os.getenv("VLLM_IMAGE_FETCH_TIMEOUT", "5")),
    # Timeout for fetching videos when serving multimodal models
    # Default is 30 seconds
    "VLLM_VIDEO_FETCH_TIMEOUT": lambda: int(
        os.getenv("VLLM_VIDEO_FETCH_TIMEOUT", "30")
    ),
    # Timeout for fetching audio when serving multimodal models
    # Default is 10 seconds
    "VLLM_AUDIO_FETCH_TIMEOUT": lambda: int(
        os.getenv("VLLM_AUDIO_FETCH_TIMEOUT", "10")
    ),
    # Directory for caching media downloads (images, video, audio fetched
    # from URLs during inference). Empty string disables caching.
    "VLLM_MEDIA_CACHE": lambda: os.getenv("VLLM_MEDIA_CACHE", ""),
    # Maximum cache size in MB. When exceeded, least-recently-used entries
    # are evicted. Default is 5120 (5 GB).
    "VLLM_MEDIA_CACHE_MAX_SIZE_MB": lambda: int(
        os.getenv("VLLM_MEDIA_CACHE_MAX_SIZE_MB", "5120")
    ),
    # Time-to-live in hours for cached media files. Entries older than this
    # are evicted regardless of cache size. Default is 24 hours.
    "VLLM_MEDIA_CACHE_TTL_HOURS": lambda: float(
        os.getenv("VLLM_MEDIA_CACHE_TTL_HOURS", "24")
    ),
    # Maximum number of retries for fetching media (images, audio, video)
    # from URLs. Each retry quadruples the timeout. Default is 3. If the
    # last attempt still fails, the request fails with HTTP 422.
    "VLLM_MEDIA_FETCH_MAX_RETRIES": lambda: int(
        os.getenv("VLLM_MEDIA_FETCH_MAX_RETRIES", "3")
    ),
    # Maximum size in MB for a single remote media download. The limit is
    # enforced while streaming the response body so oversized or infinite
    # responses cannot grow the API server heap without bound. Default is 256.
    "VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB": lambda: int(
        os.getenv("VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB", "256")
    ),
    # Whether to allow HTTP redirects when fetching from media URLs.
    # Default to True
    "VLLM_MEDIA_URL_ALLOW_REDIRECTS": lambda: bool(
        int(os.getenv("VLLM_MEDIA_URL_ALLOW_REDIRECTS", "1"))
    ),
    # Max number of workers for the thread pool handling
    # media bytes loading. Set to 1 to disable parallel processing.
    # Default is 8
    "VLLM_MEDIA_LOADING_THREAD_COUNT": lambda: int(
        os.getenv("VLLM_MEDIA_LOADING_THREAD_COUNT", "8")
    ),
    # Maximum filesize in MB for a single audio file. Enforced on all
    # audio inputs (multimodal chat, speech-to-text uploads, data: URLs,
    # and local file:// paths). Files larger than this will be rejected
    # before decoding. Default is 25 MB.
    "VLLM_MAX_AUDIO_CLIP_FILESIZE_MB": lambda: int(
        os.getenv("VLLM_MAX_AUDIO_CLIP_FILESIZE_MB", "25")
    ),
    # Maximum decoded audio duration in seconds.  Compressed audio files
    # (e.g. OPUS at very low bitrate) can expand into gigabytes of float32
    # PCM.  This limit is enforced *during* decoding so the memory is never
    # allocated.  Default is 600s (10 minutes).
    "VLLM_MAX_AUDIO_DECODE_DURATION_S": lambda: int(
        os.getenv("VLLM_MAX_AUDIO_DECODE_DURATION_S", "600")
    ),
    # Maximum float32 PCM bytes that audio decoding may allocate.
    # Guards against sample-rate forgery where an attacker inflates
    # the header sample rate to bypass the duration guard while the
    # actual frame count still causes a multi-GiB allocation.
    # Default is 256 MiB (sufficient for 600s mono 48 kHz float32).
    "VLLM_MAX_AUDIO_DECODE_BYTES": lambda: int(
        os.getenv("VLLM_MAX_AUDIO_DECODE_BYTES", "268435456")
    ),
    # Maximum bytes a client-supplied embedding payload (`prompt_embeds`,
    # `image_embeds`, `audio_embeds`, `video_embeds`) may allocate once it is
    # densified. A sparse tensor carries its own declared shape, so a payload
    # of a few hundred bytes can expand into hundreds of GiB. The limit is
    # checked before `to_dense()` so the memory is never allocated. Set to 0
    # to disable. Default is 2 GiB, which covers a 128K-token float32
    # embedding at hidden_size 4096.
    "VLLM_MAX_EMBED_DECODE_BYTES": lambda: int(
        os.getenv("VLLM_MAX_EMBED_DECODE_BYTES", "2147483648")
    ),
    # Maximum number of worker threads used for STT preprocessing. The default
    # intentionally caps at 2 because that performed best in profiling.
    # https://github.com/vllm-project/vllm/pull/44612#issuecomment-4662757781
    "VLLM_MAX_AUDIO_PREPROCESS_WORKERS": lambda: int(
        os.getenv(
            "VLLM_MAX_AUDIO_PREPROCESS_WORKERS",
            str(max(1, min(os.cpu_count() or 1, 2))),
        )
    ),
    # Maximum decoded image size in pixels.  Small compressed images can
    # expand into gigabytes of raster memory.  This limit is enforced before
    # decoding so the memory is never allocated.  Default matches PIL's
    # built-in 2x decompression-bomb threshold (~179M pixels, ~680 MB RGB).
    "VLLM_MAX_IMAGE_PIXELS": lambda: int(
        os.getenv("VLLM_MAX_IMAGE_PIXELS", "178956970")
    ),
    # Maximum aggregate decoded bytes across media in one request.
    # The default allows one image at the per-image pixel limit at 4 bytes
    # per pixel. Set to 0 to disable.
    "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES": lambda: int(
        os.getenv("VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", "715827880")
    ),
    # Maximum estimated bytes per prompt in supported media preprocessors.
    # Set to 0 to disable the preprocessing checks.
    "VLLM_MAX_MEDIA_PREPROCESSING_BYTES": lambda: int(
        os.getenv("VLLM_MAX_MEDIA_PREPROCESSING_BYTES", "715827880")
    ),
    "VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB": lambda: int(
        os.getenv("VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB", "256")
    ),
    # Backend for Video IO — selects the frame-sampling algorithm.
    # - "opencv": uniform sampling.
    # - "opencv_dynamic": duration-aware dynamic sampling.
    #
    # Custom backend implementations can be registered
    # via `@VIDEO_LOADER_REGISTRY.register("my_custom_video_loader")` and
    # imported at runtime.
    # If a non-existing backend is used, an AssertionError will be thrown.
    "VLLM_VIDEO_LOADER_BACKEND": lambda: os.getenv(
        "VLLM_VIDEO_LOADER_BACKEND", "opencv"
    ),
    # Media connector implementation.
    # - "http": Default connector that supports fetching media via HTTP.
    #
    # Custom implementations can be registered
    # via `@MEDIA_CONNECTOR_REGISTRY.register("my_custom_media_connector")` and
    # imported at runtime.
    # If a non-existing backend is used, an AssertionError will be thrown.
    "VLLM_MEDIA_CONNECTOR": lambda: os.getenv("VLLM_MEDIA_CONNECTOR", "http"),
    # Path to the XLA persistent cache directory.
    # Only used for XLA devices such as TPUs.
    "VLLM_XLA_CACHE_PATH": lambda: os.path.expanduser(
        os.getenv(
            "VLLM_XLA_CACHE_PATH",
            os.path.join(get_default_cache_root(), "vllm", "xla_cache"),
        )
    ),
    # If set, assert on XLA recompilation after each execution step.
    "VLLM_XLA_CHECK_RECOMPILATION": lambda: bool(
        int(os.getenv("VLLM_XLA_CHECK_RECOMPILATION", "0"))
    ),
    # Enable SPMD mode for TPU backend.
    "VLLM_XLA_USE_SPMD": lambda: bool(int(os.getenv("VLLM_XLA_USE_SPMD", "0"))),
    # Use the single-launch fused FP8 MQA-logits + top-k kernel for the sparse
    # MLA indexer prefill chunks it supports on SM100-family GPUs (see
    # use_fused_mqa_topk / fused_mqa_topk_chunk); other chunks take the dense
    # path. Default: on (set to 0 for the dense path).
    "VLLM_USE_FUSED_MQA_TOPK": lambda: bool(
        int(os.getenv("VLLM_USE_FUSED_MQA_TOPK", "1"))
    ),
    # Maximum size (in MB) for logits tensor in sparse MLA indexer prefill chunks.
    # Bounds the [M, N] float32 logits tensor to prevent CUDA OOM.
    # Default: 512 MB
    "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": lambda: int(
        os.getenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "512")
    ),
    # Per-chunk decode logits budget (MiB) for the SM100 sparse indexer;
    # 0 disables decode chunking.
    "VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB": lambda: int(
        os.getenv("VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB", "2048")
    ),
    # KV context length each adaptive-verification profiling request pretends to
    # carry, so the profiled step reads a realistic amount of cache.
    # Raise it for long-context deployments, where step cost is dominated by
    # attention over a much larger KV cache than the default assumes.
    # Clamped to max_model_len - query_len. Default: 8192 tokens
    "VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN": lambda: int(
        os.getenv("VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN", "8192")
    ),
    # Optional hard cap on total verify tokens per rank chosen by adaptive
    # verification (`get_num_tokens` / `refill_draft_budget`). Keeps DP ranks
    # locked inside a target varlen FULL CUDA graph bucket (e.g. 240 or 256)
    # instead of being dragged into a wider bucket. 0 disables capping.
    "VLLM_ADAPTIVE_VERIFICATION_MAX_VERIFY_TOKENS": lambda: max(
        0,
        int(os.getenv("VLLM_ADAPTIVE_VERIFICATION_MAX_VERIFY_TOKENS", "0")),
    ),
    # If set, the OpenAI API server will stay alive even after the underlying
    # AsyncLLMEngine errors and stops serving requests
    "VLLM_KEEP_ALIVE_ON_ENGINE_DEATH": lambda: bool(
        int(os.getenv("VLLM_KEEP_ALIVE_ON_ENGINE_DEATH", "0"))
    ),
    # If the env var VLLM_ALLOW_LONG_MAX_MODEL_LEN is set, it allows
    # the user to specify a max sequence length greater than
    # the max length derived from the model's config.json.
    # To enable this, set VLLM_ALLOW_LONG_MAX_MODEL_LEN=1.
    "VLLM_ALLOW_LONG_MAX_MODEL_LEN": lambda: (
        os.environ.get("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "0").strip().lower()
        in ("1", "true")
    ),
    "VLLM_TEST_FORCE_LOAD_FORMAT": lambda: os.getenv(
        "VLLM_TEST_FORCE_LOAD_FORMAT", "dummy"
    ),
    # Queue size for fastsafetensors ParallelLoader pipelined weight
    # loading. Peak load-time VRAM is roughly
    # model_weights + (1 + queue_size) * shard_size.
    # Default 0 preserves the non-pipelined memory footprint so this
    # change does not shrink the loadable-model envelope. Set to 1
    # (or higher) to overlap producing the next shard's device buffer
    # with the consumer copying the current shard into model params,
    # at the cost of `queue_size` extra shard-sized buffers resident
    # at peak during loading.
    "VLLM_FASTSAFETENSORS_QUEUE_SIZE": lambda: int(
        os.getenv("VLLM_FASTSAFETENSORS_QUEUE_SIZE", "0")
    ),
    # Timeout in seconds for keeping HTTP connections alive in API server
    "VLLM_HTTP_TIMEOUT_KEEP_ALIVE": lambda: int(
        os.environ.get("VLLM_HTTP_TIMEOUT_KEEP_ALIVE", "5")
    ),
    # Maximum request body size in bytes accepted by the HTTP API server; 0
    # removes the limit. Only enforced by the Rust frontend; the Python
    # frontend has no limit.
    "VLLM_HTTP_MAX_REQUEST_BODY_SIZE": lambda: int(
        os.environ.get("VLLM_HTTP_MAX_REQUEST_BODY_SIZE", str(32 * 1024 * 1024))
    ),
    # Maximum allowed value for the `n` sampling parameter (number of output
    # sequences per request). Limits resource consumption to prevent
    # denial-of-service via excessively large fan-out. Default: 16384.
    "VLLM_MAX_N_SEQUENCES": lambda: int(
        os.environ.get("VLLM_MAX_N_SEQUENCES", "16384")
    ),
    # Maximum number of prompts allowed in a single /v1/completions request
    # when the prompt field is a list. Prevents unbounded fan-out of engine
    # requests from a single API call. Default: 1024.
    "VLLM_MAX_COMPLETION_PROMPTS": lambda: int(
        os.environ.get("VLLM_MAX_COMPLETION_PROMPTS", "1024")
    ),
    # Maximum number of stop strings allowed in a single request.
    "VLLM_MAX_STOP_STRINGS": lambda: int(os.environ.get("VLLM_MAX_STOP_STRINGS", "4")),
    # Maximum number of stop token IDs allowed in a single request.
    "VLLM_MAX_STOP_TOKEN_IDS": lambda: int(
        os.environ.get("VLLM_MAX_STOP_TOKEN_IDS", "128")
    ),
    # Maximum number of tokens allowed for /tokenize, /detokenize, and
    # /v1/messages/count_tokens requests. Defaults to max(max_model_len * 2, 131072);
    # set <= 0 to disable. The --max-tokenize-tokens CLI flag takes precedence.
    "VLLM_MAX_TOKENIZE_TOKENS": lambda: (
        int(val)
        if (val := os.environ.get("VLLM_MAX_TOKENIZE_TOKENS", "").strip())
        else None
    ),
    # Maximum number of bad-word token sequences generated per request.
    "VLLM_MAX_NUM_BAD_WORDS": lambda: int(
        os.environ.get("VLLM_MAX_NUM_BAD_WORDS", "128")
    ),
    # Maximum total number of bad-word tokens (summed across all bad words)
    # allowed per request. Bounds the per-request GPU buffer width.
    "VLLM_MAX_BAD_WORDS_TOTAL_TOKENS": lambda: int(
        os.environ.get("VLLM_MAX_BAD_WORDS_TOTAL_TOKENS", "1024")
    ),
    # a list of plugin names to load, separated by commas.
    # if this is not set, it means all plugins will be loaded
    # if this is set to an empty string, no plugins will be loaded
    "VLLM_PLUGINS": lambda: (
        None
        if "VLLM_PLUGINS" not in os.environ
        else os.environ["VLLM_PLUGINS"].split(",")
    ),
    # a local directory to look in for unrecognized LoRA adapters.
    # only works if plugins are enabled and
    # VLLM_ALLOW_RUNTIME_LORA_UPDATING is enabled.
    "VLLM_LORA_RESOLVER_CACHE_DIR": lambda: os.getenv(
        "VLLM_LORA_RESOLVER_CACHE_DIR", None
    ),
    # A remote HF repo(s) containing one or more LoRA adapters, which
    # may be downloaded and leveraged as needed. Only works if plugins
    # are enabled and VLLM_ALLOW_RUNTIME_LORA_UPDATING is enabled.
    # Values should be comma separated.
    "VLLM_LORA_RESOLVER_HF_REPO_LIST": lambda: os.getenv(
        "VLLM_LORA_RESOLVER_HF_REPO_LIST", None
    ),
    # If set, vLLM will use Triton implementations of AWQ.
    "VLLM_USE_TRITON_AWQ": lambda: bool(int(os.getenv("VLLM_USE_TRITON_AWQ", "0"))),
    # If set, monkey-patch triton.runtime.autotuner.Autotuner.run to skip
    # benchmarking and select the first valid config (walking past invalid
    # ones). Used to eliminate autotuning variability when measuring kernel
    # performance and applied before running any kernel.
    "VLLM_TRITON_FORCE_FIRST_CONFIG": lambda: (
        os.environ.get("VLLM_TRITON_FORCE_FIRST_CONFIG", "0").strip().lower()
        in ("1", "true")
    ),
    # Maximum compiler threads per worker for registered CUDA Triton JIT warmup.
    # Set to 1 for serial warmup. Does not affect runtime JIT or autotuning.
    "VLLM_TRITON_JIT_WARMUP_NUM_THREADS": lambda: int(
        os.getenv("VLLM_TRITON_JIT_WARMUP_NUM_THREADS", "4")
    ),
    # If set, allow loading or unloading lora adapters in runtime,
    "VLLM_ALLOW_RUNTIME_LORA_UPDATING": lambda: (
        os.environ.get("VLLM_ALLOW_RUNTIME_LORA_UPDATING", "0").strip().lower()
        in ("1", "true")
    ),
    # We assume drivers can report p2p status correctly.
    # If the program hangs when using custom allreduce,
    # potantially caused by a bug in the driver (535 series),
    # if might be helpful to set VLLM_SKIP_P2P_CHECK=0
    # so that vLLM can verify if p2p is actually working.
    # See https://github.com/vllm-project/vllm/blob/a9b15c606fea67a072416ea0ea115261a2756058/vllm/distributed/device_communicators/custom_all_reduce_utils.py#L101-L108 for details. # noqa
    "VLLM_SKIP_P2P_CHECK": lambda: os.getenv("VLLM_SKIP_P2P_CHECK", "1") == "1",
    # How a PP stage sends its intermediate tensors to the next stage (with CUDA
    # copy engines, also the last stage's sampled and draft tokens to the other
    # stages).
    # "copy_engine" uses copy engines instead of NCCL kernels: CUDA copy engines
    # over NVLink, or SDMA engines over xGMI on ROCm gfx950. It needs each PP
    # chain's GPUs directly connected: on one node, or with CUDA across nodes in
    # one multi-node NVLink domain with an IMEX channel. It fails startup
    # without. "auto" uses copy engines when every rank can, and NCCL otherwise;
    # on ROCm it keeps NCCL.
    "VLLM_PP_TRANSPORT": env_with_choices(
        "VLLM_PP_TRANSPORT", "auto", ["auto", "nccl", "copy_engine"]
    ),
    # List of quantization kernels that should be disabled, used for testing
    # and performance comparisons. Currently only affects MPLinearKernel
    # selection
    # (kernels: MacheteLinearKernel, MarlinLinearKernel, ExllamaLinearKernel)
    "VLLM_DISABLED_KERNELS": lambda: (
        []
        if "VLLM_DISABLED_KERNELS" not in os.environ
        else os.environ["VLLM_DISABLED_KERNELS"].split(",")
    ),
    # Selects hw-agnostic layers for HF transformer backend
    "VLLM_USE_HW_AGNOSTIC": lambda: (
        os.getenv("VLLM_USE_HW_AGNOSTIC", "False").lower() in ("true", "1")
    ),
    "VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE": lambda: bool(
        int(os.getenv("VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE", "1"))
    ),
    # Select the GDN MTP decode implementation. "cuda" uses the fused decode
    # kernel where supported and falls back to "triton" otherwise; setting it
    # explicitly to "cuda" raises when unsupported.
    "VLLM_GDN_DECODE_KERNEL": env_with_choices(
        "VLLM_GDN_DECODE_KERNEL",
        "cuda",
        ["cuda", "triton"],
        case_sensitive=False,
    ),
    # Disable pynccl (using torch.distributed instead)
    "VLLM_DISABLE_PYNCCL": lambda: (
        os.getenv("VLLM_DISABLE_PYNCCL", "False").lower() in ("true", "1")
    ),
    # Optional: enable external Oink custom ops (e.g., Blackwell RMSNorm).
    # Disabled by default.
    "VLLM_USE_OINK_OPS": lambda: (
        os.getenv("VLLM_USE_OINK_OPS", "False").lower() in ("true", "1")
    ),
    # Set to 1 to dequantize MXFP4 weights to BF16 once at load time and run as
    # a BF16 checkpoint (no per-step weight dequant). This improves emulation
    # latency at the cost of additional device memory. Default off.
    "VLLM_MXFP4_EMULATION_DEQUANT_AT_LOAD": lambda: (
        os.getenv("VLLM_MXFP4_EMULATION_DEQUANT_AT_LOAD", "False").lower()
        in ("true", "1")
    ),
    # On hardware without a native MXFP8 kernel (e.g. ROCm gfx942 / MI300), the
    # MXFP8 emulation path dequantizes weights MXFP8->BF16 once at load time and
    # runs as a BF16 checkpoint (no per-step dequant). Set to 0 to fall back to
    # per-step dequant: keeps the 1-byte MXFP8 weights (~half the weight memory)
    # at the cost of dequantizing every forward step (much slower). Default on.
    "VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD": lambda: (
        os.getenv("VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD", "True").lower()
        in ("true", "1")
    ),
    # Minimum tokens per forward for residual sequence parallelism in supported
    # models Default: 1024;
    "VLLM_RESIDUAL_SP_MIN_TOKENS": lambda: int(
        os.getenv("VLLM_RESIDUAL_SP_MIN_TOKENS", "1024")
    ),
    # Disable aiter ops unless specifically enabled.
    # Acts as a parent switch to enable the rest of the other operations.
    "VLLM_ROCM_USE_AITER": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER", "False").lower() in ("true", "1")
    ),
    # Use AITER's CustomAllreduce as the custom-allreduce backend inside vLLM's
    # CudaCommunicator on ROCm. Also enables AITER AG/RS for DP communication.
    "VLLM_ROCM_USE_AITER_CUSTOM_AR": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_CUSTOM_AR", "True").lower() in ("true", "1")
    ),
    # Muse Spark on ROCm: dtype of the TP reduction before the post-expert norm.
    "VLLM_ROCM_MUSE_MOE_REDUCE_DTYPE": lambda: os.getenv(
        "VLLM_ROCM_MUSE_MOE_REDUCE_DTYPE", "fp32"
    ).lower(),
    # Muse Spark on ROCm: online-quantize routed experts ("" or "mxfp4"; first
    # and last layer stay BF16).
    "VLLM_ROCM_MUSE_MOE_ONLINE_QUANT": lambda: os.getenv(
        "VLLM_ROCM_MUSE_MOE_ONLINE_QUANT", ""
    ).lower(),
    # Muse Spark on ROCm with TP + expert parallelism: forwards of at least this
    # many tokens keep the residual stream sharded by token across the TP ranks.
    # Disabled by =0.
    "VLLM_ROCM_MUSE_SP_MIN_TOKENS": lambda: int(
        os.getenv(
            "VLLM_ROCM_MUSE_SP_MIN_TOKENS",
            os.getenv("VLLM_RESIDUAL_SP_MIN_TOKENS", "1024"),
        )
    ),
    # use aiter linear op if aiter ops are enabled
    # The following list of related ops
    # - scaled_mm (per-tensor / rowwise)
    # - use aiter tuned gemms for unquantized gemms
    "VLLM_ROCM_USE_AITER_LINEAR": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_LINEAR", "True").lower() in ("true", "1")
    ),
    "VLLM_ROCM_USE_AITER_LINEAR_HIPBMM": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_LINEAR_HIPBMM", "False").lower() in ("true", "1")
    ),
    # Whether to use aiter moe ops.
    # By default is enabled.
    # ROCm: re-quantize block-FP8 routed experts to MXFP4 at load (half the
    # expert bytes, aiter MXFP4 MoE kernels). _ACT picks the activation dtype:
    # a8w4 (fp8 per-token, FlyDSL interleaved kernels; default), a4w4 (MXFP4
    # activations, FlyDSL separated kernels) or a16w4 (bf16, aiter Triton).
    "VLLM_FP8_MOE_REQUANT": env_with_choices(
        "VLLM_FP8_MOE_REQUANT", "none", ["none", "mxfp4"], case_sensitive=False
    ),
    "VLLM_FP8_MOE_REQUANT_ACT": env_with_choices(
        "VLLM_FP8_MOE_REQUANT_ACT",
        "a8w4",
        ["a8w4", "a4w4", "a16w4"],
        case_sensitive=False,
    ),
    "VLLM_ROCM_USE_AITER_MOE": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_MOE", "True").lower() in ("true", "1")
    ),
    # Activation dtype for the Kimi-K3 SiTU MXFP4 MoE (AITER FlyDSL SiTUv2):
    # auto (= a4w4), a4w4, a8w4 or a16w4. Legacy 1/0 mean a4w4/a16w4.
    "VLLM_ROCM_USE_AITER_MOE_SITUV2": env_with_choices(
        "VLLM_ROCM_USE_AITER_MOE_SITUV2",
        "auto",
        ["auto", "a4w4", "a8w4", "a16w4", "0", "1"],
        case_sensitive=False,
    ),
    # Opt-in switch for a4w4 (FP4 activation) MoE on DeepSeek V4.1, AITER
    # MXFP4 backend. Default is a8w4 (FP8); set to "1" to enable a4w4
    # ("true" is not accepted -- only "0"/"1"). Raises if set for other
    # models.
    "VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4": lambda: maybe_convert_bool(
        os.getenv("VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4")
    ),
    # MoE sorting dispatch policy for AITER fused MoE kernels.
    #   0 = auto (default): single-pass for small batches, multi-pass
    #       for large batches
    #   1 = always single-pass: one kernel launch, no workspace,
    #       may be preferred for low-concurrency decode workloads
    #   2 = always multi-pass: can be faster for MoE-heavy models
    #       (e.g., +2-5% on Qwen3-Next, +1.5% on DeepSeek-V3 at TP4,
    #       see PR #39177 for benchmarks)
    "VLLM_ROCM_AITER_MOE_DISPATCH_POLICY": lambda: int(
        os.getenv("VLLM_ROCM_AITER_MOE_DISPATCH_POLICY", "0")
    ),
    # use aiter rms norm op if aiter ops are enabled.
    "VLLM_ROCM_USE_AITER_RMSNORM": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_RMSNORM", "True").lower() in ("true", "1")
    ),
    # Whether to use aiter mla ops.
    # By default is enabled.
    "VLLM_ROCM_USE_AITER_MLA": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_MLA", "True").lower() in ("true", "1")
    ),
    # Small-head (<16) AITER MLA decode kernel selection. Small head counts
    # (e.g. Kimi-K3: 12 heads/rank at TP8, 6 at TP16) can decode either through
    # the Gluon small-head kernel or through the padded persistent-scheduling
    # (PS) ASM kernel. "auto" (default) keeps Gluon for head counts that divide
    # 16 where a Gluon build exists (gfx950/CDNA4) and otherwise uses the padded
    # PS ASM decode; "gluon" forces the Gluon path wherever a build exists;
    # "asm" forces the padded PS ASM decode. On gfx942/CDNA3 there is no Gluon
    # build, so the ASM path is always used regardless of this setting.
    "VLLM_ROCM_AITER_MLA_ASM_PADDING": env_with_choices(
        "VLLM_ROCM_AITER_MLA_ASM_PADDING",
        "auto",
        ["auto", "gluon", "asm"],
        case_sensitive=False,
    ),
    # Whether to use aiter mha ops.
    # By default is enabled.
    "VLLM_ROCM_USE_AITER_MHA": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_MHA", "True").lower() in ("true", "1")
    ),
    # Whether sparse MLA prefill and decode run on aiter's Triton kernel, which
    # reads the KV cache as stored (bf16 or fp8, paged or flat). Used by the
    # ROCM_AITER_MLA_SPARSE backend (DeepSeek V3.2, GLM-5.x) and DeepSeek
    # V4 / V4.1. gfx950 only. By default is disabled.
    "VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA", "False").lower()
        in ("true", "1")
    ),
    # Run the sparse MLA calls the FlyDSL kernel accepts (bf16 q, fp8_ds_mla
    # cache, no sinks: Kimi-K3.1 DSA) on it instead of Triton; others stay on
    # Triton. gfx950 only. Disabled by default.
    "VLLM_ROCM_USE_AITER_FLYDSL_SPARSE_MLA": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_FLYDSL_SPARSE_MLA", "False").lower()
        in ("true", "1")
    ),
    # Smallest query batch VLLM_ROCM_USE_AITER_FLYDSL_SPARSE_MLA sends to the
    # FlyDSL kernel; smaller ones (decode) stay on Triton, which is faster
    # there. 160 is the measured gfx950 crossover for 2048-key rows, H 8..16.
    "VLLM_ROCM_AITER_FLYDSL_SPARSE_MLA_MIN_TOKENS": lambda: int(
        os.getenv("VLLM_ROCM_AITER_FLYDSL_SPARSE_MLA_MIN_TOKENS", "160")
    ),
    # Whether to use aiter rope.
    # By default is disabled.
    "VLLM_ROCM_USE_AITER_TRITON_ROPE": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_TRITON_ROPE", "False").lower() in ("true", "1")
    ),
    # Whether to use aiter triton fp8 bmm kernel for MLA kv_b_proj.
    # By default is disabled: it re-quantizes the projection weights online,
    # regardless of the precision the checkpoint asked for.
    "VLLM_ROCM_USE_AITER_FP8BMM": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_FP8BMM", "False").lower() in ("true", "1")
    ),
    # Whether to use aiter triton fp4 bmm kernel for MLA kv_b_proj.
    # By default is disabled, for the same reason as the fp8 variant above.
    "VLLM_ROCM_USE_AITER_FP4BMM": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_FP4BMM", "False").lower() in ("true", "1")
    ),
    # Use AITER triton unified attention for V1 attention
    "VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION", "False").lower()
        in ("true", "1")
    ),
    # Whether to use aiter fusion shared experts ops.
    # By default is disabled.
    "VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS", "False").lower()
        in ("true", "1")
    ),
    # Whether to use aiter triton kernels for gemm ops.
    # By default is enabled.
    "VLLM_ROCM_USE_AITER_TRITON_GEMM": lambda: (
        os.getenv("VLLM_ROCM_USE_AITER_TRITON_GEMM", "True").lower() in ("true", "1")
    ),
    # use rocm skinny gemms
    "VLLM_ROCM_USE_SKINNY_GEMM": lambda: (
        os.getenv("VLLM_ROCM_USE_SKINNY_GEMM", "True").lower() in ("true", "1")
    ),
    # Pad the fp8 weights to 256 bytes for ROCm
    "VLLM_ROCM_FP8_PADDING": lambda: bool(int(os.getenv("VLLM_ROCM_FP8_PADDING", "1"))),
    "VLLM_ROCM_KDA_MIXED_PREFILL_AKR": lambda: (
        os.environ.get("VLLM_ROCM_KDA_MIXED_PREFILL_AKR", "").strip().lower()
    ),
    "VLLM_ROCM_KDA_MIXED_SPEC_FUSED": lambda: (
        os.environ.get("VLLM_ROCM_KDA_MIXED_SPEC_FUSED", "1").strip().lower()
        in ("1", "true")
    ),
    # Pad the weights for the moe kernel
    "VLLM_ROCM_MOE_PADDING": lambda: bool(int(os.getenv("VLLM_ROCM_MOE_PADDING", "1"))),
    # Whether to use the shuffled kv cache layout
    "VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT": lambda: (
        os.getenv("VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT", "False").lower() in ("true", "1")
    ),
    # Share DP-shared Engram host tables (EngramConfig.dp_shared_memory) as
    # HIP VMM host memory instead of /dev/shm. Disabled by default: on some
    # amdgpu drivers (e.g. 6.16.6) a peer's access to the imported memory
    # keeps it allocated after every process exits (ROCm/rocm-systems#13573).
    "VLLM_ROCM_ENGRAM_HIP_VMM": lambda: (
        os.getenv("VLLM_ROCM_ENGRAM_HIP_VMM", "False").lower() in ("true", "1")
    ),
    # Maximum persistent CTAs for background host-offloaded Engram prefetch
    # lookups. Capping background concurrency keeps PCIe UVA reads near the
    # Little's Law knee while preventing L2 MSHR saturation on concurrent
    # main-stream compute; 0 disables throttling.
    "VLLM_ENGRAM_PREFETCH_MAX_CTAS": lambda: int(
        os.getenv("VLLM_ENGRAM_PREFETCH_MAX_CTAS", "16")
    ),
    # Optional override for the per-CTA row tile (`BLOCK_R`) of background
    # host-offloaded Engram lookups. When unset or "auto", SM120 adapts by row
    # count (1 for rows <= 16, 2 for 17 <= rows <= 32, 8 for 33 <= rows <= 256,
    # 16 for 256 < rows <= 512, 32 for rows > 512 single-node) when
    # VLLM_ENGRAM_LOW_M_MLP_OPT=1, else 32 single-node / 16.
    "VLLM_ENGRAM_PREFETCH_BLOCK_R": lambda: (
        None
        if (v := os.getenv("VLLM_ENGRAM_PREFETCH_BLOCK_R")) is None
        or v.strip() == ""
        or v.strip().lower() == "auto"
        else int(v)
    ),
    # Dynamic low-M PCIe UVA read MLP tuning for background host-offloaded
    # Engram lookups on SM120 (block_r=1 for rows<=16, block_r=2 for
    # 17<=rows<=32, block_r=8 for 33<=rows<=256 with cap>=16, block_r=16 for
    # 256<rows<=512, block_r=32 for rows>512).
    "VLLM_ENGRAM_LOW_M_MLP_OPT": lambda: (
        os.getenv("VLLM_ENGRAM_LOW_M_MLP_OPT", "1").strip().lower() in ("true", "1")
    ),
    # Optional override for the minimum host-offloaded Engram lookup row count
    # from which indices are sorted before lookup. When unset, uses the
    # platform default (8192 on SM120, 36864 on GB200, 32768 on ROCm).
    # Negative values disable sorting.
    "VLLM_ENGRAM_SORT_MIN_ROWS": lambda: (
        int(v)
        if (v := os.getenv("VLLM_ENGRAM_SORT_MIN_ROWS")) is not None and v.strip() != ""
        else None
    ),
    # Minimum prefill token count to defer late Engram layers (e.g. L14) to
    # `max(start_layer + 2, lid - 2)` entry instead of launching before L0.
    "VLLM_ENGRAM_DEFER_MIN_TOKENS": lambda: int(
        os.getenv("VLLM_ENGRAM_DEFER_MIN_TOKENS", "512")
    ),
    # Opt-in per-NUMA /dev/shm backing for DP-shared Engram host tables
    # (one shared copy per host NUMA socket instead of one per node).
    # Equivalent to EngramConfig.dp_shared_memory_per_numa=True.
    "VLLM_ENGRAM_DP_SHARED_MEMORY_PER_NUMA": lambda: (
        os.environ.get("VLLM_ENGRAM_DP_SHARED_MEMORY_PER_NUMA", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    "VLLM_ENGRAM_POOL_MASTER": lambda: os.environ.get("VLLM_ENGRAM_POOL_MASTER"),
    # Maximum wall-clock seconds spent per table in synchronous MADV_COLLAPSE
    # during startup before falling back to MADV_HUGEPAGE (async khugepaged).
    # 0 skips synchronous MADV_COLLAPSE; negative disables the time budget.
    "VLLM_ENGRAM_THP_COLLAPSE_TIMEOUT_S": lambda: float(
        os.getenv("VLLM_ENGRAM_THP_COLLAPSE_TIMEOUT_S", "5.0")
    ),
    # Share DP-shared Engram host tables via host-NUMA cuMem POSIX_FD handles
    # (2 MiB GPU pages on PCIe systems without NVLink FABRIC handles) instead
    # of falling back to /dev/shm.
    "VLLM_ENGRAM_CUMEM_POSIX_FD": lambda: (
        os.environ.get("VLLM_ENGRAM_CUMEM_POSIX_FD", "1").strip().lower()
        not in ("0", "false", "no", "off")
    ),
    # Control checkpoint page-cache eviction in drop_checkpoint_cache():
    # "auto" (default) keeps the Linux page cache when host MemAvailable >=
    # VLLM_KEEP_CHECKPOINT_PAGE_CACHE_MIN_AVAIL_GIB; "1"/"true"/"force" always
    # keeps it; "0"/"false" always runs POSIX_FADV_DONTNEED eviction.
    "VLLM_KEEP_CHECKPOINT_PAGE_CACHE": lambda: (
        os.environ.get("VLLM_KEEP_CHECKPOINT_PAGE_CACHE", "auto").strip().lower()
    ),
    "VLLM_KEEP_CHECKPOINT_PAGE_CACHE_MIN_AVAIL_GIB": lambda: float(
        os.environ.get("VLLM_KEEP_CHECKPOINT_PAGE_CACHE_MIN_AVAIL_GIB", "512")
    ),
    # Custom quick allreduce kernel for MI3* cards
    # Choice of quantization level: FP, INT8, INT6, INT4, INT3 or NONE
    # Recommended for large models to get allreduce
    "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION": env_with_choices(
        "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION",
        "NONE",
        ["FP", "INT8", "INT6", "INT4", "INT3", "NONE"],
    ),
    # Custom quick allreduce kernel for MI3* cards
    # Due to the lack of the bfloat16 asm instruction, bfloat16
    # kernels are slower than fp16,
    # If environment variable is set to 1, the input is converted to fp16
    "VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16": lambda: (
        os.getenv("VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16", "True").lower()
        in ("true", "1")
    ),
    # Custom quick allreduce kernel for MI3* cards.
    # Controls the maximum allowed number of data bytes(MB) for custom quick
    # allreduce communication.
    # Default: 2048 MB.
    # Data exceeding this size will use either custom allreduce or RCCL
    # communication.
    "VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB": lambda: maybe_convert_int(
        os.environ.get("VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB", None)
    ),
    # Custom quick allreduce kernel for MI3* cards.
    # Controls the minimum allowed number of data bytes(MB) required to use
    # custom quick allreduce communication.
    # If unset, use the built-in threshold table.
    "VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB": lambda: maybe_convert_int(
        os.environ.get("VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB", None)
    ),
    # Controls the minimum tensor size (KB, where 1 KB = 1024 bytes) required
    # to use the configured QuickReduce codec. Smaller tensors use FP
    # QuickReduce. This does not affect QuickReduce eligibility.
    "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB": lambda: maybe_convert_int(
        os.environ.get("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB", None)
    ),
    # Enable parallel decode top-16 selection for the MiniMax-M3.1 NVFP4
    # indexer on ROCm gfx950 (MI355X). Set to 1 to enable; disabled by default.
    # Uses runtime shape metadata for mixed batches. FP8 indexers (including
    # mono decode) bypass this path. Requires an image containing this kernel;
    # select the recipe's parallel_topk feature or set this variable explicitly.
    "VLLM_ROCM_PARALLEL_INDEX_TOPK": lambda: (
        os.getenv("VLLM_ROCM_PARALLEL_INDEX_TOPK", "0") == "1"
    ),
    # FP8 ViT attention on ROCm with the AITER backend
    # (--mm-encoder-attn-dtype fp8). 128 zero-pads Q/K/V head_dims below 128
    # to 128 and runs AITER's asm FP8 head_dim-128 kernel instead of its CK-tile
    # kernel (validated on gfx950 with head_dim 80 only; gfx942 is unmeasured).
    # 16 (default; empty or 0 also mean 16) pads only to a multiple of 16.
    # Other values are rejected.
    # Opt-in: it only pays off for large images (break-even about 5k patches
    # per single-image pass; 768x1024 is 0.86x vs BF16 on MI350X, 2048x1600
    # 1.72x). Remove it once AITER has a native head_dim-80 asm FP8 kernel.
    "VLLM_ROCM_VIT_FP8_PAD_HEAD_DIM": lambda: (
        int(
            env_with_choices(
                "VLLM_ROCM_VIT_FP8_PAD_HEAD_DIM", "16", ["", "0", "16", "128"]
            )()
            or 16
        )
        or 16
    ),
    # If set, enable multiprocessing in LLM for the V1 code path.
    "VLLM_ENABLE_V1_MULTIPROCESSING": lambda: bool(
        int(os.getenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1"))
    ),
    "VLLM_LOG_BATCHSIZE_INTERVAL": lambda: float(
        os.getenv("VLLM_LOG_BATCHSIZE_INTERVAL", "-1")
    ),
    "VLLM_DISABLE_COMPILE_CACHE": disable_compile_cache,
    # If set to "0", disable LayerName opaque type for layer_name
    # parameters in custom ops.
    "VLLM_USE_LAYERNAME": lambda: bool(int(os.getenv("VLLM_USE_LAYERNAME", "1"))),
    # If set, use the Rust frontend binary instead of the Python API server
    # process(es).
    "VLLM_USE_RUST_FRONTEND": lambda: bool(
        int(os.getenv("VLLM_USE_RUST_FRONTEND", "0"))
    ),
    # If set, use the packaged Rust client for `vllm bench serve`.
    "VLLM_USE_RUST_BENCH": lambda: bool(int(os.getenv("VLLM_USE_RUST_BENCH", "0"))),
    # Path to the vllm-rs binary. Defaults to "auto" which discovers the
    # binary installed with the vllm package. Used when VLLM_USE_RUST_FRONTEND=1
    # or VLLM_USE_RUST_BENCH=1.
    "VLLM_RUST_FRONTEND_PATH": lambda: _resolve_rust_cli_path(),
    # If set, vllm will run in development mode, which will enable
    # some additional endpoints for developing and debugging,
    # e.g. `/reset_prefix_cache`, and default `--enable-scale-out` to on
    "VLLM_SERVER_DEV_MODE": lambda: bool(int(os.getenv("VLLM_SERVER_DEV_MODE", "0"))),
    # Local directory for post-processed CUDA rank weights from safetensors.
    # Configuration-specific rank manifests share identical payloads.
    # Record with a writable mount; reuse matching snapshots from a read-only mount.
    "VLLM_WEIGHT_SNAPSHOT_DIR": lambda: os.getenv("VLLM_WEIGHT_SNAPSHOT_DIR"),
    # Controls the maximum number of requests to handle in a
    # single asyncio task when processing per-token outputs in the
    # V1 AsyncLLM interface. It is applicable when handling a high
    # concurrency of streaming requests.
    # Setting this too high can result in a higher variance of
    # inter-message latencies. Setting it too low can negatively impact
    # TTFT and overall throughput.
    "VLLM_V1_OUTPUT_PROC_CHUNK_SIZE": lambda: int(
        os.getenv("VLLM_V1_OUTPUT_PROC_CHUNK_SIZE", "128")
    ),
    # If set, vLLM will disable the MLA attention optimizations.
    "VLLM_MLA_DISABLE": lambda: bool(int(os.getenv("VLLM_MLA_DISABLE", "0"))),
    # Number of GPUs per worker in Ray, if it is set to be a fraction,
    # it allows ray to schedule multiple actors on a single GPU,
    # so that users can colocate other actors on the same GPUs as vLLM.
    "VLLM_RAY_PER_WORKER_GPUS": lambda: float(
        os.getenv("VLLM_RAY_PER_WORKER_GPUS", "1.0")
    ),
    # Bundle indices for Ray, if it is set, it can control precisely
    # which indices are used for the Ray bundle, for every worker.
    # Format: comma-separated list of integers, e.g. "0,1,2,3"
    "VLLM_RAY_BUNDLE_INDICES": lambda: os.getenv("VLLM_RAY_BUNDLE_INDICES", ""),
    # In some system, find_loaded_library() may not work. So we allow users to
    # specify the path through environment variable VLLM_CUDART_SO_PATH.
    "VLLM_CUDART_SO_PATH": lambda: os.getenv("VLLM_CUDART_SO_PATH", None),
    # Rank of the process in the data parallel setting
    "VLLM_DP_RANK": lambda: int(os.getenv("VLLM_DP_RANK", "0")),
    # Rank of the process in the data parallel setting.
    # Defaults to VLLM_DP_RANK when not set.
    "VLLM_DP_RANK_LOCAL": lambda: int(
        os.getenv("VLLM_DP_RANK_LOCAL", sys.modules[__name__].VLLM_DP_RANK)
    ),
    # World size of the data parallel setting
    "VLLM_DP_SIZE": lambda: int(os.getenv("VLLM_DP_SIZE", "1")),
    # IP address of the master node in the data parallel setting
    "VLLM_DP_MASTER_IP": lambda: os.getenv("VLLM_DP_MASTER_IP", "127.0.0.1"),
    # Port of the master node in the data parallel setting
    "VLLM_DP_MASTER_PORT": lambda: int(os.getenv("VLLM_DP_MASTER_PORT", "0")),
    # Randomize inputs during dummy runs when using Data Parallel
    "VLLM_RANDOMIZE_DP_DUMMY_INPUTS": lambda: (
        os.environ.get("VLLM_RANDOMIZE_DP_DUMMY_INPUTS", "0") == "1"
    ),
    # Strategy to pack the data parallel ranks for Ray.
    # Available options:
    # - "fill":
    #   for DP master node, allocate exactly data-parallel-size-local DP ranks,
    #   for non-master nodes, allocate as many DP ranks as can fit;
    # - "strict":
    #   allocate exactly data-parallel-size-local DP ranks to each picked node;
    # - "span":
    #   Should be used only when a single DP rank requires multiple nodes.
    #   allocate one DP rank over as many nodes as required for set world_size;
    # This environment variable is ignored if data-parallel-backend is not Ray.
    "VLLM_RAY_DP_PACK_STRATEGY": lambda: os.getenv(
        "VLLM_RAY_DP_PACK_STRATEGY", "strict"
    ),
    # Optional comma-separated list of node IPs that Ray data-parallel
    # placement groups may use. When set, create_dp_placement_groups only
    # considers these nodes (the DP master node is always included).
    # This environment variable is ignored if data-parallel-backend is not Ray.
    "VLLM_RAY_DP_PLACEMENT_NODE_IPS": lambda: os.getenv(
        "VLLM_RAY_DP_PLACEMENT_NODE_IPS", ""
    ),
    # Comma-separated *additional* prefixes of env vars to copy from the
    # driver to Ray workers.  These are merged with the built-in defaults
    # defined in ``vllm.ray.ray_env`` (VLLM_, etc.).  Example: "MYLIB_,OTHER_"
    "VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY": lambda: os.getenv(
        "VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY", ""
    ),
    # Comma-separated *additional* individual env var names to copy from
    # the driver to Ray workers.  Merged with the built-in defaults
    # defined in ``vllm.ray.ray_env`` (PYTHONHASHSEED).
    # Example: "MY_SECRET,MY_FLAG"
    "VLLM_RAY_EXTRA_ENV_VARS_TO_COPY": lambda: os.getenv(
        "VLLM_RAY_EXTRA_ENV_VARS_TO_COPY", ""
    ),
    # Use model_redirect to redirect the model name to a local folder.
    # `model_redirect` can be a json file mapping the model between
    # repo_id and local folder:
    # {"meta-llama/Llama-3.2-1B": "/tmp/Llama-3.2-1B"}
    # or a space separated values table file:
    # meta-llama/Llama-3.2-1B   /tmp/Llama-3.2-1B
    "VLLM_MODEL_REDIRECT_PATH": lambda: os.environ.get(
        "VLLM_MODEL_REDIRECT_PATH", None
    ),
    # Whether to use atomicAdd reduce in gptq/awq marlin kernel.
    "VLLM_MARLIN_USE_ATOMIC_ADD": lambda: (
        os.environ.get("VLLM_MARLIN_USE_ATOMIC_ADD", "0") == "1"
    ),
    # The online quantization dtype for humming kernel
    "VLLM_HUMMING_ONLINE_QUANT_CONFIG": lambda: maybe_convert_json_str_or_file(
        os.environ.get("VLLM_HUMMING_ONLINE_QUANT_CONFIG", None)
    ),
    # The activation dtype config for humming kernel. Explicit schemas disable
    # fallback unless the config includes "allow_fallback": true.
    "VLLM_HUMMING_INPUT_QUANT_CONFIG": lambda: maybe_convert_json_str_or_file(
        os.environ.get("VLLM_HUMMING_INPUT_QUANT_CONFIG", None)
    ),
    # Whether to use fp16 accumulator mma
    "VLLM_HUMMING_USE_F16_ACCUM": lambda: maybe_convert_bool(
        os.environ.get("VLLM_HUMMING_USE_F16_ACCUM", "0")
    ),
    # N multiple of the SM120 Humming MoE weight padding (64, 128 or 256).
    # Below 256 the kernels read fewer padded rows but lose their widest tiles:
    # decode engines take 64, prefill engines 128 at most.
    "VLLM_HUMMING_MOE_PAD_N": lambda: int(
        os.environ.get("VLLM_HUMMING_MOE_PAD_N", "256")
    ),
    # Whether to use indexed gemm for humming moe
    # if 1, force use indexed gemm
    # if 0, force use grouped gemm
    # if None, choose better gemm type automatically
    "VLLM_HUMMING_MOE_GEMM_TYPE": lambda: os.environ.get(
        "VLLM_HUMMING_MOE_GEMM_TYPE", None
    ),
    # Whether to use DeepEPLL kernels for NVFP4 quantization and dispatch method
    # only supported on Blackwell GPUs and with
    # https://github.com/deepseek-ai/DeepEP/pull/341
    "VLLM_DEEPEPLL_NVFP4_DISPATCH": lambda: bool(
        int(os.getenv("VLLM_DEEPEPLL_NVFP4_DISPATCH", "0"))
    ),
    # Whether to turn on the outlines cache for V1
    # This cache is unbounded and on disk, so it's not safe to use in
    # an environment with potentially malicious users.
    "VLLM_V1_USE_OUTLINES_CACHE": lambda: (
        os.environ.get("VLLM_V1_USE_OUTLINES_CACHE", "0") == "1"
    ),
    # Whether using Pathways
    "VLLM_TPU_USING_PATHWAYS": lambda: bool(
        "proxy" in os.getenv("JAX_PLATFORMS", "").lower()
    ),
    # Allow use of DeepGemm kernels for fused moe ops.
    "VLLM_USE_DEEP_GEMM": lambda: bool(int(os.getenv("VLLM_USE_DEEP_GEMM", "1"))),
    # Allow use of DeepGemm specifically for MoE fused ops (overrides only MoE).
    "VLLM_MOE_USE_DEEP_GEMM": lambda: bool(
        int(os.getenv("VLLM_MOE_USE_DEEP_GEMM", "1"))
    ),
    # Whether to use E8M0 scaling when DeepGEMM is used on Blackwell GPUs.
    "VLLM_USE_DEEP_GEMM_E8M0": lambda: bool(
        int(os.getenv("VLLM_USE_DEEP_GEMM_E8M0", "1"))
    ),
    # Whether to create TMA-aligned scale tensor when DeepGEMM is used.
    "VLLM_USE_DEEP_GEMM_TMA_ALIGNED_SCALES": lambda: bool(
        int(os.getenv("VLLM_USE_DEEP_GEMM_TMA_ALIGNED_SCALES", "1"))
    ),
    # Opt-in MLA DCP query replication: skip the decode query all-gather.
    "VLLM_DCP_Q_REPLICATE": lambda: bool(int(os.getenv("VLLM_DCP_Q_REPLICATE", "0"))),
    # Opt-in eager side-stream overlap of W_UV mla_bmm with DCP LSE all_gather
    # in cp_lse_ag_out_rs_v_up_proj (v_first path, guarded out of CUDA Graph
    # capture/warmup).
    "VLLM_DCP_ASYNC_LSE_AG": lambda: (
        os.getenv("VLLM_DCP_ASYNC_LSE_AG", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # DeepGemm JITs the kernels on-demand. The warmup attempts to make DeepGemm
    # JIT all the required kernels before model execution so there is no
    # JIT'ing in the hot-path. However, this warmup increases the engine
    # startup time by a couple of minutes.
    # Available options:
    #  - "skip"  : Skip warmup.
    #  - "full"  : Warmup deepgemm by running all possible gemm shapes the
    #   engine could encounter.
    #  - "relax" : Select gemm shapes to run based on some heuristics. The
    #   heuristic aims to have the same effect as running all possible gemm
    #   shapes, but provides no guarantees.
    "VLLM_DEEP_GEMM_WARMUP": env_with_choices(
        "VLLM_DEEP_GEMM_WARMUP",
        "relax",
        [
            "skip",
            "full",
            "relax",
        ],
    ),
    # Whether to use fused grouped_topk used for MoE expert selection.
    "VLLM_USE_FUSED_MOE_GROUPED_TOPK": lambda: bool(
        int(os.getenv("VLLM_USE_FUSED_MOE_GROUPED_TOPK", "1"))
    ),
    # Skip cudagraph/DP padding tokens in the MoE path by forcing their expert
    # ids to -1 so the dispatch and experts drop them. Requires a MoE kernel that
    # treats topk_id == -1 as a skip sentinel. Grouped routers apply it too;
    # on ROCm AITER only with the model's opt-in under DeepEP v2.
    # Under DP, TRT-LLM block-FP8/MXFP8 monolithic MoE then takes vLLM's
    # routing instead of routing from logits; 0 restores the kernel's routing.
    "VLLM_MOE_SKIP_PADDING": lambda: bool(int(os.getenv("VLLM_MOE_SKIP_PADDING", "1"))),
    # Step5 SP dense/shared MLPs: opt into TP-sharded weights with AG/RS
    # instead of replicated weights and local-token computation.
    "VLLM_STEP5_SHARD_SP_SHARED_EXPERT": lambda: bool(
        int(os.getenv("VLLM_STEP5_SHARD_SP_SHARED_EXPERT", "0"))
    ),
    # Kimi-K3 only. Under sequence-parallel MoE the dense and shared-expert MLPs
    # are replicated on every rank, so each rank streams the whole weight to
    # serve its own token shard. Shard them across TP instead: the MLP then
    # all-gathers the full token set, computes this rank's partial, and
    # reduce-scatters (which both sums across TP and restores the sequence
    # sharding). Trades weight bandwidth and resident memory for two collectives
    # per layer, so it only wins at low token counts: intended for decode
    # instances in a P/D disaggregated deployment, not for prefill or unified
    # serving.
    "VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT": lambda: bool(
        int(os.getenv("VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT", "0"))
    ),
    "VLLM_KIMI_AKR": lambda: os.environ.get("VLLM_KIMI_AKR", "").strip().lower(),
    **{name: _lowered(name) for name in KIMI_AKR_SUB_SWITCHES},
    "VLLM_KIMI_AKR_DOWN_QUANT_MAX_M": lambda: os.environ.get(
        "VLLM_KIMI_AKR_DOWN_QUANT_MAX_M"
    ),
    "VLLM_KIMI_AKR_DRAFT_AR_MAX_ROWS": lambda: os.environ.get(
        "VLLM_KIMI_AKR_DRAFT_AR_MAX_ROWS"
    ),
    "VLLM_KIMI_AKR_KDA_IN_PROJ_MAX_M": lambda: os.environ.get(
        "VLLM_KIMI_AKR_KDA_IN_PROJ_MAX_M"
    ),
    "VLLM_KIMI_AKR_KDA_IN_PROJ_MIN_M": lambda: os.environ.get(
        "VLLM_KIMI_AKR_KDA_IN_PROJ_MIN_M"
    ),
    "VLLM_KIMI_AKR_KDA_IN_PROJ_VARIANT": lambda: (
        os.environ.get("VLLM_KIMI_AKR_KDA_IN_PROJ_VARIANT", "").strip().lower()
    ),
    "VLLM_KIMI_AKR_KDA_PREFILL": lambda: (
        os.environ.get("VLLM_KIMI_AKR_KDA_PREFILL", "").strip().lower()
    ),
    "VLLM_KIMI_AKR_KDA_PREFILL_IMPL": lambda: (
        os.environ.get("VLLM_KIMI_AKR_KDA_PREFILL_IMPL", "auto").strip().lower()
    ),
    "VLLM_KIMI_AKR_MOE_MAX_M": lambda: maybe_convert_int(
        os.environ.get("VLLM_KIMI_AKR_MOE_MAX_M")
    ),
    "VLLM_KIMI_AKR_ROUTER_MAX_M": lambda: os.environ.get("VLLM_KIMI_AKR_ROUTER_MAX_M"),
    "VLLM_KIMI_AKR_SCORE_TOPK_ZERO_COUNTS": lambda: (
        os.environ.get("VLLM_KIMI_AKR_SCORE_TOPK_ZERO_COUNTS", "1") != "0"
    ),
    "VLLM_KIMI_AKR_SHARED_AT": lambda: (
        os.environ.get("VLLM_KIMI_AKR_SHARED_AT", "experts").strip().lower()
    ),
    "VLLM_KIMI_AKR_WARM_WORKERS": lambda: int(
        os.environ.get("VLLM_KIMI_AKR_WARM_WORKERS", "8")
    ),
    # Kimi K3 hybrid decode (TP attention + sequence-parallel MegaMoE layers with a
    # replicated shared expert): run each MoE layer through the DEP MoE schedule
    # (EpMoeLayer) up to its FRONT_MAX tokens per rank.
    "VLLM_KIMI_K3_HYBRID_EP_MOE": lambda: bool(
        int(os.getenv("VLLM_KIMI_K3_HYBRID_EP_MOE", "0"))
    ),
    # Kimi K3 specialized decode: the opt-in options for low-latency TP8 x DCP8
    # verify steps (DSpark k = 4, one to eight requests): the tensor-core sparse
    # decode, the DCP8 value spread, top-k digits and local split, the scorer
    # prefetch, 40-row query tiles, KdaSplitB and four-CTA KDA clusters, the o_proj
    # options and the TP8 x DCP8 target-logits HeadGather. Some change the
    # reduction order. Validated on GB300 only.
    "VLLM_KIMI_K3_LOW_LATENCY_DECODE": lambda: bool(
        int(os.getenv("VLLM_KIMI_K3_LOW_LATENCY_DECODE", "0"))
    ),
    # Kimi K3 only, and unrelated to the MoE flags above. Tap the pre-norm
    # AttnRes mixture, rather than the post-mixture sum, as the auxiliary
    # hidden state handed to a DFlash drafter. This changes the numerics the
    # speculator sees, so it is off by default while the effect is measured.
    "VLLM_KIMI_K3_AUX_ATTN_RES_STREAM": lambda: bool(
        int(os.getenv("VLLM_KIMI_K3_AUX_ATTN_RES_STREAM", "0"))
    ),
    # Use the SM100 BF16 GEMM-AR kernel for eligible Kimi-K3 row-parallel
    # attention projections. All TP ranks must belong to one NVLink domain.
    "VLLM_KIMI_K3_GEMM_AR": lambda: bool(int(os.getenv("VLLM_KIMI_K3_GEMM_AR", "1"))),
    # Opt-in SM120 grouped MXFP8 BMM for MLA W_UK_T (query absorption) and
    # W_UV (V up-projection) on large prefill batches (>=1024 tokens) when head
    # dims are multiples of 128. Off by default pending accuracy validation.
    "VLLM_KIMI_K3_MLA_BMM_MXFP8": lambda: (
        os.getenv("VLLM_KIMI_K3_MLA_BMM_MXFP8", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Opt-in TP row-split + SM120 Online MXFP8 for Kimi-K3.1 DSpark context
    # projection (prefill_context_kv_only): keeps target aux hidden states
    # SP-sharded across TP, quantizes draft `fc` to MXFP8 online, and gathers
    # only the normalized projected context states.
    "VLLM_KIMI_K3_DSPARK_TP_MXFP8": lambda: (
        os.getenv("VLLM_KIMI_K3_DSPARK_TP_MXFP8", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Opt-in eager flat-ring PCIe DMA ring-hop CE<->SM overlap for Kimi-K3.1
    # sequence-parallel attention: streams AG||in_proj (with direct FP4->MXFP8
    # swizzled transcode on KDA) and (o_norm+o_proj)||RS.
    "VLLM_KIMI_K3_RING_HOP_OVERLAP": lambda: (
        os.getenv("VLLM_KIMI_K3_RING_HOP_OVERLAP", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Minimum per-rank shard rows for Kimi-K3 ring-hop overlap (default 1024;
    # validated >= 128 and multiple of 128 so F8_128x4 MXFP8 swizzle tiles stay
    # aligned, e.g. 256 covers T in [2048, 7680] tail steps on TP8).
    "VLLM_KIMI_K3_RING_HOP_MIN_SHARD_ROWS": lambda: int(
        os.getenv("VLLM_KIMI_K3_RING_HOP_MIN_SHARD_ROWS", "1024") or "1024"
    ),
    # Opt-in Wave 17B-2 single-pass dual FP4->(MXFP8+BF16) and 3-slot L2-hot
    # cyclic ring-hop AG for Kimi-K3.1 DSA (and KDA cyclic MXFP8 buffers).
    "VLLM_KIMI_K3_DSA_AG_DIRECT_MXFP8": lambda: (
        os.getenv("VLLM_KIMI_K3_DSA_AG_DIRECT_MXFP8", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Opt-in SM120 H=7168 7x1024 prefix-first AttnRes kernel (A/B vs stock).
    "VLLM_KIMI_K3_ATTN_RES_7168": lambda: (
        os.getenv("VLLM_KIMI_K3_ATTN_RES_7168", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Opt-in SM120 dual-output BF16 + F8_128x4 swizzled MXFP8 fusion in AttnRes.
    "VLLM_KIMI_K3_ATTN_RES_MXFP8_FUSE": lambda: (
        os.getenv("VLLM_KIMI_K3_ATTN_RES_MXFP8_FUSE", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Opt-in Kimi-K3 prefill fusion: skip standalone torch.add(shared, routed)
    # in deferred MoE post-combine and pass (routed, shared) as (delta, delta2)
    # into the next layer's AttnRes kernel with 0-ULP BF16 parity.
    "VLLM_KIMI_K3_ATTN_RES_FUSE_MOE_ADD": lambda: (
        os.getenv("VLLM_KIMI_K3_ATTN_RES_FUSE_MOE_ADD", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Opt-in SM120 CUDA-Graph-safe small-batch decode AttnRes (H=7168,
    # num_tokens <= 256) with Split-D Gram-matrix parallelism and fused
    # F8_128x4 swizzled MXFP8 quantization (plus optional Humming scales).
    "VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE": lambda: (
        os.getenv("VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE", "0")
        .strip()
        .lower()
        in ("true", "1", "yes", "on")
    ),
    # Opt-in SM120 CUDA-Graph-safe decode MXFP8-packed sequence-parallel
    # all_gather: locally quantizes sharded AttnRes outputs [M/TP, 7168] into
    # contiguous packed int32 [M/TP, 1848] (7,392 B/row, -48.4% PCIe traffic;
    # or +BF16 wkv_index tail for DSA), gathers over PCIe IPC, and unpacks +
    # F8_128x4-swizzles into QuantizedActivation(kMxfp8Dynamic) for downstream
    # KDA/DSA/MLP linears without duplicating full-batch mxfp8_e4m3_quantize.
    "VLLM_KIMI_K3_SM120_SP_AG_MXFP8": lambda: (
        os.getenv("VLLM_KIMI_K3_SM120_SP_AG_MXFP8", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Opt-in CUDA-Graph-safe Kimi-K3 non-MegaMoE decode overlap: runs grouped
    # top-k on the main stream right after gate concurrently with
    # routed_expert_down_proj (+ packed Humming MXFP8 quantization when raw
    # MXFP8 RDMA dispatch is active) on the auxiliary down-proj stream.
    "VLLM_KIMI_K3_OVERLAP_TOPK_QUANT_WITH_DOWN_PROJ": lambda: (
        os.getenv("VLLM_KIMI_K3_OVERLAP_TOPK_QUANT_WITH_DOWN_PROJ", "0")
        .strip()
        .lower()
        in ("true", "1", "yes", "on")
    ),
    # Opt-in FlashKDA K1 inline width-4 causal conv1d + SiLU (eliminates
    # standalone packed_causal_conv1d_fn launch, Q/K HBM round-trip, and
    # shrinks KDA conv workspace from 3 planes to 1 V plane).
    "VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D": lambda: (
        os.getenv("VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Minimum non-spec prefill token count to dispatch FlashKDA K1 inline
    # width-4 causal conv1d (real SM120 L0: +6.1% at T=16384, +3.0% at T=8192,
    # -7.7% at T=4096; below threshold falls back cleanly to
    # packed_causal_conv1d_fn while retaining the 1-plane workspace savings).
    "VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D_MIN_TOKENS": lambda: int(
        os.getenv("VLLM_KIMI_K3_FLASHKDA_FUSED_CONV1D_MIN_TOKENS", "8192")
    ),
    # Opt-in Kimi-K3.1 SP latent-MoE deferred last-chunk RDMA combine:
    # 0 = off (default), 1 = Phase 1 only (overlap routed_output_transform
    # [:ready_rows] with C(last) and join inside MoERunner), 2 = Phase 1 +
    # Phase 2 (also overlap next-layer SM120 Triton attn_res[:ready_rows]),
    # 3 = Phase 1 + Phase 2 + Phase 3 (also overlap next-layer KDA/DSA
    # attention input projections on [:ready_rows] before joining C(last)).
    "VLLM_KIMI_K3_DEFER_LAST_COMBINE": lambda: int(
        os.getenv("VLLM_KIMI_K3_DEFER_LAST_COMBINE", "0").strip() or "0"
    ),
    # Opt-in B300 (SM100/103) K3.1 DCP=1 wide specialized attention token cap
    # (0 keeps default ATTENTION_MAX=480; e.g. 768 lifts wide attention to 768).
    "VLLM_KIMI_K3_B300_WIDE_ATTENTION_MAX": lambda: max(
        0, int(os.getenv("VLLM_KIMI_K3_B300_WIDE_ATTENTION_MAX", "0"))
    ),
    # Opt-in B300 (SM100/103) K3.1 DCP=1 WideMoE token cap independent of wide
    # attention (0 keeps default ATTENTION_MAX=480; e.g. 1024 lifts WideMoE up
    # to moe.experts.WIDE_ROWS=1024 independently of WIDE_ATTENTION_MAX).
    "VLLM_KIMI_K3_B300_WIDE_MOE_MAX": lambda: max(
        0, int(os.getenv("VLLM_KIMI_K3_B300_WIDE_MOE_MAX", "0"))
    ),
    # Opt-in B300 K3.1 DSpark ShardedMarkov max concurrent requests cap
    # (default 64 keeps Lamport Gather only; >64 up to 256 uses deadlock-free
    # TP all_gather_into_tensor for the 4-word top-1 exchange while keeping
    # Lamport mailboxes strictly at ROWS_CAP=64).
    "VLLM_KIMI_K3_B300_SHARDED_MARKOV_MAX_REQS": lambda: max(
        64, int(os.getenv("VLLM_KIMI_K3_B300_SHARDED_MARKOV_MAX_REQS", "64"))
    ),
    # Opt-in B300 (SM100/103) K3.1 fp8_ds_mla DCP=1 FusedIndexer enablement
    # (replaces stock sparse_attn_indexer + logical->physical conversion with
    # 2-kernel PDL FusedIndexer directly emitting FlashMLA physical KV rows).
    "VLLM_KIMI_K3_B300_FP8_DS_MLA_FUSED_INDEXER": lambda: (
        os.getenv("VLLM_KIMI_K3_B300_FP8_DS_MLA_FUSED_INDEXER", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Opt-in B300 (SM100/103) K3.1 stock DSA indexer logits dtype override
    # ("" keeps attention_config.indexer_logits_dtype; "bfloat16"/"bf16" or
    # "float32"/"fp32" overrides on SM100/SM103 without editing attention-config).
    "VLLM_KIMI_K3_B300_INDEXER_LOGITS_DTYPE": lambda: (
        os.getenv("VLLM_KIMI_K3_B300_INDEXER_LOGITS_DTYPE", "").strip().lower()
    ),
    # Opt-in B300 (SM100/103) K3.1 WideMoE sharded front on the B=321..1024
    # TRTLLM-Gen routed-expert path (replaces replicated down_proj + gate BF16
    # GEMMs with 1/TP column-sharded GEMM + WidePublish NVLink multicast +
    # WideUnpackTrtllm Lamport unpack).
    "VLLM_KIMI_K3_B300_WIDE_MOE_SHARDED_FRONT": lambda: (
        os.getenv("VLLM_KIMI_K3_B300_WIDE_MOE_SHARDED_FRONT", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Opt-in B300 (SM100/103) K3.1 KdaFusedWS unlock for q=2 (K=1 speculative
    # verify steps) with 1-CTA/SM SMEM occupancy floor preventing setmaxnreg
    # register-pool deadlock on small-window q=2 shapes.
    "VLLM_KIMI_K3_B300_KDA_FUSED_WS_Q2": lambda: (
        os.getenv("VLLM_KIMI_K3_B300_KDA_FUSED_WS_Q2", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Opt-in B300 (SM100/103) K3.1 fp8_ds_mla DCP>1 #63 one-round top-k merge
    # + NVLink LL64 TopkExchange (replaces stock DcpTopkAggregator NCCL AG +
    # local_slots filter on FlashMLASparseImpl DCP decode).
    "VLLM_KIMI_K3_B300_DCP8_TOPK_EXCHANGE": lambda: (
        os.getenv("VLLM_KIMI_K3_B300_DCP8_TOPK_EXCHANGE", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Opt-in B300 (SM100/103) K3.1 DCP>1 Native 96-head fp8_ds_mla (656 B KV)
    # CuTeDSL sparse decode kernel (`DsMla96Decode`), replacing FlashMLA's
    # 96->128 head-padded kernel + split-KV combine + per-layer
    # `get_mla_metadata()` rebuilds.
    "VLLM_KIMI_K3_B300_NATIVE_96HEAD_DS_MLA": lambda: (
        os.getenv("VLLM_KIMI_K3_B300_NATIVE_96HEAD_DS_MLA", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Opt-in B300 (SM100/103) K3.1 fp8_ds_mla Split Query (QueryNorm + Q_B
    # split-K GEMM + MlaAbsorb from SPLIT_FROM=21 rows, both DCP=1 and DCP>1),
    # replacing MlaQuery's multi-wave per-head RMSNorm/DSMEM grid.
    "VLLM_KIMI_K3_B300_FP8_DS_MLA_SPLIT_QUERY": lambda: (
        os.getenv("VLLM_KIMI_K3_B300_FP8_DS_MLA_SPLIT_QUERY", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Opt-in B300 (SM100/103) K3.1 DCP>1 unlock for VLLM_KIMI_K3_B300_WIDE_*
    # token caps (WideAttention + DcpBox mailboxes up to 1024, WideMoE up to
    # 1024), preventing R>160 verify steps from falling back to stock Triton KDA
    # / stock MoE / stock MLA past ATTENTION_MAX=480.
    "VLLM_KIMI_K3_B300_DCP_WIDE_UNLOCK": lambda: (
        os.getenv("VLLM_KIMI_K3_B300_DCP_WIDE_UNLOCK", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Opt-in B300 (SM100/103) K3.1 WideMoE.tail() fusion cap via
    # KimiK3LatentMoETailOp (0 keeps stock AR+RMSNorm + addmm + AR#2; e.g.
    # 512/768 fuses routed AR+RMSNorm with shared RS and NVLS-multicast up_proj).
    "VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_FUSION_MAX": lambda: max(
        0, int(os.getenv("VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_FUSION_MAX", "0"))
    ),
    # Opt-in B300 (SM100/103) K3.1 WideMoE routed-expert engine crossover table
    # ("" keeps default "65-320:spec,321-1024:trtllm"; engines: spec (8-tok
    # tcgen05), spec16 (16-tok tcgen05), trtllm; e.g.
    # "65-256:spec,257-640:spec16,641-1024:trtllm").
    "VLLM_KIMI_K3_B300_WIDE_MOE_ENGINES": lambda: (
        os.getenv("VLLM_KIMI_K3_B300_WIDE_MOE_ENGINES", "").strip()
    ),
    # Opt-in B300 (SM100/103) K3.1 DSpark ShardedMarkov fast wide path:
    # (1) fused all_gather_into_tensor + sharded cache scatter eliminating the
    # [TP, M, V/TP] -> [M, V] transpose copy past ROWS_CAP=64; (2) wide
    # Lamport top-1 Gather mailboxes up to max_rows (<=256, 64 KiB symm mem).
    "VLLM_KIMI_K3_B300_SHARDED_MARKOV_FUSED_SCATTER": lambda: (
        os.getenv("VLLM_KIMI_K3_B300_SHARDED_MARKOV_FUSED_SCATTER", "0")
        .strip()
        .lower()
        in ("true", "1", "yes", "on")
    ),
    # Opt-in B300 K3.1 dynamic spec ladder guard for pad_spec_decode: defer
    # 1-token waiting admissions by 1 step when admitting at current pad_k
    # would exceed dynamic_sd_lookup's FULL CUDA graph request cap for pad_k,
    # and include deferred waiting reqs in next-step dynamic_sd_lookup so
    # the next step drops cleanly to the lower K without starvation.
    "VLLM_KIMI_K3_B300_PAD_SPEC_LADDER_GUARD": lambda: (
        os.getenv("VLLM_KIMI_K3_B300_PAD_SPEC_LADDER_GUARD", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Opt-in B300 (SM100/103) K3.1 DCP=8 #63 TopkExchange streaming 2-warp/rank
    # histogram (`exchange_merge_digits`) max-row cap (0 keeps stock 48 under
    # VLLM_KIMI_K3_LOW_LATENCY_DECODE; e.g. 576/768 unlocks high-batch decode).
    "VLLM_KIMI_K3_B300_TOPK_EXCHANGE_DIGITS_MAX_ROWS": lambda: max(
        0,
        int(os.getenv("VLLM_KIMI_K3_B300_TOPK_EXCHANGE_DIGITS_MAX_ROWS", "0")),
    ),
    # Opt-in B300 (SM100/103) K3.1 DCP #63 TopkExchange per-rank round-1
    # candidate count override (0 keeps stock 1.5x fair share = 384 at DCP8;
    # e.g. 512 raises the PD+DCP block-interleave saturation threshold +33%
    # while keeping 2-warp/rank digits merge and shrinking rescue_slots 5->3).
    "VLLM_KIMI_K3_B300_DCP_MERGE_LOCAL_TOPK": lambda: max(
        0,
        int(os.getenv("VLLM_KIMI_K3_B300_DCP_MERGE_LOCAL_TOPK", "0")),
    ),
    # Opt-in B300 (SM100/103) K3.1 DCP #63 TopkExchange fast rescue + pipelined
    # post-plane LL reload: 16B-vectorized 4096-token-chunk `push_local_topk`
    # with early exit and flattened peer stores, plus active-lane bit-plane
    # polling and parallel post-plane key-pair reload in `exchange_merge_digits`.
    "VLLM_KIMI_K3_B300_TOPK_EXCHANGE_FAST_RESCUE": lambda: (
        os.getenv("VLLM_KIMI_K3_B300_TOPK_EXCHANGE_FAST_RESCUE", "0")
        .strip()
        .lower()
        in ("true", "1", "yes", "on")
    ),
    # Opt-in B300 (SM100/103) K3.1 DCP=8 mid-batch 2-CTA/row `IndexerLocalTopk`
    # cluster split for rows 41..74 (e.g. 50 rows -> 100/148 SMs) with automatic
    # PDL livelock guard when `rows * clusters + rows > 148`.
    "VLLM_KIMI_K3_B300_TOPK_EXCHANGE_LOCAL_SPLIT_MID": lambda: (
        os.getenv("VLLM_KIMI_K3_B300_TOPK_EXCHANGE_LOCAL_SPLIT_MID", "0")
        .strip()
        .lower()
        in ("true", "1", "yes", "on")
    ),
    # Opt-in B300 (SM100/103) K3.1 DCP #63 `ExchangeMerge` PDL max-row cap
    # override (-1 keeps stock 148; 0 disables PDL to eliminate zero-backoff L2
    # `ld.relaxed.sys` spin contention during `IndexerLocalTopk`).
    "VLLM_KIMI_K3_B300_TOPK_EXCHANGE_PDL_MAX_ROWS": lambda: int(
        os.getenv("VLLM_KIMI_K3_B300_TOPK_EXCHANGE_PDL_MAX_ROWS", "-1")
    ),
    # Opt-in B300 (SM100/103) K3.1 WideMoE tail fusion directly into the next
    # layer's (or final) ClusterAttnRes (`PreparedAttnRes.run_wide_ring`),
    # eliminating all 92 LamportCopyKernel launches and 1.27 GB/step intermediate
    # hidden copies when VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_FUSION_MAX > 0.
    "VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_FUSE_ATTN_RES": lambda: (
        os.getenv("VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_FUSE_ATTN_RES", "0")
        .strip()
        .lower()
        in ("true", "1", "yes", "on")
    ),
    # Optional schedule override for wide KimiK3LatentMoETailOp (max_m > 128):
    # "" / "legacy" (default, strict opt-in) = stock 32-CTA cluster collective +
    #   64x32@1x8 GEMM + 128-thread LamportCopy;
    # "auto" = WideFlat 2-phase collective + wide MMA tiler
    #   (<=128: 64x32@1x8, >128: 64x64@2x2) + 256T Copy;
    # "flat-legacy" = WideFlat collective + 64x32@1x8 GEMM + 128T Copy;
    # "<BM>x<BN>@<CM>x<CN>" = WideFlat collective + explicit wide GEMM tiler.
    "VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_SCHEDULE": lambda: (
        os.getenv("VLLM_KIMI_K3_B300_WIDE_MOE_TAIL_SCHEDULE", "").strip().lower()
    ),
    # Opt-in B300 (SM100/103) persistent multi-row Pre-PDL WideAttnRes across
    # M=65..768: replaces 7*M-CTA ClusterAttnRes in 92L WideMoE tail direct
    # fusion and enables persistent Pre-PDL WideAttnRes on all 93L Post-Attn
    # (and non-fused Pre-Attn/Final) sites in SpecializedDecode.run_wide().
    "VLLM_KIMI_K3_B300_WIDE_ATTN_RES": lambda: (
        os.getenv("VLLM_KIMI_K3_B300_WIDE_ATTN_RES", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Opt-in B300 (SM100/103) FP32-exact wide o_proj + TwoShot Lamport AR +
    # WideAttnRes fusion across M=65..768 (93L Post-Attn, TP8/TP16, strictly
    # deterministic FP32 reduction with zero NVLS multimem.ld_reduce.bf16x2).
    "VLLM_KIMI_K3_B300_WIDE_OPROJ_FUSION": lambda: (
        os.getenv("VLLM_KIMI_K3_B300_WIDE_OPROJ_FUSION", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Opt-in B300 (SM100/103) DecodeProjection split-K -> cuBLAS row threshold.
    # Default 0 keeps stock SPLIT_K_ROWS + 1 = 65 (warp 1..16, split_k 17..64,
    # cuBLAS 65+). Positive values lower the cuBLAS cutoff (e.g. 33, 40, 49, 64),
    # clamped to <= 65 so split_k never widens past 64 columns.
    "VLLM_KIMI_K3_B300_PROJ_CUBLAS_MIN_ROWS": lambda: max(
        0,
        int(os.getenv("VLLM_KIMI_K3_B300_PROJ_CUBLAS_MIN_ROWS", "0")),
    ),
    # Opt-in B300 (SM100/103) exact dynamic SMEM launch for DecodeProjection's
    # SplitKGemm instead of requesting full SM SMEM capacity (233,472 B). Restores
    # PDL predecessor SMEM headroom (ClusterAttnRes ~3 KB) on 1-CTA/SM launches
    # and enables 2-CTA/SM residency on compact split-K tactics (<= 112 KiB).
    "VLLM_KIMI_K3_B300_PROJ_SPLITK_EXACT_SMEM": lambda: (
        os.getenv("VLLM_KIMI_K3_B300_PROJ_SPLITK_EXACT_SMEM", "0")
        .strip()
        .lower()
        in ("true", "1", "yes", "on")
    ),
    # Opt-in B300 (SM100/103) DecodeProjection SplitKGemm tactic policy for
    # M in 17..64: "" (default stock), "deep" (1-wave tight mma_n + max PDL-safe
    # stages), "splitk4" (split_k=4 3-wave KDA 396 CTAs / 89.2% SM eff + tight
    # mma_n), or "2cta" (exact-SMEM <= 112 KiB 2-CTA/SM single-wave residency).
    "VLLM_KIMI_K3_B300_PROJ_SPLITK_POLICY": lambda: (
        os.getenv("VLLM_KIMI_K3_B300_PROJ_SPLITK_POLICY", "").strip().lower()
    ),
    # Opt-in minimum M cutoff for SM120 Humming 2-CTA/SM prefill kernel
    # (48x256x128 c=2) when VLLM_HUMMING_MASKED_PREFILL_2CTA=1 and E <= 32.
    # Default 4097 keeps stock max(4096, 128*E)+1 / max(4096, 64*E)+1.
    "VLLM_HUMMING_PREFILL_2CTA_MIN_M": lambda: int(
        os.getenv("VLLM_HUMMING_PREFILL_2CTA_MIN_M", "4097")
    ),
    # Opt-in CUDA/SM120 coalesced Triton transpose for MLA DCP query all-gather
    # (uses all_gather_into + coalesced [W, T, H, D] -> [T, W*H, D] copy
    # instead of generic PyTorch dim=1 movedim copy on non-capturing calls).
    "VLLM_SM120_DCP_COALESCED_QGATHER": lambda: (
        os.getenv("VLLM_SM120_DCP_COALESCED_QGATHER", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Opt-in CUDA/SM120 MLA DCP ag_rs v_first combine: up-project W_UV into
    # head-major [H, B, V] before dim-0 reduce_scatter (4x wire contraction
    # 512 -> 128 and zero pre/post movedim transposes on ag_rs).
    "VLLM_SM120_DCP_V_FIRST_AGRS": lambda: (
        os.getenv("VLLM_SM120_DCP_V_FIRST_AGRS", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Opt-in cross-chunk RDMA MoE schedule: defer MK_INTERNAL_OVERLAPPED
    # `shared_experts` from the head D(0) window to run concurrently with the
    # exposed tail C(last) RDMA combine window.
    "VLLM_MOE_SHARED_EXPERT_OVERLAP_TAIL_COMBINE": lambda: (
        os.getenv("VLLM_MOE_SHARED_EXPERT_OVERLAP_TAIL_COMBINE", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Fuse eligible sequence-parallel row-parallel projections with their TP
    # reduce-scatter using the SM100 BF16/MXFP8 GEMM-RS kernel (Kimi-K3
    # attention/shared-expert projections, DeepSeek-V4.1 ``wo_b``). All TP
    # ranks must belong to one NVLink domain.
    "VLLM_ENABLE_GEMM_RS": lambda: bool(int(os.getenv("VLLM_ENABLE_GEMM_RS", "0"))),
    # Allow use of FlashInfer FP8 block-scale GEMM for linear layers.
    # This uses TensorRT-LLM kernels and requires SM90+ (Hopper).
    "VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER": lambda: bool(
        int(os.getenv("VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER", "1"))
    ),
    # Force b12x FP4 MoE to use BF16 activations.
    "VLLM_B12X_MOE_FP4_FORCE_A16": lambda: bool(
        int(os.getenv("VLLM_B12X_MOE_FP4_FORCE_A16", "0"))
    ),
    # Shard tokens across the TP ranks for the MoE and the residual stream
    # (sequence-parallel MoE) without data parallelism; needs expert
    # parallelism and an all2all backend that supports sequence-parallel MoE.
    "VLLM_SP_MOE_WITHOUT_DP": lambda: bool(
        int(os.getenv("VLLM_SP_MOE_WITHOUT_DP", "0"))
    ),
    # DeepSeek-V4.1 with tensor-parallel experts: shard the token rows of the
    # layers before the SWA bounded replay across the TP ranks. Their mHC and
    # projections run once per token, attention runs every head on the local
    # rows over KV gathered from all ranks, and the MoE all-gathers its input
    # and reduce-scatters its output.
    "VLLM_DSV41_TOKEN_PARALLEL": lambda: bool(
        int(os.getenv("VLLM_DSV41_TOKEN_PARALLEL", "0"))
    ),
    # The fewest padded tokens of a step that shards those layers' rows,
    # PIECEWISE CUDA graph steps included; smaller steps and FULL graphs run
    # them on every row on every rank. Unset: one past the largest CUDA graph.
    "VLLM_DSV41_TOKEN_PARALLEL_MIN_TOKENS": lambda: maybe_convert_int(
        os.getenv("VLLM_DSV41_TOKEN_PARALLEL_MIN_TOKENS")
    ),
    # SM120: store DeepSeek-V4.1 KV as the V4.1 MXFP8 records (528 B a token)
    # instead of the V4 ones (584 B); `--kv-cache-dtype nvfp4_ds_mla` always
    # does. Prefill and decode engines that share KV must agree.
    "VLLM_DSV41_MXFP8_KV": lambda: bool(int(os.getenv("VLLM_DSV41_MXFP8_KV", "0"))),
    # SM120: shard DeepSeek-V4.1 `Engram.wkv` along the hidden dimension across TP
    # ranks (`MergedColumnParallelLinear`) and all-gather only each rank's value
    # slice plus FP32 gate partial sums instead of replicating the full projection.
    "VLLM_DSV41_ENGRAM_SHARD_WKV": lambda: maybe_convert_bool(
        os.getenv("VLLM_DSV41_ENGRAM_SHARD_WKV", "1")
    ),
    # Opt-in token chunk size for L2-resident TileLang + DeepGEMM mHC prefill
    # passes (`mhc_pre_tilelang` and `_mhc_fused_post_pre_tilelang_impl`).
    # 0 keeps the default policy; a positive integer chunks batches larger than
    # the configured token count.
    # Forbid kernels that run a different activation quantization than the
    # checkpoint or quantization config requests (e.g. Marlin running FP8 W8A8
    # layers as W8A16). Otherwise such fallbacks are allowed with a warning.
    "VLLM_STRICT_QUANT_SCHEME": lambda: bool(
        int(os.getenv("VLLM_STRICT_QUANT_SCHEME", "0"))
    ),
    # Allow use of FlashInfer MxInt4 MoE kernels for fused moe ops.
    "VLLM_USE_FLASHINFER_MOE_INT4": lambda: bool(
        int(os.getenv("VLLM_USE_FLASHINFER_MOE_INT4", "0"))
    ),
    # Split Rubin NVFP4 MoE across locality domains. Requires cuda-bindings >= 13.4,
    # a PyTorch build with torch.cuda.execute_on_streams, and FlashInfer with
    # locality-domain MoE support (see vllm/distributed/localization.py).
    "VLLM_USE_LOCALITY_DOMAINS": lambda: bool(
        int(os.getenv("VLLM_USE_LOCALITY_DOMAINS", "0"))
    ),
    # Give each compute partition an equal share of all SMs, allowing remote SMs.
    "VLLM_MOE_LOCALIZE_BACKFILL": lambda: bool(
        int(os.getenv("VLLM_MOE_LOCALIZE_BACKFILL", "0"))
    ),
    # FlashInfer CuteDSL NVFP4 MoE only: with locality domains, overlap the
    # output memset with FC1 on an auxiliary stream.
    "VLLM_FLASHINFER_CUTEDSL_MOE_LOCALIZE_MEMSET_OVERLAP": lambda: bool(
        int(os.getenv("VLLM_FLASHINFER_CUTEDSL_MOE_LOCALIZE_MEMSET_OVERLAP", "1"))
    ),
    # FlashInfer CuteDSL NVFP4 MoE only: with locality domains, release the
    # full-width weight storage after sharding, disabling the full-width
    # fallback. EPLB uses the registered shards instead of the originals.
    "VLLM_FLASHINFER_CUTEDSL_MOE_LOCALIZE_FREE_FULL_WEIGHTS": lambda: bool(
        int(os.getenv("VLLM_FLASHINFER_CUTEDSL_MOE_LOCALIZE_FREE_FULL_WEIGHTS", "0"))
    ),
    # Control the cache sized used by the xgrammar compiler. The default
    # of 512 MB should be enough for roughly 1000 JSON schemas.
    # It can be changed with this variable if needed for some reason.
    "VLLM_XGRAMMAR_CACHE_MB": lambda: int(os.getenv("VLLM_XGRAMMAR_CACHE_MB", "512")),
    # Maximum time in seconds allowed for regex compilation in structured
    # output backends (xgrammar, outlines). Prevents ReDoS attacks where
    # adversarial patterns cause exponential DFA state-space explosion.
    # Set to 0 to disable the timeout (not recommended in production).
    "VLLM_REGEX_COMPILATION_TIMEOUT_S": lambda: int(
        os.getenv("VLLM_REGEX_COMPILATION_TIMEOUT_S", "5")
    ),
    # Control the threshold for msgspec to use 'zero copy' for
    # serialization/deserialization of tensors. Tensors below
    # this limit will be encoded into the msgpack buffer, and
    # tensors above will instead be sent via a separate message.
    # While the sending side still actually copies the tensor
    # in all cases, on the receiving side, tensors above this
    # limit will actually be zero-copy decoded. The unit is bytes.
    "VLLM_MSGPACK_ZERO_COPY_THRESHOLD": lambda: int(
        os.getenv("VLLM_MSGPACK_ZERO_COPY_THRESHOLD", "256")
    ),
    # If set, allow insecure serialization using pickle.
    # This is useful for environments where it is deemed safe to use the
    # insecure method and it is needed for some reason.
    "VLLM_ALLOW_INSECURE_SERIALIZATION": lambda: bool(
        int(os.getenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "0"))
    ),
    # Temporary: skip adding random suffix to internal request IDs. May be
    # needed for KV connectors that match request IDs across instances.
    "VLLM_DISABLE_REQUEST_ID_RANDOMIZATION": lambda: bool(
        int(os.getenv("VLLM_DISABLE_REQUEST_ID_RANDOMIZATION", "0"))
    ),
    # IP address used for NIXL handshake between remote agents.
    "VLLM_NIXL_SIDE_CHANNEL_HOST": lambda: os.getenv(
        "VLLM_NIXL_SIDE_CHANNEL_HOST", "localhost"
    ),
    # Port used for NIXL handshake between remote agents.
    "VLLM_NIXL_SIDE_CHANNEL_PORT": lambda: int(
        os.getenv("VLLM_NIXL_SIDE_CHANNEL_PORT", "5600")
    ),
    # Address the P2P KV-offload control socket binds to. Defaults to
    # ``localhost`` (loopback only); must be set to the node IP for
    # cross-host P2P so remote peers can reach the socket.
    "VLLM_P2P_SIDE_CHANNEL_HOST": lambda: os.getenv(
        "VLLM_P2P_SIDE_CHANNEL_HOST", "localhost"
    ),
    # Port the P2P KV-offload control socket binds to.
    "VLLM_P2P_SIDE_CHANNEL_PORT": lambda: int(
        os.getenv("VLLM_P2P_SIDE_CHANNEL_PORT", "5710")
    ),
    # Maximum number of concurrent P2P peer sessions. Limits ZMQ socket
    # consumption to prevent denial-of-service via unbounded peer
    # creation from client-supplied kv_transfer_params. Default: 128.
    "VLLM_P2P_MAX_PEERS": lambda: int(os.getenv("VLLM_P2P_MAX_PEERS", "128")),
    # Seconds to wait for a P2P peer handshake to complete (connected
    # but not yet ready). Sessions exceeding this deadline are reaped.
    # Prevents never-responding peers from accumulating indefinitely.
    "VLLM_P2P_HANDSHAKE_TIMEOUT_S": lambda: int(
        os.getenv("VLLM_P2P_HANDSHAKE_TIMEOUT_S", "30")
    ),
    # Seconds a P2P session may remain idle (no pending work, no
    # messages) before it is eligible for eviction. Idle eviction runs
    # only when remaining peer slots are within 8 of VLLM_P2P_MAX_PEERS.
    # Default: 300. Set to 0 to disable.
    "VLLM_P2P_IDLE_TIMEOUT_S": lambda: int(os.getenv("VLLM_P2P_IDLE_TIMEOUT_S", "300")),
    # Seconds a P2P WRITE may stay in progress before the source treats its
    # peer as faulted: no new WRITEs to it, and the session is torn down.
    # The stalled transfer and its pins are held until it stops. Default:
    # 20. Set to 0 to disable.
    "VLLM_P2P_TRANSFER_STALL_TIMEOUT_S": lambda: float(
        os.getenv("VLLM_P2P_TRANSFER_STALL_TIMEOUT_S", "20")
    ),
    # Optional EC control address override; otherwise use get_ip().
    "VLLM_EC_SIDE_CHANNEL_HOST": lambda: os.getenv("VLLM_EC_SIDE_CHANNEL_HOST", ""),
    # EC control base port plus DP index. Zero requests an OS-assigned port.
    "VLLM_EC_SIDE_CHANNEL_PORT": lambda: int(
        os.getenv("VLLM_EC_SIDE_CHANNEL_PORT", "0")
    ),
    # Per-request timeout (seconds) when a prefiller worker registers with
    # the Mooncake bootstrap server.
    "VLLM_MOONCAKE_CONNECTOR_TIMEOUT": lambda: float(
        os.getenv("VLLM_MOONCAKE_CONNECTOR_TIMEOUT", "30.0")
    ),
    # Port used for Mooncake handshake between remote agents.
    "VLLM_MOONCAKE_BOOTSTRAP_PORT": lambda: int(
        os.getenv("VLLM_MOONCAKE_BOOTSTRAP_PORT", "8998")
    ),
    # Log per-batch memory/disk tier breakdown on external GETs.
    "VLLM_MOONCAKE_STORE_TIER_LOG": lambda: (
        os.getenv("VLLM_MOONCAKE_STORE_TIER_LOG", "False").lower() in ("true", "1")
    ),
    # Probe prefix-lookup keys without a read lease and lease only the keys the
    # hit loads. Requires Mooncake >= 0.3.14.
    "VLLM_MOONCAKE_STORE_SELECTIVE_LEASE": lambda: (
        os.getenv("VLLM_MOONCAKE_STORE_SELECTIVE_LEASE", "False").lower()
        in ("true", "1")
    ),
    # Number of parallel KV-load receive threads per worker rank. Lets the
    # per-request control overhead (Python prep + master key lookup) of one
    # request overlap with the RDMA transfer of another, keeping the transfer
    # engine's queue pairs busy. Helps when that overhead is significant or
    # per-request batches are too small to saturate the link on their own.
    "VLLM_MOONCAKE_LOAD_RECV_THREADS": lambda: int(
        os.getenv("VLLM_MOONCAKE_LOAD_RECV_THREADS", "1")
    ),
    # Fraction of the owner's DirectIO staging buffer to fill per GET batch.
    "VLLM_MOONCAKE_DISK_STAGING_USABLE_RATIO": lambda: float(
        os.getenv("VLLM_MOONCAKE_DISK_STAGING_USABLE_RATIO", "0.9")
    ),
    # Maximum entries in the per-rank Mooncake confirmed-saved key LRU cache.
    # Set to <= 0 to disable local deduplication before save_exists RPCs.
    "VLLM_MOONCAKE_SAVED_KEY_CACHE_MAX_ENTRIES": lambda: int(
        os.getenv("VLLM_MOONCAKE_SAVED_KEY_CACHE_MAX_ENTRIES", "262144")
    ),
    # TTL in seconds for entries in the per-rank Mooncake confirmed-saved key
    # cache. Set to <= 0 to disable local deduplication before save_exists RPCs.
    "VLLM_MOONCAKE_SAVED_KEY_CACHE_TTL_S": lambda: float(
        os.getenv("VLLM_MOONCAKE_SAVED_KEY_CACHE_TTL_S", "300.0")
    ),
    # Pin this rank to a specific owner segment ("host:port").
    "MOONCAKE_PREFERRED_SEGMENT": lambda: os.getenv("MOONCAKE_PREFERRED_SEGMENT"),
    # Override the hostname the rank registers as a Mooncake requester.
    "MOONCAKE_REQUESTER_LOCAL_HOSTNAME": lambda: os.getenv(
        "MOONCAKE_REQUESTER_LOCAL_HOSTNAME"
    ),
    # Override the directory for the FlashInfer autotune config cache.
    "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR": lambda: os.getenv(
        "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", None
    ),
    # Comma-separated FlashInfer op names to exclude from autotuning, using
    # the heuristic fallback tactic instead. Unset: skip "fp4_gemm" when the
    # CuTe-DSL NVFP4 linear kernel is selected. Empty: skip nothing.
    "VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS": lambda: (
        None
        if "VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS" not in os.environ
        else [
            v.strip()
            for v in os.environ["VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS"].split(",")
            if v.strip()
        ]
    ),
    # Let `cute.compile` use CuTe DSL's in-memory and file caches
    # (CUTE_DSL_CACHE_DIR, default <VLLM_CACHE_ROOT>/cute_dsl), so a
    # restarted engine skips compiling its CuTe DSL kernels. Tracing still runs.
    "VLLM_CUTE_DSL_COMPILE_CACHE": lambda: bool(
        int(os.getenv("VLLM_CUTE_DSL_COMPILE_CACHE", "0"))
    ),
    # Persist `cute.compile` results as object files under a key computed
    # before tracing (<VLLM_CACHE_ROOT>/cute_dsl_aot), so a restarted engine
    # loads its CuTe DSL kernels without tracing them again.
    "VLLM_CUTE_DSL_AOT_CACHE": lambda: bool(
        int(os.getenv("VLLM_CUTE_DSL_AOT_CACHE", "0"))
    ),
    # Flashinfer fused allreduce backend.
    "VLLM_FLASHINFER_ALLREDUCE_BACKEND": env_with_choices(
        "VLLM_FLASHINFER_ALLREDUCE_BACKEND",
        "auto",
        ["auto", "trtllm", "mnnvl"],
    ),
    # Control the workspace buffer size for the FlashInfer backend.
    "VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE": lambda: int(
        os.getenv("VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE", str(394 * 1024 * 1024))
    ),
    # Transmit MoE all-to-all combine (expert-output) payloads in FP8 instead
    # of BF16, halving NVLink traffic on the combine leg. Only takes effect
    # when the installed FlashInfer MoeAlltoAll kernel supports it.
    "VLLM_FLASHINFER_MOE_A2A_LOW_PRECISION_COMBINE": lambda: bool(
        int(os.getenv("VLLM_FLASHINFER_MOE_A2A_LOW_PRECISION_COMBINE", "0"))
    ),
    # Opt in to FlashInfer's unified P+D hybrid SM120 MegaMoE layer
    # (`MoEEpNosyncLayer` with `sm120_mxfp4_mxfp8_bf16_cake` base +
    # `sm120_mxfp4_mxfp8_bf16_nosync` small-batch fast path, sharing packed
    # FP4 weights with 0 duplicated FP4 VRAM). Default 0 preserves the
    # existing P/D decode-only `flashinfer_moe_ep_nosync` behavior unchanged.
    "VLLM_FLASHINFER_MOE_EP_NOSYNC_UNIFIED": lambda: (
        os.environ.get("VLLM_FLASHINFER_MOE_EP_NOSYNC_UNIFIED", "0").lower()
        in ("true", "1")
    ),
    # Small-batch token threshold per rank for the nosync sublayer in unified
    # hybrid mode (`NosyncOptions.max_tokens_per_rank`, capped at 224; 0 uses
    # `KernelConfig.flashinfer_moe_ep_nosync_max_tokens`).
    "VLLM_FLASHINFER_MOE_EP_NOSYNC_MAX_TOKENS": lambda: max(
        0, int(os.getenv("VLLM_FLASHINFER_MOE_EP_NOSYNC_MAX_TOKENS", "64"))
    ),
    # Row capacity per rank for the `cake` base workspace in unified hybrid
    # mode (e.g. 512 with bf16 return codec or 1536 with int8 return codec).
    "VLLM_FLASHINFER_MOE_EP_NOSYNC_CAKE_MAX_ROWS": lambda: max(
        128, int(os.getenv("VLLM_FLASHINFER_MOE_EP_NOSYNC_CAKE_MAX_ROWS", "512"))
    ),
    # Return-path codec for the `cake` base kernel in unified hybrid mode
    # ("bf16" or "int8").
    "VLLM_FLASHINFER_MOE_EP_NOSYNC_CAKE_RETURN_CODEC": lambda: os.getenv(
        "VLLM_FLASHINFER_MOE_EP_NOSYNC_CAKE_RETURN_CODEC", "bf16"
    )
    .strip()
    .lower(),
    # Optional override for `cake` `transport_table` in unified hybrid mode
    # (empty derives from `flashinfer_moe_ep_nosync_transport`: auto->auto,
    # nic->all_gin, p2p->all_lsa; accepts auto, tuned, all_gin, all_lsa,
    # lsa_where_reachable).
    "VLLM_FLASHINFER_MOE_EP_NOSYNC_CAKE_TRANSPORT_TABLE": lambda: os.getenv(
        "VLLM_FLASHINFER_MOE_EP_NOSYNC_CAKE_TRANSPORT_TABLE", ""
    )
    .strip()
    .lower(),
    # Wire codec for FlashInfer SM120 pure-RDMA MoE AlltoAll dispatch
    # ("auto", "fp8", "nvfp4", or "bf16"). "auto" keeps the experts' input
    # precision: FP8 for FP8 block-128 experts, BF16 otherwise. "fp8" and
    # "nvfp4" quantize BF16 activations on the wire for any experts.
    "VLLM_FLASHINFER_RDMA_DISPATCH_DTYPE": lambda: os.getenv(
        "VLLM_FLASHINFER_RDMA_DISPATCH_DTYPE", "auto"
    ).lower(),
    # "fp8" sends BF16 expert inputs as FP8 with one FP32 scale per 128
    # channels and restores BF16 on receive. "auto" uses native dispatch.
    "VLLM_DEEPEP_V2_DISPATCH_DTYPE": env_with_choices(
        "VLLM_DEEPEP_V2_DISPATCH_DTYPE", "auto", ["auto", "fp8"]
    ),
    # Wire codec for FlashInfer SM120 pure-RDMA MoE AlltoAll combine
    # ("bf16", "fp8", or "nvfp4").
    "VLLM_FLASHINFER_RDMA_COMBINE_DTYPE": lambda: os.getenv(
        "VLLM_FLASHINFER_RDMA_COMBINE_DTYPE", "bf16"
    ).lower(),
    # Launch mode for FlashInfer SM120 pure-RDMA MoE AlltoAll
    # ("auto", "legacy", or "coalesced").
    "VLLM_FLASHINFER_RDMA_COMM_MODE": lambda: os.getenv(
        "VLLM_FLASHINFER_RDMA_COMM_MODE", "auto"
    ).lower(),
    # Optional per-phase launch mode / SM / GIN context overrides for FlashInfer
    # SM120 pure-RDMA MoE AlltoAll (`RdmaMoeAlltoAllConfig`). Passed only when
    # explicitly set. When unset under DBO (`use_ubatching=True`), vLLM
    # automatically caps RDMA SMs to prevent cooperative RDMA grids from
    # serializing paired microbatch compute.
    "VLLM_FLASHINFER_RDMA_DISPATCH_MODE": lambda: (
        os.environ.get("VLLM_FLASHINFER_RDMA_DISPATCH_MODE", "").strip().lower() or None
    ),
    "VLLM_FLASHINFER_RDMA_COMBINE_MODE": lambda: (
        os.environ.get("VLLM_FLASHINFER_RDMA_COMBINE_MODE", "").strip().lower() or None
    ),
    "VLLM_FLASHINFER_RDMA_DISPATCH_NUM_SMS": lambda: (
        int(os.environ["VLLM_FLASHINFER_RDMA_DISPATCH_NUM_SMS"])
        if os.environ.get("VLLM_FLASHINFER_RDMA_DISPATCH_NUM_SMS") not in (None, "")
        else None
    ),
    "VLLM_FLASHINFER_RDMA_COMBINE_NUM_SMS": lambda: (
        int(os.environ["VLLM_FLASHINFER_RDMA_COMBINE_NUM_SMS"])
        if os.environ.get("VLLM_FLASHINFER_RDMA_COMBINE_NUM_SMS") not in (None, "")
        else None
    ),
    "VLLM_FLASHINFER_RDMA_DISPATCH_NUM_CONTEXTS": lambda: (
        int(os.environ["VLLM_FLASHINFER_RDMA_DISPATCH_NUM_CONTEXTS"])
        if os.environ.get("VLLM_FLASHINFER_RDMA_DISPATCH_NUM_CONTEXTS")
        not in (None, "")
        else None
    ),
    "VLLM_FLASHINFER_RDMA_COMBINE_NUM_CONTEXTS": lambda: (
        int(os.environ["VLLM_FLASHINFER_RDMA_COMBINE_NUM_CONTEXTS"])
        if os.environ.get("VLLM_FLASHINFER_RDMA_COMBINE_NUM_CONTEXTS") not in (None, "")
        else None
    ),
    # Reduction scheme for FlashInfer SM120 pure-RDMA MoE AlltoAll combine
    # ("fp32", "bf16_local_partial", "bf16_local_partial_planned", or
    # "nvfp4_local_partial"). "nvfp4_local_partial" requires
    # VLLM_FLASHINFER_RDMA_COMBINE_DTYPE="nvfp4" and computes dynamic per-row
    # scales in registers (skipping external global_scale allocation/kernel).
    "VLLM_FLASHINFER_RDMA_COMBINE_REDUCTION": lambda: os.getenv(
        "VLLM_FLASHINFER_RDMA_COMBINE_REDUCTION", "fp32"
    ).lower(),
    # Optional RoCE/IB Traffic Class for FlashInfer RDMA MoE AlltoAll GIN
    # communicator (isolates MoE RDMA traffic from KV transfer traffic).
    "VLLM_FLASHINFER_RDMA_TRAFFIC_CLASS": lambda: (
        int(os.environ["VLLM_FLASHINFER_RDMA_TRAFFIC_CLASS"])
        if os.environ.get("VLLM_FLASHINFER_RDMA_TRAFFIC_CLASS") not in (None, "")
        else None
    ),
    # Global scale used when FlashInfer RDMA MoE AlltoAll quantizes BF16 to
    # NVFP4 on dispatch or combine.
    "VLLM_FLASHINFER_RDMA_NVFP4_GLOBAL_SCALE": lambda: float(
        os.getenv("VLLM_FLASHINFER_RDMA_NVFP4_GLOBAL_SCALE", "256.0")
    ),
    # Optional per-rank token cap for FlashInfer RDMA MoE AlltoAll buffers and
    # BatchedHumming workspaces (0 = unchunked). Batches exceeding this cap are
    # split in DP/DBO lockstep inside the modular MoE kernel so large prefill
    # batches (e.g. 3072-4096 tokens) fit within GPU memory without OOM.
    "VLLM_FLASHINFER_RDMA_MAX_CHUNK_TOKENS": lambda: int(
        os.getenv("VLLM_FLASHINFER_RDMA_MAX_CHUNK_TOKENS", "0")
    ),
    # Maximum top-k supported by FlashInfer RDMA MoE AlltoAll dispatch/combine
    # kernels (8 or 16; e.g. 16 for Kimi-K3.1-Pro). Also sizes compact RDMA
    # dispatch buffers during graph capture.
    "VLLM_FLASHINFER_RDMA_MAX_TOP_K": lambda: int(
        os.environ.get("VLLM_FLASHINFER_RDMA_MAX_TOP_K", "8").strip() or "8"
    ),
    # Enable the single-batch 2-wave expert-partitioned RDMA decode pipeline
    # (requires FlashInfer `RdmaMoeAlltoAll.combine(..., accumulate=True)`).
    # Splits local experts into two waves [0, E_local/2) and [E_local/2, E_local)
    # with strictly 1.0x weight reads and asymmetric SM budgets.
    "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE": lambda: (
        os.environ.get("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE", "0").lower()
        in ("true", "1")
    ),
    # Maximum per-rank token count for the low-M 1-wave monolithic RDMA bypass
    # inside expert-pipeline mode (0 disables; e.g. 32 or 48 avoids 2-wave
    # split overhead and halves RDMA RTTs at low concurrency).
    "VLLM_FLASHINFER_RDMA_LOW_M_SINGLE_WAVE_MAX_TOKENS": lambda: max(
        0, int(os.getenv("VLLM_FLASHINFER_RDMA_LOW_M_SINGLE_WAVE_MAX_TOKENS", "0"))
    ),
    # Dispatch/combine SM budget for the low-M 1-wave monolithic RDMA handle
    # (default 16; avoids over-allocating SMs/QPs while saturating low-M rank
    # packets and micro-chunk combines).
    "VLLM_FLASHINFER_RDMA_LOW_M_SMS": lambda: max(
        0, int(os.getenv("VLLM_FLASHINFER_RDMA_LOW_M_SMS", "16"))
    ),
    # Hardware Green Context comm SM budget for 2-wave EXPERT_PIPELINE=1
    # (0 disables; e.g. 24 or 32 partitions SM120 into 24/164 or 32/156).
    "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_GREEN_CTX": lambda: int(
        os.environ.get("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_GREEN_CTX", "0")
    ),
    # Split Wave 1 combine into separate C1_send / C1_recv launches
    # (return_recv_hook=True) in 2-wave EXPERT_PIPELINE=1. Default 0 runs
    # monolithic C1 (and monolithic C0 under GreenCtx) after explicit _ev_c0_done
    # synchronization to remove the 108-CTA teardown/relaunch barrier.
    "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_SPLIT_C1": lambda: (
        os.environ.get("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_SPLIT_C1", "0").lower()
        in ("true", "1")
    ),
    # Accumulate Wave 0 + Wave 1 RDMA combines directly into shared_experts
    # output (combine(..., accumulate=True)) in 2-wave EXPERT_PIPELINE=1,
    # eliminating the exposed post-C1 BF16 elementwise add.
    "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ACCUMULATE_SHARED": lambda: (
        os.environ.get(
            "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ACCUMULATE_SHARED", "1"
        ).lower()
        in ("true", "1")
    ),
    # SM budget for unoverlapped RDMA phases (Wave 1 combine tail)
    # in the 2-wave expert-partitioned RDMA decode pipeline.
    "VLLM_FLASHINFER_RDMA_PIPELINE_FULL_SMS": lambda: int(
        os.getenv("VLLM_FLASHINFER_RDMA_PIPELINE_FULL_SMS", "64")
    ),
    # SM budget for overlapped RDMA phases (Wave 0 dispatch with shared_experts,
    # Wave 1 dispatch with Wave 0 MoE, Wave 0 combine with Wave 1 MoE)
    # in the 2-wave expert-partitioned RDMA decode pipeline.
    "VLLM_FLASHINFER_RDMA_PIPELINE_OVERLAP_SMS": lambda: int(
        os.getenv("VLLM_FLASHINFER_RDMA_PIPELINE_OVERLAP_SMS", "24")
    ),
    # Optional runtime SM cap for BatchedHummingGroupedExperts in the 2-wave
    # expert-partitioned RDMA decode pipeline. Unset (None) auto-budgets
    # device_sms - active_comm_sms so overlapped D1/C0 CTAs are never starved;
    # set <= 0 to disable SM capping.
    "VLLM_FLASHINFER_RDMA_PIPELINE_MOE_SMS": lambda: (
        int(os.environ["VLLM_FLASHINFER_RDMA_PIPELINE_MOE_SMS"])
        if os.environ.get("VLLM_FLASHINFER_RDMA_PIPELINE_MOE_SMS") not in (None, "")
        else None
    ),
    # Number of expert waves in VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE=1
    # (default 2; set 3 for EP24 18 = 6+6+6 full-duplex D(w+1) || MoE(w) || C(w-1)).
    "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_WAVES": lambda: max(
        2, int(os.getenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_WAVES", "2"))
    ),
    # Minimum relative per-layer imbalance reduction
    # (old_imb - new_imb) / old_imb required for Async EPLB to migrate a layer.
    "VLLM_EPLB_ASYNC_MIN_LAYER_GAIN": lambda: float(
        os.getenv("VLLM_EPLB_ASYNC_MIN_LAYER_GAIN", "0.0")
    ),
    # Maximum number of MoE layers migrated per Async EPLB cycle (0 = all
    # qualifying layers). When > 0, selects the top-K layers sorted descending
    # by (old_imb - new_imb) with deterministic layer-index tie-breaking.
    "VLLM_EPLB_ASYNC_MAX_LAYERS_PER_CYCLE": lambda: max(
        0, int(os.getenv("VLLM_EPLB_ASYNC_MAX_LAYERS_PER_CYCLE", "0"))
    ),
    # Step pacing interval for Async EPLB commit polling (`_all_ranks_result_ready`).
    # Default 1 polls every step; higher values (e.g. 8 or 16) reduce cross-node
    # Gloo barriers and insert inter-layer quiet windows.
    "VLLM_EPLB_ASYNC_COMMIT_POLL_INTERVAL": lambda: max(
        1, int(os.getenv("VLLM_EPLB_ASYNC_COMMIT_POLL_INTERVAL", "1"))
    ),
    # Enable lossless Hungarian bin matching (node-to-node and within-node
    # GPU-to-GPU) in DefaultEplbPolicy to maximize expert-slot overlap against
    # the previous placement while keeping per-GPU load balance identical.
    "VLLM_EPLB_MIN_MIGRATION_MATCH": lambda: (
        os.environ.get("VLLM_EPLB_MIN_MIGRATION_MATCH", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Cross-GPU Wave-Level Min-Max EPLB + Reverse-LPT wave shaping
    # (Cold-W0 / Hot-W1 / Cool-W2 for uniform 3-wave pipelines). Preserves node
    # locality, wave slot layout, and per-GPU max load while cutting per-wave
    # straggler max/mean and W0/W2 exposed comm load. Strictly opt-in.
    "VLLM_EPLB_WAVE_MINMAX": lambda: (
        os.environ.get("VLLM_EPLB_WAVE_MINMAX", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Step interval for opt-in D28 EPLB + Grouped GEMM + CG padding JSONL
    # diagnostics (0 = disabled with zero sync/hot-path overhead).
    "VLLM_EPLB_GEMM_DIAG_INTERVAL": lambda: max(
        0, int(os.getenv("VLLM_EPLB_GEMM_DIAG_INTERVAL", "0"))
    ),
    # Optional JSONL output path template for D28 EPLB/GEMM diagnostics
    # (default: /tmp/vllm_eplb_gemm_diag_rank{rank}.jsonl).
    "VLLM_EPLB_GEMM_DIAG_PATH": lambda: os.getenv(
        "VLLM_EPLB_GEMM_DIAG_PATH", ""
    ).strip(),
    # Optional dispatch SM override for expert pipeline waves 0..N-1
    # (unset defaults to overlap_sms for N=2, or comm_sms // 2 for N>=3).
    "VLLM_FLASHINFER_RDMA_PIPELINE_DISPATCH_SMS": lambda: (
        int(os.environ["VLLM_FLASHINFER_RDMA_PIPELINE_DISPATCH_SMS"])
        if os.environ.get("VLLM_FLASHINFER_RDMA_PIPELINE_DISPATCH_SMS")
        not in (None, "")
        else None
    ),
    # Optional combine SM override for overlapped expert pipeline waves 0..N-2
    # (unset defaults to overlap_sms for N=2, or comm_sms // 2 for N>=3;
    # final wave C(N-1) always uses VLLM_FLASHINFER_RDMA_PIPELINE_FULL_SMS).
    "VLLM_FLASHINFER_RDMA_PIPELINE_COMBINE_SMS": lambda: (
        int(os.environ["VLLM_FLASHINFER_RDMA_PIPELINE_COMBINE_SMS"])
        if os.environ.get("VLLM_FLASHINFER_RDMA_PIPELINE_COMBINE_SMS") not in (None, "")
        else None
    ),
    # Partition the expert-pipeline comm Green Context into two strictly
    # disjoint hardware Green Contexts (disp_ctx + comb_ctx + compute_ctx,
    # e.g. 16 + 16 + 156 SMs on SM120) when WAVES >= 3 full-duplex is active,
    # preventing SM120 cooperative-launch serialization between D(w+1) and
    # C(w-1) that occurs when both streams share one comm Green Context.
    "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_DISJOINT_COMM_GREEN_CTX": lambda: (
        os.environ.get(
            "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_DISJOINT_COMM_GREEN_CTX", "1"
        ).lower()
        in ("true", "1")
    ),
    # D15-WaveUnchain: break C0 -> C1 -> C2 output-buffer & stream serialization
    # by staging unchained combine outputs into persistent per-wave BF16 buffers
    # (running C(last) on hardware-disjoint compute GreenCtx moe_stream) followed
    # by a 1-kernel vectorized BF16 FP32-accumulated reduction.
    # Values: "0"/"off" (default), "1"/"auto", "c_last"/"last", "all"/"full".
    "VLLM_FLASHINFER_RDMA_UNCHAIN_COMBINE": lambda: (
        os.environ.get("VLLM_FLASHINFER_RDMA_UNCHAIN_COMBINE", "0").strip().lower()
    ),
    # D15-WaveUnchain: unlock 2-wave (or 3-wave) expert pipeline for Draft 3L
    # (DSpark) and non-divisible local expert counts (e.g. E_local=7 -> (4, 3),
    # E_local=6 -> (3, 3), E_local=8 -> (4, 4)).
    # Values: "0"/"off" (default), "1"/"2"/"auto" (2 waves), "3" (3 waves).
    "VLLM_FLASHINFER_RDMA_DRAFT_EXPERT_PIPELINE": lambda: (
        os.environ.get("VLLM_FLASHINFER_RDMA_DRAFT_EXPERT_PIPELINE", "0")
        .strip()
        .lower()
    ),
    # D24 (#16): Allow target MoE layers whose local expert count is not evenly
    # divisible by VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_WAVES (e.g. EP16 E=26
    # with WAVES=3 -> (9, 9, 8) or E=27 with WAVES=2 -> (14, 13)) to stay on
    # the requested target wave count across both RDMA and EPLB LPT packing
    # instead of silently downgrading to 2-wave or monolithic. Default OFF.
    "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ALLOW_UNEVEN": lambda: (
        os.environ.get("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ALLOW_UNEVEN", "0")
        .strip()
        .lower()
        in ("true", "1", "yes", "on")
    ),
    # D27-B (#22): Split shared_experts into Phase 1 (w13: gate_up_proj +
    # silu_and_mul / fused MXFP8 quant) overlapped with Wave 0 dispatch and
    # Phase 2 (w2: down_proj) overlapped with tail-wave C(last) RDMA combine
    # when VLLM_FLASHINFER_RDMA_C_LAST_STREAM=comm is active on a shared comm GreenCtx.
    # Strictly opt-in (default OFF) with 1.0x weight reads and FULL CUDA Graph
    # compatibility.
    "VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS": lambda: (
        os.environ.get("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Run Phase 2 (`shared_experts.forward_down_proj`, w2) on hardware-isolated
    # compute GreenCtx `moe_stream` (strictly FIFO after MoE(N-1)) when
    # `split_shared_overlap` is active and C(last) runs on a comm stream.
    # Default OFF.
    "VLLM_FLASHINFER_RDMA_SPLIT_SHARED_W2_ON_MOE_STREAM": lambda: (
        os.environ.get("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_W2_ON_MOE_STREAM", "0")
        .strip()
        .lower()
        in ("true", "1", "yes", "on")
    ),
    # Opt-in 1-Wave monolithic FlashInfer RDMA split-shared-combine overlap
    # (default OFF): runs shared_experts Phase 1 (`forward_gate_up_act`)
    # overlapped with dispatch, full-SM routed_experts on primary compute
    # stream (no static GreenCtx compute SM cut), and Phase 2
    # (`forward_down_proj`) overlapped with high-priority comm-stream combine.
    # Strictly 0-ULP bit-identical and FULL CUDA Graph compatible.
    "VLLM_FLASHINFER_RDMA_1WAVE_SPLIT_SHARED_COMBINE": lambda: (
        os.environ.get("VLLM_FLASHINFER_RDMA_1WAVE_SPLIT_SHARED_COMBINE", "0")
        .strip()
        .lower()
        in ("true", "1", "yes", "on")
    ),
    # Opt-in 1-Wave monolithic FlashInfer RDMA shared-expert overlap schedule
    # (default "" / "off" = zero baseline drift):
    # - "combine" (or "combine_only"): keeps dispatch uncontended on full
    #   primary SMs and overlaps the entire shared_experts MLP (including
    #   VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT=1 TP-sharded SP MLPs with zero
    #   weight bloat and !71 MXFP8 SP-AG) on the primary compute stream while
    #   SM-capped low_precision_combine runs on a high-priority combine stream.
    # - "split": splits shared_experts (including TP-sharded SP MLPs) into
    #   Phase 1 (sp_all_gather + w13 + act) overlapped with SM-capped dispatch
    #   and Phase 2 (w2 + sp_reduce_scatter) overlapped with SM-capped combine.
    # Strictly 0-ULP bit-identical and FULL CUDA Graph compatible.
    "VLLM_FLASHINFER_RDMA_1WAVE_SHARED_OVERLAP_MODE": lambda: (
        os.environ.get("VLLM_FLASHINFER_RDMA_1WAVE_SHARED_OVERLAP_MODE", "")
        .strip()
        .lower()
    ),
    # Optional dispatch SM budget for 1-Wave split shared-expert overlap
    # (default 0 = FlashInfer default / auto-capped to 48 in "split" mode for
    # SP-sharded shared experts). Setting e.g. 32..56 prevents cooperative
    # dispatch_channels_rank_packet (256 CTAs uncapped) from contending with
    # concurrent shared_experts Phase 1 without cutting routed_experts SMs.
    # Ignored in "combine" mode where dispatch runs uncontended on full SMs.
    "VLLM_FLASHINFER_RDMA_1WAVE_DISPATCH_SMS": lambda: max(
        0,
        int(
            os.getenv("VLLM_FLASHINFER_RDMA_1WAVE_DISPATCH_SMS", "0").strip()
            or "0"
        ),
    ),
    # Optional combine SM budget for 1-Wave split-shared-combine (default 0 =
    # leave FlashInfer default / VLLM_FLASHINFER_RDMA_COMBINE_NUM_SMS intact).
    # Setting e.g. 64..96 caps legacy low_precision_combine CTAs so concurrent
    # shared_experts.forward_down_proj() retains ample SMs without cutting
    # dispatch or routed_experts SMs.
    "VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_SMS": lambda: max(
        0, int(os.getenv("VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_SMS", "0").strip() or "0")
    ),
    # Optional hardware comm-only Green Context for the combine phase of 1-Wave
    # split-shared-combine (default OFF; requires
    # VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_SMS > 0). Pins only the combine stream
    # to the comm GreenCtx while keeping dispatch, routed_experts, and dense
    # GEMMs on full primary SMs (never cuts compute SMs or pollutes global
    # GreenCtx caches).
    "VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_GREEN_CTX": lambda: (
        os.environ.get("VLLM_FLASHINFER_RDMA_1WAVE_COMBINE_GREEN_CTX", "0")
        .strip()
        .lower()
        in ("true", "1", "yes", "on")
    ),
    # D28-B (#23): When > 0 together with VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS=1,
    # runs tail-wave C(last) RDMA combine on primary-context c_last_stream with
    # this SM budget (e.g. 64 or 80) while preserving DISJOINT_COMM_GREEN_CTX=1
    # for earlier waves and overlapping shared_experts.w2 on compute/moe stream.
    # Default 0 (disabled; preserves exact D27-B behavior).
    "VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS": lambda: max(
        0, int(os.getenv("VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS", "0"))
    ),
    # Route Pre-Engram layers' (e.g. L0/L13) tail-wave C(last) RDMA combine
    # onto the hardware-isolated comm GreenCtx stream (`comb_stream`, e.g.
    # 16 SMs) using a matching <=comb_ctx_sms handle so Engram wkv / next layer
    # pre-mHC compute overlaps cleanly with zero SM contention, while leaving
    # all other layers' full-SM (e.g. 108-SM) C(last) untouched.
    "VLLM_FLASHINFER_RDMA_PRE_ENGRAM_C_LAST_COMM_CTX": lambda: (
        os.environ.get("VLLM_FLASHINFER_RDMA_PRE_ENGRAM_C_LAST_COMM_CTX", "0")
        .strip()
        .lower()
        in ("true", "1", "yes", "on")
    ),
    # D15-WaveUnchain: isolate low-M shared_experts (e.g. Track 1B Fp8Gemv
    # grid=360 smem=99.7KB) onto hardware-disjoint moe_stream (ctx=3) so it
    # cannot lock out D0 on disp_stream (ctx=2).
    # Values: "0"/"off" (default), "1"/"auto" (M<=64), "always" (all M).
    "VLLM_FLASHINFER_RDMA_DISPATCH_BEFORE_SHARED": lambda: (
        os.environ.get("VLLM_FLASHINFER_RDMA_DISPATCH_BEFORE_SHARED", "0")
        .strip()
        .lower()
    ),
    # Enable the cross-chunk double-buffer RDMA MoE pipeline for multi-chunk
    # batches (num_chunks >= 2, e.g. prefill with
    # VLLM_FLASHINFER_RDMA_MAX_CHUNK_TOKENS). Overlaps Dispatch(c+1) and
    # Combine(c-1) on a high-priority comm_stream with MoE(c) on compute_stream
    # without static GreenCtx SM partitioning or extra expert weight reads.
    # Falls back with zero overhead when num_chunks == 1.
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE": lambda: (
        os.environ.get("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE", "0").lower()
        in ("true", "1")
    ),
    # Hybrid dual-mode FlashInfer RDMA MoE pipeline (default OFF). When
    # enabled together with VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE=1, keeps
    # single-chunk batches on the expert pipeline. Multi-chunk prefill uses
    # full-expert buffers in eager mode and fixed two-slot CUDA Graph plans.
    "VLLM_FLASHINFER_RDMA_HYBRID_CHUNK_PIPELINE": lambda: (
        os.environ.get("VLLM_FLASHINFER_RDMA_HYBRID_CHUNK_PIPELINE", "0").lower()
        in ("true", "1")
    ),
    # SM budget for Dispatch/Combine on comm_stream in the cross-chunk RDMA MoE
    # pipeline (automatically clamped for expert-tiled legacy kernels to
    # satisfy FlashInfer's ceil(num_experts / num_sms) < 15 constraint;
    # non-expert-tiled rank-packet dispatch and nvfp4_local_partial combine
    # honor smaller budgets directly).
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_COMM_SMS": lambda: int(
        os.getenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_COMM_SMS", "32")
    ),
    # Route FlashInfer RDMA dispatch/combine onto the high-priority DBO
    # comm_stream when VLLM_DBO_GREEN_CTX=0 (both eager and FULL CUDA Graph
    # capture/replay), enabling true concurrent GPU comm/compute overlap
    # without static GreenCtx SM caps on compute.
    "VLLM_FLASHINFER_RDMA_DBO_COMM_STREAM": lambda: (
        os.environ.get("VLLM_FLASHINFER_RDMA_DBO_COMM_STREAM", "1").lower()
        in ("true", "1")
    ),
    # Enable true 3-slot dual-stream full-duplex cross-chunk RDMA MoE
    # pipelining (D(c+1) on disp_stream || C(c-1) on comb_stream || MoE(c) on
    # compute_stream), using 3 RDMA buffer + dispatch_out slots while keeping
    # only 2 ws13/expert_out slots and 1 workspace2.
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FULL_DUPLEX": lambda: (
        os.environ.get("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FULL_DUPLEX", "0").lower()
        in ("true", "1")
    ),
    # SM cap for overlapping MoE chunks in the cross-chunk RDMA MoE pipeline so
    # full-GPU persistent MoE kernels (e.g. Humming) leave headroom for active
    # comm_stream CTAs, avoiding comm starvation and 2-wave tail quantization.
    # Unset/None = auto-reserve (device_sms - active_comm_sms); 0 = uncapped;
    # > 0 = explicit SM count for overlapping chunks.
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MOE_SMS": lambda: (
        None
        if os.getenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MOE_SMS", "").strip() == ""
        else int(os.environ["VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MOE_SMS"])
    ),
    # Defer waiting on the final chunk's RDMA combine C(last) across the MoE ->
    # next-layer SM12x prefill mHC boundary when shared_output is fused in
    # combine(accumulate=True), overlapping mHC rows [0:(N-1)*chunk_cap] with
    # C(last). Set to 0 to disable.
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_GREEN_CTX": lambda: int(
        os.getenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_GREEN_CTX", "0")
    ),
    # Asymmetric chunk-0 scaling for the RDMA chunk pipeline (engine/vllm#30):
    # shrink chunk 0 to reduce unoverlapped D(0) exposure while keeping every
    # chunk <= VLLM_FLASHINFER_RDMA_MAX_CHUNK_TOKENS, 128-row-aligned prefixes,
    # and DP lockstep. Default 0.0 / 0 (disabled).
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FIRST_CHUNK_RATIO": lambda: float(
        os.getenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FIRST_CHUNK_RATIO", "0.0")
    ),
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FIRST_CHUNK_MAX_TOKENS": lambda: int(
        os.getenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FIRST_CHUNK_MAX_TOKENS", "0")
    ),
    "VLLM_DSV41_OVERLAP_QKV_COMBINE": lambda: int(
        os.getenv("VLLM_DSV41_OVERLAP_QKV_COMBINE", "0")
    ),
    # D16 Target 3: Enable SM120 TMA L2 attention-weight prefetch during C(last)
    # overlap (default ON for backward compatibility; set 0 to skip cleanly).
    "VLLM_D16_C_LAST_L2_PREFETCH": lambda: (
        os.environ.get("VLLM_D16_C_LAST_L2_PREFETCH", "1").strip().lower()
        not in ("0", "false", "no", "off")
    ),
    # D16 Target 3: Per-CTA TMA L2Prefetch block size in KiB (default
    # 2048 KiB = 32x64KiB chunks = 2 MiB/CTA, 1 warp: 15.9 us issue, 87.5% DRAM,
    # 0 regressions across C=22..86 us on M=12..288; 4096 KiB = max Track 1B
    # +22..27 us/L; 1024 KiB = shortest 9.6 us issue; 0 = legacy 8192 KiB).
    "VLLM_L2_PREFETCH_BLOCK_KB": lambda: int(
        os.getenv("VLLM_L2_PREFETCH_BLOCK_KB", "2048")
    ),
    # D16 Target 3: Offload Mode-1/2 TMA L2Prefetch onto a CG-safe side stream
    # (reusing the 156-SM compute GreenCtx stream when active and idle, joining
    # before self.attn) so compute_stream adds 0 us issue stall and zero SM
    # contention with comm GreenCtx C(1)/C(2).
    "VLLM_DSV41_L2_PREFETCH_STREAM": lambda: (
        os.environ.get("VLLM_DSV41_L2_PREFETCH_STREAM", "0").lower() in ("true", "1")
    ),
    # Maximum decode token count for SM120 TP8 LayerWeightPrefetch during
    # boundary all-reduces (0 disables; default 288 covers C=1..48 spec decode).
    "VLLM_DSV41_L2_PREFETCH_MAX_ROWS": lambda: max(
        0, int(os.getenv("VLLM_DSV41_L2_PREFETCH_MAX_ROWS", "288"))
    ),
    # Use a non-blocking CUDA event (torch.Event(blocking=False)) for
    # AsyncOutput.copy_event to eliminate host futex wakeup tail jitter across
    # multi-rank DP workers.
    "VLLM_ASYNC_OUTPUT_NONBLOCKING_EVENT": lambda: (
        os.environ.get("VLLM_ASYNC_OUTPUT_NONBLOCKING_EVENT", "0").strip().lower()
        in ("true", "1")
    ),
    # Pre-allocate a ring of pinned D2H staging buffers and reusable CUDA
    # events for AsyncOutput to eliminate per-step CachingHostAllocator /
    # cudaHostAlloc stalls and cudaEventCreate/Destroy driver lock churn.
    "VLLM_ASYNC_OUTPUT_POOLED_D2H": lambda: (
        os.environ.get("VLLM_ASYNC_OUTPUT_POOLED_D2H", "0").strip().lower()
        in ("true", "1")
    ),
    # Enable non-blocking event polling (poll() + wait_briefly()) on
    # UniProcExecutor.AsyncOutputFuture so EngineCoreProc drains incoming
    # ADD/ABORT requests concurrently while waiting for GPU completion and
    # resolves ready outputs via cudaEventQuery without cudaEventSynchronize.
    "VLLM_UNIPROC_ASYNC_OUTPUT_POLL": lambda: (
        os.environ.get("VLLM_UNIPROC_ASYNC_OUTPUT_POLL", "0").strip().lower()
        in ("true", "1")
    ),
    # Microsecond sleep interval between cudaEventQuery polls while awaiting
    # AsyncOutput completion (-1 = disabled for AsyncOutput.get_output() and
    # defaults to 50 us under VLLM_UNIPROC_ASYNC_OUTPUT_POLL=1; 0 = sched_yield
    # spin; >0 = time.sleep(us * 1e-6), yielding the GIL and CPU cores).
    "VLLM_ASYNC_OUTPUT_POLL_SLEEP_US": lambda: int(
        os.environ.get("VLLM_ASYNC_OUTPUT_POLL_SLEEP_US", "-1").strip() or "-1"
    ),
    # Vectorized 2D Q-RoPE + fast IEEE-754 KV MXFP8 footer insert on SM12x
    # (0=stock, 1=enabled [default]: 1-CTA Prefill + 2D vec Decode + fast pad).
    "VLLM_DSV41_FAST_QROPE_FOOTER": lambda: int(
        os.getenv("VLLM_DSV41_FAST_QROPE_FOOTER", "1")
    ),
    # Use evict_first on streaming Prefill Q (M >= 1024) in D16 Q-RoPE footer kernel.
    "VLLM_DSV41_QROPE_PREFILL_EVICT": lambda: (
        os.environ.get("VLLM_DSV41_QROPE_PREFILL_EVICT", "0").lower() in ("true", "1")
    ),
    # D16 Target 1: Pure-BF16 SM120 Target lm_head escape from SM80 cutlass_80
    # (0=stock, 1=pre-transposed NN cuBLASLt, 2=SM120 CuTe-DSL Persistent TMA,
    # 3=auto hybrid). ZERO quantization (100% pure BF16 + FP32 accumulation).
    "VLLM_SM120_BF16_LMHEAD": lambda: int(os.getenv("VLLM_SM120_BF16_LMHEAD", "0")),
    "VLLM_SM120_BF16_LMHEAD_AUTOTUNE": lambda: (
        os.environ.get("VLLM_SM120_BF16_LMHEAD_AUTOTUNE", "0").lower() in ("true", "1")
    ),
    "VLLM_SM120_BF16_LMHEAD_REPLACE_WEIGHT": lambda: (
        os.environ.get("VLLM_SM120_BF16_LMHEAD_REPLACE_WEIGHT", "0").lower()
        in ("true", "1")
    ),
    # SM120 CuTe-DSL Persistent TMA Split-K BF16 ffn.gate router GEMM
    # ("0"=stock, "1"/"cute"=SM120 CuTe-DSL TMA Turnstile Split-K,
    # "atomic"=deadlock-free atomic-FP32 split-K [default on SM120],
    # "cublaslt"=verified cuBLASLt tile=18 sk=12 fallback).
    "VLLM_SM120_GATE_GEMM": lambda: os.getenv("VLLM_SM120_GATE_GEMM", "atomic"),
    # In-kernel split-K output zero-elimination for SM120 atomic-FP32 gate GEMM
    # ("off"/"0"=separate PDL _zero_k [default], "1"/"prologue"=deadlock-free
    # first-arrival CAS prologue-zero inside Sm120Bf16GateKernel, "k0_lean"=
    # single-wave split_idx==0 prologue-zero with safe fallback to prologue).
    "VLLM_SM120_GATE_GEMM_ZERO_ELIM": lambda: os.getenv(
        "VLLM_SM120_GATE_GEMM_ZERO_ELIM", "off"
    ),
    "VLLM_SM120_GATE_GEMM_MIN_M": lambda: int(
        os.getenv("VLLM_SM120_GATE_GEMM_MIN_M", "0")
    ),
    "VLLM_SM120_GATE_GEMM_MAX_DECODE_M": lambda: int(
        os.getenv("VLLM_SM120_GATE_GEMM_MAX_DECODE_M", "384")
    ),
    "VLLM_SM120_GATE_GEMM_MIN_PREFILL_M": lambda: int(
        os.getenv("VLLM_SM120_GATE_GEMM_MIN_PREFILL_M", "3072")
    ),
    "VLLM_SM120_GATE_GEMM_AUTOTUNE": lambda: (
        os.environ.get("VLLM_SM120_GATE_GEMM_AUTOTUNE", "0").lower() in ("true", "1")
    ),
    "VLLM_SM120_GATE_GEMM_AUX": lambda: (
        os.environ.get("VLLM_SM120_GATE_GEMM_AUX", "0").lower() in ("true", "1")
    ),
    "VLLM_SM120_GATE_GEMM_CONFIG": lambda: os.getenv("VLLM_SM120_GATE_GEMM_CONFIG", ""),
    # D15-HeavyOpt Target #10-A: port Prefill C(last) overlap + TMA L2
    # attention weight prefetch (1) and CG-safe split wq_b (2) to Decode.
    "VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE": lambda: int(
        os.getenv("VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE", "0")
    ),
    # D15-HeavyOpt Target #10-C: collapse multi-stream SWA metadata & shared
    # token_to_req_indices into batched 2D Triton kernels.
    "VLLM_SPARSE_SWA_BATCH_METADATA": lambda: (
        os.environ.get("VLLM_SPARSE_SWA_BATCH_METADATA", "0").lower() in ("true", "1")
    ),
    # D17 SM120 MXFP8xMXFP4 Humming tuning overrides ("1"/"all", "decode",
    # "prefill", or "0"/"off").
    "VLLM_HUMMING_SM120_TUNE": lambda: (
        os.environ.get("VLLM_HUMMING_SM120_TUNE", "1").strip().lower()
    ),
    # D18 Target 1: Fuse gated SiLU*Mul + Group-32 UE8M0 MXFP8 quantization
    # directly into Humming SM120 MXMMA W13 epilogue (eliminates BF16 HBM
    # round-trip and standalone _masked_gated_activation_mxfp8 launch).
    # D19_P1_D18_UNIFIED_GATES_V1: accepts 1/true/auto/on/force.
    "VLLM_HUMMING_FUSED_W13_SILU_MXFP8": lambda: (
        os.environ.get("VLLM_HUMMING_FUSED_W13_SILU_MXFP8", "0").strip().lower()
        in ("true", "1", "auto", "on", "force")
    ),
    # Automatically bypass non-Stream-K fused W13 on EP>1 multi-wave
    # skew (288 < valid_shape_m < 4096) while keeping pure TP8 (ep_size==1),
    # single-wave (<=288), and Prefill (>=4096) fused.
    "VLLM_HUMMING_FUSED_W13_AUTO_GATE": lambda: (
        True
        if os.environ.get("VLLM_HUMMING_FUSED_W13_SILU_MXFP8", "0").strip().lower()
        == "auto"
        else (
            False
            if os.environ.get("VLLM_HUMMING_FUSED_W13_SILU_MXFP8", "0").strip().lower()
            == "force"
            else (
                os.environ.get("VLLM_HUMMING_FUSED_W13_AUTO_GATE", "1").strip().lower()
                in ("true", "1", "yes", "on")
            )
        )
    ),
    # Inclusive single-wave valid_shape_m ceiling for
    # VLLM_HUMMING_FUSED_W13_SILU_MXFP8=auto on EP>1 (default 288; lowering
    # e.g. to 192 routes mid-M multi-wave EP decode back to Stream-K).
    "VLLM_HUMMING_FUSED_W13_SILU_MXFP8_MAX_M": lambda: int(
        os.environ.get("VLLM_HUMMING_FUSED_W13_SILU_MXFP8_MAX_M", "288") or "288"
    ),
    # Round W13 FP32 accumulators to BF16 before fused SiLU*Mul (1=bit-exact
    # parity with unfused W13->BF16->SiLU+MXFP8; 0=direct FP32 higher precision).
    "VLLM_HUMMING_FUSED_W13_ROUND_BF16": lambda: (
        os.environ.get("VLLM_HUMMING_FUSED_W13_ROUND_BF16", "1").lower()
        in ("true", "1")
    ),
    # D19-TP8 P1: Shard SM120 fused decode sparse indexer across TP ranks
    # (with single packed PCIe IPC all-gather for L20 candidate_write=True).
    "VLLM_SM120_SPARSE_INDEXER_TP_SPLIT": lambda: (
        os.environ.get("VLLM_SM120_SPARSE_INDEXER_TP_SPLIT", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # D19-TP8 P2: SM120 INDEXED MXFP8xMXFP4 Humming tuning refinement
    # (TMA-B, evict_weights_first, Stream-K off above 2*SM tiles, tuned stages).
    "VLLM_HUMMING_INDEXED_SM120_TUNE": lambda: (
        os.environ.get("VLLM_HUMMING_INDEXED_SM120_TUNE", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # D19-TP8 P3a: Keep mHC inplace_residual and fused FFN MXFP8 active after
    # boundary_all_reduce on TP8 (reduce_attn_in_boundary + defers_finalize).
    "VLLM_DSV41_TP_MHC_FFN_MXFP8": lambda: (
        os.environ.get("VLLM_DSV41_TP_MHC_FFN_MXFP8", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Extend VLLM_DSV41_TP_MHC_FFN_MXFP8 inplace_residual and fused FFN MXFP8
    # quantization (CollapseNormStatsFinish QUANT_HUMMING_COMPACT) to M > 1024
    # SM12x prefill boundaries after all_reduce (eliminates standalone
    # quantize_mxfp8_rows + shared_experts quant on L20..39 prefill). Default OFF.
    "VLLM_DSV41_TP_PREFILL_MHC_FFN_MXFP8": lambda: (
        os.environ.get("VLLM_DSV41_TP_PREFILL_MHC_FFN_MXFP8", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # D19-TP8 P3b: Extend fused SiluAndMul+MXFP8 swizzled kernel and b12x
    # prequantized linear to padded-K shared_experts.down_proj (K=288->384).
    "VLLM_SHARED_EXPERTS_SILU_MXFP8_PAD_K": lambda: (
        os.environ.get("VLLM_SHARED_EXPERTS_SILU_MXFP8_PAD_K", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # D19-TP8 P4: 1-launch Triton boundary cache load + PCIe IPC tp_all_gather
    # + torch.empty allocation when all rows are overwritten.
    "VLLM_DSV41_BOUNDARY_LOAD_FUSED": lambda: (
        os.environ.get("VLLM_DSV41_BOUNDARY_LOAD_FUSED", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # D19-TP8 P6: Raise TP8 PCIe IPC all-gather shard cap from 4 MiB to 8 MiB
    # so all_gather_w16160 covers M=129..256 without NCCL fallback.
    "VLLM_PCIE_IPC_ALL_GATHER_8MB": lambda: (
        os.environ.get("VLLM_PCIE_IPC_ALL_GATHER_8MB", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # D19-TP8 P7: Reserved toggle for single-group wo_a -> wo_b MXFP8 handoff.
    # D19-TP8 P8: Fuse SM120 markov_w2 GEMM+sample with row_mapping support in
    # FusedMarkovChainSampler and pre-allocate sharded owner index tables.
    "VLLM_DSPARK_SHARDED_FUSED_MARKOV": lambda: (
        os.environ.get("VLLM_DSPARK_SHARDED_FUSED_MARKOV", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # D20-1a: Enable Humming EpilogueFusedSiluMxfp8 on INDEXED MoE (including
    # zero-copy IPC preloaded weights via paired WeightCacheKey + attrs).
    "VLLM_HUMMING_INDEXED_FUSED_W13_SILU_MXFP8": lambda: (
        os.environ.get("VLLM_HUMMING_INDEXED_FUSED_W13_SILU_MXFP8", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # D20-1b: Enable SM120 INDEXED multi-CTA/SM tuning for W13 (replaces
    # 1-CTA block_k=512 smem=80KB with 0-spill 2-CTA block_k=128 6-stage).
    "VLLM_HUMMING_INDEXED_W13_2CTA": lambda: (
        os.environ.get("VLLM_HUMMING_INDEXED_W13_2CTA", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Optional minimum valid_shape_m (inclusive) for W13 2-CTA/SM on SM120
    # INDEXED MoE. When unset, defaults to 768 (prefill M>=128 at topk=6) if
    # VLLM_HUMMING_INDEXED_LOW_M_OPT=1, else 0 (all-M backward compatible).
    "VLLM_HUMMING_INDEXED_W13_2CTA_MIN_M": lambda: maybe_convert_int(
        os.environ.get("VLLM_HUMMING_INDEXED_W13_2CTA_MIN_M")
    ),
    # D20-1b companion toggle for W2 2-CTA/SM ("auto" follows W13_2CTA,
    # or explicit "0"/"1" for isolated W13 vs W2 A/B).
    "VLLM_HUMMING_INDEXED_W2_2CTA": lambda: (
        os.environ.get("VLLM_HUMMING_INDEXED_W2_2CTA", "auto").strip().lower()
    ),
    # Opt-in SM120 INDEXED low-M (valid_shape_m <= MAX_M) SM saturation
    # (bn=64 + Stream-K on low-M W13, bn=64/128 on low-M W2) + prefill-only
    # W13 2-CTA/SM gating (num_ctas_per_sm=1 on decode, 2-CTA on prefill).
    "VLLM_HUMMING_INDEXED_LOW_M_OPT": lambda: (
        os.environ.get("VLLM_HUMMING_INDEXED_LOW_M_OPT", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Inclusive valid_shape_m ceiling for VLLM_HUMMING_INDEXED_LOW_M_OPT
    # (default 48 covers C=1..8 low-M decode).
    "VLLM_HUMMING_INDEXED_LOW_M_MAX_M": lambda: int(
        os.environ.get("VLLM_HUMMING_INDEXED_LOW_M_MAX_M", "48") or "48"
    ),
    # Optional D20-1b tuning profile selector (e.g. "bk128_c2_s6", "bk128_c3_s4",
    # "bk128_c4_s3", "bk256_kw1_c2_s3", or "w13=...,w2=...").
    "VLLM_HUMMING_INDEXED_PROFILE": lambda: os.environ.get(
        "VLLM_HUMMING_INDEXED_PROFILE", ""
    ).strip(),
    # D20-1b: Store Humming SM120 MXFP8xMXFP4 W2 weights at exact
    # pad_k=32 (K=288 -> 9 K-slabs instead of 10 at K=320) using 4D TMA-B OOB
    # zero-fill on the final K-tile (~-10% W2 weight DRAM reads).
    "VLLM_HUMMING_W2_EXACT_PAD_K": lambda: (
        os.environ.get("VLLM_HUMMING_W2_EXACT_PAD_K", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # D20-5b P4: Split _load_boundary_cache_kernel across hc_mult
    # (and optional K chunks when set to >=2) with 128-bit vectorized int32
    # loads/stores. Default 0 (opt-in); set 1 (or >=2 for K-chunks) to enable.
    "VLLM_DSV41_BOUNDARY_LOAD_SPLIT": lambda: (
        0
        if os.environ.get("VLLM_DSV41_BOUNDARY_LOAD_SPLIT", "0").strip().lower()
        in ("", "0", "false", "no", "off")
        else max(
            1,
            int(os.environ.get("VLLM_DSV41_BOUNDARY_LOAD_SPLIT", "0").strip())
            if os.environ.get("VLLM_DSV41_BOUNDARY_LOAD_SPLIT", "0").strip().isdigit()
            else 1,
        )
    ),
    # D20-2: Replace NCCL SendRecv in batch-sharded sampling with
    # direct SM PCIe-IPC P2P vocab all-to-all + fused transpose.
    "VLLM_VOCAB_ALL_TO_ALL_PCIE_IPC": lambda: (
        os.environ.get("VLLM_VOCAB_ALL_TO_ALL_PCIE_IPC", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    "VLLM_VOCAB_ALL_TO_ALL_SLOT_MB": lambda: maybe_convert_int(
        os.environ.get("VLLM_VOCAB_ALL_TO_ALL_SLOT_MB")
    ),
    # D20-4: SM120 mhcCoefficientsMma (0|1|s64|s32|s128|mt_only|p2|p2_s32|p2_s64|
    # p2_prepack|p2_prepack_s32|p2_prepack_s64|p2_prepack_s256|p2_prepack_auto|
    # p2_prepack_bf16|p2_prepack_bf16_s32|p2_prepack_bf16_s64|p2_prepack_bf16_s256|
    # p2_prepack_bf16_auto).
    "VLLM_DSV41_MHC_COEFF_MMA": lambda: os.environ.get(
        "VLLM_DSV41_MHC_COEFF_MMA", "0"
    ).strip(),
    "VLLM_DSV41_MHC_COEFF_MAX_M_TILES": lambda: int(
        os.environ.get("VLLM_DSV41_MHC_COEFF_MAX_M_TILES", "-1")
    ),
    # Enable Programmatic Dependent Launch (`use_pdl=(stream is None)`) on
    # SM120 `CoefficientsMmaP2` to overlap static `fn` weight loads with the
    # preceding `PostCollapse` kernel on the main stream.
    "VLLM_DSV41_MHC_COEFF_PDL": lambda: (
        os.environ.get("VLLM_DSV41_MHC_COEFF_PDL", "0").strip().lower()
        in ("true", "1")
    ),
    # SM120 Humming GROUPED_MASKED Track 1A + 1P/5P Prefill tuning
    # refinement (raises prefill_cut to 128*E+1, fixes E<=18 sawtooth 48->64,
    # extends 4->6 stage warp-spec upgrade to E<=128). Default ON on SM120.
    "VLLM_HUMMING_MASKED_TUNE": lambda: (
        os.environ.get("VLLM_HUMMING_MASKED_TUNE", "1").strip().lower()
        not in ("0", "false", "no", "off")
    ),
    # D22: SM120 large-E (E>=32) GROUPED_MASKED Prefill 48x256x128 2-CTA/SM
    # (ws=False, stg=2, use_tma_c=False): eliminates 3rd-tile quantization cliff
    # at ~162-169 tok/expert and W2 per-expert dynamic TMA-C tensormap stalls
    # with 0/0 local spills and zero EP24 Decode (E<=18) impact.
    "VLLM_HUMMING_MASKED_PREFILL_2CTA": lambda: (
        os.environ.get("VLLM_HUMMING_MASKED_PREFILL_2CTA", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Opt-in SM120 Humming GROUPED_MASKED low-M (valid_shape_m <= MAX_M, E <= 64)
    # narrow-BN 2-CTA/SM override: ""/"0" off (default), "1"/"bn64" uses
    # (16, 64, 128) c=2 stg=6 on deep-K W13 (288 CTAs) and (16, 128, 128) c=2
    # stg=4 use_tma_c=False on W2 (160 CTAs, PDL-safe); "bn128" uses
    # (16, 128, 128) c=2 stg=4 on both W13 and W2; "bn64_all" uses
    # (16, 64, 128) c=2 stg=6 on both W13 and W2 (360 CTAs at 4.5 active experts).
    "VLLM_HUMMING_MASKED_LOW_M_OPT": lambda: (
        os.environ.get("VLLM_HUMMING_MASKED_LOW_M_OPT", "").strip().lower()
    ),
    # Upper valid_shape_m ceiling (inclusive) for VLLM_HUMMING_MASKED_LOW_M_OPT.
    # Default 48 captures DP8 Low-C (C=1..8, M<=8 -> valid_shape_m<=48) while
    # keeping C=32..128 (valid_shape_m>=49) strictly on stock High-C Humming.
    "VLLM_HUMMING_MASKED_LOW_M_MAX_M": lambda: int(
        os.environ.get("VLLM_HUMMING_MASKED_LOW_M_MAX_M", "48") or "48"
    ),
    # Opt-in TMA-C-safe Programmatic Dependent Launch (`use_pdl=True`) on
    # monolithic SM120 BatchedHummingGroupedExperts / HummingGroupedExperts W2
    # (and W2 input processing), strictly guarded to `use_tma_c=False` intervals
    # and `expert_slice is None` to avoid the Humming tensor_map_buffer race and
    # fused-W13 Scheduler expert_layout race.
    "VLLM_HUMMING_MASKED_PDL": lambda: (
        os.environ.get("VLLM_HUMMING_MASKED_PDL", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Opt-in row cap for D28 compact GROUPED_CONTIGUOUS Humming MoE workspaces
    # (0 = disabled, allocate full worst-case compact_max_rows). A positive cap
    # (e.g. 65536..131072 on 4P EP32 C=1024) caps persistent WorkspaceManager
    # Humming compact buffers with safe dynamic fallback if a skewed batch
    # exceeds the cap.
    "VLLM_HUMMING_COMPACT_ROW_CAP": lambda: int(
        os.environ.get("VLLM_HUMMING_COMPACT_ROW_CAP", "0") or "0"
    ),
    # Opt-in zero-sync GPU device guard for VLLM_HUMMING_COMPACT_ROW_CAP:
    # replaces the eager host `expert_offsets[-1].item()` D2H sync with a
    # 1-thread Triton device-side assert on the current stream (trapping before
    # OOB expert writes on overflow instead of dynamically reallocating).
    "VLLM_HUMMING_COMPACT_ROW_CAP_DEVICE_GUARD": lambda: (
        os.environ.get("VLLM_HUMMING_COMPACT_ROW_CAP_DEVICE_GUARD", "0")
        .strip()
        .lower()
        in ("true", "1", "yes", "on")
    ),
    # SM120 mHC PostCollapseV2Prefetch (REG:78, 2 CTA/SM, M<=256 or
    # M>=1024), zero-SMEM StatsFinishV2(row_group=4), Prefill in-place residual,
    # and Prefill chunk threshold=1536 / chunk_rows=1024. Default ON on SM120.
    "VLLM_DSV41_MHC_POST_V2_PREFETCH": lambda: (
        os.environ.get("VLLM_DSV41_MHC_POST_V2_PREFETCH", "1").strip().lower()
        not in ("0", "false", "no", "off")
    ),
    # D22: PDL-chained FastTopk (1-CTA/row, 4-warp CuTe DSL) + FastAlign (1-CTA
    # SMEM-atomic block alignment) for Pure-TP8 SM120 decode up to 256 rows.
    "VLLM_DSV41_TP_FAST_ROUTING": lambda: (
        os.environ.get("VLLM_DSV41_TP_FAST_ROUTING", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Single-CTA fused FusedTopkAlign CuTe DSL kernel for Pure-TP8 SM120 decode
    # (rows 32..VLLM_DSV41_TP_FAST_ROUTING_FUSED_MAX_ROWS): eliminates the
    # 2-kernel FastTopk -> FastAlign chain and global topk_ids round-trip with
    # 0-ULP bitwise parity. Default OFF.
    "VLLM_DSV41_TP_FAST_ROUTING_FUSED": lambda: (
        os.environ.get("VLLM_DSV41_TP_FAST_ROUTING_FUSED", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Inclusive row ceiling for single-CTA FusedTopkAlign (default 32: 1 row/warp
    # sweet spot avoiding the 1-SM SFU serialization cliff at M=64..128).
    "VLLM_DSV41_TP_FAST_ROUTING_FUSED_MAX_ROWS": lambda: max(
        0,
        int(
            os.environ.get("VLLM_DSV41_TP_FAST_ROUTING_FUSED_MAX_ROWS", "32").strip()
            or "32"
        ),
    ),
    # SM120 mHC PostCollapseV2Prefetch full-M Decode dispatch
    # (closes 256 < M < 1024 V1 fallback on 156-SM GreenCtx, adds register-mean
    # write_aux=True for M <= 64 or M >= 160) and in-place residual in
    # Prefill mhc_engram_fused_post_pre. Default ON on SM120.
    "VLLM_DSV41_MHC_POST_V2_PREFETCH_FULL_M": lambda: (
        os.environ.get("VLLM_DSV41_MHC_POST_V2_PREFETCH_FULL_M", "1").strip().lower()
        not in ("0", "false", "no", "off")
    ),
    # D24 (#16): SM120 CuTe DSL PostOnlyV2Prefetch fast path for standalone
    # mhc_post sites (Engram layers, Target final _collapse, Boundary Encoder
    # L19->L20, DSpark final layer, and mhc_shifted_post_pre stream fallback)
    # instead of TileLang mhc_post_tilelang, with fused stream-mean aux output.
    # Default OFF.
    "VLLM_DSV41_MHC_POST_CUTE": lambda: (
        os.environ.get("VLLM_DSV41_MHC_POST_CUTE", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # SM120 CuTe DSL single-kernel fusion of final-layer
    # mhc_post + hc_collapse + RMSNorm (PostCollapseV2Prefetch with
    # write_residual=False) for Target (PP last rank, no _mtp_hidden_buffer)
    # and DSpark (use_confidence_head=False), skipping dead [T, 4, H] DRAM
    # round-trip. Default ON on SM120.
    "VLLM_DSV41_FUSED_FINAL_MHC_NORM": lambda: (
        os.environ.get("VLLM_DSV41_FUSED_FINAL_MHC_NORM", "1").strip().lower()
        not in ("0", "false", "no", "off")
    ),
    # SM120 CuTe DSL fusion of RDMA wave-combine / split-shared-experts
    # `_add_wave_combine_outputs` directly into downstream mHC post-mix kernels
    # (`PostCollapseV2Prefetch`, `PostOnlyV2Prefetch`, `PostPrenormFusedMma`),
    # eliminating the standalone Triton add kernel launch and [M, hidden] BF16
    # write-then-re-read round-trip (0-ULP bit-exact). Default OFF.
    "VLLM_DSV41_FUSE_WAVE_COMBINE_MHC": lambda: (
        os.environ.get("VLLM_DSV41_FUSE_WAVE_COMBINE_MHC", "0").strip().lower()
        in ("1", "true", "yes", "on")
    ),
    # Extend VLLM_DSV41_FUSE_WAVE_COMBINE_MHC=1 to AG/RS async MoE pipeline
    # (`agrs_async_pipeline.py`), fusing `output.add_(shared_out)` (including
    # 2-chunk prefill split-overlap `ready_rows > 0` head & tail) directly into
    # downstream SM120 CuTe DSL mHC post-mix kernels (0-ULP bit-exact).
    # Default OFF.
    "VLLM_DSV41_FUSE_AGRS_SHARED_MHC": lambda: (
        os.environ.get("VLLM_DSV41_FUSE_AGRS_SHARED_MHC", "0").strip().lower()
        in ("1", "true", "yes", "on")
    ),
    # SM120 Pure-TP8 fused Lamport 4+4 AllReduce[_MoE] + mHC PostCollapse +
    # RMSNorm (FlashInfer FI!26, M <= 8 / <= 80 KiB at H=5120). Opt-in.
    "VLLM_DSV41_FUSED_AR_POST_COLLAPSE": lambda: (
        os.environ.get("VLLM_DSV41_FUSED_AR_POST_COLLAPSE", "0").strip().lower()
        in ("1", "true", "yes", "on")
    ),
    # D26-A: SM120 Prefill mHC prenorm & post-collapse optimization.
    # Modes: 0|off (default, untouched), 1|fused|fused_bf16 (silicon-verified
    # champion: 2-kernel fused PostPrenormFusedMma(bf16_1x, seq, allcs, mt=16)
    # + CollapseNormStatsFinish with zero-alloc ctypes dispatch; eliminates the
    # 41.94 MB residual_out L2 re-read, TF32 prenorm GEMM, and StatsFinishV2),
    # fused_hilo (explicit dual-BF16 hi+lo precision opt-in), tail_p2 (non-fused
    # conservative mode: PDL p2_prepack for chunk_rows<=768 tails only).
    "VLLM_DSV41_PREFILL_MHC_PRENORM": lambda: os.environ.get(
        "VLLM_DSV41_PREFILL_MHC_PRENORM", "0"
    ).strip(),
    # Optional row-tile override for D26-A SM120 Prefill mHC kernels (-1 = auto).
    "VLLM_DSV41_PREFILL_MHC_M_TILES": lambda: int(
        os.environ.get("VLLM_DSV41_PREFILL_MHC_M_TILES", "-1")
    ),
    # Opt-in SM120 Prefill mHC fused kernel micro-optimizations (default OFF):
    # 4-byte packed store_u32 for MXFP8 scales, min_blocks_per_mp=4 for
    # CollapseNormStatsFinish (with register-light chunk unpack), and delayed
    # PDL launch_dependents on the final group iteration of PostPrenormFusedMma.
    "VLLM_DSV41_PREFILL_MHC_COLLAPSE_OPT": lambda: (
        os.environ.get("VLLM_DSV41_PREFILL_MHC_COLLAPSE_OPT", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Balanced 128-aligned multi-chunk sizing up to FUSED_MAX_ROWS (1536) for
    # SM120 fused prefill mHC (`PostPrenormFusedMma` + `CollapseNormStatsFinish`
    # only, where `residual_out` is never re-read from L2). Cuts M=3072 from
    # 3x1024 (6 kernels) to 2x1536 (4 kernels) and M=4096 from 4x1024 to 3
    # chunks (0-ULP bit-exact). Default OFF.
    "VLLM_DSV41_PREFILL_MHC_BALANCED_CHUNK": lambda: (
        os.environ.get("VLLM_DSV41_PREFILL_MHC_BALANCED_CHUNK", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Maximum rows per SM120 fused prefill mHC launch (`PostPrenormFusedMma` +
    # `CollapseNormStatsFinish` only, where `residual_out` is never re-read
    # from L2). Default 1536; raising to 2048 (20.97 MB collapsed scratch in
    # SM120's 128 MiB L2) runs Track A M=2048 boundaries as 1x2048 (2 kernels)
    # instead of 2x1024 (4 kernels), cutting launches & fn weight reads by 50%
    # (0-ULP bit-exact). Valid range: 1024..2048 in 128-row steps.
    "VLLM_DSV41_PREFILL_MHC_FUSED_MAX_ROWS": lambda: (
        (
            lambda raw: (
                1536
                if not raw
                else (
                    lambda val: (
                        val
                        if (1024 <= val <= 2048 and val % 128 == 0)
                        else (_ for _ in ()).throw(
                            ValueError(
                                "VLLM_DSV41_PREFILL_MHC_FUSED_MAX_ROWS must be a "
                                f"multiple of 128 in [1024, 2048], got {raw!r}"
                            )
                        )
                    )
                )(int(raw))
            )
        )(os.environ.get("VLLM_DSV41_PREFILL_MHC_FUSED_MAX_ROWS", "").strip())
    ),
    # Direct in-place scatter into DecoderReplayLayers._break_outputs with
    # previous-row zeroing instead of per-step full-batch new_zeros + DtoD
    # copy_ bursts inside PIECEWISE graph breaks (0-ULP bit-exact). Default OFF.
    "VLLM_DSV41_REPLAY_DIRECT_SCATTER": lambda: (
        os.environ.get("VLLM_DSV41_REPLAY_DIRECT_SCATTER", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Trim unified DFlash/DSpark prefill context-KV preparation to each
    # request's trailing sliding-window rows (skipping non-tail rows outside the
    # draft SWA window and redundant self.hidden_states copies) when all draft
    # KV groups are non-prefix-cacheable sliding windows. Default OFF.
    "VLLM_DSPARK_UNIFIED_SWA_TAIL_TRIM": lambda: (
        os.environ.get("VLLM_DSPARK_UNIFIED_SWA_TAIL_TRIM", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # D26-B: SM120 Prefill post-GEMM quantization & activation fusion
    # optimizations (L2-hot 2-stripe shared_experts, unified M16 zero-pad,
    # single-launch q_kv_norm_quant, contiguous BLOCK_M=8 standalone cuBLASLt
    # quantizer, and single-pass IEEE-754 inv-RoPE grouped quantizer).
    # Default OFF.
    "VLLM_PREFILL_POST_GEMM_QUANT": lambda: (
        os.environ.get("VLLM_PREFILL_POST_GEMM_QUANT", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # D27-A (#21): Node-Locality-Aware EPLB for multi-node EP decode (2n EP16 /
    # 3n EP24). Places Top-K hot logical experts on every node and prefers
    # intra-node physical replicas via static in-place-updated GPU tables
    # (FULL CUDA Graph safe). Strict opt-in, default OFF.
    "VLLM_EPLB_NODE_LOCALITY": lambda: (
        os.environ.get("VLLM_EPLB_NODE_LOCALITY", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # D27-A (#21): Optional explicit Top-K hot expert quota guaranteed >= 1
    # physical replica per node (0 = auto from redundancy budget).
    "VLLM_EPLB_NODE_LOCALITY_HOT_EXPERTS": lambda: max(
        0, int(os.environ.get("VLLM_EPLB_NODE_LOCALITY_HOT_EXPERTS", "0"))
    ),
    # D27-A (#21): Percentage (0..100) of local-expert tokens allowed to spill
    # over to global replica selection to guard against single-node overload.
    "VLLM_EPLB_NODE_LOCALITY_SPILLOVER_PCT": lambda: max(
        0, min(100, int(os.environ.get("VLLM_EPLB_NODE_LOCALITY_SPILLOVER_PCT", "0")))
    ),
    # EPLB replica routing strategy across redundant physical experts:
    # - "legacy": original token_idx * Knuth % replicas mapping (default).
    # - "rank_hash": mixes token_idx, ep_rank, and logical_id with Lemire
    #   fast-range ((h * replicas) >> 32); zero extra state, CUDA Graph safe.
    # - "atomic_rr": persistent per-layer [num_logical] int32 rolling cursor
    #   with rank-staggered init and atomic_add only where valid & replicas > 1.
    "VLLM_EPLB_REPLICA_ROUTING": env_with_choices(
        "VLLM_EPLB_REPLICA_ROUTING",
        "legacy",
        ["legacy", "rank_hash", "atomic_rr"],
        case_sensitive=False,
    ),
    # D27: Pure-TP8 DSpark vocab-sharded verification + 2-launch split-row
    # top-p and vocab-sharded DraftLogitsCache / Markov drafting. Eliminates
    # cross-socket SYS PCIe all_to_all_vocab_shards transfers. Default OFF.
    "VLLM_DSPARK_VOCAB_SHARDED_VERIFY": lambda: (
        os.environ.get("VLLM_DSPARK_VOCAB_SHARDED_VERIFY", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    "VLLM_BF16_SAMPLER": lambda: (
        os.environ.get("VLLM_BF16_SAMPLER", "0").strip().lower()
        in ("1", "true", "yes", "on")
    ),
    "VLLM_FAST_DP_SYNC_IFNAME": lambda: os.environ.get(
        "VLLM_FAST_DP_SYNC_IFNAME", ""
    ).strip(),
    "VLLM_FAST_DP_SYNC": lambda: (
        os.environ.get("VLLM_FAST_DP_SYNC", "0").strip().lower()
        in ("1", "true", "yes", "on")
    ),
    "VLLM_FAST_DP_SYNC_FORCE_VIRTUAL_NODES": lambda: int(
        os.environ.get("VLLM_FAST_DP_SYNC_FORCE_VIRTUAL_NODES", "0") or 0
    ),
    "VLLM_DSPARK_FUSED_MARKOV": lambda: (
        os.environ.get("VLLM_DSPARK_FUSED_MARKOV", "1").strip().lower()
        not in ("0", "false", "no", "off")
    ),
    # Opt-in post-load quantization for DSpark markov_w2 [VOCAB, RANK]:
    # "" / "bf16" (default) or "fp8" (per-row symmetric E4M3 + FP32 scale).
    "VLLM_DSPARK_MARKOV_W2_QUANT": lambda: os.environ.get(
        "VLLM_DSPARK_MARKOV_W2_QUANT", ""
    ),
    # Opt-in CUDA L2 persisting cache access-policy window for DSpark
    # markov_w2 during the sequential Markov sampling loop (SM80+/SM120).
    "VLLM_DSPARK_MARKOV_L2_PERSIST": lambda: (
        os.environ.get("VLLM_DSPARK_MARKOV_L2_PERSIST", "0").strip().lower()
        in ("1", "true", "yes", "on")
    ),
    # Opt-in low-C (1 <= M <= 8) register-optimal sub-tiled DSpark Markov
    # kernel (BLOCK_V=256/SUB_V=32, BLOCK_P halved, L2 eviction hints).
    "VLLM_DSPARK_MARKOV_LOWM_OPT": lambda: (
        os.environ.get("VLLM_DSPARK_MARKOV_LOWM_OPT", "0").strip().lower()
        in ("1", "true", "yes", "on")
    ),
    "VLLM_DSV4_FUSED_TOPK_EPLB_SPLIT": lambda: (
        os.environ.get("VLLM_DSV4_FUSED_TOPK_EPLB_SPLIT", "0").strip().lower()
        in ("1", "true", "yes", "on")
    ),
    "VLLM_SPARSE_INDEXER_GROUPED_CANDIDATE_DECODE": lambda: (
        os.environ.get("VLLM_SPARSE_INDEXER_GROUPED_CANDIDATE_DECODE", "1")
        .strip()
        .lower()
        not in ("0", "false", "no", "off")
    ),
    "VLLM_DSV41_OVERLAP_INDEXER_WQ_B": lambda: int(
        os.environ.get("VLLM_DSV41_OVERLAP_INDEXER_WQ_B", "0") or "0"
    ),
    "VLLM_DSV41_OVERLAP_INDEXER_WQ_B_MAX_TOKENS": lambda: int(
        os.environ.get("VLLM_DSV41_OVERLAP_INDEXER_WQ_B_MAX_TOKENS", "1024") or "1024"
    ),
    "VLLM_SPARSE_INDEXER_SKIP_REDUNDANT_TOPK_FILL": lambda: (
        os.environ.get("VLLM_SPARSE_INDEXER_SKIP_REDUNDANT_TOPK_FILL", "1")
        .strip()
        .lower()
        not in ("0", "false", "no", "off")
    ),
    "VLLM_DSV41_ENGRAM_ALWAYS_SORT": lambda: (
        os.environ.get("VLLM_DSV41_ENGRAM_ALWAYS_SORT", "1").strip().lower()
        not in ("0", "false", "no", "off")
    ),
    "VLLM_DSV41_MHC_COEFF_M_TILES_9": lambda: (
        os.environ.get("VLLM_DSV41_MHC_COEFF_M_TILES_9", "1").strip().lower()
        not in ("0", "false", "no", "off")
    ),
    "VLLM_DSV41_DECODE_MHC_POST_V2_MXFP8": lambda: (
        os.environ.get("VLLM_DSV41_DECODE_MHC_POST_V2_MXFP8", "0").strip().lower()
        in ("1", "true", "yes", "on")
    ),
    "VLLM_DSV41_MHC_POST_V2_UNQUANT_2CTA": lambda: (
        os.environ.get("VLLM_DSV41_MHC_POST_V2_UNQUANT_2CTA", "1").strip().lower()
        not in ("0", "false", "no", "off")
    ),
    "VLLM_DSV41_MHC_POST_V2_UNQUANT_MIN_ROWS": lambda: int(
        os.environ.get("VLLM_DSV41_MHC_POST_V2_UNQUANT_MIN_ROWS", "192").strip()
        or "192"
    ),
    "VLLM_DSV41_MHC_POST_V2_MXFP8_MIN_BLOCKS": lambda: int(
        os.environ.get("VLLM_DSV41_MHC_POST_V2_MXFP8_MIN_BLOCKS", "1").strip() or "1"
    ),
    "VLLM_DSV41_PREFILL_MHC_MXFP8": lambda: (
        os.environ.get("VLLM_DSV41_PREFILL_MHC_MXFP8", "1").strip().lower()
        not in ("0", "false", "no", "off")
    ),
    "VLLM_PREFILL_QUANT_FUSION": lambda: (
        os.environ.get("VLLM_PREFILL_QUANT_FUSION", "1").strip().lower()
        not in ("0", "false", "no", "off")
    ),
    "VLLM_DSV41_Q_KV_NORM_MXFP8": lambda: (
        os.environ.get("VLLM_DSV41_Q_KV_NORM_MXFP8", "1").strip().lower()
        not in ("0", "false", "no", "off")
    ),
    "VLLM_SHARED_EXPERTS_SILU_MXFP8": lambda: (
        os.environ.get("VLLM_SHARED_EXPERTS_SILU_MXFP8", "1").strip().lower()
        not in ("0", "false", "no", "off")
    ),
    "VLLM_WO_A_L2_STRIPE_QUANT": lambda: (
        os.environ.get("VLLM_WO_A_L2_STRIPE_QUANT", "1").strip().lower()
        not in ("0", "false", "no", "off")
    ),
    "VLLM_PREFILL_WO_A_PLAN": lambda: os.environ.get(
        "VLLM_PREFILL_WO_A_PLAN", "1"
    ).strip(),
    "VLLM_PREFILL_WQ_B_MODE": lambda: os.environ.get(
        "VLLM_PREFILL_WQ_B_MODE", "0"
    ).strip(),
    "VLLM_PREFILL_WQ_B_L2_STRIPE": lambda: (
        os.environ.get("VLLM_PREFILL_WQ_B_L2_STRIPE", "0").strip().lower()
    ),
    "VLLM_PREFILL_WQ_B_L2_STRIPE_ROWS": lambda: os.environ.get(
        "VLLM_PREFILL_WQ_B_L2_STRIPE_ROWS", "1024"
    ).strip(),
    "VLLM_DECODE_GEMV_TP8_PINS": lambda: (
        os.environ.get("VLLM_DECODE_GEMV_TP8_PINS", "0").strip().lower()
        in ("1", "true", "yes", "on")
    ),
    # Opt-in SM120 decode_gemv -> FlashInfer b12x ZeroCopy MXFP8 GEMV v2 bypass:
    # "off" (default), "ungated" (plain linears only, keeps fused gated_silu),
    # or "all" (also bypasses gated_silu for A/B on large TP1 shared_gu).
    "VLLM_SM120_DECODE_GEMV_USE_B12X_ZCGEMV": lambda: (
        os.environ.get("VLLM_SM120_DECODE_GEMV_USE_B12X_ZCGEMV", "off").strip().lower()
    ),
    # Optional max token count override for VLLM_SM120_DECODE_GEMV_USE_B12X_ZCGEMV
    # (0 = auto, clamped to FlashInfer B12X_ZERO_COPY_DECODE_GEMV_MAX_M <= 12).
    "VLLM_SM120_DECODE_GEMV_B12X_ZCGEMV_MAX_M": lambda: max(
        0,
        int(
            os.environ.get("VLLM_SM120_DECODE_GEMV_B12X_ZCGEMV_MAX_M", "0").strip()
            or "0"
        ),
    ),
    "VLLM_PCIE_IPC_TP8_ALL_REDUCE_OPT": lambda: (
        os.environ.get("VLLM_PCIE_IPC_TP8_ALL_REDUCE_OPT", "0").strip().lower()
    ),
    # TP8 PCIe-IPC IpcVariant.UNSTAGED tuning payload ceiling in bytes
    # (default 40960 = 40 KiB; raise e.g. to 65536 or 81920 to keep C=1 spec=5
    # M=6=60 KiB eligible for unstaged TP8 all-reduce).
    "VLLM_PCIE_IPC_TP8_UNSTAGED_MAX_BYTES": lambda: max(
        0, int(os.getenv("VLLM_PCIE_IPC_TP8_UNSTAGED_MAX_BYTES", "40960"))
    ),
    "VLLM_CAKE_FUSED_MXFP8_MIN_TOKENS": lambda: int(
        os.environ.get("VLLM_CAKE_FUSED_MXFP8_MIN_TOKENS", "0").strip() or "0"
    ),
    "VLLM_CAKE_FUSED_MXFP8_MIXED": lambda: (
        os.environ.get("VLLM_CAKE_FUSED_MXFP8_MIXED", "0").strip().lower()
        in ("1", "true", "yes", "on")
    ),
    # Single-launch 128-bit vectorized Triton tail zero/scale-127 fill for
    # CAKE fused MXFP8Rows padding rows (replaces unfused non-contiguous
    # values.zero_() + 1..5x 6D scale.fill_(127) at::native::elementwise_kernel
    # chains and skips redundant PIECEWISE CUDA Graph init_padding full wipes).
    # Default OFF.
    "VLLM_CAKE_FUSED_MXFP8_FAST_TAIL": lambda: (
        os.environ.get("VLLM_CAKE_FUSED_MXFP8_FAST_TAIL", "0").strip().lower()
        in ("1", "true", "yes", "on")
    ),
    "VLLM_DSV41_METADATA_GRAPH_MAX_DP_KEYS": lambda: int(
        os.environ.get("VLLM_DSV41_METADATA_GRAPH_MAX_DP_KEYS", "4096").strip()
        or "4096"
    ),
    # Stream placement for expert-pipeline tail-wave C(last) RDMA combine:
    # "auto" (default: primary c_last_stream when chained, moe_stream when
    # unchained), "primary", "moe", or "comm" (routes C(last) onto hardware
    # comm GreenCtx — full shared comm_sms or disjoint comb_ctx_sms — across
    # all layers in both UNCHAIN_COMBINE=0 chained mode and unchained mode,
    # strictly serialized behind prior wave combines for zero RoCEv2 ECN).
    "VLLM_FLASHINFER_RDMA_C_LAST_STREAM": lambda: (
        os.environ.get("VLLM_FLASHINFER_RDMA_C_LAST_STREAM", "auto").strip().lower()
    ),
    "VLLM_FLASHINFER_RDMA_EXACT_ASYM_SHARED_COMM": lambda: (
        os.environ.get("VLLM_FLASHINFER_RDMA_EXACT_ASYM_SHARED_COMM", "0")
        .strip()
        .lower()
        in ("1", "true", "yes", "on")
    ),
    "VLLM_SM120_BF16_LMHEAD_WARMUP": lambda: (
        os.environ.get("VLLM_SM120_BF16_LMHEAD_WARMUP", "1").strip().lower()
        not in ("0", "false", "no", "off")
    ),
    "VLLM_DSV41_MHC_POST_COLLAPSE_MIN_BLOCKS": lambda: int(
        os.environ.get("VLLM_DSV41_MHC_POST_COLLAPSE_MIN_BLOCKS", "1").strip() or "1"
    ),
    "VLLM_ENGRAM_RDMA_GID_INDEX": lambda: os.environ.get(
        "VLLM_ENGRAM_RDMA_GID_INDEX", ""
    ).strip(),
    "VLLM_ENGRAM_RDMA_HCA": lambda: os.environ.get("VLLM_ENGRAM_RDMA_HCA"),
    "VLLM_ENGRAM_RDMA_TC": lambda: os.environ.get("VLLM_ENGRAM_RDMA_TC", "").strip(),
    "VLLM_DSV41_WQ_B_CUBLAS": lambda: os.environ.get(
        "VLLM_DSV41_WQ_B_CUBLAS", "engram"
    ).strip(),
    "VLLM_DSV41_ENGRAM_MHC_CHUNK_ROWS": lambda: maybe_convert_int(
        os.environ.get("VLLM_DSV41_ENGRAM_MHC_CHUNK_ROWS")
    ),
    "VLLM_DSV41_ENGRAM_FUSED_MHC": lambda: (
        os.environ.get("VLLM_DSV41_ENGRAM_FUSED_MHC", "1").strip().lower()
        not in ("0", "false", "no", "off")
    ),
    "VLLM_DSV41_MHC_OVERLAP_WGC": lambda: (
        os.environ.get("VLLM_DSV41_MHC_OVERLAP_WGC", "1").strip().lower()
        not in ("0", "false", "no", "off")
    ),
    "VLLM_DSV41_MHC_SKIP_NEXT_MIX": lambda: (
        os.environ.get("VLLM_DSV41_MHC_SKIP_NEXT_MIX", "1").strip().lower()
        not in ("0", "false", "no", "off")
    ),
    "VLLM_DSV41_ENGRAM_HYBRID_WKV": lambda: (
        os.environ.get("VLLM_DSV41_ENGRAM_HYBRID_WKV", "1").lower()
        not in ("0", "false", "no", "off")
    ),
    "VLLM_DSV41_ENGRAM_WKV_HEAD_ROWS": lambda: os.environ.get(
        "VLLM_DSV41_ENGRAM_WKV_HEAD_ROWS", "3328"
    ),
    "VLLM_CAKE_FUSED_MXFP8": lambda: (
        os.environ.get("VLLM_CAKE_FUSED_MXFP8", "1").strip().lower()
        not in ("0", "false", "no", "off")
    ),
    "VLLM_CAKE_FUSED_MXFP8_DECODE": lambda: (
        os.environ.get("VLLM_CAKE_FUSED_MXFP8_DECODE", "1").strip().lower()
        not in ("0", "false", "no", "off")
    ),
    "VLLM_CAKE_FUSED_MXFP8_SPLIT_MERGE": lambda: (
        os.environ.get("VLLM_CAKE_FUSED_MXFP8_SPLIT_MERGE", "1").strip().lower()
        not in ("0", "false", "no", "off")
    ),
    "VLLM_CAKE_FUSED_MXFP8_H8": lambda: (
        os.environ.get("VLLM_CAKE_FUSED_MXFP8_H8", "0").strip().lower()
        in ("1", "true", "yes", "on")
    ),
    # D23-S13: Adaptive SPEC_LADDER controller (dynamic K over CG-captured
    # depths minimizing expected TPOT = T_step(B, K) / E[acc(K | p)] from live
    # CPU-side K-invariant acceptance EMA with dwell/hysteresis). Default OFF.
    "VLLM_ADAPTIVE_SPEC_LADDER": lambda: (
        os.environ.get("VLLM_ADAPTIVE_SPEC_LADDER", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Optional key=val,... or JSON parameter overrides for
    # VLLM_ADAPTIVE_SPEC_LADDER (profile=pure_tp8_sm120|ep24_sm120|
    # ep16_sm120, allow_multi_dp_async, ema_alpha, dwell_steps, shrink_margin,
    # expand_margin, margin, base_ms, req_ms, tok_ms, knee_ms, knee_tokens,
    # initial_p, min_k).
    "VLLM_ADAPTIVE_SPEC_LADDER_CONFIG": lambda: os.environ.get(
        "VLLM_ADAPTIVE_SPEC_LADDER_CONFIG", ""
    ).strip(),
    # Synchronize num_speculative_tokens_per_batch_size across DP ranks using
    # the global max running batch size via sync_dp_state, keeping decode
    # uniform_token_count aligned across ranks for FULL CUDA graph hits.
    "VLLM_DP_SYNC_DYNAMIC_SPEC_DEPTH": lambda: (
        os.environ.get("VLLM_DP_SYNC_DYNAMIC_SPEC_DEPTH", "1").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # D24 (#15): EP4-domain DP-aware prefill chunk pacing. Piggybacks compact
    # per-rank prefill demand onto existing DP state sync to cap straggler
    # chunks when peer ranks are idle, loading KV, or finishing short tails,
    # while staying uncapped under saturated balanced load. Default OFF.
    "VLLM_DP_PREFILL_PACE": lambda: (
        os.environ.get("VLLM_DP_PREFILL_PACE", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Optional key=val,... or JSON overrides for VLLM_DP_PREFILL_PACE
    # (min_tokens, align_tokens, skew_ratio, saturate_ratio,
    # solo_escalate_steps, load_wait_tokens).
    "VLLM_DP_PREFILL_PACE_CONFIG": lambda: os.environ.get(
        "VLLM_DP_PREFILL_PACE_CONFIG", ""
    ).strip(),
    # Opt-in equal-completion cohort prefill scheduling + zero-RPC cross-DP
    # finish pacing over existing DP state sync. Eliminates Wave-2 overflow
    # and early-bird TPOT destruction under high-concurrency mixed P+D without
    # slowing down the bottleneck DP rank. Default OFF.
    "VLLM_PREFILL_COHORT_SYNC": lambda: (
        os.environ.get("VLLM_PREFILL_COHORT_SYNC", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Optional key=val,... or JSON overrides for VLLM_PREFILL_COHORT_SYNC
    # (max_cohort_tokens, max_hold_ms, dp_equalize, dp_min_tokens,
    # max_kv_usage, cold_decode_cap).
    "VLLM_PREFILL_COHORT_CONFIG": lambda: os.environ.get(
        "VLLM_PREFILL_COHORT_CONFIG", ""
    ).strip(),
    # Minimum max-rank token count across DP ranks before downgrading a skewed
    # PIECEWISE CUDA graph step to eager to avoid excessive cross-DP padding.
    # 0 disables the skew gate.
    "VLLM_DP_PIECEWISE_SKEW_MIN_TOKENS": lambda: max(
        0, int(os.environ.get("VLLM_DP_PIECEWISE_SKEW_MIN_TOKENS", "512"))
    ),
    # Maximum allowed ratio of DP-padded PIECEWISE tokens (`padded * dp_size`)
    # to total real tokens across DP ranks when `max_tokens > skew_min`.
    # <= 0 disables the skew gate.
    "VLLM_DP_PIECEWISE_MAX_PAD_RATIO": lambda: float(
        os.environ.get("VLLM_DP_PIECEWISE_MAX_PAD_RATIO", "1.5")
    ),
    # D24 (#15): Route single-chunk (num_chunks == 1) batches through
    # FlashInferRdmaPrepareAndFinalize.run_chunk_pipeline when chunk_pipeline
    # is enabled, eliminating main-stream comm serialization while running
    # D(0) || shared_experts on comm_stream, full-SM MoE(0), and fused
    # combine(accumulate=True) on comb_stream. Default OFF.
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SINGLE_CHUNK": lambda: (
        os.environ.get("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SINGLE_CHUNK", "0")
        .strip()
        .lower()
        in ("true", "1", "yes", "on")
    ),
    # D26-C (#18): Adaptively split and rebalance prefill batches into >=3
    # 128-row-aligned chunks (computed purely from DP-consistent dp_max) to
    # eliminate 1-2 chunk and skewed-tail comm exposure while keeping mHC
    # ready_rows 128-aligned. Default OFF.
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_ADAPTIVE_CHUNKS": lambda: (
        os.environ.get("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_ADAPTIVE_CHUNKS", "0")
        .strip()
        .lower()
        in ("true", "1", "yes", "on")
    ),
    # Target minimum chunk count when VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_ADAPTIVE_CHUNKS=1.
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_TARGET_CHUNKS": lambda: max(
        2, int(os.getenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_TARGET_CHUNKS", "3"))
    ),
    # Minimum DP-max batch tokens before adaptive splitting engages.
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MIN_SPLIT_TOKENS": lambda: max(
        1,
        int(os.getenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MIN_SPLIT_TOKENS", "1536")),
    ),
    # Floor on per-chunk tokens (rounded up to 128) for adaptive splitting.
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MIN_CHUNK_TOKENS": lambda: max(
        128,
        int(os.getenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MIN_CHUNK_TOKENS", "512")),
    ),
    # Gate split_w2_first/split_w2_last synchronization in run_chunk_pipeline.
    # -1 preserves legacy always-split when GreenCtx is active; 0 disables
    # split_w2 so W13 and W2 execute back-to-back on compute GreenCtx
    # moe_stream overlapped with D(1)/C(last-1); N > 0 splits each boundary
    # chunk only when its planned token count (chunk_sizes[c] or chunk_cap) >= N.
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SPLIT_W2_MIN_TOKENS": lambda: int(
        os.getenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SPLIT_W2_MIN_TOKENS", "-1")
    ),
    # D26-C (#18): Allow VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FULL_DUPLEX=1
    # with VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_GREEN_CTX>0 via a 3-way
    # hardware-disjoint GreenCtx (disp + comb + compute). Default OFF.
    "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_DISJOINT_GREEN_CTX": lambda: (
        os.environ.get("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_DISJOINT_GREEN_CTX", "0")
        .strip()
        .lower()
        in ("true", "1", "yes", "on")
    ),
    # D28 (#24): Compact 2D RDMA dispatch output + GROUPED_CONTIGUOUS Humming
    # MoE workspaces for chunk-pipelined EP prefill (sizes buffers to exact
    # worst-case min(E_local*W*C, W*C*top_k) rows instead of E_local*W*C,
    # unlocking 3840x3 3-chunk overlap and FULL_DUPLEX=1 3-slot overlap on
    # 96 GiB SM120 GPUs). Default OFF.
    "VLLM_FLASHINFER_RDMA_COMPACT_PREFILL_DISPATCH": lambda: (
        os.environ.get("VLLM_FLASHINFER_RDMA_COMPACT_PREFILL_DISPATCH", "0")
        .strip()
        .lower()
        in ("true", "1", "yes", "on")
    ),
    # D26-C / D27-C (flashinfer#7): Opt-in selector bridging SM120 planned
    # NVFP4 combine micro-kernel modes ("0" [no-op], "off"/"false"/"no"
    # [explicitly force micro off], "auto" [W2 >=48 SMs], "all"/"w01"
    # [W0/W1 + W2], "chunk4", "w01_chunk8", "force_chunk8",
    # "chunk32"/"force_chunk32") to FlashInfer RDMA buffers before
    # construction. Default "0" (no env mutation).
    "VLLM_FLASHINFER_RDMA_COMBINE_MICRO": lambda: (
        os.environ.get("VLLM_FLASHINFER_RDMA_COMBINE_MICRO", "0").strip().lower()
    ),
    # D26-C / D27-C (flashinfer#7): Opt-in selector bridging SM120 NCCL LSA
    # P2P modes ("0"/off, "intra", "same_numa", "same_switch"/"switch"/"pix",
    # "all"/"hybrid") to FlashInfer RDMA buffers before construction.
    # On dual-socket Turin + 8xCX8, prefer "same_switch" (or NCCL_P2P_LEVEL=PXB)
    # to avoid the 40x cross-switch SM-store P2P cliff. Default OFF.
    "VLLM_FLASHINFER_RDMA_LSA_P2P": lambda: (
        os.environ.get("VLLM_FLASHINFER_RDMA_LSA_P2P", "0").strip().lower()
    ),
    # D27-C (flashinfer#7): Opt-in fast full-CTA LSA P2P copy and collision-free
    # RDMA-first hybrid EP16/EP24 scheduling in FlashInfer RDMA combine.
    # Default OFF.
    "VLLM_FLASHINFER_RDMA_LSA_FAST_COPY": lambda: (
        os.environ.get("VLLM_FLASHINFER_RDMA_LSA_FAST_COPY", "0").strip().lower()
        in ("true", "1", "yes", "on", "cta", "all")
    ),
    # D27-C (flashinfer#7): Symmetric hard cap on per-rank local LSA P2P peers
    # (0 = mode default, e.g. <=2 for same_switch). Setting 2 prevents the
    # Turin cross-switch 40x P2P cliff even if NCCL_P2P_LEVEL=SYS. Default 0.
    "VLLM_FLASHINFER_RDMA_LSA_MAX_LOCAL_PEERS": lambda: max(
        0, int(os.getenv("VLLM_FLASHINFER_RDMA_LSA_MAX_LOCAL_PEERS", "0"))
    ),
    # Opt-in FlashInfer RDMA GIN optimization selector bridged to
    # FLASHINFER_RDMA_GIN before RdmaMoeAlltoAll construction when > 0
    # and FLASHINFER_RDMA_GIN is not explicitly set. Default 0.
    "VLLM_FLASHINFER_RDMA_GIN": lambda: max(
        0, int(os.getenv("VLLM_FLASHINFER_RDMA_GIN", "0"))
    ),
    # D24 (#15): SLO-aware adaptive aged-lane escalation for residual_sjf
    # prefill scheduling. Smoothly ramps aged-lane budget share from
    # residual_sjf_aged_budget_fraction toward max_fraction as the oldest aged
    # prefill wait approaches starvation_mult * max_wait_ms, preventing cold
    # long prompts from blowing TTFT P90/P99 while preserving express P50.
    # Default OFF.
    "VLLM_SJF_ADAPTIVE_AGED": lambda: (
        os.environ.get("VLLM_SJF_ADAPTIVE_AGED", "0").strip().lower()
        in ("true", "1", "yes", "on")
    ),
    # Optional key=val,... or JSON overrides for VLLM_SJF_ADAPTIVE_AGED
    # (max_fraction, ramp_mult, starvation_mult).
    "VLLM_SJF_ADAPTIVE_AGED_CONFIG": lambda: os.environ.get(
        "VLLM_SJF_ADAPTIVE_AGED_CONFIG", ""
    ).strip(),
    # Use the pre-created compute Green Context aux stream for Engram host
    # prefetch inside FULL CUDA Graph capture so _engram_lookup_kernel never
    # occupies comm GreenCtx SMs or locks out cooperative RDMA L00 D0.
    "VLLM_DSV41_ENGRAM_CG_COMPUTE_AUX_STREAM": lambda: (
        os.environ.get("VLLM_DSV41_ENGRAM_CG_COMPUTE_AUX_STREAM", "1").lower()
        in ("true", "1")
    ),
    # Overlap next-layer Engram.wkv (non-persistent cuBLASLt) with L00/L13
    # expert-pipeline C1 (108 CTAs, 80 idle SMs) inside FULL CUDA Graph.
    "VLLM_DSV41_ENGRAM_CG_WKV_OVERLAP": lambda: (
        os.environ.get("VLLM_DSV41_ENGRAM_CG_WKV_OVERLAP", "1").lower() in ("true", "1")
    ),
    # Allow cuBLASLt MXFP8 GEMMs on unaligned M % 16 != 0 via zero-copy
    # padding and 128-row tile splitting (100% bit-exact). Set to 0 to disable.
    "VLLM_MXFP8_CUBLAS_UNALIGNED_M": lambda: (
        os.environ.get("VLLM_MXFP8_CUBLAS_UNALIGNED_M", "1").strip().lower()
        not in ("0", "false", "no", "off")
    ),
    # Eliminate cuBLASLt MXFP8 unaligned-M tail splits via localized 16-row
    # zero-padding at producers with [:m] output slicing (100% bit-exact).
    "VLLM_MXFP8_CUBLAS_M16_ZEROPAD": lambda: (
        os.environ.get("VLLM_MXFP8_CUBLAS_M16_ZEROPAD", "1").strip().lower()
        not in ("0", "false", "no", "off")
    ),
    # Allow warmed and cached cuBLASLt MXFP8 GEMMs and VLLM_PREFILL_POST_GEMM_QUANT
    # kernels inside Piecewise CUDA Graph capture. Set to 0 to disable.
    "VLLM_MXFP8_CUBLAS_IN_CUDAGRAPH": lambda: (
        os.environ.get("VLLM_MXFP8_CUBLAS_IN_CUDAGRAPH", "1").strip().lower()
        not in ("0", "false", "no", "off")
    ),
    # Opt-in SM12x hybrid b12x + CUTLASS MXFP8 linear dispatch for
    # FlashInferCutlassMxfp8LinearKernel (races narrow-N + atomic-BF16 split-K
    # b12x kernels against CUTLASS at low M and keeps CUTLASS at high M).
    "VLLM_SM120_MXFP8_FLASHINFER_B12X_HYBRID": lambda: (
        os.environ.get("VLLM_SM120_MXFP8_FLASHINFER_B12X_HYBRID", "0").strip().lower()
        in ("1", "true", "yes", "on")
    ),
    # Opt-in SM12x pre-quantized F8_128x4 swizzled MXFP8 fusion enablement for
    # FlashInferCutlassMxfp8LinearKernel across Kimi-K3/MLA linear consumers.
    "VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE": lambda: (
        os.environ.get("VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE", "0")
        .strip()
        .lower()
        in ("1", "true", "yes", "on")
    ),
    # Opt-in SM12x small-M unlock (M <= SM12X_DECODE_GEMV.max_rows) for fused
    # SituAndMul + F8_128x4 swizzled MXFP8 down_proj quantization and KimiMoE
    # shared swizzled MXFP8 quantization whenever downstream linears do not
    # dispatch to SM12X_DECODE_GEMV (e.g. FlashInferCutlassMxfp8LinearKernel).
    "VLLM_SM120_SITU_MXFP8_ALLOW_SMALL_M": lambda: (
        os.environ.get("VLLM_SM120_SITU_MXFP8_ALLOW_SMALL_M", "0")
        .strip()
        .lower()
        in ("1", "true", "yes", "on")
    ),
    # Fuse single-group (Pure-TP8, num_groups == 1) DeepSeek-V4.1 o_proj
    # wo_a -> wo_b MXFP8 activation handoff via b12x quantized-C epilogue
    # and prequantized cuBLASLt/b12x wo_b. Set to 0 to disable.
    "VLLM_TP8_FUSED_WO_A_MXFP8": lambda: (
        os.environ.get("VLLM_TP8_FUSED_WO_A_MXFP8", "1").strip().lower()
        not in ("0", "false", "no", "off")
    ),
    # Run CuTe DSL PostCollapse on the compute stream before launching
    # mhc_coefficients(has_post=False) on mhc_stream so CoefficientsMma never
    # stalls PostCollapse or recomputes the 4x4 post-mix.
    "VLLM_DSV41_MHC_ASYNC_POST_FIRST": lambda: (
        os.environ.get("VLLM_DSV41_MHC_ASYNC_POST_FIRST", "1").lower() in ("true", "1")
    ),
    # Minimum row count for `VLLM_DSV41_MHC_ASYNC_POST_FIRST` on non-deferred
    # side-stream mHC boundaries (0 preserves post-first for all rows; e.g. 33
    # runs PostCollapse + CoefficientsMmaP2(has_post=True) concurrently at M<=32
    # while keeping deferred FFN expert-pipeline boundaries post-first).
    "VLLM_DSV41_MHC_ASYNC_POST_FIRST_MIN_ROWS": lambda: max(
        0, int(os.environ.get("VLLM_DSV41_MHC_ASYNC_POST_FIRST_MIN_ROWS", "0"))
    ),
    # Max row-tile parallelism (grid.y) for side-stream CoefficientsMma
    # (default 2 -> 80 CTAs at hidden=5120, leaving 108 SMs free on SM120;
    # set 0 to disable side-stream m_tiles capping).
    "VLLM_DSV41_MHC_SIDE_MAX_M_TILES": lambda: int(
        os.environ.get("VLLM_DSV41_MHC_SIDE_MAX_M_TILES", "2")
    ),
    # Defer Attn->FFN mhc_coefficients launch on mhc_stream into the 2-wave RDMA
    # expert pipeline's post-shared_experts D0 idle window so router/topk/quant
    # run with 100% uncontended SMs.
    "VLLM_DSV41_MHC_DEFER_TO_EXPERT_PIPELINE": lambda: (
        os.environ.get("VLLM_DSV41_MHC_DEFER_TO_EXPERT_PIPELINE", "1").lower()
        in ("true", "1")
    ),
    # Update the 4-stream mHC residual buffer in place inside CuTe DSL
    # PostCollapse when post-collapse runs before side-stream CoefficientsMma
    # (halving L2 residual footprint; never used on external inputs or write_kv).
    "VLLM_DSV41_MHC_INPLACE_RESIDUAL": lambda: (
        os.environ.get("VLLM_DSV41_MHC_INPLACE_RESIDUAL", "1").lower() in ("true", "1")
    ),
    # Fuse bit-exact MXFP8 quantization (F8_128x4 swizzled for b12x qkv_a_proj
    # and shared_experts; compact UE8M0 for Humming MoE dispatch) into SM12x
    # CuTe DSL PostCollapse.
    "VLLM_DSV41_MHC_FUSE_MXFP8": lambda: (
        os.environ.get("VLLM_DSV41_MHC_FUSE_MXFP8", "1").lower() in ("true", "1")
    ),
    "VLLM_FLASHINFER_RDMA_DEFER_LAST_COMBINE": lambda: (
        os.environ.get("VLLM_FLASHINFER_RDMA_DEFER_LAST_COMBINE", "1").lower()
        in ("true", "1")
    ),
    # Control the maximum number of tokens per expert supported by the
    # NVFP4 MoE CUTLASS Kernel. This value is used to create a buffer for
    # the blockscale tensor of activations NVFP4 Quantization.
    # This is used to prevent the kernel from running out of memory.
    "VLLM_MAX_TOKENS_PER_EXPERT_FP4_MOE": lambda: int(
        os.getenv("VLLM_MAX_TOKENS_PER_EXPERT_FP4_MOE", "163840")
    ),
    # MoE routing strategy selector.
    # See `RoutingSimulator.get_available_strategies()` # for available
    # strategies.
    # Custom routing strategies can be registered by
    # RoutingSimulator.register_strategy()
    # Note: custom strategies may not produce correct model outputs
    "VLLM_MOE_ROUTING_SIMULATION_STRATEGY": lambda: os.environ.get(
        "VLLM_MOE_ROUTING_SIMULATION_STRATEGY", ""
    ).lower(),
    # Regex timeout for use by the vLLM tool parsing plugins.
    "VLLM_TOOL_PARSE_REGEX_TIMEOUT_SECONDS": lambda: int(
        os.getenv("VLLM_TOOL_PARSE_REGEX_TIMEOUT_SECONDS", "1")
    ),
    # Enforce function parameter schemas in structural-tag based tool calling.
    "VLLM_ENFORCE_STRICT_TOOL_CALLING": lambda: (
        os.getenv("VLLM_ENFORCE_STRICT_TOOL_CALLING", "True").lower() in ("true", "1")
    ),
    # Constrain every `beam` output to its response template's format, also
    # without tool or structured output constraints.
    "VLLM_BEAM_ALWAYS_CONSTRAIN_OUTPUT": lambda: (
        os.getenv("VLLM_BEAM_ALWAYS_CONSTRAIN_OUTPUT", "True").lower() in ("true", "1")
    ),
    # Control the max chunk bytes (in MB) for the rpc message queue.
    # Object larger than this threshold will be broadcast to worker
    # processes via zmq.
    "VLLM_MQ_MAX_CHUNK_BYTES_MB": lambda: int(
        os.getenv("VLLM_MQ_MAX_CHUNK_BYTES_MB", "16")
    ),
    # Timeout in seconds for execute_model RPC calls in multiprocessing
    # executor (only applies when TP > 1).
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": lambda: int(
        os.getenv("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "300")
    ),
    # Timeout in seconds for engine and worker process shutdown
    "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS": lambda: int(
        os.getenv("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", "5")
    ),
    # KV Cache layout used throughout vllm.
    # Some common values are:
    # - LBNHC
    # - LBHNC
    # Where N=num_states, H=num_heads and C=state_content. The default value will
    # leave the layout choice to the backend. Mind that backends may only
    # implement and support a subset of all possible layouts.
    # LHBNC hoists the head dim outside the block dim; backends must opt in via
    # AttentionBackend.supported_kv_cache_layouts().
    "VLLM_KV_CACHE_LAYOUT": env_with_choices(
        "VLLM_KV_CACHE_LAYOUT",
        None,
        ["LBNHC", "LBHNC", "LHBNC", "NHD", "HND", "BLHNC", "BLNHC", "BHLNC"],
    ),
    # SSM conv state layout used for Mamba models.
    # - SD: (state_len, dim) — dim contiguous (default)
    # - DS: (dim, state_len) — TP-sharded dim on dim1,
    #   consistent with SSM temporal state and LBHNC KV cache layout.
    "VLLM_SSM_CONV_STATE_LAYOUT": env_with_choices(
        "VLLM_SSM_CONV_STATE_LAYOUT", None, ["SD", "DS"]
    ),
    # Allocate a dedicated fixed-size SSM/Mamba state pool decoupled from
    # fine-grained attention KV cache pages in hybrid models.
    "VLLM_DECOUPLE_SSM_KV_PAGES": lambda: (
        os.getenv("VLLM_DECOUPLE_SSM_KV_PAGES", "0").strip().lower() in ("1", "true")
    ),
    # Enable checking whether the generated logits contain NaNs,
    # indicating corrupted output. Useful for debugging low level bugs
    # or bad hardware but it may add compute overhead.
    "VLLM_COMPUTE_NANS_IN_LOGITS": lambda: bool(
        int(os.getenv("VLLM_COMPUTE_NANS_IN_LOGITS", "0"))
        or int(os.getenv("VLLM_RAISE_ON_LOGIT_NANS", "0"))
    ),
    # Raise an exception when generated logits contain NaNs. Enabling this
    # also enables the NaN computation required to detect them.
    "VLLM_RAISE_ON_LOGIT_NANS": lambda: bool(
        int(os.getenv("VLLM_RAISE_ON_LOGIT_NANS", "0"))
    ),
    # Override NVIDIA Confidential Computing detection. Unset (default)
    # auto-detects via NVML; "1" forces it on, "0" forces it off. Gates the
    # Confidential Computing copy paths (see vllm.v1.conf_compute_utils).
    "VLLM_CONFIDENTIAL_COMPUTE": lambda: os.getenv("VLLM_CONFIDENTIAL_COMPUTE"),
    # Timeout (in seconds) for MooncakeConnector in PD disaggregated setup.
    "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT": lambda: int(
        os.getenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", "480")
    ),
    # If set, it means we pre-downloaded cubin files and flashinfer will
    # read the cubin files directly.
    "VLLM_HAS_FLASHINFER_CUBIN": lambda: bool(
        int(os.getenv("VLLM_HAS_FLASHINFER_CUBIN", "0"))
    ),
    # Controls garbage collection during CUDA graph capture.
    # If set to 0 (default), enables GC freezing to speed up capture time.
    # If set to 1, allows GC to run during capture.
    "VLLM_ENABLE_CUDAGRAPH_GC": lambda: bool(
        int(os.getenv("VLLM_ENABLE_CUDAGRAPH_GC", "0"))
    ),
    # Force an eager warmup pass before every FULL CUDA graph capture instead
    # of deduplicating equivalent warmup regimes. Useful for debugging.
    "VLLM_CUDAGRAPH_WARMUP_ALL": lambda: bool(
        int(os.getenv("VLLM_CUDAGRAPH_WARMUP_ALL", "0"))
    ),
    # Used to force set up loopback IP
    "VLLM_LOOPBACK_IP": lambda: os.getenv("VLLM_LOOPBACK_IP", ""),
    # Used to set the process name prefix for vLLM processes.
    # This is useful for debugging and monitoring purposes.
    # The default value is "VLLM".
    "VLLM_PROCESS_NAME_PREFIX": lambda: os.getenv("VLLM_PROCESS_NAME_PREFIX", "VLLM"),
    # Allow chunked local attention with hybrid kv cache manager.
    # Enabled by default; set to 0 to disable chunked local attention when using
    # the hybrid KV cache manager.
    "VLLM_ALLOW_CHUNKED_LOCAL_ATTN_WITH_HYBRID_KV_CACHE": lambda: bool(
        int(os.getenv("VLLM_ALLOW_CHUNKED_LOCAL_ATTN_WITH_HYBRID_KV_CACHE", "1"))
    ),
    # Enables support for the "store" option in the OpenAI Responses API.
    # When set to 1, vLLM's OpenAI server will retain the input and output
    # messages for those requests in memory. By default, this is disabled (0),
    # and the "store" option is ignored.
    # NOTE/WARNING:
    # 1. Messages are kept in memory only (not persisted to disk) and will be
    #    lost when the vLLM server shuts down.
    # 2. Enabling this option will cause a memory leak, as stored messages are
    #    never removed from memory until the server terminates.
    "VLLM_ENABLE_RESPONSES_API_STORE": lambda: bool(
        int(os.getenv("VLLM_ENABLE_RESPONSES_API_STORE", "0"))
    ),
    # If set to 1, expose the Cohere Chat v2 API at ``POST /cohere/v2/chat``
    # and its render endpoint at ``POST /cohere/v2/chat/render``.
    # Default off
    "VLLM_ENABLE_COHERE_API": lambda: bool(
        int(os.getenv("VLLM_ENABLE_COHERE_API", "0"))
    ),
    # If set, use the fp8 mfma in rocm paged attention.
    "VLLM_ROCM_FP8_MFMA_PAGE_ATTN": lambda: bool(
        int(os.getenv("VLLM_ROCM_FP8_MFMA_PAGE_ATTN", "0"))
    ),
    # Whether to use pytorch symmetric memory for allreduce
    "VLLM_ALLREDUCE_USE_SYMM_MEM": lambda: bool(
        int(os.getenv("VLLM_ALLREDUCE_USE_SYMM_MEM", "1"))
    ),
    # Whether to use FlashInfer allreduce
    "VLLM_ALLREDUCE_USE_FLASHINFER": lambda: bool(
        int(os.getenv("VLLM_ALLREDUCE_USE_FLASHINFER", "1"))
    ),
    # Whether to use FlashInfer's single-node PCIe CUDA-IPC all-reduce, and its
    # all-gather for the logits and gathering column-parallel linears.
    # This backend has a strict single-stream contract, so dual-batch-overlap
    # steps leave their collectives to other backends; opt-in while its
    # integration is being qualified.
    "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC": lambda: bool(
        int(os.getenv("VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC", "0"))
    ),
    # With the PCIe CUDA-IPC all-reduce on, also run the sequence-parallel
    # tensor-parallel all-gather and reduce-scatter of CUDA Graph sized
    # batches through FlashInfer's one-shot PCIe IPC kernels instead of NCCL.
    "VLLM_TP_AG_RS_USE_FLASHINFER_PCIE_IPC": lambda: bool(
        int(os.getenv("VLLM_TP_AG_RS_USE_FLASHINFER_PCIE_IPC", "0"))
    ),
    # Opt-in FlashInfer PCIe CUDA-IPC all-gather and reduce-scatter on
    # single-node TP=1 DP groups (e.g. Track C DP8+EP8 allgather_reducescatter),
    # replacing PyNccl SHM for small payloads below the PCIe DMA ring floor.
    "VLLM_DP_AG_RS_USE_FLASHINFER_PCIE_IPC": lambda: bool(
        int(os.getenv("VLLM_DP_AG_RS_USE_FLASHINFER_PCIE_IPC", "0"))
    ),
    # Split the sparse indexer's decode logits and top-k by request across the
    # tensor-parallel ranks (the index K cache is replicated, so every rank can
    # score any request) and all-gather the selected indices.
    "VLLM_SPARSE_INDEXER_TP_SPLIT": lambda: bool(
        int(os.getenv("VLLM_SPARSE_INDEXER_TP_SPLIT", "0"))
    ),
    # Rows per FlashInfer SM120 sparse-MLA split-K decode call: larger batches
    # (e.g. MTP verify rows) go in chunks of this size to stay on the split-K
    # decode kernels (capped at 64 rows); 0 keeps one call. Applies to calls
    # routed to the split-K decode path (packed-KV sharded DCP calls routed to
    # the single-launch `sg` kernel run as one call).
    "VLLM_SPARSE_MLA_SM120_DECODE_CHUNK": lambda: int(
        os.getenv("VLLM_SPARSE_MLA_SM120_DECODE_CHUNK", "180")
    ),
    # Optional explicit cap in MiB for the FlashInfer B12X PCIe DMA ring slab.
    # 0 auto-sizes from max_num_batched_tokens * hidden_size * 2 rounded up to
    # the next power of two within [16, 256] MiB (256 MiB if config is absent).
    "VLLM_PCIE_DMA_MAX_MB": lambda: int(os.getenv("VLLM_PCIE_DMA_MAX_MB", "0")),
    # Control whether PcieDmaRing pre-captures retargeted CUDA graphs for
    # dim-0 sharded AG/RS (`prepare_sharded_replay`, which requires full-size
    # 2x max_bytes staging buffers in `prepare_eager_replay`). Unset (None)
    # auto-disables sharded eager replay when FlashInfer's monotonic
    # `eager_epoch` mode is active (already zero-memset native eager), cutting
    # up to 456-512 MiB of permanent U_init VRAM; 1 forces on, 0 forces off.
    "VLLM_PCIE_DMA_SHARDED_EAGER_REPLAY": lambda: (
        None
        if (v := os.getenv("VLLM_PCIE_DMA_SHARDED_EAGER_REPLAY", "").strip().lower())
        in ("", "auto")
        else v in ("1", "true", "on", "yes")
    ),
    # Dim-0 BF16 reduce-scatters and all-gathers of the tensor-parallel group
    # (sequence-parallel hand-offs and, with one DP rank, sequence-parallel MoE)
    # whose gathered size is at least this many MiB run on the FlashInfer B12X
    # PCIe DMA ring, which moves them with copy engines, at the sizes where
    # startup calibration measured it faster than NCCL; 0 disables it.
    "VLLM_AG_RS_PCIE_DMA_MIN_MB": lambda: int(
        os.getenv("VLLM_AG_RS_PCIE_DMA_MIN_MB", "0")
    ),
    # Optional KiB floor overriding VLLM_AG_RS_PCIE_DMA_MIN_MB when > 0
    # (e.g. 256 sets the PCIe DMA ring AG/RS floor to 256 KiB instead of 1 MiB).
    "VLLM_AG_RS_PCIE_DMA_MIN_KB": lambda: int(
        os.getenv("VLLM_AG_RS_PCIE_DMA_MIN_KB", "0")
    ),
    # Subfloor in KiB for dim-0 all-gathers under dual-batch overlap (DBO)
    # compute contention on the FlashInfer B12X PCIe DMA ring. When unset and
    # VLLM_AG_RS_PCIE_DMA_MIN_MB > 0, defaults to 256 KiB; setting 0 explicitly
    # disables the DBO subfloor and keeps VLLM_AG_RS_PCIE_DMA_MIN_MB.
    "VLLM_AG_PCIE_DMA_DBO_MIN_KB": lambda: int(
        os.getenv("VLLM_AG_PCIE_DMA_DBO_MIN_KB", "0")
    ),
    # Wire codec for dim-0 BF16 reduce-scatter on the FlashInfer B12X PCIe DMA
    # ring. Empty or "bf16" keeps uncompressed BF16; "i8_ring" and "i8_a2a"
    # enable block-INT8 compressed reduce-scatter transport, "i8h_ring" and
    # "i8h_a2a" add 128-pt randomized Hadamard rotation, and "fp4_ring" /
    # "fp4_a2a" enable block-16 NVFP4 (E2M1 + BF16 scale, 0.625 B/elem).
    "VLLM_RS_PCIE_DMA_CODEC": env_with_choices(
        "VLLM_RS_PCIE_DMA_CODEC",
        "",
        [
            "",
            "bf16",
            "i8_ring",
            "i8_a2a",
            "i8h_ring",
            "i8h_a2a",
            "fp4_ring",
            "fp4_a2a",
        ],
        case_sensitive=False,
    ),
    # Wire codec for dim-0 all-gather on the FlashInfer B12X PCIe DMA ring and
    # Track C Humming MXFP8 MoE dispatch. Empty / "none" / "bf16" keeps the
    # existing uncompressed (or zero-dequant MXFP8 MoE) wire; "fp8_ring" and
    # "mxfp8_ring" compress BF16 DMA all-gathers to 1.03125 B/elem (-48.4%);
    # "fp4_ring" enables block-16 NVFP4 (0.625 B/elem, -68.75% vs BF16 and
    # -39.4% vs MXFP8 MoE dispatch for collective prefill batches >= 512 tokens).
    "VLLM_AG_PCIE_DMA_CODEC": env_with_choices(
        "VLLM_AG_PCIE_DMA_CODEC",
        "",
        [
            "",
            "none",
            "bf16",
            "fp8_ring",
            "mxfp8_ring",
            "fp4_ring",
        ],
        case_sensitive=False,
    ),
    # Wire codec for BF16 all-reduce on the FlashInfer B12X PCIe DMA ring.
    # Empty uses the default ("i8" when CommConfig.lossy_all_reduce is True,
    # else "bf16"); "bf16" forces lossless BF16, while compressed codecs
    # ("i8", "i8_ring", "i8_a2a", "i8h", "i8h_ring", "i8h_a2a", "i8h_fp4",
    # "mx", "mx_ring", "mx_a2a", "fp4", "fp4_ring", "fp4_a2a") apply only when
    # CommConfig.lossy_all_reduce is enabled.
    "VLLM_PCIE_DMA_AR_CODEC": env_with_choices(
        "VLLM_PCIE_DMA_AR_CODEC",
        "",
        [
            "",
            "bf16",
            "i8",
            "i8_ring",
            "i8_a2a",
            "i8h",
            "i8h_ring",
            "i8h_a2a",
            "i8h_fp4",
            "mx",
            "mx_ring",
            "mx_a2a",
            "fp4",
            "fp4_ring",
            "fp4_a2a",
        ],
        case_sensitive=False,
    ),
    # Opt-in padded uniform PCIe DMA ring transport for non-uniform dim-0
    # all_gatherv and reduce_scatterv (e.g. DP8+EP8 with unequal per-rank
    # token counts). Unused reduce_scatterv padding rows are zero-filled so
    # INT8/BF16 block scales are never corrupted by uninitialized memory.
    "VLLM_PCIE_DMA_PAD_NONUNIFORM_AG_RS": lambda: bool(
        int(os.getenv("VLLM_PCIE_DMA_PAD_NONUNIFORM_AG_RS", "0"))
    ),
    # Maximum padded-to-actual row expansion ratio
    # (pad_rows * world_size / sum(sizes)) for VLLM_PCIE_DMA_PAD_NONUNIFORM_AG_RS.
    # Defaults to 8.0 (allowing even a single populated rank on DP8);
    # values <= 0 disable the ratio cap.
    "VLLM_PCIE_DMA_PAD_NONUNIFORM_MAX_RATIO": lambda: float(
        os.getenv("VLLM_PCIE_DMA_PAD_NONUNIFORM_MAX_RATIO", "8.0")
    ),
    # Route non-uniform dim-0 all_gatherv / reduce_scatterv through FlashInfer
    # B12X native ragged PCIe CE-DMA when supported by the installed runtime
    # (default enabled; set to 0 to disable for ablation).
    "VLLM_PCIE_DMA_RAGGED_AG_RS": lambda: (
        os.getenv("VLLM_PCIE_DMA_RAGGED_AG_RS", "1").strip().lower()
        not in ("0", "false", "no", "off")
    ),
    # Opt-in single-launch vectorized int64 Triton pack/unpack for multi-tensor
    # PCIe all_gatherv (UniformAllGather and ragged unpack_ragged_row_tensors),
    # replacing 3-4 strided copy/contiguous launches per chunk with 1 launch.
    "VLLM_PCIE_AG_FUSED_PACK": lambda: (
        os.getenv("VLLM_PCIE_AG_FUSED_PACK", "0").strip().lower()
        in ("1", "true", "yes", "on")
    ),
    # Opt-in Track C (allgather_reducescatter) async overlap & 2-chunk token
    # pipeline on a high-priority comm stream (reusing PcieDmaRing.stream when
    # active). Overlaps shared_experts (split w13/w2) with AG/RS across all
    # token counts, runs a zero-extra-byte 2-chunk AG/MoE/RS pipeline when
    # sum(dp_sizes) >= VLLM_AGRS_ASYNC_PIPELINE_MIN_SPLIT_TOKENS, and defers
    # RS(last) via PendingChunkCombine to overlap next-layer mHC/QKV/L2Prefetch.
    "VLLM_AGRS_ASYNC_PIPELINE": lambda: (
        os.getenv("VLLM_AGRS_ASYNC_PIPELINE", "0").strip().lower()
        in ("1", "true", "yes", "on")
    ),
    # Minimum total gathered tokens across DP ranks (sum(sizes)) to split
    # tokens into 2 chunks inside VLLM_AGRS_ASYNC_PIPELINE=1. Defaults to 6144
    # (768 avg tok/rank on DP8) so decode and small mixed steps keep 1.0x MoE
    # weight reads while prefill batches hide AG(c1) behind MoE(c0) and RS(c0)
    # behind MoE(c1). Set to 0 to disable 2-chunk splitting.
    "VLLM_AGRS_ASYNC_PIPELINE_MIN_SPLIT_TOKENS": lambda: max(
        0, int(os.getenv("VLLM_AGRS_ASYNC_PIPELINE_MIN_SPLIT_TOKENS", "6144"))
    ),
    # Controls shared_experts w13/w2 splitting inside VLLM_AGRS_ASYNC_PIPELINE=1:
    # - "auto" (default): split w13||AG(0) and w2||RS(0) on low-C non-DMA
    #   (PCIe IPC) batches; run full shared_experts during AG(0) when RS uses
    #   PcieDmaRing so w2 never contends with i8_ring RS quant/dequant SM kernels.
    # - "1" / "always": always split when shared_experts supports split forward.
    # - "0" / "off": never split (always run full shared_experts during AG(0)).
    "VLLM_AGRS_ASYNC_PIPELINE_SPLIT_SHARED": lambda: (
        "off"
        if (
            raw := os.getenv(
                "VLLM_AGRS_ASYNC_PIPELINE_SPLIT_SHARED", "auto"
            ).strip().lower()
        )
        in ("0", "false", "no", "off")
        else (
            "always"
            if raw in ("1", "true", "yes", "on", "always")
            else "auto"
        )
    ),
    # Experimental: use this to enable MCP tool calling for non harmony models
    "VLLM_USE_EXPERIMENTAL_PARSER_CONTEXT": lambda: bool(
        int(os.getenv("VLLM_USE_EXPERIMENTAL_PARSER_CONTEXT", "0"))
    ),
    # User override folder for tuned Triton-kernel configs. Shared by MoE,
    # Mamba SSU, and LoRA. Filenames are distinct so one folder can hold all.
    # Each component first checks this folder, then the configs shipped with
    # vLLM (if any). If no JSON matches, it uses a hard-coded heuristic.
    # A matching LoRA shrink config takes precedence over VLLM_BATCH_INVARIANT
    # and --lora-split-k-reduction as an explicit user override.
    "VLLM_TUNED_CONFIG_FOLDER": lambda: os.getenv("VLLM_TUNED_CONFIG_FOLDER", None),
    # Opt-in persistence of the startup plan. When enabled, each worker
    # saves the memory-profiling result (the suggested --kv-cache-memory value
    # and the free-memory baseline) under VLLM_CACHE_ROOT/startup_plan/,
    # keyed by a hardware+config fingerprint, and later boots auto-apply it
    # -- skipping memory profiling -- when the fingerprint matches and
    # current free memory >= the recorded baseline.
    # See vllm/v1/worker/startup_plan.py.
    "VLLM_ENABLE_STARTUP_PLAN": lambda: bool(
        int(os.getenv("VLLM_ENABLE_STARTUP_PLAN", "0"))
    ),
    # Valid values are container,code_interpreter,web_search_preview
    # ex VLLM_GPT_OSS_SYSTEM_TOOL_MCP_LABELS=container,code_interpreter
    # If the server_label of your mcp tool is not in this list it will
    # be completely ignored.
    "VLLM_GPT_OSS_SYSTEM_TOOL_MCP_LABELS": env_set_with_choices(
        "VLLM_GPT_OSS_SYSTEM_TOOL_MCP_LABELS",
        default=[],
        choices=["container", "code_interpreter", "web_search_preview"],
    ),
    # Allows harmony instructions to be injected on system messages
    "VLLM_GPT_OSS_HARMONY_SYSTEM_INSTRUCTIONS": lambda: bool(
        int(os.getenv("VLLM_GPT_OSS_HARMONY_SYSTEM_INSTRUCTIONS", "0"))
    ),
    # Pin the conversation start date injected into the Harmony system
    # message. When unset the current date is used, which introduces
    # non-determinism (different tokens -> different model behaviour at
    # temperature=0). Set to an ISO date string, e.g. "2023-09-12",
    # for reproducible inference or testing.
    "VLLM_SYSTEM_START_DATE": lambda: os.getenv("VLLM_SYSTEM_START_DATE", None),
    # Enable automatic retry when tool call JSON parsing fails
    # If enabled, returns an error message to the model to retry
    # If disabled (default), raises an exception and fails the request
    "VLLM_TOOL_JSON_ERROR_AUTOMATIC_RETRY": lambda: bool(
        int(os.getenv("VLLM_TOOL_JSON_ERROR_AUTOMATIC_RETRY", "0"))
    ),
    # Add optional custom scopes for profiling, disable to avoid overheads
    "VLLM_CUSTOM_SCOPES_FOR_PROFILING": lambda: bool(
        int(os.getenv("VLLM_CUSTOM_SCOPES_FOR_PROFILING", "0"))
    ),
    # Add optional nvtx scopes for profiling, disable to avoid overheads
    "VLLM_NVTX_SCOPES_FOR_PROFILING": lambda: bool(
        int(os.getenv("VLLM_NVTX_SCOPES_FOR_PROFILING", "0"))
    ),
    # Represent block hashes in KV cache events as 64-bit integers instead of
    # raw bytes. Defaults to True for backward compatibility.
    "VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES": lambda: bool(
        int(os.getenv("VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES", "1"))
    ),
    # Deprecated: use mm_config.mm_shm_cache_buffer_name instead.
    # This environment variable will be removed in v0.36.0.
    "VLLM_OBJECT_STORAGE_SHM_BUFFER_NAME": lambda: os.getenv(
        "VLLM_OBJECT_STORAGE_SHM_BUFFER_NAME"
    ),
    # The size in MB of the buffers (NVL and RDMA) used by DeepEP
    "VLLM_DEEPEP_BUFFER_SIZE_MB": lambda: int(
        os.getenv("VLLM_DEEPEP_BUFFER_SIZE_MB", "1024")
    ),
    # Force DeepEP to use intranode kernel for inter-node communication in
    # high throughput mode. This is useful archive higher prefill throughput
    # on system supports multi-node nvlink (e.g GB200).
    "VLLM_DEEPEP_HIGH_THROUGHPUT_FORCE_INTRA_NODE": lambda: bool(
        int(os.getenv("VLLM_DEEPEP_HIGH_THROUGHPUT_FORCE_INTRA_NODE", "0"))
    ),
    # MoRI EPv2 for --all2all-backend mori. Unset prefers EPv2 and falls back to
    # EPv1 where EPv2 is unsupported; 1 forces EPv2; 0 selects EPv1.
    "VLLM_MORI_EP_V2": lambda: maybe_convert_bool(os.getenv("VLLM_MORI_EP_V2")),
    # With --all2all-backend mori on MoRI EPv1 across nodes, use InterNodeV1LL
    # when the per-rank token budget is at most this, else InterNodeV1.
    "VLLM_MORI_DISPATCH_INTER_KERNEL_SWITCH_THRESHOLD": lambda: int(
        os.getenv("VLLM_MORI_DISPATCH_INTER_KERNEL_SWITCH_THRESHOLD", "256")
    ),
    # Allow DeepEP to use MNNVL (multi-node nvlink) for internode_ll kernel,
    # turn this for better latency on GB200 like system
    "VLLM_DEEPEP_LOW_LATENCY_USE_MNNVL": lambda: bool(
        int(os.getenv("VLLM_DEEPEP_LOW_LATENCY_USE_MNNVL", "0"))
    ),
    # DeepEP v2: use NVLink+RDMA hybrid communication across NVLink domains.
    #   * hybrid mode = multi-node RDMA
    #   * non hybrid mode = nvlink
    # Set to 1 (the default) to allow DeepEP to autoselect hybrid vs non-hybrid.
    # Set to 0 to disable hybrid mode.
    "VLLM_DEEPEP_V2_ALLOW_HYBRID_MODE": lambda: bool(
        int(os.getenv("VLLM_DEEPEP_V2_ALLOW_HYBRID_MODE", "1"))
    ),
    # DeepEP v2: use fewer SMs at slight throughput cost
    "VLLM_DEEPEP_V2_PREFER_OVERLAP": lambda: bool(
        int(os.getenv("VLLM_DEEPEP_V2_PREFER_OVERLAP", "0"))
    ),
    # DeepEP v2: trade precision for transfer size in combine
    "VLLM_DEEPEP_V2_ALLOW_MULTIPLE_REDUCTION": lambda: bool(
        int(os.getenv("VLLM_DEEPEP_V2_ALLOW_MULTIPLE_REDUCTION", "0"))
    ),
    # The number of SMs/CUs to allocate for communication kernels when
    # running DBO; the rest will be allocated to compute.
    # Default: 20 on CUDA (SMs), 64 on ROCm (CUs).
    "VLLM_DBO_COMM_SMS": lambda: int(
        os.getenv(
            "VLLM_DBO_COMM_SMS",
            "64"
            if hasattr(__import__("torch").version, "hip")
            and __import__("torch").version.hip is not None
            else "20",
        )
    ),
    # Enable hardware SM partitioning via CUDA Green Contexts for DBO and
    # RDMA comm/compute overlap (opt-in; fails open to standard streams).
    "VLLM_DBO_GREEN_CTX": lambda: bool(int(os.getenv("VLLM_DBO_GREEN_CTX", "0"))),
    # Optional explicit SM count (e.g. 16, 24, 32, 48, 64, 80) or fractional
    # share in (0, 1) (e.g. 0.15, 0.25) reserved for the communication Green
    # Context when VLLM_DBO_GREEN_CTX=1 (hardware-aligned via
    # cuDevSmResourceSplitByCount). Set to 0 to disable.
    "VLLM_COMM_GREEN_CTX_SMS": _parse_comm_green_ctx_sms,
    # Enable max_autotune & coordinate_descent_tuning in inductor_config
    # to compile static shapes passed from compile_sizes in compilation_config
    # If set to 1, enable max_autotune; By default, this is enabled (1)
    "VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE": lambda: bool(
        int(os.getenv("VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE", "1"))
    ),
    # If set to 1, enable coordinate_descent_tuning;
    # By default, this is enabled (1)
    "VLLM_ENABLE_INDUCTOR_COORDINATE_DESCENT_TUNING": lambda: bool(
        int(os.getenv("VLLM_ENABLE_INDUCTOR_COORDINATE_DESCENT_TUNING", "1"))
    ),
    # Flag to enable NCCL symmetric memory allocation and registration
    "VLLM_USE_NCCL_SYMM_MEM": lambda: bool(
        int(os.getenv("VLLM_USE_NCCL_SYMM_MEM", "0"))
    ),
    # NCCL header path
    "VLLM_NCCL_INCLUDE_PATH": lambda: os.environ.get("VLLM_NCCL_INCLUDE_PATH", None),
    # GC debug config
    # - VLLM_GC_DEBUG=0: disable GC debugger
    # - VLLM_GC_DEBUG=1: enable GC debugger with gc.collect elapsed times
    # - VLLM_GC_DEBUG='{"top_objects":5}': enable GC debugger with
    #                                      top 5 collected objects
    "VLLM_GC_DEBUG": lambda: os.getenv("VLLM_GC_DEBUG", ""),
    # Freeze the post-warmup heap and disable automatic generational GC in
    # GPU workers to prevent unsynchronized per-rank pauses across EP/DP ranks.
    "VLLM_WORKER_GC_FREEZE": lambda: bool(int(os.getenv("VLLM_WORKER_GC_FREEZE", "0"))),
    # Deterministic step interval for coordinated manual gc.collect() across
    # worker ranks when > 0 (implies VLLM_WORKER_GC_FREEZE behavior).
    "VLLM_WORKER_GC_INTERVAL_STEPS": lambda: int(
        os.getenv("VLLM_WORKER_GC_INTERVAL_STEPS", "0")
    ),
    # Debug workspace allocations.
    # logging of workspace resize operations.
    "VLLM_DEBUG_WORKSPACE": lambda: bool(int(os.getenv("VLLM_DEBUG_WORKSPACE", "0"))),
    # Disables parallel execution of shared_experts via separate cuda stream
    "VLLM_DISABLE_SHARED_EXPERTS_STREAM": lambda: bool(
        int(os.getenv("VLLM_DISABLE_SHARED_EXPERTS_STREAM", "0"))
    ),
    # During EP all-to-all dispatch and combine, prefetch the leading bytes of
    # the next MoE GEMM's weights into L2 from a side stream (SM90+).
    "VLLM_MOE_L2_PREFETCH": lambda: bool(int(os.getenv("VLLM_MOE_L2_PREFETCH", "0"))),
    # Emergency rollback for the DeepSeek-V4 NVIDIA MegaMoE path. By default,
    # DeepGEMM computes replicated FP8 shared experts in the same persistent
    # SM100 kernel as the routed FP4 experts.
    "VLLM_DISABLE_DSV4_MEGAMOE_SHARED_EXPERT_FUSION": lambda: bool(
        int(os.getenv("VLLM_DISABLE_DSV4_MEGAMOE_SHARED_EXPERT_FUSION", "0"))
    ),
    # Size cap for the lm_head skinny-GEMM (wvSplitK) weight guard: weights
    # larger than this skip the skinny path at 1 < n <= 5 (see
    # vllm.model_executor.layers.utils.lmhead_skinny_guard_permits).
    # wvSplitK's cost at n activation rows scales as ~n passes over the
    # weight, so once the weight exceeds the last-level (memory-side)
    # cache those extra passes are HBM round trips. 0 (the default)
    # derives the cap from that cache size once at first use (256 MiB on
    # MI355X, 128 MiB on MI300X-class parts), with a 256 MiB fallback
    # where the size cannot be read — see the guard for how it's read.
    # The portable device-properties API cannot be used: it exposes only
    # the far smaller L2 (4 MiB on gfx950), which would disable the
    # fastpath on every real lm_head shard. Set a value explicitly to
    # override the hardware-derived cap; set it very large (e.g. 2**60)
    # to disable the guard.
    "VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES": lambda: int(
        os.getenv("VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES", "0")
    ),
    # Limits when we run shared_experts in a separate stream.
    # We found out that for large batch sizes, the separate stream
    # execution is not beneficial (most likely because of the input clone)
    # TODO(alexm-redhat): Tune to be more dynamic based on GPU type
    "VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD": lambda: int(
        int(os.getenv("VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD", 256))
    ),
    # Token-count cutoff for multi-stream overlap of the attention input
    # GEMM with auxiliary GEMMs (e.g. fused_wqa_wkv overlapped with indexer
    # weights / kv-score projections in DeepSeek-V4). At or below this many
    # tokens the FP8 main GEMM has idle SMs to share with the bf16 aux GEMMs
    # and overlap is a 5-45% win; above it the FP8 GEMM saturates the device
    # and the cross-stream sync becomes pure overhead. Set to 0 to disable
    # the multi-stream path entirely. See #PR 41526 for the empirical result
    # for the default value of 1024 tokens.
    "VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD": lambda: int(
        os.getenv("VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD", "1024")
    ),
    # Cohere2 MoE runs the MLP/MoE of its parallel blocks on a side CUDA stream,
    # overlapping it with attention, for batches of at most this many tokens.
    # Larger batches and piecewise CUDA graphs (prefill / mixed batches) run
    # the MLP inline. Set to 0 to disable the dual stream.
    "VLLM_COHERE2_ATTN_MOE_DUAL_STREAM_TOKEN_THRESHOLD": lambda: int(
        os.getenv("VLLM_COHERE2_ATTN_MOE_DUAL_STREAM_TOKEN_THRESHOLD", "256")
    ),
    # Format for saving torch.compile cache artifacts
    # - "binary": saves as binary file
    #     Safe for multiple vllm serve processes accessing the same torch compile cache.
    # - "unpacked": saves as directory structure (for inspection/debugging)
    #     NOT multiprocess safe - race conditions may occur with multiple processes.
    #     Allows viewing and setting breakpoints in Inductor's code output files.
    "VLLM_COMPILE_CACHE_SAVE_FORMAT": env_with_choices(
        "VLLM_COMPILE_CACHE_SAVE_FORMAT", "binary", ["binary", "unpacked"]
    ),
    # Log model inspection after loading.
    # If enabled, logs a transformers-style hierarchical view of the model
    # with quantization methods and attention backends.
    "VLLM_LOG_MODEL_INSPECTION": lambda: bool(
        int(os.getenv("VLLM_LOG_MODEL_INSPECTION", "0"))
    ),
    # Debug logging for --enable-mfu-metrics
    "VLLM_DEBUG_MFU_METRICS": lambda: bool(
        int(os.getenv("VLLM_DEBUG_MFU_METRICS", "0"))
    ),
    # Disable using pytorch's pin memory for CPU offloading.
    "VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY": lambda: bool(
        int(os.getenv("VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY", "0"))
    ),
    # Disable using UVA (Unified Virtual Addressing) for CPU offloading.
    "VLLM_WEIGHT_OFFLOADING_DISABLE_UVA": lambda: bool(
        int(os.getenv("VLLM_WEIGHT_OFFLOADING_DISABLE_UVA", "0"))
    ),
    # How weight updates reload the model: "layerwise" rebuilds each layer
    # from the checkpoint tensors; "direct" writes them into the live
    # tensors and reruns post-load processing in place; "auto" reloads
    # directly with runtime weight updates where supported, else layerwise.
    "VLLM_RELOAD_MODE": env_with_choices(
        "VLLM_RELOAD_MODE", "auto", ["auto", "layerwise", "direct"]
    ),
    # Max descriptors per CPU-KV-offload batch-memcpy call. 0 = platform default
    # (ROCm chunks at 8192, since hipMemcpyBatchAsync faults above that on
    # rocm 7.14/7.15 when batch copy is optimized; CUDA uncapped). Set >0 to override.
    "VLLM_KV_OFFLOAD_MAX_BATCH_DESCRIPTORS": lambda: int(
        os.getenv("VLLM_KV_OFFLOAD_MAX_BATCH_DESCRIPTORS", "0")
    ),
    # On WSL2 with a compatible kernel (>= 4.19.121), pinned memory is
    # supported but disabled by default due to a small performance regression.
    # Set to 1 when pinned memory or UVA is required (e.g. CPU offloading
    # or v2 model runner).
    "VLLM_WSL2_ENABLE_PIN_MEMORY": lambda: bool(
        int(os.getenv("VLLM_WSL2_ENABLE_PIN_MEMORY", "0"))
    ),
    # Disable logging of vLLM logo at server startup time.
    "VLLM_DISABLE_LOG_LOGO": lambda: bool(int(os.getenv("VLLM_DISABLE_LOG_LOGO", "0"))),
    # Disable PDL for LoRA, as enabling PDL with LoRA on SM100 causes
    # Triton compilation to fail.
    "VLLM_LORA_DISABLE_PDL": lambda: bool(int(os.getenv("VLLM_LORA_DISABLE_PDL", "0"))),
    # Enable CUDA compatibility mode for datacenter GPUs with older
    # driver versions than the CUDA toolkit major version of vLLM.
    "VLLM_ENABLE_CUDA_COMPATIBILITY": lambda: (
        os.environ.get("VLLM_ENABLE_CUDA_COMPATIBILITY", "0").strip().lower()
        in ("1", "true")
    ),
    # Path to the CUDA compatibility libraries when CUDA compatibility is enabled.
    "VLLM_CUDA_COMPATIBILITY_PATH": lambda: os.environ.get(
        "VLLM_CUDA_COMPATIBILITY_PATH", None
    ),
    # Skip model name validation in OpenAI API requests.
    # When set to 1, any model name will be accepted in the 'model' field
    # of API requests. This is useful for proxy/gateway scenarios where
    # the actual model is served but different names may be used in requests.
    "VLLM_SKIP_MODEL_NAME_VALIDATION": lambda: (
        os.getenv("VLLM_SKIP_MODEL_NAME_VALIDATION", "0").strip().lower()
        in ("1", "true")
    ),
    # Whether it is a scale up launch engine for elastic EP,
    # Should only be set by EngineCoreClient.
    "VLLM_ELASTIC_EP_SCALE_UP_LAUNCH": lambda: bool(
        int(os.getenv("VLLM_ELASTIC_EP_SCALE_UP_LAUNCH", "0"))
    ),
    # Whether to wait for all requests to drain before sending the
    # scaling command in elastic EP.
    "VLLM_ELASTIC_EP_DRAIN_REQUESTS": lambda: bool(
        int(os.getenv("VLLM_ELASTIC_EP_DRAIN_REQUESTS", "0"))
    ),
    # If set to 1, enable CUDA graph memory estimation during memory profiling.
    # This profiles CUDA graph memory usage to provide more accurate KV cache
    # memory allocation. Enabled by default as of v0.21.0
    "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": lambda: bool(
        int(os.getenv("VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS", "1"))
    ),
    # whether use xpu specific sample kernel
    # Whether XPU attention takes an FP8 query. If unset, enabled on Xe3p
    # (native FP8) and disabled otherwise.
    "VLLM_XPU_SUPPORT_FP8_QUERY": lambda: (
        bool(int(os.environ["VLLM_XPU_SUPPORT_FP8_QUERY"]))
        if "VLLM_XPU_SUPPORT_FP8_QUERY" in os.environ
        else None
    ),
    "VLLM_XPU_USE_SAMPLER_KERNEL": lambda: bool(
        int(os.getenv("VLLM_XPU_USE_SAMPLER_KERNEL", "1"))
    ),
    # Kernel backend for INC weight-only intN (WNA16) linear layers on XPU.
    # "auto" keeps the default preference order (ARK when importable, else the
    # oneDNN w4a16 path). "ark" forces the auto_round_kernel backend, "w4a16"
    # forces oneDNN int4_gemm_w4a16, and "w4a8" additionally quantizes
    # activations to per-token int8 (int4_gemm_w4a8) for large token counts.
    # The two oneDNN backends are int4-only; ARK also serves int2.
    # Which one is fastest is device-dependent, so this is left as an opt-in.
    "VLLM_XPU_INC_WNA16_BACKEND": env_with_choices(
        "VLLM_XPU_INC_WNA16_BACKEND", "auto", ["auto", "ark", "w4a16", "w4a8"]
    ),
    # Enable simple KV offload.
    "VLLM_USE_SIMPLE_KV_OFFLOAD": lambda: bool(
        int(os.getenv("VLLM_USE_SIMPLE_KV_OFFLOAD", "0"))
    ),
    # Direct DCP ops default on when applicable. Set to 1 to bypass feature
    # heuristics (but not topology safety), or 0 to disable.
    "VLLM_USE_DIRECT_DCP_A2A": lambda: maybe_convert_bool(
        os.getenv("VLLM_USE_DIRECT_DCP_A2A")
    ),
    "VLLM_USE_DIRECT_DCP_Q_GATHER": lambda: maybe_convert_bool(
        os.getenv("VLLM_USE_DIRECT_DCP_Q_GATHER")
    ),
    "VLLM_USE_DIRECT_DCP_KV_GATHER": lambda: maybe_convert_bool(
        os.getenv("VLLM_USE_DIRECT_DCP_KV_GATHER")
    ),
    # Whether to enable dual cuda streams for LoRA computation
    # (used by both BaseLinearLayerWithLoRA and FusedMoEWithLoRA to
    # overlap the base layer compute with the LoRA fast path).
    "VLLM_LORA_ENABLE_DUAL_STREAM": lambda: bool(
        int(os.getenv("VLLM_LORA_ENABLE_DUAL_STREAM", "0"))
    ),
    # If set to 1, use Python spinloop extension to poll in a more efficient
    # way when using the mp backend.
    "VLLM_USE_SPINLOOP_EXT": lambda: bool(int(os.getenv("VLLM_USE_SPINLOOP_EXT", "0"))),
    # Comma-separated GPU_BDF=NIC_BDF pairs for RDMA NIC selection; a GPU
    # listed more than once gets all of its NICs.
    # Must be set together with VLLM_NIC_SELECTION_VARS.
    "VLLM_GPU_NIC_PCIE_MAPPING": lambda: os.getenv("VLLM_GPU_NIC_PCIE_MAPPING", ""),
    # Comma-separated list of env vars to set from the GPU-NIC mapping.
    # Each entry is VAR_NAME or VAR_NAME:<suffix> (suffix appended to
    # RDMA device name). Must be set together with VLLM_GPU_NIC_PCIE_MAPPING.
    "VLLM_NIC_SELECTION_VARS": lambda: os.getenv("VLLM_NIC_SELECTION_VARS", ""),
    # Optional RDMA endpoint overrides for weight-cache cross-node Mooncake
    # seeding. HOST accepts a single IP/hostname, a comma/semicolon-separated
    # per-GPU list, or gpu_id=host pairs; DEVICE accepts a single/comma-joined
    # RDMA device list, semicolon-separated per-GPU entries, or gpu_id=dev pairs.
    "VLLM_WEIGHT_CACHE_RDMA_HOST": lambda: os.getenv(
        "VLLM_WEIGHT_CACHE_RDMA_HOST", None
    ),
    "VLLM_WEIGHT_CACHE_RDMA_DEVICE": lambda: os.getenv(
        "VLLM_WEIGHT_CACHE_RDMA_DEVICE", None
    ),
    "VLLM_WEIGHT_CACHE_RDMA_PROTOCOL": lambda: os.getenv(
        "VLLM_WEIGHT_CACHE_RDMA_PROTOCOL", None
    ),
    # If set to 1, enable the HPC fused kernels (requires the hpc package
    # (.so) and an sm100/sm103 device). Covers:
    #   * the HY V4 iHC ops -- each of the eager HYV4HCPreLayer /
    #     HYV4HCPostLayer / HYV4HCHeadLayer bodies becomes one kernel launch;
    #   * the gated-MLA output gating (attn_out * sigmoid(gate projection)),
    #     fused into gated_mla_gemm; elementwise gating only.
    # Each op additionally checks its own shape / dtype constraints and falls
    # back to the eager path when they do not hold.
    "VLLM_ENABLE_HPC_OPS": lambda: bool(int(os.getenv("VLLM_ENABLE_HPC_OPS", "0"))),
    # Whether to skip version suffix when building package
    "VLLM_SKIP_VERSION_SUFFIX": lambda: bool(
        int(os.getenv("VLLM_SKIP_VERSION_SUFFIX", "0"))
    ),
    # Logging level for request JSON body.
    "VLLM_REQUEST_BODY_LOG_LEVEL": lambda: os.getenv(
        "VLLM_REQUEST_BODY_LOG_LEVEL", "DEBUG"
    ).upper(),
    # Opt-in GPU suffix-copy hybrid overlay for DSpark speculative decoding.
    # Set VLLM_DSPARK_SUFFIX_MIN_N >= 2 (e.g. 8) to enable. 0 disables it.
    "VLLM_DSPARK_SUFFIX_MIN_N": lambda: int(os.getenv("VLLM_DSPARK_SUFFIX_MIN_N", "0")),
    "VLLM_DSPARK_SUFFIX_MAX_N": lambda: int(
        os.getenv("VLLM_DSPARK_SUFFIX_MAX_N", "16")
    ),
    "VLLM_DSPARK_SUFFIX_MAX_WINDOW": lambda: int(
        os.getenv("VLLM_DSPARK_SUFFIX_MAX_WINDOW", "131072")
    ),
    # Max active requests eligible for the all-matched DSpark query-skip fast path.
    # Default 0 keeps the proposal path 100% free of CPU-GPU synchronization
    # (on fast CUDA-graphed DSpark drafters, a D2H .item() sync stalls async MRV2
    # pipelining by ~1 ms/step, outweighing the skipped query forward).
    "VLLM_DSPARK_SUFFIX_SKIP_MAX_REQS": lambda: int(
        os.getenv("VLLM_DSPARK_SUFFIX_SKIP_MAX_REQS", "0")
    ),
    # Kimi-K3.1 ROCm unified stack switches (amd_kernels, SP prefill, DSA multistream).
    "VLLM_K3_FUSED_INDEXER_PREP": lambda: bool(
        int(os.getenv("VLLM_K3_FUSED_INDEXER_PREP", "1"))
    ),
    "VLLM_K3_KDA_FB_STRIDED": lambda: bool(
        int(os.getenv("VLLM_K3_KDA_FB_STRIDED", "1"))
    ),
    "VLLM_K3_LATENT_NORM_UP_PROJ": lambda: bool(
        int(os.getenv("VLLM_K3_LATENT_NORM_UP_PROJ", "1"))
    ),
    "VLLM_K3_SP_PREFILL": lambda: bool(int(os.getenv("VLLM_K3_SP_PREFILL", "0"))),
    "VLLM_K3_SP_PREFILL_MIN_TOKENS": lambda: int(
        os.getenv("VLLM_K3_SP_PREFILL_MIN_TOKENS", "4096")
    ),
    "VLLM_K3_SP_PREFILL_OPT_BARRIERS": lambda: bool(
        int(os.getenv("VLLM_K3_SP_PREFILL_OPT_BARRIERS", "1"))
    ),
    "VLLM_ROCM_DSA_MULTISTREAM": lambda: (
        os.getenv("VLLM_ROCM_DSA_MULTISTREAM", "0").lower() in ("true", "1")
    ),
    # Overlap Kimi-K3.1 amd_kernels router_fused_e896 on aux_stream with
    # bf16_latent_down_mxfp4_quant on the main stream (chaining shared_experts
    # right after the router on aux_stream with a single fork).
    "VLLM_KIMI_K3_ROUTER_OVERLAP_STREAM": lambda: (
        os.getenv("VLLM_KIMI_K3_ROUTER_OVERLAP_STREAM", "0").lower() in ("true", "1")
    ),
    "VLLM_DCP_MIXED_PREFILL_GATHER": lambda: bool(
        int(os.getenv("VLLM_DCP_MIXED_PREFILL_GATHER", "1"))
    ),
    # Cap initial pre-allocation of the shared DCP prefill KV and Indexer KV
    # gather workspaces (`_DCPGatherWorkspace` / `IndexerDCPGatherWorkspace`)
    # in global tokens (default 262144; 0 disables the cap and pre-allocates
    # for the full `max_model_len`). Requests longer than this cap still work:
    # both workspaces grow on demand via `ensure_capacity()` / `get_slot()`.
    "VLLM_DCP_GATHER_MAX_TOKENS": lambda: int(
        os.getenv("VLLM_DCP_GATHER_MAX_TOKENS", "262144")
    ),
    # Settle async scheduling steps that launch SimpleCPUOffloadConnector H2D
    # KV loads before scheduling the next step (opt-in; default off because
    # high CPU-hit C=64 AgentX regresses TPOT +1.0ms under async bubbles).
    "VLLM_SIMPLE_CPU_OFFLOAD_SETTLE_LOAD_STEPS": lambda: (
        os.getenv("VLLM_SIMPLE_CPU_OFFLOAD_SETTLE_LOAD_STEPS", "0").lower()
        in ("true", "1")
    ),
    # Under DP > 1 lockstep execution, settling a step early whenever any rank
    # launches async KV loads drains the cluster's async pipeline and stalls
    # all DP peers on every arrival. Default off for DP > 1; set 1 to re-enable.
    "VLLM_DP_SETTLE_KV_LOAD_STEPS": lambda: (
        os.getenv("VLLM_DP_SETTLE_KV_LOAD_STEPS", "0").lower() in ("true", "1")
    ),
    # DeepSeek-V4.1 encoder-only Decode boundary-replay coalescing cadence K
    # (>= 1; 1 disables). Under DP > 1, all ranks align boundary-replay steps
    # to lockstep `step_counter % K == 0` (immediate when no decode is running),
    # keeping intermediate steps on pure-decode FULL CUDA graphs while allowing
    # background NIXL KV loads to continue on every step.
    "VLLM_DSV41_BOUNDARY_REPLAY_COALESCE_STEPS": lambda: max(
        1, int(os.getenv("VLLM_DSV41_BOUNDARY_REPLAY_COALESCE_STEPS", "1"))
    ),
    # Optional ready-queue high-watermark bypass for boundary-replay coalescing
    # (0 disables unilateral per-rank escape so DP ranks stay strictly aligned).
    "VLLM_DSV41_BOUNDARY_REPLAY_COALESCE_MAX_QUEUE": lambda: max(
        0, int(os.getenv("VLLM_DSV41_BOUNDARY_REPLAY_COALESCE_MAX_QUEUE", "0"))
    ),
    # Soft per-step boundary replay token cap per DP rank during co-running
    # decode (0 disables; e.g. 128 limits steady-state replay to 1 req/rank to
    # bound cross-rank CAKE/Indexer skew and hot-expert bursts while
    # auto-escalating above VLLM_DSV41_BOUNDARY_REPLAY_ESCALATE_QUEUE).
    "VLLM_DSV41_BOUNDARY_REPLAY_SOFT_MAX_TOKENS": lambda: max(
        0, int(os.getenv("VLLM_DSV41_BOUNDARY_REPLAY_SOFT_MAX_TOKENS", "0"))
    ),
    # Ready boundary-replay queue watermark at which SOFT_MAX_TOKENS escalates
    # toward the hard replay budget to preserve steady-state admission rate.
    "VLLM_DSV41_BOUNDARY_REPLAY_ESCALATE_QUEUE": lambda: max(
        1, int(os.getenv("VLLM_DSV41_BOUNDARY_REPLAY_ESCALATE_QUEUE", "3"))
    ),
    # Incremental replay tokens added per ready request at/above ESCALATE_QUEUE.
    "VLLM_DSV41_BOUNDARY_REPLAY_ESCALATE_STEP_TOKENS": lambda: max(
        1, int(os.getenv("VLLM_DSV41_BOUNDARY_REPLAY_ESCALATE_STEP_TOKENS", "128"))
    ),
    # When enabled, avoid splitting a waiting boundary-replay request into
    # partial chunks across consecutive steps when residual step budget is
    # smaller than its remaining boundary replay window (and the window fits
    # within a full step replay budget).
    "VLLM_DSV41_BOUNDARY_REPLAY_WHOLE_REQUEST": lambda: (
        os.getenv("VLLM_DSV41_BOUNDARY_REPLAY_WHOLE_REQUEST", "0").lower()
        in ("true", "1")
    ),
    # Merge dense 32/64-token CUDA Graph capture buckets (416..896) into
    # boundary decoder capture sizes to eliminate coarse over-padding jumps.
    "VLLM_DSV41_BOUNDARY_DECODER_DENSE_CG_SIZES": lambda: (
        os.getenv("VLLM_DSV41_BOUNDARY_DECODER_DENSE_CG_SIZES", "0").lower()
        in ("true", "1")
    ),
    # On TP=1 non-SP FlashInfer RDMA EP, pad each DP rank's L20..39 boundary
    # decoder subgraph to its local token count rather than DP-max, eliminating
    # padding compute on low-replay ranks during skewed boundary-replay steps.
    "VLLM_DSV41_BOUNDARY_DECODER_LOCAL_PAD": lambda: (
        os.getenv("VLLM_DSV41_BOUNDARY_DECODER_LOCAL_PAD", "0").lower() in ("true", "1")
    ),
    # Deprioritize superseded ancestor SSM states along single-session chains
    # in SimpleCPUOffloadScheduler to avoid evicting active session tails.
    "VLLM_CPU_OFFLOAD_DEPRIORITIZE_SUPERSEDED_SSM": lambda: (
        os.getenv("VLLM_CPU_OFFLOAD_DEPRIORITIZE_SUPERSEDED_SSM", "1").lower()
        in ("true", "1")
    ),
}


# --8<-- [end:env-vars-definition]


def __getattr__(name: str):
    """Gets environment variables lazily.

    NOTE: After enable_envs_cache() invocation (which triggered after service
    initialization), all environment variables will be cached.
    """
    if name in environment_variables:
        return environment_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _is_envs_cache_enabled() -> bool:
    """Checked if __getattr__ is wrapped with functools.cache."""
    global __getattr__
    return hasattr(__getattr__, "cache_clear")


def enable_envs_cache() -> None:
    """Enables caching of environment variables. This is useful for performance
    reasons, as it avoids the need to re-evaluate environment variables on
    every call.

    NOTE: Currently, it's invoked after service initialization to reduce
    runtime overhead. This also means that environment variables should NOT
    be updated after the service is initialized.
    """
    if _is_envs_cache_enabled():
        # Avoid wrapping functools.cache multiple times
        return
    # Tag __getattr__ with functools.cache
    global __getattr__
    __getattr__ = functools.cache(__getattr__)

    # Cache all environment variables
    for key in environment_variables:
        __getattr__(key)


def disable_envs_cache() -> None:
    """Resets the environment variables cache. It could be used to isolate environments
    between unit tests.
    """
    global __getattr__
    # If __getattr__ is wrapped by functions.cache, unwrap the caching layer.
    if _is_envs_cache_enabled():
        assert hasattr(__getattr__, "__wrapped__")
        __getattr__ = __getattr__.__wrapped__


def __dir__():
    return list(environment_variables.keys())


def is_set(name: str):
    """Check if an environment variable is explicitly set."""
    if name in environment_variables:
        return name in os.environ
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def compile_factors() -> dict[str, object]:
    """Return env vars used for torch.compile cache keys.

    Start with every known vLLM env var; drop entries in `ignored_factors`;
    hash everything else. This keeps the cache key aligned across workers."""
    ignored_factors: set[str] = {
        "MAX_JOBS",
        "VLLM_PP_TRANSPORT",
        "VLLM_TRITON_JIT_WARMUP_NUM_THREADS",
        "VLLM_RPC_BASE_PATH",
        "VLLM_USE_MODELSCOPE",
        "VLLM_RINGBUFFER_WARNING_INTERVAL",
        "VLLM_DEBUG_DUMP_PATH",
        "VLLM_PORT",
        "VLLM_CACHE_ROOT",
        # Runtime memory-plan persistence; does not affect compiled graphs.
        "VLLM_ENABLE_STARTUP_PLAN",
        # Location-only derived paths: where a cache/config directory lives
        # cannot affect compiled artifacts, and hashing them means relocating
        # HOME or the XDG roots silently invalidates every compile cache
        # (VLLM_CACHE_ROOT above and VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR below
        # are already ignored for the same reason).
        "VLLM_XLA_CACHE_PATH",
        "VLLM_CONFIG_ROOT",
        "LD_LIBRARY_PATH",
        "VLLM_SERVER_DEV_MODE",
        "VLLM_DP_MASTER_IP",
        "VLLM_DP_MASTER_PORT",
        "VLLM_NIXL_SIDE_CHANNEL_HOST",
        # KV transfer runtime settings: connector endpoints, NICs, ports,
        # timeouts, threads and logging change neither compiled graphs nor
        # processed weights, and weight snapshots key on these factors too.
        "VLLM_NIXL_SIDE_CHANNEL_PORT",
        "VLLM_GPU_NIC_PCIE_MAPPING",
        "VLLM_NIC_SELECTION_VARS",
        "VLLM_P2P_SIDE_CHANNEL_HOST",
        "VLLM_P2P_SIDE_CHANNEL_PORT",
        "VLLM_P2P_MAX_PEERS",
        "VLLM_P2P_HANDSHAKE_TIMEOUT_S",
        "VLLM_P2P_IDLE_TIMEOUT_S",
        "VLLM_P2P_TRANSFER_STALL_TIMEOUT_S",
        "MOONCAKE_REQUESTER_LOCAL_HOSTNAME",
        "MOONCAKE_PREFERRED_SEGMENT",
        "VLLM_MOONCAKE_BOOTSTRAP_PORT",
        "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT",
        "VLLM_MOONCAKE_CONNECTOR_TIMEOUT",
        "VLLM_MOONCAKE_LOAD_RECV_THREADS",
        "VLLM_MOONCAKE_DISK_STAGING_USABLE_RATIO",
        "VLLM_MOONCAKE_STORE_SELECTIVE_LEASE",
        "VLLM_MOONCAKE_STORE_TIER_LOG",
        "VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES",
        "VLLM_KV_OFFLOAD_MAX_BATCH_DESCRIPTORS",
        "VLLM_ENGINE_READY_TIMEOUT_S",
        "VLLM_RANDOMIZE_DP_DUMMY_INPUTS",
        "VLLM_MODEL_REDIRECT_PATH",
        "VLLM_HOST_IP",
        "VLLM_RAY_BUNDLE_INDICES",
        "VLLM_CHAT_TEMPLATE_FUEL",
        "VLLM_ELASTIC_EP_SCALE_UP_LAUNCH",
        "VLLM_FORCE_AOT_LOAD",
        "S3_ACCESS_KEY_ID",
        "S3_SECRET_ACCESS_KEY",
        "S3_ENDPOINT_URL",
        # Azure Blob connection settings and credentials are frontend-only.
        "AZURE_STORAGE_CONNECTION_STRING",
        "AZURE_STORAGE_ACCOUNT_NAME",
        "AZURE_STORAGE_ENDPOINT_SUFFIX",
        "AZURE_STORAGE_SAS_TOKEN",
        "AZURE_STORAGE_ACCOUNT_KEY",
        # Credential; never affects compiled artifacts and must not be
        # persisted in cache_key_factors.json.
        "VLLM_API_KEY",
        "VLLM_USAGE_STATS_SERVER",
        "VLLM_NO_USAGE_STATS",
        "VLLM_DO_NOT_TRACK",
        "VLLM_LOGGING_LEVEL",
        "VLLM_LOGGING_PREFIX",
        "VLLM_LOGGING_STREAM",
        "VLLM_LOGGING_CONFIG_PATH",
        "VLLM_LOGGING_COLOR",
        "VLLM_LOG_STATS_INTERVAL",
        "VLLM_DEBUG_LOG_API_SERVER_RESPONSE",
        "VLLM_TUNED_CONFIG_FOLDER",
        "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR",
        "VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS",
        "VLLM_HTTP_TIMEOUT_KEEP_ALIVE",
        "VLLM_HTTP_MAX_REQUEST_BODY_SIZE",
        "VLLM_MAX_TOKENIZE_TOKENS",
        "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS",
        "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS",
        "VLLM_KEEP_ALIVE_ON_ENGINE_DEATH",
        "VLLM_IMAGE_FETCH_TIMEOUT",
        "VLLM_VIDEO_FETCH_TIMEOUT",
        "VLLM_AUDIO_FETCH_TIMEOUT",
        "VLLM_MEDIA_CACHE",
        "VLLM_MEDIA_CACHE_MAX_SIZE_MB",
        "VLLM_MEDIA_CACHE_TTL_HOURS",
        "VLLM_MEDIA_FETCH_MAX_RETRIES",
        "VLLM_MEDIA_URL_ALLOW_REDIRECTS",
        "VLLM_MEDIA_LOADING_THREAD_COUNT",
        "VLLM_MAX_AUDIO_CLIP_FILESIZE_MB",
        "VLLM_MAX_AUDIO_DECODE_DURATION_S",
        "VLLM_MAX_AUDIO_DECODE_BYTES",
        "VLLM_MAX_AUDIO_PREPROCESS_WORKERS",
        "VLLM_MAX_EMBED_DECODE_BYTES",
        "VLLM_MAX_IMAGE_PIXELS",
        "VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB",
        "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES",
        "VLLM_MAX_MEDIA_PREPROCESSING_BYTES",
        "VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB",
        "VLLM_VIDEO_LOADER_BACKEND",
        "VLLM_MEDIA_CONNECTOR",
        "VLLM_OBJECT_STORAGE_SHM_BUFFER_NAME",
        "VLLM_ASSETS_CACHE",
        "VLLM_ASSETS_CACHE_MODEL_CLEAN",
        "VLLM_WORKER_MULTIPROC_METHOD",
        "VLLM_ENABLE_V1_MULTIPROCESSING",
        "VLLM_V1_OUTPUT_PROC_CHUNK_SIZE",
        "VLLM_CPU_KVCACHE_SPACE",
        "VLLM_ZENTORCH_WEIGHT_PREPACK",
        "VLLM_TEST_FORCE_LOAD_FORMAT",
        "VLLM_RELOAD_MODE",
        "VLLM_ENABLE_CUDA_COMPATIBILITY",
        "VLLM_CUDA_COMPATIBILITY_PATH",
        "VLLM_SKIP_MODEL_NAME_VALIDATION",
        "LOCAL_RANK",
        "CUDA_VISIBLE_DEVICES",
        "NO_COLOR",
        "VLLM_SKIP_VERSION_SUFFIX",
        # Install-time switches, like VLLM_SKIP_VERSION_SUFFIX above.
        "VLLM_USE_PRECOMPILED",
        "VLLM_USE_PRECOMPILED_RUST",
        "VLLM_SKIP_PRECOMPILED_VERSION_SUFFIX",
        # Frontend selection: the Python and Rust frontends drive the same
        # engine graphs.
        "VLLM_USE_RUST_FRONTEND",
        "VLLM_USE_RUST_BENCH",
        "VLLM_RUST_FRONTEND_PATH",
        "FORCE_COLOR",
        "VLLM_REQUEST_BODY_LOG_LEVEL",
        # Where Engram host tables live; the GPU views and graphs are the same.
        "VLLM_ROCM_ENGRAM_HIP_VMM",
        # Runtime-only host/platform probes, library locations, diagnostics, and
        # loader I/O knobs: change neither compiled graphs nor processed weights.
        "VLLM_CONFIDENTIAL_COMPUTE",
        "VLLM_WSL2_ENABLE_PIN_MEMORY",
        "VLLM_LOOPBACK_IP",
        "VLLM_NCCL_SO_PATH",
        "VLLM_NCCL_INCLUDE_PATH",
        "VLLM_PROCESS_NAME_PREFIX",
        "VLLM_LOG_MODEL_INSPECTION",
        "VLLM_GC_DEBUG",
        "VLLM_ENABLE_CUDAGRAPH_GC",
        "VLLM_GPU_SYNC_CHECK",
        "VLLM_FASTSAFETENSORS_QUEUE_SIZE",
        # Capture warmup frequency does not change the compiled model.
        "VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME",
    }

    # The fork's env vars are declared one by one in `vllm.envs_compile_factors`.
    from vllm.envs_compile_factors import COMPILE_FACTORS, NOT_COMPILE_FACTORS

    ignored_factors |= NOT_COMPILE_FACTORS.keys()

    from vllm.config.utils import normalize_value

    factors: dict[str, object] = {}
    for factor, getter in environment_variables.items():
        if factor in ignored_factors:
            continue

        try:
            raw = getter()
        except Exception as exc:  # pragma: no cover - defensive logging
            logger.warning(
                "Skipping environment variable %s while hashing compile factors: %s",
                factor,
                exc,
            )
            continue

        factors[factor] = normalize_value(raw)

    # Compile factors the fork reads without registering them above.
    for factor in COMPILE_FACTORS:
        if factor not in environment_variables:
            factors[factor] = normalize_value(os.getenv(factor))

    ray_noset_env_vars = [
        # Refer to
        # https://github.com/ray-project/ray/blob/c584b1ea97b00793d1def71eaf81537d70efba42/python/ray/_private/accelerators/nvidia_gpu.py#L11
        # https://github.com/ray-project/ray/blob/c584b1ea97b00793d1def71eaf81537d70efba42/python/ray/_private/accelerators/amd_gpu.py#L11
        # https://github.com/ray-project/ray/blob/b97d21dab233c2bd8ed7db749a82a1e594222b5c/python/ray/_private/accelerators/amd_gpu.py#L10
        # https://github.com/ray-project/ray/blob/c584b1ea97b00793d1def71eaf81537d70efba42/python/ray/_private/accelerators/npu.py#L12
        # https://github.com/ray-project/ray/blob/c584b1ea97b00793d1def71eaf81537d70efba42/python/ray/_private/accelerators/hpu.py#L12
        # https://github.com/ray-project/ray/blob/c584b1ea97b00793d1def71eaf81537d70efba42/python/ray/_private/accelerators/neuron.py#L14
        # https://github.com/ray-project/ray/blob/c584b1ea97b00793d1def71eaf81537d70efba42/python/ray/_private/accelerators/tpu.py#L38
        # https://github.com/ray-project/ray/blob/c584b1ea97b00793d1def71eaf81537d70efba42/python/ray/_private/accelerators/intel_gpu.py#L10
        # https://github.com/ray-project/ray/blob/c584b1ea97b00793d1def71eaf81537d70efba42/python/ray/_private/accelerators/rbln.py#L10
        "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES",
        "RAY_EXPERIMENTAL_NOSET_ROCR_VISIBLE_DEVICES",
        "RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES",
        "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES",
        "RAY_EXPERIMENTAL_NOSET_HABANA_VISIBLE_MODULES",
        "RAY_EXPERIMENTAL_NOSET_NEURON_RT_VISIBLE_CORES",
        "RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS",
        "RAY_EXPERIMENTAL_NOSET_ONEAPI_DEVICE_SELECTOR",
        "RAY_EXPERIMENTAL_NOSET_RBLN_RT_VISIBLE_DEVICES",
    ]

    for var in ray_noset_env_vars:
        factors[var] = normalize_value(os.getenv(var))

    return factors
