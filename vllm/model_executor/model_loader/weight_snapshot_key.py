# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Identity of the processed weights a snapshot holds.

The identity covers the checkpoint, the configuration fields that shape the
weights and the buffers saved with them, the environment variables the
weight code reads, and the code that builds and processes the weights.
Serving settings (KV transfer, scheduling policy, frontend, compilation,
observability, ports) stay out, so every deployment of one model build shares
its snapshots.
"""

import functools
import hashlib
import importlib.metadata
import json
import os
from contextlib import suppress
from pathlib import Path
from typing import Any

import regex as re
import torch

import vllm
import vllm.envs as envs
from vllm.config import ModelConfig, VllmConfig
from vllm.config.utils import hash_factors, normalize_value
from vllm.platforms import current_platform

VERSION = 9
# Compile factors of each config that shape the processed weights.
_MODEL_FIELDS = (
    "hf_config",
    "dtype",
    "quantization",
    "quantization_config",
    "model_impl",
    "model_class_overrides",
    "runner",
    "language_model_only",
    "word_embeddings_untied_by_checkpoint",
    "max_model_len",
)
_PARALLEL_FIELDS = (
    "tensor_parallel_size",
    "pipeline_parallel_size",
    "data_parallel_size",
    "decode_context_parallel_size",
    "prefill_context_parallel_size",
    "dcp_q_replicate",
    "enable_expert_parallel",
    "expert_placement_strategy",
    "enable_eplb",
    "enable_ep_weight_filter",
    "all2all_backend",
    "enable_hc_sp",
)
# Kernel selections can change how weights are prepared; these fields only
# tune kernels or runtime communication wire codecs at run time.
_KERNEL_RUNTIME_FIELDS = (
    "ir_op_priority",
    "pcie_ipc_rs_codec",
    "token_parallel_row_codec",
    "deepep_v2_do_expand",
    "deepep_v2_do_cpu_sync",
)
_ATTENTION_RUNTIME_FIELDS = (
    "flash_attn_max_num_splits_for_cuda_graph",
    "tq_max_kv_splits_for_cuda_graph",
    "tokenspeed_mla_min_split_kv",
    "sparse_mla_prefill_workspace_factor",
    "sparse_mla_shard_q_min_tokens",
    "flex_attn_block_m",
    "flex_attn_block_n",
    "flex_attn_q_block_size",
    "flex_attn_kv_block_size",
)
# vLLM sources that build modules and prepare weights, relative to the package.
# Pure runtime attention backends, kernel utilities, warmup scripts, and
# snapshot plumbing are intentionally excluded so runtime/JIT fixes do not
# invalidate populated disk or VRAM weight snapshots.
_CODE_SCOPE = (
    "model_executor",
    "models",
    "kernels",
    "platforms",
    "_custom_ops.py",
    "scalar_type.py",
)
_EXCLUDED_CODE_PREFIXES = (
    "model_executor/warmup/",
    "model_executor/model_loader/weight_snapshot",
    "model_executor/model_loader/vram_weight_holder.py",
)
_VLLM_ENV = re.compile(r"\b(VLLM_[A-Z0-9_]+)\b")
_RAW_ENV = re.compile(
    r"""(?:environ\.get|getenv|environ\.setdefault)\(\s*["']([A-Z][A-Z0-9_]*)["']"""
    r"""|environ\[\s*["']([A-Z][A-Z0-9_]*)["']\s*\]"""
)
# Strict allowlist of environment variables that genuinely alter saved weight
# tensors, shapes, dtypes, layouts, packing, sharding, quantization, or
# exported model attributes.
#
# Everything outside this allowlist (all runtime/comm/transport/DMA/IPC/overlap/
# scheduler/profiler/warmup/autotune/diagnostic flags, including future flags)
# is automatically excluded from snapshot identity and stripped by
# `orthogonal_env_normalized_identity()` when matching legacy manifests.
#
# Escape hatch: set `VLLM_WEIGHT_SNAPSHOT_EXTRA_ENV_KEYS=FOO,BAR` to include
# additional experimental weight-shaping flags without editing this file.
WEIGHT_SHAPING_ENV_ALLOWLIST: frozenset[str] = frozenset(
    {
        # --- Humming MoE & linear weight layout, packing, padding & quant ---
        # Pair-interleaves gate/up w13 weights and scales for fused epilogue.
        "VLLM_HUMMING_FUSED_W13_SILU_MXFP8",
        "VLLM_HUMMING_INDEXED_FUSED_W13_SILU_MXFP8",
        # Pads W2 K-dim to 32-multiple (e.g. K=288) instead of 64-multiple.
        "VLLM_HUMMING_W2_EXACT_PAD_K",
        # Rounds/pads Humming MoE hidden & intermediate N/K dimensions.
        "VLLM_HUMMING_MOE_PAD_N",
        # Overrides Humming weight/input quantization schemas at load time.
        "VLLM_HUMMING_INPUT_QUANT_CONFIG",
        "VLLM_HUMMING_ONLINE_QUANT_CONFIG",
        # Disables w13 pair-interleaving and alters Humming weight prep.
        "VLLM_HUMMING_USE_F16_ACCUM",
        # Selects Humming MoE GEMM layout (indexed vs grouped_*), gating w13
        # pair-interleaving and padding.
        "VLLM_HUMMING_MOE_GEMM_TYPE",
        # --- Kimi-K3 / DeepSeek-V4(.1) / DSpark / Step5 sharding & quant ---
        # TP-shards vs replicates SP shared-expert weights.
        "VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT",
        "VLLM_STEP5_SHARD_SP_SHARED_EXPERT",
        # TP row-splits + online-MXFP8-quantizes Kimi-K3 DSpark context proj.
        "VLLM_KIMI_K3_DSPARK_TP_MXFP8",
        # Builds & stores MXFP8 W_UK_T_mxfp8 / W_UV_mxfp8 BMM weight tensors.
        "VLLM_KIMI_K3_MLA_BMM_MXFP8",
        # Raw switch toggling sharded vs replicated DSpark Markov buffers.
        "VLLM_K3_SHARDED_MARKOV",
        # Shards DeepSeek-V4.1 Engram wkv projection weights across TP ranks.
        "VLLM_DSV41_ENGRAM_SHARD_WKV",
        # Changes whether early DSV4.1 decoder layers hold full vs TP weights.
        "VLLM_DSV41_TOKEN_PARALLEL",
        # Selects SM12x MXFP8 KV record / sparse MLA scale setup.
        "VLLM_DSV41_MXFP8_KV",
        # Post-load bf16 vs per-row fp8 quantization of DSpark markov_w2.
        "VLLM_DSPARK_MARKOV_W2_QUANT",
        # Skips _markov_w2_fp8 creation and alters vocab-sharded DSpark state.
        "VLLM_DSPARK_VOCAB_SHARDED_VERIFY",
        # Merges vs separates shared-expert weights into DeepGemmMegaMoEExperts.
        "VLLM_DISABLE_DSV4_MEGAMOE_SHARED_EXPERT_FUSION",
        # Builds embed_tokens with disable_tp=True (full [V, H] vs [V/TP, H]).
        "VLLM_REPLICATE_EMBED",
        # Changes MLA Q-projection weight sharding under DCP.
        "VLLM_DCP_Q_REPLICATE",
        # Enables SM120 V-first DCP combine, registering `W_UV_dcp` parameters
        # on MLA layers in `KimiK3MLA.process_weights_after_loading()`.
        "VLLM_SM120_DCP_V_FIRST_AGRS",
        # Changes layer assignment per pipeline stage.
        "VLLM_PP_LAYER_PARTITION",
        # --- CUDA / SM120 / FlashInfer / DeepGEMM / Quant & Kernel selection ---
        # Mode 1/3 allocates transposed contiguous layer._weight_t [K, N].
        "VLLM_SM120_BF16_LMHEAD",
        # Replaces untied lm_head.weight storage with transposed NN view.
        "VLLM_SM120_BF16_LMHEAD_REPLACE_WEIGHT",
        # Frees full expert weight storage after localization sharding (note:
        # VLLM_FLASHINFER_CUTEDSL_MOE_LOCALIZE_MEMSET_OVERLAP only passes a
        # runtime CUDA stream and does NOT alter saved weights).
        "VLLM_FLASHINFER_CUTEDSL_MOE_LOCALIZE_FREE_FULL_WEIGHTS",
        # Preprocesses & rebinds MoE weights into TransformedCakeMegaWeights.
        "VLLM_FLASHINFER_MOE_EP_NOSYNC_UNIFIED",
        # Online-requantizes block-FP8 routed experts to MXFP4 at load time.
        "VLLM_FP8_MOE_REQUANT",
        "VLLM_FP8_MOE_REQUANT_ACT",
        # Dequantizes MXFP4/MXFP8 emulation weights to BF16/FP16 at load time.
        "VLLM_MXFP4_EMULATION_DEQUANT_AT_LOAD",
        "VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD",
        # Switches B12X FP4 MoE backend & weight prep to A16W4 path.
        "VLLM_B12X_MOE_FP4_FORCE_A16",
        # Selects FlashInfer block-scale FP8 linear kernel & scale layout.
        "VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER",
        # Selects DeepGEMM vs CUTLASS/Triton FP8 weight & scale layouts.
        "VLLM_USE_DEEP_GEMM",
        "VLLM_MOE_USE_DEEP_GEMM",
        "VLLM_USE_DEEP_GEMM_E8M0",
        "VLLM_USE_DEEP_GEMM_TMA_ALIGNED_SCALES",
        # Selects FlashInfer MXINT4 MoE weight packing.
        "VLLM_USE_FLASHINFER_MOE_INT4",
        # Selects Triton vs CUDA AWQ weight layout/dequant path.
        "VLLM_USE_TRITON_AWQ",
        # Alters NVFP4 MoE expert prep/scale path under DeepEP LL.
        "VLLM_DEEPEPLL_NVFP4_DISPATCH",
        # Overrides linear/MoE/LM-head kernel selection (weight packing/layout).
        "VLLM_BATCH_INVARIANT",
        "VLLM_DISABLED_KERNELS",
        "VLLM_STRICT_QUANT_SCHEME",
        # Alters online-quantized layer construction & reload weight layout.
        "VLLM_RELOAD_MODE",
        # --- ROCm / CPU / XPU weight padding, preshuffling & prepacking ---
        "VLLM_ROCM_FP8_PADDING",
        "VLLM_ROCM_MOE_PADDING",
        "VLLM_ROCM_VIT_FP8_PAD_HEAD_DIM",
        "VLLM_ROCM_MUSE_MOE_ONLINE_QUANT",
        "VLLM_ROCM_USE_AITER",
        "VLLM_ROCM_USE_AITER_LINEAR",
        "VLLM_ROCM_USE_AITER_LINEAR_HIPBMM",
        "VLLM_ROCM_USE_AITER_MOE",
        "VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4",
        "VLLM_ROCM_USE_AITER_MOE_SITUV2",
        "VLLM_ROCM_USE_AITER_FP8BMM",
        "VLLM_ROCM_USE_AITER_FP4BMM",
        "VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS",
        "VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA",
        "VLLM_ROCM_USE_SKINNY_GEMM",
        "AITER_SITUV2_A4W4",
        "AITER_SITUV2_A4W4_FP8_INTER",
        "AITER_SITUV2_A8W4",
        "VLLM_CPU_INT4_W4A8",
        "VLLM_XPU_INC_WNA16_BACKEND",
        "VLLM_ZENTORCH_WEIGHT_PREPACK",
    }
)
_WEIGHT_SHAPING_ENV_ALLOWLIST: frozenset[str] = WEIGHT_SHAPING_ENV_ALLOWLIST
# Allowlisted keys that legacy pre-allowlist manifests omitted under either the
# old `VLLM_FLASHINFER_*` prefix exclusion or `envs.compile_factors()`'s
# `ignored_factors`. Normalized when equal to their default in
# `orthogonal_env_normalized_identity()` so existing `/dev/shm` snapshots match
# cleanly without a cold reload while non-default values still bust.
# Note: `VLLM_SM120_DCP_V_FIRST_AGRS` is intentionally NOT listed here — legacy
# pre-vllm!87 manifests already recorded it, whereas intermediate vllm!87
# manifests omitted it ambiguously for both `0` and `1` (`W_UV_dcp` present vs
# absent), so omitting it must never falsely match.
_LEGACY_OMITTED_ALLOWLIST_DEFAULTS: dict[str, Any] = {
    "VLLM_FLASHINFER_MOE_EP_NOSYNC_UNIFIED": False,
    "VLLM_RELOAD_MODE": "auto",
    "VLLM_ZENTORCH_WEIGHT_PREPACK": True,
}


def _effective_weight_shaping_allowlist() -> frozenset[str]:
    """Allowlist of weight-shaping env vars plus operator opt-in keys."""
    extra = envs.VLLM_WEIGHT_SNAPSHOT_EXTRA_ENV_KEYS
    if not extra:
        return WEIGHT_SHAPING_ENV_ALLOWLIST
    return WEIGHT_SHAPING_ENV_ALLOWLIST | frozenset(extra)


def _is_weight_shaping_env(name: str) -> bool:
    return name in _effective_weight_shaping_allowlist()


def _is_orthogonal_runtime_env(name: str) -> bool:
    """True for every env var outside the strict weight-shaping allowlist."""
    return not _is_weight_shaping_env(name)


def checkpoint_identity(src: str) -> list[tuple]:
    """Identify the checkpoint by file name, size and modification time in
    whole seconds.

    The change time and the sub-second part are left out: copies keep
    modification times at different precisions (tar and scp -p whole seconds,
    cp -p and rsync -a nanoseconds), and all of them share the identity, so
    their hosts can share snapshots.
    """
    directory = Path(src)
    files = sorted(directory.glob("*.safetensors"))
    if not files:
        raise ValueError("Weight snapshots require a local safetensors checkpoint")
    files += [
        directory / name
        for name in ("config.json", "model.safetensors.index.json")
        if (directory / name).is_file()
    ]
    result = []
    for path in files:
        stat = path.stat()
        result.append((path.name, stat.st_size, stat.st_mtime_ns // 1_000_000_000))
    return result


def _is_excluded_code_file(package: Path, path: Path) -> bool:
    rel = path.relative_to(package).as_posix()
    if any(rel.startswith(prefix) for prefix in _EXCLUDED_CODE_PREFIXES):
        return True
    if "warmup" in path.stem:
        return True
    return rel.startswith("models/") and "/ops/" in rel


def _code_files(package: Path) -> list[Path]:
    files: list[Path] = []
    for name in _CODE_SCOPE:
        path = package / name
        files += sorted(path.rglob("*.py")) if path.is_dir() else [path]
    return [
        path
        for path in files
        if path.is_file() and not _is_excluded_code_file(package, path)
    ]


@functools.cache
def code_identity(package: Path) -> tuple[str, frozenset[str]]:
    """Fingerprint the weight code and list the environment variables it names.

    Covers the vLLM sources in `_CODE_SCOPE`, the compiled extensions of the
    package, and every other installed distribution through its RECORD.
    """
    digest = hashlib.sha256()
    names: set[str] = set()
    for path in _code_files(package):
        data = path.read_bytes()
        digest.update(f"{path.relative_to(package)}\0{len(data)}\0".encode())
        digest.update(data)
        if path.name != "envs.py":
            text = data.decode(errors="replace")
            names.update(_VLLM_ENV.findall(text))
            names.update(a or b for a, b in _RAW_ENV.findall(text))
    for path in sorted(package.rglob("*.so")):
        digest.update(f"{path.relative_to(package)}\0".encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    for dist in sorted(
        importlib.metadata.distributions(), key=lambda d: d.metadata["Name"] or ""
    ):
        name = dist.metadata["Name"] or ""
        if name.lower() == "vllm":
            continue
        digest.update(f"{name}\0{dist.version}\0".encode())
        digest.update((dist.read_text("RECORD") or "").encode())
    return digest.hexdigest(), frozenset(names)


def _resolve_env_value(
    name: str,
    compiled: dict[str, Any],
    known: dict[str, Any],
) -> Any:
    if name in compiled:
        return compiled[name]
    if name in known:
        return normalize_value(known[name]())
    return os.environ.get(name)


def env_identity(names: frozenset[str] | None) -> dict[str, Any]:
    """Values of allowlisted weight-shaping environment variables.

    Uses a strict allowlist (`WEIGHT_SHAPING_ENV_ALLOWLIST`, plus any explicit
    `VLLM_WEIGHT_SNAPSHOT_EXTRA_ENV_KEYS` opt-ins) so pure runtime, comm,
    transport, DMA, IPC, overlap, scheduler, profiler, warmup, and unknown
    future flags never invalidate weight snapshots.

    When `names` is None (`VLLM_WEIGHT_SNAPSHOT_IGNORE_CODE_HASH=1`), skips
    the codebase scan and hashes the full allowlist. When `names` is provided,
    hashes `names & WEIGHT_SHAPING_ENV_ALLOWLIST` plus any explicit
    `VLLM_WEIGHT_SNAPSHOT_EXTRA_ENV_KEYS`.
    """
    compiled = envs.compile_factors()
    known = envs.environment_variables
    extra = frozenset(envs.VLLM_WEIGHT_SNAPSHOT_EXTRA_ENV_KEYS)
    if names is None:
        selected = WEIGHT_SHAPING_ENV_ALLOWLIST | extra
    else:
        selected = (names & WEIGHT_SHAPING_ENV_ALLOWLIST) | extra
    return {
        name: _resolve_env_value(name, compiled, known) for name in sorted(selected)
    }


def _select(factors: dict[str, Any], fields: tuple[str, ...]) -> dict[str, Any]:
    return {name: factors.get(name) for name in fields}


def _without(part: Any, fields: tuple[str, ...]) -> dict[str, Any]:
    factors = {} if part is None else part.compile_factors()
    return {name: value for name, value in factors.items() if name not in fields}


def config_identity(
    config: VllmConfig, model_config: ModelConfig, role: str, prefix: str
) -> dict[str, Any]:
    """Configuration fields that shape the processed weights of one model."""
    spec = config.speculative_config
    scheduler = config.scheduler_config
    parallel = config.parallel_config
    # EPLB rebalances at run time; at load every rank holds the initial
    # placement, which the redundant expert counts (and any initial placement
    # plan) determine.
    eplb = parallel.eplb_config if parallel.enable_eplb else None
    eplb_identity: dict[str, Any] | None = None
    if eplb is not None:
        eplb_identity = {
            "num_redundant_experts": eplb.num_redundant_experts,
            "draft_num_redundant_experts": eplb.draft_num_redundant_experts,
            "draft_enable_eplb": getattr(spec, "draft_enable_eplb", None),
        }
        if eplb.initial_placement is not None:
            from vllm.distributed.eplb import initial_placement

            eplb_identity["initial_placement_sha"] = initial_placement.load(
                initial_placement.resolve(eplb.initial_placement)
            ).sha
    identity: dict[str, Any] = {
        "role": role,
        "prefix": prefix,
        "method": spec.method if spec is not None else None,
        "eplb": eplb_identity,
        "model": {
            **_select(model_config.compile_factors(), _MODEL_FIELDS),
            "convert": getattr(model_config, "convert", None),
        },
        "parallel": _select(parallel.compile_factors(), _PARALLEL_FIELDS),
        "kernel": _without(config.kernel_config, _KERNEL_RUNTIME_FIELDS),
        "attention": _without(config.attention_config, _ATTENTION_RUNTIME_FIELDS),
        "engram": _without(getattr(config, "engram_config", None), ()),
        "offload": _without(config.offload_config, ()),
        "kv_cache_dtype": config.cache_config.cache_dtype,
        # Buffers sized by these limits are saved with the weights.
        "limits": None
        if envs.VLLM_WEIGHT_SNAPSHOT_IGNORE_LIMITS
        else {
            "max_num_batched_tokens": scheduler.max_num_batched_tokens,
            "max_num_seqs": scheduler.max_num_seqs,
        },
    }
    if getattr(config, "is_dsv41_encoder_only_prefill", False):
        # Encoder-only prefill omits decoder replay layers, norm, and lm_head,
        # so its snapshot tensor inventory differs from full-model snapshots.
        identity["dsv41_encoder_only_prefill"] = True
    elif getattr(config, "is_dsv41_exact_yoco_prefill", False):
        # Exact YOCO prefill omits lm_head, so its snapshot tensor inventory
        # differs from full-model snapshots.
        identity["dsv41_exact_yoco_prefill"] = True
    return identity


def platform_identity() -> dict[str, Any]:
    """Accelerator-agnostic runtime and device identity for snapshot keys."""
    if current_platform.is_rocm():
        runtime = getattr(torch.version, "hip", None)
    elif current_platform.is_cuda():
        runtime = torch.version.cuda
    else:
        runtime = getattr(torch.version, current_platform.device_type, None)

    cap = None
    with suppress(Exception):
        cap = current_platform.get_device_capability()
    device_name = None
    with suppress(Exception):
        device_name = current_platform.get_device_name()

    info: dict[str, Any] = {
        "backend": current_platform.device_name,
        "device_type": current_platform.device_type,
        "device": device_name,
        "torch": str(torch.__version__),
        "runtime": str(runtime) if runtime is not None else None,
        "capability": list(cap) if cap is not None else None,
    }
    if current_platform.is_rocm():
        with suppress(Exception):
            props = torch.cuda.get_device_properties(0)
            gcn_arch = getattr(props, "gcnArchName", None)
            if gcn_arch:
                info["arch"] = gcn_arch
    return info


def snapshot_identity(
    config: VllmConfig,
    model_config: ModelConfig,
    source: str,
    role: str,
    prefix: str,
    tp_world_size: int,
) -> dict[str, Any]:
    """All identity components, in their JSON form; `identity_key` hashes them."""
    if envs.VLLM_WEIGHT_SNAPSHOT_IGNORE_CODE_HASH:
        code = "ignored"
        names: frozenset[str] | None = None
    else:
        code, names = code_identity(Path(vllm.__file__).parent)
    identity = {
        "version": VERSION,
        "config": config_identity(config, model_config, role, prefix),
        "tp_world_size": tp_world_size,
        "env": env_identity(names),
        "code": code,
        "checkpoint": hash_factors({"files": checkpoint_identity(source)}),
        "platform": platform_identity(),
    }
    return json.loads(json.dumps(identity, sort_keys=True))


def identity_key(identity: dict[str, Any]) -> str:
    return hash_factors(identity)


def orthogonal_env_normalized_identity(identity: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of `identity` keeping only weight-shaping fields.

    Strips non-allowlisted runtime env vars and pure-runtime `config.kernel` /
    `config.attention` fields so legacy snapshots written before those
    exclusions match cleanly under `VLLM_WEIGHT_SNAPSHOT_IGNORE_CODE_HASH=1`
    without weakening any weight-shaping field check.
    """
    result = dict(identity)
    if "code" in result:
        result["code"] = "ignored"
    env = result.get("env")
    if isinstance(env, dict):
        allowlist = _effective_weight_shaping_allowlist()
        normalized_env = {
            name: value for name, value in env.items() if name in allowlist
        }
        for name, default_val in _LEGACY_OMITTED_ALLOWLIST_DEFAULTS.items():
            if (
                name in allowlist
                and normalized_env.get(name, default_val) == default_val
            ):
                normalized_env.pop(name, None)
        result["env"] = normalized_env

    config = result.get("config")
    if isinstance(config, dict):
        normalized_config = dict(config)
        kernel = normalized_config.get("kernel")
        if isinstance(kernel, dict):
            normalized_config["kernel"] = {
                name: value
                for name, value in kernel.items()
                if name not in _KERNEL_RUNTIME_FIELDS
            }
        attention = normalized_config.get("attention")
        if isinstance(attention, dict):
            normalized_config["attention"] = {
                name: value
                for name, value in attention.items()
                if name not in _ATTENTION_RUNTIME_FIELDS
            }
        result["config"] = normalized_config

    return result


def identity_differences(saved: Any, current: Any) -> list[str]:
    """Dotted paths of the leaves that differ between two identities."""
    if isinstance(saved, dict) and isinstance(current, dict):
        return [
            path
            for name in sorted(saved.keys() | current.keys())
            for path in (
                f"{name}.{sub}" if sub else name
                for sub in identity_differences(saved.get(name), current.get(name))
            )
        ]
    return [] if saved == current else [""]
