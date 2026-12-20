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
from vllm.config.utils import hash_factors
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
# tune kernels at run time.
_KERNEL_RUNTIME_FIELDS = ("ir_op_priority",)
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
_CODE_SCOPE = (
    "model_executor",
    "models",
    "v1/attention",
    "kernels",
    "platforms",
    "utils",
    "cute_utils",
    "tilelang_utils",
    "triton_utils",
    "vllm_flash_attn",
    "third_party",
    "envs.py",
    "_custom_ops.py",
    "scalar_type.py",
)
_VLLM_ENV = re.compile(r"\b(VLLM_[A-Z0-9_]+)\b")
_RAW_ENV = re.compile(
    r"""(?:environ\.get|getenv|environ\.setdefault)\(\s*["']([A-Z][A-Z0-9_]*)["']"""
    r"""|environ\[\s*["']([A-Z][A-Z0-9_]*)["']\s*\]"""
)
# Orthogonal runtime layers that never shape serialized weight tensors:
# 1. Filesystem locations, endpoints, device selectors, and host threading.
_LOCATION_ENV = re.compile(
    r"(_DIR|_PATH|_HOME|_THREADS|_VISIBLE_DEVICES|_NET_DEVICES"
    r"|_ADDRESS|_URL|_ENDPOINT|_IP)$"
    r"|^(LD_PRELOAD|LOCAL_WORLD_SIZE|CUDA_DEVICE_ORDER|HIP_DEVICE_ORDER"
    r"|ZE_AFFINITY_MASK|WINDIR"
    r"|KMP_BLOCKTIME|KMP_TPAUSE|VLLM_OMP_NUM_THREADS_SET_BY_VLLM"
    r"|VLLM_CPU_OMP_THREADS_BIND|VLLM_CPU_NUM_OF_RESERVED_CPU"
    r"|VLLM_CPU_SIM_MULTI_NUMA|VLLM_PROCESS_NAME_PREFIX"
    r"|VLLM_DEVICE_CONTROL_ENV_VAR_PLACEHOLDER)$"
)
# 2. Network, RDMA, collective, and KV-transfer transport fabric namespaces.
_TRANSPORT_ENV = re.compile(
    r"^(UCX|NCCL|RCCL|HCCL|XCCL|NIXL|GLOO|MC|MOONCAKE|MLX5|IBV"
    r"|VLLM_NIXL|VLLM_NCCL|VLLM_MOONCAKE|VLLM_P2P|VLLM_WEIGHT_CACHE_RDMA"
    r"|VLLM_DISTRIBUTED|VLLM_ALLREDUCE|VLLM_PCIE_IPC|VLLM_PCIE_DMA"
    r"|VLLM_AG_RS_PCIE_DMA|VLLM_TP_AG_RS|VLLM_FLASHINFER_RDMA)_"
)
# 3. Runtime-only host/platform probes, diagnostics, and loader I/O knobs.
_RUNTIME_PROBE_ENV = re.compile(
    r"^(VLLM_CONFIDENTIAL_COMPUTE|VLLM_WSL2_ENABLE_PIN_MEMORY"
    r"|VLLM_ENGRAM_THP_COLLAPSE_TIMEOUT_S"
    r"|VLLM_LOG_MODEL_INSPECTION|VLLM_GC_DEBUG|VLLM_ENABLE_CUDAGRAPH_GC"
    r"|VLLM_GPU_SYNC_CHECK|VLLM_FASTSAFETENSORS_QUEUE_SIZE"
    r"|TRITON_PRINT_AUTOTUNING)$"
    r"|^VLLM_WEIGHT_SNAPSHOT_"
)
# Explicit fallback list of weight-layout-shaping env vars checked via
# `os.environ.get(...)` when `VLLM_WEIGHT_SNAPSHOT_IGNORE_CODE_HASH=1` skips
# scanning `_CODE_SCOPE` (covers any raw or unregistered switches missing from
# `envs.compile_factors()`).
_WEIGHT_SHAPING_ENV_FALLBACK: tuple[str, ...] = (
    "VLLM_HUMMING_INDEXED_FUSED_W13_SILU_MXFP8",
    "VLLM_HUMMING_W2_EXACT_PAD_K",
    "VLLM_HUMMING_FUSED_W13_SILU_MXFP8",
    "VLLM_HUMMING_MOE_PAD_N",
    "VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT",
    "VLLM_KIMI_K3_DSPARK_TP_MXFP8",
    "VLLM_KIMI_K3_MLA_BMM_MXFP8",
    "VLLM_K3_SHARDED_MARKOV",
    "VLLM_DSV41_ENGRAM_SHARD_WKV",
    "VLLM_DSPARK_MARKOV_W2_QUANT",
    "VLLM_SM120_BF16_LMHEAD_REPLACE_WEIGHT",
)
# Env vars inside runtime-scheduling prefixes (`VLLM_KIMI_K3_*`,
# `VLLM_FLASHINFER_*`) that DO shape or release loaded weight tensors and must
# remain part of the weight-snapshot identity.
_WEIGHT_SHAPING_ENV_ALLOWLIST: frozenset[str] = frozenset(
    {
        *_WEIGHT_SHAPING_ENV_FALLBACK,
        "VLLM_FLASHINFER_CUTEDSL_MOE_LOCALIZE_FREE_FULL_WEIGHTS",
    }
)
# 4. Pure runtime execution, overlap, and scheduling switches that never alter
# loaded/processed weight tensors (weight-shaping exceptions stay in
# `_WEIGHT_SHAPING_ENV_ALLOWLIST`).
_RUNTIME_SCHEDULE_ENV = re.compile(
    r"^(VLLM_KIMI_K3_|VLLM_FLASHINFER_|VLLM_ASYNC_OUTPUT_"
    r"|VLLM_UNIPROC_ASYNC_OUTPUT_|FLASHINFER_(?:RDMA_|SM120_))"
    r"|^VLLM_MOE_SHARED_EXPERT_OVERLAP_TAIL_COMBINE$"
)


def _is_orthogonal_runtime_env(name: str) -> bool:
    if name in _WEIGHT_SHAPING_ENV_ALLOWLIST:
        return False
    return bool(
        _LOCATION_ENV.search(name)
        or _TRANSPORT_ENV.search(name)
        or _RUNTIME_PROBE_ENV.search(name)
        or _RUNTIME_SCHEDULE_ENV.search(name)
    )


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


def _code_files(package: Path) -> list[Path]:
    files: list[Path] = []
    for name in _CODE_SCOPE:
        path = package / name
        files += sorted(path.rglob("*.py")) if path.is_dir() else [path]
    return [path for path in files if path.is_file()]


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


def env_identity(names: frozenset[str] | None) -> dict[str, Any]:
    """Values of the environment variables the weight code names.

    Drops orthogonal runtime layers (locations, transport fabrics, and
    host/platform probes) uniformly for both registered and raw env vars, and
    follows `envs.compile_factors()` for remaining vLLM variables.

    When `names` is None (`VLLM_WEIGHT_SNAPSHOT_IGNORE_CODE_HASH=1`), skips
    the codebase scan and hashes all non-orthogonal `envs.compile_factors()`
    entries plus `_WEIGHT_SHAPING_ENV_FALLBACK` so weight-layout changes never
    reuse a stale snapshot.
    """
    compiled = envs.compile_factors()
    if names is None:
        values: dict[str, Any] = {
            name: compiled[name]
            for name in sorted(compiled)
            if not _is_orthogonal_runtime_env(name)
        }
        for name in _WEIGHT_SHAPING_ENV_FALLBACK:
            if name not in values and not _is_orthogonal_runtime_env(name):
                values[name] = os.environ.get(name)
        return values

    known = set(envs.environment_variables)
    values = {}
    for name in sorted(names):
        if _is_orthogonal_runtime_env(name):
            continue
        if name in known:
            if name in compiled:
                values[name] = compiled[name]
        else:
            values[name] = os.environ.get(name)
    return values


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
    """Return a shallow copy of `identity` with orthogonal runtime env keys stripped.

    Allows snapshots written before new orthogonal env prefixes were excluded
    (e.g. `VLLM_DISTRIBUTED_*`, `VLLM_ALLREDUCE_*`) to match cleanly under
    `VLLM_WEIGHT_SNAPSHOT_IGNORE_CODE_HASH=1` without weakening any
    weight-shaping field check.
    """
    env = identity.get("env")
    if not isinstance(env, dict):
        return identity
    return {
        **identity,
        "env": {
            name: value
            for name, value in env.items()
            if not _is_orthogonal_runtime_env(name)
        },
    }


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
