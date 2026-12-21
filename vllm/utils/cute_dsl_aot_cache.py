# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reuse `cute.compile` results without tracing (VLLM_CUTE_DSL_AOT_CACHE).

The compile cache (VLLM_CUTE_DSL_COMPILE_CACHE) skips the MLIR -> cubin
pipeline, but CuTe DSL still traces every kernel to compute its key, and on a
warm start tracing is most of what is left.

This cache computes its key before tracing, from what tracing and the compiled
binary depend on:

- the content of the installed vllm, flashinfer and quack Python sources and
  of the cutlass and tvm_ffi sources and binaries, by path relative to the
  package, plus the CuTe DSL runtime libraries, so moving the installation or
  touching mtimes keeps the key and rebuilding a binary changes it;
- the host (CPU architecture, OS, libc, Python), the GPU (name, compute
  capability, SM count), the CUDA runtime and driver versions and the torch,
  CuTe DSL, FlashInfer, QuACK and TVM FFI distribution versions;
- every `CUTE_*`, `CUTLASS_*`, `FLASHINFER_*`, `MEGA_*`, `NVIDIA_TF32*`,
  `FA_*`, `FLASH_ATTENTION_*` and `QUACK_*` variable except the cache and
  dump locations in `_LOCATION_ENVS`;
- the compile options, the callable (function, closure, defaults and, for
  methods and kernel objects, the instance state; every function, class and
  enum by its full module name, and for code outside the hashed packages, the
  content of its whole top-level package) and a structural description of
  every argument.

A miss compiles and exports the result as an object file, bypassing the compile
cache so the saved object has this call's TVM-FFI wrapper. Uncacheable calls
and deferred compiles can still use the compile cache when both flags are set.
A hit loads the object with `cute.runtime.load_module` and behaves like the
compiled function when called, and `to()` and `library` come from the loaded
function, so settings made through them apply to the kernel that runs. Using
any other attribute (`export_to_c`, ...) compiles the kernel for real first,
reported to the JIT monitor like a `cute.compile` call, so callers that export
or inspect the result keep working; from then on calls, `to()` and `library`
use the compiled kernel too. An entry that
passes its checksum but fails to load is replaced by the recompiled result,
unless another process has already replaced it.

A compile runs uncached when its key cannot be computed exactly (torch tensors
or opaque objects among the arguments, unreadable code, no CUDA device), when
it asks for dumps, device functions, extra link libraries or no caching, or
when its compiled function cannot be exported. Tracing must not read other
mutable state (module globals, files, vLLM's own variables). Attributes that
tracing sets on the kernel object are restored on a hit when they pickle; the
others are replaced by placeholders that raise on use.

vLLM's compile factors are not in the key. They hold deployment settings
(metric paths, the backend of unrelated layers), so with them an entry would
only hit in the deployment that wrote it. A vLLM setting that changes a kernel
reaches it through what the key describes: the callable, the kernel object or
an argument.

Cold misses for the same key share one build when the result can be exported.
Warm hits and compiles for other keys can proceed independently.
Each entry is one file holding a format version, the key, the metadata, the
object file and their SHA-256, published under a unique temporary name with a
link that never replaces a valid entry. Corrupt, truncated, older-format and
untrusted entries are misses. Entries contain executable code and pickled
metadata, so only processes trusted to run code in the deployment may write
the directory; a file is used only if its owner is this user, root or the
directory's owner and it is not world-writable.
"""

import contextlib
import enum
import functools
import hashlib
import importlib.metadata
import importlib.util
import inspect
import os
import pickle
import platform
import stat
import struct
import sys
import sysconfig
import tempfile
import threading
import time
import types
import weakref
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.utils.artifact_cache import (
    DEFAULT_RACY_WINDOW_NS,
    file_sha256,
    scan_package_files,
    stat_merkle_digest,
)
from vllm.utils.compilation_cache import load_or_compile
from vllm.utils.cute_dsl_compile_cache import _bypass_compile_cache

logger = init_logger(__name__)

_installed: bool = False
_cache_dir: str | None = None
_writable: bool = False

_FORMAT_VERSION = 1
_MAGIC = b"vLLM-CuTe-AOT\x00"
# magic, format version, key, metadata length, object length, SHA-256 of both.
_HEADER = struct.Struct("<14sI32sQQ32s")
_SUFFIX = ".cuteaot"
_CODE_IDENTITY_MANIFEST = "_code_identity_v1.json"
# Files modified within this window of stat time are re-hashed rather than
# trusted from the manifest, preventing stale hits when consecutive same-size
# writes share a coarse filesystem timestamp tick.
_MANIFEST_RACY_WINDOW_NS = DEFAULT_RACY_WINDOW_NS

_PLAIN = (bool, int, float, str, bytes, type(None))
# Runtime pointers without ``__cache_key__``: codegen sees their dtype, address
# space and alignment, never the address.
_POINTER_TYPES = {"flashinfer.cute_dsl.utils._Pointer"}
# Packages whose Python code tracing runs, including QuACK, whose helpers vLLM
# kernels call. Only the DSL compiler and runtime binaries affect the result;
# vLLM and FlashInfer extensions are not traced.
_SOURCE_PACKAGES = ("vllm", "flashinfer", "quack")
_BINARY_PACKAGES = ("cutlass", "tvm_ffi")
# Narrow `vllm` source-identity hashing strictly to CuTe-DSL kernel files and
# their CuTe-DSL helper layouts/primitives so editing unrelated host, scheduler,
# compilation, weight-snapshot, or model runtime/CUDA-graph files never busts
# persisted `.cuteaot` binaries. Any unlisted `vllm.*` module compiled directly
# still falls back automatically to per-file hashing in `_module_identity`.
_VLLM_CUTE_SUBTREE_PREFIXES = (
    "cute_utils/",
    "third_party/tml_fa4/",
    "vllm_flash_attn/cute/",
    "model_executor/kernels/linear/cute_dsl/",
    "model_executor/layers/mamba/ops/gdn_chunk_cutedsl/",
    "models/common/ops/moe_tail_fusion/",
    "models/deepseek_v41/nvidia/ops/cute_dsl/",
    "models/deepseek_v41/nvidia/specialized_decode/ampere/",
    "models/glm5next/nvidia/specialized_decode/cutedsl/",
    "models/kimi_k3/nvidia/ops/cute_dsl/",
    "models/kimi_k3/nvidia/recoverssm/cutedsl/",
    "models/kimi_k3/nvidia/specialized_decode/cutedsl/",
    "models/minimax_m3/nvidia/specialized_decode/kernels/",
    "models/muse_spark/nvidia/ops/cute_dsl/",
    "models/muse_spark/nvidia/specialized_decode/cutedsl/",
    "models/qwen4_exp/nvidia/ops/cute_dsl/",
)
_VLLM_CUTE_EXACT_FILES = frozenset(
    {
        "distributed/device_communicators/pcie_ipc_vocab_all_to_all.py",
        "model_executor/kernels/attention/dsa/indexer_layout.py",
        "model_executor/layers/attention/sparse_mla_mask.py",
        "model_executor/layers/fused_moe/router/bf16x3_router_gemm_sm90.py",
        "model_executor/layers/fused_moe/router/bf16x3_router_gemm_sm100.py",
        "models/common/ops/gemm_rs_ar.py",
        "models/deepseek_v41/nvidia/ops/candidate_indexer.py",
        "models/deepseek_v41/nvidia/ops/candidate_paged_logits.py",
        "models/deepseek_v41/nvidia/ops/fast_routing.py",
        "models/deepseek_v41/nvidia/ops/fused_wo_a.py",
        "models/deepseek_v41/nvidia/ops/mhc_boundary.py",
        "models/deepseek_v41/nvidia/ops/swapab_decode_attn.py",
        "models/deepseek_v41/nvidia/ops/topk_align.py",
        "models/deepseek_v41/nvidia/specialized_decode/attention/mxfp8.py",
        "models/deepseek_v41/nvidia/specialized_decode/boundary/publishing_gemm.py",
        "models/deepseek_v41/nvidia/specialized_decode/embedding/replicated.py",
        "models/deepseek_v41/nvidia/specialized_decode/moe/routed_expert_gemm.py",
        "models/deepseek_v41/nvidia/specialized_decode/sampling/sharded_markov.py",
        "models/ergo/nvidia/specialized_decode/boundary.py",
        "models/ergo/nvidia/specialized_decode/drafter/comm.py",
        "models/ergo/nvidia/specialized_decode/qkv_front.py",
        "models/ergo/nvidia/specialized_decode/routing.py",
        "models/flint/ops/decode_attention.py",
        "models/flint/ops/moe_gemv.py",
        "models/flint/ops/nvfp4_gemv.py",
        "models/flint/ops/qkv_fused.py",
        "models/glm5next/nvidia/specialized_decode/all_reduce_mhc.py",
        "models/glm5next/nvidia/specialized_decode/all_reduce_norm.py",
        "models/glm5next/nvidia/specialized_decode/dense_mlp.py",
        "models/glm5next/nvidia/specialized_decode/dsa_attention.py",
        "models/glm5next/nvidia/specialized_decode/grouped_moe.py",
        "models/glm5next/nvidia/specialized_decode/indexer.py",
        "models/glm5next/nvidia/specialized_decode/indexer_query.py",
        "models/glm5next/nvidia/specialized_decode/kda.py",
        "models/glm5next/nvidia/specialized_decode/kda_split.py",
        "models/glm5next/nvidia/specialized_decode/kpool.py",
        "models/glm5next/nvidia/specialized_decode/logits_gather.py",
        "models/glm5next/nvidia/specialized_decode/mega_moe.py",
        "models/glm5next/nvidia/specialized_decode/shared_expert.py",
        "models/inkling/nvidia/ops/fa4_rel_attention.py",
        "models/kimi_k3/nvidia/kv_balanced_mla/core.py",
        "models/kimi_k3/nvidia/kv_balanced_mla/helpers.py",
        "models/kimi_k3/nvidia/kv_balanced_mla/kernel.py",
        "models/kimi_k3/nvidia/ops/dcp_topk_merge/kernels.py",
        "models/kimi_k3/nvidia/recoverssm/kernels.py",
        "models/kimi_k3/nvidia/specialized_decode/drafter/attention.py",
        "models/kimi_k3/nvidia/specialized_decode/drafter/comm.py",
        "models/minimax_m3/nvidia/ops/dense_gemm1_mxfp8.py",
        "models/minimax_m3/nvidia/ops/finalize_allreduce_norm.py",
        "models/minimax_m3/nvidia/ops/index_decode_score.py",
        "models/minimax_m3/nvidia/ops/qkv_index_fused_epilogue.py",
        "models/muse_spark/nvidia/ops/all_reduce_dual_norm.py",
        "models/nemotron_shortcut/nvidia/sdsa/mask.py",
        "models/step5/nvidia/ops/rms_norm.py",
        "v1/attention/backends/flash_attn.py",
        "v1/attention/ops/dcp_shardq/gather.py",
    }
)
_VLLM_CUTE_EXCLUDED_FILES = frozenset(
    {
        "model_executor/layers/fused_moe/experts/flashinfer_cutedsl_batched_moe.py",
        "model_executor/layers/fused_moe/experts/flashinfer_cutedsl_moe.py",
        "model_executor/layers/fused_moe/experts/flashinfer_cutedsl_sm90_moe.py",
        "model_executor/layers/fused_moe/experts/flashinfer_cutedsl_sm12x_moe.py",
        "model_executor/warmup/cutedsl_warmup.py",
        "models/muse_spark/nvidia/specialized_decode/runtime/cute_ops.py",
        "utils/jit_monitor.py",
    }
)


def _is_vllm_cute_relpath(rel_path: str) -> bool:
    """Whether a `vllm`-relative POSIX path defines CuTe-DSL kernels/helpers."""
    normalized = rel_path.replace(os.sep, "/")
    if normalized in _VLLM_CUTE_EXCLUDED_FILES:
        return False
    if normalized in _VLLM_CUTE_EXACT_FILES or normalized.startswith(
        _VLLM_CUTE_SUBTREE_PREFIXES
    ):
        return True
    lower = normalized.lower()
    return "cute" in lower or "quack" in lower


# Identified by their distribution version rather than their content.
_VERSIONED_MODULES = frozenset({"torch"})
_KEY_DISTRIBUTIONS = (
    "torch",
    "nvidia-cutlass-dsl",
    "flashinfer-python",
    "quack-kernels",
    "apache-tvm-ffi",
)
# What the DSL, FlashInfer, FA4 and QuACK read while tracing. FlashInfer's
# MegaMoE kernels read `MEGA_*` (e.g. MEGA_USE_NCU) in traced code.
_KEY_ENV_PREFIXES = (
    "CUTE_",
    "CUTLASS_",
    "FLASHINFER_",
    "MEGA_",
    "NVIDIA_TF32",
    "FA_",
    "FLASH_ATTENTION_",
    "QUACK_",
)
# Where CuTe DSL, FA4 and QuACK keep their file caches and dumps (declared not
# to affect compilation) and where CuTe DSL finds its runtime libraries (hashed
# by content).
_LOCATION_ENVS = frozenset(
    {
        "CUTE_DSL_CACHE_DIR",
        "CUTE_DSL_DUMP_DIR",
        "CUTE_DSL_LIBS",
        "FLASH_ATTENTION_CUTE_DSL_CACHE_DIR",
        "QUACK_CACHE_DIR",
    }
)
_NO_CACHE_ENVS = (
    "CUTE_DSL_NO_CACHE",
    "CUTE_DSL_KEEP",
    "CUTE_DSL_KEEP_PTX",
    "CUTE_DSL_KEEP_CUBIN",
    "CUTE_DSL_KEEP_SASS",
    "CUTE_DSL_KEEP_IR",
    "CUTE_DSL_DRYRUN",
    "CUTE_DSL_PRINT_IR",
)
# Compile options whose effects (dumped files, device functions, linked
# libraries read from disk) a cache hit would not reproduce. `KeepCUBIN` (without
# `DumpDir`) is supported by persisting the compiled CUBIN bytes inside the AOT
# entry metadata and reattaching `__cubin__` / `artifacts.CUBIN` on load.
_NO_CACHE_OPTIONS = frozenset(
    {
        "KeepPTX",
        "KeepSASS",
        "DumpDir",
        "DeviceTarget",
        "LinkLibraries",
        "FlattenLocsOutputJsonPath",
    }
)
_NO_CACHE_KWARGS = ("trace_finalize_hooks", "compile_to_precompiled_mlir")


class _Uncacheable(Exception):
    pass


class _InvalidEntry(Exception):
    pass


# ---------------------------------------------------------------------------
# Counters
# ---------------------------------------------------------------------------

_stats_lock = threading.Lock()
_stats: dict[str, float] = {}
_uncacheable_reasons: Counter[str] = Counter()


def _record(name: str, value: float = 1) -> None:
    with _stats_lock:
        _stats[name] = _stats.get(name, 0) + value


def get_aot_cache_stats() -> dict[str, float]:
    """Counters and timings of this process's AOT cache.

    `hits` loaded a kernel instead of tracing it; `misses` traced and
    compiled a cacheable kernel; `uncacheable` compiled a kernel that cannot
    be keyed exactly. `invalid_entries` and `load_failures` are entries that
    were found but not used. `exports` wrote a new entry,
    `export_existing` found one written concurrently, `export_unsupported`
    and `export_failures` wrote none. `deferred_compiles` compiled a hit
    for a caller that needed more than calling it. `waited_hits` reused
    another worker's entry after waiting on the key. `*_s` are wall times.
    """
    with _stats_lock:
        return dict(_stats)


def log_cute_dsl_cache_stats() -> None:
    """Log this process's CuTe DSL AOT cache counters, if the AOT cache is on."""
    if not _installed:
        return
    with _stats_lock:
        reasons = _uncacheable_reasons.most_common(5)
    logger.info(
        "CuTe DSL AOT cache: %s (top uncacheable: %s)",
        _format(get_aot_cache_stats()),
        reasons,
    )


def _format(stats: Mapping[str, float]) -> str:
    return ", ".join(
        f"{k}={v:.3f}" if k.endswith("_s") else f"{k}={int(v)}"
        for k, v in sorted(stats.items())
    )


# ---------------------------------------------------------------------------
# Identity: code, host, GPU and environment
# ---------------------------------------------------------------------------


_file_digest = file_sha256


def _package_files(
    package: str, roots: Iterable[str], binaries: bool
) -> list[tuple[str, str]]:
    """`(label, path)` of the package's sources (and binaries), labelled by
    their path relative to the package root."""
    return [
        (label, path)
        for label, path, _, _ in scan_package_files(package, roots, binaries=binaries)
    ]


def _files_digest(files: Iterable[tuple[str, str]]) -> str:
    """Digest of the files' labels and contents, independent of their paths."""
    return stat_merkle_digest(
        ((label, path, 0, 0) for label, path in files),
        manifest_path=None,
        file_digest_fn=_file_digest,
    )


def _runtime_libraries() -> list[tuple[str, str]]:
    """The CuTe DSL and TVM FFI libraries `load_module` links against."""
    from cutlass.base_dsl.env_manager import get_prefix_dsl_libs

    paths = (get_prefix_dsl_libs("CUTE_DSL") or "").split(os.pathsep)
    import tvm_ffi

    paths.append(tvm_ffi.libinfo.find_libtvm_ffi())
    return [(f"lib/{os.path.basename(p)}", p) for p in paths if p and os.path.isfile(p)]


@functools.cache
def _hashed_roots(package: str) -> list[str]:
    spec = importlib.util.find_spec(package)
    return sorted(spec.submodule_search_locations or ()) if spec else []


def _resolve_aot_cache_dir() -> str:
    override = envs.VLLM_CUTE_DSL_AOT_CACHE_DIR
    if override:
        return override
    return os.path.join(envs.VLLM_CACHE_ROOT, "cute_dsl_aot")


def _code_identity_manifest_path() -> str:
    cache_dir = _cache_dir or _resolve_aot_cache_dir()
    return os.path.join(cache_dir, _CODE_IDENTITY_MANIFEST)


def _code_identity() -> str:
    stat_start_ns = time.time_ns()
    full_vllm = bool(envs.VLLM_CUTE_AOT_HASH_FULL_VLLM)
    file_entries: list[tuple[str, str, int, int]] = []
    for package in _SOURCE_PACKAGES + _BINARY_PACKAGES:
        roots = _hashed_roots(package)
        path_filter = None if package != "vllm" or full_vllm else _is_vllm_cute_relpath
        file_entries += scan_package_files(
            package,
            roots,
            binaries=package in _BINARY_PACKAGES,
            path_filter=path_filter,
        )
    for label, path in _runtime_libraries():
        st = os.stat(path)
        file_entries.append((label, path, st.st_mtime_ns, st.st_size))

    versions = []
    for dist in _KEY_DISTRIBUTIONS:
        try:
            versions.append(f"{dist}=={importlib.metadata.version(dist)}")
        except importlib.metadata.PackageNotFoundError:
            versions.append(f"{dist} absent")
    versions_str = ",".join(versions)

    extra_tokens: tuple[str, ...] = ()
    if "vllm" in _SOURCE_PACKAGES:
        extra_tokens = ("vllm-scope:full" if full_vllm else "vllm-scope:cute",)
    files_digest = stat_merkle_digest(
        file_entries,
        manifest_path=_code_identity_manifest_path(),
        extra_tokens=extra_tokens,
        racy_window_ns=_MANIFEST_RACY_WINDOW_NS,
        stat_time_ns=stat_start_ns,
        file_digest_fn=_file_digest,
    )
    return f"{files_digest}|{versions_str}"


def _host_identity() -> str:
    abi = sysconfig.get_config_var("SOABI")
    if not abi:
        raise _Uncacheable("Python build ABI is unavailable")
    return "|".join(
        (
            sys.platform,
            platform.machine(),
            "-".join(platform.libc_ver()),
            sys.implementation.cache_tag or "",
            abi,
            platform.python_version(),
        )
    )


def _gpu_identity(device: int) -> str:
    import torch
    from cuda.bindings import driver

    props = torch.cuda.get_device_properties(device)

    err, driver_version = driver.cuDriverGetVersion()
    if err != driver.CUresult.CUDA_SUCCESS:
        raise _Uncacheable(f"unknown CUDA driver version ({err})")
    return (
        f"{props.name}|{props.major}.{props.minor}|{props.multi_processor_count}"
        f"|cuda {torch.version.cuda}|driver {driver_version}"
    )


@functools.lru_cache(maxsize=64)
def _env_items_digest(items: tuple[tuple[str, str], ...]) -> str:
    return hashlib.sha256(repr(list(items)).encode()).hexdigest()


def _env_identity(environ: Mapping[str, str]) -> str:
    """The variables tracing reads, without the ones that only say where files
    live."""
    items = tuple(
        sorted(
            (k, v)
            for k, v in environ.items()
            if k.startswith(_KEY_ENV_PREFIXES) and k not in _LOCATION_ENVS
        )
    )
    return _env_items_digest(items)


_identity_lock = threading.Lock()
_identity: dict[str, str | _Uncacheable] = {}


def _memoized(name: str, compute: Callable[[], str]) -> str:
    """`compute()` once per process; a failure is remembered as well."""
    with _identity_lock:
        if name not in _identity:
            start = time.perf_counter()
            try:
                _identity[name] = compute()
            except _Uncacheable as e:
                _identity[name] = e
            except Exception as e:
                _identity[name] = _Uncacheable(f"{name} identity unavailable: {e!r}")
            _record("identity_s", time.perf_counter() - start)
        value = _identity[name]
    if isinstance(value, _Uncacheable):
        raise value
    return value


def prewarm_code_identity() -> bool:
    """Populate process-local code and host identities on CPU before fork.

    Does not import or initialize CUDA. Returns True when both identities are
    cached, or False if either is unavailable (for example when CuTe DSL or
    TVM FFI is not installed).
    """
    ok = True
    for name, compute in (("code", _code_identity), ("host", _host_identity)):
        with _identity_lock:
            had_entry = name in _identity
        try:
            _memoized(name, compute)
        except _Uncacheable:
            ok = False
            if not had_entry:
                with _identity_lock:
                    if isinstance(_identity.get(name), _Uncacheable):
                        _identity.pop(name, None)
    return ok


@functools.lru_cache(maxsize=32)
def _combine_process_identity(code: str, host: str, gpu: str) -> str:
    return hashlib.sha256(
        "\n".join((f"format {_FORMAT_VERSION}", code, host, gpu)).encode()
    ).hexdigest()


def _process_identity() -> str:
    import torch

    if not torch.cuda.is_available():
        raise _Uncacheable("no CUDA device")
    device = torch.accelerator.current_device_index()
    return _combine_process_identity(
        _memoized("code", _code_identity),
        _memoized("host", _host_identity),
        _memoized(f"gpu{device}", lambda: _gpu_identity(device)),
    )


# ---------------------------------------------------------------------------
# Describing the callable and its arguments
# ---------------------------------------------------------------------------


def _is_under(path: str, roots: Iterable[str]) -> bool:
    real = os.path.realpath(path)
    return any(real.startswith(os.path.join(os.path.realpath(r), "")) for r in roots)


def _is_covered_by_code_identity(package: str, path: str, *, full_vllm: bool) -> bool:
    real = os.path.realpath(path)
    for root in _hashed_roots(package):
        real_root = os.path.realpath(root)
        if real.startswith(os.path.join(real_root, "")):
            if package != "vllm" or full_vllm:
                return True
            rel = os.path.relpath(real, real_root).replace(os.sep, "/")
            return _is_vllm_cute_relpath(rel)
    return False


def _source_digest(module_name: str, path: str | None) -> str:
    if not path or not path.endswith(".py"):
        raise _Uncacheable(f"code in {module_name} that cannot be fingerprinted")
    try:
        return _file_digest(path)
    except OSError as e:
        raise _Uncacheable(f"unreadable source of {module_name}: {e}") from e


@functools.cache
def _package_digest(package: str) -> str:
    """Content of an imported top-level package (or single-file module) that
    the code identity does not cover, independent of where it is installed."""
    module = sys.modules.get(package)
    roots = sorted(getattr(module, "__path__", None) or ())
    if not roots:
        return _source_digest(package, getattr(module, "__file__", None))
    try:
        return _files_digest(_package_files(package, roots, binaries=True))
    except OSError as e:
        raise _Uncacheable(f"unreadable files in {package}: {e}") from e


@functools.cache
def _module_identity_cached(module_name: str, full_vllm: bool) -> str:
    """Full name of `module_name` plus whatever identifies its code.

    Hashed packages (and, for `vllm` unless `VLLM_CUTE_AOT_HASH_FULL_VLLM` is
    set, its CuTe-DSL-relevant subtrees) are covered by the code identity, the
    standard library by the Python version and versioned modules by their
    distribution version. Other code is identified by the content of its whole
    top-level package, since a module behaves according to the helpers it
    imports from there. A module whose file lies outside its hashed tree adds
    its own content.
    """
    if module_name == "__main__":
        raise _Uncacheable("code in __main__")
    top = module_name.partition(".")[0]
    if top in sys.stdlib_module_names or top in _VERSIONED_MODULES:
        return module_name
    path = getattr(sys.modules.get(module_name), "__file__", None)
    if top in _SOURCE_PACKAGES + _BINARY_PACKAGES:
        # Names without a file of their own come from the package's hashed
        # extension binaries.
        if path is None or _is_covered_by_code_identity(top, path, full_vllm=full_vllm):
            return module_name
        return f"{module_name}@{_source_digest(module_name, path)}"
    identity = f"{module_name}@{top}:{_package_digest(top)}"
    roots = getattr(sys.modules.get(top), "__path__", None) or ()
    if roots and (path is None or not _is_under(path, roots)):
        identity += f"@{_source_digest(module_name, path)}"
    return identity


def _module_identity(module_name: str) -> str:
    return _module_identity_cached(module_name, bool(envs.VLLM_CUTE_AOT_HASH_FULL_VLLM))


_module_identity.cache_clear = _module_identity_cached.cache_clear  # type: ignore[attr-defined]
_module_identity.cache_info = _module_identity_cached.cache_info  # type: ignore[attr-defined]


class _DynamicScalar:
    """A Python scalar passed for a dynamic (non-Constexpr) numeric parameter.

    It becomes a runtime argument of the compiled function, so only its type
    reaches the traced IR.
    """

    def __init__(self, annotation: type, value: object) -> None:
        self.annotation = annotation
        self.value_type = type(value)


class _TraceOnly:
    """Stands in for a kernel attribute that only tracing sets (layouts, local
    classes); any use after a cache hit raises instead of reading a wrong value.
    """

    def __init__(self, name: str) -> None:
        object.__setattr__(self, "_name", name)

    def _fail(self, *args, **kwargs):
        raise RuntimeError(
            f"{self._name!r} is set while tracing a CuTe DSL kernel and is not "
            "available after a VLLM_CUTE_DSL_AOT_CACHE hit."
        )

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        self._fail()

    __call__ = __bool__ = __int__ = __index__ = __float__ = __len__ = _fail
    __iter__ = __getitem__ = __eq__ = __add__ = __mul__ = _fail


class _Describer:
    """Builds a canonical description of compile inputs.

    Values are described by content; objects reached twice (e.g. one SymInt
    shared by two fake tensors) by their first-visit index, so a description
    captures sharing without depending on `id()`.
    """

    def __init__(self) -> None:
        self._visited: dict[int, int] = {}

    def __call__(self, v: Any, depth: int = 0) -> str:
        if depth > 32:
            raise _Uncacheable("argument nesting is too deep")
        if isinstance(v, enum.Enum):
            return f"enum:{_code(type(v))}.{v.name}"
        if isinstance(v, _PLAIN):
            return f"{type(v).__name__}:{v!r}"
        if isinstance(v, type):
            return f"type:{_code(v)}"
        if isinstance(v, (tuple, list)):
            return f"{type(v).__name__}[{','.join(self(x, depth + 1) for x in v)}]"
        if isinstance(v, (set, frozenset)):
            items = sorted(self(x, depth + 1) for x in v)
            return f"{type(v).__name__}{{{','.join(items)}}}"
        if isinstance(v, dict):
            items = sorted(
                f"{self(k, depth + 1)}={self(x, depth + 1)}" for k, x in v.items()
            )
            return f"{type(v).__name__}{{{','.join(items)}}}"
        if isinstance(v, _DynamicScalar):
            return f"dynamic:{_qualname(v.annotation)}:{v.value_type.__name__}"
        torch = sys.modules.get("torch")
        if torch is not None:
            if isinstance(v, (torch.dtype, torch.device)):
                return f"torch:{v}"
            if isinstance(v, torch.Tensor):
                raise _Uncacheable("a torch.Tensor argument")
        if isinstance(v, types.MethodType):
            return (
                f"method[{self(v.__func__, depth + 1)}|{self(v.__self__, depth + 1)}]"
            )
        if isinstance(v, types.FunctionType):
            v = inspect.unwrap(v)
            parts = [
                f"function:{_module_identity(v.__module__)}:{v.__qualname__}",
                _function_code_digest(v.__code__),
            ]
            if v.__closure__:
                try:
                    cells = [c.cell_contents for c in v.__closure__]
                except ValueError as e:
                    raise _Uncacheable("an unbound closure variable") from e
                parts.append(self(cells, depth + 1))
            parts.append(self(v.__defaults__, depth + 1))
            parts.append(self(v.__kwdefaults__, depth + 1))
            return "|".join(parts)
        if isinstance(v, (types.BuiltinFunctionType, types.ModuleType)):
            return f"{type(v).__name__}:{getattr(v, '__module__', '')}.{v.__name__}"
        if isinstance(v, functools.partial):
            return (
                f"partial[{self(v.func, depth + 1)}|{self(v.args, depth + 1)}"
                f"|{self(v.keywords, depth + 1)}]"
            )
        cls = type(v)
        if _qualname(cls) in _POINTER_TYPES:
            return (
                f"pointer:{self(v._dtype, depth + 1)}|{v._addr_space}"
                f"|{v._assumed_align}"
            )
        if cls.__module__.startswith(("cuda.bindings.driver", "cuda.bindings.runtime")):
            # Streams and contexts are runtime arguments.
            return f"handle:{_qualname(cls)}"
        if hasattr(cls, "__cache_key__") and not any(
            k.__name__.startswith("_Fake") for k in cls.__mro__
        ):
            # from_dlpack tensors, cute pointers and FlashInfer kernel objects
            # use __cache_key__ as their compile key. Tensor stride width is
            # separate. Fake tensors key SymInts by id(), so use their state.
            key = f"cache_key:{_code(cls)}[{self(v.__cache_key__, depth + 1)}]"
            if hasattr(v, "_use_32bit_stride"):
                key += f"|stride32:{self(v._use_32bit_stride, depth + 1)}"
            return key
        if id(v) in self._visited:
            return f"ref:{self._visited[id(v)]}"
        self._visited[id(v)] = len(self._visited)
        return f"object:{_code(cls)}{{{self._state(v, depth)}}}"

    def _state(self, v: Any, depth: int) -> str:
        state = dict(getattr(v, "__dict__", None) or {})
        for klass in type(v).__mro__:
            slots = getattr(klass, "__slots__", ())
            for name in (slots,) if isinstance(slots, str) else slots:
                if name not in ("__dict__", "__weakref__") and hasattr(v, name):
                    state[name] = getattr(v, name)
        if not state and not hasattr(v, "__dict__"):
            raise _Uncacheable(f"an opaque {_qualname(type(v))} argument")
        return ",".join(f"{k}={self(x, depth + 1)}" for k, x in sorted(state.items()))


@functools.cache
def _function_code_digest(code: types.CodeType) -> str:
    def describe(value: Any) -> str:
        if isinstance(value, types.CodeType):
            return repr(
                (
                    value.co_code,
                    tuple(describe(c) for c in value.co_consts),
                    value.co_names,
                    value.co_varnames,
                    value.co_freevars,
                    value.co_cellvars,
                    value.co_argcount,
                    value.co_posonlyargcount,
                    value.co_kwonlyargcount,
                    value.co_flags,
                    value.co_exceptiontable,
                )
            )
        if isinstance(value, tuple):
            return f"tuple:{tuple(describe(c) for c in value)!r}"
        if isinstance(value, frozenset):
            return f"frozenset:{sorted(describe(c) for c in value)!r}"
        if value is Ellipsis or isinstance(value, _PLAIN + (complex,)):
            return f"{type(value).__name__}:{value!r}"
        raise _Uncacheable("an unsupported function constant")

    return hashlib.sha256(describe(code).encode()).hexdigest()


def _qualname(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def _code(cls: type) -> str:
    return f"{_module_identity(cls.__module__)}:{cls.__qualname__}"


def _owner(func: Any) -> Any:
    """The object whose state tracing reads, if any."""
    if isinstance(func, types.MethodType):
        return func.__self__
    if isinstance(func, types.FunctionType):
        return None
    return func


def _resolve_param_annotation(ann: Any, ns: Mapping[str, Any]) -> Any:
    if not isinstance(ann, str) or "[" in ann:
        return ann
    cur: Any = ns
    for part in ann.strip().split("."):
        cur = cur.get(part) if isinstance(cur, Mapping) else getattr(cur, part, None)
        if cur is None:
            return ann
    return cur


def _compute_dynamic_numeric_params(
    target: Any,
    numeric_type: type,
    is_constexpr: Callable[..., bool],
) -> tuple[dict[int, type], dict[str, type]]:
    unwrapped = inspect.unwrap(target)
    try:
        params = list(inspect.signature(unwrapped).parameters.values())
    except (TypeError, ValueError):
        return {}, {}
    ns: dict[str, Any] = dict(getattr(unwrapped, "__globals__", None) or {})
    code = getattr(unwrapped, "__code__", None)
    closure = getattr(unwrapped, "__closure__", None)
    if code is not None and closure is not None:
        for name, cell in zip(code.co_freevars, closure):
            with contextlib.suppress(ValueError):
                ns[name] = cell.cell_contents
    positional_kinds = (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    )
    pos_dynamic: dict[int, type] = {}
    kw_dynamic: dict[str, type] = {}
    for i, param in enumerate(params):
        ann = _resolve_param_annotation(param.annotation, ns)
        if (
            isinstance(ann, type)
            and issubclass(ann, numeric_type)
            and not is_constexpr(ann, param.name, i, unwrapped)
        ):
            if param.kind in positional_kinds:
                pos_dynamic[i] = ann
            kw_dynamic[param.name] = ann
    return pos_dynamic, kw_dynamic


@functools.lru_cache(maxsize=4096)
def _dynamic_numeric_params(
    target: Any,
    numeric_type: type,
    is_constexpr: Callable[..., bool],
) -> tuple[dict[int, type], dict[str, type]]:
    return _compute_dynamic_numeric_params(target, numeric_type, is_constexpr)


def _normalize_args(
    func: Any, args: tuple, kwargs: dict
) -> tuple[list[Any], dict[str, Any]]:
    """Replace scalars bound to dynamic numeric parameters with their type."""
    from cutlass.base_dsl.runtime.jit_arg_adapters import is_arg_annotation_constexpr
    from cutlass.base_dsl.typing import Numeric

    if isinstance(func, types.MethodType):
        target, offset = func.__func__, 1
    elif isinstance(func, types.FunctionType):
        target, offset = func, 0
    else:
        target, offset = type(func).__call__, 1

    if (
        getattr(target, "__hash__", None) is not None
        and getattr(is_arg_annotation_constexpr, "__hash__", None) is not None
    ):
        pos_dynamic, kw_dynamic = _dynamic_numeric_params(
            target, Numeric, is_arg_annotation_constexpr
        )
    else:
        pos_dynamic, kw_dynamic = _compute_dynamic_numeric_params(
            target, Numeric, is_arg_annotation_constexpr
        )

    if pos_dynamic:
        out_args = [
            _DynamicScalar(pos_dynamic[i], value)
            if i in pos_dynamic
            and (type(value) in (bool, int, float) or isinstance(value, Numeric))
            else value
            for i, value in enumerate(args, start=offset)
        ]
    else:
        out_args = list(args)

    if kw_dynamic:
        out_kwargs = {
            k: (
                _DynamicScalar(kw_dynamic[k], v)
                if k in kw_dynamic
                and (type(v) in (bool, int, float) or isinstance(v, Numeric))
                else v
            )
            for k, v in kwargs.items()
        }
    else:
        out_kwargs = dict(kwargs)
    return out_args, out_kwargs


@functools.lru_cache(maxsize=256)
def _parse_options_cached(parser: Callable[[str], Any], options: str) -> Any:
    return parser(options)


def _iter_parsed_options(compile_options: Any, options: Any) -> list[Any]:
    from cutlass.base_dsl.compiler import _parse_compile_options_from_str

    if isinstance(options, str) and len(options) == 0:
        options = None

    parsed = [compile_options]
    if isinstance(options, str) and options:
        if getattr(_parse_compile_options_from_str, "__hash__", None) is not None:
            parsed.append(
                _parse_options_cached(_parse_compile_options_from_str, options)
            )
        else:
            parsed.append(_parse_compile_options_from_str(options))
    elif options is not None:
        raise _Uncacheable(f"options of type {type(options).__name__}")
    return parsed


def _check_options(compile_options: Any, options: Any) -> None:
    for opts in _iter_parsed_options(compile_options, options):
        for cls, option in getattr(opts, "options", {}).items():
            if cls.__name__ in _NO_CACHE_OPTIONS and option.value:
                raise _Uncacheable(f"the compile option {cls.__name__}")


def _has_keep_cubin(compile_options: Any, options: Any) -> bool:
    try:
        parsed = _iter_parsed_options(compile_options, options)
    except Exception:
        return False
    for opts in parsed:
        for cls, option in getattr(opts, "options", {}).items():
            if cls.__name__ == "KeepCUBIN" and getattr(option, "value", False):
                return True
    return False


def _cache_key(compile_callable: Any, func: Any, args: tuple, kwargs: dict) -> str:
    if any(os.environ.get(v, "0") not in ("", "0") for v in _NO_CACHE_ENVS):
        raise _Uncacheable("CuTe DSL is asked for dumps or no caching")
    if any(kwargs.get(k) for k in _NO_CACHE_KWARGS):
        raise _Uncacheable("a trace hook or a precompiled-MLIR compile")
    compile_options = getattr(compile_callable, "_compile_options", None)
    _check_options(compile_options, kwargs.get("options"))
    process = _process_identity()
    environment = _env_identity(os.environ)
    key_args, key_kwargs = _normalize_args(func, args, kwargs)
    describe = _Describer()
    parts = [
        process,
        environment,
        describe(compile_options),
        describe(func),
        describe(key_args),
        describe(key_kwargs),
    ]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


# ---------------------------------------------------------------------------
# Entries
# ---------------------------------------------------------------------------


def _entry_path(directory: str, key: str) -> str:
    return os.path.join(directory, key + _SUFFIX)


def _pack_entry(key: str, metadata: bytes, obj: bytes) -> bytes:
    digest = hashlib.sha256(metadata + obj).digest()
    header = _HEADER.pack(
        _MAGIC, _FORMAT_VERSION, bytes.fromhex(key), len(metadata), len(obj), digest
    )
    return header + metadata + obj


def _unpack_header(key: str, header: bytes, size: int) -> tuple[int, int, bytes]:
    if len(header) < _HEADER.size:
        raise _InvalidEntry("truncated header")
    magic, version, entry_key, meta_len, obj_len, digest = _HEADER.unpack_from(header)
    if magic != _MAGIC or version != _FORMAT_VERSION:
        raise _InvalidEntry("unknown format")
    if entry_key != bytes.fromhex(key):
        raise _InvalidEntry("entry for another key")
    if size != _HEADER.size + meta_len + obj_len:
        raise _InvalidEntry("truncated or oversized entry")
    return meta_len, obj_len, digest


def _unpack_entry(key: str, data: bytes) -> tuple[bytes, bytes]:
    meta_len, _, digest = _unpack_header(key, data[: _HEADER.size], len(data))
    body = memoryview(data)[_HEADER.size :]
    if hashlib.sha256(body).digest() != digest:
        raise _InvalidEntry("checksum mismatch")
    return bytes(body[:meta_len]), bytes(body[meta_len:])


def _check_trusted(directory: str, st: os.stat_result) -> None:
    dir_st = os.stat(directory)
    if dir_st.st_mode & stat.S_IWOTH and not dir_st.st_mode & stat.S_ISVTX:
        raise _InvalidEntry("world-writable cache directory")
    if st.st_mode & stat.S_IWOTH:
        raise _InvalidEntry("world-writable entry")
    if st.st_uid not in (os.geteuid(), 0, dir_st.st_uid):
        raise _InvalidEntry(f"entry owned by untrusted uid {st.st_uid}")


def _read_entry(directory: str, key: str) -> tuple[bytes, bytes] | None:
    """The entry's metadata and object file; None if there is no entry.

    Raises:
        _InvalidEntry: The entry is unreadable, damaged, from another format
            version or written by an untrusted user.

    """
    try:
        with open(_entry_path(directory, key), "rb") as f:
            st = os.fstat(f.fileno())
            _check_trusted(directory, st)
            header = f.read(_HEADER.size)
            meta_len, obj_len, _ = _unpack_header(key, header, st.st_size)
            return _unpack_entry(key, header + f.read(meta_len + obj_len))
    except (FileNotFoundError, NotADirectoryError):
        return None
    except (OSError, MemoryError) as e:
        raise _InvalidEntry(f"unreadable entry: {e}") from e


def _write_entry(
    directory: str,
    key: str,
    metadata: bytes,
    obj: bytes,
    replace: tuple[bytes, bytes] | None = None,
) -> bool:
    """Publish an entry; False if a valid one already exists.

    The entry appears complete or not at all: it is written to a uniquely named
    temporary file and linked into place, which fails rather than replace an
    entry another process published first. A damaged entry is replaced, and so
    is a valid one whose content is `replace` (an entry that failed to load);
    an observed different entry, such as another writer's repair, is kept.
    This check is not a compare-and-swap: concurrent repairs may replace each
    other's complete, same-key entries. Readers still see one coherent entry.
    """
    final = _entry_path(directory, key)
    fd, tmp = tempfile.mkstemp(prefix=f".{key[:16]}.", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(_pack_entry(key, metadata, obj))
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o644)
        try:
            os.link(tmp, final)
            return True
        except FileExistsError:
            pass
        except OSError:
            # Filesystems without hard links: rename, which may replace an
            # equivalent entry published concurrently.
            pass
        try:
            current = _read_entry(directory, key)
        except _InvalidEntry:
            current = None
        if current is not None and current != replace:
            return False
        os.replace(tmp, final)
        return True
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)


def _prepare_cache_dir(directory: str) -> bool | None:
    """Create the directory if needed.

    Returns:
        Whether new entries can be written, or None if the directory does not
        exist and cannot be created.

    """
    try:
        os.makedirs(directory, exist_ok=True)
    except OSError as e:
        if not os.path.isdir(directory):
            logger.warning("Cannot create %s: %s", directory, e)
            return None
    if not os.access(directory, os.W_OK | os.X_OK):
        logger.info("%s is read-only; using existing CuTe DSL AOT entries.", directory)
        return False
    return True


# ---------------------------------------------------------------------------
# Export and load
# ---------------------------------------------------------------------------


def _snapshot_owner(owner: Any) -> dict[str, tuple[Any, bytes | None]]:
    before = {}
    for name, value in (getattr(owner, "__dict__", None) or {}).items():
        try:
            data = pickle.dumps(value)
        except Exception:
            data = None
        before[name] = (value, data)
    return before


def _extract_cubin_bytes(compiled: Any) -> bytes | None:
    artifacts = getattr(compiled, "artifacts", None)
    raw = getattr(artifacts, "CUBIN", None) if artifacts is not None else None
    if raw is None:
        raw = getattr(compiled, "__cubin__", None)
    if isinstance(raw, (bytes, bytearray, memoryview)):
        return bytes(raw)
    if isinstance(raw, str) and os.path.isfile(raw):
        try:
            with open(raw, "rb") as fh:
                return fh.read()
        except OSError:
            return None
    return None


def _export(
    compiled: Any,
    key: str,
    owner: Any,
    before: dict,
    replace: tuple[bytes, bytes] | None,
    *,
    require_cubin: bool = False,
) -> bool:
    """Write the compiled function as an entry, replacing `replace` (an
    entry that failed to load); False if it cannot be written."""
    from cutlass.base_dsl.jit_executor import JitCompiledFunction
    from cutlass.cutlass_dsl.tvm_ffi_provider import (
        TVMFFIJitCompiledFunction,
        TVMFFIJitCompiledFunctionWithKwargs,
    )

    restore, trace_only = {}, []
    state = getattr(owner, "__dict__", None) or {}
    for name, value in state.items():
        try:
            data = pickle.dumps(value)
        except Exception:
            data = None
        if (
            name in before
            and before[name][0] is value
            and (data is None or before[name][1] == data)
        ):
            continue
        if data is None:
            if hasattr(type(owner), name):
                # A hit would expose the class attribute instead.
                return False
            trace_only.append(name)
        else:
            restore[name] = value

    kwargs_spec = None
    if type(compiled) in (
        TVMFFIJitCompiledFunction,
        TVMFFIJitCompiledFunctionWithKwargs,
    ):
        if compiled.execution_args.has_pointer_address_arg_specs:
            return False
        if type(compiled) is TVMFFIJitCompiledFunctionWithKwargs:
            spec, dataclass_args = compiled._vllm_aot_kwargs_spec
            kwargs_spec = {**spec._asdict(), "map_dataclass_to_tuple": dataclass_args}
        tvm_ffi = True
    elif isinstance(compiled, JitCompiledFunction) and not hasattr(
        compiled, "_kwargs_wrapper"
    ):
        tvm_ffi = False
    else:
        return False

    cubin = _extract_cubin_bytes(compiled)
    if require_cubin and not cubin:
        return False
    kernel_info = getattr(compiled, "kernel_info", None)
    if kernel_info is not None:
        try:
            pickle.dumps(kernel_info)
        except Exception:
            kernel_info = None

    prefix = f"vllm_aot_{key[:24]}"
    meta_dict: dict[str, Any] = {
        "prefix": prefix,
        "tvm_ffi": tvm_ffi,
        "kwargs_spec": kwargs_spec,
        "restore": restore,
        "trace_only": trace_only,
        "deleted": sorted(before.keys() - state.keys()),
    }
    if cubin is not None:
        meta_dict["cubin"] = cubin
    if kernel_info is not None:
        meta_dict["kernel_info"] = kernel_info
    metadata = pickle.dumps(meta_dict)
    if tvm_ffi:
        with tempfile.TemporaryDirectory(prefix="vllm-cute-aot-") as tmp:
            path = os.path.join(tmp, "kernel.o")
            compiled.export_to_c(path, prefix)
            with open(path, "rb") as f:
                obj = f.read()
    else:
        obj = compiled.dump_to_object(prefix)
    assert _cache_dir is not None
    if _write_entry(_cache_dir, key, metadata, obj, replace):
        _record("exports")
    else:
        _record("export_existing")
    return True


# What a loaded function provides itself, on the same CUDA library its calls
# use: callers set driver attributes (such as the shared-memory carveout) on the
# kernel they get from `library`.
_LOADED_ATTRIBUTES = frozenset({"to", "library"})
_dsl_compile_lock = threading.RLock()


class _LoadedKernel:
    """A kernel loaded from the cache.

    Calls go straight to the loaded function, and so do `_LOADED_ATTRIBUTES`
    when it has them. Any other attribute (for example `export_to_c`) comes
    from the kernel compiled as usual, on first use, so code written against a
    compiled function keeps working on a hit. Once compiled, that kernel also
    serves calls and `_LOADED_ATTRIBUTES`, so whatever a caller configures
    through an attribute applies to the kernel that runs; settings made on the
    loaded function before that do not carry over. That compile does not pass
    through `cute.compile`, so it is reported to the JIT monitor itself.
    """

    __slots__ = (
        "__weakref__",
        "_name",
        "_fn",
        "_module",
        "_compile_fn",
        "_compiled",
        "_lock",
        "_cubin",
        "_artifacts",
        "_kernel_info",
        "_evicted",
        "_reload_fn",
    )

    def __init__(
        self,
        name: str,
        fn: Callable,
        module: Any,
        compile_fn: Callable,
        *,
        cubin: bytes | None = None,
        kernel_info: Any = None,
        reload_fn: Callable[[], "_LoadedKernel | None"] | None = None,
    ) -> None:
        self._name = name
        self._fn = fn
        # Keeps the loaded object alive while `_fn` points into it.
        self._module = module  # unref: ignore[unused-attribute]
        self._compile_fn = compile_fn
        self._compiled: Any = None
        self._lock = threading.Lock()
        self._cubin = cubin
        self._artifacts = (
            types.SimpleNamespace(CUBIN=cubin) if cubin is not None else None
        )
        self._kernel_info = kernel_info
        self._evicted = False
        self._reload_fn = reload_fn

    def _mark_evicted(self) -> None:
        self._evicted = True
        self._compiled = None

    def _refresh_if_evicted(self) -> None:
        if not self._evicted:
            return
        with self._lock:
            if not self._evicted:
                return
            reloaded = self._reload_fn() if self._reload_fn is not None else None
            if reloaded is not None:
                self._fn = reloaded._fn
                self._module = reloaded._module
                self._cubin = reloaded._cubin
                self._artifacts = reloaded._artifacts
                self._kernel_info = reloaded._kernel_info
                self._compiled = None
            else:
                self._compiled = self._compile_fn()
            self._evicted = False

    def __call__(self, *args, **kwargs):
        if self._evicted:
            self._refresh_if_evicted()
        compiled = self._compiled
        return (self._fn if compiled is None else compiled)(*args, **kwargs)

    @property
    def __cubin__(self) -> Any:
        if self._compiled is None and self._cubin is not None:
            return self._cubin
        return self._compile().__cubin__

    def _compile(self) -> Any:
        from vllm.utils import jit_monitor

        with self._lock:
            if self._compiled is None:
                jit_monitor.report_cutedsl_compile(self._name)
                logger.debug("Compiling AOT cache hit %s for export.", self._name)
                self._compiled = self._compile_fn()
                _record("deferred_compiles")
            return self._compiled

    def __getattr__(self, name: str):
        if name in _LoadedKernel.__slots__ or (
            name.startswith("__") and name.endswith("__")
        ):
            raise AttributeError(name)
        if self._compiled is None:
            if name == "artifacts" and self._artifacts is not None:
                return self._artifacts
            if name == "kernel_info" and self._kernel_info is not None:
                return self._kernel_info
            if name in _LOADED_ATTRIBUTES and hasattr(type(self._fn), name):
                return getattr(self._fn, name)
        return getattr(self._compile(), name)


def _load(
    metadata: bytes, obj: bytes, owner: Any, name: str, compile_fn: Callable
) -> _LoadedKernel:
    import cutlass.cute as cute

    meta = pickle.loads(metadata)
    with tempfile.NamedTemporaryFile(prefix="vllm-cute-aot-", suffix=".o") as f:
        f.write(obj)
        f.flush()
        # load_module reads the object file before returning.
        module = cute.runtime.load_module(f.name, enable_tvm_ffi=meta["tvm_ffi"])
    fn = module[meta["prefix"]]
    if meta["kwargs_spec"] is not None:
        from tvm_ffi.utils import kwargs_wrapper

        fn = kwargs_wrapper.make_kwargs_wrapper(fn, **meta["kwargs_spec"])
    for attr, value in meta["restore"].items():
        setattr(owner, attr, value)
    for attr in meta["trace_only"]:
        setattr(owner, attr, _TraceOnly(attr))
    for attr in meta.get("deleted", ()):
        with contextlib.suppress(AttributeError):
            delattr(owner, attr)
    return _LoadedKernel(
        name,
        fn,
        module,
        compile_fn,
        cubin=meta.get("cubin"),
        kernel_info=meta.get("kernel_info"),
    )


def _name(func: Any) -> str:
    return getattr(func, "__qualname__", None) or type(func).__qualname__


def _func_module(func: Any) -> str:
    if isinstance(func, types.MethodType):
        return (
            getattr(func.__func__, "__module__", "") or type(func.__self__).__module__
        )
    if isinstance(func, types.FunctionType):
        return getattr(func, "__module__", "") or ""
    return type(func).__module__


class _TrackedCuteAotEntry:
    __slots__ = (
        "key",
        "entry_path",
        "func_name",
        "module_name",
        "mtime_ns",
        "size",
        "digest",
        "kernels",
    )

    def __init__(
        self,
        key: str,
        entry_path: str,
        func_name: str,
        module_name: str,
        mtime_ns: int,
        size: int,
        digest: bytes,
    ) -> None:
        self.key = key
        self.entry_path = entry_path
        self.func_name = func_name
        self.module_name = module_name
        self.mtime_ns = mtime_ns
        self.size = size
        self.digest = digest
        self.kernels: list[weakref.ref[Any]] = []


_loaded_entries_lock = threading.Lock()
_loaded_entries: dict[str, _TrackedCuteAotEntry] = {}


def _stat_entry_fingerprint(entry_path: str) -> tuple[int, int, bytes] | None:
    try:
        with open(entry_path, "rb") as fh:
            st = os.fstat(fh.fileno())
            hdr = fh.read(_HEADER.size)
    except OSError:
        return None
    if len(hdr) < _HEADER.size:
        return (st.st_mtime_ns, st.st_size, b"")
    _, _, _, _, _, digest = _HEADER.unpack_from(hdr)
    return (st.st_mtime_ns, st.st_size, digest)


def _track_loaded_entry(
    key: str,
    entry_path: str,
    func_name: str,
    module_name: str,
    kernel_obj: Any,
) -> None:
    fp = _stat_entry_fingerprint(entry_path)
    if fp is None:
        return
    mtime_ns, size, digest = fp
    with _loaded_entries_lock:
        rec = _loaded_entries.get(key)
        if rec is None:
            rec = _TrackedCuteAotEntry(
                key, entry_path, func_name, module_name, mtime_ns, size, digest
            )
            _loaded_entries[key] = rec
        else:
            rec.mtime_ns, rec.size, rec.digest = mtime_ns, size, digest
            rec.kernels = [r for r in rec.kernels if r() is not None]
        with contextlib.suppress(TypeError):
            rec.kernels.append(weakref.ref(kernel_obj))


def _clear_code_identity_caches() -> None:
    with _identity_lock:
        _identity.pop("code", None)
    _combine_process_identity.cache_clear()
    _module_identity.cache_clear()
    _package_digest.cache_clear()


def _evict_from_wrapper_caches(
    evicted_objs: list[Any], affected_modules: set[str]
) -> None:
    import gc

    for obj in evicted_objs:
        if isinstance(obj, _LoadedKernel):
            obj._mark_evicted()
        for ref in gc.get_referrers(obj):
            if isinstance(ref, dict) and ref is not _loaded_entries:
                if "__builtins__" in ref:
                    continue
                for k in [dk for dk, dv in list(ref.items()) if dv is obj]:
                    ref.pop(k, None)
    for mod_name in affected_modules:
        mod = sys.modules.get(mod_name)
        mdict = getattr(mod, "__dict__", None)
        if not isinstance(mdict, dict):
            continue
        for val in list(mdict.values()):
            try:
                cache_clear = object.__getattribute__(val, "cache_clear")
            except AttributeError:
                cache_clear = None
            if callable(cache_clear):
                cache_clear()


def reload_modified_aot_entries(
    patterns: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Evict matching or disk-updated `.cuteaot` entries and upper wrapper caches."""
    import fnmatch as _fnmatch

    t0 = time.perf_counter()
    eff_patterns = list(patterns) if patterns is not None else ["auto"]
    use_auto = any(p.strip().lower() == "auto" for p in eff_patterns)
    explicit = [
        p.strip().lower()
        for p in eff_patterns
        if p.strip() and p.strip().lower() != "auto"
    ]

    def _match(cands: tuple[str, ...]) -> bool:
        low = [c.lower() for c in cands if c]
        for pat in explicit:
            if any(ch in pat for ch in "*?["):
                if any(_fnmatch.fnmatchcase(c, pat) for c in low):
                    return True
            elif any(pat in c for c in low):
                return True
        return False

    evicted_labels: list[str] = []
    evicted_objs: list[Any] = []
    affected_mods: set[str] = set()

    with _loaded_entries_lock:
        items = list(_loaded_entries.items())

    to_remove: list[str] = []
    for key, rec in items:
        cands = (
            rec.func_name,
            rec.module_name,
            f"{rec.module_name}:{rec.func_name}",
            rec.key,
            os.path.basename(rec.entry_path),
        )
        hit = bool(explicit) and _match(cands)
        if not hit and use_auto:
            fp = _stat_entry_fingerprint(rec.entry_path)
            if fp is None or fp != (rec.mtime_ns, rec.size, rec.digest):
                hit = True
        if hit:
            to_remove.append(key)
            evicted_labels.append(f"{rec.module_name}:{rec.func_name}@{rec.key[:12]}")
            if rec.module_name:
                affected_mods.add(rec.module_name)
            for ref in rec.kernels:
                kobj = ref()
                if kobj is not None:
                    evicted_objs.append(kobj)

    if to_remove:
        with _loaded_entries_lock:
            for key in to_remove:
                _loaded_entries.pop(key, None)

    if explicit:
        for mod_name, mod in list(sys.modules.items()):
            if mod is None or not mod_name.startswith(
                ("vllm.", "flashinfer.", "humming.")
            ):
                continue
            mdict = getattr(mod, "__dict__", None)
            if not isinstance(mdict, dict):
                continue
            for attr_name, val in list(mdict.items()):
                is_cache_attr = (
                    "compiled" in attr_name.lower() or "cute" in attr_name.lower()
                )
                if (
                    is_cache_attr
                    and isinstance(val, dict)
                    and val
                    and _match((mod_name, attr_name, f"{mod_name}:{attr_name}"))
                ):
                    val.clear()
                    evicted_labels.append(f"{mod_name}:{attr_name}")
                    affected_mods.add(mod_name)
                try:
                    vdict = object.__getattribute__(val, "__dict__")
                except AttributeError:
                    vdict = None
                inner_cache = (
                    (vdict.get("_compiled_cache") or vdict.get("_compiled"))
                    if isinstance(vdict, dict)
                    else None
                )
                if (
                    isinstance(inner_cache, dict)
                    and inner_cache
                    and _match((mod_name, attr_name, type(val).__qualname__))
                ):
                    inner_cache.clear()
                    evicted_labels.append(f"{mod_name}:{attr_name}")
                    affected_mods.add(mod_name)

    if evicted_objs or affected_mods or use_auto:
        _clear_code_identity_caches()
    if evicted_objs or affected_mods:
        _evict_from_wrapper_caches(evicted_objs, affected_mods)

    return {
        "cute_evicted": sorted(set(evicted_labels)),
        "triton_evicted": [],
        "so_swapped": [],
        "aot_reload_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _timed(name: str, fn: Callable[[], Any]) -> Any:
    start = time.perf_counter()
    try:
        return fn()
    finally:
        _record(name, time.perf_counter() - start)


def maybe_enable_cute_dsl_aot_cache() -> bool:
    """Enable the cache in this process if VLLM_CUTE_DSL_AOT_CACHE is set.

    Must run before the first `cute.compile` of the process. Returns whether
    the cache is enabled.
    """
    global _installed, _cache_dir, _writable
    if _installed:
        return True
    if not envs.VLLM_CUTE_DSL_AOT_CACHE:
        return False

    try:
        from cutlass.base_dsl.compiler import (
            CompileCallable,
            _parse_compile_options_from_str,  # noqa: F401
        )
        from cutlass.cutlass_dsl.tvm_ffi_provider import (
            TVMFFIJitCompiledFunctionWithKwargs,
        )
        from tvm_ffi.utils import kwargs_wrapper  # noqa: F401
    except Exception:
        logger.debug("CuTe DSL is not available; not persisting cute.compile results.")
        return False
    compile_ = getattr(CompileCallable, "_compile", None)
    if compile_ is None:
        logger.warning(
            "VLLM_CUTE_DSL_AOT_CACHE is set, but this CuTe DSL version has no "
            "CompileCallable._compile hook; cute.compile results are not persisted."
        )
        return False

    cache_dir = _resolve_aot_cache_dir()
    writable = _prepare_cache_dir(cache_dir)
    if writable is None:
        return False
    _cache_dir, _writable = cache_dir, writable

    kwargs_init = TVMFFIJitCompiledFunctionWithKwargs.__init__

    @functools.wraps(kwargs_init)
    def _init_keeping_kwargs_spec(self, *args, **kwargs):
        spec = kwargs.get("kwargs_wrapper_spec")
        dataclass_args = list(kwargs.get("map_dataclass_to_tuple") or ())
        kwargs_init(self, *args, **kwargs)
        # A hit rebuilds the same kwargs wrapper around the loaded function.
        self._vllm_aot_kwargs_spec = (spec, dataclass_args)

    @functools.wraps(compile_)
    def _compile(self, func, *args, **kwargs):
        def compile_now():
            with _dsl_compile_lock:
                return compile_(self, func, *args, **kwargs)

        require_cubin = _has_keep_cubin(
            getattr(self, "_compile_options", None), kwargs.get("options")
        )
        start = time.perf_counter()
        try:
            # Both KDA compilers check the concrete TVM-FFI type on return.
            if getattr(func, "__module__", None) in (
                "flashinfer.kda_kernels.sm120_prefill.decomp",
                "flashinfer.kda_kernels.sm120_prefill.fused",
            ):
                raise _Uncacheable("SM120 KDA requires the concrete TVM-FFI callable")
            key = _cache_key(self, func, args, kwargs)
        except Exception as e:
            reason = str(e) if isinstance(e, _Uncacheable) else repr(e)
            logger.debug("Not persisting cute.compile of %s: %s", _name(func), reason)
            _record("uncacheable")
            with _stats_lock:
                _uncacheable_reasons[reason] += 1
            return _timed("compile_s", compile_now)
        _record("key_s", time.perf_counter() - start)

        directory = _cache_dir
        assert directory is not None
        owner = _owner(func)
        name = _name(func)
        mod_name = _func_module(func)
        entry_file = _entry_path(directory, key)
        failed = None

        def _reload_from_disk() -> _LoadedKernel | None:
            try:
                fresh = _read_entry(directory, key)
            except _InvalidEntry:
                return None
            if fresh is None:
                return None
            try:
                reloaded = _load(*fresh, owner, name, compile_now)
            except Exception:
                return None
            _track_loaded_entry(key, entry_file, name, mod_name, reloaded)
            return reloaded

        def lookup():
            nonlocal failed
            try:
                entry = _read_entry(directory, key)
            except _InvalidEntry as e:
                logger.warning(
                    "Ignoring CuTe DSL AOT entry %s: %s",
                    entry_file,
                    e,
                )
                _record("invalid_entries")
                return None
            if entry is None or entry == failed:
                return None
            try:
                kernel = _timed(
                    "load_s", lambda: _load(*entry, owner, name, compile_now)
                )
            except Exception as e:
                logger.warning(
                    "Failed to load %s from %s (%s); compiling it.", name, directory, e
                )
                _record("load_failures")
                # The new export replaces exactly this entry, so it does not
                # fail every later start, but keeps another writer's repair.
                failed = entry
                return None
            kernel._reload_fn = _reload_from_disk
            _track_loaded_entry(key, entry_file, name, mod_name, kernel)
            _record("hits")
            return kernel

        def compile_and_publish():
            _record("misses")
            before = _snapshot_owner(owner)
            with _bypass_compile_cache() if _writable else contextlib.nullcontext():
                compiled = _timed("compile_s", compile_now)
            if _writable:
                try:
                    if not _timed(
                        "export_s",
                        lambda: _export(
                            compiled,
                            key,
                            owner,
                            before,
                            failed,
                            require_cubin=require_cubin,
                        ),
                    ):
                        logger.debug("cute.compile of %s cannot be persisted.", name)
                        _record("export_unsupported")
                    else:
                        _track_loaded_entry(key, entry_file, name, mod_name, compiled)
                except Exception as e:
                    logger.debug("Failed to persist cute.compile of %s: %s", name, e)
                    _record("export_failures")
            return compiled

        return load_or_compile(
            entry_file,
            lookup,
            compile_and_publish,
            writable=_writable,
            record=_record,
        )

    TVMFFIJitCompiledFunctionWithKwargs.__init__ = _init_keeping_kwargs_spec
    CompileCallable._compile = _compile
    _installed = True
    logger.info_once(
        "Persisting cute.compile results in %s (VLLM_CUTE_DSL_AOT_CACHE).",
        _cache_dir,
    )
    return True
