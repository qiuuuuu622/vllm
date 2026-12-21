# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified portable AOT cache root, concurrency budget, and bundle CLI."""

from __future__ import annotations

import argparse
import io
import json
import os
import platform
import tarfile
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

PathLike = str | os.PathLike[str]
CACHE_LAYERS = (
    "cute_dsl_aot", "cute_dsl", "torch_compile_cache", "torchinductor", "triton",
    "flashinfer",
)
_TORCH_PORTABLE_ENTRY, _AUTO_COMPILE_ENV = "torch_portable_cache.bin", {}
_THREAD_KEYS = (
    "TORCHINDUCTOR_COMPILE_THREADS", "MAX_JOBS", "CMAKE_BUILD_PARALLEL_LEVEL"
)

def available_cpu_count() -> int:
    with suppress(AttributeError, OSError):
        if (cpus := len(os.sched_getaffinity(0))) > 0:
            return cpus
    return max(1, os.cpu_count() or 16)

def _cpu_share(
    lws: int | None, cpu_count: int | None, floor: int,
    env: Mapping[str, str] | None = None,
) -> int:
    raw = (os.environ if env is None else env).get("LOCAL_WORLD_SIZE", "").strip()
    world = int(raw) if lws is None and raw.isdigit() and int(raw) > 0 else (lws or 0)
    if world <= 0:
        with suppress(Exception):
            from vllm.model_executor.warmup import scheduler as sched

            world = max(1, sched.get_local_rank_and_world_size()[1])
    cpus = max(1, available_cpu_count() if cpu_count is None else int(cpu_count))
    return max(floor, min(64, cpus // max(1, int(world or 1))))

def compute_per_process_compile_jobs(
    local_world_size: int | None = None, *, cpu_count: int | None = None
) -> int:
    return _cpu_share(local_world_size, cpu_count, 4)

def compute_compile_worker_budget(
    local_world_size: int | None = None, *, explicit_workers: int | None = None,
    cpu_count: int | None = None, environ: Mapping[str, str] | None = None,
) -> int:
    if explicit_workers and int(explicit_workers) > 0:
        return int(explicit_workers)
    raw = (os.environ if environ is None else environ).get(
        "VLLM_AOT_COMPILE_WORKERS", ""
    ).strip()
    return int(raw) if raw.isdigit() and int(raw) else _cpu_share(
        local_world_size, cpu_count, 1, environ
    )

def ensure_default_compile_concurrency(local_world_size: int | None = None) -> int:
    jobs = compute_per_process_compile_jobs(local_world_size=local_world_size)
    for key in _THREAD_KEYS:
        if not (cur := os.environ.get(key)) or cur == _AUTO_COMPILE_ENV.get(key):
            os.environ[key] = _AUTO_COMPILE_ENV[key] = str(jobs)
    return jobs

def ensure_default_compile_cache_dirs(
    cache_root: str | None = None, *, local_world_size: int | None = None
) -> tuple[str, str]:
    import vllm.envs as envs

    root = os.path.abspath(os.path.expanduser(cache_root or envs.VLLM_CACHE_ROOT))
    out: list[str] = []
    for key, sub in (
        ("TORCHINDUCTOR_CACHE_DIR", "torchinductor"), ("TRITON_CACHE_DIR", "triton")
    ):
        cur, nm = os.environ.get(key), os.path.normpath(os.environ.get(key) or "")
        is_tmp = sub == "torchinductor" and os.path.basename(nm).startswith(
            "torchinductor_"
        ) and nm.startswith(("/tmp/", "/private/tmp/", "/var/folders/"))
        if not cur or cur == _AUTO_COMPILE_ENV.get(key) or is_tmp:
            os.environ[key] = _AUTO_COMPILE_ENV[key] = cur = os.path.join(root, sub)
            with suppress(OSError):
                os.makedirs(cur, exist_ok=True)
        out.append(cur)
    ensure_default_compile_concurrency(local_world_size=local_world_size)
    return out[0], out[1]

def normalize_cpu_arch(arch: str | None = None) -> str:
    raw = (platform.machine() if arch is None else arch).strip().lower()
    return "x86_64" if raw in ("x86_64", "amd64", "x64") else (
        "aarch64" if raw in ("aarch64", "arm64") else (raw or "unknown")
    )

def normalize_gpu_arch(arch: str | None) -> str | None:
    return (arch.strip().lower().replace("sm_", "sm") or None) if arch else None

def normalize_cute_dsl_arch(arch: str) -> str:
    norm = normalize_gpu_arch(arch) or ""
    suf = "a" if norm.startswith("sm") and norm[2:] and norm[-1].isdigit() else ""
    return f"sm_{norm[2:]}{suf}" if norm.startswith("sm") else norm

def build_aot_cache_env(
    cache_root: PathLike, *, local_world_size: int | None = None,
    compile_workers: int | None = None, cpu_count: int | None = None,
) -> dict[str, str]:
    p = Path(cache_root).expanduser().resolve()
    j = str(compute_per_process_compile_jobs(local_world_size, cpu_count=cpu_count))
    wk = str(compute_compile_worker_budget(
        local_world_size, explicit_workers=compile_workers, cpu_count=cpu_count
    ))
    dirs = {
        k: str(p / d) for k, d in (
            ("VLLM_CUTE_DSL_AOT_CACHE_DIR", "cute_dsl_aot"),
            ("CUTE_DSL_CACHE_DIR", "cute_dsl"), ("TRITON_CACHE_DIR", "triton"),
            ("TORCHINDUCTOR_CACHE_DIR", "torchinductor"),
            ("FLASHINFER_WORKSPACE_BASE", "flashinfer"),
        )
    }
    return dirs | {
        "VLLM_CACHE_ROOT": str(p), "VLLM_CUTE_DSL_AOT_CACHE": "1",
        "VLLM_CUTE_DSL_COMPILE_CACHE": "1", "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
        "TORCHINDUCTOR_AUTOGRAD_CACHE": "1", "TRITON_CACHE_AUTOTUNING": "1",
        "VLLM_AOT_COMPILE_WORKERS": wk, "TORCHINDUCTOR_COMPILE_THREADS": j,
        "MAX_JOBS": j, "CMAKE_BUILD_PARALLEL_LEVEL": j,
    }

def configure_aot_cache_env(
    cache_root: PathLike, *, local_world_size: int | None = None,
    compile_workers: int | None = None, overwrite: bool = False,
) -> dict[str, str]:
    em = build_aot_cache_env(cache_root, local_world_size=local_world_size,
                             compile_workers=compile_workers)
    for layer in CACHE_LAYERS:
        (Path(em["VLLM_CACHE_ROOT"]) / layer).mkdir(parents=True, exist_ok=True)
    for k, v in em.items():
        if overwrite or k not in os.environ or os.getenv(k) == _AUTO_COMPILE_ENV.get(k):
            os.environ[k] = v
    return em

def _is_transient(n: str) -> bool:
    return n == "__pycache__" or n.endswith((".lock", ".tmp")) or (
        n.startswith(".tmp") or (n.startswith(".") and ".tmp" in n)
    )

def pack_aot_cache_bundle(
    cache_root: PathLike, output_path: PathLike, *, gpu_arch: str | None = None,
    tp: int | None = None, ep: int | None = None,
    include_in_process_torch_artifacts: bool = True,
) -> dict[str, Any]:
    from vllm.utils.artifact_cache import atomic_write_bytes

    root = Path(cache_root).expanduser().resolve()
    out = Path(output_path).expanduser().resolve()
    torch_ver, cute_id, portable = "absent", None, None
    norm_gpu = normalize_gpu_arch(gpu_arch or os.environ.get("CUTE_DSL_ARCH"))
    with suppress(Exception):
        import torch

        torch_ver = str(torch.__version__)
        if norm_gpu is None and torch.cuda.is_available():
            maj, min_ = torch.cuda.get_device_capability(0)
            norm_gpu = f"sm{maj}{min_}a"
        sfn = getattr(getattr(torch, "compiler", None), "save_cache_artifacts", None)
        if include_in_process_torch_artifacts and callable(sfn) and (res := sfn()):
            portable = res[0] if isinstance(res[0], bytes) and res[0] else None
    with suppress(Exception):
        from vllm.utils import cute_dsl_aot_cache as aot

        cute_id = aot._code_identity()
    layer_stats, collected = {}, []
    for layer in CACHE_LAYERS:
        ldir, fn_cnt, byte_cnt = root / layer, 0, 0
        for dp, dns, fns in os.walk(ldir) if ldir.is_dir() else ():
            dns[:] = sorted(d for d in dns if not _is_transient(d))
            for fn in sorted(f for f in fns if not _is_transient(f)):
                if (fp := Path(dp) / fn).is_file() and not fp.is_symlink():
                    collected.append((f"{layer}/{fp.relative_to(ldir).as_posix()}", fp))
                    fn_cnt, byte_cnt = fn_cnt + 1, byte_cnt + fp.stat().st_size
        layer_stats[layer] = {"files": fn_cnt, "bytes": byte_cnt}
    tot_f = sum(v["files"] for v in layer_stats.values())
    tot_b = sum(v["bytes"] for v in layer_stats.values())
    manifest: dict[str, Any] = {
        "version": 1, "cpu_arch": normalize_cpu_arch(), "gpu_arch": norm_gpu,
        "tp": tp, "ep": ep, "python_version": platform.python_version(),
        "torch_version": torch_ver, "cute_code_identity": cute_id,
        "torch_portable_artifacts_bytes": len(portable or b""), "layers": layer_stats,
        "total_files": tot_f, "total_bytes": tot_b,
    }
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as tf:
        items = [("manifest.json", json.dumps(manifest, sort_keys=True).encode())]
        if portable:
            items.append((_TORCH_PORTABLE_ENTRY, portable))
        for arc, data in items + [(a, fp.read_bytes()) for a, fp in collected]:
            ti = tarfile.TarInfo(name=arc)
            ti.size, ti.mtime, ti.mode, ti.uid, ti.gid = len(data), 0, 0o644, 0, 0
            tf.addfile(ti, io.BytesIO(data))
    if not atomic_write_bytes(out, buf.getvalue()):
        raise OSError(f"Failed to write AOT bundle {out}")
    return manifest

def unpack_aot_cache_bundle(
    bundle_path: PathLike, cache_root: PathLike, *, expect_cpu_arch: str | None = None,
    expect_gpu_arch: str | None = None, load_in_process_torch_artifacts: bool = False,
) -> dict[str, Any]:
    from vllm.utils.artifact_cache import atomic_write_bytes

    bundle = Path(bundle_path).expanduser().resolve()
    root = Path(cache_root).expanduser().resolve()
    t_cpu = normalize_cpu_arch(expect_cpu_arch)
    t_gpu = normalize_gpu_arch(expect_gpu_arch)
    with tarfile.open(bundle, "r:gz") as tf:
        has_mf = "manifest.json" in tf.getnames()
        mf = tf.extractfile("manifest.json") if has_mf else None
        manifest = json.loads(mf.read().decode()) if mf else None
        if not isinstance(manifest, dict) or manifest.get("version") != 1:
            raise ValueError(f"Invalid AOT bundle manifest in {bundle}")
        if (b_cpu := normalize_cpu_arch(str(manifest.get("cpu_arch", "")))) != t_cpu:
            raise ValueError(f"Incompatible bundle CPU arch: {b_cpu!r} != {t_cpu!r}")
        b_gpu = normalize_gpu_arch(manifest.get("gpu_arch"))
        if t_gpu and b_gpu and b_gpu != t_gpu:
            raise ValueError(f"Incompatible bundle GPU arch: {b_gpu!r} != {t_gpu!r}")
        root.mkdir(parents=True, exist_ok=True)
        for m in tf.getmembers():
            parts = Path(m.name).parts
            if m.name == "manifest.json" or m.isdir():
                continue
            if not m.isfile() or m.name.startswith("/") or ".." in parts:
                raise ValueError(f"Unsafe tar member {m.name!r}")
            if (st := tf.extractfile(m)) is None:
                continue
            data = st.read()
            if m.name == _TORCH_PORTABLE_ENTRY and load_in_process_torch_artifacts:
                import torch

                fn = getattr(torch.compiler, "load_cache_artifacts", None)
                if callable(fn):
                    fn(data)
            elif (
                parts[0] in CACHE_LAYERS and not _is_transient(parts[-1])
                and not atomic_write_bytes(root / m.name, data)
            ):
                raise OSError(f"Failed to unpack {root / m.name}")
    return manifest

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m vllm.utils.aot_cache_bundle")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pe, pp = sub.add_parser("env"), sub.add_parser("pack")
    pu, pr = sub.add_parser("unpack"), sub.add_parser("precompile-cute")
    for p, req in ((pe, True), (pp, True), (pu, True), (pr, False)):
        p.add_argument("--cache-root", required=req)
    for p in (pe, pr):
        p.add_argument("-j", "--workers", type=int)
    for p, r, td, ed in ((pp, False, None, None), (pr, True, 8, 1)):
        p.add_argument("--arch", required=r)
        p.add_argument("--tp", type=int, default=td)
        p.add_argument("--ep", type=int, default=ed)
    pe.add_argument("--local-world-size", type=int)
    pe.add_argument("--format", choices=("shell", "json"), default="shell")
    pp.add_argument("--output", required=True)
    pu.add_argument("--bundle", required=True)
    pu.add_argument("--expect-cpu-arch")
    pu.add_argument("--expect-gpu-arch")
    pr.add_argument("--model-config", default="kimi_k31")
    pr.add_argument("--max-tokens", type=int, default=16384)
    a = ap.parse_args(argv)
    if a.cmd == "env":
        res = configure_aot_cache_env(a.cache_root, local_world_size=a.local_world_size,
                                      compile_workers=a.workers, overwrite=True)
        if a.format != "json":
            print("\n".join(f"export {k}={v}" for k, v in res.items()))
            return 0
    elif a.cmd == "pack":
        res = pack_aot_cache_bundle(a.cache_root, a.output, gpu_arch=a.arch, tp=a.tp,
                                    ep=a.ep)
    elif a.cmd == "unpack":
        res = unpack_aot_cache_bundle(a.bundle, a.cache_root,
                                      expect_cpu_arch=a.expect_cpu_arch,
                                      expect_gpu_arch=a.expect_gpu_arch)
    else:
        from vllm.model_executor.warmup import cutedsl_warmup as cw

        s = cw.resolve_model_precompile_specs(a.model_config, arch=a.arch, tp=a.tp,
                                              ep=a.ep, max_tokens=a.max_tokens)
        res = cw.precompile_cute_specs(s, cache_root=a.cache_root, arch=a.arch,
                                       workers=a.workers)
    print(json.dumps(res, sort_keys=True))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
