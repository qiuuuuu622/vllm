# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reuse `cute.compile` results across processes (VLLM_CUTE_DSL_COMPILE_CACHE).

`cute.compile` forces `no_cache`, so every process re-runs the full
MLIR -> PTX -> cubin pipeline for every CuTe DSL kernel it compiles.

With the variable set, compile-only builds go through CuTe DSL's own caches:
the in-memory one, then the file cache under `CUTE_DSL_CACHE_DIR` (default
`<VLLM_CACHE_ROOT>/cute_dsl`). The key is CuTe DSL's module hash, which covers
the traced IR, the compile-affecting environment, the compile options and the
DSL version. CuTe DSL builds the TVM-FFI wrapper after the compiler passes from
the call's argument spec (dtypes, static and symbolic shapes and strides,
alignment, devices, streams, keyword arguments) rather than from the IR, so a
trace-finalize hook adds a digest of that spec to the traced module before it
is hashed: calls whose specs differ never share an entry. A TVM-FFI compile
whose spec has no stable text stays uncached. Tracing still runs to compute
the key; only compilation is skipped. CuTe DSL publishes each entry with a
unique temporary directory and a rename and checks a CRC32 on load.
`CUTE_DSL_NO_CACHE`, `CUTE_DSL_KEEP`, `CUTE_DSL_KEEP_*` and
`CUTE_DSL_DISABLE_FILE_CACHING` keep their meaning.
"""

import contextlib
import enum
import functools
import hashlib
import importlib
import inspect
import os
import threading
from collections.abc import Iterator
from typing import Any

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)

_installed: bool = False
_compile_state = threading.local()
# Module attribute holding the TVM-FFI spec digest, which CuTe DSL hashes with
# the traced IR.
_SPEC_ATTRIBUTE = "vllm.tvm_ffi_spec"
# What the hooks read from CuTe DSL's per-compile setup.
_SETUP_FIELDS = frozenset(
    {
        "no_cache",
        "compile_only",
        "function_name",
        "sig",
        "canonicalized_args",
        "canonicalized_kwargs",
    }
)


@contextlib.contextmanager
def _bypass_compile_cache() -> Iterator[None]:
    previous = getattr(_compile_state, "bypass", False)
    _compile_state.bypass = True
    try:
        yield
    finally:
        _compile_state.bypass = previous


def _cache_opted_out(envar: object) -> bool:
    """Whether CuTe DSL's own settings ask for uncached builds."""
    return any(
        getattr(envar, name, False)
        for name in ("no_cache", "keep_ptx", "keep_cubin", "keep_sass")
    )


def _spec_text(value: Any) -> str:
    """Process-independent text of a TVM-FFI argument spec.

    Raises:
        ValueError: The spec holds a value whose text depends on the process.

    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return repr(value)
    if isinstance(value, enum.Enum):
        return f"{type(value).__qualname__}.{value.name}"
    if isinstance(value, (list, tuple)):
        return f"[{','.join(map(_spec_text, value))}]"
    if isinstance(value, dict):
        items = sorted(f"{_spec_text(k)}:{_spec_text(v)}" for k, v in value.items())
        return f"{{{','.join(items)}}}"
    if isinstance(value, type) or inspect.isroutine(value):
        return f"<{value.__module__}.{value.__qualname__}>"
    cls = type(value)
    if cls.__module__.startswith("cutlass.base_dsl.tvm_ffi_builder"):
        # Spec parameters. Arguments that share a dynamic dimension share its
        # variable name.
        fields = (f"{k}={_spec_text(v)}" for k, v in sorted(vars(value).items()))
        return f"{cls.__qualname__}({','.join(fields)})"
    text = repr(value)
    if " at 0x" in text:
        raise ValueError(f"unstable value {text}")
    return f"{cls.__module__}.{cls.__qualname__}:{text}"


def _tvm_ffi_spec_digest(dsl: Any, func_body: Any, setup: Any) -> str:
    """Digest of what CuTe DSL builds this call's TVM-FFI wrapper from."""
    if getattr(dsl, "_tvm_ffi_args_spec_converter", None) is None:
        # CuTe DSL attaches its default converter the same way before it
        # builds the wrapper.
        from cutlass.cute._tvm_ffi_args_spec_converter import (
            attach_args_spec_converter,
        )

        attach_args_spec_converter(dsl)
    spec = dsl._tvm_ffi_args_spec_converter(
        setup.function_name,
        setup.sig,
        setup.canonicalized_args,
        setup.canonicalized_kwargs,
    )
    text = f"{func_body.__name__}\0{_spec_text(spec)}"
    return hashlib.sha256(text.encode()).hexdigest()


def _ensure_dir(path: str) -> bool:
    try:
        os.makedirs(path, exist_ok=True)
    except OSError as e:
        if not os.path.isdir(path):
            logger.warning("Cannot create CuTe DSL cache directory %s: %s", path, e)
            return False
    return True


def maybe_enable_cute_dsl_compile_cache() -> bool:
    """Enable the cache in this process if VLLM_CUTE_DSL_COMPILE_CACHE is set.

    Must run before the first `cute.compile` of the process. Returns whether
    the cache is enabled.
    """
    global _installed
    if _installed:
        return True
    if not envs.VLLM_CUTE_DSL_COMPILE_CACHE:
        return False

    try:
        from cutlass.base_dsl.compiler import (
            CompileOptions,
            KeepCUBIN,
            KeepPTX,
            KeepSASS,
        )
        from cutlass.base_dsl.dsl import BaseDSL

        cache_helpers: Any = importlib.import_module("cutlass.base_dsl.cache_helpers")
    except Exception:
        logger.debug("CuTe DSL is not available; not caching cute.compile results.")
        return False

    try:
        supported_options = {
            KeepPTX,
            KeepCUBIN,
            KeepSASS,
        } <= CompileOptions().options.keys()
    except Exception:
        supported_options = False
    if not supported_options:
        logger.warning(
            "VLLM_CUTE_DSL_COMPILE_CACHE is set, but this CuTe DSL version has "
            "no supported Keep compile options; cute.compile results are not cached."
        )
        return False

    load_ir = getattr(cache_helpers, "load_ir", None)
    try:
        params = inspect.signature(load_ir).parameters if callable(load_ir) else {}
        supported_load = (
            tuple(params) == ("file", "asBytecode", "bytecode_reader")
            and all(
                p.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
                for p in params.values()
            )
            and params["asBytecode"].default is False
            and params["bytecode_reader"].default is None
        )
    except (TypeError, ValueError):
        supported_load = False
    if not supported_load or not callable(load_ir):
        logger.warning(
            "VLLM_CUTE_DSL_COMPILE_CACHE is set, but this CuTe DSL version has "
            "no supported cache_helpers.load_ir hook; cute.compile results "
            "are not cached."
        )
        return False

    prepare = getattr(BaseDSL, "_prepare_compilation", None)
    setup_cls = getattr(BaseDSL, "_CompilationSetup", None)
    setup_fields = getattr(setup_cls, "__dataclass_fields__", {})
    if (
        prepare is None
        or not _SETUP_FIELDS.issubset(setup_fields)
        or not callable(getattr(BaseDSL, "register_trace_finalize_hook", None))
    ):
        logger.warning(
            "VLLM_CUTE_DSL_COMPILE_CACHE is set, but this CuTe DSL version has "
            "no supported BaseDSL._prepare_compilation or trace-finalize hook; "
            "cute.compile results are not cached."
        )
        return False

    cache_dir = os.environ.get("CUTE_DSL_CACHE_DIR") or os.path.join(
        envs.VLLM_CACHE_ROOT, "cute_dsl"
    )
    # CuTe DSL creates the directory outside its error handling on every
    # write, so a directory that cannot exist would fail compiles.
    if not _ensure_dir(cache_dir):
        return False
    os.environ["CUTE_DSL_CACHE_DIR"] = cache_dir

    def _key_tvm_ffi_spec(dsl, module, function_name):
        # Runs right before CuTe DSL hashes the traced module.
        pending = getattr(_compile_state, "tvm_ffi_spec", None)
        _compile_state.tvm_ffi_spec = None
        if pending is not None and pending[0] == function_name:
            module.operation.attributes[_SPEC_ATTRIBUTE] = (
                cache_helpers.ir.StringAttr.get(pending[1], context=module.context)
            )

    @functools.wraps(prepare)
    def _prepare_compilation(self, funcBody, *args, **kwargs):
        setup = prepare(self, funcBody, *args, **kwargs)
        _compile_state.tvm_ffi_spec = None
        # cute.compile is the compile-only entry point and the only one that
        # forces no_cache; keep the cache off when CuTe DSL's own settings
        # ask for it.
        if not (
            setup.compile_only
            and setup.no_cache
            and not getattr(_compile_state, "bypass", False)
            and not _cache_opted_out(getattr(self, "envar", None))
            and not any(
                self.compile_options.options[option].value
                for option in (KeepPTX, KeepCUBIN, KeepSASS)
            )
        ):
            return setup
        if getattr(self.compile_options, "enable_tvm_ffi", False):
            # The module hash does not cover the argument spec CuTe DSL builds
            # the TVM-FFI wrapper from after the passes; the hook adds it.
            try:
                digest = _tvm_ffi_spec_digest(self, funcBody, setup)
            except Exception as e:
                logger.debug(
                    "Not caching cute.compile of %s: no TVM-FFI spec key (%r).",
                    setup.function_name,
                    e,
                )
                return setup
            self.register_trace_finalize_hook(_key_tvm_ffi_spec)
            _compile_state.tvm_ffi_spec = (setup.function_name, digest)
        setup.no_cache = False
        return setup

    @functools.wraps(load_ir)
    def _load_ir(file, asBytecode=False, bytecode_reader=None):
        # The original creates its own context, so wrapping it in a context
        # would still leave a thread pool alive for every loaded module.
        assert "mlir" in file
        func_name = file.split(".mlir")[0].split("dsl_")[-1]
        with cache_helpers.ir.Context() as ctx:
            ctx.enable_multithreading(False)
            with open(file, "rb" if asBytecode else "r") as f:
                module = (
                    bytecode_reader(f)
                    if bytecode_reader
                    else cache_helpers.ir.Module.parse(f.read())
                )
        return func_name, module

    cache_helpers.load_ir = _load_ir
    BaseDSL._prepare_compilation = _prepare_compilation
    _installed = True
    logger.info_once(
        "Caching cute.compile results in %s (VLLM_CUTE_DSL_COMPILE_CACHE).",
        cache_dir,
    )
    return True
