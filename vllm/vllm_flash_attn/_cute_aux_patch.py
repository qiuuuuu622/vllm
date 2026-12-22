# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CuTe-DSL JitArgument / DynamicExpression adapter for FA4 AuxData.

Upstream `flash_attn.cute.utils.AuxData` is a 2-field `NamedTuple(tensors, scalars)`
passed at position 19 of `FlashAttentionForwardSm100.__call__` (and SM90 / bwd).
Without the `JitArgument` / `DynamicExpression` protocol methods, CuTe-DSL
(`cutlass/base_dsl/dsl.py:2300`) emits a `UserWarning` on `AuxData(None, None)`
when it flattens to zero MLIR values and prevents clean `.cuteaot` caching.
"""

from __future__ import annotations

import importlib
import sys
from typing import Any

_PATCHED_CLASSES: set[type] = set()


def _static_types() -> tuple[type, ...]:
    types: list[type] = [int, bool, str, float, bytes, type(None)]
    try:
        import cutlass
        from cutlass.cutlass_dsl import NumericMeta

        const_cls = getattr(cutlass, "Constexpr", None)
        if isinstance(const_cls, type):
            types.append(const_cls)
        if isinstance(NumericMeta, type):
            types.append(NumericMeta)
    except Exception:
        pass
    return tuple(types)


def _iter_dynamic_leaves(value: Any, static_cls: tuple[type, ...]):
    if value is None or isinstance(value, static_cls):
        return
    if isinstance(value, (tuple, list)):
        for item in value:
            yield from _iter_dynamic_leaves(item, static_cls)
        return
    yield value


def _leaf_c_pointers(leaf: Any) -> list[Any]:
    try:
        from cutlass.base_dsl.typing import get_c_pointers

        return list(get_c_pointers(leaf))
    except ImportError:
        return list(leaf.__c_pointers__())


def _leaf_mlir_types(leaf: Any) -> list[Any]:
    try:
        from cutlass.base_dsl.typing import get_mlir_types

        return list(get_mlir_types(leaf))
    except ImportError:
        return list(leaf.__get_mlir_types__())


def _leaf_extract_mlir_values(leaf: Any) -> list[Any]:
    try:
        import cutlass

        return list(cutlass.extract_mlir_values(leaf))
    except ImportError:
        return list(leaf.__extract_mlir_values__())


def _leaf_new_from_mlir_values(leaf: Any, chunk: list[Any]) -> Any:
    try:
        import cutlass

        return cutlass.new_from_mlir_values(leaf, chunk)
    except ImportError:
        return leaf.__new_from_mlir_values__(chunk)


def _rebuild_from_mlir_values(
    template: Any,
    values_iter: Any,
    static_cls: tuple[type, ...],
) -> Any:
    if template is None or isinstance(template, static_cls):
        return template
    if isinstance(template, list):
        return [
            _rebuild_from_mlir_values(item, values_iter, static_cls)
            for item in template
        ]
    if isinstance(template, tuple):
        rebuilt = [
            _rebuild_from_mlir_values(item, values_iter, static_cls)
            for item in template
        ]
        if type(template) is tuple:
            return tuple(rebuilt)
        return type(template)(*rebuilt)

    n_items = len(_leaf_mlir_types(template))
    chunk = [next(values_iter) for _ in range(n_items)]
    return _leaf_new_from_mlir_values(template, chunk)


def _aux_c_pointers(self: Any) -> list[Any]:
    static_cls = _static_types()
    ptrs: list[Any] = []
    for leaf in _iter_dynamic_leaves(tuple(self), static_cls):
        ptrs.extend(_leaf_c_pointers(leaf))
    return ptrs


def _aux_get_mlir_types(self: Any) -> list[Any]:
    static_cls = _static_types()
    mlir_types: list[Any] = []
    for leaf in _iter_dynamic_leaves(tuple(self), static_cls):
        mlir_types.extend(_leaf_mlir_types(leaf))
    return mlir_types


def _aux_extract_mlir_values(self: Any) -> list[Any]:
    static_cls = _static_types()
    values: list[Any] = []
    for leaf in _iter_dynamic_leaves(tuple(self), static_cls):
        values.extend(_leaf_extract_mlir_values(leaf))
    return values


def _aux_new_from_mlir_values(self: Any, values: Any) -> Any:
    static_cls = _static_types()
    it = iter(values)
    rebuilt = [
        _rebuild_from_mlir_values(field_val, it, static_cls) for field_val in self
    ]
    return type(self)(*rebuilt)


def patch_aux_data_class(aux_cls: type) -> type:
    """Attach CuTe-DSL `JitArgument` + `DynamicExpression` protocol to `aux_cls`."""
    if aux_cls in _PATCHED_CLASSES:
        return aux_cls
    if not hasattr(aux_cls, "__c_pointers__"):
        aux_cls.__c_pointers__ = _aux_c_pointers  # type: ignore[attr-defined]
    if not hasattr(aux_cls, "__get_mlir_types__"):
        aux_cls.__get_mlir_types__ = _aux_get_mlir_types  # type: ignore[attr-defined]
    if not hasattr(aux_cls, "__extract_mlir_values__"):
        aux_cls.__extract_mlir_values__ = _aux_extract_mlir_values  # type: ignore[attr-defined]
    if not hasattr(aux_cls, "__new_from_mlir_values__"):
        aux_cls.__new_from_mlir_values__ = _aux_new_from_mlir_values  # type: ignore[attr-defined]
    _PATCHED_CLASSES.add(aux_cls)
    return aux_cls


def ensure_fa4_aux_data_jit_argument(*, import_if_missing: bool = True) -> bool:
    """Patch `AuxData` in `{vllm.vllm_flash_attn,flash_attn}.cute.utils`."""
    patched = False
    for mod_name in ("vllm.vllm_flash_attn.cute.utils", "flash_attn.cute.utils"):
        if import_if_missing:
            try:
                mod = importlib.import_module(mod_name)
            except Exception:
                continue
        else:
            mod = sys.modules.get(mod_name)
            if mod is None:
                continue
        aux_cls = getattr(mod, "AuxData", None)
        if isinstance(aux_cls, type):
            patch_aux_data_class(aux_cls)
            patched = True
    return patched
