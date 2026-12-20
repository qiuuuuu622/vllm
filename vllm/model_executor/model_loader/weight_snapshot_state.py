# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inventory loaded weights, including tensors held by the kernel implementations."""

import types
from collections.abc import Iterator
from typing import Any, NamedTuple

import torch
from torch import nn

_MISSING = object()
# Pure uninitialized runtime scratch tensor attributes that never hold weights
# (e.g. sized by `max_num_batched_tokens`, `max_num_seqs`, `num_speculative_tokens`,
# DBO microbatch count, or ReplaySSM / RecoverSSM runtime state) and must never
# bust snapshot layout digests.
_EXCLUDED_RUNTIME_TENSOR_ATTRS: frozenset[str] = frozenset(
    {
        "topk_indices_buffer",
        "_topk_indices_buffer",
        "packed_decode_scratch",
        "recoverssm_records",
        "recoverssm_verify",
        "_replayssm_rand_seed",
        "_replayssm_rand_seeds",
    }
)
# Runtime scratch container classes held on attention/SSM layers whose source
# modules live inside CuTe-DSL-hashed subtrees (keeping the exclusion here
# avoids editing those files and busting persisted `.cuteaot` caches).
_EXCLUDED_RUNTIME_CLASS_NAMES: frozenset[str] = frozenset(
    {
        "KDARecoverSSMRecords",
        "CuteRecoverSSMVerify",
    }
)


def _resolve_symm_mem_types() -> tuple[type, ...]:
    resolved: list[type] = []
    for mod_name, attr_name in (
        ("torch._C._distributed_c10d", "_SymmetricMemory"),
        ("torch.distributed._symmetric_memory", "_SymmetricMemory"),
    ):
        try:
            mod = __import__(mod_name, fromlist=[attr_name])
            cls = getattr(mod, attr_name, None)
            if isinstance(cls, type) and cls not in resolved:
                resolved.append(cls)
        except Exception:
            continue
    return tuple(resolved)


_SYMM_MEM_TYPES: tuple[type, ...] = _resolve_symm_mem_types()


def _is_symm_mem_handle(obj: Any) -> bool:
    return bool(_SYMM_MEM_TYPES) and isinstance(obj, _SYMM_MEM_TYPES)


def _is_excluded_runtime_object(value: Any) -> bool:
    """Skip distributed communicators, IPC/symmetric-memory handles, and
    explicitly excluded process-local runtime state.

    These objects hold live GPU virtual addresses (peer pointer tables,
    NVLS/MNNVL IPC peer buffers, Lamport counters) that are invalid in later
    processes and would cause Xid-31 illegal memory accesses if restored.
    """
    cls = type(value)
    if (
        getattr(cls, "_exclude_from_weight_snapshot", False)
        or cls.__name__ in _EXCLUDED_RUNTIME_CLASS_NAMES
    ):
        return True
    mod = getattr(cls, "__module__", "") or ""
    if (
        mod == "vllm.distributed"
        or mod.startswith("vllm.distributed.")
        or mod == "torch.distributed"
        or mod.startswith("torch.distributed.")
        or mod.startswith("torch._C._distributed_")
    ):
        return True
    return _is_symm_mem_handle(value)


def _attrs_hold_symm_mem(attrs: list[tuple[str, Any]]) -> bool:
    """True when an object directly owns a PyTorch symmetric-memory handle."""
    if not _SYMM_MEM_TYPES:
        return False
    for _, item in attrs:
        if _is_symm_mem_handle(item):
            return True
        if isinstance(item, (list, tuple)):
            for elem in item:
                if _is_symm_mem_handle(elem):
                    return True
                if isinstance(elem, (list, tuple)) and any(
                    _is_symm_mem_handle(sub) for sub in elem
                ):
                    return True
        elif isinstance(item, dict) and any(
            _is_symm_mem_handle(val) for val in item.values()
        ):
            return True
    return False


class SnapshotState(NamedTuple):
    tensors: dict[str, torch.Tensor]
    scales: dict[str, dict[str, float]]


def _iter_attrs(value: Any) -> Iterator[tuple[str, Any]]:
    visited: set[str] = set()
    try:
        obj_dict = object.__getattribute__(value, "__dict__")
    except AttributeError:
        obj_dict = None
    if isinstance(obj_dict, dict):
        for attr, item in obj_dict.items():
            visited.add(attr)
            yield attr, item
    seen_slots: set[str] = set()
    for base in type(value).__mro__:
        slots = base.__dict__.get("__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for slot in slots:
            if slot in ("__dict__", "__weakref__"):
                continue
            if slot.startswith("__") and not slot.endswith("__"):
                slot = f"_{base.__name__.lstrip('_')}{slot}"
            if slot in visited or slot in seen_slots:
                continue
            seen_slots.add(slot)
            descriptor = base.__dict__.get(slot)
            if isinstance(descriptor, types.MemberDescriptorType):
                try:
                    item = descriptor.__get__(value, type(value))
                except AttributeError:
                    continue
            else:
                item = getattr(value, slot, _MISSING)
                if item is _MISSING:
                    continue
            yield slot, item


def _walk(
    value: Any, key: str, depth: int, seen: set[int]
) -> Iterator[tuple[str, torch.Tensor]]:
    if isinstance(value, torch.Tensor):
        yield key, value
        return
    if depth == 0 or isinstance(value, (nn.Module, type, str, bytes)):
        return
    if id(value) in seen:
        return
    seen.add(id(value))
    if isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            yield from _walk(item, f"{key}[{i}]", depth - 1, seen)
    elif isinstance(value, dict):
        for index, item in value.items():
            if isinstance(index, (str, int)):
                yield from _walk(item, f"{key}[{index!r}]", depth - 1, seen)
    else:
        if _is_excluded_runtime_object(value):
            return
        attrs = list(_iter_attrs(value))
        if _attrs_hold_symm_mem(attrs):
            return
        for attr, item in attrs:
            if attr in _EXCLUDED_RUNTIME_TENSOR_ATTRS:
                continue
            yield from _walk(item, f"{key}.{attr}", depth - 1, seen)


def _byte_span(tensor: torch.Tensor) -> tuple[int, int]:
    extent = 1 + sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
    )
    start = tensor.data_ptr()
    return start, start + extent * tensor.element_size()


def _distinct_memory(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Each byte once: a tensor inside another's bytes (a view of it, or the
    unified-address device alias of pinned host memory) restores with it."""
    spans = {key: _byte_span(tensor) for key, tensor in tensors.items()}
    kept: dict[str, torch.Tensor] = {}
    reach = -1
    for key in sorted(spans, key=lambda k: (spans[k][0], -spans[k][1], k)):
        start, end = spans[key]
        # Every kept span starts at or before this one, so the one reaching
        # furthest contains it whenever it reaches past its end.
        if end <= reach:
            continue
        kept[key] = tensors[key]
        reach = end
    return kept


def collect_state(model: nn.Module) -> SnapshotState:
    tensors: dict[str, torch.Tensor] = {}
    scales: dict[str, dict[str, float]] = {}
    seen: set[int] = set()
    for name, module in model.named_modules():
        for attr, value in _iter_attrs(module):
            if (
                attr == "_modules"
                or attr.startswith("__")
                or attr in _EXCLUDED_RUNTIME_TENSOR_ATTRS
            ):
                continue
            if attr.endswith("_scale_float") and isinstance(value, float):
                scales.setdefault(name, {})[attr] = value
            for key, tensor in _walk(value, f"{name}/{attr}", 6, seen):
                if tensor.numel() and (
                    tensor.device.type != "cpu" or tensor.is_pinned()
                ):
                    tensors[key] = tensor

    return SnapshotState(dict(sorted(_distinct_memory(tensors).items())), scales)


def describe_state(state: SnapshotState) -> list[dict[str, Any]]:
    return [
        {
            "key": key,
            "device": tensor.device.type,
            "shape": list(tensor.shape),
            "stride": list(tensor.stride()),
            "dtype": str(tensor.dtype),
            "nbytes": tensor.nbytes,
        }
        for key, tensor in state.tensors.items()
    ]


def restore_scales(model: nn.Module, scales: dict[str, dict[str, float]]) -> None:
    for name, attrs in scales.items():
        module = model.get_submodule(name)
        for attr, scale in attrs.items():
            setattr(module, attr, scale)
