# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inventory loaded weights, including tensors held by the kernel implementations."""

import types
from collections.abc import Iterator
from typing import Any, NamedTuple

import torch
from torch import nn

_MISSING = object()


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
        for attr, item in _iter_attrs(value):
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
            if attr == "_modules" or attr.startswith("__"):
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
