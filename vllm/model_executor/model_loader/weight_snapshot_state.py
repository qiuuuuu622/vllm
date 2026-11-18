# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inventory loaded weights, including tensors held by the kernel implementations."""

from collections.abc import Iterator
from typing import Any, NamedTuple

import torch
from torch import nn


class SnapshotState(NamedTuple):
    tensors: dict[str, torch.Tensor]
    scales: dict[str, dict[str, float]]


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
    elif hasattr(value, "__dict__"):
        for attr, item in vars(value).items():
            yield from _walk(item, f"{key}.{attr}", depth - 1, seen)


def collect_state(model: nn.Module) -> SnapshotState:
    tensors: dict[str, torch.Tensor] = {}
    scales: dict[str, dict[str, float]] = {}
    seen: set[int] = set()
    views: set[tuple] = set()
    for name, module in model.named_modules():
        for attr, value in vars(module).items():
            if attr == "_modules" or attr.startswith("__"):
                continue
            if attr.endswith("_scale_float") and isinstance(value, float):
                scales.setdefault(name, {})[attr] = value
            for key, tensor in _walk(value, f"{name}/{attr}", 6, seen):
                if not tensor.numel():
                    continue
                if not (tensor.is_cuda or tensor.is_pinned()):
                    continue
                identity = (
                    tensor.device,
                    tensor.data_ptr(),
                    tensor.dtype,
                    tuple(tensor.shape),
                    tensor.stride(),
                )
                if identity not in views:
                    views.add(identity)
                    tensors[key] = tensor

    return SnapshotState(dict(sorted(tensors.items())), scales)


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
