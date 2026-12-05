# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""L2 prefetch of a DeepSeek-V4.1 decoder layer's projection weights in its
decode steps of up to `max_rows` rows.

Small decode steps (`<= GEMV_MAX_ROWS`) run projections on the FP8 GEMV
(`kernels/linear/decode_gemv.py`), while larger decode steps (`GEMV_MAX_ROWS
< M <= max_rows`) run on the `b12x` packed kernels (`b12x_*_packed_weight`).
Both are DRAM-bandwidth bound on SM120 while each mHC boundary's all-reduce
leaves DRAM idle. So a layer, on a side stream, prefetches its attention
projections as its first boundary starts and its MoE front (router gate and
shared expert) as its second does, and joins the side stream before it returns.

Two tables are built per part: one over the decode GEMV weight copies for
`M <= GEMV_MAX_ROWS` and one over the `b12x` packed weights (excluding
`_decode_gemv_*` buffers) for `M > GEMV_MAX_ROWS`. Routed experts (a step reads
only the selected ones), memory mapped from the host and regions above
`MAX_REGION_BYTES` stay out.
"""

from collections.abc import Iterator
from dataclasses import fields, is_dataclass

import torch
from torch import nn

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.kernels.l2_prefetch import L2Prefetch
from vllm.model_executor.kernels.linear.decode_gemv import (
    _DECODE_GEMV_BLOCKS_BUFFER,
    _DECODE_GEMV_SCALES_BUFFER,
    SM12X_DECODE_GEMV,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.utils.torch_utils import current_stream

logger = init_logger(__name__)

GEMV_MAX_ROWS = SM12X_DECODE_GEMV.max_rows
DEFAULT_MAX_ROWS = 288
MAX_ROWS = DEFAULT_MAX_ROWS
MAX_REGION_BYTES = 64 << 20

_DECODE_GEMV_BUFFERS = frozenset(
    (_DECODE_GEMV_BLOCKS_BUFFER, _DECODE_GEMV_SCALES_BUFFER)
)
_PACKED_WEIGHT_ATTRS = (
    "b12x_mxfp8_packed_weight",
    "b12x_nvfp4_packed_weight",
    "b12x_tensor_fp8_packed_weight",
)


class LayerWeightPrefetch:
    """The prefetch tables of one decoder layer, `attention` and `ffn` (its
    MoE front), each over its modules' resident weights in the order given;
    built on the first call outside CUDA graph capture."""

    def __init__(
        self,
        attention: list[nn.Module | None],
        ffn_front: list[nn.Module | None],
        *,
        max_rows: int | None = None,
    ):
        self.max_rows = max(
            0,
            int(envs.VLLM_DSV41_L2_PREFETCH_MAX_ROWS if max_rows is None else max_rows),
        )
        self.modules = {
            "attention": [m for m in attention if m is not None],
            "ffn": [m for m in ffn_front if m is not None],
        }
        self.tables: dict[str, L2Prefetch] | None = None
        self.packed_tables: dict[str, L2Prefetch] | None = None
        self.stream: torch.cuda.Stream | None = None

    def launch(self, part: str, num_tokens: int | None = None) -> None:
        """Prefetch `part`'s weights on the side stream, after this stream's
        work so far."""
        if self.tables is None:
            if torch.cuda.is_current_stream_capturing():
                return
            self._build()
        assert (
            self.tables is not None
            and self.packed_tables is not None
            and self.stream is not None
        )
        tables = (
            self.tables
            if num_tokens is None or num_tokens <= GEMV_MAX_ROWS
            else self.packed_tables
        )
        self.stream.wait_stream(current_stream())
        with torch.cuda.stream(self.stream):
            tables[part].launch()

    def join(self) -> None:
        if self.stream is not None:
            current_stream().wait_stream(self.stream)

    def _build(self) -> None:
        device = torch.accelerator.current_device_index()
        cuda_device = torch.device("cuda", device)
        gemv_tables: dict[str, L2Prefetch] = {}
        packed_tables: dict[str, L2Prefetch] = {}
        for part, modules in self.modules.items():
            gemv_tensors = list(_resident(modules, prefer_decode_gemv=True))
            packed_tensors = list(_resident(modules, prefer_decode_gemv=False))
            gemv_table = L2Prefetch(gemv_tensors, cuda_device)
            gemv_tables[part] = gemv_table
            if _tensor_keys(packed_tensors) == _tensor_keys(gemv_tensors):
                packed_tables[part] = gemv_table
            else:
                packed_tables[part] = L2Prefetch(packed_tensors, cuda_device)
        self.tables = gemv_tables
        self.packed_tables = packed_tables
        self.stream = _side_stream(device)
        logger.info_once(
            "DSV4.1 decode L2 prefetch (max_rows=%d): "
            "gemv %.1f MiB attention / %.1f MiB MoE front, "
            "packed %.1f MiB attention / %.1f MiB MoE front a layer.",
            self.max_rows,
            self.tables["attention"].nbytes / 2**20,
            self.tables["ffn"].nbytes / 2**20,
            self.packed_tables["attention"].nbytes / 2**20,
            self.packed_tables["ffn"].nbytes / 2**20,
        )


_streams: dict[int, torch.cuda.Stream] = {}


def _side_stream(device: int) -> torch.cuda.Stream:
    if device not in _streams:
        _streams[device] = torch.cuda.Stream(device=device)
    return _streams[device]


def _tensor_keys(tensors: list[torch.Tensor]) -> list[tuple[int, int, int]]:
    return [(t.data_ptr(), t.numel(), t.element_size()) for t in tensors]


def _resident(
    modules: list[nn.Module], *, prefer_decode_gemv: bool = True
) -> Iterator[torch.Tensor]:
    """The resident weights of `modules`, in the order the modules were
    defined (about the order a step reads them)."""
    for module in modules:
        yield from _resident_tree(module, prefer_decode_gemv=prefer_decode_gemv)


def _resident_tree(
    module: nn.Module, *, prefer_decode_gemv: bool = True
) -> Iterator[torch.Tensor]:
    if isinstance(module, RoutedExperts):
        return
    yield from _module_weights(module, prefer_decode_gemv=prefer_decode_gemv)
    for child in module.children():
        yield from _resident_tree(child, prefer_decode_gemv=prefer_decode_gemv)


def _packed_weight(module: nn.Module) -> object | None:
    for attr in _PACKED_WEIGHT_ATTRS:
        packed = getattr(module, attr, None)
        if packed is not None:
            return packed
    return None


def _module_weights(
    module: nn.Module, *, prefer_decode_gemv: bool = True
) -> Iterator[torch.Tensor]:
    gemv = getattr(module, "decode_gemv", None) if prefer_decode_gemv else None
    if gemv is not None:
        values: list[object] = [gemv.blocks, gemv.scales]
    elif (packed := _packed_weight(module)) is not None:
        values = [packed, *module._parameters.values()]
    else:
        values = [
            *module._parameters.values(),
            *(
                buf
                for name, buf in module._buffers.items()
                if name not in _DECODE_GEMV_BUFFERS
            ),
        ]
    for tensor in _tensors(values):
        storage = tensor.untyped_storage()
        if (
            tensor.is_cuda
            and 0 < storage.nbytes() <= MAX_REGION_BYTES
            and _in_device_memory(storage.data_ptr())
        ):
            yield tensor


def _tensors(value: object) -> Iterator[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        yield value
    elif is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            yield from _tensors(getattr(value, field.name))
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _tensors(item)


def _in_device_memory(address: int) -> bool:
    """Whether `address` is device memory, not host memory mapped for the
    device (offloaded weights read over PCIe)."""
    import cuda.bindings.driver as driver

    err, kind = driver.cuPointerGetAttribute(
        driver.CUpointer_attribute.CU_POINTER_ATTRIBUTE_MEMORY_TYPE, address
    )
    return err == driver.CUresult.CUDA_SUCCESS and int(kind) == int(
        driver.CUmemorytype.CU_MEMORYTYPE_DEVICE
    )
