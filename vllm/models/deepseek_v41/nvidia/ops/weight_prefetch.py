# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""L2 prefetch of a DeepSeek-V4.1 decoder layer's projection weights in its
decode steps of up to `MAX_ROWS` rows.

There the projections run on the FP8 GEMV (`kernels/linear/decode_gemv.py`),
which reads its weight copy from L2 about 1.7 times as fast as from DRAM
(RTX PRO 6000, 6 rows: fused_wqa_wkv 9.0 -> 5.3 us, wo_b 5.2 -> 2.9 us),
while each mHC boundary's all-reduce leaves DRAM idle. So a layer, on a side
stream, prefetches its attention projections as its first boundary starts and
its MoE front (router gate and shared expert) as its second does, and joins
the side stream before it returns.

A module's resident weights are its decode GEMV copy where it has one (the
weight such a step reads), else its parameters and buffers; routed experts (a
step reads only the selected ones), memory mapped from the host and regions
above `MAX_REGION_BYTES` stay out.
"""

from collections.abc import Iterator
from dataclasses import fields, is_dataclass

import torch
from torch import nn

from vllm.logger import init_logger
from vllm.model_executor.kernels.l2_prefetch import L2Prefetch
from vllm.model_executor.kernels.linear.decode_gemv import (
    SM12X_DECODE_GEMV,
    decode_gemv_bypasses_layer_to_b12x_zcgemv,
    sm120_decode_gemv_b12x_zcgemv_max_m,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.utils.torch_utils import current_stream

logger = init_logger(__name__)

# Default max rows for SM120 TP8 decode L2 weight prefetch (overridable via
# VLLM_DSV41_L2_PREFETCH_MAX_ROWS; 0 disables).
MAX_ROWS = 288
GEMV_MAX_ROWS = SM12X_DECODE_GEMV.max_rows
MAX_REGION_BYTES = 64 << 20


class LayerWeightPrefetch:
    """The prefetch tables of one decoder layer, `attention` and `ffn` (its
    MoE front), each over its modules' resident weights in the order given;
    built on the first call outside CUDA graph capture.

    Builds both the FP8 GEMV table (`M <= GEMV_MAX_ROWS`) and the packed MXFP8
    table (`GEMV_MAX_ROWS < M <= max_rows`) up front so CUDA Graph captures
    at mid-C (`M=30..288`) prefetch the exact tensors b12x GEMMs read."""

    def __init__(
        self,
        attention: list[nn.Module | None],
        ffn_front: list[nn.Module | None],
        *,
        max_rows: int = MAX_ROWS,
    ):
        self.max_rows = max(0, int(max_rows))
        self.modules = {
            "attention": [m for m in attention if m is not None],
            "ffn": [m for m in ffn_front if m is not None],
        }
        self.tables: dict[str, L2Prefetch] | None = None
        self.zcgemv_tables: dict[str, L2Prefetch] | None = None
        self.packed_tables: dict[str, L2Prefetch] | None = None
        self._zcgemv_max_rows: int = 0
        self.stream: torch.cuda.Stream | None = None

    def launch(self, part: str, num_tokens: int | None = None) -> None:
        """Prefetch `part`'s weights on the side stream, after this stream's
        work so far."""
        if self.tables is None:
            if torch.cuda.is_current_stream_capturing():
                return
            self._build()
        assert self.tables is not None and self.stream is not None
        if (
            self.zcgemv_tables is not None
            and num_tokens is not None
            and 0 < num_tokens <= self._zcgemv_max_rows
        ):
            table_map = self.zcgemv_tables
        else:
            use_gemv = num_tokens is None or num_tokens <= GEMV_MAX_ROWS
            table_map = (
                self.tables
                if use_gemv or self.packed_tables is None
                else self.packed_tables
            )
        table = table_map[part]
        if table.num_chunks == 0:
            return
        self.stream.wait_stream(current_stream())
        with torch.cuda.stream(self.stream):
            table.launch()

    def join(self) -> None:
        if self.stream is not None:
            current_stream().wait_stream(self.stream)

    def _build(self) -> None:
        device = torch.accelerator.current_device_index()
        cuda_dev = torch.device("cuda", device)
        self.tables = {
            part: L2Prefetch(_resident(modules, use_gemv=True), cuda_dev)
            for part, modules in self.modules.items()
        }
        zcgemv_max_rows = sm120_decode_gemv_b12x_zcgemv_max_m()
        self._zcgemv_max_rows = zcgemv_max_rows
        self.zcgemv_tables = (
            {
                part: L2Prefetch(
                    _resident(modules, use_gemv=True, prefer_b12x_zcgemv=True),
                    cuda_dev,
                )
                for part, modules in self.modules.items()
            }
            if zcgemv_max_rows > 0
            else None
        )
        self.packed_tables = (
            {
                part: L2Prefetch(_resident(modules, use_gemv=False), cuda_dev)
                for part, modules in self.modules.items()
            }
            if self.max_rows > GEMV_MAX_ROWS
            else None
        )
        self.stream = _side_stream(device)
        logger.info_once(
            "DSV4.1 decode L2 prefetch (max_rows=%d): %.1f MiB attention, "
            "%.1f MiB MoE front a layer.",
            self.max_rows,
            self.tables["attention"].nbytes / 2**20,
            self.tables["ffn"].nbytes / 2**20,
        )


_streams: dict[int, torch.cuda.Stream] = {}


def _side_stream(device: int) -> torch.cuda.Stream:
    if device not in _streams:
        _streams[device] = torch.cuda.Stream(device=device)
    return _streams[device]


def _resident(
    modules: list[nn.Module],
    *,
    use_gemv: bool = True,
    prefer_b12x_zcgemv: bool = False,
) -> Iterator[torch.Tensor]:
    """The resident weights of `modules`, in the order the modules were
    defined (about the order a step reads them)."""
    for module in modules:
        yield from _resident_tree(
            module, use_gemv=use_gemv, prefer_b12x_zcgemv=prefer_b12x_zcgemv
        )


def _resident_tree(
    module: nn.Module,
    *,
    use_gemv: bool = True,
    prefer_b12x_zcgemv: bool = False,
) -> Iterator[torch.Tensor]:
    if isinstance(module, RoutedExperts):
        return
    yield from _module_weights(
        module, use_gemv=use_gemv, prefer_b12x_zcgemv=prefer_b12x_zcgemv
    )
    for child in module.children():
        yield from _resident_tree(
            child, use_gemv=use_gemv, prefer_b12x_zcgemv=prefer_b12x_zcgemv
        )


def _module_weights(
    module: nn.Module,
    *,
    use_gemv: bool = True,
    prefer_b12x_zcgemv: bool = False,
) -> Iterator[torch.Tensor]:
    gemv = (
        getattr(module, "decode_gemv", None)
        if (
            use_gemv
            and not (
                prefer_b12x_zcgemv and decode_gemv_bypasses_layer_to_b12x_zcgemv(module)
            )
        )
        else None
    )
    packed = (
        None if gemv is not None else getattr(module, "b12x_mxfp8_packed_weight", None)
    )
    packed_w = getattr(packed, "weight", None) if packed is not None else None
    if gemv is not None:
        values: list[object] = [gemv.blocks, gemv.scales]
    elif packed_w is not None:
        values = [
            getattr(packed_w, "values", None),
            getattr(packed_w, "scale_mma", None),
        ]
    else:
        values = [*module._parameters.values(), *module._buffers.values()]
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
