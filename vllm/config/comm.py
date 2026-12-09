# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Literal

from vllm.config.utils import CompileFactors, config, get_compile_factors

AllReduceSelection = Literal["tables", "cost_model"]


@config
class CommConfig:
    """Configuration for collective communication backends."""

    all_reduce_selection: AllReduceSelection = "tables"
    """How each all-reduce picks its backend. `"tables"` applies the tuned
    per-architecture size tables and the startup per-point PCIe calibration
    curves in their priority order. `"cost_model"` also times every
    tensor-parallel backend at startup (cached on disk), fits a piecewise
    Hockney model `alpha + beta * bytes` per backend and execution mode, and
    picks the feasible backend with the lowest predicted cost; an execution
    mode whose fit misses by more than 10% keeps the tables."""

    lossy_all_reduce: bool = False
    """Let all-reduce backends that change numerics compete: the INT8 codec of
    the FlashInfer PCIe IPC all-reduce, the INT8 all-gather leg of the PCIe DMA
    ring and quantized ROCm QuickReduce (`VLLM_ROCM_QUICK_REDUCE_QUANTIZATION`).
    Off, every all-reduce is lossless."""

    pcie_dma_all_reduce: bool = False
    """Prepare the FlashInfer B12X PCIe copy-engine ring for tensor-parallel
    all-reduces of at least 512 KiB (SM120 PCIe systems), which take it where
    its calibration curve, or the cost model, beats NCCL. The ring sends INT8 on
    its all-gather leg with `lossy_all_reduce` and BF16 otherwise."""

    def compile_factors(self) -> CompileFactors:
        """Each field only changes which kernel the all-reduce custom op
        launches, never the traced graph, so none enters the compile hash. A
        field added later is hashed unless it is listed here."""
        return get_compile_factors(
            self, {"all_reduce_selection", "lossy_all_reduce", "pcie_dma_all_reduce"}
        )
