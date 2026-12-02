# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING

import torch
from torch.distributed import ProcessGroup

import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import get_current_vllm_config_or_none
from vllm.distributed.device_communicators.all_reduce_utils import (
    NCCL_SYMM_MEM_ALL_REDUCE_CONFIG,
    should_nccl_symm_mem_ag_rs,
    should_nccl_symm_mem_allreduce,
)
from vllm.distributed.device_communicators.pynccl import register_nccl_symmetric_ops
from vllm.distributed.device_communicators.pynccl_allocator import (
    is_symmetric_memory_enabled,
    is_symmetric_memory_tensor,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform

from ..utils import StatelessProcessGroup
from .aiter_custom_all_reduce import AiterCustomAllreduce
from .base_device_communicator import DeviceCommunicatorBase
from .pcie_dma_ring import SHARDED_OPS

if TYPE_CHECKING:
    from .pcie_dma_ring import PcieDmaRing

logger = init_logger(__name__)

# Since NCCL 2.29.2, ncclSymkPickKernel accepts registered input with
# non-registered output for ReduceScatter (ncclSymSendRegRecvNonreg).
NCCL_DIRECT_SYMM_RS_OUTPUT_MIN_VERSION = 22902

# 16-byte alignment keeps packed rows valid for both PCIe IPC and the DMA ring.
_ALL_GATHERV_PACK_ALIGN_BYTES = 16
# Below this gathered byte volume on the PyNccl fallback (no PCIe IPC / DMA),
# ncclGroupStart/End coalescing avoids eager pack/unpack launch overhead.
_ALL_GATHERV_PACK_NCCL_MIN_BYTES = 512 << 10
# Above this gathered byte volume, unpack HBM copy exceeds a 2nd DMA launch,
# so DMA-eligible tensors run zero-copy while smaller tensors pack together.
_ALL_GATHERV_PACK_DMA_MAX_BYTES = 32 << 20


class CudaCommunicator(DeviceCommunicatorBase):
    def __init__(
        self,
        cpu_group: ProcessGroup,
        device: torch.device | None = None,
        device_group: ProcessGroup | None = None,
        unique_name: str = "",
        global_ranks: list[int] | None = None,
        global_world_size: int | None = None,
        tcp_store_group: StatelessProcessGroup | None = None,
        use_all2all: bool = False,
    ):
        super().__init__(
            cpu_group,
            device,
            device_group,
            unique_name,
            global_ranks,
            global_world_size,
            use_all2all=use_all2all,
        )
        # Match the group name exactly so ETP does not enable TP-only backends.
        group_kind = unique_name.split(":")[0]
        if group_kind != "tp":
            # custom allreduce or torch symm mem can be used only by tp
            use_custom_allreduce = False
            use_torch_symm_mem = False
            use_flashinfer_allreduce = False
            use_flashinfer_pcie_ipc_allreduce = False
            use_aiter_allreduce = False
            int8_allreduce_min_mb = 0
            # DCP splits TP's ranks, so its gathers and scatters share the ring.
            dma_ag_rs_min_mb = (
                envs.VLLM_AG_RS_PCIE_DMA_MIN_MB
                if group_kind == "dcp" and not envs.VLLM_BATCH_INVARIANT
                else 0
            )
        else:
            from vllm.distributed.parallel_state import _ENABLE_CUSTOM_ALL_REDUCE

            use_custom_allreduce = _ENABLE_CUSTOM_ALL_REDUCE
            use_torch_symm_mem = envs.VLLM_ALLREDUCE_USE_SYMM_MEM
            # FlashInfer all-reduce does not provide a fixed reduction order.
            use_flashinfer_allreduce = (
                envs.VLLM_ALLREDUCE_USE_FLASHINFER and not envs.VLLM_BATCH_INVARIANT
            )
            use_flashinfer_pcie_ipc_allreduce = (
                envs.VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC
                and not envs.VLLM_BATCH_INVARIANT
            )
            int8_allreduce_min_mb = (
                0 if envs.VLLM_BATCH_INVARIANT else envs.VLLM_ALLREDUCE_INT8_MIN_MB
            )
            dma_ag_rs_min_mb = (
                0 if envs.VLLM_BATCH_INVARIANT else envs.VLLM_AG_RS_PCIE_DMA_MIN_MB
            )
            # Neither AITER nor QuickReduce all-reduce has a fixed reduction order.
            use_aiter_allreduce = (
                use_custom_allreduce
                and not envs.VLLM_BATCH_INVARIANT
                and bool(rocm_aiter_ops.is_custom_all_reduce_enabled())
            )

        self.use_custom_allreduce = use_custom_allreduce
        self.use_torch_symm_mem = use_torch_symm_mem
        self.use_flashinfer_allreduce = use_flashinfer_allreduce
        self.use_flashinfer_pcie_ipc_allreduce = use_flashinfer_pcie_ipc_allreduce
        self.use_aiter_allreduce = use_aiter_allreduce

        # lazy import to avoid documentation build error
        from vllm.distributed.device_communicators.custom_all_reduce import (
            CustomAllreduce,
        )
        from vllm.distributed.device_communicators.flashinfer_all_reduce import (
            FlashInferAllReduce,
        )
        from vllm.distributed.device_communicators.flashinfer_pcie_ipc_all_reduce import (  # noqa: E501
            FlashInferPcieIpcAllGather,
            FlashInferPcieIpcAllReduce,
        )
        from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
        from vllm.distributed.device_communicators.quick_all_reduce import (
            QuickAllReduce,
        )
        from vllm.distributed.device_communicators.symm_mem import SymmMemCommunicator

        self.pynccl_comm: PyNcclCommunicator | None = None
        if self.world_size > 1:
            self.pynccl_comm = PyNcclCommunicator(
                group=self.cpu_group if tcp_store_group is None else tcp_store_group,
                device=self.device,
            )
            if is_symmetric_memory_enabled():
                register_nccl_symmetric_ops(self.pynccl_comm)

        self.ca_comm: CustomAllreduce | None = None
        self.qr_comm: QuickAllReduce | None = None
        self.symm_mem_comm: SymmMemCommunicator | None = None
        self.fi_ar_comm: FlashInferAllReduce | None = None
        self.fi_pcie_ipc_ar_comm: FlashInferPcieIpcAllReduce | None = None
        self.fi_pcie_ipc_ag_comm: FlashInferPcieIpcAllGather | None = None
        self._owns_fi_pcie_ipc_comms: bool = False
        self.pcie_dma_ring: PcieDmaRing | None = None
        self._owns_pcie_dma_ring: bool = False
        self.aiter_ar_comm: AiterCustomAllreduce | None = None
        self.use_aiter_ag_rs: bool = False
        self.use_aiter_tp_all_gather: bool = False

        # cuMem graph buffers cannot be IPC-registered; capture copies them instead.
        config = get_current_vllm_config_or_none()
        register = config is None or not config.use_cumem_cudagraph_pool

        if use_torch_symm_mem and current_platform.is_cuda():
            self.symm_mem_comm = SymmMemCommunicator(
                group=self.cpu_group,
                device=self.device,
            )

        if self.use_flashinfer_allreduce and self.world_size > 1:
            self.fi_ar_comm = FlashInferAllReduce(
                group=self.cpu_group,
                device=self.device,
            )

        if (
            self.use_flashinfer_pcie_ipc_allreduce
            and self.world_size > 1
            and self.device_group is not None
        ):
            self.fi_pcie_ipc_ar_comm = FlashInferPcieIpcAllReduce(
                group=self.device_group,
                tune_group=self.cpu_group,
                device=self.device,
                all_gather_reduce_scatter=envs.VLLM_TP_AG_RS_USE_FLASHINFER_PCIE_IPC,
                rs_codec=(
                    config.kernel_config.pcie_ipc_rs_codec
                    if config is not None
                    else "bf16"
                ),
            )
            self.fi_pcie_ipc_ag_comm = FlashInferPcieIpcAllGather(
                group=self.device_group,
                tune_group=self.cpu_group,
                device=self.device,
            )
            self._owns_fi_pcie_ipc_comms = True
        elif group_kind == "dcp":
            self._maybe_share_tp_pcie_ipc()

        if (
            (int8_allreduce_min_mb > 0 or dma_ag_rs_min_mb > 0)
            and current_platform.is_cuda()
            and self.world_size > 1
            and self.device_group is not None
        ):
            shared_dma_ring = (
                group_kind == "dcp"
                and int8_allreduce_min_mb == 0
                and dma_ag_rs_min_mb > 0
                and self._maybe_share_tp_pcie_dma_ring(dma_ag_rs_min_mb << 20)
            )
            if not shared_dma_ring:
                from vllm.distributed.device_communicators import pcie_dma_ring

                replay_numels: tuple[int, ...] = ()
                shard_numels: tuple[int, ...] = ()
                if config is not None and config.model_config is not None:
                    hidden = config.model_config.get_hidden_size()
                    tokens = config.scheduler_config.max_num_batched_tokens
                    replay_numels = tuple(
                        hidden * (1 << i) for i in range(tokens.bit_length())
                    ) + (hidden * tokens,)
                    # Cover model hidden-state shards plus a fine-grained byte
                    # ladder (128 KiB <= 4 MiB, 256 KiB <= 8 MiB, 512 KiB above)
                    # so retargeted DMA graphs avoid over-transferring padding
                    # on ring hops k >= 1 for packed SP/MoE and DCP KV gathers.
                    shard_rows = -(-tokens // self.world_size)
                    max_shard_elems = min(
                        hidden * shard_rows, (256 << 20) // (2 * self.world_size)
                    )
                    min_shard_elems = max(
                        256, (dma_ag_rs_min_mb << 20) // (2 * self.world_size)
                    )
                    shard_ladder: set[int] = {
                        hidden * rows for rows in range(64, shard_rows + 64, 64)
                    }
                    for step_elems, limit_elems in (
                        (64 << 10, 2 << 20),
                        (128 << 10, 4 << 20),
                        (256 << 10, max_shard_elems),
                    ):
                        hi = min(limit_elems, max_shard_elems)
                        lo = max(
                            step_elems,
                            ((min_shard_elems + step_elems - 1) // step_elems)
                            * step_elems,
                        )
                        if lo <= hi:
                            shard_ladder.update(range(lo, hi + 1, step_elems))
                    shard_numels = tuple(
                        sorted(n for n in shard_ladder if n <= max_shard_elems)
                    )
                dma_rs_codec = (
                    ""
                    if envs.VLLM_BATCH_INVARIANT or dma_ag_rs_min_mb <= 0
                    else envs.VLLM_RS_PCIE_DMA_CODEC
                )
                self.pcie_dma_ring = pcie_dma_ring.PcieDmaRing(
                    group=self.device_group,
                    device=self.device,
                    all_reduce_min_bytes=int8_allreduce_min_mb << 20,
                    sharded_min_bytes=dma_ag_rs_min_mb << 20,
                    max_bytes=256 << 20,
                    replay_numels=replay_numels,
                    shard_numels=shard_numels,
                    rs_codec=dma_rs_codec,
                )
                self._owns_pcie_dma_ring = True

        if self.use_aiter_allreduce and self.world_size > 1:
            self.aiter_ar_comm = AiterCustomAllreduce(
                group=self.cpu_group,
                device=self.device,
                register_graph_buffers=register,
            )

        if use_custom_allreduce and self.aiter_ar_comm is None and self.world_size > 1:
            # Initialize a custom fast all-reduce implementation.
            self.ca_comm = CustomAllreduce(
                group=self.cpu_group,
                device=self.device,
                symm_mem_enabled=(
                    self.symm_mem_comm is not None and not self.symm_mem_comm.disabled
                ),
                register_graph_buffers=register,
            )

        # AITER custom all-gather/reduce-scatter DP-attention dispatch/combine.
        # AITER requires a torch.distributed-registered group and exchanges IPC
        # handles via the default store; stateless groups satisfy neither.
        # Only StatelessGroupCoordinator passes tcp_store_group, so this checks
        # the property AITER depends on rather than the feature that currently
        # creates stateless groups (elastic EP).
        if (
            "dp" in unique_name
            and tcp_store_group is None
            and self.world_size in (2, 4, 8)
            and current_platform.is_rocm()
            and rocm_aiter_ops.is_custom_all_reduce_enabled()
        ):
            self.aiter_ar_comm = AiterCustomAllreduce(
                group=self.cpu_group,
                device=self.device,
                register_graph_buffers=register,
            )
            if self.aiter_ar_comm.disabled:
                self.aiter_ar_comm = None
            else:
                self.use_aiter_ag_rs = True
        elif self.aiter_ar_comm is not None and self.world_size in (2, 4, 8):
            from vllm.platforms.rocm import get_cdna_version

            self.use_aiter_tp_all_gather = get_cdna_version() in (3, 4)

        if (
            use_custom_allreduce
            and self.world_size > 1
            and current_platform.is_rocm()
            and not envs.VLLM_BATCH_INVARIANT
        ):
            # Initialize a custom quick all-reduce implementation for AMD.
            # Quick reduce is designed as a complement to custom allreduce
            # (vLLM's or AITER's), so it is initialized for either backend.
            # Based on quickreduce (https://github.com/mk1-project/quickreduce).
            # On ROCm, 'use_custom_allreduce==True' means it must currently be
            # an MI300 series.
            self.qr_comm = QuickAllReduce(group=self.cpu_group, device=self.device)

        if self.world_size > 1:
            self._log_all_reduce_backend_selection()

        if self.use_all2all:
            if self.all2all_backend in ("naive", "allgather_reducescatter"):
                from .all2all import AgRsAll2AllManager

                self.all2all_manager = AgRsAll2AllManager(
                    self.cpu_group, tcp_store_group
                )
            elif self.all2all_backend == "deepep_high_throughput":
                from .all2all import DeepEPHTAll2AllManager

                self.all2all_manager = DeepEPHTAll2AllManager(
                    self.cpu_group, tcp_store_group
                )
            elif self.all2all_backend == "deepep_low_latency":
                from .all2all import DeepEPLLAll2AllManager

                self.all2all_manager = DeepEPLLAll2AllManager(
                    self.cpu_group, tcp_store_group
                )
            elif self.all2all_backend == "mori" and self._mori_ep_v2():
                from .all2all import MoriEPv2All2AllManager

                self.all2all_manager = MoriEPv2All2AllManager(self.cpu_group)
            elif self.all2all_backend in (
                "mori_high_throughput",
                "mori_low_latency",
                "mori",
            ):
                if self.all2all_backend != "mori":
                    logger.warning_once(
                        "'%s' is deprecated and will be removed in a future release. "
                        "Use 'mori', which picks the MoRI kernels automatically.",
                        self.all2all_backend,
                    )
                from .all2all import MoriAll2AllManager

                self.all2all_manager = MoriAll2AllManager(
                    self.cpu_group, self.all2all_backend
                )
            elif self.all2all_backend == "deepep_v2":
                from .all2all import DeepEPV2All2AllManager

                self.all2all_manager = DeepEPV2All2AllManager(
                    self.cpu_group,
                    tcp_store_group,
                    device_group=self.device_group,
                )
            elif self.all2all_backend == "moonep":
                from .all2all import MoonEPAll2AllManager

                self.all2all_manager = MoonEPAll2AllManager(
                    self.cpu_group,
                    tcp_store_group,
                    device_group=self.device_group,
                )
            elif self.all2all_backend == "mooncake_ep":
                from .mooncake_ep import MooncakeEPAll2AllManager

                self.all2all_manager = MooncakeEPAll2AllManager(
                    self.cpu_group, tcp_store_group
                )
            elif self.all2all_backend == "nixl_ep":
                from .all2all import NixlEPAll2AllManager

                self.all2all_manager = NixlEPAll2AllManager(
                    self.cpu_group, tcp_store_group
                )
            elif (
                self.all2all_backend == "flashinfer_all2allv"
                or self.all2all_backend == "flashinfer_nvlink_two_sided"
            ):
                if self.all2all_backend == "flashinfer_all2allv":
                    logger.warning_once(
                        "'flashinfer_all2allv' is deprecated and has been renamed to"
                        "'flashinfer_nvlink_two_sided'. It will be removed in a future"
                        "release."
                    )
                from .all2all import FlashInferNVLinkTwoSidedManager

                self.all2all_manager = FlashInferNVLinkTwoSidedManager(
                    self.cpu_group, tcp_store_group
                )
            elif self.all2all_backend == "flashinfer_nvlink_one_sided":
                from .all2all import FlashInferNVLinkOneSidedManager

                self.all2all_manager = FlashInferNVLinkOneSidedManager(self.cpu_group)
            elif self.all2all_backend == "flashinfer_ep_low_latency":
                from .all2all import FlashInferEPLLAll2AllManager

                self.all2all_manager = FlashInferEPLLAll2AllManager(
                    self.cpu_group, tcp_store_group
                )
            elif self.all2all_backend == "flashinfer_rdma":
                from .all2all import FlashInferRdmaAll2AllManager

                self.all2all_manager = FlashInferRdmaAll2AllManager(
                    self.cpu_group, tcp_store_group
                )
            elif self.all2all_backend == "passthrough":
                from .all2all import PassThroughAll2AllManager

                self.all2all_manager = PassThroughAll2AllManager(
                    self.cpu_group, tcp_store_group
                )
            else:
                raise ValueError(f"Unknown all2all backend: {self.all2all_backend}")

            logger.info_once(
                "Using %s all2all manager.",
                self.all2all_manager.__class__.__name__,
                scope="global",
            )

    @staticmethod
    def _mori_ep_v2() -> bool:
        config = get_current_vllm_config_or_none()
        return config is not None and bool(config.parallel_config.mori_ep_v2)

    def _maybe_share_tp_pcie_ipc(self) -> None:
        """Share TP's FlashInfer PCIe IPC workspaces when DCP spans the exact
        same ordered ranks on the same device."""
        if self.world_size <= 1 or self.device_group is None:
            return
        from vllm.distributed import parallel_state

        tp_group = parallel_state._TP
        if tp_group is None or tp_group.device_communicator is None:
            return
        tp_comm = tp_group.device_communicator
        if not isinstance(tp_comm, CudaCommunicator):
            return
        if tp_comm.fi_pcie_ipc_ar_comm is None and tp_comm.fi_pcie_ipc_ag_comm is None:
            return
        if (
            list(self.ranks) != list(tp_comm.ranks)
            or self.rank_in_group != tp_comm.rank_in_group
            or self.device != tp_comm.device
        ):
            return
        self.fi_pcie_ipc_ar_comm = tp_comm.fi_pcie_ipc_ar_comm
        self.fi_pcie_ipc_ag_comm = tp_comm.fi_pcie_ipc_ag_comm
        self._owns_fi_pcie_ipc_comms = False
        logger.info_once(
            "Group '%s' shares FlashInfer PCIe IPC workspaces with '%s' (ranks=%s).",
            self.unique_name or "<unnamed>",
            tp_comm.unique_name or "tp",
            tuple(self.ranks),
            scope="global",
        )

    def _maybe_share_tp_pcie_dma_ring(self, sharded_min_bytes: int) -> bool:
        """Share TP's PCIe DMA ring when DCP spans the exact same ordered ranks
        on the same device with the same sharded threshold."""
        if self.world_size <= 1 or self.device_group is None:
            return False
        from vllm.distributed import parallel_state

        tp_group = parallel_state._TP
        if tp_group is None or tp_group.device_communicator is None:
            return False
        tp_comm = tp_group.device_communicator
        if not isinstance(tp_comm, CudaCommunicator):
            return False
        dma_ring = tp_comm.pcie_dma_ring
        if (
            dma_ring is None
            or dma_ring.disabled
            or dma_ring.sharded_min_bytes != sharded_min_bytes
        ):
            return False
        if (
            list(self.ranks) != list(tp_comm.ranks)
            or self.rank_in_group != tp_comm.rank_in_group
            or self.device != tp_comm.device
        ):
            return False
        self.pcie_dma_ring = dma_ring
        self._owns_pcie_dma_ring = False
        logger.info_once(
            "Group '%s' shares PCIe DMA ring with '%s' (ranks=%s).",
            self.unique_name or "<unnamed>",
            tp_comm.unique_name or "tp",
            tuple(self.ranks),
            scope="global",
        )
        return True

    def _fi_pcie_ipc_all_gather(
        self, shard: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor | None:
        """Rank-major 2D all-gather on FlashInfer PCIe IPC when eligible."""
        sp_comm = getattr(self, "fi_pcie_ipc_ar_comm", None)
        if sp_comm is not None:
            if out is None:
                if sp_comm.should_use_all_gather(shard):
                    return sp_comm.all_gather(shard)
            elif sp_comm.should_use_all_gather(shard, out):
                return sp_comm.all_gather(shard, out)
        ag_comm = getattr(self, "fi_pcie_ipc_ag_comm", None)
        if ag_comm is not None:
            if out is None:
                if ag_comm.should_use(shard):
                    return ag_comm.all_gather(shard)
            elif ag_comm.should_use(shard, out):
                return ag_comm.all_gather(shard, out)
        return None

    def _fi_pcie_ipc_reduce_scatter(
        self, input_tensor: torch.Tensor
    ) -> torch.Tensor | None:
        """Dim-0 reduce-scatter on FlashInfer PCIe IPC when eligible."""
        rs_comm = getattr(self, "fi_pcie_ipc_ar_comm", None)
        if (
            rs_comm is None
            or envs.VLLM_BATCH_INVARIANT
            or current_platform.is_rocm()
            or input_tensor.numel() == 0
        ):
            return None
        if input_tensor.dim() == 2:
            rs_input = input_tensor
        elif input_tensor.dim() > 2:
            # input_tensor has shape (world_size * chunk_size, R0, R1, ...).
            # Viewing as (world_size * R0, chunk_size * prod(R1..)) preserves
            # each rank's contiguous block while keeping the width independent
            # of R0 (e.g. local_heads * head_dim for MLA head reduce-scatter).
            rs_input = input_tensor.view(self.world_size * input_tensor.shape[1], -1)
        else:
            return None
        if not rs_comm.should_use_reduce_scatter(rs_input):
            return None
        chunk_size = input_tensor.shape[0] // self.world_size
        return rs_comm.reduce_scatter(rs_input).view(
            (chunk_size,) + input_tensor.shape[1:]
        )

    def _log_all_reduce_backend_selection(self) -> None:
        """Log the all-reduce backends that are active for this group.

        The dispatch chain in `all_reduce` tries backends in this order and
        falls through to the next one if the current backend rejects the
        input (size/dtype gates) or is disabled. The list of "enabled"
        backends below is the subset of potential backends that may be
        chosen at dispatch time for this group; the actual per-call choice
        depends on the input tensor.
        """
        all_potential_ar_backends = [
            "FLASHINFER_PCIE_IPC",
            "FLASHINFER",
            "NCCL_SYMM_MEM",
            "QUICK_REDUCE",
            "AITER_CUSTOM",
            "CUSTOM",
            "SYMM_MEM",
            "INT8_RING",
            "PYNCCL",
        ]
        enabled_ar_backends: list[str] = []
        if (
            self.fi_pcie_ipc_ar_comm is not None
            and not self.fi_pcie_ipc_ar_comm.disabled
        ):
            enabled_ar_backends.append("FLASHINFER_PCIE_IPC")
        if self.fi_ar_comm is not None and not self.fi_ar_comm.disabled:
            enabled_ar_backends.append("FLASHINFER")
        # Mirror the static preconditions of `should_nccl_symm_mem_allreduce`:
        # VLLM_BATCH_INVARIANT off, NCCL symm mem enabled, world_size meets
        # min_world_size, and world_size either has a tuned entry in
        # `custom_ar_preferred_ranges` or is greater than
        # `always_use_above_world_size`. World sizes that fail the latter (e.g.
        # 5/6/7 with the default config) never dispatch NCCL symm mem
        # regardless of input. The per-tensor-size check inside the function
        # stays as a runtime decision.
        nccl_symm_ws_ok = self.world_size >= NCCL_SYMM_MEM_ALL_REDUCE_CONFIG[
            "min_world_size"
        ] and (
            self.world_size
            in NCCL_SYMM_MEM_ALL_REDUCE_CONFIG["custom_ar_preferred_ranges"]
            or self.world_size
            > NCCL_SYMM_MEM_ALL_REDUCE_CONFIG["always_use_above_world_size"]
        )
        if (
            self.pynccl_comm is not None
            and not self.pynccl_comm.disabled
            and is_symmetric_memory_enabled()
            and not envs.VLLM_BATCH_INVARIANT
            and nccl_symm_ws_ok
        ):
            enabled_ar_backends.append("NCCL_SYMM_MEM")
        if self.qr_comm is not None and not self.qr_comm.disabled:
            enabled_ar_backends.append("QUICK_REDUCE")
        if (
            self.use_aiter_allreduce
            and self.aiter_ar_comm is not None
            and not self.aiter_ar_comm.disabled
        ):
            enabled_ar_backends.append("AITER_CUSTOM")
        if self.ca_comm is not None and not self.ca_comm.disabled:
            enabled_ar_backends.append("CUSTOM")
        if self.symm_mem_comm is not None and not self.symm_mem_comm.disabled:
            enabled_ar_backends.append("SYMM_MEM")
        dma_ring = self.pcie_dma_ring
        if (
            getattr(self, "_owns_pcie_dma_ring", True)
            and dma_ring is not None
            and not dma_ring.disabled
            and dma_ring.all_reduce_min_bytes
        ):
            enabled_ar_backends.append("INT8_RING")
        if self.pynccl_comm is not None and not self.pynccl_comm.disabled:
            enabled_ar_backends.append("PYNCCL")

        logger.info_once(
            "Using %s all-reduce backends (in dispatch order) for group "
            "'%s' out of potential backends: %s.",
            "[" + ", ".join(f"'{b}'" for b in enabled_ar_backends) + "]",
            self.unique_name or "<unnamed>",
            "[" + ", ".join(f"'{b}'" for b in all_potential_ar_backends) + "]",
            scope="global",
        )

    @property
    def supports_sharded_sequential_sampling(self) -> bool:
        return self.pynccl_comm is not None and not self.pynccl_comm.disabled

    def all_reduce(self, input_):
        fi_ar_comm = self.fi_ar_comm
        use_fi_ar = (
            fi_ar_comm is not None
            and not fi_ar_comm.disabled
            and fi_ar_comm.should_use_fi_ar(input_)
        )

        # since currently we perform copy input -> symm_input -> out-of-place AR
        # return symm_output, we don't need to check if input is symmetric
        if (
            self.pynccl_comm is not None
            and not use_fi_ar
            and should_nccl_symm_mem_allreduce(self.pynccl_comm.world_size, input_)
        ):
            out = torch.ops.vllm.all_reduce_symmetric_with_copy(input_)
            if out is not None:
                return out
        qr_comm = self.qr_comm
        if (
            qr_comm is not None
            and not qr_comm.disabled
            and qr_comm.should_quick_allreduce(input_)
        ):
            out = qr_comm.quick_all_reduce(input_)
            assert out is not None
            return out
        fi_pcie_ipc_ar_comm = self.fi_pcie_ipc_ar_comm
        if fi_pcie_ipc_ar_comm is not None and fi_pcie_ipc_ar_comm.should_use(input_):
            return fi_pcie_ipc_ar_comm.all_reduce(input_)
        if use_fi_ar:
            assert fi_ar_comm is not None
            out = fi_ar_comm.all_reduce(input_)
            assert out is not None
            return out
        aiter_ar_comm = self.aiter_ar_comm
        if (
            self.use_aiter_allreduce
            and aiter_ar_comm is not None
            and not aiter_ar_comm.disabled
            and aiter_ar_comm.should_custom_ar(input_)
        ):
            out = aiter_ar_comm.custom_all_reduce(input_)
            assert out is not None
            return out
        ca_comm = self.ca_comm
        if (
            ca_comm is not None
            and not ca_comm.disabled
            and ca_comm.should_custom_ar(input_)
        ):
            out = ca_comm.custom_all_reduce(input_)
            assert out is not None
            return out
        if (
            envs.VLLM_BATCH_INVARIANT
            and current_platform.is_rocm()
            and input_.is_floating_point()
        ):
            # Integer sums are exact in any order and stay on RCCL.
            from vllm.model_executor.determinism.batch_invariant import (
                all_reduce_batch_invariant,
            )

            return all_reduce_batch_invariant(input_, self.device_group)
        symm_mem_comm = self.symm_mem_comm
        if symm_mem_comm is not None and symm_mem_comm.should_use_symm_mem(input_):
            out = symm_mem_comm.all_reduce(input_)
            assert out is not None
            return out
        dma_ring = self.pcie_dma_ring
        if (
            getattr(self, "_owns_pcie_dma_ring", True)
            and dma_ring is not None
            and dma_ring.should_use(input_)
        ):
            from vllm.v1.worker.ubatching import dbo_enabled

            return dma_ring.all_reduce(
                input_,
                use_eager_replay=(
                    dbo_enabled() or dma_ring.should_use_eager_replay(input_)
                ),
            )
        if (reduced := self._dma_sharded_all_reduce(input_)) is not None:
            return reduced
        pynccl_comm = self.pynccl_comm
        if pynccl_comm is None or pynccl_comm.disabled:
            out = input_.clone()
            torch.distributed.all_reduce(out, group=self.device_group)
            return out
        assert pynccl_comm is not None
        out = pynccl_comm.all_reduce(input_)
        if out is None:
            # fall back to the default all-reduce using PyTorch.
            # this usually happens during testing.
            # when we run the model, allreduce only happens for the TP
            # group, where we always have either custom allreduce or pynccl.
            out = input_.clone()
            torch.distributed.all_reduce(out, group=self.device_group)
        return out

    def custom_all_gather(self, input_: torch.Tensor) -> torch.Tensor | None:
        input_ = input_.contiguous()
        ca_comm = self.ca_comm
        output = None if ca_comm is None else ca_comm.custom_all_gather(input_)
        if output is None and input_.numel() > 0:
            shard = input_.view(input_.shape[0], -1) if input_.dim() >= 2 else input_
            gathered = self._fi_pcie_ipc_all_gather(shard)
            if gathered is not None:
                output = (
                    gathered
                    if input_.dim() == 2
                    else gathered.view(
                        (input_.shape[0] * self.world_size,) + input_.shape[1:]
                    )
                )
        return output

    def custom_reduce_scatter(self, input_: torch.Tensor) -> torch.Tensor | None:
        input_ = input_.contiguous()
        ca_comm = self.ca_comm
        output = None if ca_comm is None else ca_comm.custom_reduce_scatter(input_)
        pcie_comm = self.fi_pcie_ipc_ar_comm
        if (
            output is None
            and pcie_comm is not None
            and pcie_comm.should_use_reduce_scatter(input_)
        ):
            output = pcie_comm.reduce_scatter(input_)
        return output

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        # Route uniform dim-0 all-gathers through PCIe IPC, then the PCIe DMA
        # ring, then NVLS symmetric memory when enabled (mirrors
        # reduce_scatter); otherwise fall back to PyNccl/base-class.
        # PCIe IPC calibrates its envelope against the DMA ring where the
        # ring's curve wins, so trying IPC first picks the fastest of the three.
        if dim < 0:
            dim += input_.dim()
        tried_pcie_ipc = False
        if dim == 0:
            if (
                not current_platform.is_rocm()
                and input_.is_contiguous()
                and input_.numel() > 0
                and input_.dim() >= 2
            ):
                tried_pcie_ipc = True
                gathered = self._fi_pcie_ipc_all_gather(
                    input_.view(input_.shape[0], -1)
                )
                if gathered is not None:
                    return gathered.reshape(
                        (input_.shape[0] * self.world_size,) + input_.shape[1:]
                    )
            if (gathered := self._dma_all_gather(input_)) is not None:
                return gathered
            if should_nccl_symm_mem_ag_rs():
                return self._all_gather_symm_mem(input_.contiguous())

        pynccl_comm = self.pynccl_comm
        if pynccl_comm is None or pynccl_comm.disabled:
            return super().all_gather(input_, dim)

        # On ROCm, the base-class all_gather (all_gather_into_tensor) is faster
        # than the manual pynccl + torch.empty + movedim + reshape path below,
        # which adds a per-call output allocation and (for dim != 0) an extra
        # copy on every step. This is on the hot path for TP forward passes, so
        # keep ROCm on the base-class collective to avoid a decode regression.
        if current_platform.is_rocm():
            out = self._maybe_aiter_all_gather(input_, dim)
            if out is not None:
                return out
            return super().all_gather(input_, dim)

        input_ = input_.contiguous()
        input_size = input_.size()
        output_size = (input_size[0] * self.world_size,) + input_size[1:]
        shard = input_.view(input_size[0], -1) if input_.numel() else input_
        output_tensor = None if tried_pcie_ipc else self._fi_pcie_ipc_all_gather(shard)
        if output_tensor is None:
            output_tensor = torch.empty(
                output_size, dtype=input_.dtype, device=input_.device
            )
            pynccl_comm.all_gather(output_tensor, input_)
        if dim == 0:
            # Rank-major all-gather already writes shards in dim-0 order;
            # reshape restores non-2D trailing dims from the PCIe IPC path.
            return output_tensor.reshape(output_size)
        output_tensor = output_tensor.reshape((self.world_size,) + input_size)
        output_tensor = output_tensor.movedim(0, dim)
        return output_tensor.reshape(
            input_size[:dim]
            + (self.world_size * input_size[dim],)
            + input_size[dim + 1 :]
        )

    def _maybe_aiter_all_gather(
        self, input_: torch.Tensor, dim: int
    ) -> torch.Tensor | None:
        aiter_comm = self.aiter_ar_comm
        if (
            not self.use_aiter_tp_all_gather
            or aiter_comm is None
            or input_.dtype not in (torch.bfloat16, torch.float16, torch.float32)
            or input_.numel() == 0
            or not input_.is_contiguous()
            or not aiter_comm.should_custom_ag(input_)
        ):
            return None
        input_size = input_.size()
        if dim > 0:
            row = input_size[dim:].numel()
            if row * input_.element_size() % 16 != 0:
                return None
            input_ = input_.view(-1, row)
        output = aiter_comm.all_gather_unreg(input_, dim=0 if dim == 0 else -1)
        return output.view(
            input_size[:dim]
            + (self.world_size * input_size[dim],)
            + input_size[dim + 1 :]
        )

    def _dma_sharded_all_reduce(self, input_: torch.Tensor) -> torch.Tensor | None:
        """BF16 all-reduce as the PCIe DMA ring's reduce-scatter then all-gather
        (the two phases of a ring all-reduce), in eager steps such as prefill;
        None when the ring does not apply."""
        dma_comm = self.pcie_dma_ring
        if (
            dma_comm is None
            or torch.cuda.is_current_stream_capturing()
            or not all(
                dma_comm.should_use_sharded(input_, input_.numel(), op)
                for op in SHARDED_OPS
            )
        ):
            return None
        shard = dma_comm.reduce_scatter(input_.reshape(-1))
        return dma_comm.all_gather(shard).view(input_.shape)

    def _dma_all_gather(
        self, input_: torch.Tensor, output: torch.Tensor | None = None
    ) -> torch.Tensor | None:
        """Dim-0 all-gather on the PCIe DMA ring, or None when it does not apply.
        A gather only moves bytes, so any dtype rides the ring as BF16 words."""
        dma_comm = self.pcie_dma_ring
        if (
            dma_comm is None
            or not input_.is_contiguous()
            or input_.dim() == 0
            or input_.nbytes == 0
            or input_.nbytes % 2
            or (input_.storage_offset() * input_.element_size()) % 2
        ):
            return None
        words = input_.reshape(-1).view(torch.uint8).view(torch.bfloat16)
        if not dma_comm.should_use_sharded(
            words, words.numel() * self.world_size, "all_gather"
        ):
            return None
        out_shape = (input_.shape[0] * self.world_size, *input_.shape[1:])
        if output is None:
            output = input_.new_empty(out_shape)
        elif (
            not output.is_contiguous()
            or output.shape != out_shape
            or output.dtype != input_.dtype
            or (output.storage_offset() * output.element_size()) % 2
        ):
            return None
        dma_comm.all_gather(
            words, out=output.reshape(-1).view(torch.uint8).view(torch.bfloat16)
        )
        return output

    def all_gather_into(
        self, output: torch.Tensor, input_: torch.Tensor
    ) -> torch.Tensor:
        if (
            not current_platform.is_rocm()
            and input_.is_contiguous()
            and output.is_contiguous()
            and input_.numel() > 0
            and input_.dim() >= 2
            and output.dtype == input_.dtype
            and output.shape == (input_.shape[0] * self.world_size, *input_.shape[1:])
            and self._fi_pcie_ipc_all_gather(
                input_.view(input_.shape[0], -1),
                output.view(output.shape[0], -1),
            )
            is not None
        ):
            return output
        if self._dma_all_gather(input_, output) is not None:
            return output
        pynccl_comm = self.pynccl_comm
        if pynccl_comm is None or pynccl_comm.disabled:
            return super().all_gather_into(output, input_)
        pynccl_comm.all_gather(output, input_)
        return output

    def all_to_all_single(
        self,
        input_: torch.Tensor,
        output_split_sizes: list[int] | None = None,
        input_split_sizes: list[int] | None = None,
    ) -> torch.Tensor:
        if self.world_size == 1:
            return input_
        pynccl_comm = self.pynccl_comm
        if pynccl_comm is None or pynccl_comm.disabled:
            return super().all_to_all_single(
                input_,
                output_split_sizes=output_split_sizes,
                input_split_sizes=input_split_sizes,
            )
        input_ = input_.contiguous()
        if input_split_sizes is None:
            assert input_.shape[0] % self.world_size == 0
            in_splits = [input_.shape[0] // self.world_size] * self.world_size
        else:
            in_splits = input_split_sizes
        if output_split_sizes is None:
            out_splits = in_splits
            output = torch.empty_like(input_)
        else:
            out_splits = output_split_sizes
            output = torch.empty(
                (sum(out_splits), *tuple(input_.shape[1:])),
                dtype=input_.dtype,
                device=input_.device,
            )
        pynccl_comm.all_to_all_single(output, input_, out_splits, in_splits)
        return output

    def reduce_scatter(self, input_: torch.Tensor, dim: int = -1):
        world_size = self.world_size
        if dim < 0:
            dim += input_.dim()
        dma_comm = self.pcie_dma_ring
        input_tensor: torch.Tensor | None = None
        if getattr(self, "fi_pcie_ipc_ar_comm", None) is not None or (
            dma_comm is not None
        ):
            input_tensor = (
                input_.contiguous() if dim == 0 else input_.movedim(0, dim).contiguous()
            )
            # PCIe IPC calibrates its envelope against the DMA ring where the
            # ring's curve wins, so trying IPC first picks the faster backend
            # across all sizes (and DBO steps fall through to the ring).
            if (pcie_out := self._fi_pcie_ipc_reduce_scatter(input_tensor)) is not None:
                return pcie_out if dim == 0 else pcie_out.movedim(0, dim).contiguous()
            if dma_comm is not None and dma_comm.should_use_sharded(
                input_tensor, input_tensor.numel(), "reduce_scatter"
            ):
                # The ring scatters dim 0; other dims move there first, as for NCCL.
                out = dma_comm.reduce_scatter(input_tensor)
                return out if dim == 0 else out.movedim(0, dim).contiguous()
        pynccl_comm = self.pynccl_comm
        if pynccl_comm is None or pynccl_comm.disabled:
            # Fall back when pynccl is unavailable, e.g. an old NCCL version.
            return super().reduce_scatter(input_, dim)
        if input_tensor is None:
            # Note: This will produce an incorrect answer if we don't make
            # the input_tensor contiguous. Possible bug in reduce_scatter_tensor?
            input_tensor = (
                input_.contiguous() if dim == 0 else input_.movedim(0, dim).contiguous()
            )

        assert input_tensor.shape[0] % world_size == 0
        chunk_size = input_tensor.shape[0] // world_size
        output_shape = (chunk_size,) + input_tensor.shape[1:]

        if (
            envs.VLLM_BATCH_INVARIANT
            and current_platform.is_rocm()
            and input_.is_floating_point()
        ):
            from vllm.model_executor.determinism.batch_invariant import (
                reduce_scatter_batch_invariant,
            )

            output = reduce_scatter_batch_invariant(input_tensor, self.device_group)
        elif should_nccl_symm_mem_ag_rs():
            output = self._reduce_scatter_symm_mem(input_tensor)
        else:
            output = torch.empty(
                output_shape, dtype=input_tensor.dtype, device=input_tensor.device
            )
            pynccl_comm.reduce_scatter(output, input_tensor)

        # Reshape before returning
        return output if dim == 0 else output.movedim(0, dim).contiguous()

    def reduce_scatterv(
        self, input_: torch.Tensor, dim: int = -1, sizes: list[int] | None = None
    ):
        return self._reduce_scatterv(input_, dim, sizes)

    def reduce_scatterv_into_output(
        self,
        input_: torch.Tensor,
        output: torch.Tensor,
        dim: int = -1,
        sizes: list[int] | None = None,
    ) -> torch.Tensor:
        return self._reduce_scatterv(input_, dim, sizes, output)

    def _reduce_scatterv(
        self,
        input_: torch.Tensor,
        dim: int,
        sizes: list[int] | None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        world_size = self.world_size
        pynccl_comm = self.pynccl_comm
        assert pynccl_comm is not None
        assert not pynccl_comm.disabled, "reduce_scatterv requires PyNccl"
        if dim < 0:
            # Convert negative dim to positive.
            dim += input_.dim()

        sizes_are_explicit = sizes is not None
        # 'sizes' is not needed if all inputs in the same group have the same
        # shape
        if sizes is not None and all(s == sizes[0] for s in sizes):
            sizes = None

        # Note: This will produce an incorrect answer if we don't make
        # the input_tensor contiguous. Possible bug in reduce_scatter_tensor?
        input_tensor = input_.movedim(0, dim).contiguous()

        if sizes is not None:
            assert len(sizes) == world_size, f"{len(sizes)} == {world_size}"
            assert input_tensor.shape[0] == sum(sizes)
            chunk_size = sizes[self.rank_in_group]
        else:
            assert input_tensor.shape[0] % world_size == 0
            chunk_size = input_tensor.shape[0] // world_size
        output_shape = (chunk_size,) + input_tensor.shape[1:]
        if output is not None:
            assert dim == 0, "preallocated reduce-scatter output requires dim=0"
            assert output.shape == output_shape
            assert output.dtype == input_tensor.dtype
            assert output.device == input_tensor.device
            assert output.is_contiguous()

        dma_ring = self.pcie_dma_ring
        if (
            sizes is None
            and dim == 0
            and dma_ring is not None
            and dma_ring.should_use_sharded(
                input_tensor, input_tensor.numel(), "reduce_scatter"
            )
        ):
            return dma_ring.reduce_scatter(input_tensor, out=output)

        if (
            envs.VLLM_BATCH_INVARIANT
            and current_platform.is_rocm()
            and input_.is_floating_point()
        ):
            from vllm.model_executor.determinism.batch_invariant import (
                reduce_scatter_batch_invariant,
            )

            result = reduce_scatter_batch_invariant(
                input_tensor, self.device_group, sizes=sizes
            )
            if output is not None:
                return output.copy_(result)
            return result.movedim(0, dim).contiguous()

        if self._can_use_aiter_ag_rs(sizes):
            aiter_comm = self.aiter_ar_comm
            assert aiter_comm is not None
            if aiter_comm.should_custom_rs(input_tensor, dim=0):
                if output is None:
                    output = torch.empty(
                        output_shape,
                        dtype=input_tensor.dtype,
                        device=input_tensor.device,
                    )
                aiter_comm.custom_reduce_scatter(input_tensor, output, dim=0)
                return output.movedim(0, dim).contiguous()

        # Symmetric memory is only used when all ranks have uniform sizes.
        # ncclCommWindowRegister is collective: asymmetric pool allocations
        # from variable per-rank sizes cause deadlocks.
        uniform_sizes = sizes is None or all(size == sizes[0] for size in sizes)
        direct_output_supported = (
            output is None
            or is_symmetric_memory_tensor(output)
            or pynccl_comm.nccl_version >= NCCL_DIRECT_SYMM_RS_OUTPUT_MIN_VERSION
        )
        use_symm_mem = (
            uniform_sizes
            and direct_output_supported
            and (
                output is None
                or not sizes_are_explicit
                or is_symmetric_memory_tensor(input_tensor)
            )
            and should_nccl_symm_mem_ag_rs()
        )
        if use_symm_mem:
            output = self._reduce_scatter_symm_mem(input_tensor, output)
        else:
            if output is None:
                output = torch.empty(
                    output_shape, dtype=input_tensor.dtype, device=input_tensor.device
                )
            use_deterministic_rs = envs.VLLM_BATCH_INVARIANT and world_size > 2
            if use_deterministic_rs:
                # Reduce to a fixed root (0) for determinism
                reduced = torch.empty_like(input_tensor)
                scatter_sizes = sizes
                if scatter_sizes is None:
                    scatter_sizes = [chunk_size] * world_size
                pynccl_comm.reduce(reduced, input_tensor, root=0)
                pynccl_comm.scatter(output, reduced, scatter_sizes, root=0)
            elif not uniform_sizes:
                assert sizes is not None
                pynccl_comm.reduce_scatterv(output, input_tensor, sizes=sizes)
            else:
                pynccl_comm.reduce_scatter(output, input_tensor)

        # Reshape before returning
        return output.movedim(0, dim).contiguous()

    def _get_symm_scratch(
        self,
        role: str,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """Persistent, pre-registered NCCL symmetric-memory scratch buffer.

        Allocating a fresh symm tensor per collective pays the
        `nccl_symm_mem_context` snapshot + window-registration scan on every
        call (~0.5 ms/RS+AG pair, dwarfing the NVLS transfer itself). Instead,
        each `(role, shape[1:], dtype, device)` keeps a geometric high-water
        allocation and returns a leading slice. Superseded allocations remain
        referenced because a captured CUDA graph may still use their pointers;
        geometric growth bounds their total capacity to less than twice the
        current allocation.

        These buffers are internal scratch. Returning one would let a later
        collective with the same cache key overwrite an earlier live result.
        MoE combines may reuse scratch when the producer and collective are
        ordered on the same stream. DBO microbatches use distinct cache entries.
        """
        from vllm.distributed.device_communicators.pynccl_allocator import (
            nccl_symm_mem_context,
        )
        from vllm.v1.worker.ubatching import dbo_current_ubatch_id

        pynccl_comm = self.pynccl_comm
        assert pynccl_comm is not None
        assert shape, "symmetric scratch buffers require at least one dimension"
        cache = self.__dict__.setdefault("_symm_scratch_bufs", {})
        key = (role, dbo_current_ubatch_id(), tuple(shape[1:]), dtype, device)
        buf = cache.get(key)
        requested_rows = shape[0]
        if buf is None or buf.shape[0] < requested_rows:
            capacity = (
                requested_rows if buf is None else max(requested_rows, 2 * buf.shape[0])
            )
            with nccl_symm_mem_context(pynccl_comm):
                new_buf = torch.empty(
                    (capacity, *shape[1:]), dtype=dtype, device=device
                )
            if buf is not None:
                retired = self.__dict__.setdefault("_retired_symm_scratch_bufs", {})
                retired.setdefault(key, []).append(buf)
            buf = new_buf
            cache[key] = buf
        return buf[:requested_rows]

    def _reduce_scatter_symm_mem(
        self,
        input_tensor: torch.Tensor,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """ReduceScatter using NCCL symmetric memory (NVLS).

        The MoE reduce_scatterv path passes explicit uniform sizes and calls
        this only with an already-registered input, so that path never stages.
        Uniform calls without a caller-owned output retain their existing
        opt-in behavior and stage ordinary input into registered scratch.
        The output may be ordinary memory.
        """
        pynccl_comm = self.pynccl_comm
        assert pynccl_comm is not None
        chunk = input_tensor.shape[0] // self.world_size
        output_shape = (chunk,) + tuple(input_tensor.shape[1:])

        if is_symmetric_memory_tensor(input_tensor):
            symm_input = input_tensor
        else:
            symm_input = self._get_symm_scratch(
                "rs_in",
                tuple(input_tensor.shape),
                input_tensor.dtype,
                input_tensor.device,
            )
            symm_input.copy_(input_tensor)

        scratch_output = output is None
        if output is None:
            output = self._get_symm_scratch(
                "rs_out", output_shape, input_tensor.dtype, input_tensor.device
            )
        pynccl_comm.reduce_scatter(output, symm_input)
        return output.clone() if scratch_output else output

    def get_symmetric_memory_buffer(
        self,
        role: str,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor | None:
        pynccl_comm = self.pynccl_comm
        if (
            pynccl_comm is None
            or pynccl_comm.disabled
            or pynccl_comm.world_size == 1
            or pynccl_comm.nccl_version < NCCL_DIRECT_SYMM_RS_OUTPUT_MIN_VERSION
            or not should_nccl_symm_mem_ag_rs()
        ):
            return None
        output = self._get_symm_scratch(role, shape, dtype, device)
        return output if is_symmetric_memory_tensor(output) else None

    def send(self, tensor: torch.Tensor, dst: int | None = None) -> None:
        """Sends a tensor to the destination rank in a blocking way."""
        """NOTE: `dst` is the local rank of the destination rank."""
        if dst is None:
            dst = (self.rank_in_group + 1) % self.world_size

        pynccl_comm = self.pynccl_comm
        if pynccl_comm is not None and not pynccl_comm.disabled:
            pynccl_comm.send(tensor, dst)
        else:
            torch.distributed.send(tensor, self.ranks[dst], self.device_group)

    def recv(
        self, size: torch.Size, dtype: torch.dtype, src: int | None = None
    ) -> torch.Tensor:
        """Receives a tensor from the source rank."""
        """NOTE: `src` is the local rank of the source rank."""
        if src is None:
            src = (self.rank_in_group - 1) % self.world_size

        tensor = torch.empty(size, dtype=dtype, device=self.device)
        pynccl_comm = self.pynccl_comm
        if pynccl_comm is not None and not pynccl_comm.disabled:
            pynccl_comm.recv(tensor, src)
        else:
            torch.distributed.recv(tensor, self.ranks[src], self.device_group)
        return tensor

    def broadcast(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
        """Broadcast a tensor from source rank to all ranks."""
        if self.world_size == 1:
            return tensor

        pynccl_comm = self.pynccl_comm
        if pynccl_comm is not None and not pynccl_comm.disabled:
            pynccl_comm.broadcast(tensor, src)
            return tensor
        else:
            raise ValueError("No PyNCCL communicator found")

    @contextmanager
    def flashinfer_pcie_ipc_capture(self):
        """Move the PCIe IPC workspaces to and from the capture stream."""
        if not getattr(self, "_owns_fi_pcie_ipc_comms", True):
            yield
            return
        with ExitStack() as stack:
            for comm in (self.fi_pcie_ipc_ar_comm, self.fi_pcie_ipc_ag_comm):
                if comm is not None:
                    stack.enter_context(comm.capture())
            yield

    def destroy(self):
        unique_name = getattr(self, "unique_name", "")
        if unique_name:
            from vllm.distributed.device_communicators.pcie_dma_pairwise import (
                close_pcie_dma_pairwise_exchanges,
            )
            from vllm.model_executor.kernels.attention.dsa.dcp_indexer_kv_gather import (  # noqa: E501
                close_indexer_dcp_gather_workspaces,
            )
            from vllm.model_executor.kernels.attention.dsa.dcp_topk_pcie_sharded import (  # noqa: E501
                close_pcie_sharded_dcp_topk_workspaces,
            )
            from vllm.v1.attention.ops.dcp_v_first_int8_rs import (
                close_pcie_v_first_int8_rs_workspaces,
            )

            close_pcie_dma_pairwise_exchanges(unique_name)
            close_indexer_dcp_gather_workspaces(unique_name)
            close_pcie_sharded_dcp_topk_workspaces(unique_name)
            close_pcie_v_first_int8_rs_workspaces(unique_name)
        if self.pcie_dma_ring is not None:
            if getattr(self, "_owns_pcie_dma_ring", True):
                self.pcie_dma_ring.destroy()
            self.pcie_dma_ring = None
        if self.pynccl_comm is not None:
            self.pynccl_comm.destroy()
            self.pynccl_comm = None
        if self.ca_comm is not None:
            self.ca_comm = None
        if self.aiter_ar_comm is not None:
            self.aiter_ar_comm.close()
            self.aiter_ar_comm = None
        if self.fi_ar_comm is not None:
            self.fi_ar_comm.destroy()
            self.fi_ar_comm = None
        owns_pcie_ipc = getattr(self, "_owns_fi_pcie_ipc_comms", True)
        if self.fi_pcie_ipc_ar_comm is not None:
            if owns_pcie_ipc:
                self.fi_pcie_ipc_ar_comm.destroy()
            self.fi_pcie_ipc_ar_comm = None
        if self.fi_pcie_ipc_ag_comm is not None:
            if owns_pcie_ipc:
                self.fi_pcie_ipc_ag_comm.destroy()
            self.fi_pcie_ipc_ag_comm = None
        if self.all2all_manager is not None:
            self.all2all_manager.destroy()
            self.all2all_manager = None  # type: ignore[assignment]

    def _can_use_aiter_ag_rs(self, sizes: list[int] | None) -> bool:
        """Whether the AITER custom AG/RS fast path may run for this collective.

        Requires:
        - uniform batches
        - FULL CUDAgraphs
        """
        if (
            not self.use_aiter_ag_rs
            or self.aiter_ar_comm is None
            or self.aiter_ar_comm.disabled
        ):
            return False
        if sizes is not None:
            return False

        from vllm.config.compilation import CUDAGraphMode
        from vllm.forward_context import get_forward_context

        try:
            ctx = get_forward_context()
        except AssertionError:
            return False
        if ctx.cudagraph_runtime_mode != CUDAGraphMode.FULL:
            return False
        bd = ctx.batch_descriptor
        return bd is not None and bd.uniform

    def suspend(self) -> None:
        from .flashinfer_all_reduce import checkpoint_prepare_fi_ar_workspaces

        # FlashInfer AR syncs over the gloo cpu_group, so order vs. NCCL is free.
        checkpoint_prepare_fi_ar_workspaces(self.cpu_group, skip_unsupported=True)
        if self.pynccl_comm is not None:
            self.pynccl_comm.suspend()

    def resume(self) -> None:
        from .flashinfer_all_reduce import checkpoint_restore_fi_ar_workspaces

        if self.pynccl_comm is not None:
            self.pynccl_comm.resume()
        checkpoint_restore_fi_ar_workspaces(self.cpu_group, skip_unsupported=True)

    def checkpoint_prepare(self) -> None:
        # Only FlashInfer all-reduce and FlashInfer all2all are supported for now.
        from .flashinfer_all_reduce import checkpoint_prepare_fi_ar_workspaces

        checkpoint_prepare_fi_ar_workspaces(self.cpu_group)
        if self.all2all_manager is not None:
            self.all2all_manager.checkpoint_prepare()

    def checkpoint_restore(self) -> None:
        # Only FlashInfer all-reduce and FlashInfer all2all are supported for now.
        from .flashinfer_all_reduce import checkpoint_restore_fi_ar_workspaces

        checkpoint_restore_fi_ar_workspaces(self.cpu_group)
        if self.all2all_manager is not None:
            self.all2all_manager.checkpoint_restore()

    def _has_fi_pcie_ipc_ag(self) -> bool:
        return not current_platform.is_rocm() and (
            getattr(self, "fi_pcie_ipc_ar_comm", None) is not None
            or getattr(self, "fi_pcie_ipc_ag_comm", None) is not None
        )

    def _try_fi_pcie_ipc_all_gather_dim0(
        self, input_: torch.Tensor
    ) -> torch.Tensor | None:
        """Dim-0 FlashInfer PCIe IPC all-gather when eligible (DBO-gated)."""
        if (
            not self._has_fi_pcie_ipc_ag()
            or not input_.is_contiguous()
            or input_.numel() == 0
            or input_.dim() < 2
        ):
            return None
        from vllm.v1.worker.ubatching import dbo_enabled

        if dbo_enabled():
            return None
        gathered = self._fi_pcie_ipc_all_gather(input_.view(input_.shape[0], -1))
        if gathered is None:
            return None
        return gathered.reshape((input_.shape[0] * self.world_size,) + input_.shape[1:])

    def _can_dma_all_gather(self, input_: torch.Tensor) -> bool:
        """Whether `input_` can run dim-0 all-gather on the PCIe DMA ring."""
        dma_comm = self.pcie_dma_ring
        if (
            dma_comm is None
            or not input_.is_contiguous()
            or input_.dim() == 0
            or input_.nbytes == 0
            or input_.nbytes % 2
            or (input_.storage_offset() * input_.element_size()) % 2
        ):
            return False
        words = input_.reshape(-1).view(torch.uint8).view(torch.bfloat16)
        return dma_comm.should_use_sharded(
            words, words.numel() * self.world_size, "all_gather"
        )

    @staticmethod
    def _can_pack_all_gather(inputs: list[torch.Tensor]) -> bool:
        """Whether uniform-dim-0 tensors can be row-packed into one byte buffer."""
        if len(inputs) <= 1:
            return False
        first = inputs[0]
        if first.dim() < 1 or first.shape[0] <= 0:
            return False
        rows = first.shape[0]
        device = first.device
        return all(
            t.device == device
            and t.dim() >= 1
            and t.shape[0] == rows
            and t.numel() > 0
            and not t.dtype.is_complex
            for t in inputs
        )

    def _packed_all_gather_total_bytes(self, inputs: list[torch.Tensor]) -> int:
        rows = inputs[0].shape[0]
        align = _ALL_GATHERV_PACK_ALIGN_BYTES
        row_bytes = sum(
            (((t.numel() // rows) * t.element_size() + align - 1) & -align)
            for t in inputs
        )
        return rows * self.world_size * row_bytes

    def _should_pack_non_dma(
        self,
        inputs: list[torch.Tensor],
        *,
        allow_dma: bool,
        has_ipc: bool,
    ) -> bool:
        if not self._can_pack_all_gather(inputs):
            return False
        if has_ipc:
            return True
        packed_bytes = self._packed_all_gather_total_bytes(inputs)
        if packed_bytes >= _ALL_GATHERV_PACK_NCCL_MIN_BYTES:
            return True
        if allow_dma and self.pcie_dma_ring is not None:
            min_bytes = getattr(self.pcie_dma_ring, "sharded_min_bytes", 0)
            if min_bytes > 0 and packed_bytes >= min_bytes:
                return True
        return False

    def _packed_all_gather_dim0(
        self, inputs: list[torch.Tensor], *, allow_dma: bool
    ) -> list[torch.Tensor]:
        """Pack uniform-row tensors with 16-byte row-slice alignment, run one
        all-gather via (PCIe IPC -> DMA ring -> PyNccl), and unpack back into
        contiguous tensors of the original shapes and dtypes."""
        rows = inputs[0].shape[0]
        device = inputs[0].device
        align = _ALL_GATHERV_PACK_ALIGN_BYTES
        row_views: list[torch.Tensor] = []
        row_bytes: list[int] = []
        offsets: list[int] = []
        packed_row_bytes = 0
        all_aligned = True
        for t in inputs:
            src = t if t.is_contiguous() else t.contiguous()
            view_u8 = src.reshape(rows, -1).view(torch.uint8)
            rb = view_u8.shape[1]
            row_views.append(view_u8)
            row_bytes.append(rb)
            offsets.append(packed_row_bytes)
            if rb % align != 0:
                all_aligned = False
            packed_row_bytes += (rb + align - 1) & -align

        if all_aligned:
            # 16-byte aligned rows allow 8-byte word cat/unpack instead of
            # 1-byte uint8 elementwise copies (which stall on 8 DBO comm SMs).
            packed = torch.cat([v.view(torch.int64) for v in row_views], dim=1).view(
                torch.uint8
            )
        else:
            packed = torch.empty(
                (rows, packed_row_bytes), dtype=torch.uint8, device=device
            )
            for view_u8, off, rb in zip(row_views, offsets, row_bytes):
                packed[:, off : off + rb].copy_(view_u8)

        gathered = self._try_fi_pcie_ipc_all_gather_dim0(packed)
        if gathered is None and allow_dma:
            gathered = self._dma_all_gather(packed)
        if gathered is None:
            gathered = self._all_gatherv_non_dma(
                packed, 0, sizes=None, try_pcie_ipc=False
            )

        out_rows = rows * self.world_size
        gathered_i64 = gathered.view(torch.int64) if all_aligned else None
        outputs: list[torch.Tensor] = []
        for t, off, rb in zip(inputs, offsets, row_bytes):
            if gathered_i64 is not None:
                out_u8 = (
                    gathered_i64[:, off // 8 : (off + rb) // 8]
                    .contiguous()
                    .view(torch.uint8)
                )
            else:
                out_u8 = gathered[:, off : off + rb].contiguous()
            outputs.append(out_u8.view(t.dtype).view((out_rows, *t.shape[1:])))
        return outputs

    def all_gatherv(
        self,
        input_: torch.Tensor | list[torch.Tensor],
        dim: int = 0,
        sizes: list[int] | None = None,
    ):
        if dim != 0:
            raise NotImplementedError("only dim 0 all-gatherv is supported")

        # 'sizes' is not needed if all inputs in the same group have the same
        # shape
        if sizes is not None and all(s == sizes[0] for s in sizes):
            sizes = None

        if sizes is None:
            if isinstance(input_, torch.Tensor):
                if (
                    gathered := self._try_fi_pcie_ipc_all_gather_dim0(input_)
                ) is not None:
                    return gathered
                if (gathered := self._dma_all_gather(input_)) is not None:
                    return gathered
                return self._all_gatherv_non_dma(
                    input_, dim, sizes=None, try_pcie_ipc=False
                )

            if (
                not input_
                or self._can_use_aiter_ag_rs(None)
                or should_nccl_symm_mem_ag_rs()
            ):
                return self._all_gatherv_non_dma(input_, dim, sizes=None)

            if len(input_) == 1:
                return [self.all_gatherv(input_[0], dim=dim, sizes=None)]

            has_ipc = self._has_fi_pcie_ipc_ag()
            if has_ipc:
                outs: list[torch.Tensor | None] = [
                    self._try_fi_pcie_ipc_all_gather_dim0(t) for t in input_
                ]
                rem_indices = [i for i, o in enumerate(outs) if o is None]
                if not rem_indices:
                    return [o for o in outs if o is not None]
                rem = [input_[i] for i in rem_indices]
            else:
                outs = [None] * len(input_)
                rem_indices = list(range(len(input_)))
                rem = input_

            if len(rem) == 1:
                t = rem[0]
                out = self._dma_all_gather(t)
                if out is None:
                    out = self._all_gatherv_non_dma(
                        t, dim, sizes=None, try_pcie_ipc=False
                    )
                outs[rem_indices[0]] = out
                return [o for o in outs if o is not None]

            dma_eligible = (
                [self._can_dma_all_gather(t) for t in rem]
                if self.pcie_dma_ring is not None
                else [False] * len(rem)
            )
            num_dma = sum(dma_eligible)
            if num_dma == 0:
                if self._should_pack_non_dma(rem, allow_dma=True, has_ipc=has_ipc):
                    packed_outs = self._packed_all_gather_dim0(rem, allow_dma=True)
                    for idx, out in zip(rem_indices, packed_outs):
                        outs[idx] = out
                    return [o for o in outs if o is not None]
                fallback_outs = self._all_gatherv_non_dma(
                    rem, dim, sizes=None, try_pcie_ipc=False
                )
                for idx, out in zip(rem_indices, fallback_outs):
                    outs[idx] = out
                return [o for o in outs if o is not None]

            from vllm.v1.worker.ubatching import dbo_enabled

            pack_with_dma = num_dma >= 2 or (num_dma >= 1 and dbo_enabled())
            if (
                pack_with_dma
                and self._can_pack_all_gather(rem)
                and self._packed_all_gather_total_bytes(rem)
                <= _ALL_GATHERV_PACK_DMA_MAX_BYTES
            ):
                packed_outs = self._packed_all_gather_dim0(rem, allow_dma=True)
                for idx, out in zip(rem_indices, packed_outs):
                    outs[idx] = out
                return [o for o in outs if o is not None]

            non_dma_indices: list[int] = []
            non_dma_tensors: list[torch.Tensor] = []
            for idx, t, is_dma in zip(rem_indices, rem, dma_eligible):
                if is_dma and (dma_out := self._dma_all_gather(t)) is not None:
                    outs[idx] = dma_out
                else:
                    non_dma_indices.append(idx)
                    non_dma_tensors.append(t)

            if len(non_dma_tensors) > 1 and self._should_pack_non_dma(
                non_dma_tensors, allow_dma=False, has_ipc=has_ipc
            ):
                packed_outs = self._packed_all_gather_dim0(
                    non_dma_tensors, allow_dma=False
                )
                for idx, out in zip(non_dma_indices, packed_outs):
                    outs[idx] = out
            elif non_dma_tensors:
                fallback_outs = self._all_gatherv_non_dma(
                    non_dma_tensors, dim, sizes=None, try_pcie_ipc=False
                )
                for idx, out in zip(non_dma_indices, fallback_outs):
                    outs[idx] = out
            return [o for o in outs if o is not None]

        return self._all_gatherv_non_dma(input_, dim, sizes)

    def _all_gatherv_non_dma(
        self,
        input_: torch.Tensor | list[torch.Tensor],
        dim: int,
        sizes: list[int] | None,
        *,
        try_pcie_ipc: bool = True,
    ):
        world_size = self.world_size
        if try_pcie_ipc and sizes is None and dim == 0:
            if isinstance(input_, torch.Tensor):
                if (
                    gathered := self._try_fi_pcie_ipc_all_gather_dim0(input_)
                ) is not None:
                    return gathered
            elif input_:
                ipc_outs = [self._try_fi_pcie_ipc_all_gather_dim0(t) for t in input_]
                if any(o is not None for o in ipc_outs):
                    rest = [t for t, o in zip(input_, ipc_outs) if o is None]
                    rest_out = iter(
                        self._all_gatherv_non_dma(
                            rest, dim, sizes=None, try_pcie_ipc=False
                        )
                        if rest
                        else ()
                    )
                    return [o if o is not None else next(rest_out) for o in ipc_outs]

        if self._can_use_aiter_ag_rs(sizes):
            aiter_comm = self.aiter_ar_comm
            assert aiter_comm is not None
            if isinstance(input_, torch.Tensor):
                if aiter_comm.should_custom_ag(input_):
                    out = aiter_comm.custom_all_gather(input_, dim=0)
                    if out is not None:
                        return out
            elif all(aiter_comm.should_custom_ag(inp) for inp in input_):
                outs = [aiter_comm.custom_all_gather(inp, dim=0) for inp in input_]
                if all(o is not None for o in outs):
                    return outs

        pynccl_comm = self.pynccl_comm
        assert pynccl_comm is not None and not pynccl_comm.disabled

        # Symmetric memory is only used when all ranks have uniform sizes.
        # ncclCommWindowRegister is collective: asymmetric pool allocations
        # from variable per-rank sizes cause deadlocks.
        if sizes is None and should_nccl_symm_mem_ag_rs():
            if isinstance(input_, torch.Tensor):
                return self._all_gather_symm_mem(input_)
            return self._all_gather_batched_symm_mem(input_)

        def _all_gather_single(input_: torch.Tensor, sizes: list[int] | None = None):
            input_size = input_.size()
            if sizes is not None:
                assert len(sizes) == world_size
                assert input_.shape[dim] == sizes[self.rank_in_group], (
                    f"{input_.shape[dim]} != {sizes[self.rank_in_group]}"
                )
                output_size = (sum(sizes),) + input_size[1:]
            else:
                output_size = (input_size[0] * world_size,) + input_size[1:]
            # Allocate output tensor.
            output_tensor = torch.empty(
                output_size, dtype=input_.dtype, device=input_.device
            )
            if sizes is not None:
                pynccl_comm.all_gatherv(output_tensor, input_, sizes=sizes)
            else:
                pynccl_comm.all_gather(output_tensor, input_)
            return output_tensor

        if isinstance(input_, torch.Tensor):
            return _all_gather_single(input_, sizes)

        output_list = []
        pynccl_comm.group_start()
        for inp in input_:
            output_list.append(_all_gather_single(inp, sizes=sizes))
        pynccl_comm.group_end()

        return output_list

    def _all_gather_symm_mem(self, input_: torch.Tensor) -> torch.Tensor:
        """AllGather a single tensor using NCCL symmetric memory (NVLS).

        Only the output needs to be in symmetric memory; NCCL does not
        require the AG input to be symmetrically allocated.
        """
        pynccl_comm = self.pynccl_comm
        assert pynccl_comm is not None

        out_size = (input_.size(0) * self.world_size,) + tuple(input_.size()[1:])
        # Persistent pre-registered scratch avoids the per-call symm-mem context
        # snapshot/registration overhead (see _get_symm_scratch).
        symm_output = self._get_symm_scratch(
            "ag_out", out_size, input_.dtype, input_.device
        )
        pynccl_comm.all_gather(symm_output, input_)
        return symm_output.clone()

    def _all_gather_batched_symm_mem(
        self, inputs: list[torch.Tensor]
    ) -> list[torch.Tensor]:
        """AllGather a list of tensors using NCCL symmetric memory (NVLS).

        Uses group_start/group_end to batch the collectives.
        Only the output needs to be in symmetric memory (see
        _all_gather_symm_mem).
        """
        from vllm.distributed.device_communicators.pynccl_allocator import (
            nccl_symm_mem_context,
        )

        pynccl_comm = self.pynccl_comm
        assert pynccl_comm is not None
        world_size = self.world_size

        symm_outputs = []
        with nccl_symm_mem_context(pynccl_comm):
            for inp in inputs:
                out_size = (inp.size(0) * world_size,) + inp.size()[1:]
                symm_outputs.append(
                    torch.empty(out_size, dtype=inp.dtype, device=inp.device)
                )

        pynccl_comm.group_start()
        for symm_out, inp in zip(symm_outputs, inputs):
            pynccl_comm.all_gather(symm_out, inp)
        pynccl_comm.group_end()

        return symm_outputs

    def dispatch_router_logits(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ):
        """Dispatch the hidden states and router logits to the appropriate device.
        This is a no-op in the base class.
        """
        assert self.all2all_manager is not None
        return self.all2all_manager.dispatch_router_logits(
            hidden_states,
            router_logits,
            is_sequence_parallel,
            extra_tensors,
        )

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ):
        """Dispatch the hidden states and topk weights/ids to the appropriate device.
        This is a no-op in the base class.
        """
        assert self.all2all_manager is not None
        return self.all2all_manager.dispatch(
            hidden_states,
            topk_weights,
            topk_ids,
            is_sequence_parallel,
            extra_tensors=extra_tensors,
        )

    def combine(
        self, hidden_states: torch.Tensor, is_sequence_parallel: bool = False
    ) -> torch.Tensor:
        """Combine the hidden states and router logits from the appropriate device.
        This is a no-op in the base class.
        """
        assert self.all2all_manager is not None
        return self.all2all_manager.combine(
            hidden_states,
            is_sequence_parallel,
        )

    def allocate_combine_input(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        is_sequence_parallel: bool = False,
    ) -> torch.Tensor | None:
        assert self.all2all_manager is not None
        return self.all2all_manager.allocate_combine_input(
            shape, dtype, device, is_sequence_parallel
        )

    def combine_into_output(
        self,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
        is_sequence_parallel: bool = False,
    ) -> torch.Tensor:
        assert self.all2all_manager is not None
        return self.all2all_manager.combine_into_output(
            hidden_states, output, is_sequence_parallel
        )

    def batch_isend_irecv(self, p2p_ops: list):
        pynccl_comm = self.pynccl_comm
        if pynccl_comm is not None and not pynccl_comm.disabled:
            pynccl_comm.batch_isend_irecv(p2p_ops)
        else:
            raise ValueError("No PyNCCL communicator found")
