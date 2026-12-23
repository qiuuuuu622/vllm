# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING, Any, ClassVar, overload

import torch
from torch.distributed import ProcessGroup

import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import get_current_vllm_config_or_none
from vllm.config.comm import CommConfig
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
from .collectives.all_reduce import build_all_reduce_selector
from .collectives.backend import ALL_REDUCE
from .collectives.pcie import PCIE_DMA_ALL_REDUCE_MIN_BYTES
from .collectives.selector import CollectiveSelector
from .pcie_all_gatherv import (
    UniformAllGather,
    pack_ragged_row_tensors,
    pack_zero_padded_scatter,
    packed_ragged_row_bytes,
    pad_tensor_for_gather,
    unpack_padded_gathered,
    unpack_ragged_row_tensors,
)
from .pcie_transport import (
    PcieCollectiveRouter,
    TransportContext,
    _is_stream_capturing,
    dma_shard_capacities,
)

if TYPE_CHECKING:
    from .pcie_dma_ring import PcieDmaRing

logger = init_logger(__name__)

# Since NCCL 2.29.2, ncclSymkPickKernel accepts registered input with
# non-registered output for ReduceScatter (ncclSymSendRegRecvNonreg).
NCCL_DIRECT_SYMM_RS_OUTPUT_MIN_VERSION = 22902


def _resolve_ag_rs_pcie_dma_min_bytes() -> int:
    """Resolve PCIe DMA ring AG/RS floor in bytes.

    `VLLM_AG_RS_PCIE_DMA_MIN_KB` (> 0) overrides `VLLM_AG_RS_PCIE_DMA_MIN_MB`;
    0 preserves `VLLM_AG_RS_PCIE_DMA_MIN_MB << 20`.
    """
    if envs.VLLM_BATCH_INVARIANT:
        return 0
    min_kb = int(envs.VLLM_AG_RS_PCIE_DMA_MIN_KB)
    if min_kb > 0:
        return min_kb << 10
    min_mb = int(envs.VLLM_AG_RS_PCIE_DMA_MIN_MB)
    return (min_mb << 20) if min_mb > 0 else 0


class CudaCommunicator(DeviceCommunicatorBase):
    _NOOP_PCIE_ROUTER: ClassVar[PcieCollectiveRouter] = PcieCollectiveRouter(0)
    pcie: PcieCollectiveRouter = _NOOP_PCIE_ROUTER
    _is_dcp: bool | None = None
    _uniform_all_gather: UniformAllGather | None = None
    _NOOP_COLLECTIVES: ClassVar[CollectiveSelector] = CollectiveSelector(
        (), require_deterministic=False
    )
    collectives: CollectiveSelector = _NOOP_COLLECTIVES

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
        vllm_config = get_current_vllm_config_or_none()
        comm_config = CommConfig() if vllm_config is None else vllm_config.comm_config
        # Match the group name exactly so ETP does not enable TP-only backends.
        group_kind = unique_name.split(":")[0]
        self._is_dcp = group_kind == "dcp"
        parallel_config = (
            getattr(vllm_config, "parallel_config", None)
            if vllm_config is not None
            else None
        )
        ag_rs_dma_min_bytes = _resolve_ag_rs_pcie_dma_min_bytes()
        dp_ipc_requested = (
            envs.VLLM_DP_AG_RS_USE_FLASHINFER_PCIE_IPC
            and not envs.VLLM_BATCH_INVARIANT
        )
        is_intranode_dp_only = False
        if (
            group_kind == "dp"
            and tcp_store_group is None
            and parallel_config is not None
            and parallel_config.tensor_parallel_size == 1
            and self.world_size in (2, 4, 8)
            and current_platform.is_cuda()
            and not envs.VLLM_BATCH_INVARIANT
            and (ag_rs_dma_min_bytes > 0 or dp_ipc_requested)
            and self.cpu_group is not None
        ):
            from vllm.distributed import parallel_state

            is_intranode_dp_only = all(
                parallel_state.in_the_same_node_as(self.cpu_group, source_rank=0)
            )
        if group_kind != "tp":
            # custom allreduce or torch symm mem can be used only by tp
            use_custom_allreduce = False
            use_torch_symm_mem = False
            use_flashinfer_allreduce = False
            use_flashinfer_pcie_ipc_allreduce = False
            use_flashinfer_pcie_ipc_dp_ag_rs = bool(
                is_intranode_dp_only and dp_ipc_requested
            )
            use_aiter_allreduce = False
            dma_allreduce_min_bytes = 0
            # DCP and token-parallel groups mirror TP's ranks, so their gathers
            # and scatters share TP's PCIe DMA ring; single-node TP=1 DP groups
            # own a dedicated sharded PCIe DMA ring for AG/RS MoE dispatch/combine.
            dma_ag_rs_min_bytes = (
                ag_rs_dma_min_bytes
                if (group_kind in ("dcp", "tpc") or is_intranode_dp_only)
                and not envs.VLLM_BATCH_INVARIANT
                else 0
            )
        else:
            from vllm.distributed.device_communicators.flashinfer_all_reduce import (
                fi_allreduce_supported,
            )
            from vllm.distributed.device_communicators.symm_mem import (
                symm_mem_all_reduce_supported,
            )
            from vllm.distributed.parallel_state import _ENABLE_CUSTOM_ALL_REDUCE

            use_custom_allreduce = _ENABLE_CUSTOM_ALL_REDUCE
            # Default-on backends apply where the device supports them; an
            # explicit request reaches the backend, which reports why it cannot run.
            use_torch_symm_mem = (
                envs.VLLM_ALLREDUCE_USE_SYMM_MEM
                and not envs.VLLM_BATCH_INVARIANT
                and (
                    envs.is_set("VLLM_ALLREDUCE_USE_SYMM_MEM")
                    or symm_mem_all_reduce_supported(self.world_size)
                )
            )
            # FlashInfer all-reduce does not provide a fixed reduction order.
            use_flashinfer_allreduce = (
                envs.VLLM_ALLREDUCE_USE_FLASHINFER
                and not envs.VLLM_BATCH_INVARIANT
                and (
                    envs.is_set("VLLM_ALLREDUCE_USE_FLASHINFER")
                    or fi_allreduce_supported(self.world_size)
                )
            )
            use_flashinfer_pcie_ipc_allreduce = (
                envs.VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC
                and not envs.VLLM_BATCH_INVARIANT
            )
            use_flashinfer_pcie_ipc_dp_ag_rs = False
            dma_allreduce_min_bytes = (
                PCIE_DMA_ALL_REDUCE_MIN_BYTES
                if comm_config.pcie_dma_all_reduce and not envs.VLLM_BATCH_INVARIANT
                else 0
            )
            dma_ag_rs_min_bytes = ag_rs_dma_min_bytes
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
        from vllm.distributed.device_communicators.symm_mem import (
            SymmMemAllGather,
            SymmMemCommunicator,
            uses_nccl_symm_mem_backend,
        )

        # Created by symm_mem_all_gather(), which routes all_gather through it.
        self.symm_mem_gather: SymmMemAllGather | None = None
        self._all_gather_via_symm_mem = False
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
        self._owns_aiter_ar_comm: bool = False
        self.use_aiter_ag_rs: bool = False
        self.use_aiter_tp_all_gather: bool = False

        # cuMem graph buffers cannot be IPC-registered; capture copies them instead.
        config = get_current_vllm_config_or_none()
        register = config is None or not config.use_cumem_cudagraph_pool

        # PyTorch's NCCL symmetric-memory backend rendezvouses through the
        # group's NCCL communicator, so it needs the device group, not Gloo's.
        symm_mem_group = (
            self.device_group
            if self.device_group is not None and uses_nccl_symm_mem_backend(self.device)
            else None
        )
        if use_torch_symm_mem and current_platform.is_cuda():
            self.symm_mem_comm = SymmMemCommunicator(
                group=self.cpu_group,
                device=self.device,
                symm_mem_group=symm_mem_group,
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
            # The INT8 codec is prepared only where lossy all-reduces may compete.
            self.fi_pcie_ipc_ar_comm = FlashInferPcieIpcAllReduce(
                group=self.device_group,
                tune_group=self.cpu_group,
                device=self.device,
                all_gather_reduce_scatter=envs.VLLM_TP_AG_RS_USE_FLASHINFER_PCIE_IPC,
                ar_codec="auto" if comm_config.lossy_all_reduce else "bf16",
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
        elif (
            use_flashinfer_pcie_ipc_dp_ag_rs
            and self.world_size > 1
            and self.device_group is not None
        ):
            self.fi_pcie_ipc_ar_comm = FlashInferPcieIpcAllReduce(
                group=self.device_group,
                tune_group=self.cpu_group,
                device=self.device,
                all_gather_reduce_scatter=False,
                rs_codec=(
                    config.kernel_config.pcie_ipc_rs_codec
                    if config is not None
                    else "bf16"
                ),
                ag_rs_only=True,
                env_var="VLLM_DP_AG_RS_USE_FLASHINFER_PCIE_IPC",
            )
            self.fi_pcie_ipc_ag_comm = FlashInferPcieIpcAllGather(
                group=self.device_group,
                tune_group=self.cpu_group,
                device=self.device,
                env_var="VLLM_DP_AG_RS_USE_FLASHINFER_PCIE_IPC",
            )
            self._owns_fi_pcie_ipc_comms = True
        elif group_kind in ("dcp", "tpc"):
            self._maybe_share_tp_pcie_ipc()

        dbo_ag_subfloor_bytes = 0
        if (
            group_kind in ("tp", "dcp", "tpc")
            and dma_ag_rs_min_bytes > 0
            and not envs.VLLM_BATCH_INVARIANT
        ):
            from vllm.distributed.device_communicators.pcie_dma_ring import (
                resolve_pcie_dma_dbo_ag_subfloor_bytes,
            )

            dbo_ag_subfloor_bytes = resolve_pcie_dma_dbo_ag_subfloor_bytes(
                envs.VLLM_AG_PCIE_DMA_DBO_MIN_KB,
                dma_ag_rs_min_bytes,
                dbo_min_kb_is_set=envs.is_set("VLLM_AG_PCIE_DMA_DBO_MIN_KB"),
            )
        if (
            (dma_allreduce_min_bytes > 0 or dma_ag_rs_min_bytes > 0)
            and current_platform.is_cuda()
            and self.world_size > 1
            and self.device_group is not None
        ):
            shared_dma_ring = (
                group_kind in ("dcp", "tpc")
                and dma_allreduce_min_bytes == 0
                and dma_ag_rs_min_bytes > 0
                and self._maybe_share_tp_pcie_dma_ring(dma_ag_rs_min_bytes)
            )
            if not shared_dma_ring and group_kind != "tpc":
                from vllm.distributed.device_communicators import pcie_dma_ring

                token_multiplier = self.world_size if is_intranode_dp_only else 1
                dma_max_bytes = pcie_dma_ring.resolve_pcie_dma_max_bytes(
                    config,
                    max_mb_override=envs.VLLM_PCIE_DMA_MAX_MB,
                    token_multiplier=token_multiplier,
                )
                replay_numels: tuple[int, ...] = ()
                shard_numels: tuple[int, ...] = ()
                shard_min_bytes = dma_ag_rs_min_bytes
                if dbo_ag_subfloor_bytes > 0 and shard_min_bytes > 0:
                    shard_min_bytes = min(shard_min_bytes, dbo_ag_subfloor_bytes)
                if (
                    config is not None
                    and config.model_config is not None
                    and config.scheduler_config is not None
                    and config.scheduler_config.max_num_batched_tokens
                ):
                    hidden = config.model_config.get_hidden_size()
                    tokens = (
                        config.scheduler_config.max_num_batched_tokens
                        * token_multiplier
                    )
                    if dma_allreduce_min_bytes > 0:
                        replay_numels = tuple(
                            hidden * (1 << i) for i in range(tokens.bit_length())
                        ) + (hidden * tokens,)
                    shard_numels = dma_shard_capacities(
                        hidden,
                        tokens,
                        self.world_size,
                        shard_min_bytes,
                        dma_max_bytes,
                    )
                dma_ar_codec = pcie_dma_ring.resolve_pcie_dma_ar_codec(
                    lossy_all_reduce=comm_config.lossy_all_reduce,
                    all_reduce_min_bytes=dma_allreduce_min_bytes,
                    codec_override=envs.VLLM_PCIE_DMA_AR_CODEC,
                )
                dma_rs_codec = (
                    ""
                    if envs.VLLM_BATCH_INVARIANT or dma_ag_rs_min_bytes <= 0
                    else envs.VLLM_RS_PCIE_DMA_CODEC
                )
                dma_ag_codec = (
                    ""
                    if envs.VLLM_BATCH_INVARIANT or dma_ag_rs_min_bytes <= 0
                    else envs.VLLM_AG_PCIE_DMA_CODEC
                )
                parallel_cfg = (
                    getattr(config, "parallel_config", None)
                    if config is not None
                    else None
                )
                dma_kwargs: dict[str, Any] = {
                    "group": self.device_group,
                    "device": self.device,
                    "all_reduce_min_bytes": dma_allreduce_min_bytes,
                    "sharded_min_bytes": dma_ag_rs_min_bytes,
                    "max_bytes": dma_max_bytes,
                    "replay_numels": replay_numels,
                    "shard_numels": shard_numels,
                    "rs_codec": dma_rs_codec,
                    "ar_codec": dma_ar_codec,
                    "allow_large_ar_eager_replay": bool(
                        parallel_cfg is None
                        or getattr(parallel_cfg, "enable_dbo", False)
                    ),
                }
                if dma_ag_codec:
                    dma_kwargs["ag_codec"] = dma_ag_codec
                if dbo_ag_subfloor_bytes > 0:
                    dma_kwargs["sharded_subfloor_bytes"] = dbo_ag_subfloor_bytes
                self.pcie_dma_ring = pcie_dma_ring.PcieDmaRing(**dma_kwargs)
                self._owns_pcie_dma_ring = True

        self.pcie = PcieCollectiveRouter(
            self.world_size,
            self.pcie_dma_ring,
            self.fi_pcie_ipc_ar_comm,
            self.fi_pcie_ipc_ag_comm,
            dbo_ag_subfloor_bytes=dbo_ag_subfloor_bytes,
        )
        self._uniform_all_gather = UniformAllGather(
            self.pcie, self._all_gatherv_uniform_fallback
        )

        if self.use_aiter_allreduce and self.world_size > 1:
            self.aiter_ar_comm = AiterCustomAllreduce(
                group=self.cpu_group,
                device=self.device,
                register_graph_buffers=register,
            )
            self._owns_aiter_ar_comm = True

        if use_custom_allreduce and self.aiter_ar_comm is None and self.world_size > 1:
            # Initialize a custom fast all-reduce implementation.
            self.ca_comm = CustomAllreduce(
                group=self.cpu_group,
                device=self.device,
                symm_mem_enabled=(
                    self.symm_mem_comm is not None and not self.symm_mem_comm.disabled
                ),
                register_graph_buffers=register,
                symm_mem_group=symm_mem_group,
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
                self._owns_aiter_ar_comm = True
                self.use_aiter_ag_rs = True
        elif self.aiter_ar_comm is not None and self.world_size in (2, 4, 8):
            from vllm.platforms.rocm import get_cdna_version

            self.use_aiter_tp_all_gather = get_cdna_version() in (3, 4)
        elif group_kind in ("dcp", "tpc") and current_platform.is_rocm():
            self._maybe_share_tp_aiter_all_gather()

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

        self.collectives = build_all_reduce_selector(self, comm_config)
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
        """Share TP's FlashInfer PCIe IPC workspaces when DCP or token-parallel
        (`tpc`) spans the exact same ordered ranks on the same device."""
        if self.world_size <= 1 or self.device_group is None:
            return
        from vllm.distributed import parallel_state

        tp_group = parallel_state._TP
        if tp_group is None or tp_group.device_communicator is None:
            return
        tp_comm = tp_group.device_communicator
        if not isinstance(tp_comm, CudaCommunicator):
            return
        tp_ar = getattr(tp_comm, "fi_pcie_ipc_ar_comm", None)
        tp_ag = getattr(tp_comm, "fi_pcie_ipc_ag_comm", None)
        if tp_ar is None and tp_ag is None:
            return
        if (
            list(self.ranks) != list(tp_comm.ranks)
            or self.rank_in_group != tp_comm.rank_in_group
            or self.device != tp_comm.device
        ):
            return
        self.fi_pcie_ipc_ar_comm = tp_ar
        self.fi_pcie_ipc_ag_comm = tp_ag
        self._owns_fi_pcie_ipc_comms = False
        logger.info_once(
            "Group '%s' shares FlashInfer PCIe IPC workspaces with '%s' (ranks=%s).",
            self.unique_name or "<unnamed>",
            tp_comm.unique_name or "tp",
            tuple(self.ranks),
            scope="global",
        )

    def _maybe_share_tp_aiter_all_gather(self) -> None:
        """Share TP's AITER IPC all-gather handle when DCP or token-parallel
        (`tpc`) spans the exact same ordered ranks on the same device."""
        if self.world_size not in (2, 4, 8) or self.device_group is None:
            return
        from vllm.distributed import parallel_state

        tp_group = parallel_state._TP
        if tp_group is None or tp_group.device_communicator is None:
            return
        tp_comm = tp_group.device_communicator
        if not isinstance(tp_comm, CudaCommunicator):
            return
        aiter_comm = getattr(tp_comm, "aiter_ar_comm", None)
        if (
            aiter_comm is None
            or aiter_comm.disabled
            or not getattr(tp_comm, "use_aiter_tp_all_gather", False)
        ):
            return
        if (
            list(self.ranks) != list(tp_comm.ranks)
            or self.rank_in_group != tp_comm.rank_in_group
            or self.device != tp_comm.device
        ):
            return
        self.aiter_ar_comm = aiter_comm
        self._owns_aiter_ar_comm = False
        self.use_aiter_tp_all_gather = True
        logger.info_once(
            "Group '%s' shares AITER IPC all-gather with '%s' (ranks=%s).",
            self.unique_name or "<unnamed>",
            tp_comm.unique_name or "tp",
            tuple(self.ranks),
            scope="global",
        )

    def dcp_aiter_comm(self) -> AiterCustomAllreduce | None:
        """The TP group's AITER comm borrowed by this DCP group, if enabled."""
        if self.use_aiter_tp_all_gather and self.aiter_ar_comm is not None:
            return self.aiter_ar_comm
        return None

    def _maybe_share_tp_pcie_dma_ring(self, sharded_min_bytes: int) -> bool:
        """Share TP's PCIe DMA ring when a group (e.g. DCP or token-parallel)
        spans the exact same ordered ranks on the same device with the same
        sharded threshold."""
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
            "PCIE_DMA_RING",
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
            enabled_ar_backends.append("PCIE_DMA_RING")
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
        if (out := self.collectives.run_by_cost_model(ALL_REDUCE, input_)) is not None:
            return out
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
        if (out := self.collectives.run_by_tables(ALL_REDUCE, input_)) is not None:
            return out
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

    def supports_all_reduce_post_collapse(
        self,
        tensor: torch.Tensor,
        *,
        max_bytes: int | None = None,
        mxfp8_mode: int = 0,
    ) -> bool:
        comm = self.fi_pcie_ipc_ar_comm
        if comm is None:
            return False
        kwargs: dict[str, Any] = {}
        if max_bytes is not None:
            kwargs["max_bytes"] = max_bytes
        if mxfp8_mode != 0:
            kwargs["mxfp8_mode"] = mxfp8_mode
        return comm.supports_all_reduce_post_collapse(tensor, **kwargs)

    def supports_all_reduce_moe_post_collapse(
        self,
        shared: torch.Tensor,
        route_weights: torch.Tensor | None = None,
        *,
        max_bytes: int | None = None,
        mxfp8_mode: int = 0,
    ) -> bool:
        comm = self.fi_pcie_ipc_ar_comm
        if comm is None:
            return False
        kwargs: dict[str, Any] = {}
        if max_bytes is not None:
            kwargs["max_bytes"] = max_bytes
        if mxfp8_mode != 0:
            kwargs["mxfp8_mode"] = mxfp8_mode
        return comm.supports_all_reduce_moe_post_collapse(
            shared, route_weights, **kwargs
        )

    def all_reduce_post_collapse(
        self,
        inp: torch.Tensor,
        residual: torch.Tensor,
        post_mix: torch.Tensor,
        comb_mix: torch.Tensor,
        pre_mix: torch.Tensor | None,
        norm_weight: torch.Tensor,
        norm_eps: float,
        *,
        write_aux: bool = False,
        inplace_residual: bool = False,
        mxfp8_mode: int = 0,
        mxfp8_pad_rows: int = 0,
        mxfp8_out: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]]
        | None = None,
        enable_pdl: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        comm = self.fi_pcie_ipc_ar_comm
        assert comm is not None
        extra_kwargs: dict[str, Any] = {}
        if mxfp8_mode != 0:
            extra_kwargs["mxfp8_mode"] = mxfp8_mode
            extra_kwargs["mxfp8_pad_rows"] = mxfp8_pad_rows
            extra_kwargs["mxfp8_out"] = mxfp8_out
        return comm.all_reduce_post_collapse(
            inp,
            residual,
            post_mix,
            comb_mix,
            pre_mix,
            norm_weight,
            norm_eps,
            write_aux=write_aux,
            inplace_residual=inplace_residual,
            enable_pdl=enable_pdl,
            **extra_kwargs,
        )

    def all_reduce_moe_post_collapse(
        self,
        routes: torch.Tensor,
        route_weights: torch.Tensor,
        route_ids: torch.Tensor,
        shared: torch.Tensor,
        residual: torch.Tensor,
        post_mix: torch.Tensor,
        comb_mix: torch.Tensor,
        pre_mix: torch.Tensor | None,
        norm_weight: torch.Tensor,
        norm_eps: float,
        *,
        write_aux: bool = False,
        inplace_residual: bool = False,
        mxfp8_mode: int = 0,
        mxfp8_pad_rows: int = 0,
        mxfp8_out: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]]
        | None = None,
        enable_pdl: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        comm = self.fi_pcie_ipc_ar_comm
        assert comm is not None
        extra_kwargs: dict[str, Any] = {}
        if mxfp8_mode != 0:
            extra_kwargs["mxfp8_mode"] = mxfp8_mode
            extra_kwargs["mxfp8_pad_rows"] = mxfp8_pad_rows
            extra_kwargs["mxfp8_out"] = mxfp8_out
        return comm.all_reduce_moe_post_collapse(
            routes,
            route_weights,
            route_ids,
            shared,
            residual,
            post_mix,
            comb_mix,
            pre_mix,
            norm_weight,
            norm_eps,
            write_aux=write_aux,
            inplace_residual=inplace_residual,
            enable_pdl=enable_pdl,
            **extra_kwargs,
        )

    def custom_all_gather(self, input_: torch.Tensor) -> torch.Tensor | None:
        input_ = input_.contiguous()
        ca_comm = self.ca_comm
        output = None if ca_comm is None else ca_comm.custom_all_gather(input_)
        if output is None and input_.numel() > 0 and self.pcie.has_ipc:
            shard = input_.view(input_.shape[0], -1) if input_.dim() >= 2 else input_
            gathered = self.pcie.ipc_gather(shard, TransportContext.current())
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

    @contextmanager
    def symm_mem_all_gather(self, max_bytes: int) -> Generator[None]:
        """Routes all_gather through symmetric memory inside the context, so the
        all-gathers captured there launch no NCCL kernel, as a CUDA graph
        conditional body requires. The first use allocates a buffer for max_bytes
        of gathered output, collectively; later uses must fit in it."""
        from vllm.distributed.device_communicators.symm_mem import SymmMemAllGather

        if self.symm_mem_gather is None:
            self.symm_mem_gather = SymmMemAllGather(
                self.cpu_group, self.device, max_bytes
            )
        elif self.symm_mem_gather.max_bytes < max_bytes:
            raise ValueError(
                f"symm_mem_all_gather: {max_bytes} bytes requested, but the buffer "
                f"holds {self.symm_mem_gather.max_bytes}."
            )
        previous, self._all_gather_via_symm_mem = self._all_gather_via_symm_mem, True
        try:
            yield
        finally:
            self._all_gather_via_symm_mem = previous

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        if self._all_gather_via_symm_mem:
            assert self.symm_mem_gather is not None
            return self.symm_mem_gather.all_gather(input_, dim)
        # Route uniform all-gathers through PCIe IPC, then the PCIe DMA ring,
        # then NVLS symmetric memory (for dim=0) when enabled; otherwise fall
        # back to PyNccl/base-class. PCIe IPC calibrates its envelope against
        # the DMA ring where the ring's curve wins, so trying IPC first picks
        # the fastest of the three.
        if dim < 0:
            dim += input_.dim()
        pcie_enabled = self.pcie.enabled and not current_platform.is_rocm()
        contig_input = input_
        if pcie_enabled:
            context = TransportContext.current()
            if not input_.is_contiguous():
                contig_input = input_.contiguous()
            is_dcp = self._is_dcp
            if is_dcp is None:
                is_dcp = getattr(self, "unique_name", "").split(":")[0] == "dcp"
                self._is_dcp = is_dcp
            if (
                gathered := self.pcie.all_gather(
                    contig_input,
                    context,
                    allow_subfloor=is_dcp,
                )
            ) is not None:
                if dim == 0:
                    return gathered
                input_size = contig_input.size()
                return (
                    gathered.reshape((self.world_size,) + input_size)
                    .movedim(0, dim)
                    .reshape(
                        input_size[:dim]
                        + (self.world_size * input_size[dim],)
                        + input_size[dim + 1 :]
                    )
                )
        if dim == 0 and should_nccl_symm_mem_ag_rs():
            return self._all_gather_symm_mem(contig_input.contiguous())

        pynccl_comm = self.pynccl_comm
        if pynccl_comm is None or pynccl_comm.disabled:
            return super().all_gather(input_, dim)

        # On ROCm, the base-class all_gather (all_gather_single) is faster
        # than the manual pynccl + torch.empty + movedim + reshape path below,
        # which adds a per-call output allocation and (for dim != 0) an extra
        # copy on every step. This is on the hot path for TP forward passes, so
        # keep ROCm on the base-class collective to avoid a decode regression.
        if current_platform.is_rocm():
            out = self._maybe_aiter_all_gather(input_, dim)
            if out is not None:
                return out
            return super().all_gather(input_, dim)

        input_ = contig_input if contig_input.is_contiguous() else input_.contiguous()
        input_size = input_.size()
        output_size = (input_size[0] * self.world_size,) + input_size[1:]
        output_tensor = torch.empty(
            output_size, dtype=input_.dtype, device=input_.device
        )
        pynccl_comm.all_gather(output_tensor, input_)
        if dim == 0:
            return output_tensor
        output_tensor = output_tensor.reshape((self.world_size,) + input_size)
        output_tensor = output_tensor.movedim(0, dim)
        return output_tensor.reshape(
            input_size[:dim]
            + (self.world_size * input_size[dim],)
            + input_size[dim + 1 :]
        )

    _AITER_AG_NATIVE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
    _AITER_AG_INT_VIEW_DTYPES = {
        torch.int32: torch.float32,
        torch.int16: torch.float16,
        torch.int64: torch.float32,
        torch.uint8: torch.float32,
        torch.int8: torch.float32,
    }

    def _maybe_aiter_all_gather(
        self, input_: torch.Tensor, dim: int
    ) -> torch.Tensor | None:
        aiter_comm = self.aiter_ar_comm
        if (
            not self.use_aiter_tp_all_gather
            or aiter_comm is None
            or input_.numel() == 0
            or not input_.is_contiguous()
            or not aiter_comm.should_custom_ag(input_)
        ):
            return None
        orig_dtype = input_.dtype
        if orig_dtype in self._AITER_AG_NATIVE_DTYPES:
            view_dtype = None
        else:
            view_dtype = self._AITER_AG_INT_VIEW_DTYPES.get(orig_dtype)
            if view_dtype is None:
                return None
        input_size = input_.size()
        if dim > 0:
            row = input_size[dim:].numel()
            if row * input_.element_size() % 16 != 0:
                return None
            input_ = input_.view(-1, row)
            if view_dtype is not None:
                input_ = input_.view(view_dtype)
        elif view_dtype is not None:
            # AITER's all_gather_unreg dispatches on fp16/bf16/fp32 and performs
            # raw vector copies; mirror CustomAllreduce._INT_TO_FP_VIEW so int32
            # / packed-byte gathers (e.g. DCP scores, quantized MoE activations)
            # use XGMI IPC instead of falling back to RCCL.
            if orig_dtype.itemsize != view_dtype.itemsize:
                input_ = input_.view(-1)
            input_ = input_.view(view_dtype)
        # Use custom_all_gather so CUDA graph captures bind IPC-registered
        # inputs (all_gather_reg, eliminating per-call copyBuffer staging)
        # while eager/warmup calls continue to use all_gather_unreg.
        output = aiter_comm.custom_all_gather(input_, dim=0 if dim == 0 else -1)
        if output is None:
            return None
        if view_dtype is not None:
            output = output.view(orig_dtype)
        return output.view(
            input_size[:dim]
            + (self.world_size * input_size[dim],)
            + input_size[dim + 1 :]
        )

    def all_gather_into(
        self, output: torch.Tensor, input_: torch.Tensor
    ) -> torch.Tensor:
        if self.pcie.enabled:
            is_dcp = self._is_dcp
            if is_dcp is None:
                is_dcp = getattr(self, "unique_name", "").split(":")[0] == "dcp"
                self._is_dcp = is_dcp
            if (
                self.pcie.all_gather(
                    input_,
                    TransportContext.current(),
                    output,
                    allow_subfloor=is_dcp,
                )
                is not None
            ):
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

    def _maybe_aiter_reduce_scatter(
        self, input_: torch.Tensor, dim: int
    ) -> torch.Tensor | None:
        aiter_comm = self.aiter_ar_comm
        if (
            not self.use_aiter_tp_all_gather
            or aiter_comm is None
            or aiter_comm.disabled
            or input_.dtype not in self._AITER_AG_NATIVE_DTYPES
            or input_.numel() == 0
            or not input_.is_contiguous()
            or not aiter_comm.should_custom_rs(input_, dim)
        ):
            return None
        input_size = input_.size()
        out_shape = (
            input_size[:dim]
            + (input_size[dim] // self.world_size,)
            + input_size[dim + 1 :]
        )
        output = torch.empty(out_shape, dtype=input_.dtype, device=input_.device)
        aiter_comm.custom_reduce_scatter(input_, output, dim=dim)
        return output

    def reduce_scatter(self, input_: torch.Tensor, dim: int = -1):
        world_size = self.world_size
        if dim < 0:
            dim += input_.dim()
        input_tensor: torch.Tensor | None = None
        if self.pcie.enabled:
            input_tensor = (
                input_.contiguous() if dim == 0 else input_.movedim(0, dim).contiguous()
            )
            if (
                out := self.pcie.reduce_scatter(
                    input_tensor, TransportContext.current()
                )
            ) is not None:
                return out if dim == 0 else out.movedim(0, dim).contiguous()
        pynccl_comm = self.pynccl_comm
        if pynccl_comm is None or pynccl_comm.disabled:
            # Fall back when pynccl is unavailable, e.g. an old NCCL version.
            return super().reduce_scatter(input_, dim)
        if current_platform.is_rocm() and not envs.VLLM_BATCH_INVARIANT:
            out = self._maybe_aiter_reduce_scatter(input_, dim)
            if out is not None:
                return out
        if input_tensor is None:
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

        if (
            sizes is None
            and dim == 0
            and self.pcie.enabled
            and (
                result := self.pcie.reduce_scatter(
                    input_tensor, TransportContext.current(), output
                )
            )
            is not None
        ):
            return result

        if (
            sizes is not None
            and dim == 0
            and self.pcie.enabled
            and (
                result := self._try_nonuniform_pcie_reduce_scatterv(
                    input_tensor, sizes, output
                )
            )
            is not None
        ):
            return result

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
        from vllm.models.kimi_k3.nvidia.ops.sm120_pcie_ipc_ar_attn_res import (
            sm120_pcie_ipc_attn_res_capture,
        )

        with ExitStack() as stack:
            for comm in (self.fi_pcie_ipc_ar_comm, self.fi_pcie_ipc_ag_comm):
                if comm is not None:
                    stack.enter_context(comm.capture())
            stack.enter_context(
                sm120_pcie_ipc_attn_res_capture(
                    getattr(self, "unique_name", ""), self.device
                )
            )
            yield

    def destroy(self):
        unique_name = getattr(self, "unique_name", "")
        if unique_name:
            from vllm.model_executor.kernels.attention.dsa.dcp_indexer_kv_gather import (  # noqa: E501
                close_indexer_dcp_gather_workspaces,
            )

            close_indexer_dcp_gather_workspaces(unique_name)
        self.pcie = PcieCollectiveRouter(self.world_size)
        self._uniform_all_gather = None
        if self.pcie_dma_ring is not None:
            if getattr(self, "_owns_pcie_dma_ring", True):
                self.pcie_dma_ring.destroy()
            self.pcie_dma_ring = None
        if self.pynccl_comm is not None:
            self.pynccl_comm.destroy()
            self.pynccl_comm = None
        if self.ca_comm is not None:
            self.ca_comm = None
        # Under PyTorch's NCCL symmetric-memory backend this buffer is
        # deregistered through the device group's NCCL communicator.
        self.symm_mem_comm = None
        self.symm_mem_gather = None
        if self.aiter_ar_comm is not None:
            if getattr(self, "_owns_aiter_ar_comm", True):
                self.aiter_ar_comm.close()
            self.aiter_ar_comm = None
        if self.fi_ar_comm is not None:
            self.fi_ar_comm.destroy()
            self.fi_ar_comm = None
        owns_pcie_ipc = getattr(self, "_owns_fi_pcie_ipc_comms", True)
        if owns_pcie_ipc:
            from vllm.models.kimi_k3.nvidia.ops.sm120_pcie_ipc_ar_attn_res import (
                close_sm120_pcie_ipc_attn_res_workspaces,
            )

            close_sm120_pcie_ipc_attn_res_workspaces(unique_name or None)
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

    @overload
    def _all_gatherv_uniform_fallback(
        self, inputs: list[torch.Tensor], /
    ) -> list[torch.Tensor]: ...

    @overload
    def _all_gatherv_uniform_fallback(
        self, inputs: torch.Tensor, /
    ) -> torch.Tensor: ...

    def _all_gatherv_uniform_fallback(
        self, inputs: torch.Tensor | list[torch.Tensor], /
    ) -> torch.Tensor | list[torch.Tensor]:
        return self._all_gatherv_fallback(inputs, 0, None)

    def _get_uniform_all_gather(self) -> UniformAllGather:
        gatherer = self._uniform_all_gather
        if (
            gatherer is None
            or gatherer.router is not self.pcie
            or gatherer.world_size != self.world_size
        ):
            gatherer = UniformAllGather(
                self.pcie,
                self._all_gatherv_uniform_fallback,
                world_size=self.world_size,
            )
            self._uniform_all_gather = gatherer
        return gatherer

    def _try_padded_dma_reduce_scatterv(
        self,
        input_tensor: torch.Tensor,
        sizes: list[int],
        output: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if not envs.VLLM_PCIE_DMA_PAD_NONUNIFORM_AG_RS or not self.pcie.enabled:
            return None
        context = TransportContext.current()
        pad_rows = self.pcie.pad_nonuniform_scatter_rows(input_tensor, sizes, context)
        if pad_rows is None:
            return None
        padded_in = pack_zero_padded_scatter(input_tensor, sizes, pad_rows)
        padded_out = self.pcie.reduce_scatter(padded_in, context)
        if padded_out is None:
            return None
        local_rows = sizes[self.rank_in_group]
        if output is not None:
            if local_rows > 0:
                output.copy_(padded_out[:local_rows])
            return output
        if local_rows == pad_rows:
            return padded_out
        return padded_out[:local_rows].clone()

    def _try_padded_dma_all_gatherv(
        self,
        input_: torch.Tensor | list[torch.Tensor],
        sizes: list[int],
        *,
        context: TransportContext | None = None,
    ) -> torch.Tensor | list[torch.Tensor] | None:
        if (
            not envs.VLLM_PCIE_DMA_PAD_NONUNIFORM_AG_RS
            or not self.pcie.enabled
            or should_nccl_symm_mem_ag_rs()
        ):
            return None
        is_single = isinstance(input_, torch.Tensor)
        tensors = [input_] if is_single else input_
        if context is None:
            context = TransportContext.current()
        pad_rows = self.pcie.pad_nonuniform_gather_rows(tensors, sizes, context)
        if pad_rows is None:
            return None
        local_rows = sizes[self.rank_in_group]
        padded_tensors = [
            pad_tensor_for_gather(t, local_rows, pad_rows) for t in tensors
        ]
        if is_single:
            gathered = self.pcie.all_gather(padded_tensors[0], context)
            if gathered is None:
                gathered = self._all_gatherv_uniform_fallback(padded_tensors[0])
            return unpack_padded_gathered(gathered, sizes, pad_rows)
        gathered_list = self._get_uniform_all_gather().gather(padded_tensors, context)
        return [unpack_padded_gathered(g, sizes, pad_rows) for g in gathered_list]

    def _try_ragged_dma_reduce_scatterv(
        self,
        input_tensor: torch.Tensor,
        sizes: list[int],
        output: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if (
            not envs.VLLM_PCIE_DMA_RAGGED_AG_RS
            or not self.pcie.enabled
            or _is_stream_capturing(input_tensor)
        ):
            return None
        context = TransportContext.current()
        return self.pcie.dma_scatterv(
            input_tensor,
            sizes,
            context,
            out=output,
            rank=self.rank_in_group,
        )

    def _try_nonuniform_pcie_reduce_scatterv(
        self,
        input_tensor: torch.Tensor,
        sizes: list[int],
        output: torch.Tensor | None,
    ) -> torch.Tensor | None:
        context = TransportContext.current()
        ring = self.pcie.dma_ring
        dma_min = (
            ring.sharded_min_bytes if (ring is not None and not ring.disabled) else 0
        )
        # (1) Keep fast PCIe IPC oneshot when small (< sharded_min_bytes).
        prefer_ipc_small = (
            self.pcie.has_ipc
            and context is TransportContext.SM_FREE
            and (dma_min <= 0 or input_tensor.nbytes < dma_min)
        )
        if prefer_ipc_small and (
            result := self._try_padded_dma_reduce_scatterv(input_tensor, sizes, output)
        ) is not None:
            return result
        # (2) Native ragged PCIe CE-DMA (zero padding waste, arbitrary skew).
        if (
            result := self._try_ragged_dma_reduce_scatterv(input_tensor, sizes, output)
        ) is not None:
            return result
        # (3) Fall back to padded DMA when ragged DMA is unavailable/ineligible.
        if not prefer_ipc_small:
            return self._try_padded_dma_reduce_scatterv(input_tensor, sizes, output)
        return None

    def _try_ragged_dma_all_gatherv(
        self,
        input_: torch.Tensor | list[torch.Tensor],
        sizes: list[int],
        *,
        context: TransportContext | None = None,
        packed_rb: int | None = None,
    ) -> torch.Tensor | list[torch.Tensor] | None:
        if (
            not envs.VLLM_PCIE_DMA_RAGGED_AG_RS
            or not self.pcie.enabled
            or should_nccl_symm_mem_ag_rs()
        ):
            return None
        is_single = isinstance(input_, torch.Tensor)
        tensors = [input_] if is_single else input_
        if not tensors or _is_stream_capturing(tensors[0]):
            return None
        device = tensors[0].device
        if any(
            t.device != device or t.dim() < 1 or t.dtype.is_complex for t in tensors
        ):
            return None
        if context is None:
            context = TransportContext.current()
        total_rows = sum(sizes)

        if is_single:
            t = tensors[0]
            rb = math.prod(t.shape[1:]) * t.element_size()
            if rb > 0 and rb % 16 == 0:
                if not self.pcie.can_dma_gatherv(rb, sizes, context, device):
                    return None
                return self.pcie.dma_gatherv(t, sizes, context)
            if packed_rb is None:
                packed_rb = packed_ragged_row_bytes([t])
            if packed_rb is None or not self.pcie.can_dma_gatherv(
                packed_rb, sizes, context, device
            ):
                return None
            packed, meta = pack_ragged_row_tensors([t])
            gathered = self.pcie.dma_gatherv(packed, sizes, context)
            if gathered is None:
                return None
            return unpack_ragged_row_tensors(gathered, meta, total_rows)[0]

        if packed_rb is None:
            packed_rb = packed_ragged_row_bytes(tensors)
        if packed_rb is None or not self.pcie.can_dma_gatherv(
            packed_rb, sizes, context, device
        ):
            return None
        packed, meta = pack_ragged_row_tensors(tensors)
        gathered = self.pcie.dma_gatherv(packed, sizes, context)
        if gathered is None:
            return None
        return unpack_ragged_row_tensors(gathered, meta, total_rows)

    def _try_nonuniform_pcie_all_gatherv(
        self,
        input_: torch.Tensor | list[torch.Tensor],
        sizes: list[int],
    ) -> torch.Tensor | list[torch.Tensor] | None:
        if not self.pcie.enabled:
            return None
        tensors = [input_] if isinstance(input_, torch.Tensor) else input_
        if not tensors:
            return None
        context = TransportContext.current()
        ring = self.pcie.dma_ring
        dma_min = (
            ring.sharded_min_bytes if (ring is not None and not ring.disabled) else 0
        )
        packed_rb = packed_ragged_row_bytes(tensors)
        total_bytes = sum(sizes) * packed_rb if packed_rb is not None else 0
        # (1) Keep fast PCIe IPC oneshot when small (< sharded_min_bytes).
        prefer_ipc_small = (
            self.pcie.has_ipc
            and context is TransportContext.SM_FREE
            and (dma_min <= 0 or total_bytes < dma_min)
        )
        if prefer_ipc_small and (
            result := self._try_padded_dma_all_gatherv(input_, sizes, context=context)
        ) is not None:
            return result
        # (2) Native ragged PCIe CE-DMA (packs multi-tensor AG into ONE call).
        if (
            result := self._try_ragged_dma_all_gatherv(
                input_, sizes, context=context, packed_rb=packed_rb
            )
        ) is not None:
            return result
        # (3) Fall back to padded DMA when ragged DMA is unavailable/ineligible.
        if not prefer_ipc_small:
            return self._try_padded_dma_all_gatherv(input_, sizes, context=context)
        return None

    def all_gatherv(
        self,
        input_: torch.Tensor | list[torch.Tensor],
        dim: int = 0,
        sizes: list[int] | None = None,
    ):
        if dim != 0:
            raise NotImplementedError("only dim 0 all-gatherv is supported")
        if sizes is not None and all(s == sizes[0] for s in sizes):
            sizes = None
        if sizes is not None:
            if (
                result := self._try_nonuniform_pcie_all_gatherv(input_, sizes)
            ) is not None:
                return result
            return self._all_gatherv_fallback(input_, dim, sizes)
        pcie_enabled = self.pcie.enabled
        if isinstance(input_, torch.Tensor):
            if (
                pcie_enabled
                and (result := self.pcie.all_gather(input_, TransportContext.current()))
                is not None
            ):
                return result
            return self._all_gatherv_fallback(input_, dim, sizes)
        if self._can_use_aiter_ag_rs(None) or should_nccl_symm_mem_ag_rs():
            if not self.pcie.has_ipc:
                return self._all_gatherv_fallback(input_, dim, sizes)
            context = TransportContext.current()
            outputs = [self.pcie.ipc_gather(t, context) for t in input_]
            remaining = [t for t, out in zip(input_, outputs) if out is None]
            fallback = iter(
                self._all_gatherv_fallback(remaining, dim, sizes) if remaining else []
            )
            return [out if out is not None else next(fallback) for out in outputs]
        context = (
            TransportContext.current() if pcie_enabled else TransportContext.SM_FREE
        )
        return self._get_uniform_all_gather().gather(input_, context)

    def _all_gatherv_fallback(
        self,
        input_: torch.Tensor | list[torch.Tensor],
        dim: int,
        sizes: list[int] | None,
    ):
        world_size = self.world_size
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
