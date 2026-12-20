# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Multi-GPU CUDA Graph and correctness verification for TP/DCP PCIe IPC."""

import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.distributed.device_communicators import (
    flashinfer_pcie_ipc_all_reduce as pcie_ipc,
)
from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    get_dcp_group,
    get_tp_group,
    graph_capture,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.models.common.ops.sequence_parallel import sp_all_gather
from vllm.utils.network_utils import get_open_port


def _run_tp_dcp_pcie_ipc_worker(
    rank: int, world_size: int, port: int, cache_dir: str
) -> None:
    os.environ["VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC"] = "1"
    os.environ["VLLM_TP_AG_RS_USE_FLASHINFER_PCIE_IPC"] = "1"
    torch.accelerator.set_device_index(rank)
    device = torch.device("cuda", rank)
    try:
        init_distributed_environment(
            world_size=world_size,
            rank=rank,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            local_rank=rank,
        )
        initialize_model_parallel(
            tensor_model_parallel_size=world_size,
            decode_context_model_parallel_size=world_size,
        )
        tp_group = get_tp_group()
        dcp_group = get_dcp_group()
        tp_comm = tp_group.device_communicator
        dcp_comm = dcp_group.device_communicator
        assert isinstance(tp_comm, CudaCommunicator)
        assert isinstance(dcp_comm, CudaCommunicator)
        ar_comm = tp_comm.fi_pcie_ipc_ar_comm
        ag_comm = tp_comm.fi_pcie_ipc_ag_comm
        assert ar_comm is not None and ag_comm is not None
        assert dcp_comm.fi_pcie_ipc_ar_comm is ar_comm
        assert dcp_comm.fi_pcie_ipc_ag_comm is ag_comm
        assert dcp_group is tp_group or not dcp_comm._owns_fi_pcie_ipc_comms

        batch = 16
        local_heads, total_heads = 8, 8 * world_size
        q_dim, v_dim = 576, 512
        topk = 512
        cache_root = Path(cache_dir)
        ar_comm.setup(
            hidden_dim=6144,
            dtype=torch.bfloat16,
            capture_sizes=[batch],
            tune_cache=cache_root / "ar.json",
            rs_widths={local_heads * v_dim},
        )
        ag_comm.setup(
            widths={
                2624,
                2784,
                local_heads * q_dim,
                total_heads * 2,
                topk * 4,
            },
            dtype=torch.bfloat16,
            capture_sizes=[batch],
            tune_cache=cache_root / "ag.json",
            max_shard_bytes=pcie_ipc._all_gather_workspace_max_shard_bytes(
                include_dcp=True
            ),
        )

        # Build deterministic per-rank inputs for all five callsites.
        sp_in = torch.full(
            (batch // world_size, 2784), rank + 1.0, dtype=torch.bfloat16, device=device
        )
        q_in = torch.full(
            (batch, local_heads, q_dim), rank + 1.0, dtype=torch.bfloat16, device=device
        )
        lse_in = torch.full(
            (batch, total_heads), float(rank + 1), dtype=torch.float32, device=device
        )
        idx_in = torch.full(
            (batch, topk, 2), float(rank + 1), dtype=torch.float32, device=device
        )
        o_in = torch.full(
            (batch, total_heads, v_dim),
            float(rank + 1),
            dtype=torch.bfloat16,
            device=device,
        )

        def _step():
            sp_out = sp_all_gather(sp_in)
            q_out = dcp_group.all_gather(q_in, dim=1)
            lse_out = dcp_group.all_gather(lse_in, dim=0)
            idx_out = dcp_group.all_gather(idx_in, dim=0)
            o_out = dcp_group.reduce_scatter(o_in, dim=1)
            return sp_out, q_out, lse_out, idx_out, o_out

        # Eager verification against reference values.
        sp_out, q_out, lse_out, idx_out, o_out = _step()
        torch.accelerator.synchronize(device)
        for r in range(world_size):
            rows = batch // world_size
            torch.testing.assert_close(
                sp_out[r * rows : (r + 1) * rows],
                torch.full_like(sp_in, r + 1.0),
            )
            torch.testing.assert_close(
                q_out[:, r * local_heads : (r + 1) * local_heads, :],
                torch.full_like(q_in, r + 1.0),
            )
            torch.testing.assert_close(
                lse_out[r * batch : (r + 1) * batch],
                torch.full_like(lse_in, float(r + 1)),
            )
            torch.testing.assert_close(
                idx_out[r * batch : (r + 1) * batch],
                torch.full_like(idx_in, float(r + 1)),
            )
        expected_sum = float(world_size * (world_size + 1) // 2)
        torch.testing.assert_close(
            o_out,
            torch.full(
                (batch, local_heads, v_dim),
                expected_sum,
                dtype=torch.bfloat16,
                device=device,
            ),
            rtol=1e-2,
            atol=1e-2,
        )

        # CUDA Graph capture and replay sharing TP + DCP PCIe IPC workspaces.
        with graph_capture(device) as ctx:
            _step()
            torch.accelerator.synchronize(device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=ctx.stream):
                g_sp, g_q, g_lse, g_idx, g_o = _step()
            sp_in.fill_(rank + 2.0)
            q_in.fill_(rank + 2.0)
            lse_in.fill_(float(rank + 2))
            idx_in.fill_(float(rank + 2))
            o_in.fill_(float(rank + 2))
            graph.replay()
            torch.accelerator.synchronize(device)
        assert g_sp.shape == sp_out.shape and g_q.shape == q_out.shape
        assert g_lse.shape == lse_out.shape and g_idx.shape == idx_out.shape
        expected_sum2 = float(world_size * (world_size + 3) // 2)
        torch.testing.assert_close(
            g_o,
            torch.full(
                (batch, local_heads, v_dim),
                expected_sum2,
                dtype=torch.bfloat16,
                device=device,
            ),
            rtol=1e-2,
            atol=1e-2,
        )
        dist.barrier()
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.skipif(
    not pcie_ipc._pcie_ipc_ag_rs_available
    or not torch.accelerator.is_available()
    or torch.accelerator.device_count() < 2,
    reason="Requires >=2 CUDA GPUs and FlashInfer PCIe IPC AG/RS support",
)
def test_tp_dcp_pcie_ipc_cudagraph_e2e(tmp_path):
    world_size = 4 if torch.accelerator.device_count() >= 4 else 2
    port = get_open_port()
    mp.spawn(
        _run_tp_dcp_pcie_ipc_worker,
        args=(world_size, port, str(tmp_path)),
        nprocs=world_size,
        join=True,
    )
