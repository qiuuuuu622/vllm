# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Custom Sparse Attention Indexer layers."""

import importlib
import math
import os
from dataclasses import dataclass
from functools import cache, partial
from importlib import resources
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import nn

import vllm.envs as envs
from vllm import _cpu_ops as cpu_ops
from vllm import _custom_ops as ops
from vllm._aiter_ops import rocm_aiter_ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import (
    CUDAGraphMode,
    VllmConfig,
    get_current_vllm_config,
    get_current_vllm_config_or_none,
)
from vllm.distributed import (
    get_dcp_group,
    get_pcp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.distributed.parallel_state import GroupCoordinator, get_group_by_name
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
    apply_candidate_mask as _apply_candidate_mask,
)
from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
    select_candidate_blocks as _select_candidate_blocks,
)
from vllm.model_executor.kernels.attention.dsa.dcp_indexer_kv_gather import (
    DCP_INDEXER_GATHER_ROW_GROUP,
    dcp_indexer_gather_shard_rows,
    deinterleave_indexer_kv,
    get_indexer_dcp_gather_workspace,
    indexer_kv_row_layout,
    pack_local_indexer_kv,
    register_dcp_indexer_kv_gather_warmup,
    should_use_sm120_fused_dcp_kv_gather,
)
from vllm.model_executor.kernels.attention.dsa.dcp_topk_wire import (
    DCP_TOPK_U16_SENTINEL,
    all_gather_topk_indices,
    dcp_all_gather_into,
    dcp_topk_u20_packed_cols,
    register_dcp_topk_wire_warmup,
)
from vllm.model_executor.kernels.attention.dsa.fused_mqa_topk import (
    fused_mqa_topk_chunk,
    fused_mqa_topk_key_scales,
    fused_mqa_topk_prefill,
    get_fused_mqa_topk_workspaces,
    use_fused_mqa_topk,
)
from vllm.model_executor.kernels.attention.dsa.sm120_dsa_indexer import (
    can_use_sm120_dcp_kv_gather,
    sm120_dsa_indexer_prefill,
)
from vllm.model_executor.kernels.attention.dsa.sparse_decode_sm120 import (
    sparse_decode_topk,
)
from vllm.model_executor.layers.attention.mla_attention import MLACommonMetadata
from vllm.model_executor.layers.indexer_topk import (
    RADIX_TOPK_WORKSPACE_SIZE,
    deep_select_topk,
    get_indexer_topk,
)
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.dequant_linear import bf16_linear
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_and_maybe_dequant_weights,
    get_fp8_min_max,
)
from vllm.model_executor.utils import storage_view
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.deep_gemm import (
    fp8_fp4_mqa_logits,
    fp8_fp4_paged_mqa_logits,
    get_paged_mqa_logits_metadata,
    has_deep_gemm,
    mqa_logits_mx_inputs,
    mqa_logits_use_mx_scales,
)
from vllm.utils.import_utils import has_cutedsl
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import (
    STR_DTYPE_TO_TORCH_DTYPE,
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.v1.attention.backends.mla.indexer import (
    DeepSeekV32IndexerDecodeMetadata,
    DeepseekV32IndexerMetadata,
    dense_logits_rows,
)
from vllm.v1.attention.backends.mla.sparse_utils import SparseMLAPrefillRoute
from vllm.v1.attention.ops.common import pack_seq_triton
from vllm.v1.attention.ops.pcp import maybe_gather_indexer_k
from vllm.v1.worker.ubatching import (
    dbo_comm_handoff,
    dbo_current_ubatch_id,
    dbo_enabled,
    dbo_handoff_slot,
    dbo_token_rows,
    dbo_wait_comm_stream,
    dbo_yield_count,
)
from vllm.v1.worker.workspace import current_workspace_manager

if TYPE_CHECKING:
    from vllm.model_executor.kernels.attention.dsa.dcp_topk_direct import (
        DirectDCPTopKWorkspace,
    )
    from vllm.v1.attention.ops.dcp_shardq.context import DcpShardQContext

logger = init_logger(__name__)

# MXFP4 layout: 2 values packed per byte, ue8m0 (1-byte) scale per block of 32.
MXFP4_BLOCK_SIZE = 32


def _assert_cutedsl_dcp_merge_supported(
    logits: torch.Tensor,
    topk_indices: torch.Tensor,
    k: int,
) -> None:
    # The DCP merge only supports the CuteDSL path (Triton pack kernel + CuteDSL
    # stable-topk selector); there is no PyTorch fallback. The first cut targets
    # Blackwell/Hopper with index_topk in (512, 1024, 2048) (the selector's radix
    # sizing); the Triton pack itself has no shape/topk constraints.
    if not has_cutedsl():
        raise RuntimeError(
            "DCP sparse-indexer merge requires CuteDSL; install it or disable DCP."
        )
    if logits.device.type != "cuda":
        raise RuntimeError("DCP sparse-indexer merge requires CUDA tensors.")
    if logits.dtype != torch.float32 or topk_indices.dtype != torch.int32:
        raise RuntimeError(
            "DCP sparse-indexer merge requires fp32 logits and int32 indices."
        )
    if k not in (512, 1024, 2048):
        raise RuntimeError(
            f"DCP sparse-indexer merge requires index_topk in (512, 1024, 2048); "
            f"got {k}."
        )


def _get_direct_dcp_topk_workspace(
    device: torch.device, max_rows: int, topk_tokens: int
) -> "DirectDCPTopKWorkspace | None":
    from vllm.model_executor.kernels.attention.dsa.dcp_topk_direct import (
        get_direct_dcp_topk_workspace,
    )

    # Follows the direct A2A combine it is paired with.
    return get_direct_dcp_topk_workspace(
        get_dcp_group(),
        device,
        max_rows,
        topk_tokens,
        envs.VLLM_USE_DIRECT_DCP_A2A,
    )


# Minimum query rows to shard DCP candidate merging across ranks via
# all-to-all + per-rank top-k + all-gather instead of replicating the full
# [world_size, rows, topk, 2] candidate matrix on every rank.
_SHARDED_DCP_TOPK_MIN_ROWS = 256
# Reserved uint16 sentinel encoding invalid (-1) token/pool ids on the wire.
_DCP_TOPK_U16_SENTINEL = DCP_TOPK_U16_SENTINEL
# Compact 4-byte DCP candidate wire bounds: up to 18 local-id bits per rank
# (262,144 local positions -> 2M global tokens at DCP8, 1M at DCP4; <=512K at
# DCP8 uses <=16 local-id bits and full 16-bit BF16 score; 1M at DCP8 uses 17
# local-id bits and 15 score bits), leaving >=14 score bits (sign + 8-bit exp +
# >=5 mantissa bits). Above 18 local-id bits, fall back to the 8-byte wire.
DCP_TOPK_COMPACT_MAX_LOCAL_ID_BITS = 18
DCP_TOPK_COMPACT_MIN_SCORE_BITS = 32 - DCP_TOPK_COMPACT_MAX_LOCAL_ID_BITS


@dataclass(frozen=True, slots=True)
class DCPTopkCompactWireSpec:
    """Bit split for a 4-byte (`int32`) compact DCP top-k candidate word.

    High `wire_score_bits` bits store the order-preserving unsigned score key
    (clamped to >=1 for valid candidates; 0 marks an invalid `-1` candidate).
    Low `local_id_bits` bits store the rank-local KV position `0..local_max-1`;
    the receiver reconstructs the exact global id from `(src_rank, local_id)`.
    """

    wire_score_bits: int
    local_id_bits: int


def dcp_topk_compact_wire_enabled() -> bool:
    """Whether the 4-byte compact DCP candidate wire is enabled.

    Set `VLLM_DCP_TOPK_COMPACT_WIRE=0` to force the legacy 8-byte `(fp32 score,
    fp32 global_id)` wire.
    """
    val = os.environ.get("VLLM_DCP_TOPK_COMPACT_WIRE", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


def dcp_topk_compact_max_positions(
    dcp_world_size: int,
    cp_interleave: int,
    extra_rank_bits: int = 0,
) -> int:
    """Maximum global position count whose per-rank local ids fit in
    `DCP_TOPK_COMPACT_MAX_LOCAL_ID_BITS - extra_rank_bits` bits."""
    max_local_bits = DCP_TOPK_COMPACT_MAX_LOCAL_ID_BITS - extra_rank_bits
    if (
        dcp_world_size <= 1
        or cp_interleave <= 0
        or extra_rank_bits < 0
        or max_local_bits < 1
    ):
        return 0
    max_local_width = 1 << max_local_bits
    full_cycles = max_local_width // cp_interleave
    return (
        full_cycles * dcp_world_size * cp_interleave
        if full_cycles > 0
        else max_local_width
    )


def dcp_topk_compact_wire_spec(
    num_positions: int | None,
    dcp_world_size: int,
    cp_interleave: int,
    logits_dtype: torch.dtype = torch.float32,
    extra_rank_bits: int = 0,
) -> DCPTopkCompactWireSpec | None:
    """Return the 4-byte compact wire spec for static `num_positions`, or None
    to fall back to the 8-byte wire.

    `extra_rank_bits` reserves intermediate rank bits in the 32-bit wire word
    for bit-reversed recursive-halving reduce-scatter (`log2(W) - 1`).
    """
    if (
        not dcp_topk_compact_wire_enabled()
        or num_positions is None
        or num_positions <= 0
        or dcp_world_size <= 1
        or cp_interleave <= 0
        or extra_rank_bits < 0
    ):
        return None
    local_max = dcp_decode_logits_width(num_positions, dcp_world_size, cp_interleave)
    local_id_bits = max(1, (local_max - 1).bit_length())
    id_and_rank_bits = local_id_bits + extra_rank_bits
    if id_and_rank_bits > DCP_TOPK_COMPACT_MAX_LOCAL_ID_BITS:
        return None
    score_bits = 16 if logits_dtype == torch.bfloat16 else 32
    wire_score_bits = min(score_bits, 32 - id_and_rank_bits)
    return DCPTopkCompactWireSpec(
        wire_score_bits=wire_score_bits,
        local_id_bits=local_id_bits,
    )


def _maybe_init_dcp_pairwise_exchanges(
    vllm_config, device: torch.device, dcp_world_size: int
) -> None:
    """Pre-initialize PCIe DMA pairwise channels before KV cache profiling."""
    if (
        vllm_config is None
        or dcp_world_size < 4
        or (dcp_world_size & (dcp_world_size - 1)) != 0
        or not current_platform.is_cuda()
        or not has_cutedsl()
        or device.type != "cuda"
    ):
        return
    scheduler_cfg = getattr(vllm_config, "scheduler_config", None)
    max_batched = (
        getattr(scheduler_cfg, "max_num_batched_tokens", 0)
        if scheduler_cfg is not None
        else 0
    )
    if max_batched < _SHARDED_DCP_TOPK_MIN_ROWS:
        return
    from vllm.distributed.device_communicators.pcie_dma_pairwise import (
        get_pcie_dma_pairwise_exchange,
    )

    num_channels = 2 if vllm_config.parallel_config.use_ubatching else 1
    dcp_group = get_dcp_group()
    for ch in range(num_channels):
        get_pcie_dma_pairwise_exchange(dcp_group, device, channel_id=ch)


def _maybe_init_dcp_pcie_sharded_workspace(
    vllm_config,
    device: torch.device,
    dcp_world_size: int,
    topk_tokens: int,
    compact: bool,
) -> None:
    """Pre-initialize PCIe IPC sharded DCP top-k workspace before KV profiling."""
    if (
        vllm_config is None
        or dcp_world_size < 2
        or topk_tokens not in (512, 1024, 2048)
        or not current_platform.is_cuda()
        or not has_cutedsl()
        or device.type != "cuda"
        or getattr(vllm_config, "scheduler_config", None) is None
    ):
        return
    from vllm.model_executor.kernels.attention.dsa.dcp_topk_pcie_sharded import (
        MAX_PCIE_SHARDED_DCP_TOPK_ROWS,
        get_pcie_sharded_dcp_topk_workspace,
    )
    from vllm.v1.attention.ops.dcp import get_dcp_workspace_max_num_tokens

    max_rows = min(
        get_dcp_workspace_max_num_tokens(vllm_config),
        MAX_PCIE_SHARDED_DCP_TOPK_ROWS,
    )
    if max_rows <= 0:
        return
    num_channels = 2 if vllm_config.parallel_config.use_ubatching else 1
    dcp_group = get_dcp_group()
    for ch in range(num_channels):
        get_pcie_sharded_dcp_topk_workspace(
            dcp_group, device, max_rows, topk_tokens, compact, channel_id=ch
        )


def _lookup_pcie_sharded_dcp_topk_workspace(topk_tokens: int, compact: bool):
    from vllm.model_executor.kernels.attention.dsa.dcp_topk_pcie_sharded import (
        lookup_pcie_sharded_dcp_topk_workspace,
    )

    return lookup_pcie_sharded_dcp_topk_workspace(
        get_dcp_group(),
        topk_tokens,
        compact,
        channel_id=dbo_current_ubatch_id(),
    )


def _merge_dcp_topk_sharded(
    logits: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_tokens: int,
    dcp_rank: int,
    dcp_world_size: int,
    cp_interleave: int,
    row_starts: torch.Tensor | None,
    score_bits: int,
    id_bits: int,
    num_positions: int | None,
    pack_fn,
    select_fn,
    *,
    compact_spec: DCPTopkCompactWireSpec | None = None,
    select_pair_fn=None,
    pairwise_exchange=None,
) -> None:
    """Owner-sharded DCP global top-k merge for large eager batches.

    Replaces the replicated `[world_size, rows, topk, 2]` all-gather with:
    1. Candidate reduce-scatter across ranks: either bit-reversed
       recursive-halving exact top-k over `pairwise_exchange` (PCIe DMA, 0 SMs
       during copy, 2x-4x less uplink/UPI traffic) or flat `all_to_all_single`
       plus local CuteDSL stable top-k on the owned row shard.
    2. Dim-0 `all_gather` of the winning ids (packed as 16-bit words viewed as
       BF16 when all valid ids fit below 65535, else int32).
    """
    rows = topk_indices.shape[0]
    rows_padded = round_up(rows, dcp_world_size)
    shard_rows = rows_padded // dcp_world_size
    bits = dcp_world_size.bit_length() - 1
    is_pow2_ge4 = dcp_world_size >= 4 and (dcp_world_size & (dcp_world_size - 1)) == 0
    elem_bytes = 4 if compact_spec is not None else 8
    stage0_send_bytes = (rows_padded // 2) * topk_tokens * elem_bytes
    rh_bits_ok = (
        compact_spec is None
        or compact_spec.wire_score_bits + compact_spec.local_id_bits + (bits - 1) <= 32
    )
    use_recursive_halving = (
        pairwise_exchange is not None
        and select_pair_fn is not None
        and is_pow2_ge4
        and rh_bits_ok
        and stage0_send_bytes <= pairwise_exchange.slot_bytes
    )

    if use_recursive_halving:
        if compact_spec is not None:
            packed = torch.empty(
                (rows_padded, topk_tokens),
                dtype=torch.int32,
                device=topk_indices.device,
            )
            pack_fn(
                logits,
                topk_indices,
                packed,
                wire_score_bits=compact_spec.wire_score_bits,
                local_id_bits=compact_spec.local_id_bits,
                row_starts=row_starts,
                owner_shard_rows=shard_rows,
                bit_rev_bits=bits,
            )
        else:
            packed = torch.empty(
                (rows_padded, topk_tokens, 2),
                dtype=torch.float32,
                device=topk_indices.device,
            )
            pack_fn(
                logits,
                topk_indices,
                packed,
                dcp_rank,
                dcp_world_size,
                cp_interleave,
                row_starts,
                owner_shard_rows=shard_rows,
                bit_rev_bits=bits,
            )
        packed_wire = packed
    elif compact_spec is not None:
        packed = torch.empty(
            (rows_padded, topk_tokens),
            dtype=torch.int32,
            device=topk_indices.device,
        )
        pack_fn(
            logits,
            topk_indices,
            packed[:rows],
            wire_score_bits=compact_spec.wire_score_bits,
            local_id_bits=compact_spec.local_id_bits,
            row_starts=row_starts,
        )
        if rows_padded > rows:
            packed[rows:].zero_()
        # View as [rows_padded, topk * 2] BF16 so PyNccl transfers 4B words
        # verbatim without requiring unsigned integer NCCL types.
        packed_wire = packed.view(torch.bfloat16)
    else:
        packed = torch.empty(
            (rows_padded, topk_tokens, 2),
            dtype=torch.float32,
            device=topk_indices.device,
        )
        pack_fn(
            logits,
            topk_indices,
            packed[:rows],
            dcp_rank,
            dcp_world_size,
            cp_interleave,
            row_starts,
        )
        if rows_padded > rows:
            packed[rows:, :, 0].fill_(float("-inf"))
            packed[rows:, :, 1].fill_(-1.0)
        packed_wire = packed

    dcp_group = get_dcp_group()

    def _exchange_and_merge() -> None:
        if use_recursive_halving:
            cur = packed
            for s in range(bits):
                stride = 1 << s
                partner = dcp_rank ^ stride
                bit_r = (dcp_rank >> s) & 1
                half = cur.shape[0] // 2
                keep = cur[:half] if bit_r == 0 else cur[half:]
                send = cur[half:] if bit_r == 0 else cur[:half]
                recv, mark_consumed = pairwise_exchange.exchange(send, partner)
                src0, src1 = (keep, recv) if bit_r == 0 else (recv, keep)
                if compact_spec is not None:
                    cur = select_pair_fn(
                        src0,
                        src1,
                        topk_tokens,
                        score_bits=compact_spec.wire_score_bits,
                        id_bits=id_bits,
                        local_id_bits=compact_spec.local_id_bits,
                        cp_interleave=cp_interleave,
                        prev_rank_bits=s,
                        full_world_size=dcp_world_size,
                        return_packed=s < bits - 1,
                    )
                else:
                    cur = select_pair_fn(
                        src0,
                        src1,
                        topk_tokens,
                        score_bits=score_bits,
                        id_bits=id_bits,
                        return_packed=s < bits - 1,
                    )
                mark_consumed()
            local_topk = cur
        else:
            exchanged = dcp_group.all_to_all_single(packed_wire)
            if compact_spec is not None:
                local_topk = select_fn(
                    exchanged.view(torch.int32).view(
                        dcp_world_size, shard_rows, topk_tokens
                    ),
                    topk_tokens,
                    score_bits=compact_spec.wire_score_bits,
                    id_bits=id_bits,
                    local_id_bits=compact_spec.local_id_bits,
                    cp_interleave=cp_interleave,
                )
            else:
                local_topk = select_fn(
                    exchanged.view(dcp_world_size, shard_rows, topk_tokens, 2),
                    topk_tokens,
                    score_bits=score_bits,
                    id_bits=id_bits,
                )
        all_gather_topk_indices(
            local_topk,
            topk_indices,
            num_positions,
            dcp_group,
            use_handoff=False,
        )

    dbo_comm_handoff(_exchange_and_merge)


def _is_hisparse_enabled() -> bool:
    cfg = get_current_vllm_config_or_none()
    return cfg is not None and cfg.attention_config.hisparse_config is not None


def _merge_dcp_topk_global(
    logits: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_tokens: int,
    dcp_rank: int,
    dcp_world_size: int,
    cp_interleave: int,
    row_starts: torch.Tensor | None = None,
    logits_dtype: torch.dtype = torch.float32,
    num_positions: int | None = None,
    direct_max_rows: int = 0,
    ordered: bool = False,
    wire_num_positions: int | None = None,
    owner_filtered: bool = False,
) -> None:
    """Merge each DCP rank's local top-K into the global top-K.

    `topk_indices` are this rank's local top-K positions into its 1/N KV
    shard. A token in the global top-K must also be in its owning rank's local
    top-K (at most `topk_tokens - 1` tokens rank globally above it, hence at
    most that many on its own rank), so exchanging only the per-rank local
    candidates is exact -- equivalent to all-gathering the full logit matrix,
    but it ships `dcp_world_size * topk_tokens` candidates instead of the whole
    score row. Overwrites `topk_indices` with global token ids (`-1` for
    padding); the attention backend localizes them back to physical slots per
    rank.
    The selector keys only the score bits that `logits_dtype` (the dtype the
    MQA logits were computed in, before the FP32 upcast) carries and the id
    bits that positions below `num_positions` use. When `num_positions` fits
    the 4-byte compact wire (<=18 local-id bits per rank), candidates pack into
    one `int32` word viewed as 2×BF16 on the wire and the selector reconstructs
    each candidate's exact global id from `(src_rank, local_id)`.
    `wire_num_positions` (rank-invariant per-chunk global bound, defaulting to
    `num_positions`) controls whether sharded winning-id all-gather uses 2-byte
    uint16 wire without changing the warmed-up selector `id_bits`.

    Batches of at most `direct_max_rows` rows exchange the candidates over
    symmetric memory instead of an NCCL all-gather (the workspace was created
    by `SparseAttnIndexer`).
    """
    if dcp_world_size <= 1:
        return

    if current_platform.is_rocm():
        from vllm.model_executor.kernels.attention.dsa.dcp_indexer_rocm import (
            pack_dcp_candidates,
            select_dcp_candidates,
        )

        packed = pack_dcp_candidates(
            logits, topk_indices, dcp_rank, dcp_world_size, cp_interleave, row_starts
        )
        gathered = get_dcp_group().all_gather(packed, dim=1)
        select_dcp_candidates(gathered, topk_indices)
        return

    # CuteDSL-only path (no PyTorch fallback): Triton-pack each rank's
    # candidates on-device, exchange, then run the CuteDSL stable-topk selector.
    _assert_cutedsl_dcp_merge_supported(logits, topk_indices, topk_tokens)
    dcp_cutedsl = importlib.import_module(
        "vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl"
    )

    dcp_topk_id_bits = dcp_cutedsl.dcp_topk_id_bits
    dcp_topk_score_bits = dcp_cutedsl.dcp_topk_score_bits
    pack_dcp_topk_candidates_compact_cutedsl = (
        dcp_cutedsl.pack_dcp_topk_candidates_compact_cutedsl
    )
    pack_dcp_topk_candidates_cutedsl = dcp_cutedsl.pack_dcp_topk_candidates_cutedsl
    stable_topk_from_gathered_candidates_cutedsl = (
        dcp_cutedsl.stable_topk_from_gathered_candidates_cutedsl
    )

    score_bits = dcp_topk_score_bits(logits_dtype)
    id_bits = 32 if num_positions is None else dcp_topk_id_bits(num_positions)
    compact_spec = dcp_topk_compact_wire_spec(
        num_positions, dcp_world_size, cp_interleave, logits_dtype
    )
    u16_wire_positions = (
        num_positions if wire_num_positions is None else wire_num_positions
    )
    if 0 < topk_indices.shape[0] <= direct_max_rows:
        workspace = _get_direct_dcp_topk_workspace(
            topk_indices.device, direct_max_rows, topk_tokens
        )
        assert workspace is not None
        workspace.merge(
            logits, topk_indices, cp_interleave, row_starts, score_bits, id_bits
        )
    elif (
        topk_indices.shape[0] >= _SHARDED_DCP_TOPK_MIN_ROWS
        and not torch.cuda.is_current_stream_capturing()
    ):
        from vllm.distributed.device_communicators.pcie_dma_pairwise import (
            get_pcie_dma_pairwise_exchange,
        )

        select_pair_fn = getattr(
            dcp_cutedsl, "stable_topk_from_pair_candidates_cutedsl", None
        )
        pairwise_exchange = (
            get_pcie_dma_pairwise_exchange(
                get_dcp_group(),
                topk_indices.device,
                channel_id=dbo_current_ubatch_id(),
            )
            if select_pair_fn is not None
            else None
        )
        sharded_compact_spec = compact_spec
        if pairwise_exchange is not None:
            bits = dcp_world_size.bit_length() - 1
            rh_max_positions = dcp_topk_compact_max_positions(
                dcp_world_size, cp_interleave, extra_rank_bits=bits - 1
            )
            if (
                u16_wire_positions is not None
                and rh_max_positions > 0
                and u16_wire_positions <= rh_max_positions
            ):
                rh_positions = (
                    min(num_positions, rh_max_positions)
                    if num_positions is not None
                    else rh_max_positions
                )
                rh_compact_spec = dcp_topk_compact_wire_spec(
                    rh_positions,
                    dcp_world_size,
                    cp_interleave,
                    logits_dtype,
                    extra_rank_bits=bits - 1,
                )
            else:
                rh_compact_spec = None
            if compact_spec is not None and rh_compact_spec is None:
                # Keep 4-byte flat all-to-all instead of downgrading to 8-byte RH.
                pairwise_exchange = None
            else:
                rows_padded = round_up(topk_indices.shape[0], dcp_world_size)
                rh_elem_bytes = 4 if rh_compact_spec is not None else 8
                rh_stage0_bytes = (rows_padded // 2) * topk_tokens * rh_elem_bytes
                if rh_stage0_bytes <= pairwise_exchange.slot_bytes:
                    sharded_compact_spec = rh_compact_spec
                else:
                    pairwise_exchange = None
        _merge_dcp_topk_sharded(
            logits,
            topk_indices,
            topk_tokens,
            dcp_rank,
            dcp_world_size,
            cp_interleave,
            row_starts,
            score_bits,
            id_bits,
            u16_wire_positions,
            (
                pack_dcp_topk_candidates_compact_cutedsl
                if sharded_compact_spec is not None
                else pack_dcp_topk_candidates_cutedsl
            ),
            stable_topk_from_gathered_candidates_cutedsl,
            compact_spec=sharded_compact_spec,
            select_pair_fn=select_pair_fn,
            pairwise_exchange=pairwise_exchange,
        )
    elif (
        pcie_ws := _lookup_pcie_sharded_dcp_topk_workspace(
            topk_tokens, compact_spec is not None
        )
    ) is not None and pcie_ws.should_use(topk_indices.shape[0]):
        dbo_comm_handoff(
            pcie_ws.merge,
            logits,
            topk_indices,
            cp_interleave,
            row_starts,
            score_bits,
            id_bits,
            wire_score_bits=(
                compact_spec.wire_score_bits if compact_spec is not None else 0
            ),
            local_id_bits=(
                compact_spec.local_id_bits if compact_spec is not None else 0
            ),
            owner_filtered=owner_filtered,
        )
    elif compact_spec is not None:
        packed = torch.empty(
            topk_indices.shape,
            dtype=torch.int32,
            device=topk_indices.device,
        )
        pack_dcp_topk_candidates_compact_cutedsl(
            logits,
            topk_indices,
            packed,
            wire_score_bits=compact_spec.wire_score_bits,
            local_id_bits=compact_spec.local_id_bits,
            row_starts=row_starts,
        )
        # View as [rows, topk * 2] BF16 so FlashInfer PCIe IPC (4096 BF16 wide,
        # <=512 KiB/rank up to 64 rows at topk=2048), PcieDmaRing, and PyNccl
        # transfer 4B/candidate verbatim along dim 0.
        gathered_wire = dbo_comm_handoff(
            get_dcp_group().all_gather, packed.view(torch.bfloat16), dim=0
        )
        stable_topk_from_gathered_candidates_cutedsl(
            gathered_wire.view(torch.int32).view(dcp_world_size, *packed.shape),
            topk_tokens,
            out=topk_indices,
            score_bits=compact_spec.wire_score_bits,
            id_bits=id_bits,
            local_id_bits=compact_spec.local_id_bits,
            cp_interleave=cp_interleave,
        )
    else:
        packed = torch.empty(
            (*topk_indices.shape, 2),
            dtype=torch.float32,
            device=topk_indices.device,
        )
        pack_dcp_topk_candidates_cutedsl(
            logits,
            topk_indices,
            packed,
            dcp_rank,
            dcp_world_size,
            cp_interleave,
            row_starts,
        )
        # Gather along dim 0 and let the selector read the rank-major
        # [world_size, rows, topk, 2] result: a dim-1 gather would reorder it into
        # [rows, world_size * topk, 2] with a full extra copy.
        gathered = dbo_comm_handoff(get_dcp_group().all_gather, packed, dim=0)
        stable_topk_from_gathered_candidates_cutedsl(
            gathered.view(dcp_world_size, *packed.shape),
            topk_tokens,
            out=topk_indices,
            score_bits=score_bits,
            id_bits=id_bits,
        )

    if ordered:
        # The stable key fixes membership; atomic writers can permute the slots.
        # Descending IDs keep the -1 padding at the end.
        topk_indices.copy_(topk_indices.sort(dim=-1, descending=True).values)


def dcp_gather_kv_rows(
    local_padded: torch.Tensor,
    deinterleave_idx: torch.Tensor,
    gathered_buf: torch.Tensor,
    out_buf: torch.Tensor,
) -> torch.Tensor:
    """All-gather this rank's KV shard and return it in global token order."""
    gathered = gathered_buf[: get_dcp_group().world_size * local_padded.shape[0]]
    dist.all_gather_into_tensor(
        gathered, local_padded.contiguous(), group=get_dcp_group().device_group
    )
    return torch.index_select(
        gathered, 0, deinterleave_idx, out=out_buf[: deinterleave_idx.shape[0]]
    )


@triton.jit
def _fused_indexer_q_rope_quant_kernel(
    positions,
    q,
    q_s0,
    q_s1,
    cos_sin_cache,
    cos_sin_s0,
    q_fp8,
    q_fp8_s0,
    q_fp8_s1,
    weights,
    weights_s0,
    weights_s1,
    weights_out,
    weights_out_s0,
    weights_out_s1,
    softmax_scale,
    head_scale,
    fp8_min: tl.constexpr,
    fp8_max: tl.constexpr,
    is_neox: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    offs32 = tl.arange(0, 32)
    offs64 = tl.arange(0, 64)

    pos = tl.load(positions + token)
    cos = tl.load(cos_sin_cache + pos * cos_sin_s0 + offs32).to(tl.float32)
    sin = tl.load(cos_sin_cache + pos * cos_sin_s0 + 32 + offs32).to(tl.float32)
    q_base = q + token * q_s0 + head * q_s1
    out_base = q_fp8 + token * q_fp8_s0 + head * q_fp8_s1

    if is_neox:
        # NeoX layout, x0 = q[0:32], x1 = q[32:64]
        x0 = tl.load(q_base + offs32).to(tl.float32)
        x1 = tl.load(q_base + 32 + offs32).to(tl.float32)
    else:
        # interleaved layout
        # x0 = q[0, 2, 4, ...], x1 = q[1, 3, 5, ...]
        x0 = tl.load(q_base + offs32 * 2).to(tl.float32)
        x1 = tl.load(q_base + offs32 * 2 + 1).to(tl.float32)
    r0 = (x0 * cos - x1 * sin).to(tl.bfloat16).to(tl.float32)
    r1 = (x1 * cos + x0 * sin).to(tl.bfloat16).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(r0)), tl.max(tl.abs(r1)))

    q_nope = tl.load(q_base + 64 + offs64).to(tl.float32)
    amax = tl.maximum(amax, tl.max(tl.abs(q_nope)))
    scale_raw = tl.maximum(amax, 1e-10) * (1.0 / fp8_max)
    # e8m0 format
    q_scale = tl.math.exp2(tl.ceil(tl.log2(scale_raw)))

    if is_neox:
        tl.store(
            out_base + offs32,
            tl.clamp(r0 / q_scale, fp8_min, fp8_max).to(q_fp8.dtype.element_ty),
        )
        tl.store(
            out_base + 32 + offs32,
            tl.clamp(r1 / q_scale, fp8_min, fp8_max).to(q_fp8.dtype.element_ty),
        )
    else:
        tl.store(
            out_base + offs32 * 2,
            tl.clamp(r0 / q_scale, fp8_min, fp8_max).to(q_fp8.dtype.element_ty),
        )
        tl.store(
            out_base + offs32 * 2 + 1,
            tl.clamp(r1 / q_scale, fp8_min, fp8_max).to(q_fp8.dtype.element_ty),
        )
    tl.store(
        out_base + 64 + offs64,
        tl.clamp(q_nope / q_scale, fp8_min, fp8_max).to(q_fp8.dtype.element_ty),
    )

    weight = tl.load(weights + token * weights_s0 + head * weights_s1).to(tl.float32)
    tl.store(
        weights_out + token * weights_out_s0 + head * weights_out_s1,
        weight * q_scale * softmax_scale * head_scale,
    )


def fused_indexer_q_rope_quant(
    positions: torch.Tensor,
    q: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    weights: torch.Tensor,
    softmax_scale: float,
    head_scale: float,
    is_neox: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert current_platform.is_cuda()
    assert q.dtype == torch.bfloat16
    assert q.shape[-1] == 128
    assert cos_sin_cache.shape[-1] == 64
    assert weights.shape == q.shape[:2]

    q_fp8 = torch.empty_like(q, dtype=current_platform.fp8_dtype())
    weights_out = torch.empty_like(weights, dtype=torch.float32)
    fp8_min, fp8_max = get_fp8_min_max()
    _fused_indexer_q_rope_quant_kernel[(q.shape[0], q.shape[1])](
        positions,
        q,
        q.stride(0),
        q.stride(1),
        cos_sin_cache,
        cos_sin_cache.stride(0),
        q_fp8,
        q_fp8.stride(0),
        q_fp8.stride(1),
        weights,
        weights.stride(0),
        weights.stride(1),
        weights_out,
        weights_out.stride(0),
        weights_out.stride(1),
        softmax_scale,
        head_scale,
        fp8_min=fp8_min,
        fp8_max=fp8_max,
        is_neox=is_neox,
        num_warps=1,
    )
    return q_fp8, weights_out


@triton.jit
def _upcast_logits_kernel(src_ptr, dst_ptr, row_ends_ptr, stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    end = tl.load(row_ends_ptr + row)
    src_ptr += row.to(tl.int64) * stride
    dst_ptr += row.to(tl.int64) * stride
    for start in range(tl.program_id(1) * BLOCK, end, tl.num_programs(1) * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < end
        vals = tl.load(src_ptr + offs, mask=mask)
        tl.store(dst_ptr + offs, vals.to(tl.float32), mask=mask)


def as_fp32_logits(logits: torch.Tensor, row_ends: torch.Tensor) -> torch.Tensor:
    """Upcast BF16 MQA logits for the FP32 top-k kernels.

    Only columns below `row_ends` (int32, one per row) are converted, the
    span the consumers read; DeepGEMM's aligned row stride is kept, with
    storage for whole rows (gvr_2 reads the logits as [rows, stride]).
    """
    if logits.dtype == torch.float32:
        return logits
    num_rows, width = logits.shape
    assert logits.stride(1) == 1
    out = torch.empty(
        (num_rows, max(logits.stride(0), width)),
        dtype=torch.float32,
        device=logits.device,
    )[:, :width]
    if num_rows == 0 or width == 0:
        return out
    assert row_ends.numel() == num_rows and row_ends.dtype == torch.int32
    # About two 8-warp CTAs per SM.
    block = 1024
    ctas = 2 * num_compute_units(logits.device.index)
    splits = min(triton.cdiv(width, block), max(1, ctas // num_rows))
    _upcast_logits_kernel[(num_rows, splits)](
        logits, out, row_ends.contiguous(), logits.stride(0), BLOCK=block, num_warps=8
    )
    return out


def _decode_chunk_ranges(
    rows: int, width: int, budget: int, itemsize: int
) -> list[tuple[int, int]]:
    """Partition independent Q rows under a payload budget of logits whose
    elements take `itemsize` bytes."""
    if budget < 0:
        raise ValueError("Decode logits budget must be nonnegative")
    if not rows or not budget or rows * width * itemsize <= budget:
        return []
    limit = budget // (itemsize * width) // 16 * 16
    if limit < 16:
        raise ValueError("Decode logits budget must fit at least 16 logits rows")
    units = (rows + 15) // 16
    count = (units + limit // 16 - 1) // (limit // 16)
    base, extra = divmod(units, count)
    ranges = []
    start = 0
    # Allocate the largest scratch first so later graph nodes can reuse it.
    for i in range(count):
        end = min(rows, start + 16 * (base + (i < extra)))
        ranges.append((start, end))
        start = end
    return ranges


def _varlen_decode_rows(
    q: torch.Tensor,
    q_scale: torch.Tensor | None,
    weights: torch.Tensor,
    kv_cache: torch.Tensor,
    decode: DeepSeekV32IndexerDecodeMetadata,
    max_model_len: int,
    max_seq_len: int,
    topk_backend: str,
    topk_tokens: int,
    topk_indices_buffer: torch.Tensor,
    candidate_blocks: torch.Tensor | None,
    candidate_block_size: int,
    candidate_write: bool,
    logits_dtype: torch.dtype,
    start: int,
    end: int,
) -> None:
    """The varlen (SM100) decode logits, candidate selection and top-k of rows
    `[start, end)`, with the slice's own DeepGEMM schedule."""
    assert decode.indices is not None
    seq_lens = decode.seq_lens[start:end]
    indices = decode.indices[start:end]
    schedule = decode.schedule_metadata
    if end - start < decode.seq_lens.shape[0]:
        schedule = get_paged_mqa_logits_metadata(
            seq_lens, kv_cache.shape[1], schedule.shape[0] - 1, indices=indices
        )
    logits = fp8_fp4_paged_mqa_logits(
        (q[start:end], q_scale[start:end] if q_scale is not None else None),
        kv_cache,
        weights[start:end],
        seq_lens,
        decode.block_table[start:end],
        schedule,
        max_model_len=max_model_len,
        logits_dtype=logits_dtype,
        indices=indices,
    )
    row_ends = seq_lens.view(-1)
    selector = get_indexer_topk(topk_backend)
    if not selector.takes_bf16_logits(logits, topk_tokens, end - start):
        logits = as_fp32_logits(logits, row_ends)
    if candidate_blocks is not None:
        candidates = candidate_blocks[start:end]
        if candidate_write:
            _select_candidate_blocks(
                logits,
                None,
                row_ends,
                candidates.shape[1],
                candidate_block_size,
                candidates,
                1,
                score_dtype=(
                    torch.float32 if topk_backend in ("auto", "persistent") else None
                ),
            )
        else:
            _apply_candidate_mask(
                logits, None, row_ends, candidates, candidate_block_size, 1
            )
    selector(
        logits,
        seq_lens,
        1,
        topk_indices_buffer[start:end, :topk_tokens],
        topk_tokens,
        max_seq_len,
    )


def _gather_workspace_shapes(
    total_seq_lens: int,
    head_dim: int,
    fp8_dtype: torch.dtype,
    use_fp4_cache: bool,
) -> tuple[tuple[tuple[int, int], torch.dtype], tuple[tuple[int, int], torch.dtype]]:
    """Return ((values_shape, values_dtype), (scales_shape, scales_dtype)) for
    the K-gather workspace. FP8 path: (T, head_dim) fp8 + (T, 4) uint8 fp32
    scales. MXFP4 path: (T, head_dim // 2) uint8 packed mxfp4 +
    (T, head_dim // MXFP4_BLOCK_SIZE) uint8 ue8m0 scales."""
    if use_fp4_cache:
        return (
            ((total_seq_lens, head_dim // 2), torch.uint8),
            ((total_seq_lens, head_dim // MXFP4_BLOCK_SIZE), torch.uint8),
        )
    return (
        ((total_seq_lens, head_dim), fp8_dtype),
        ((total_seq_lens, 4), torch.uint8),
    )


def dcp_decode_logits_width(
    max_model_len: int, dcp_world_size: int, cp_kv_cache_interleave_size: int
) -> int:
    """Logits columns a decode row can use on one rank.

    Under DCP each rank scores only the KV it holds, so its decode context
    lengths are local (`get_dcp_local_seq_lens`): at most
    `cdiv(max_model_len, dcp_world_size * interleave) * interleave` tokens.
    """
    if dcp_world_size <= 1:
        return max_model_len
    interleave = cp_kv_cache_interleave_size
    return cdiv(max_model_len, dcp_world_size * interleave) * interleave


def kv_cache_as_quant_view(
    kv_cache: torch.Tensor,
    head_dim: int,
    use_fp4_cache: bool,
) -> torch.Tensor:
    """4D `[num_blocks, block_size, 1, head_width]` view expected by
    DeepGEMM, from the 3D indexer kv-cache allocation."""
    if use_fp4_cache:
        assert kv_cache.ndim == 3 and kv_cache.dtype == torch.uint8
        num_blocks, block_size, _ = kv_cache.shape
        page_bytes = int(kv_cache.stride(0))
        fp4_bytes = head_dim // 2 + head_dim // MXFP4_BLOCK_SIZE
        return torch.as_strided(
            kv_cache,
            size=(num_blocks, block_size, 1, fp4_bytes),
            stride=(page_bytes, fp4_bytes, fp4_bytes, 1),
        )
    return kv_cache.unsqueeze(-2)


def dcp_shardq_context(
    forward_context, k_cache_prefix: str
) -> "tuple[str, DcpShardQContext] | None":
    """The MLA layer and gathered context of a DCP ShardQ step whose MLA
    layer this indexer cache follows (`shardq_layer_name`), or None."""
    k_cache = forward_context.no_compile_layers.get(k_cache_prefix)
    mla_layer_name = getattr(k_cache, "shardq_layer_name", "")
    if not mla_layer_name:
        return None
    mla_metadata = forward_context.attn_metadata[mla_layer_name]
    assert isinstance(mla_metadata, MLACommonMetadata)
    gathered_context = mla_metadata.dcp_gathered_context
    if gathered_context is None:
        return None
    return mla_layer_name, gathered_context


def should_skip_indexer_scoring(
    mla_metadata: object, cudagraph_runtime_mode: CUDAGraphMode
) -> bool:
    """Whether the indexer can skip scoring because the main MLA runs a pure
    prefill on dense MHA, which does not read the top-k indices.

    The indexer and main MLA may classify the same short extend differently
    because they use independent decode thresholds, so this takes the main MLA
    metadata. The indexer K cache must still be written.
    """
    prefill = getattr(mla_metadata, "prefill", None)
    return (
        cudagraph_runtime_mode != CUDAGraphMode.FULL
        and getattr(prefill, "route", None) is SparseMLAPrefillRoute.DENSE_MHA
        and getattr(mla_metadata, "num_decode_tokens", -1) == 0
        and not torch.cuda.is_current_stream_capturing()
    )


@eager_break_during_capture
def _decode_topk_tp_split(
    q: tuple[torch.Tensor, torch.Tensor | None],
    weights: torch.Tensor,
    kv_cache: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    topk_dst: torch.Tensor,
    topk_tokens: int,
    max_model_len: int,
    max_seq_len: int,
    logits_dtype: torch.dtype,
    topk_backend: str,
) -> None:
    """Decode logits and top-k with the requests split across TP ranks.

    The indexer and its K cache are replicated over the TP group, so each rank
    scores a contiguous share of the requests and one all-gather assembles
    every row's selection. Rows are scored independently, so the result equals
    every rank scoring every request.
    """
    from vllm.models.common.ops.sequence_parallel import tp_all_gather

    q_values, q_scale = q
    batch_size, next_n = q_values.shape[:2]
    per_rank = cdiv(batch_size, get_tensor_model_parallel_world_size())
    start = min(get_tensor_model_parallel_rank() * per_rank, batch_size)
    end = min(start + per_rank, batch_size)
    local = torch.full(
        (per_rank * next_n, topk_tokens),
        -1,
        dtype=topk_dst.dtype,
        device=q_values.device,
    )
    if end > start:
        local_seq_lens = seq_lens[start:end]
        schedule = get_paged_mqa_logits_metadata(
            local_seq_lens, kv_cache.shape[1], num_compute_units(q_values.device.index)
        )
        logits = fp8_fp4_paged_mqa_logits(
            (q_values[start:end], None if q_scale is None else q_scale[start:end]),
            kv_cache,
            weights[start * next_n : end * next_n],
            local_seq_lens,
            block_table[start:end],
            schedule,
            max_model_len=max_model_len,
            logits_dtype=logits_dtype,
        )
        if not get_indexer_topk(topk_backend).takes_bf16_logits(
            logits, topk_tokens, logits.shape[0]
        ):
            logits = as_fp32_logits(logits, local_seq_lens.view(-1))
        get_indexer_topk(topk_backend)(
            logits,
            local_seq_lens,
            next_n,
            local[: (end - start) * next_n],
            topk_tokens,
            max_seq_len,
        )
    # Every rank before the last non-empty one is full, so the real rows are
    # the gathered prefix.
    topk_dst[: batch_size * next_n, :topk_tokens] = tp_all_gather(local)[
        : batch_size * next_n
    ]


def _run_dcp_kv_gathered_prefill_chunk(
    *,
    chunk,
    kv_cache: torch.Tensor,
    k_quant_full: torch.Tensor,
    k_scale_full: torch.Tensor,
    q_slice: torch.Tensor,
    q_scale_slice: torch.Tensor | None,
    weights_slice: torch.Tensor,
    topk_indices: torch.Tensor,
    quant_block_size: int,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    use_fp4_cache: bool,
    dcp_world_size: int,
    topk_backend: str,
    logits_dtype: torch.dtype,
    k_gathered_at: int | None,
) -> int | None:
    """Pure-prefill DCP 2a-shard: Indexer KV AG + M/W sharded compute + u20 AG."""
    kv_gather = chunk.dcp_kv_gather
    assert kv_gather is not None
    num_rows = q_slice.shape[0]
    if chunk.total_seq_lens == 0 or num_rows == 0:
        topk_indices.fill_(-1)
        return k_gathered_at

    dcp_group = get_dcp_group()
    val_bytes, scale_bytes, row_bytes = indexer_kv_row_layout(
        head_dim, quant_block_size, use_fp4_cache
    )
    k_quant = k_quant_full[: chunk.total_seq_lens]
    k_scale = k_scale_full[: chunk.total_seq_lens]

    if not chunk.skip_kv_gather or k_gathered_at != dbo_yield_count():
        ws = get_indexer_dcp_gather_workspace(
            dcp_group,
            kv_gather.shard_rows,
            row_bytes,
            2 if dbo_enabled() else 1,
            q_slice.device,
        )
        shard, gathered = ws.get_slot(dbo_current_ubatch_id(), kv_gather.shard_rows)
        assert chunk.local_cu_seq_lens is not None
        pack_local_indexer_kv(
            kv_cache,
            shard,
            chunk.block_table,
            chunk.local_cu_seq_lens,
            kv_gather.shard_req_starts,
            kv_gather.num_shard_rows,
            val_bytes,
            scale_bytes,
        )
        wire_rows = kv_gather.shard_rows // DCP_INDEXER_GATHER_ROW_GROUP
        wire_cols = row_bytes * DCP_INDEXER_GATHER_ROW_GROUP
        shard_wire = shard.view(wire_rows, wire_cols)
        gathered_wire = gathered.view(dcp_world_size * wire_rows, wire_cols)
        dcp_all_gather_into(dcp_group, gathered_wire, shard_wire, use_handoff=True)
        deinterleave_indexer_kv(
            gathered,
            k_quant,
            k_scale,
            chunk.cu_seq_lens,
            kv_gather.shard_req_starts,
            chunk.total_seq_lens,
            kv_gather.shard_rows,
            dcp_world_size,
            kv_gather.cp_interleave,
            val_bytes,
            scale_bytes,
        )
        k_gathered_at = dbo_yield_count()

    local_topk = torch.empty(
        (kv_gather.shard_q_rows, topk_tokens),
        dtype=torch.int32,
        device=q_slice.device,
    )
    local_m = kv_gather.local_q_end - kv_gather.local_q_start
    if local_m < kv_gather.shard_q_rows:
        local_topk[local_m:].fill_(-1)

    max_global_k = chunk.max_global_seqlen_k or chunk.max_seqlen_k
    use_mx_scales = not use_fp4_cache and mqa_logits_use_mx_scales()
    use_sm120_fused = (
        kv_gather.local_cu_seqlens_q is not None
        and kv_gather.local_q_causal_offsets is not None
        and should_use_sm120_fused_dcp_kv_gather(
            num_rows,
            max_global_k,
            topk_backend,
            num_heads=q_slice.shape[1],
            head_dim=head_dim,
            topk=topk_tokens,
            use_mx_scales=use_mx_scales,
            use_fp4_cache=use_fp4_cache,
        )
    )

    if local_m > 0:
        q_local = q_slice[kv_gather.local_q_start : kv_gather.local_q_end]
        q_scale_local = (
            q_scale_slice[kv_gather.local_q_start : kv_gather.local_q_end]
            if q_scale_slice is not None
            else None
        )
        weights_local = weights_slice[kv_gather.local_q_start : kv_gather.local_q_end]
        local_topk_valid = local_topk[:local_m]

        if use_fp4_cache:
            q_local_cast = q_local.view(torch.int8)
            k_quant_cast = k_quant.view(torch.int8)
            k_scale_cast = k_scale.view(torch.int32).squeeze(-1)
        else:
            q_local_cast = q_local
            k_quant_cast = k_quant
            k_scale_cast = k_scale.view(
                torch.int32 if use_mx_scales else torch.float32
            ).squeeze(-1)

        if use_sm120_fused:
            # Deadlock guard: SM120 fused DSA indexer uses a cooperative launch
            # (`cudaLaunchAttributeCooperative`), which deadlocks if a concurrent
            # `PcieDmaRing` collective holds SMs on `comm_stream`. Drain
            # `comm_stream` before launch; the `dbo_comm_handoff` below ensures
            # `comm_stream` waits for `compute_stream` before the next collective.
            dbo_wait_comm_stream()
            q_scale_sm120 = (
                q_scale_local.contiguous()
                .view(torch.int32)
                .reshape(local_m, q_local.shape[1])
                if use_fp4_cache and q_scale_local is not None
                else None
            )
            assert kv_gather.local_cu_seqlens_q is not None
            assert kv_gather.local_q_causal_offsets is not None
            sm120_dsa_indexer_prefill(
                q_local_cast,
                k_quant_cast,
                k_scale_cast,
                weights_local,
                kv_gather.local_cu_seqlens_q,
                chunk.cu_seq_lens,
                kv_gather.local_q_causal_offsets,
                kv_gather.compress_ratio,
                max_global_k,
                local_topk_valid,
                q_scale=q_scale_sm120,
            )
        else:
            dense_rows = dense_logits_rows(max_global_k)
            ks_local = kv_gather.local_cu_seqlen_ks
            ke_local = kv_gather.local_cu_seqlen_ke
            for sub in range(0, local_m, dense_rows):
                rows = slice(sub, min(sub + dense_rows, local_m))
                q_scale_rows, chunk_weights = mqa_logits_mx_inputs(
                    q_local_cast[rows],
                    q_scale_local[rows] if q_scale_local is not None else None,
                    weights_local[rows],
                    logits_dtype,
                )
                row_ends = ke_local[rows] - ks_local[rows]
                logits = fp8_fp4_mqa_logits(
                    (q_local_cast[rows], q_scale_rows),
                    (k_quant_cast, k_scale_cast),
                    chunk_weights,
                    ks_local[rows],
                    ke_local[rows],
                    max_global_k,
                    logits_dtype=logits_dtype,
                )
                selector = get_indexer_topk(topk_backend)
                if selector.prefill_takes_bf16_logits(logits, topk_tokens, 1):
                    deep_select_topk(
                        logits,
                        topk_tokens,
                        end=row_ends,
                        output_idx=local_topk_valid[rows],
                        mask_out_of_range=True,
                    )
                else:
                    logits = as_fp32_logits(logits, row_ends)
                    selector.forward_prefill(
                        logits,
                        None,
                        row_ends,
                        local_topk_valid[rows],
                        topk_tokens,
                    )
                del logits

    wire_positions = max(1, min(max_model_len, max_global_k))
    all_gather_topk_indices(
        local_topk,
        topk_indices,
        wire_positions,
        dcp_group,
        use_handoff=True,
    )
    return k_gathered_at


@eager_break_during_capture
def sparse_attn_indexer(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor | None,
    k: torch.Tensor | None,
    weights: torch.Tensor,
    quant_block_size: int,
    scale_fmt: str | None,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor,
    skip_k_cache_insert: bool,
    use_pcp: bool,
    pcp_shard_decode_requests: bool,
    dense_mha_metadata_layer_name: LayerNameType,
    use_fp4_cache: bool = False,
    dcp_rank: int = 0,
    dcp_world_size: int = 1,
    cp_kv_cache_interleave_size: int = 1,
    skip_topk_buffer_clear: bool = False,
    candidate_blocks: torch.Tensor | None = None,
    candidate_block_size: int = 0,
    candidate_write: bool = False,
    topk_backend: str = "auto",
    logits_dtype: torch.dtype = torch.float32,
    dcp_direct_topk_max_rows: int = 0,
    cp_group_name: str | None = None,
) -> torch.Tensor:
    # careful! this will be None in dummy run
    forward_context = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    fp8_dtype = current_platform.fp8_dtype()
    k_cache_prefix = _resolve_layer_name(k_cache_prefix)
    cp_group = (
        get_group_by_name(cp_group_name)
        if cp_group_name
        else (get_pcp_group() if use_pcp else None)
    )

    if candidate_blocks is not None:
        # Candidate blocks are request-local; the DCP-sharded logits layout
        # would need per-rank translation that is not implemented.
        assert dcp_world_size == 1, (
            "v4.1 two-level candidate filtering is not supported with DCP."
        )
        assert candidate_block_size > 0

    fused_mqa_topk = use_fused_mqa_topk(
        query_shape=q_quant.shape[1:],
        topk=topk_tokens,
        fp4_cache=use_fp4_cache,
        full_context=use_pcp or dcp_world_size == 1,
        candidate_selection=candidate_blocks is not None,
    )

    # DeepSelect ranks BF16 decode logits directly; other top-k backends and
    # the DCP merge read an FP32 copy.
    fp32_decode_logits = topk_backend != "deep_select" or dcp_world_size != 1

    decode_budget = envs.VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB * 1024 * 1024
    chunk_decode = (
        decode_budget > 0
        and current_platform.is_device_capability_family(100)
        and not use_pcp
        and dcp_world_size == 1
        and topk_backend in ("auto", "persistent")
        and topk_tokens in (512, 1024, 2048)
    )

    # assert isinstance(attn_metadata, dict)
    if not isinstance(attn_metadata, dict):
        # Reserve workspace for indexer during profiling run
        values_spec, scales_spec = _gather_workspace_shapes(
            total_seq_lens, head_dim, fp8_dtype, use_fp4_cache
        )
        profile_specs: list[tuple[tuple[int, ...], torch.dtype]] = [
            values_spec,
            scales_spec,
            ((RADIX_TOPK_WORKSPACE_SIZE,), torch.uint8),
        ]
        if use_pcp and dcp_world_size > 1:
            # The PCP+DCP path takes an all-gather destination and a
            # de-interleaved result.
            gather_spec = _gather_workspace_shapes(
                total_seq_lens, head_dim, fp8_dtype, use_fp4_cache
            )
            profile_specs.extend(gather_spec * 2)
        current_workspace_manager().get_simultaneous(*profile_specs)
        if fused_mqa_topk:
            # Allocate the largest fused_mqa_topk workspaces so they are
            # accounted for (freed again, they overlap the dense logits below).
            get_fused_mqa_topk_workspaces(q_quant.device, q_quant.shape[0])

        # Decode rows per step: each decode is padded to 1 + speculative tokens.
        # The profiling run sets the vLLM config; other dummy runs may not.
        max_decode_tokens = 0
        if (cfg := get_current_vllm_config_or_none()) is not None:
            max_decode_tokens = min(
                cfg.scheduler_config.max_num_seqs,
                cfg.scheduler_config.max_num_batched_tokens,
            ) * (1 + cfg.num_speculative_tokens)

        # Needed with the fused kernel too: chunks fused_mqa_topk_chunk keeps
        # dense take this path (row-split to stay within the budget).
        # Dummy allocation for the peak logits memory during inference: a
        # prefill chunk's, or the decode logits, which eager and piecewise
        # steps allocate outside the CUDA graph pools. DeepGEMM emits them in
        # `logits_dtype`, each row holding whole KV splits at a 1024-byte
        # stride; an FP32 copy of BF16 logits keeps that stride. The chunk
        # splitter caps prefill logits at the budget in FP32. DeepSelect ranks
        # BF16 logits without the copy, but the bound keeps it for chunks that
        # DeepSelect does not take (e.g. under DCP).
        split_kv = 384 if current_platform.is_device_capability_family(100) else 256
        row_align = math.lcm(split_kv, 1024 // logits_dtype.itemsize)
        copy_bytes = 0 if logits_dtype == torch.float32 else torch.float32.itemsize
        decode_copy_bytes = copy_bytes if fp32_decode_logits else 0
        if chunk_decode:
            # A decode chunk holds at most the budget, read in place by top-k.
            max_decode_tokens = min(
                max_decode_tokens,
                decode_budget // (logits_dtype.itemsize * max_model_len),
            )
            decode_copy_bytes = 0
        decode_width = max_model_len
        if not use_pcp:
            # Decode rows score only this rank's KV shard, as below.
            decode_width = dcp_decode_logits_width(
                max_model_len, dcp_world_size, cp_kv_cache_interleave_size
            )
        prefill_budget = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
        max_logits_bytes = max(
            prefill_budget
            // torch.float32.itemsize
            * (logits_dtype.itemsize + copy_bytes),
            max_decode_tokens
            * round_up(decode_width, row_align)
            * (logits_dtype.itemsize + decode_copy_bytes),
        )
        _ = torch.empty(
            max_logits_bytes, dtype=torch.uint8, device=hidden_states.device
        )

        return sparse_attn_indexer_fake(
            hidden_states,
            k_cache_prefix,
            kv_cache,
            q_quant,
            q_scale,
            k,
            weights,
            quant_block_size,
            scale_fmt,
            topk_tokens,
            head_dim,
            max_model_len,
            total_seq_lens,
            topk_indices_buffer,
            skip_k_cache_insert,
            use_pcp,
            pcp_shard_decode_requests,
            dense_mha_metadata_layer_name,
            use_fp4_cache,
            candidate_blocks=candidate_blocks,
            candidate_block_size=candidate_block_size,
            candidate_write=candidate_write,
        )
    attn_metadata_narrowed = attn_metadata[k_cache_prefix]
    assert isinstance(attn_metadata_narrowed, DeepseekV32IndexerMetadata)
    slot_mapping = attn_metadata_narrowed.slot_mapping
    has_decode = attn_metadata_narrowed.num_decodes > 0
    prefill_metadata = attn_metadata_narrowed.prefill
    # If all prefills are shorter than the compression ratio, chunks are empty:
    # there are no compressed KV entries to score or select with top-k.
    # Skip prefill workspace setup, which calls max() on the chunks and would
    # raise ValueError for an empty list.
    has_prefill = prefill_metadata is not None and bool(prefill_metadata.chunks)
    num_decode_tokens = attn_metadata_narrowed.num_decode_tokens

    # q_scale is required iff the FP4 cache path is enabled; the FP8 path
    # folds the Q scale into `weights` inside fused_indexer_q_rope_quant.
    if use_fp4_cache:
        assert q_scale is not None, "use_fp4_cache=True requires q_scale"
    else:
        assert q_scale is None, "q_scale must be None when use_fp4_cache=False"

    # During speculative decoding, k may be padded to the CUDA graph batch
    # size while slot_mapping only covers actual tokens. Truncate k to avoid
    # out-of-bounds reads in the kernel.
    # Keep PCP padding so every rank contributes the same all-gather shape.
    num_tokens = slot_mapping.shape[0]
    if k is not None:
        # MTP draft decodes are replicated and use an unexpanded slot mapping.
        if use_pcp and num_tokens > k.shape[0]:
            assert cp_group is not None
            num_tokens //= cp_group.world_size
        k = k[:num_tokens]

    if not skip_k_cache_insert:
        assert k is not None
        k, slot_mapping_for_cache = maybe_gather_indexer_k(
            k,
            slot_mapping,
            num_decode_tokens,
            use_pcp,
            pcp_shard_decode_requests=pcp_shard_decode_requests,
            group=cp_group,
        )
        # scale_fmt can be None, but the function expects str
        assert scale_fmt is not None
        assert not use_fp4_cache, "Unfused FP4 Insert is not supported yet"
        ops.indexer_k_quant_and_cache(
            k,
            kv_cache,
            slot_mapping_for_cache,
            quant_block_size,
            "mxfp8" if mqa_logits_use_mx_scales() else scale_fmt,
        )
    dense_mha_layer = _resolve_layer_name(dense_mha_metadata_layer_name)
    if dense_mha_layer and should_skip_indexer_scoring(
        attn_metadata.get(dense_mha_layer), forward_context.cudagraph_runtime_mode
    ):
        # Deliberately leave the buffer untouched; clearing it would be
        # unnecessary work.
        return topk_indices_buffer

    # The buffer must be pre-filled with -1 (the "no token" sentinel) before the
    # top-k kernels scatter valid indices into it. On the fused deepseek_v32
    # nvidia path, _fused_norm_rope_kernel already cleared the same
    # [:num_tokens, :topk] region earlier in this forward, so skip the redundant
    # fill.
    if not skip_topk_buffer_clear:
        topk_indices_buffer[: hidden_states.shape[0]] = -1
    if has_prefill:
        prefill_metadata = attn_metadata_narrowed.prefill
        assert prefill_metadata is not None
        prefill_chunks = prefill_metadata.chunks
        prefill_kv_cache = kv_cache
        prefill_dcp_world_size = dcp_world_size
        indices = prefill_metadata.shardq_gather_indices
        if dcp_world_size > 1 and (
            dcp_shardq := dcp_shardq_context(forward_context, k_cache_prefix)
        ):
            # A DCP ShardQ step scores its prefill tokens over a gathered copy
            # of their keys, as a non-DCP ShardQ step does: no top-k merge
            # across ranks. Its decode tokens keep the DCP decode path.
            mla_layer_name, gathered_context = dcp_shardq
            assert num_decode_tokens == gathered_context.num_decode_tokens
            prefill_kv_cache = gathered_context.gather(
                forward_context.no_compile_layers[mla_layer_name].kv_cache,
                attn_metadata[mla_layer_name].block_table,  # type: ignore[attr-defined]
                kv_cache,
                attn_metadata_narrowed.block_table,
            )
            prefill_chunks = gathered_context.indexer_chunks
            prefill_dcp_world_size = 1
            indices = gathered_context.gather_indices

        # Get the shared workspace buffers once, sized for this batch's largest
        # chunk rather than the profiled bound (total_seq_lens), so the scratch
        # stays at the workspace head and leaves retained tail spans intact.
        # Layout switches between FP8 (head_dim bytes + 4-byte fp32 scale) and
        # MXFP4 (head_dim/2 bytes packed + head_dim/MXFP4_BLOCK_SIZE ue8m0
        # scales) based on use_fp4_cache.
        workspace_manager = current_workspace_manager()
        k_buf_rows = max(
            c.total_seq_lens
            if (
                c.dcp_kv_gather is not None
                and prefill_dcp_world_size > 1
                and c.pcp_deinterleave_idx is None
                and candidate_blocks is None
            )
            else c.max_local_total_seq_lens
            for c in prefill_chunks
        )
        values_spec, scales_spec = _gather_workspace_shapes(
            k_buf_rows,
            head_dim,
            fp8_dtype,
            use_fp4_cache,
        )
        # PCP + DCP needs two more pairs: the rank-major all-gather destination
        # and the de-interleaved result.
        pcp_chunks = [
            (c, c.pcp_deinterleave_idx)
            for c in prefill_chunks
            if c.pcp_deinterleave_idx is not None
        ]
        gather_specs: list[tuple[tuple[int, int], torch.dtype]] = []
        if pcp_chunks:
            gathered_rows = max(
                dcp_world_size * c.local_total_seq_lens for c, _ in pcp_chunks
            )
            deinterleaved_rows = max(idx.shape[0] for _, idx in pcp_chunks)
            for rows in (gathered_rows, deinterleaved_rows):
                gather_specs.extend(
                    _gather_workspace_shapes(rows, head_dim, fp8_dtype, use_fp4_cache)
                )
        k_quant_full, k_scale_full, *gather_bufs = workspace_manager.get_simultaneous(
            values_spec,
            scales_spec,
            *gather_specs,
        )
        # Under ShardQ the chunks index the shardq_gather_indices tokens. The
        # caller may have computed the query and weights of just those.
        prefill_q, prefill_q_scale, prefill_weights = q_quant, q_scale, weights
        assert indices is None or candidate_blocks is None
        if indices is not None and q_quant.shape[0] != indices.shape[0]:
            prefill_q, prefill_weights = q_quant[indices], weights[indices]
            if q_scale is not None:
                prefill_q_scale = q_scale[indices]
        # A chunk continuing a request reuses the K its first chunk gathered,
        # unless this microbatch yielded since (a DBO hand-off at the DCP
        # merge): the other microbatch gathers into the same workspace.
        k_gathered_at = None
        for chunk in prefill_chunks:
            row_start, row_end = chunk.token_start, chunk.token_end
            if (
                chunk.dcp_kv_gather is not None
                and prefill_dcp_world_size > 1
                and chunk.pcp_deinterleave_idx is None
                and candidate_blocks is None
                and not torch.cuda.is_current_stream_capturing()
            ):
                k_gathered_at = _run_dcp_kv_gathered_prefill_chunk(
                    chunk=chunk,
                    kv_cache=prefill_kv_cache,
                    k_quant_full=k_quant_full,
                    k_scale_full=k_scale_full,
                    q_slice=prefill_q[row_start:row_end],
                    q_scale_slice=(
                        prefill_q_scale[row_start:row_end]
                        if prefill_q_scale is not None
                        else None
                    ),
                    weights_slice=prefill_weights[row_start:row_end],
                    topk_indices=topk_indices_buffer[row_start:row_end, :topk_tokens],
                    quant_block_size=quant_block_size,
                    topk_tokens=topk_tokens,
                    head_dim=head_dim,
                    max_model_len=max_model_len,
                    use_fp4_cache=use_fp4_cache,
                    dcp_world_size=prefill_dcp_world_size,
                    topk_backend=topk_backend,
                    logits_dtype=logits_dtype,
                    k_gathered_at=k_gathered_at,
                )
                continue

            cu_seqlen_ks = chunk.cu_seqlen_ks
            cu_seqlen_ke = chunk.cu_seqlen_ke
            assert chunk.local_cu_seq_lens is not None
            k_quant = k_quant_full[: chunk.max_local_total_seq_lens]
            k_scale = k_scale_full[: chunk.max_local_total_seq_lens]
            if chunk.local_total_seq_lens > 0 and (
                not chunk.skip_kv_gather or k_gathered_at != dbo_yield_count()
            ):
                ops.cp_gather_indexer_k_quant_cache(
                    prefill_kv_cache,
                    k_quant,
                    k_scale,
                    chunk.block_table,
                    chunk.local_cu_seq_lens,
                )
                k_gathered_at = dbo_yield_count()

            # PCP + DCP KV all-gather.
            deinterleave_idx = chunk.pcp_deinterleave_idx
            if deinterleave_idx is not None:
                # local_total_seq_lens is the PCP-padded extent here, so every
                # rank contributes an identically shaped shard.
                gathered_values, gathered_scales, out_values, out_scales = gather_bufs
                shard = k_quant[: chunk.local_total_seq_lens]
                k_quant = dcp_gather_kv_rows(
                    shard, deinterleave_idx, gathered_values, out_values
                )
                k_scale = dcp_gather_kv_rows(
                    k_scale[: chunk.local_total_seq_lens],
                    deinterleave_idx,
                    gathered_scales,
                    out_scales,
                )

            q_slice = prefill_q[row_start:row_end]
            q_scale_slice = (
                prefill_q_scale[row_start:row_end]
                if prefill_q_scale is not None
                else None
            )
            topk_indices = topk_indices_buffer[row_start:row_end, :topk_tokens]

            # DeepGEMM returns compressed logits: row i starts at K position
            # cu_seqlen_ks[i]. None means every row starts at column zero.
            row_starts: torch.Tensor | None = None
            # Rows per dense logits call under the logits budget.
            dense_rows = dense_logits_rows(chunk.max_seqlen_k)
            use_deep_select = False
            if chunk.local_total_seq_lens == 0 or q_slice.shape[0] == 0:
                logits = q_slice.new_empty((q_slice.shape[0], 0), dtype=torch.float32)
                topk_indices.fill_(-1)
            elif fused_mqa_topk and fused_mqa_topk_chunk(
                chunk.max_seqlen_k,
                k_quant.shape[0],
                topk_tokens,
                q_slice.shape[0],
                dense_rows,
            ):
                fused_mqa_topk_prefill(
                    q_slice,
                    k_quant,
                    fused_mqa_topk_key_scales(k_scale),
                    prefill_weights[row_start:row_end],
                    cu_seqlen_ks,
                    cu_seqlen_ke,
                    topk_indices,
                )
                logits = q_slice.new_empty((q_slice.shape[0], 0), dtype=torch.float32)
            else:
                # DeepGEMM scalar-type tags (zero-copy): MXFP4 values → int8
                # (kPackedFP4), scales → int32 squeezed to 1-D kv_sf / 2-D q_sf.
                if use_fp4_cache:
                    q_slice_cast = q_slice.view(torch.int8)
                    k_quant_cast = k_quant.view(torch.int8)
                    k_scale_cast = k_scale.view(torch.int32).squeeze(-1)
                else:
                    q_slice_cast = q_slice
                    k_quant_cast = k_quant
                    k_scale_cast = k_scale.view(
                        torch.int32 if mqa_logits_use_mx_scales() else torch.float32
                    ).squeeze(-1)
                # Chunks planned for fused_mqa_topk are not bounded by the logits
                # budget: split their rows (budget-planned chunks, the only ones
                # under pure DCP, are one window, so the merge below sees all
                # the rows).
                for sub in range(0, q_slice.shape[0], dense_rows):
                    if sub:
                        # Startup reserves logits for one window at a time.
                        del logits
                    rows = slice(sub, min(sub + dense_rows, q_slice.shape[0]))
                    tokens = slice(row_start + rows.start, row_start + rows.stop)
                    if current_platform.is_xpu():
                        if q_scale_slice is not None:
                            raise RuntimeError(
                                "XPU fp8_mqa_logits does not support FP4 Q"
                            )
                        logits = torch.ops.vllm.xpu_fp8_mqa_logits(
                            q_slice_cast[rows],
                            k_quant_cast,
                            k_scale_cast,
                            prefill_weights[tokens],
                            cu_seqlen_ks[rows],
                            cu_seqlen_ke[rows],
                        )
                        row_starts = cu_seqlen_ks[rows]
                        row_ends = cu_seqlen_ke[rows]
                    else:
                        q_scale_rows, chunk_weights = mqa_logits_mx_inputs(
                            q_slice_cast[rows],
                            q_scale_slice[rows] if q_scale_slice is not None else None,
                            prefill_weights[tokens],
                            logits_dtype,
                        )
                        row_ends = cu_seqlen_ke[rows] - cu_seqlen_ks[rows]
                        logits = fp8_fp4_mqa_logits(
                            (q_slice_cast[rows], q_scale_rows),
                            (k_quant_cast, k_scale_cast),
                            chunk_weights,
                            cu_seqlen_ks[rows],
                            cu_seqlen_ke[rows],
                            chunk.max_seqlen_k,
                            logits_dtype=logits_dtype,
                        )
                        # DeepSelect ranks the bf16 logits in place of their exact
                        # fp32 copy; fp32 logits keep the per-row top-k.
                        use_deep_select = get_indexer_topk(
                            topk_backend
                        ).prefill_takes_bf16_logits(
                            logits, topk_tokens, prefill_dcp_world_size
                        )
                        if not use_deep_select:
                            logits = as_fp32_logits(logits, row_ends)
                    if candidate_blocks is not None:
                        # Two-level selection (v4.1): the candidate source
                        # publishes its top blocks; later indexers mask their
                        # scores to them. Both before the row top-k.
                        chunk_candidates = candidate_blocks[tokens]
                        if candidate_write:
                            _select_candidate_blocks(
                                logits,
                                row_starts,
                                row_ends,
                                chunk_candidates.shape[1],
                                candidate_block_size,
                                chunk_candidates,
                            )
                        else:
                            _apply_candidate_mask(
                                logits,
                                row_starts,
                                row_ends,
                                chunk_candidates,
                                candidate_block_size,
                            )
                    if use_deep_select:
                        deep_select_topk(
                            logits,
                            topk_tokens,
                            end=row_ends,
                            output_idx=topk_indices[rows],
                            mask_out_of_range=True,
                        )
                    else:
                        get_indexer_topk(topk_backend).forward_prefill(
                            logits,
                            row_starts,
                            row_ends,
                            topk_indices[rows],
                            topk_tokens,
                        )

            if deinterleave_idx is None:
                # Under the PCP path the top-k already ran over the whole
                # context. chunk.max_global_seqlen_k is the rank-invariant
                # global max compressed seqlen for this chunk (falling back to
                # chunk.max_seqlen_k for synthetic chunks), so pass it for u16
                # wire selection while keeping num_positions=max_model_len
                # static for the warmed-up selector CompileKey.
                wire_max_seqlen = chunk.max_global_seqlen_k or chunk.max_seqlen_k
                _merge_dcp_topk_global(
                    logits,
                    topk_indices,
                    topk_tokens,
                    dcp_rank,
                    prefill_dcp_world_size,
                    cp_kv_cache_interleave_size,
                    row_starts=row_starts,
                    logits_dtype=logits_dtype,
                    num_positions=max_model_len,
                    direct_max_rows=dcp_direct_topk_max_rows,
                    ordered=get_indexer_topk(topk_backend).uses_deterministic_topk(
                        topk_tokens
                    ),
                    wire_num_positions=max(1, min(max_model_len, wire_max_seqlen)),
                )
            # Free this chunk's logits before the next chunk allocates its own.
            del logits

    if has_decode:
        decode_state = run_decode_indexer_local(
            attn_metadata_narrowed,
            kv_cache,
            q_quant,
            q_scale,
            weights,
            topk_tokens=topk_tokens,
            head_dim=head_dim,
            max_model_len=max_model_len,
            topk_indices_buffer=topk_indices_buffer,
            use_fp4_cache=use_fp4_cache,
            dcp_world_size=dcp_world_size,
            cp_kv_cache_interleave_size=cp_kv_cache_interleave_size,
            candidate_blocks=candidate_blocks,
            candidate_block_size=candidate_block_size,
            candidate_write=candidate_write,
            topk_backend=topk_backend,
            logits_dtype=logits_dtype,
            chunk_decode=chunk_decode,
            decode_budget=decode_budget,
        )
        finish_decode_indexer_local(
            decode_state,
            dcp_rank=dcp_rank,
            dcp_world_size=dcp_world_size,
            cp_kv_cache_interleave_size=cp_kv_cache_interleave_size,
            dcp_direct_topk_max_rows=dcp_direct_topk_max_rows,
            use_pcp=use_pcp,
        )

    return topk_indices_buffer


@dataclass(slots=True)
class DecodeIndexerMergeState:
    """Deferred DCP merge and row-unpack state from local decode scoring."""

    logits: torch.Tensor
    topk_indices: torch.Tensor
    topk_rows: torch.Tensor
    topk_indices_buffer: torch.Tensor
    candidate_blocks: torch.Tensor | None
    candidate_rows: torch.Tensor | None
    candidate_write: bool
    padded_rows: torch.Tensor | None
    num_decode_tokens: int
    topk_tokens: int
    max_model_len: int
    logits_dtype: torch.dtype
    ordered_dcp: bool


def run_decode_indexer_local(
    attn_metadata_narrowed: DeepseekV32IndexerMetadata,
    kv_cache: torch.Tensor,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor | None,
    weights: torch.Tensor,
    *,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    topk_indices_buffer: torch.Tensor,
    use_fp4_cache: bool = False,
    dcp_world_size: int = 1,
    cp_kv_cache_interleave_size: int = 1,
    candidate_blocks: torch.Tensor | None = None,
    candidate_block_size: int = 0,
    candidate_write: bool = False,
    topk_backend: str = "auto",
    logits_dtype: torch.dtype = torch.float32,
    chunk_decode: bool = False,
    decode_budget: int = 0,
) -> DecodeIndexerMergeState | None:
    """Run local decode indexer scoring + local top-k; defer DCP merge."""
    decode_metadata = attn_metadata_narrowed.decode
    assert decode_metadata is not None
    num_decode_tokens = attn_metadata_narrowed.num_decode_tokens
    kv_cache = kv_cache_as_quant_view(kv_cache, head_dim, use_fp4_cache)
    decode_lens = decode_metadata.decode_lens
    needs_padded_path = decode_metadata.requires_padding or (
        num_decode_tokens % decode_lens.shape[0] != 0
    )
    if num_decode_tokens == 0:
        padded_q_quant_decode_tokens = q_quant[:1].reshape(1, 1, *q_quant.shape[1:])
        padded_q_scale = (
            q_scale[:1].reshape(1, 1, *q_scale.shape[1:])
            if q_scale is not None
            else None
        )
    elif needs_padded_path:
        if q_scale is not None:
            padded_q_quant_decode_tokens = pack_seq_triton(
                q_quant[:num_decode_tokens], decode_lens, pad_value=0
            )
            padded_q_scale = pack_seq_triton(
                q_scale[:num_decode_tokens], decode_lens, pad_value=0
            )
        else:
            padded_q_quant_decode_tokens = pack_seq_triton(
                q_quant[:num_decode_tokens], decode_lens
            )
            padded_q_scale = None
    else:
        padded_q_quant_decode_tokens = q_quant[:num_decode_tokens].reshape(
            decode_lens.shape[0], -1, *q_quant.shape[1:]
        )
        if q_scale is not None:
            padded_q_scale = q_scale[:num_decode_tokens].reshape(
                decode_lens.shape[0], -1, *q_scale.shape[1:]
            )
        else:
            padded_q_scale = None
    batch_size = padded_q_quant_decode_tokens.shape[0]
    next_n = padded_q_quant_decode_tokens.shape[1]
    num_padded_tokens = batch_size * next_n
    if needs_padded_path and num_decode_tokens > 0:
        padded_weights = pack_seq_triton(
            weights[:num_decode_tokens], decode_lens, pad_value=0
        ).reshape(-1, *weights.shape[1:])
    else:
        padded_weights = weights[:num_padded_tokens]
    seq_lens = decode_metadata.seq_lens[:batch_size]
    padded_q_quant_cast = (
        padded_q_quant_decode_tokens.view(torch.int8)
        if use_fp4_cache
        else padded_q_quant_decode_tokens
    )
    if chunk_decode:
        assert decode_metadata.indices is not None
        assert decode_metadata.global_seq_lens is None
        assert not needs_padded_path
        ranges = _decode_chunk_ranges(
            num_padded_tokens,
            max_model_len,
            decode_budget,
            logits_dtype.itemsize,
        )
        if ranges:
            padded_q_scale, decode_weights = mqa_logits_mx_inputs(
                padded_q_quant_cast,
                padded_q_scale,
                padded_weights,
                logits_dtype,
            )
            for start, end in ranges:
                _varlen_decode_rows(
                    padded_q_quant_cast,
                    padded_q_scale,
                    decode_weights,
                    kv_cache,
                    decode_metadata,
                    max_model_len,
                    attn_metadata_narrowed.max_seq_len,
                    topk_backend,
                    topk_tokens,
                    topk_indices_buffer,
                    candidate_blocks,
                    candidate_block_size,
                    candidate_write,
                    logits_dtype,
                    start,
                    end,
                )
            return None
    decode_width = max_model_len
    if decode_metadata.global_seq_lens is not None:
        decode_width = dcp_decode_logits_width(
            max_model_len, dcp_world_size, cp_kv_cache_interleave_size
        )
    if current_platform.is_xpu():
        if padded_q_scale is not None:
            raise RuntimeError("XPU fp8_paged_mqa_logits does not support FP4 Q")
        seq_lens_xpu = seq_lens[:, -1].contiguous() if seq_lens.ndim == 2 else seq_lens
        logits = torch.ops.vllm.xpu_fp8_paged_mqa_logits(
            padded_q_quant_cast,
            kv_cache,
            padded_weights,
            seq_lens_xpu,
            decode_metadata.block_table,
            decode_metadata.schedule_metadata,
            decode_width,
        )
    else:
        padded_q_scale, decode_weights = mqa_logits_mx_inputs(
            padded_q_quant_cast,
            padded_q_scale,
            padded_weights,
            logits_dtype,
        )
        if (
            dcp_world_size == 1
            and decode_metadata.indices is None
            and seq_lens.shape[1] == next_n
            and not dbo_enabled()
            and _fused_sm120_indexer()
        ):
            topk_rows, candidate_rows, padded_rows = _decode_output_rows(
                topk_indices_buffer,
                candidate_blocks,
                candidate_write,
                needs_padded_path,
                decode_lens,
                next_n,
                num_decode_tokens,
                num_padded_tokens,
            )
            # A request's flattened verify rows score together, reading its
            # keys once; a candidate consumer's rows read blocks of their own.
            grouped = decode_metadata.flattened and (
                candidate_blocks is None or candidate_write
            )
            _fused_sm120_decode_topk(
                padded_q_quant_cast,
                padded_q_scale,
                decode_weights,
                kv_cache,
                attn_metadata_narrowed.block_table
                if grouped
                else decode_metadata.block_table[:batch_size],
                seq_lens,
                topk_rows,
                topk_tokens,
                candidate_rows,
                candidate_block_size,
                candidate_write,
                decode_metadata.query_start_loc if grouped else None,
                decode_metadata.write_max_decode_len,
            )
            _unpack_decode_rows(
                topk_indices_buffer,
                topk_rows,
                candidate_blocks,
                candidate_rows,
                candidate_write,
                padded_rows,
                topk_tokens,
                num_decode_tokens,
            )
            return None
        if (
            envs.VLLM_SPARSE_INDEXER_TP_SPLIT
            and get_tensor_model_parallel_world_size() > 1
            and dcp_world_size == 1
            and candidate_blocks is None
            and not needs_padded_path
            and decode_metadata.indices is None
        ):
            _decode_topk_tp_split(
                (padded_q_quant_cast, padded_q_scale),
                decode_weights,
                kv_cache,
                seq_lens,
                decode_metadata.block_table,
                topk_indices_buffer,
                topk_tokens,
                max_model_len,
                attn_metadata_narrowed.max_seq_len,
                logits_dtype,
                topk_backend,
            )
            return None
        if (
            candidate_blocks is not None
            and not candidate_write
            and padded_q_scale is None
            and dcp_world_size == 1
            and not needs_padded_path
            and current_platform.is_device_capability_family(120)
        ):
            num_rows = num_padded_tokens
            expansions = decode_metadata.candidate_expansions
            row_ends_key = ("row_ends", seq_lens.data_ptr(), next_n, num_rows)
            row_ends = expansions.get(row_ends_key)
            if row_ends is None:
                row_ends = get_indexer_topk(topk_backend)._row_ends(
                    seq_lens, next_n, num_rows
                )
                expansions[row_ends_key] = row_ends
            sparse_decode_topk(
                padded_q_quant_cast.view(num_rows, *padded_q_quant_cast.shape[2:]),
                decode_weights,
                kv_cache,
                decode_metadata.block_table[:batch_size],
                row_ends,
                candidate_blocks[:num_rows],
                candidate_block_size,
                topk_indices_buffer[:num_rows, :topk_tokens],
                expansions,
            )
            return None
        logits = fp8_fp4_paged_mqa_logits(
            (padded_q_quant_cast, padded_q_scale),
            kv_cache,
            decode_weights,
            seq_lens,
            decode_metadata.block_table,
            decode_metadata.schedule_metadata,
            max_model_len=decode_width,
            logits_dtype=logits_dtype,
            indices=decode_metadata.indices,
        )
        if dcp_world_size != 1 or not get_indexer_topk(topk_backend).takes_bf16_logits(
            logits, topk_tokens, logits.shape[0]
        ):
            logits = as_fp32_logits(logits, seq_lens.view(-1))
    num_rows = logits.shape[0]
    topk_rows, candidate_rows, padded_rows = _decode_output_rows(
        topk_indices_buffer,
        candidate_blocks,
        candidate_write,
        needs_padded_path,
        decode_lens,
        next_n,
        num_decode_tokens,
        num_padded_tokens,
    )
    if candidate_blocks is not None:
        assert candidate_rows is not None
        vis = seq_lens.reshape(-1)
        row_repeat = next_n if vis.numel() != num_rows else 1
        vis = vis[:num_rows]
        decode_candidates = candidate_rows[:num_rows]
        if candidate_write:
            _select_candidate_blocks(
                logits,
                None,
                vis,
                decode_candidates.shape[1],
                candidate_block_size,
                decode_candidates,
                row_repeat,
                score_dtype=(
                    torch.float32
                    if topk_backend in ("auto", "cooperative", "persistent")
                    else None
                ),
            )
        else:
            _apply_candidate_mask(
                logits,
                None,
                vis,
                decode_candidates,
                candidate_block_size,
                row_repeat,
            )
    topk_indices = topk_rows[:num_padded_tokens, :topk_tokens]

    selector = get_indexer_topk(topk_backend)
    ordered_dcp = (
        decode_metadata.global_seq_lens is not None
        and selector.uses_deterministic_topk(topk_tokens)
    )
    if ordered_dcp:
        row_ends = selector._row_ends(seq_lens, next_n, num_padded_tokens)
        selector.forward_prefill(logits, None, row_ends, topk_indices, topk_tokens)
    else:
        selector(
            logits,
            seq_lens,
            next_n,
            topk_indices,
            topk_tokens,
            attn_metadata_narrowed.max_seq_len,
        )

    if decode_metadata.global_seq_lens is not None:
        return DecodeIndexerMergeState(
            logits=logits,
            topk_indices=topk_indices,
            topk_rows=topk_rows,
            topk_indices_buffer=topk_indices_buffer,
            candidate_blocks=candidate_blocks,
            candidate_rows=candidate_rows,
            candidate_write=candidate_write,
            padded_rows=padded_rows,
            num_decode_tokens=num_decode_tokens,
            topk_tokens=topk_tokens,
            max_model_len=max_model_len,
            logits_dtype=logits_dtype,
            ordered_dcp=ordered_dcp,
        )

    _unpack_decode_rows(
        topk_indices_buffer,
        topk_rows,
        candidate_blocks,
        candidate_rows,
        candidate_write,
        padded_rows,
        topk_tokens,
        num_decode_tokens,
    )
    return None


def finish_decode_indexer_local(
    state: DecodeIndexerMergeState | None,
    *,
    dcp_rank: int,
    dcp_world_size: int,
    cp_kv_cache_interleave_size: int,
    dcp_direct_topk_max_rows: int = 0,
    use_pcp: bool = False,
) -> None:
    """Complete the deferred DCP top-k merge and padded-row unpack on main stream."""
    if state is None:
        return
    _merge_dcp_topk_global(
        state.logits,
        state.topk_indices,
        state.topk_tokens,
        dcp_rank,
        dcp_world_size,
        cp_kv_cache_interleave_size,
        logits_dtype=state.logits_dtype,
        num_positions=state.max_model_len,
        direct_max_rows=dcp_direct_topk_max_rows,
        ordered=state.ordered_dcp,
        owner_filtered=not use_pcp and not _is_hisparse_enabled(),
    )
    _unpack_decode_rows(
        state.topk_indices_buffer,
        state.topk_rows,
        state.candidate_blocks,
        state.candidate_rows,
        state.candidate_write,
        state.padded_rows,
        state.topk_tokens,
        state.num_decode_tokens,
    )


@cache
def _fused_sm120_indexer() -> bool:
    """Whether decode runs FlashInfer's fused SM120 indexer: an experimental
    backend whose kernel sources release wheels leave out."""
    if not current_platform.is_device_capability_family(120):
        return False
    try:
        from flashinfer.dsa_indexer import dsa_indexer_det_topk  # noqa: F401

        package = resources.files("flashinfer.experimental.sm120_dsa_indexer")
    except ImportError:
        return False
    sources = package / "csrc"
    return sources.is_dir() and any(sources.iterdir())


def _decode_output_rows(
    topk_indices_buffer: torch.Tensor,
    candidate_blocks: torch.Tensor | None,
    candidate_write: bool,
    needs_padded_path: bool,
    decode_lens: torch.Tensor,
    next_n: int,
    num_decode_tokens: int,
    num_padded_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """The top-k and candidate rows a decode batch's selection writes, and the
    row of each real token in them. A padded batch scores `[batch_size,
    next_n]` rows: its top-k and candidates go through rows of their own, and
    only the real tokens' rows land in the buffers, whose later rows hold this
    step's prefill (or the next microbatch's) results."""
    if not needs_padded_path:
        return topk_indices_buffer, candidate_blocks, None
    padded_rows = _padded_decode_rows(decode_lens, next_n, num_decode_tokens)
    topk_rows = topk_indices_buffer.new_empty(
        (num_padded_tokens, topk_indices_buffer.shape[1])
    )
    candidate_rows = None
    if candidate_blocks is not None:
        candidate_rows = candidate_blocks.new_zeros(
            (num_padded_tokens, candidate_blocks.shape[1])
        )
        if not candidate_write:
            candidate_rows[padded_rows] = candidate_blocks[:num_decode_tokens]
    return topk_rows, candidate_rows, padded_rows


def _unpack_decode_rows(
    topk_indices_buffer: torch.Tensor,
    topk_rows: torch.Tensor,
    candidate_blocks: torch.Tensor | None,
    candidate_rows: torch.Tensor | None,
    candidate_write: bool,
    padded_rows: torch.Tensor | None,
    topk_tokens: int,
    num_decode_tokens: int,
) -> None:
    """Copy a padded batch's real-token rows into the buffers."""
    if padded_rows is None:
        return
    topk_indices_buffer[:num_decode_tokens, :topk_tokens] = topk_rows[
        padded_rows, :topk_tokens
    ]
    if candidate_blocks is not None and candidate_write:
        assert candidate_rows is not None
        candidate_blocks[:num_decode_tokens] = candidate_rows[padded_rows]


def _fused_sm120_decode_topk(
    q: torch.Tensor,
    q_scale: torch.Tensor | None,
    weights: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    topk_rows: torch.Tensor,
    topk_tokens: int,
    candidate_rows: torch.Tensor | None,
    candidate_block_size: int,
    candidate_write: bool,
    query_start_loc: torch.Tensor | None = None,
    max_query_len: int = 1,
) -> None:
    """Score the `[batch_size, next_n]` decode rows and select their top-k, and
    a candidate source layer's top blocks, in FlashInfer's fused SM120 indexer.
    It reads the paged cache in place with DeepGEMM's paged MQA logits bit for
    bit, ranks as the logits path does (score, then the larger id), and never
    writes the `[rows, max_model_len]` logits. A candidate consumer row ranks
    only the keys of its listed blocks.

    With `query_start_loc`, the `[rows, 1]` rows are requests' flattened
    verify rows: request b holds rows `[query_start_loc[b],
    query_start_loc[b + 1])`, at most `max_query_len`, and `block_table` row
    b. Its rows stream its keys together, as `next_n` rows do."""
    from flashinfer.dsa_indexer import dsa_indexer_det_topk

    rows = q.shape[0] * q.shape[1]
    candidates = None if candidate_rows is None else candidate_rows[:rows]
    indices = topk_rows[:rows, :topk_tokens]
    out = indices if indices.is_contiguous() else torch.empty_like(indices)
    if query_start_loc is not None:
        q = q.flatten(0, 1)
        q_scale = None if q_scale is None else q_scale.flatten(0, 1)
        seq_lens = seq_lens.reshape(rows)
    dsa_indexer_det_topk(
        q,
        kv_cache,
        weights,
        query_start_loc,
        None,
        max_seqlen_q=max_query_len,
        top_k=topk_tokens,
        backend="sm120",
        q_scale=q_scale,
        block_table=block_table,
        context_lens=seq_lens,
        indices=out,
        return_scores=False,
        candidate_blocks=None if candidate_write else candidates,
        candidate_out=candidates if candidate_write else None,
        candidate_block_size=candidate_block_size if candidates is not None else 8,
    )
    if out is not indices:
        indices.copy_(out)


def _padded_decode_rows(
    decode_lens: torch.Tensor, next_n: int, num_tokens: int
) -> torch.Tensor:
    """The row of each decode token in the `[len(decode_lens), next_n]` layout
    of `pack_seq_triton`, which left-aligns each request's tokens."""
    device = decode_lens.device
    lens = decode_lens.long()
    requests = torch.repeat_interleave(
        torch.arange(lens.shape[0], device=device), lens, output_size=num_tokens
    )
    starts = torch.cumsum(lens, 0) - lens
    tokens = torch.arange(num_tokens, device=device)
    return requests * next_n + tokens - starts[requests]


def sparse_attn_indexer_fake(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor | None,
    k: torch.Tensor | None,
    weights: torch.Tensor,
    quant_block_size: int,
    scale_fmt: str | None,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor | None,
    skip_k_cache_insert: bool,
    use_pcp: bool,
    pcp_shard_decode_requests: bool,
    dense_mha_metadata_layer_name: LayerNameType,
    use_fp4_cache: bool = False,
    dcp_rank: int = 0,
    dcp_world_size: int = 1,
    cp_kv_cache_interleave_size: int = 1,
    skip_topk_buffer_clear: bool = False,
    candidate_blocks: torch.Tensor | None = None,
    candidate_block_size: int = 0,
    candidate_write: bool = False,
    topk_backend: str = "auto",
    logits_dtype: torch.dtype = torch.float32,
    dcp_direct_topk_max_rows: int = 0,
    cp_group_name: str | None = None,
) -> torch.Tensor:
    return topk_indices_buffer


direct_register_custom_op(
    op_name="sparse_attn_indexer",
    op_func=sparse_attn_indexer,
    mutates_args=["topk_indices_buffer", "candidate_blocks"],
    fake_impl=sparse_attn_indexer_fake,
    dispatch_key=current_platform.dispatch_key,
)


@CustomOp.register("sparse_attn_indexer")
class SparseAttnIndexer(CustomOp):
    """Sparse Attention Indexer Custom Op Layer. This layer is extracted as a
    separate custom op since it involves heavy custom kernels like `mqa_logits`,
    `paged_mqa_logits` and `top_k_per_row`, etc. Those kernels maybe requires
    specific memory layout or implementation for different hardware backends to
    achieve optimal performance.

    For now, the default native path will use CUDA backend path. Other platform
    may requires add the corresponding Custom Op name `sparse_attn_indexer` to
    `custom_ops` in `CompilationConfig` to enable the platform specific path.
    """

    def __init__(
        self,
        k_cache,
        quant_block_size: int,
        scale_fmt: str,
        topk_tokens: int,
        head_dim: int,
        max_model_len: int,
        max_total_seq_len: int,
        topk_indices_buffer: torch.Tensor,
        skip_k_cache_insert: bool = False,
        use_fp4_cache: bool = False,
        compress_ratio: int = 1,
        candidate_blocks: torch.Tensor | None = None,
        candidate_block_size: int = 0,
        candidate_write: bool = False,
        cache_layout: str | None = None,
        skip_topk_buffer_clear: bool = False,
    ):
        super().__init__()
        self.k_cache = k_cache
        self.quant_block_size = quant_block_size
        self.scale_fmt = scale_fmt
        self.topk_tokens = topk_tokens
        self.head_dim = head_dim
        self.max_model_len = max_model_len
        self.max_total_seq_len = max_total_seq_len
        self.topk_indices_buffer = topk_indices_buffer
        self.skip_k_cache_insert = skip_k_cache_insert
        # Set when the caller already filled topk_indices_buffer[:num_tokens]
        # with -1 earlier in the forward.
        self.skip_topk_buffer_clear = skip_topk_buffer_clear
        self.use_fp4_cache = use_fp4_cache
        self.compress_ratio = compress_ratio
        # Physical layout override for the insert/gather kernels ("NORMAL" =
        # block-flat), for caches whose layout cannot be inferred from the
        # tensor alone, e.g. a strided section view of a larger allocation.
        # None keeps the wrappers' block-size-based auto-selection.
        self.cache_layout = cache_layout
        # v4.1 two-level selection: the candidate source indexer writes the
        # top candidate blocks here; later indexers mask their scores with it.
        self.candidate_blocks = candidate_blocks
        self.candidate_block_size = candidate_block_size
        self.candidate_write = candidate_write
        self.dense_mha_metadata_layer_name = ""
        # DCP scalars are constant for the run; resolve them here (config is set
        # during model construction) and pass them into the custom op, rather
        # than threading them through per-step metadata.
        vllm_config = get_current_vllm_config()
        parallel_config = vllm_config.parallel_config
        self.topk_backend = vllm_config.kernel_config.sparse_indexer_topk_backend
        get_indexer_topk(self.topk_backend)
        self.logits_dtype = STR_DTYPE_TO_TORCH_DTYPE[
            vllm_config.attention_config.resolve_indexer_logits_dtype("float32")
        ]
        self._parallel_config = parallel_config
        self.dcp_world_size = parallel_config.decode_context_parallel_size
        self.dcp_rank = get_dcp_group().rank_in_group if self.dcp_world_size > 1 else 0
        if (
            envs.VLLM_SPARSE_INDEXER_TP_SPLIT
            and parallel_config.tensor_parallel_size > 1
            and self.dcp_world_size == 1
        ):
            # The TP-split decode all-gathers each rank's int32 top-k rows;
            # declare them so the PCIe IPC all-gather tunes their width.
            self.tp_all_gather_width = topk_tokens
            self.tp_all_gather_dtype = torch.int32
        self.use_pcp = parallel_config.prefill_context_parallel_size > 1
        self.pcp_shard_decode_requests = parallel_config.pcp_shard_decode_requests
        self.cp_group_name: str | None = None
        self.dcp_direct_topk_max_rows = 0
        if (
            self.dcp_world_size > 1
            and not self.use_pcp
            and parallel_config.dcp_comm_backend == "a2a"
            and not parallel_config.use_ubatching
            and current_platform.is_cuda()
            and has_cutedsl()
        ):
            from vllm.v1.attention.ops.dcp import get_dcp_workspace_max_num_tokens

            # Rendezvous now, while every rank is constructing the model.
            max_rows = get_dcp_workspace_max_num_tokens(vllm_config)
            workspace = _get_direct_dcp_topk_workspace(
                topk_indices_buffer.device, max_rows, topk_tokens
            )
            if workspace is not None:
                self.dcp_direct_topk_max_rows = max_rows
        compact_spec = None
        if self.dcp_world_size > 1 and self.dcp_direct_topk_max_rows == 0:
            # Declare the DCP merge all-gather row widths: compact 4B
            # candidates viewed as BF16 when eligible (else 8B fp32 pairs) and
            # int32 winning-id shards for owner-sharded PCIe IPC decode merge,
            # plus sharded-prefill bf16/int32 winning-id shards.
            compact_spec = (
                dcp_topk_compact_wire_spec(
                    self.max_model_len,
                    self.dcp_world_size,
                    VllmConfig.estimated_cp_kv_cache_interleave_size(vllm_config),
                    self.logits_dtype,
                )
                if current_platform.is_cuda() and has_cutedsl()
                else None
            )
            candidate_width = (
                (topk_tokens * 2, torch.bfloat16)
                if compact_spec is not None
                else (topk_tokens * 2, torch.float32)
            )
            self.dcp_all_gather_widths: tuple[tuple[int, torch.dtype], ...] = (
                candidate_width,
                (topk_tokens, torch.int32),
            )
            _, _, kv_row_bytes = indexer_kv_row_layout(
                head_dim, quant_block_size, use_fp4_cache
            )
            self.dcp_prefill_all_gather_widths: tuple[tuple[int, torch.dtype], ...] = (
                (topk_tokens, torch.bfloat16),
                (dcp_topk_u20_packed_cols(topk_tokens), torch.int32),
                (topk_tokens, torch.int32),
                (DCP_INDEXER_GATHER_ROW_GROUP * kv_row_bytes, torch.uint8),
            )
        if (
            self.dcp_world_size > 1
            and not self.use_pcp
            and current_platform.is_cuda()
            and topk_indices_buffer.device.type == "cuda"
            and getattr(vllm_config, "model_config", None) is not None
        ):
            _, _, kv_row_bytes = indexer_kv_row_layout(
                head_dim, quant_block_size, use_fp4_cache
            )
            get_indexer_dcp_gather_workspace(
                get_dcp_group(),
                dcp_indexer_gather_shard_rows(vllm_config, self.compress_ratio),
                kv_row_bytes,
                2 if parallel_config.use_ubatching else 1,
                topk_indices_buffer.device,
            )
            cfg = vllm_config.model_config.hf_text_config
            if can_use_sm120_dcp_kv_gather(
                self.topk_backend,
                num_heads=getattr(cfg, "index_n_heads", 0),
                head_dim=head_dim,
                topk=topk_tokens,
                use_mx_scales=(not use_fp4_cache and mqa_logits_use_mx_scales()),
                use_fp4_cache=use_fp4_cache,
            ):
                try:
                    from flashinfer.experimental.sm120_dsa_indexer._api import _module

                    _module()
                except Exception:
                    logger.debug(
                        "Skipping eager SM120 DSA indexer module load.", exc_info=True
                    )
        if not self.use_pcp and self.dcp_direct_topk_max_rows == 0:
            _maybe_init_dcp_pairwise_exchanges(
                vllm_config, topk_indices_buffer.device, self.dcp_world_size
            )
            _maybe_init_dcp_pcie_sharded_workspace(
                vllm_config,
                topk_indices_buffer.device,
                self.dcp_world_size,
                topk_tokens,
                compact_spec is not None,
            )
        if current_platform.is_cuda() and not has_deep_gemm():
            raise RuntimeError(
                "Sparse Attention Indexer CUDA op requires DeepGEMM support in "
                "the current vLLM environment."
            )

        if vllm_config.kernel_config.enable_jit_warmup:
            from vllm.v1.attention.ops.common import (
                _PACK_SEQ_TRITON_KERNEL,
                _UNPACK_SEQ_TRITON_KERNEL,
            )

            pack_dtype = torch.uint8 if use_fp4_cache else current_platform.fp8_dtype()
            _PACK_SEQ_TRITON_KERNEL.register_warmup(
                dtype=pack_dtype,
                pad_value=0 if use_fp4_cache else -float("inf"),
            )
            _UNPACK_SEQ_TRITON_KERNEL.register_warmup()

            if self.dcp_world_size > 1 and current_platform.is_cuda():
                register_dcp_topk_wire_warmup()
                register_dcp_indexer_kv_gather_warmup()

            if self.dcp_world_size > 1 and current_platform.is_cuda() and has_cutedsl():
                from vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl import (  # noqa: E501
                    _PACK_DCP_TOPK_CANDIDATES_COMPACT_KERNEL,
                    _PACK_DCP_TOPK_CANDIDATES_KERNEL,
                    _STABLE_TOPK_FROM_GATHERED_CANDIDATES_KERNEL,
                    _STABLE_TOPK_FROM_PAIR_CANDIDATES_KERNEL,
                )
                from vllm.model_executor.kernels.attention.dsa.dcp_topk_pcie_barrier import (  # noqa: E501
                    _PCIE_PUBLISH_AND_WAIT_KERNEL,
                )
                from vllm.model_executor.kernels.attention.dsa.dcp_topk_pcie_kernels import (  # noqa: E501
                    _PACK_SCATTER_DCP_TOPK_KERNEL,
                )
                from vllm.model_executor.kernels.attention.dsa.dcp_topk_pcie_owner_scatter import (  # noqa: E501
                    _SCATTER_OWNER_FILTERED_DCP_TOPK_KERNEL,
                    _UNPACK_OWNER_FILTERED_DCP_TOPK_KERNEL,
                )
                from vllm.model_executor.kernels.attention.dsa.dcp_topk_pingpong_cutedsl import (  # noqa: E501
                    _STABLE_TOPK_FROM_PINGPONG_RANK_MAJOR_KERNEL,
                )

                _PACK_DCP_TOPK_CANDIDATES_KERNEL.register_warmup()
                _PACK_DCP_TOPK_CANDIDATES_COMPACT_KERNEL.register_warmup()
                _STABLE_TOPK_FROM_GATHERED_CANDIDATES_KERNEL.register_warmup()
                _STABLE_TOPK_FROM_PAIR_CANDIDATES_KERNEL.register_warmup()
                _PACK_SCATTER_DCP_TOPK_KERNEL.register_warmup()
                _SCATTER_OWNER_FILTERED_DCP_TOPK_KERNEL.register_warmup()
                _UNPACK_OWNER_FILTERED_DCP_TOPK_KERNEL.register_warmup()
                _PCIE_PUBLISH_AND_WAIT_KERNEL.register_warmup()
                _STABLE_TOPK_FROM_PINGPONG_RANK_MAJOR_KERNEL.register_warmup()

    def forward_native(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor | None,
        weights: torch.Tensor,
    ):
        if current_platform.is_cuda() or current_platform.is_xpu():
            return self.forward_cuda(hidden_states, q_quant, k, weights)
        elif current_platform.is_rocm():
            if self.use_pcp and self.dcp_world_size > 1:
                raise NotImplementedError(
                    "The ROCm sparse-indexer path does not support PCP+DCP."
                )
            return self.forward_hip(hidden_states, q_quant, k, weights)
        elif current_platform.is_cpu():
            return self.forward_cpu(hidden_states, q_quant, k, weights)
        else:
            raise NotImplementedError(
                "SparseAttnIndexer native forward is only implemented for "
                "CUDA, ROCm, XPU and CPU platforms."
            )

    def set_token_parallel_group(self, group: GroupCoordinator | None) -> None:
        """Index this rank's token shard against keys gathered over `group`, or
        every row with None (token parallelism rules out prefill context
        parallelism)."""
        self.use_pcp = group is not None
        self.pcp_shard_decode_requests = (
            True
            if group is not None
            else self._parallel_config.pcp_shard_decode_requests
        )
        self.cp_group_name = None if group is None else group.unique_name

    def forward_cuda(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor | None,
        weights: torch.Tensor,
    ):
        # FP8 path: single tensor (per-token scale is folded into `weights`).
        # FP4 path: (values, scales) tuple with scales required by the kernel.
        if isinstance(q_quant, tuple):
            q_values, q_scale = q_quant
        else:
            q_values, q_scale = q_quant, None
        with dbo_handoff_slot(self.dcp_world_size > 1):
            return torch.ops.vllm.sparse_attn_indexer(
                hidden_states,
                _encode_layer_name(self.k_cache.prefix),
                self.k_cache.kv_cache,
                q_values,
                q_scale,
                k,
                weights,
                self.quant_block_size,
                self.scale_fmt,
                self.topk_tokens,
                self.head_dim,
                self.max_model_len,
                self.max_total_seq_len,
                dbo_token_rows(self.topk_indices_buffer),
                self.skip_k_cache_insert,
                self.use_pcp,
                self.pcp_shard_decode_requests,
                _encode_layer_name(self.dense_mha_metadata_layer_name),
                self.use_fp4_cache,
                self.dcp_rank,
                self.dcp_world_size,
                self._parallel_config.cp_kv_cache_interleave_size,
                self.skip_topk_buffer_clear,
                candidate_blocks=(
                    None
                    if self.candidate_blocks is None
                    else dbo_token_rows(self.candidate_blocks)
                ),
                candidate_block_size=self.candidate_block_size,
                candidate_write=self.candidate_write,
                topk_backend=self.topk_backend,
                logits_dtype=self.logits_dtype,
                dcp_direct_topk_max_rows=self.dcp_direct_topk_max_rows,
                cp_group_name=self.cp_group_name,
            )

    def forward_xpu(
        self,
        hidden_states: torch.Tensor,
        q_fp8: torch.Tensor,
        k: torch.Tensor | None,
        weights: torch.Tensor,
    ):
        return self.forward_cuda(hidden_states, q_fp8, k, weights)

    def forward_hip(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor | None,
        weights: torch.Tensor,
    ):
        assert not self.use_fp4_cache, "AMD platform doesn't support fp4 cache yet"
        assert isinstance(q_quant, torch.Tensor), (
            "AMD sparse_attn_indexer expects a single FP8 q_quant tensor"
        )
        from vllm.platforms.rocm import on_gfx950

        if (
            rocm_aiter_ops.is_enabled()
            or rocm_aiter_ops.is_rdna_aiter_enabled()
            # The so-called AITER sparse indexer op has a native gfx950 path:
            # its cache insert, MQA logits, and top-k fallbacks are implemented
            # by local Triton/C++ kernels and do not require the aiter package.
            or on_gfx950()
        ):
            return torch.ops.vllm.rocm_aiter_sparse_attn_indexer(
                hidden_states,
                _encode_layer_name(self.k_cache.prefix),
                self.k_cache.kv_cache,
                q_quant,
                k,
                weights,
                self.quant_block_size,
                self.scale_fmt,
                self.topk_tokens,
                self.head_dim,
                self.max_model_len,
                self.max_total_seq_len,
                dbo_token_rows(self.topk_indices_buffer),
                skip_k_cache_insert=self.skip_k_cache_insert,
                compress_ratio=self.compress_ratio,
                candidate_blocks=(
                    None
                    if self.candidate_blocks is None
                    else dbo_token_rows(self.candidate_blocks)
                ),
                candidate_block_size=self.candidate_block_size,
                candidate_write=self.candidate_write,
                use_pcp=self.use_pcp,
                pcp_shard_decode_requests=self.pcp_shard_decode_requests,
                cache_layout=self.cache_layout,
                dcp_rank=self.dcp_rank,
                dcp_world_size=self.dcp_world_size,
                cp_interleave=self._parallel_config.cp_kv_cache_interleave_size,
            )
        raise RuntimeError(
            "Sparse attention indexer ROCm path requires AITER or a supported "
            "native architecture (gfx950)."
        )

    def forward_cpu(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor | None,
        weights: torch.Tensor,
    ):
        """CPU sparse attention indexer: cache write stays eager Python glue
        (own K-cache layout, not shared with the main attention cache
        write). PREFILL and DECODE both call the ported
        `fp8_paged_mqa_logits_cpu`/`topk_transform_512_cpu` kernels,
        which read the paged K-cache directly via `page_table` -- no
        eager gather step, no per-request Python loop.

        `prefill_metadata.chunks` always has exactly one entry here:
        `DeepseekV4CPUIndexerMetadataBuilder` overrides the base chunk
        split to always return the whole step's prefill batch as one
        chunk, since the base chunking only bounds CUDA/XPU's dense M*N
        logits tensor and flat K-gather workspace, neither of which this
        paged kernel allocates.
        """
        assert not self.use_fp4_cache, (
            "CPU sparse indexer doesn't support fp4 cache yet"
        )
        assert isinstance(q_quant, torch.Tensor), (
            "CPU sparse_attn_indexer expects a single FP8 q_quant tensor"
        )
        assert self.dcp_world_size <= 1 and not self.use_pcp, (
            "CPU sparse indexer doesn't support decode/prefill context parallelism yet."
        )

        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        attn_metadata_narrowed: DeepseekV32IndexerMetadata | None = None
        if isinstance(attn_metadata, dict):
            metadata = attn_metadata[self.k_cache.prefix]
            assert isinstance(metadata, DeepseekV32IndexerMetadata)
            attn_metadata_narrowed = metadata
        if attn_metadata_narrowed is None:
            # Profiling/dummy run: no real metadata to act on.
            return self.topk_indices_buffer

        kv_cache = self.k_cache.kv_cache
        topk_tokens = self.topk_tokens
        topk_indices_buffer = dbo_token_rows(self.topk_indices_buffer)
        slot_mapping = attn_metadata_narrowed.slot_mapping
        has_decode = attn_metadata_narrowed.num_decodes > 0
        has_prefill = attn_metadata_narrowed.num_prefills > 0
        num_decode_tokens = attn_metadata_narrowed.num_decode_tokens

        num_tokens = slot_mapping.shape[0]
        if k is not None:
            k = k[:num_tokens]

        if not self.skip_k_cache_insert:
            # Only reachable via DeepseekV32Attention with
            # prefill_context_parallel_size > 1 on CPU -- set_k_cpu/set_s_cpu
            # (the kernels this used to call) have been removed as unused/
            # untested (csrc/cpu/sgl-kernels/store_cache.cpp).
            raise NotImplementedError(
                "SparseAttnIndexer.forward_cpu: skip_k_cache_insert=False "
                "(prefill context parallel on CPU) is not supported."
            )

        topk_indices_buffer[: hidden_states.shape[0]] = -1

        if has_prefill:
            assert topk_tokens == 512, (
                "topk_transform_512_cpu only supports index_topk == 512."
            )
            prefill_metadata = attn_metadata_narrowed.prefill
            assert prefill_metadata is not None
            assert len(prefill_metadata.chunks) == 1, (
                "forward_cpu expects the prefill metadata builder to always "
                "produce a single chunk -- see "
                "DeepseekV4CPUIndexerMetadataBuilder._split_indexer_prefill_chunks."
            )
            chunk = prefill_metadata.chunks[0]
            # kv_cache is a per-layer view into vLLM's shared multi-layer
            # cache allocation, so its block stride generally exceeds
            # block_size * page_width; fp8_paged_mqa_logits_cpu reads
            # kv_view.stride(0) explicitly, so no copy is needed here.
            kv_view = kv_cache.view(kv_cache.shape[0], -1)
            block_size = kv_cache.shape[1]
            q_slice = q_quant[chunk.token_start : chunk.token_end]
            topk_indices = topk_indices_buffer[
                chunk.token_start : chunk.token_end, :topk_tokens
            ]
            if chunk.local_total_seq_lens == 0:
                topk_indices.fill_(-1)
            else:
                assert chunk.local_cu_seq_lens is not None
                # Each token's own (per-request, DCP-local) causal length.
                local_seq_lens = chunk.cu_seqlen_ke - chunk.cu_seqlen_ks
                # Recover each token's owning request from its row-start
                # tag. Ties (from zero-length requests) are harmless: those
                # tokens have local length 0 and never dereference
                # page_table.
                req_idx = (
                    torch.searchsorted(
                        chunk.local_cu_seq_lens, chunk.cu_seqlen_ks, right=True
                    )
                    - 1
                )
                page_table = chunk.block_table[req_idx]
                # The true max over this chunk's own rows, NOT
                # chunk.max_local_total_seq_lens (that field sums every
                # request's length in the chunk, bounding the old
                # flat-gather buffer this paged path no longer allocates).
                max_seq_len = int(local_seq_lens.max().item())

                logits = cpu_ops.fp8_paged_mqa_logits_cpu(
                    q_slice,
                    kv_view,
                    weights[chunk.token_start : chunk.token_end],
                    local_seq_lens,
                    page_table,
                    block_size,
                    max_seq_len,
                )
                out_page_scratch = torch.empty(
                    (q_slice.shape[0], topk_tokens),
                    dtype=torch.int32,
                    device=kv_cache.device,
                )
                cpu_ops.topk_transform_512_cpu(
                    logits,
                    local_seq_lens,
                    page_table,
                    out_page_scratch,
                    block_size,
                    topk_indices,
                )

        if has_decode:
            decode_metadata = attn_metadata_narrowed.decode
            assert decode_metadata is not None
            assert not decode_metadata.requires_padding, (
                "CPU sparse indexer decode path does not support speculative "
                "decoding (native MTP) yet."
            )
            batch_size = decode_metadata.decode_lens.shape[0]
            if batch_size > 0:
                # No native MTP on CPU (asserted above) => exactly one
                # query token per decode request, so the flat slice below
                # is already the batch-major layout
                # fp8_paged_mqa_logits_cpu wants.
                assert num_decode_tokens == batch_size, (
                    "CPU sparse indexer decode path expects exactly one query "
                    "token per decode request."
                )
                assert topk_tokens == 512, (
                    "topk_transform_512_cpu only supports index_topk == 512."
                )
                seq_lens = decode_metadata.seq_lens
                seq_lens = (
                    seq_lens[:, -1].contiguous() if seq_lens.ndim == 2 else seq_lens
                )
                block_table = decode_metadata.block_table[:batch_size]
                block_size = kv_cache.shape[1]
                kv_view = kv_cache.view(kv_cache.shape[0], -1)

                logits = cpu_ops.fp8_paged_mqa_logits_cpu(
                    q_quant[:num_decode_tokens],
                    kv_view,
                    weights[:num_decode_tokens],
                    seq_lens,
                    block_table,
                    block_size,
                    attn_metadata_narrowed.max_seq_len,
                )

                # out_page_indices is a required kernel output but unused:
                # the indexer's topk output must stay local/compressed-
                # context positions (resolved later by
                # DeepseekV4CPUAttention.forward_mqa via
                # map_local_to_global_slots_cpu).
                out_page_scratch = torch.empty(
                    (batch_size, topk_tokens),
                    dtype=torch.int32,
                    device=kv_cache.device,
                )
                cpu_ops.topk_transform_512_cpu(
                    logits,
                    seq_lens,
                    block_table,
                    out_page_scratch,
                    block_size,
                    topk_indices_buffer[:num_decode_tokens, :topk_tokens],
                )

        return topk_indices_buffer


def init_indexer_wk_weights_proj(
    indexer: nn.Module,
    hidden_size: int,
    quant_config: QuantizationConfig | None,
    prefix: str,
    *,
    fused_linear_cls: type[MergedColumnParallelLinear] = MergedColumnParallelLinear,
) -> None:
    """Build the indexer's checkpoint layers `wk` (BF16, or FP8 as the
    checkpoint stores it and run in BF16: `bf16_linear`) and
    `weights_proj` (BF16), and `wk_weights_proj`, the BF16 linear that runs
    both as one GEMM. Its weight is not a parameter: it holds `wk` and
    `weights_proj`'s rows and is refilled after every load and every in-place
    reload of the runtime weights (`fuse_indexer_wk_weights_proj` from the
    indexer's post-load hook)."""
    # wk stays exact (e.g. under online quantization): the fused GEMM is BF16
    indexer.wk = bf16_linear(
        partial(
            ReplicatedLinear,
            hidden_size,
            indexer.head_dim,
            bias=False,
            prefix=f"{prefix}.wk",
        ),
        quant_config,
    )
    indexer.refresh_derived_weights = indexer.process_weights_after_loading
    indexer.weights_proj = ReplicatedLinear(
        hidden_size, indexer.n_head, bias=False, prefix=f"{prefix}.weights_proj"
    )
    fused = fused_linear_cls(
        hidden_size,
        [indexer.head_dim, indexer.n_head],
        bias=False,
        disable_tp=True,
        prefix=f"{prefix}.wk_weights_proj",
    )
    weight = fused.weight.data
    del fused.weight
    fused.weight = weight  # a plain attribute: loaders and reloads skip it
    indexer.wk_weights_proj = fused
    # wk and weights_proj own no storage: their weights are views of the fused
    # one. weights_proj's is its rows after wk's. wk's starts at offset 0 in
    # the dtype it loads: FP8 bytes occupy the first half of wk's rows until
    # post-load processing dequantizes them (through a temporary) into those
    # rows; a direct reload views them back to FP8 at the same address.
    indexer.weights_proj.weight.data = weight[indexer.head_dim :]
    wk_weight = indexer.wk.weight
    indexer.wk.weight.data = storage_view(
        weight.untyped_storage(),
        0,
        wk_weight.shape,
        wk_weight.stride(),
        wk_weight.dtype,
    )


def fuse_indexer_wk_weights_proj(indexer: nn.Module) -> None:
    """Fill the fused BF16 `wk_weights_proj` weight in place (captured CUDA
    graphs keep its address) from `wk` and `weights_proj`, copying only a
    part that is not already a view of its rows (e.g. dots3's own
    `weights_proj`)."""
    proj = indexer.wk_weights_proj
    if proj.weight.is_meta:  # weight cache IPC load: only parameters arrive
        proj.weight = torch.empty_like(proj.weight, device=indexer.wk.weight.device)
    row = 0
    for layer in (indexer.wk, indexer.weights_proj):
        part = get_and_maybe_dequant_weights(layer, out_dtype=proj.weight.dtype)
        rows = proj.weight[row : row + part.shape[0]]
        row += part.shape[0]
        if part.data_ptr() != rows.data_ptr() or part.stride() != rows.stride():
            rows.copy_(part)
