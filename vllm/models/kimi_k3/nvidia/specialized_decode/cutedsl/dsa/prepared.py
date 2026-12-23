# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepared DSA core (Kimi K3.1 sparse MLA layers): the orchestration of one layer's
stages over the packed MLA cache and the indexer cache (64-entry pages):

  query stage      MlaQuery (dsa) -> wq_b -> DsaIndex (query_stage.py)
  indexer stage    TP on FlashInfer: the fused decode indexer (indexer.py: scores,
                   exact top-k and the physical rows in two PDL-chained kernels);
                   DCP with the #63 merge: its scorer and local top-N select
                   feed the merge (indexer_stage.py); else the stock decode
                   scoring and top-k (indexer_stage.py)
  sparse core      FlashInfer sparse MLA on a per-tensor FP8 cache (attn_fi.py:
                   trtllm-gen or prims_ts per batch, called directly into the value
                   stage's rows), else FlashMLA sparse on fp8_ds_mla (attn_ds.py)
  MlaValue         W_UV and the sigmoid gate of the BF16 latent

Query overlap (overlap.py, per batch of rows): the indexer path needs only q_c, so
QueryNorm writes it (or IndexFront fuses it with wq_b and DsaIndex, front.py) on the
main stream while MlaQuery (and, under DCP, the q mailbox poll) runs on a side
stream that the main stream joins before the sparse core; or (TP, "late") MlaQuery
runs on the main stream right after the fused indexer's select, beside it.

Under DCP (= TP, dcp_stage.py) each rank's cache holds 1 / DCP of every context: the
query and DsaIndex insert only the owned slots, the query publishes its heads into
every rank's q mailbox, the indexer merges the ranks' local top-k into global token
ids, which are filtered to this rank's slots (on FlashInfer with the #63 merge: into
this rank's slots directly) for the sparse decode of every rank's gathered heads, and
DcpValue merges this rank's heads by LSE.

The packed projection row is [q_a 1536 | kv_a 576 | gate H*128 | wk 128 | wv 32]."""

import math
from functools import cache
from typing import Any

import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream

import vllm.envs as envs
from vllm.logger import init_logger

from ..common.host import cache_layout, fake, layout, stream, to_cute
from ..mla.dcp import PROJECTED
from ..mla.prepared import pad_requests
from ..mla.query_wide import fi_heads
from ..mla.value import MlaGate, MlaValue, value_bmm
from .attn_ds import (
    TOPK,
    flashmla_core,
    flashmla_core_physical,
    flashmla_dcp_core,
    flat_fp8_ds_mla_rows,
    resolve_fp8_kv_pages,
)
from .attn_ds_96h import DS_HEADS as DS96_HEADS
from .attn_ds_96h import compile_ds_mla_96h, run_ds_mla_96h
from .attn_fi import FlashInferCore, dsa_on_flashinfer, fi_kernels, kernel_for
from .attn_sparse import compile_sparse, run_sparse, sparse_for
from .dcp_stage import (
    compile_dcp_value,
    local_slots,
    projected_rows,
    publish_args,
    run_value,
)
from .indexer import PAGE as INDEX_PAGE
from .indexer import FusedIndexer
from .indexer import reserve as reserve_fused_indexer
from .indexer import static_unsupported as fused_indexer_static_unsupported
from .indexer import supports as fused_indexer_unsupported
from .indexer_stage import IndexerStage
from .overlap import (
    FRONT,
    LATE,
    MODES,
    NORM,
    QUERY_OVERLAP_UNFUSED,
    dsa_dcp_chain_fusion_enabled,
    overlap_for,
    query_after_front,
    side_stream,
)
from .query_stage import (
    QUERY_HEADS,
    QueryStage,
    compile_front,
    compile_index,
    compile_norm,
    compile_query,
    compile_wait,
    gate_columns,
    runs_split,
)
from .topk_exchange import reserve as reserve_exchange

__all__ = [
    "QUERY_HEADS",
    "PreparedDsa",
    "compile_core",
    "dsa_on_flashinfer",
    "gate_columns",
]


logger = init_logger(__name__)

# Sparse MLA kernels that read their inputs (prims_ts: query and rows;
# trtllm-gen: counts; flashmla: physical indices) without a PDL wait: the
# kernel before them (e.g. IndexerSelect) must complete first (release=False).
HELD_KERNELS = ("prims_ts", "trtllm", "flashmla")
# On FlashInfer with a per-tensor FP8 query the fused decode indexer always runs
# (where fused_indexer_unsupported allows): at TP instead of the stock op and the
# conversion; under DCP feeding the #63 merge its scores, plus (up to one row per
# SM, FusedIndexer.packs) its local top-N select as B' rows. The exact merge
# re-reads a saturated rank's logits (more than N of a row's global top-k), so it
# always gets the DeepGEMM-layout logits, unmodified until it returns; the B' rows
# meet its producer contract (bit-exact #63's pack of the exact local top-N, ties
# to the lowest key: test_fused_indexer_dcp).
# serial query overlap: the fused index front from MlaQuery's q_c rows
# (IndexFrontMma, normalized) instead of the split-K wq_b and DsaIndex, up to this
# many rows (0: never). Under fork it measured no gain (QueryNorm stays a launch);
# under DCP8 wait it lost 1-8 us (it would wait on MlaQuery's q mailbox poll).
FUSED_INDEX = 64
# TP on the MXFP4 indexer cache: the fused indexer serves layers whose verify steps
# take at most this many tokens per request. At q = 8 its scorer holds one TMEM
# accumulator (MMA and epilogue serialize) and DeepGEMM's MXFP4 logits with the
# stock top-k win at every batch (GB300, q8, us per layer fused / stock: 32K R1 /
# R4 / R16 / R64 23.5 / 20.1, 33.9 / 28.1, 77.1 / 60.2, 304 / 240; 128K R1 / R4 /
# R16 / R64 38.0 / 28.6, 82.9 / 57.5, 271 / 202, 1079 / 941), while at q = 7 the
# fused one wins everywhere (32K R4 / R16 / R64 22.5 / 27.1, 33.0 / 56.0, 102 /
# 180; 128K 37.7 / 55.5, 80.0 / 180, 284 / 582). Under DCP the fused scorer and
# local select stay at q = 8 (R4 / R16 within 5%, 32K R64 23.9 / 34.2).
# The q = 8 scorer with the split epilogue (score_epilogue: one accumulator, two
# epilogue warpgroups) lets the fused indexer serve q = 8 at TP too.
FUSED_TP_MAX_Q = 8


@cache
def compile_core(
    batch,
    heads,
    pitch,
    specs,
    device,
    q=1,
    dcp=0,
    q_heads=0,
    sms=148,
    fp8=False,
    lse_base_e=True,
    nvfp4=False,
    overlap="serial",
    partials="bf16",
    cap=64,
    release=True,
    pushed=False,
    query_pdl=True,
    split=None,
):
    """CuTe kernels (query, index, value) of one batch of rows (`q` per request).
    `specs`: the layouts of the weights, the MLA cache and the indexer cache.
    Under DCP (`dcp`: its size, `q_heads`: the gathered query's padded heads,
    `cap`: the DcpBox rows) the query also publishes into the q mailbox and the
    value is DcpValue. `fp8`: a per-tensor FP8 query [B, H, 576] and cache, and
    the value reads FlashInfer's [B, H, 512] latent (under DCP: an FP8 q mailbox,
    and an LSE in base e if
    `lse_base_e`, else base 2). `nvfp4`: that FP8 query over an nvfp4_ds_mla
    cache (FlashInfer prims_ts). `overlap`: the query overlap mode (overlap.py).
    `partials`: the DcpBox's partial rows. `release`: the query launches the
    next kernel early (PDL). `pushed`: DcpValue only merges (the sparse decode
    pushes the rows, attn_sparse). `query_pdl`: the query launches with PDL."""
    qnorm, kvnorm, qb, uk, uv, kv, index_kv = (
        fake(shape, stride, dtype, 4 if dtype == torch.float32 else 16)
        for shape, stride, dtype in specs
    )
    query_heads = fi_heads(heads) if fp8 else QUERY_HEADS
    with torch.accelerator.device_index(device):
        fakes = qnorm, kvnorm, qb, uk, kv
        query_kernel = compile_query(
            batch,
            heads,
            pitch,
            fakes,
            device,
            dcp,
            q_heads,
            fp8,
            nvfp4=nvfp4,
            overlap=overlap,
            cap=cap,
            release=release,
            pdl=query_pdl,
            split=split,
        )
        index_kernel = compile_index(batch, heads, pitch, index_kv)
        if dcp:
            args = heads, dcp, batch, specs[4], pitch, device, sms, q, q_heads
            value_kernel = compile_dcp_value(
                *args, fp8, lse_base_e, partials, cap, pushed
            )
        else:
            latent = fake((batch, heads, 512), (query_heads * 512, 512, 1))
            gate = fake((batch, heads * 128), (pitch, 1))
            lengths = fake((batch // q,), (1,), torch.int32, 4)
            output = fake((batch, heads * 128), (heads * 128, 1))
            if fp8 and value_bmm(heads, batch):  # W_UV bmm, then MlaGate
                values = fake((heads, batch, 128), (batch * 128, 128, 1))
                gated = MlaGate(heads, batch, q)
                v_args: tuple = (values, gate, lengths, output, make_fake_stream())
                value_kernel = cute.compile(gated, *v_args)
            else:
                value = MlaValue(heads, batch, q)
                v_args = (latent, uv, gate, lengths, output, make_fake_stream())
                value_kernel = cute.compile(value, *v_args)
    return query_kernel, index_kernel, value_kernel


@cache
def value_rows(device, rows, heads):
    """The W_UV bmm's value rows [H * rows * 128] BF16 of the wide TP / TP1 value
    projection (mla.value.value_bmm), shared by every DSA layer of a device."""
    return torch.empty(heads * rows * 128, dtype=torch.bfloat16, device=device)


def kv_cache_blocks():
    """The 64-token blocks the KV cache holds, if known before it is allocated (a
    num_gpu_blocks override, or a cache already sized): a request's context fits in
    it, so it bounds the fused indexer's logits with the longest context. None if
    unknown (the KV cache is sized after the specialized decode is built)."""
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    if config is None:
        return None
    cache = config.cache_config
    blocks = cache.num_gpu_blocks or cache.num_gpu_blocks_override
    if not blocks or not cache.block_size:
        return None
    return -(-blocks * cache.block_size // INDEX_PAGE)


def _known_cache_block_size(layer: Any, impl: Any) -> int | None:
    """Return the known MLA KV cache block size before KV allocation, if any."""
    for obj in (impl, layer):
        bs = getattr(obj, "block_size", None)
        if isinstance(bs, int) and bs > 0:
            return bs
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    if config is None:
        return None
    cache = getattr(config, "cache_config", None)
    if cache is None:
        return None
    eff = getattr(cache, "effective_attention_block_size", None)
    if isinstance(eff, int) and eff > 0:
        return eff
    bs = getattr(cache, "block_size", None)
    if (
        isinstance(bs, int)
        and bs > 0
        and getattr(cache, "user_specified_block_size", True)
    ):
        return bs
    return None


def _dcp_merge_interleave_and_range_ok(
    indexer: Any,
    dcp_size: int,
    block_size: int | None,
    *,
    allow_unknown_block_size: bool = False,
) -> bool:
    """Validate `cp_kv_cache_interleave_size` in `(1, block_size)` and that
    `dcp_decode_logits_width` fits the 18-bit local / 21-bit global-id range.

    When `allow_unknown_block_size=True` (used in `PreparedDsa.__init__` before
    the KV cache block size is finalized), an unknown `block_size=None` defers
    the exact `interleave == block_size` equality check to `prepare_cache(kv)`,
    while still enforcing `interleave >= 1` and the local-index capacity bound.
    """
    from vllm.model_executor.kernels.attention.dsa.indexer_layout import (
        dcp_decode_logits_width,
    )
    from vllm.models.kimi_k3.nvidia.ops.dcp_topk_merge import (
        dcp_topk_merge_interleave_supported,
        max_local_tokens,
    )

    interleave = getattr(indexer, "cp_kv_cache_interleave_size", 1)
    if interleave < 1:
        logger.warning_once(
            "Kimi K3.1 DCP #63 TopkExchange disabled: invalid "
            "cp_kv_cache_interleave_size=%d.",
            interleave,
        )
        return False
    if not (
        allow_unknown_block_size and block_size is None
    ) and not dcp_topk_merge_interleave_supported(interleave, block_size):
        logger.warning_once(
            "Kimi K3.1 DCP #63 TopkExchange disabled: unsupported "
            "cp_kv_cache_interleave_size=%d (expected 1 or block_size=%s).",
            interleave,
            block_size,
        )
        return False
    max_local_len = dcp_decode_logits_width(
        indexer.max_model_len, dcp_size, interleave
    )
    local_cap = max_local_tokens(dcp_size, interleave)
    if max_local_len > local_cap:
        logger.warning_once(
            "Kimi K3.1 DCP #63 TopkExchange disabled: max_local_len=%d exceeds "
            "capacity=%d for dcp=%d, interleave=%d (max_model_len=%d).",
            max_local_len,
            local_cap,
            dcp_size,
            interleave,
            indexer.max_model_len,
        )
        return False
    return True


FP8_DS_MLA_ROW_BYTES = 656


def _fp8_ds_mla_cache_layout_supported(kv: torch.Tensor) -> bool:
    """Verify `kv` (viewed as uint8 bytes) satisfies `_fp8_kv_pages` and
    `flat_kv_row_view` invariants for `fp8_ds_mla` physical row addressing."""
    if kv.dim() != 3:
        return False
    num_blocks, block_size, row_bytes = kv.shape
    if (
        num_blocks <= 0
        or block_size <= 0
        or block_size % 64 != 0
        or row_bytes != FP8_DS_MLA_ROW_BYTES
    ):
        return False
    if kv.stride(-1) != 1 or kv.stride(1) != row_bytes:
        return False
    if kv.stride(0) % row_bytes != 0:
        return False
    stride_rows = kv.stride(0) // row_bytes
    if stride_rows < block_size:
        return False
    total_rows = (num_blocks - 1) * stride_rows + block_size
    if total_rows > (1 << 31) - 1:
        return False
    return not (block_size > 64 and total_rows % 64 != 0)


class PreparedDsa:
    """One K3.1 DSA layer. `attention`: the KimiK3DSAAttention; `pitches`: the
    packed projection pitch per batch; `queries`: the query lengths q (1 + the
    draft length under DSpark verify) prepared for every batch divisible by q;
    `kernels`: the FlashInfer sparse MLA kernels to pick from per batch (default:
    attn_fi.fi_kernels); `prims_ts_rows`: the prims_ts plans' row capacities
    (default: every batch on its own plan);
    `overlap`: a query overlap mode or "rows:mode" table (overlap.QUERY_OVERLAP).
    """

    def __init__(
        self,
        attention,
        pitches,
        scratch,
        *,
        queries=(1,),
        shapes=None,
        dcp=None,
        parity=0,
        kernels=None,
        overlap=None,
        prims_ts_rows=None,
    ):
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
        from vllm.v1.attention.backends.mla.flashmla_sparse import (
            FlashMLASparseImpl,
            use_fp8_mixed_batch,
        )
        from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup

        wrapper = attention.mla_attn
        self.layer = layer = wrapper.mla_attn
        self.impl, self.indexer = layer.impl, attention.dsa_indexer
        # The KV format: fp8_ds_mla (FlashMLA sparse), else FlashInfer
        # sparse's per-tensor FP8 query over a per-tensor FP8 cache (trtllm-gen or
        # prims_ts) or an nvfp4_ds_mla one (prims_ts).
        self.fp8 = dsa_on_flashinfer(attention)
        self.nvfp4 = layer.kv_cache_dtype == "nvfp4_ds_mla"
        if not (self.fp8 or isinstance(self.impl, FlashMLASparseImpl)):
            raise ValueError(
                "Kimi K3.1 specialized decode needs the FLASHMLA_SPARSE or "
                f"FLASHINFER_MLA_SPARSE backend, got {type(self.impl).__name__}"
            )
        # The index projection runs as a BF16 split-K GEMM (stock: BF16 wq_index).
        if not isinstance(self.indexer.wq_index.quant_method, UnquantizedLinearMethod):
            raise ValueError(
                "Kimi K3.1 specialized decode needs an unquantized (BF16) wq_index"
            )
        self.box, self.parity = dcp, parity
        # The DcpBox mailboxes hold cap rows: a wider batch would store past them.
        assert dcp is None or max(pitches) <= dcp.cap, (max(pitches), dcp.cap)
        self.dcp = dcp.size if dcp is not None else 1
        if dcp is None and not self.fp8:
            assert (
                self.impl._compute_fp8_decode_padded_heads(self.impl.num_heads)
                == QUERY_HEADS
            )
        self.heads = layer.W_UK_T.shape[0]
        self.device, self.pitches = layer.W_UK_T.device, pitches
        *shared, fi_buffers = scratch
        dcp_size = self.dcp if self.dcp > 1 else 0
        self.query_stage = QueryStage(
            attention, pitches, shared, self.fp8, self.nvfp4, dcp_size
        )
        index_group = getattr(self.impl, "index_group", None)
        use_hisparse = isinstance(index_group, HiSparseMLAIndexGroup)
        use_pcp = bool(getattr(layer, "use_pcp", False))
        kv_cache_dtype = getattr(self.impl, "kv_cache_dtype", layer.kv_cache_dtype)
        # FP8 IndexerScore applies one per-token UE8M0 scale byte in the
        # epilogue (matching `insert_fp8_key` / `indexer_k_quant_and_cache`
        # `exp * 0x01010101`); fail closed if an FP8 indexer ever uses
        # sub-token group scales (MXFP4 applies 4 group-32 scales in MMA).
        fp8_scale_compatible = (
            getattr(self.indexer, "use_fp4_cache", False)
            or getattr(self.indexer, "quant_block_size", 128)
            == getattr(self.indexer, "index_head_dim", 128)
        )
        # Opt-in B300 (SM100/103) fp8_ds_mla DCP>1 #63 one-round merge +
        # NVLink LL64 TopkExchange: requires FlashMLASparseImpl with
        # `topk_length` support, interleave in (1, block_size) within local
        # index capacity, non-HiSparse, non-PCP, and a live #63 rescue
        # workspace (`dcp_local_topk > 0`).
        known_block_size = _known_cache_block_size(layer, self.impl)
        self.fp8_ds_mla_dcp_merge = (
            envs.VLLM_KIMI_K3_B300_DCP8_TOPK_EXCHANGE
            and not self.fp8
            and isinstance(self.impl, FlashMLASparseImpl)
            and kv_cache_dtype in ("fp8_ds_mla", "fp8")
            and bool(getattr(self.impl, "fp8_supports_topk_length", False))
            and self.dcp > 1
            and self.box is not None
            and not use_pcp
            and not use_hisparse
            and fp8_scale_compatible
            and getattr(self.indexer, "dcp_local_topk", 0) > 0
            and _dcp_merge_interleave_and_range_ok(
                self.indexer,
                self.dcp,
                known_block_size,
                allow_unknown_block_size=True,
            )
        )
        # Under DCP on FlashInfer (or opt-in fp8_ds_mla): the #63 merge's
        # owned-row outputs (indexer_stage).
        merge_rows = (
            max(pitches)
            if self.dcp > 1 and (self.fp8 or self.fp8_ds_mla_dcp_merge)
            else 0
        )
        self.indexer_stage = IndexerStage(self.indexer, merge_rows)
        # ... and the NVLink candidate exchange that replaces its all-gather
        # (topk_exchange; symmetric over the DCP group: collective, every rank
        # builds its DSA layers in the same order).
        self.exchange = None
        if self.indexer_stage.local_topk:
            args = dcp.group, self.device, dcp.size, dcp.rank, dcp.cap
            self.exchange = reserve_exchange(*args, self.indexer_stage.local_topk)
        if shapes is not None:
            resolved = [(b, q) for b, q in shapes if b in pitches and b % q == 0]
            assert resolved, (shapes, tuple(pitches))
            self.shapes = resolved
        else:
            self.shapes = [(b, q) for b in pitches for q in queries if b % q == 0]
        self.fi = None
        # The split query (mla.query_wide): TP1 (many heads) at every batch, TP8
        # and DCP8 from SPLIT_FROM rows.
        self.split = {
            (b, q): runs_split(self.heads, b, dcp_size, self.fp8)
            for b, q in self.shapes
        }
        self.overlaps = {
            (b, q): overlap_for(
                b, overlap, self.dcp > 1, self.heads >= 64, self.split[b, q]
            )
            for b, q in self.shapes
        }
        # The split query has no late mode (it follows no select) and, under DCP,
        # no serial one (it does not poll the q mailbox: QueryWait does).
        for shape, split in self.split.items():
            mode = self.overlaps[shape]
            if split and (mode in LATE or (mode == "serial" and self.dcp > 1)):
                self.overlaps[shape] = "front" if mode in FRONT else "fork"
        # DCP "front": the shapes whose MlaQuery forks after IndexFront.
        self.after_front = {
            (b, q)
            for (b, q), mode in self.overlaps.items()
            if mode == "front"
            and not self.split[b, q]
            and query_after_front(b, self.dcp)
        }
        if not self.fp8 and any(self.split.values()):
            split_shapes = [s for s, on in self.split.items() if on]
            split_modes = sorted({self.overlaps[s] for s in split_shapes})
            logger.info_once(
                "Kimi K3.1 fp8_ds_mla Split Query enabled "
                "(dcp=%d, heads=%d, split_shapes=%d/%d, modes=%s)",
                self.dcp,
                self.heads,
                len(split_shapes),
                len(self.shapes),
                split_modes,
            )
        if self.fp8:
            if kernels is None:
                kernels = fi_kernels(layer.kv_cache_dtype)
            dcp_size = self.dcp
            # TP1's 96 heads run head-padded to 128 (fi_heads; the pad heads are
            # zero), on every FlashInfer build.
            heads = dcp.q_heads if dcp is not None else fi_heads(self.heads)
            rows = {b: kernel_for(b, dcp_size > 1, kernels, heads) for b in pitches}
            if dcp is not None and not self.nvfp4 and "sparse" in kernels:
                # The specialized sparse decode (attn_sparse) where it is faster.
                gathered = dcp.size * self.heads
                for b in pitches:
                    if sparse_for(b, gathered, heads):
                        rows[b] = "sparse"
            self.cores = {(b, q): rows[b] for b, q in self.shapes}
            sharding = dcp_size, self.indexer.dcp_rank
            # The merge's rows are narrower than the top-k: plan both widths.
            merged = self.indexer_stage.local_topk
            widths = (self.indexer_stage.dcp_rows.shape[1],) if merged else ()
            self.fi = FlashInferCore(
                self.impl,
                layer,
                heads,
                fi_buffers,
                rows,
                *sharding,
                widths=widths,
                capacities=prims_ts_rows,
            )
        elif self.dcp == 1:
            self.cores = dict.fromkeys(self.shapes, "flashmla")
        else:
            from vllm.platforms import current_platform

            self.native_96h_ds_mla = (
                envs.VLLM_KIMI_K3_B300_NATIVE_96HEAD_DS_MLA
                and isinstance(self.impl, FlashMLASparseImpl)
                and kv_cache_dtype in ("fp8_ds_mla", "fp8")
                and self.box is not None
                and self.dcp * self.heads == DS96_HEADS
                and self.box.q_heads >= DS96_HEADS
                and self.box.q.dtype == torch.bfloat16
                and current_platform.is_device_capability_family(100)
            )
            core_kind = "dsmla96" if self.native_96h_ds_mla else "dcp"
            self.cores = dict.fromkeys(self.shapes, core_kind)
            rows, device = max(pitches), self.device
            padded = dcp.q_heads
            self.rows = torch.zeros(
                (rows, 1, padded, 512), dtype=torch.bfloat16, device=device
            )
            self.lse = (
                torch.empty((rows, 1, padded), dtype=torch.float32, device=device)
                if self.native_96h_ds_mla
                else None
            )
            self.dummy_table = torch.zeros((rows, 1), dtype=torch.int32, device=device)
            self.cache_lens = torch.full(
                (rows,), self.indexer.max_model_len, dtype=torch.int32, device=device
            )
        if not hasattr(self, "native_96h_ds_mla"):
            self.native_96h_ds_mla = False
            self.lse = None
        self.kernels, self.overlap_kernels = {}, {}
        self.sparse_kernels: dict = {}
        self.ds_96h_kernels: dict = {}
        local_topk = self.indexer_stage.local_topk
        static = (
            fused_indexer_static_unsupported(self.indexer, *s) for s in self.shapes
        )
        # TP: the stock decode indexer where it is faster (FUSED_TP_MAX_Q).
        self.stock_indexer = (
            self.dcp == 1
            and getattr(self.indexer, "use_fp4_cache", False)
            and max(queries) > FUSED_TP_MAX_Q
        )
        # Opt-in B300 (SM100/103) fp8_ds_mla DCP=1 FusedIndexer enablement:
        # requires FlashMLASparseImpl on fp8_ds_mla mixed-batch decode
        # (`use_fp8_mixed_batch`), independent indexer layer, non-HiSparse, and
        # no PCP+DCP KV gather. Note: FusedIndexer accumulates head sums in BF16
        # (matching FlashInfer fp8/nvfp4 production), unlike stock
        # sparse_attn_indexer's default FP32 logits.
        self.fp8_ds_mla_fused = (
            envs.VLLM_KIMI_K3_B300_FP8_DS_MLA_FUSED_INDEXER
            and not self.fp8
            and isinstance(self.impl, FlashMLASparseImpl)
            and kv_cache_dtype in ("fp8_ds_mla", "fp8")
            and self.dcp == 1
            and not use_pcp
            and self.box is None
            and use_fp8_mixed_batch(self.impl.num_heads, use_hisparse, False)
            and index_group is not None
            and getattr(index_group, "num_layers", 2) <= 1
            and fp8_scale_compatible
        )
        fused_tp = self.dcp == 1 and not self.stock_indexer
        if (
            (self.fp8 and (fused_tp or local_topk))
            or (self.fp8_ds_mla_fused and fused_tp)
            or (self.fp8_ds_mla_dcp_merge and local_topk)
        ) and not any(static):
            # The fused indexer's buffers (prepare_cache), shared by every layer,
            # sized for the longest context the KV cache can hold: reserved now, as
            # the specialized decode is built before vLLM profiles its memory for
            # the KV cache (only where prepare_cache can run it: its cache layout
            # aside, the same checks).
            reserve_fused_indexer(
                self.indexer,
                self.device,
                max(pitches),
                local_topk,
                blocks=kv_cache_blocks(),
            )
        # DCP "proj" partials: every gathered head's W_UV (collective), and the
        # rows of its bmm (dcp_stage.projected_rows).
        self.uv_gathered = dcp.value_weights(layer.W_UV) if dcp else None
        if self.uv_gathered is not None:
            projected_rows(self.device, dcp.cap, dcp.size * self.heads)
        # TP on FlashInfer: the fused decode indexer (prepare_cache; None: stock).
        self.fused: FusedIndexer | None = None
        # The wide value projection's rows (value_bmm), allocated before the KV
        # cache is sized.
        wide_values = any(value_bmm(self.heads, b) for b in pitches)
        if self.fp8 and self.dcp == 1 and wide_values:
            value_rows(self.device, max(pitches), self.heads)

    @property
    def query(self):
        """This layer's query rows (FlashInfer: FP8 [B, H, 576] bytes)."""
        return self.query_stage.query

    def prepare_cache(self, kv):
        caches = kv.view(torch.uint8), self.indexer.k_cache.kv_cache
        weights = self.query_stage.weights
        specs = tuple(layout(w) for w in weights) + tuple(
            cache_layout(c) for c in caches
        )
        sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        unsupported = [fused_indexer_unsupported(self.indexer, *s) for s in self.shapes]
        fused = (
            self.box is None
            and (self.fp8 or self.fp8_ds_mla_fused)
            and not self.stock_indexer
            and not any(unsupported)
        )
        # FlashMLA fp8_ds_mla expects [num_blocks, block_size, 656] satisfying
        # `_fp8_kv_pages` / `flat_kv_row_view` invariants.
        if not self.fp8 and not _fp8_ds_mla_cache_layout_supported(caches[0]):
            if fused:
                fused = False
            if self.fp8_ds_mla_dcp_merge:
                self.fp8_ds_mla_dcp_merge = False
            if self.native_96h_ds_mla:
                self.native_96h_ds_mla = False
                self.cores = dict.fromkeys(self.shapes, "dcp")
        if self.native_96h_ds_mla:
            pages_chk, _ = resolve_fp8_kv_pages(kv, kv.shape[1])
            if flat_fp8_ds_mla_rows(pages_chk) is None:
                self.native_96h_ds_mla = False
                self.cores = dict.fromkeys(self.shapes, "dcp")
        if not (fused and self.fp8):  # late query modes remain FlashInfer-only
            # Without FlashInfer fused path, keep QUERY_OVERLAP_UNFUSED
            # (fork/front/serial) so BF16 MlaQuery stays on its proven schedule.
            for (batch, q), mode in self.overlaps.items():
                if mode in LATE:
                    mode = overlap_for(batch, QUERY_OVERLAP_UNFUSED)
                self.overlaps[batch, q] = mode
        for batch, q in self.shapes:
            args: tuple = (batch, self.heads, self.pitches[batch], specs)
            args += (self.device.index, q)
            partials = "bf16"
            if self.box is not None:
                args += (self.dcp, self.box.q_heads, sms)
                partials = self.box.mailbox(batch).format
            lse_base_e = self.cores[batch, q] != "trtllm"  # trtllm-gen: base 2
            overlap = self.overlaps[batch, q]
            pushed = self.pushes(batch, q)
            cap = self.box.cap if self.box is not None else 64
            self.kernels[batch, q] = compile_core(
                *args,
                fp8=self.fp8,
                lse_base_e=lse_base_e,
                nvfp4=self.nvfp4,
                overlap=overlap,
                partials=partials,
                cap=cap,
                release=(batch, q) not in self.held(LATE),
                pushed=pushed,
                query_pdl=(batch, q) not in self.after_front,
                split=self.split[batch, q],
            )
            if overlap != "serial" or batch <= FUSED_INDEX:
                self.overlap_kernels[batch, q] = self.compile_overlap(
                    batch, q, specs[6]
                )
            if self.cores[batch, q] == "sparse" and batch not in self.sparse_kernels:
                assert self.fi is not None and self.box is not None
                gathered, box = self.dcp * self.heads, self.box
                args = batch, gathered, box.q_heads, self.fi.topk, box.cap
                push = (self.heads, self.dcp) if pushed else None
                self.sparse_kernels[batch] = compile_sparse(
                    *args, self.device.index, push=push
                )
            if self.cores[batch, q] == "dsmla96":
                assert self.box is not None
                box = self.box
                push = (self.heads, self.dcp) if pushed else None
                ds_widths = {TOPK}
                stage_topk = getattr(self.indexer_stage, "topk", None)
                if stage_topk is not None:
                    ds_widths.add(int(stage_topk))
                dcp_rows = getattr(self.indexer_stage, "dcp_rows", None)
                if dcp_rows is not None:
                    ds_widths.add(int(dcp_rows.shape[1]))
                for w in ds_widths:
                    key = (batch, w)
                    if key not in self.ds_96h_kernels:
                        self.ds_96h_kernels[key] = compile_ds_mla_96h(
                            batch,
                            box.q_heads,
                            w,
                            box.cap,
                            self.device.index,
                            push=push,
                        )
        rows = max(self.pitches)
        if fused:
            # Every mode but the late ones has the select right before the decode
            # (wait too: QueryWait runs only under DCP).
            hold = self.held(tuple(m for m in MODES if m not in LATE))
            # The select maps keys to rows of the MLA cache's pages (kv.shape[1]
            # tokens: 64, or the hybrid model's attention page, e.g. 1152/2304).
            args = self.indexer, self.shapes, self.device, rows
            self.fused = FusedIndexer(*args, hold=hold, page=kv.shape[1])
            if not self.fp8:
                logger.info_once(
                    "Kimi K3.1 fp8_ds_mla DCP=1 FusedIndexer enabled "
                    "(page=%d, max_rows=%d, shapes=%d, held=%d)",
                    kv.shape[1],
                    rows,
                    len(self.shapes),
                    len(hold),
                )
        stage = self.indexer_stage
        # Re-validate interleave & local-index range against the bound KV block
        # size (PD+DCP auto-adjusts `cp_kv_cache_interleave_size` from 1 to
        # `kv.shape[1]` after `PreparedDsa.__init__` and before `prepare_cache`).
        dcp_merge_ok = True
        if stage.local_topk and self.dcp > 1:
            dcp_merge_ok = _dcp_merge_interleave_and_range_ok(
                self.indexer, self.dcp, int(kv.shape[1])
            )
            if not dcp_merge_ok and self.fp8_ds_mla_dcp_merge:
                self.fp8_ds_mla_dcp_merge = False
        if (
            dcp_merge_ok
            and stage.local_topk
            and (self.fp8 or self.fp8_ds_mla_dcp_merge)
            and not any(unsupported)
        ):
            skip_pad_shapes = (
                frozenset(
                    shape
                    for shape, core in self.cores.items()
                    if core == "dsmla96"
                )
                if dsa_dcp_chain_fusion_enabled()
                else frozenset()
            )
            stage.fused = FusedIndexer(
                self.indexer,
                self.shapes,
                self.device,
                rows,
                local_topk=stage.local_topk,
                packed=True,
                page=kv.shape[1],
                exchange=self.exchange,
                skip_pad_shapes=skip_pad_shapes,
            )
            if self.fp8_ds_mla_dcp_merge:
                logger.info_once(
                    "Kimi K3.1 fp8_ds_mla DCP=%d #63 TopkExchange enabled "
                    "(local_topk=%d, page=%d, interleave=%d, max_rows=%d, "
                    "exchange_shapes=%d)",
                    self.dcp,
                    stage.local_topk,
                    kv.shape[1],
                    getattr(self.indexer, "cp_kv_cache_interleave_size", 1),
                    rows,
                    len(stage.fused.exchange_kernels),
                )
        if self.native_96h_ds_mla:
            logger.info_once(
                "Kimi K3.1 B300 Native 96-head fp8_ds_mla CuTeDSL decode enabled "
                "(dcp=%d, heads=%d, padded=%d, compiled_kernels=%d)",
                self.dcp,
                self.dcp * self.heads,
                self.box.q_heads,
                len(self.ds_96h_kernels),
            )
        return self

    def pushes(self, batch, q):
        """Whether the sparse decode of (batch, q) pushes its rows into DcpValue's
        "bf16" mailbox itself (DcpValue `pushed`)."""
        if self.box is None or self.cores[batch, q] not in ("sparse", "dsmla96"):
            return False
        return self.box.mailbox(batch).format != PROJECTED

    def held(self, modes):
        """The shapes on a FlashInfer kernel (HELD_KERNELS) whose overlap mode is
        one of `modes`: the kernel right before their sparse decode (TP: the
        fused indexer's select, or the late query) must not launch it early.
        prims_ts' split-KV decode launches with PDL but reads its query and rows
        before its PDL wait, so it would read the previous layer's; trtllm-gen
        reads its per-row counts early too (a CUDA graph with only the counts
        poisoned before each layer hangs at 60 rows)."""
        return {
            shape
            for shape, core in self.cores.items()
            if core in HELD_KERNELS and self.overlaps[shape] in modes
        }

    def indexer_core(self, projected, batch):
        """Top-k of the current rows into the shared buffer (stock decode scoring)."""
        stage = self.query_stage
        assert projected.shape[0] == batch
        return self.indexer_stage.run(projected, stage.q_fp8, stage.head_w)

    def fused_core(self, cache, metadata, batch, q, join=None):
        """TP (FlashInfer or opt-in fp8_ds_mla FlashMLA): the fused decode
        indexer's physical rows, then the sparse decode -> the latent.
        `join`: what makes the sparse decode wait for the query (run_query)."""
        from vllm.forward_context import get_forward_context
        from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

        assert self.fused is not None
        assert metadata.block_size == self.fused.page, (
            metadata.block_size,
            self.fused.page,
        )
        decode: Any = get_forward_context().attn_metadata[self.indexer.k_cache.prefix]
        assert decode is not None and decode.decode is not None
        if self.fi is not None:
            _, block_rows = flat_kv_row_view(cache, metadata.block_size)
            pages = None
        else:
            pages, block_rows = resolve_fp8_kv_pages(cache, metadata.block_size)
        stage = self.query_stage
        args = stage.q_fp8, stage.head_w, decode.decode, metadata.block_table
        rows, valid = self.fused.run(*args, block_rows, batch, q)
        if join is not None:
            join()
        query = self.query[:batch]
        if self.fi is not None:
            return self.fi.decode(query, cache, rows, valid, metadata.block_size)[0]
        return flashmla_core_physical(self.impl, query, pages, rows, metadata)

    def sparse_core(self, cache, topk, metadata, batch, q):
        """Sparse decode of the query rows -> the latent ([B, 64, 512]-strided on
        fp8_ds_mla, [B, H, 512] on FlashInfer)."""
        query = self.query[:batch]
        if self.fi is not None:
            return self.fi.run(query, cache, topk[:batch], metadata)[0]
        return flashmla_core(self.impl, query, cache, topk[:batch], metadata)

    def compile_overlap(self, batch, q, index_spec):
        """The overlap kernels of a batch: (front, wait, norm). `front`: the fused
        index front (IndexFront / IndexFrontMma from the packed rows under front /
        late_front, IndexFrontMma from q_c under serial up to FUSED_INDEX
        rows) or None; `wait`: QueryWait under DCP (else None); `norm`:
        QueryNorm under fork / late (else None). Each kernel is compiled once per
        key and shared by every DSA layer (query_stage memoizes them)."""
        mode, pitch, device = self.overlaps[batch, q], self.pitches[batch], self.device
        first = wait = None
        with torch.accelerator.device_index(device.index):
            if self.box is not None:
                args = batch, self.heads, self.dcp, self.box.q_heads, self.fp8
                wait = compile_wait(*args, self.box.cap)
            norm = None
            if mode in NORM:
                norm = compile_norm(batch, self.heads, pitch)
            split_front = (
                dsa_dcp_chain_fusion_enabled()
                and self.split[batch, q]
                and mode in ("fork", "wait")
                and batch <= 1024
            )
            fused = (mode == "serial" and batch <= FUSED_INDEX) or split_front
            if mode in FRONT or fused:
                weight = self.query_stage.index_projection.weight
                specs = layout(weight), index_spec
                normalized = mode not in FRONT
                first = compile_front(
                    batch, self.heads, pitch, *specs, device.index, normalized
                )
        return first, wait, norm

    def run_query(self, projected, cache, slots, q, publish=()):
        """MlaQuery and the q_c rows per the overlap mode. Returns what makes the
        sparse core wait for the query (None: it is already in stream order)."""
        stage, batch = self.query_stage, projected.shape[0]
        query, mode = self.kernels[batch, q][0], self.overlaps[batch, q]
        if mode == "serial":
            stage.run_query(query, projected, cache, slots, publish)
            return None
        first, wait, norm = self.overlap_kernels[batch, q]
        if mode in LATE:  # MlaQuery inside the fused indexer's chain (fused_core)
            if mode in NORM:
                stage.run_norm(norm, projected)
            return lambda: stage.run_query(query, projected, cache, slots)
        mailbox = publish[:1]
        if mode == "wait":
            stage.run_query(query, projected, cache, slots, publish)
            if wait is None:
                return None
            return lambda: wait(*mailbox, stream(self.device))
        main = torch.cuda.current_stream(self.device)
        side = side_stream(self.device.index)
        split = self.split[batch, q]
        if split and mode == "fork":  # the split query projects QueryNorm's q_c
            stage.run_norm(norm, projected)
        side.wait_stream(main)
        if mode == "fork" and not split:
            stage.run_norm(norm, projected)
        with torch.cuda.stream(side):
            stage.run_query(query, projected, cache, slots, publish)
            if wait is not None:
                wait(*mailbox, stream(self.device))
        return lambda: main.wait_stream(side)

    def run_index(self, kernel, projected, index_slots, q):
        """The indexer inputs: wq_b and DsaIndex (`kernel`), or the fused index
        front (from the packed rows, or under serial from q_c)."""
        shape = projected.shape[0], q
        mode, stage = self.overlaps[shape], self.query_stage
        front = self.overlap_kernels.get(shape, (None,))[0]
        if mode in FRONT:
            return stage.run_front(front, projected, index_slots)
        if front is not None:  # serial: from MlaQuery's q_c rows
            return stage.run_front(front, projected, index_slots, normalized=True)
        return stage.run_index(kernel, projected, index_slots)

    def dcp_core(self, cache, topk, metadata, batch, projected=None, join=None, q=1):
        """Sparse decode of every rank's query heads (the gathered q mailbox) over the
        local shard into the DcpValue rows, LSE and per-row valid counts: on a
        per-tensor FP8 cache FlashInfer over this rank's flat rows, on fp8_ds_mla
        FlashMLA as the stock decode. `topk`: the global ids, or None with
        `projected`: on FlashInfer (or opt-in fp8_ds_mla) the indexer stage's
        DCP merge (#63 + TopkExchange) gives this rank's rows directly, else the
        stock op's global ids are filtered to them.
        `join`: what makes the sparse decode wait for the query (run_query)."""
        indexer, md = self.indexer, metadata
        query = self.box.q[self.parity, :batch]
        if self.fi is not None:
            kv, stride_rows = self.fi.rows(cache, md.block_size)
            sparse = self.cores[batch, q] == "sparse"
            merged: tuple[Any, Any] | None = None
            if topk is None and self.indexer_stage.local_topk:
                stage = self.query_stage
                args = stage.q_fp8, stage.head_w, md, stride_rows, batch
                merged = self.indexer_stage.merge_rows(*args, q)
            if merged is None:
                if topk is None:
                    topk = self.indexer_core(projected, batch)
                interleave = indexer.cp_kv_cache_interleave_size
                args = topk, md, batch, stride_rows, interleave
                merged = self.fi.convert(*args)
            if join is not None:
                join()
            if sparse:
                latent, lse = self.sparse_decode(kv, *merged, batch, q)
                return latent, lse, merged[1]
            latent, lse = self.fi.decode(query, cache, *merged, md.block_size)
            return latent, lse, merged[1]
        pages, stride_rows = resolve_fp8_kv_pages(cache, md.block_size)
        merged_ds: tuple[Any, Any] | None = None
        if self.fp8_ds_mla_dcp_merge and topk is None and self.indexer_stage.local_topk:
            stage = self.query_stage
            args = stage.q_fp8, stage.head_w, md, stride_rows, batch
            merged_ds = self.indexer_stage.merge_rows(*args, q)
        if merged_ds is not None:
            slots, valid = merged_ds
        else:
            if topk is None:
                topk = self.indexer_core(projected, batch)
            slots, valid = local_slots(
                md,
                topk[:batch],
                self.dcp,
                indexer.dcp_rank,
                indexer.cp_kv_cache_interleave_size,
                stride_rows,
            )
        if join is not None:
            join()
        if self.cores[batch, q] == "dsmla96":
            kv_flat = flat_fp8_ds_mla_rows(pages)
            kernel = self.ds_96h_kernels.get((batch, int(slots.shape[1])))
            assert (
                kv_flat is not None and kernel is not None and self.lse is not None
            ), (
                f"dsmla96 invariant violated: batch={batch}, "
                f"slots_width={int(slots.shape[1])}, kv_flat={kv_flat is not None}"
            )
            push = (
                (self.box.mailbox(batch), self.parity, self.box.rank)
                if self.pushes(batch, q)
                else None
            )
            run_ds_mla_96h(
                kernel,
                self.box.q[self.parity],
                kv_flat,
                slots,
                valid,
                self.rows[:batch, 0],
                self.lse[:batch, 0],
                self.impl.softmax_scale,
                push=push,
            )
            return self.rows[:batch], self.lse[:batch], valid
        out, table, lens = (
            t[:batch] for t in (self.rows, self.dummy_table, self.cache_lens)
        )
        return flashmla_dcp_core(
            self.impl, query, pages, slots, valid, out, table, lens
        )

    def sparse_decode(self, kv, rows, valid, batch, q):
        """The specialized sparse decode (attn_sparse) of every rank's gathered query
        heads over this rank's flat `kv` rows `rows` / `valid`: into the
        owners' DcpValue mailbox where it pushes (`pushes`), else into the
        FlashInfer core's latent [B, Q, 512] and natural-log LSE [B, Q] buffers."""
        fi, layer, box = self.fi, self.layer, self.box
        assert fi is not None and box is not None and fi.fmt == "native"
        assert rows.shape[1] == fi.topk and rows.stride(1) == 1, rows.shape
        padded = box.q_heads
        latent = fi.latent[: batch * padded * 512].view(batch, padded, 512)
        lse = fi.lse[: batch * padded].view(batch, padded)
        softmax = self.impl.scale * layer._q_scale_float * layer._k_scale_float
        scale_log2 = softmax * math.log2(math.e)
        args = box.q[self.parity], kv, rows, valid, latent, lse, scale_log2
        push = None
        if self.pushes(batch, q):
            push = box.mailbox(batch), self.parity, box.rank
        kernel = self.sparse_kernels[batch]
        return run_sparse(kernel, *args, layer._k_scale_float, push=push)

    def run_dcp(self, projected, out, cache, slots, index_slots, metadata, q):
        """`run` under DCP: the query publishes into the q mailbox and DcpValue
        merges every rank's partial rows of this rank's heads (global lengths)."""
        batch = projected.shape[0]
        reqs, box, p = batch // q, self.box, self.parity
        _, lengths, _ = pad_requests(reqs, metadata.block_table, metadata.seq_lens)
        _, index, value = self.kernels[batch, q]
        stage = self.query_stage
        publish = publish_args(box, p)
        if (batch, q) in self.after_front:  # IndexFront, then the fork
            self.run_index(index, projected, index_slots, q)
            join = self.run_query(projected, cache, slots, q, publish)
        else:
            join = self.run_query(projected, cache, slots, q, publish)
            self.run_index(index, projected, index_slots, q)
        core = self.dcp_core(cache, None, metadata, batch, projected, join, q)
        uv, w_uv = stage.views[4], None
        if box.mailbox(batch).format == PROJECTED:
            assert self.uv_gathered is not None
            uv, w_uv = self.uv_gathered[1], self.uv_gathered[0]
        args = value, box, p, publish, self.heads, core, lengths[:reqs], uv
        return run_value(*args, projected, out, w_uv)

    def run(self, projected, out, *, cache, slots, index_slots, metadata, q=1):
        """`projected`: the packed projection rows; `out` [B, H * 128] gets the
        gated attention output; `slots` / `index_slots`: the MLA and indexer
        cache slots. Rows beyond the requests run as empty requests."""
        if self.box is not None:
            args = cache, slots, index_slots, metadata, q
            return self.run_dcp(projected, out, *args)
        batch, s = projected.shape[0], stream(self.device)
        reqs = batch // q
        _, lengths, _ = pad_requests(reqs, metadata.block_table, metadata.seq_lens)
        _, index, value = self.kernels[batch, q]
        stage = self.query_stage
        join = self.run_query(projected, cache, slots, q)
        self.run_index(index, projected, index_slots, q)
        if self.fused is not None:
            latent = self.fused_core(cache, metadata, batch, q, join)
        else:
            topk = self.indexer_core(projected, batch)
            if join is not None:
                join()
            latent = self.sparse_core(cache, topk, metadata, batch, q)
        gate = to_cute(projected[:, slice(*gate_columns(self.heads))])
        lens, uv = to_cute(lengths[:reqs], 4), stage.views[4]
        if self.fp8 and value_bmm(self.heads, batch):
            # W_UV as the stock decode's bmm over the heads, then MlaGate.
            heads = self.heads
            values = value_rows(self.device, max(self.pitches), heads)
            values = values[: heads * batch * 128].view(heads, batch, 128)
            rows = latent[:batch, :heads].transpose(0, 1)
            torch.bmm(rows, stage.weights[4], out=values)
            value(to_cute(values), gate, lens, to_cute(out), s)
            return out
        value(to_cute(latent[:, : self.heads]), uv, gate, lens, to_cute(out), s)
        return out
