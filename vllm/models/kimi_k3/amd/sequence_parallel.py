# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3 TP prefill with a sequence-parallel residual stream (ROCm, TP8+DCP8).

Between two attention cores every per-token op otherwise runs replicated on
all T tokens of every rank, joined by three [T, *] all-reduces per layer
(o_proj, routed latent, MoE output). For batches of at least
VLLM_K3_SP_PREFILL_MIN_TOKENS tokens the residual stream stays token-sharded
instead: rank r owns rows [r R, (r+1) R) of the batch padded to a multiple of
64 (R = padded / TP), and per layer

  attn_res(own rows) -> all-gather -> attention on all tokens (o_proj without
  its all-reduce) -> reduce-scatter -> attn_res(own rows) -> MoE block:
    router, top-k and the routed input projection + MXFP4 quantization on own
    rows -> one all-gather of the packed routing input -> routed experts on all
    tokens (the layer's own modular kernel) -> latent reduce-scatter by column
    blocks (+ per-row sum of squares) beside the shared experts, whose input is
    all-gathered beside the routed experts -> fused [act, RMSNorm(latent block)]
    + single GEMM with pre-concatenated [down_proj, up_proj] -> one
    reduce-scatter to own rows.
  The dense layer runs its MLP on all tokens between an all-gather and a
  reduce-scatter.

Ownership is block-cyclic over _CHUNKS chunks of the padded batch (rank r
owns rows [j C + r C/TP, j C + (r+1) C/TP) of chunk j, C = padded / _CHUNKS),
so every chunk's collective spans all ranks and the o_proj -> reduce-scatter,
shared+up -> reduce-scatter and all-gather -> KDA input projection pairs run
as a two-stage pipeline.

The bytes on the links stay about the same; what goes is the replicated
per-token work, and the collectives partly run beside compute. Every sum is
fp32 over the TP partials in a fixed order (ops/sp_collectives.py), and the
token-wise math is unchanged. Collectives run on a high-priority side stream.
"""

import contextlib
from typing import TYPE_CHECKING, Any

import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
from vllm.models.kimi_k3.amd.ops.sp_collectives import ctas_for_world
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv

if TYPE_CHECKING:
    from vllm.models.kimi_k3.amd.linear import KimiLinearModel

logger = init_logger(__name__)

# Pipeline chunks; rows are padded to chunks x TP x the collectives' 8-row tile.
_CHUNKS = 2
_ROW_ALIGN = _CHUNKS * 64
# Workgroups of a collective on the critical path / beside compute.
# On TP8 (256 CUs, 7 xGMI links): 56 = lcm(8, 7) gives 8 CTAs/remote-peer
# (22% of GPU, saturating all 7 xGMI links without starving concurrent GEMMs);
# 112 = 2 * 56 gives 16 CTAs/remote-peer on non-overlapped critical paths
# (and 112 + 64 sum CTAs = 176 <= 256 CUs).
_CTAS = 112
_CTAS_OVERLAP = 56

_state: "_SPState | None" = None


def _bf16_mm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Dispatch unquantized BF16 GEMM through ROCm's tuned-GEMM path (tgemm)
    on HIP devices so kimik3_bf16_tuned_gemm.csv hits, falling back to
    F.linear on CPU or non-ROCm devices."""
    if x.is_cuda and current_platform.is_rocm():
        return rocm_unquantized_gemm_impl(x, weight, None)
    return torch.nn.functional.linear(x, weight)


@triton.jit
def _norm_cols(
    x_ptr, ss_ptr, w_ptr, out_ptr, rows, N, FULL, eps,
    BR: tl.constexpr, BN: tl.constexpr,
):  # fmt: skip
    """RMSNorm of a column block given each row's full-width sum of squares."""
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    c = tl.arange(0, BN)
    m = (r < rows)[:, None] & (c < N)[None, :]
    off = r[:, None].to(tl.int64) * N + c[None, :]
    x = tl.load(x_ptr + off, mask=m, other=0.0).to(tl.float32)
    rs = tl.rsqrt(tl.load(ss_ptr + r, mask=r < rows, other=1.0) / FULL + eps)
    w = tl.load(w_ptr + c, mask=c < N, other=0.0).to(tl.float32)
    tl.store(out_ptr + off, (x * rs[:, None] * w[None, :]).to(tl.bfloat16), mask=m)


@triton.jit
def _norm_cols_concat(
    act_ptr,
    act_stride,
    lat_ptr,
    ss_ptr,
    w_ptr,
    out_ptr,
    rows,
    K_ACT,
    K_LAT,
    FULL,
    eps,
    BR: tl.constexpr,
    BA: tl.constexpr,
    BN: tl.constexpr,
):
    """Write [act, RMSNorm(lat_cols, ss, w)] into a contiguous [rows, K_ACT + K_LAT]
    buffer in one launch so the fused shared.down_proj + up_proj GEMM reads a
    single contiguous activation tensor without an intermediate lat_norm copy."""
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    rm = r < rows
    r64 = r[:, None].to(tl.int64)
    out_stride = K_ACT + K_LAT
    out_row = r64 * out_stride
    for a0 in range(0, K_ACT, BA):
        ca = a0 + tl.arange(0, BA)
        ma = rm[:, None] & (ca < K_ACT)[None, :]
        a = tl.load(act_ptr + r64 * act_stride + ca[None, :], mask=ma, other=0.0)
        tl.store(out_ptr + out_row + ca[None, :], a, mask=ma)
    c = tl.arange(0, BN)
    m = rm[:, None] & (c < K_LAT)[None, :]
    off = r64 * K_LAT + c[None, :]
    x = tl.load(lat_ptr + off, mask=m, other=0.0).to(tl.float32)
    rs = tl.rsqrt(tl.load(ss_ptr + r, mask=rm, other=1.0) / FULL + eps)
    w = tl.load(w_ptr + c, mask=c < K_LAT, other=0.0).to(tl.float32)
    tl.store(
        out_ptr + out_row + (K_ACT + c)[None, :],
        (x * rs[:, None] * w[None, :]).to(tl.bfloat16),
        mask=m,
    )


def _fused_norm_cols_concat(
    act: torch.Tensor,
    lat_cols: torch.Tensor,
    ss: torch.Tensor,
    norm_w: torch.Tensor,
    full_width: int,
    eps: float,
) -> torch.Tensor:
    """Produce contiguous `[act, RMSNorm(lat_cols, ss, norm_w)]` for the fused
    `shared.down_proj + up_proj` GEMM."""
    T, cw = lat_cols.shape
    if act.stride(1) != 1:
        act = act.contiguous()
    k_act = act.shape[1]
    fused_in = torch.empty(T, k_act + cw, dtype=torch.bfloat16, device=act.device)
    if act.is_cuda:
        _norm_cols_concat[(triton.cdiv(T, 8),)](
            act,
            act.stride(0),
            lat_cols,
            ss,
            norm_w,
            fused_in,
            T,
            k_act,
            cw,
            full_width,
            eps,
            BR=8,
            BA=512,
            BN=triton.next_power_of_2(cw),
        )
        return fused_in
    fused_in[:, :k_act] = act.to(torch.bfloat16)
    rs = torch.rsqrt(ss.to(torch.float32) / full_width + eps)
    lat_norm = (
        lat_cols.to(torch.float32) * rs[:, None] * norm_w.to(torch.float32)[None, :]
    ).to(torch.bfloat16)
    fused_in[:, k_act:] = lat_norm
    return fused_in


class _SPState:
    def __init__(self, max_rows: int, max_width: int = 7168):
        from vllm.distributed import get_tensor_model_parallel_rank, get_tp_group
        from vllm.models.kimi_k3.amd.ops.sp_collectives import SPCollectives

        tp = get_tp_group()
        self.tp, self.rank, self.world = (
            tp,
            get_tensor_model_parallel_rank(),
            tp.world_size,
        )
        self.dev = torch.device("cuda", torch.accelerator.current_device_index())
        self.max_rows = max_rows
        self.ctas = ctas_for_world(_CTAS, self.world)
        self.ctas_overlap = ctas_for_world(_CTAS_OVERLAP, self.world)
        # Symmetric buffers: "x" for activation all-gathers, "p" for
        # reduce-scatter slots (and legacy routing all-gather), "r" for MoE
        # routing and auxiliary/final all-gathers (full width so aux AG never
        # dirties "x"), "v" for the fp32 vector all-reduce.
        self.comm = SPCollectives(
            tp.device_group.group_name,
            self.rank,
            self.world,
            max_rows,
            self.dev,
            max_width=max_width,
            opt_barriers=envs.VLLM_K3_SP_PREFILL_OPT_BARRIERS,
        )
        self.side = torch.cuda.Stream(priority=-1)

    def _ctas_budget(self, overlap: bool = False) -> int:
        attr = "ctas_overlap" if overlap else "ctas"
        val = getattr(self, attr, None)
        if val is None:
            val = ctas_for_world(_CTAS_OVERLAP if overlap else _CTAS, self.world)
        return int(val)

    def on_side(self, fn) -> torch.cuda.Event:
        """Run fn on the side stream after all work issued so far. Tensors it
        reads must stay referenced until the current stream waits on the
        returned event (the allocator orders reuse per stream only)."""
        self.side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.side):
            fn()
        ev = torch.cuda.Event()
        ev.record(self.side)
        return ev

    def chunk(self, j: int, rows: int, limit: int | None = None) -> slice:
        """Token rows of chunk j (clipped to the first `limit` rows)."""
        C = rows // _CHUNKS
        hi = (j + 1) * C if limit is None else min((j + 1) * C, limit)
        return slice(min(j * C, hi), hi)

    def own_rows(self, rows: int) -> list[slice]:
        """This rank's token rows, chunk by chunk (its local row order)."""
        Cr = rows // _CHUNKS // self.world
        return [
            slice(
                j * Cr * self.world + self.rank * Cr,
                j * Cr * self.world + (self.rank + 1) * Cr,
            )
            for j in range(_CHUNKS)
        ]

    def rs_rows(self, x: torch.Tensor, rows: int) -> torch.Tensor:
        """[<= rows, N] partial (all rows ready) -> own rows [R, N] of the sum."""
        R = rows // self.world
        out = torch.empty(R, x.shape[1], dtype=torch.bfloat16, device=self.dev)
        ctas = self._ctas_budget(overlap=False)

        def fn():
            for j in range(_CHUNKS):
                part = x[self.chunk(j, rows, x.shape[0])]
                self.comm.rs_chunk(part, "p", ctas, j, _CHUNKS, R, out)

        torch.cuda.current_stream().wait_event(self.on_side(fn))
        return out

    def rs_pipelined(self, rows: int, n: int, produce) -> torch.Tensor:
        """Own rows [R, n] of the sum of produce(j) ([<= C, n] partial of chunk
        j's rows), each chunk reduce-scattered while the next one is produced."""
        R = rows // self.world
        out = torch.empty(R, n, dtype=torch.bfloat16, device=self.dev)
        ctas_crit = self._ctas_budget(overlap=False)
        ctas_ovl = self._ctas_budget(overlap=True)
        parts = []
        for j in range(_CHUNKS):
            part = produce(j)
            parts.append(part)  # read on the side stream until the wait below
            # Chunks j < _CHUNKS - 1 overlap produce(j + 1); last is critical path.
            ctas = ctas_ovl if j < _CHUNKS - 1 else ctas_crit
            ev = self.on_side(
                lambda part=part, j=j, ctas=ctas: self.comm.rs_chunk(
                    part, "p", ctas, j, _CHUNKS, R, out
                )
            )
        torch.cuda.current_stream().wait_event(ev)
        del parts
        return out

    def ag_async(
        self,
        x_own: torch.Tensor,
        name: str,
        ctas: int | None = None,
        max_width: int | None = None,
        *,
        chunked: bool = False,
        ctas_overlap: int | None = None,
    ):
        """All-gather of own rows into token order.

        When `chunked=True`, pulls chunk by chunk (critical-path CTA budget for
        chunk 0, overlap budget for subsequent chunks) with one event per chunk.
        When `chunked=False`, pulls all chunks in a single kernel launch + event.
        """
        x_own = x_own.contiguous()
        R = x_own.shape[0]
        ctas_first = self._ctas_budget(overlap=False) if ctas is None else ctas
        ctas_rest = (
            self._ctas_budget(overlap=True) if ctas_overlap is None else ctas_overlap
        )
        out = torch.empty(
            R * self.world, x_own.shape[1], dtype=torch.bfloat16, device=self.dev
        )
        self.side.wait_stream(torch.cuda.current_stream())
        x_own.record_stream(self.side)
        evs: list[torch.cuda.Event] = []
        with torch.cuda.stream(self.side):
            self.comm.ag_stage(x_own, name, max_width=max_width)
            if chunked:
                for j in range(_CHUNKS):
                    self.comm.ag_pull(
                        name, out, j, _CHUNKS, R, ctas_first if j == 0 else ctas_rest
                    )
                    ev = torch.cuda.Event()
                    ev.record(self.side)
                    evs.append(ev)
            else:
                self.comm.ag_pull_all(name, out, _CHUNKS, R, ctas_first)
                ev = torch.cuda.Event()
                ev.record(self.side)
                evs.append(ev)
        return out, evs

    def ag_pair_async(
        self,
        x1_own: torch.Tensor,
        name1: str,
        ctas1: int,
        x2_own: torch.Tensor,
        name2: str,
        ctas2: int,
        *,
        max_width1: int | None = None,
        max_width2: int | None = None,
        chunked1: bool = False,
        chunked2: bool = False,
    ):
        """All-gather two independent tensors behind one shared staging barrier."""
        x1_own = x1_own.contiguous()
        x2_own = x2_own.contiguous()
        R1, R2 = x1_own.shape[0], x2_own.shape[0]
        out1 = torch.empty(
            R1 * self.world, x1_own.shape[1], dtype=torch.bfloat16, device=self.dev
        )
        out2 = torch.empty(
            R2 * self.world, x2_own.shape[1], dtype=torch.bfloat16, device=self.dev
        )
        self.side.wait_stream(torch.cuda.current_stream())
        x1_own.record_stream(self.side)
        x2_own.record_stream(self.side)
        evs1: list[torch.cuda.Event] = []
        evs2: list[torch.cuda.Event] = []
        with torch.cuda.stream(self.side):
            self.comm.ag_stage_pair(
                x1_own,
                name1,
                x2_own,
                name2,
                max_width1=max_width1,
                max_width2=max_width2,
            )
            if chunked1:
                for j in range(_CHUNKS):
                    self.comm.ag_pull(name1, out1, j, _CHUNKS, R1, ctas1)
                    ev = torch.cuda.Event()
                    ev.record(self.side)
                    evs1.append(ev)
            else:
                self.comm.ag_pull_all(name1, out1, _CHUNKS, R1, ctas1)
                ev = torch.cuda.Event()
                ev.record(self.side)
                evs1.append(ev)
            if chunked2:
                for j in range(_CHUNKS):
                    self.comm.ag_pull(name2, out2, j, _CHUNKS, R2, ctas2)
                    ev = torch.cuda.Event()
                    ev.record(self.side)
                    evs2.append(ev)
            else:
                self.comm.ag_pull_all(name2, out2, _CHUNKS, R2, ctas2)
                ev = torch.cuda.Event()
                ev.record(self.side)
                evs2.append(ev)
        return out1, evs1, out2, evs2

    def ag(self, x_own, name: str = "x", ctas: int | None = None):
        """All-gather of own rows; x_own may be a QuantizedActivation."""
        main = torch.cuda.current_stream()
        ctas_val = self._ctas_budget(overlap=False) if ctas is None else ctas
        if isinstance(x_own, QuantizedActivation):
            R = x_own.data.shape[0]
            T = R * self.world
            data = x_own.data.contiguous().view(torch.uint8).view(torch.bfloat16)
            sc = torch.zeros(R, 64, dtype=torch.bfloat16, device=self.dev)
            sc.view(torch.float32)[:, 0] = x_own.scale.reshape(R).float()
            if self.comm.opt_barriers and name != "p":
                d_out, _, s_out, s_evs = self.ag_pair_async(
                    data, name, ctas_val, sc, "p", ctas_val
                )
            else:
                d_out, _ = self.ag_async(data, name, ctas_val)
                s_out, s_evs = self.ag_async(sc, "p", ctas_val)
            main.wait_event(s_evs[-1])
            scale = s_out.view(torch.float32)[:, 0]
            scale = scale.reshape(T, *x_own.scale.shape[1:]).to(x_own.scale.dtype)
            return QuantizedActivation(
                d_out.view(torch.uint8).view(x_own.data.dtype),
                scale,
                x_own.orig_dtype,
                torch.Size((T, *x_own.orig_shape[1:])),
                x_own.quant_key,
            )
        out, evs = self.ag_async(x_own, name, ctas_val)
        main.wait_event(evs[-1])
        return out


class _Override:
    """Replace a module's forward for the block's duration."""

    def __init__(self, module, forward):
        self.module, self.forward = module, forward

    def __enter__(self):
        self.module.forward = self.forward

    def __exit__(self, *exc):
        del self.module.forward


def _o_proj_rs(sp: _SPState, o_proj, rows: int, result: list):
    """o_proj.forward computing its GEMM chunk by chunk, each chunk's partial
    reduce-scattered beside the next one's GEMM. The attention module returns
    o_proj's output, so it hands back own rows [R, H] of the reduced result."""

    def forward(input_):
        T = input_.shape[0]
        out = sp.rs_pipelined(
            rows,
            o_proj.output_size_per_partition,
            lambda j: o_proj.quant_method.apply(
                o_proj, input_[sp.chunk(j, rows, T)], None
            ),
        )
        result.append(out)
        return (out, None) if o_proj.return_bias else out

    return forward


def _pipelined_bf16_chunks(
    x: torch.Tensor, weight: torch.Tensor, evs: list[torch.cuda.Event], rows: int
) -> torch.Tensor:
    """Wait on each chunk's AG event in order and run `_bf16_mm` (tgemm) per chunk."""
    T = x.shape[0]
    main = torch.cuda.current_stream()
    C = rows // _CHUNKS
    chunks: list[torch.Tensor] = []
    for j, ev in enumerate(evs):
        main.wait_event(ev)
        r = slice(min(j * C, T), min((j + 1) * C, T))
        if r.start < r.stop:
            chunks.append(_bf16_mm(x[r], weight))
    if not chunks:
        return torch.empty((0, weight.shape[0]), dtype=x.dtype, device=x.device)
    if len(chunks) == 1:
        return chunks[0]
    return torch.cat(chunks, dim=0)


def _pipelined_input_proj(linear, evs, rows: int):
    """Forward of the attention's first projection, consuming its all-gathered
    input chunk by chunk as the chunks land via ROCm tuned GEMM."""

    def forward(x):
        out = _pipelined_bf16_chunks(x, linear.weight, evs, rows)
        return (out, None) if linear.return_bias else out

    return forward


def _is_unquantized_bf16_linear(linear: Any) -> bool:
    return (
        linear is not None
        and type(linear.quant_method).__name__ == "UnquantizedLinearMethod"
        and getattr(linear, "bias", None) is None
        and isinstance(getattr(linear, "weight", None), torch.Tensor)
        and linear.weight.dtype == torch.bfloat16
    )


def _input_proj(attn: Any):
    """The KDA input projection when it can consume a chunked all-gather."""
    linear = getattr(attn, "in_proj_qkvgfab", None)
    if not _is_unquantized_bf16_linear(linear) or envs.VLLM_BATCH_INVARIANT:
        return None
    return linear


def _first_rows(x, n: int):
    if isinstance(x, QuantizedActivation):
        if x.data.shape[0] == n:
            return x
        return QuantizedActivation(
            x.data[:n],
            x.scale[:n],
            x.orig_dtype,
            torch.Size((n, *x.orig_shape[1:])),
            x.quant_key,
        )
    return x[:n]


class _NoReduce:
    """A RowParallelLinear without its all-reduce for the block's duration."""

    def __init__(self, linear: Any) -> None:
        self.linear = linear

    def __enter__(self):
        self.linear.reduce_results = False

    def __exit__(self, *exc):
        self.linear.reduce_results = True


def _moe_supported(moe) -> bool:
    from vllm.models.kimi_k3.amd import latent_moe_runner as lmr

    runner = moe.experts
    if runner._quantized_routed_input is None:
        runner._quantized_routed_input = lmr.enable_quantized_routed_input(runner)
    t = runner.routed_output_transform
    return bool(
        runner._quantized_routed_input
        and runner._tail_shardable
        and runner._up_proj_preshard
        and t is not None
        and t.norm is not None
        and moe.shared_experts is not None
        and runner.routed_scaling_factor == 1.0
    )


def _can_fuse_down_up(mlp: Any) -> bool:
    down = mlp.down_proj
    return (
        _is_unquantized_bf16_linear(down)
        and down.weight.ndim == 2
        and not envs.VLLM_BATCH_INVARIANT
    )


def _down_up_weights(
    sp: _SPState, runner: Any, mlp: Any
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
    """Return `(down_up_fused, norm_weight, up_only)` for this rank's MoE tail.

    When `mlp.down_proj` is unquantized BF16 without bias, pre-concatenates
    `[mlp.down_proj.weight, up_proj_cols]` into a single contiguous
    `[H, K_down + cw]` weight (reusing storage on weight reload) and leaves
    `up_only = None` so no redundant `[H, cw]` copy stays resident in HBM.
    """
    t = runner.routed_output_transform
    up_src: torch.Tensor = t.up_proj.weight
    norm_w: torch.Tensor = t.norm.weight
    fuse = _can_fuse_down_up(mlp)
    if fuse:
        down_w: torch.Tensor = mlp.down_proj.weight
        key: tuple[Any, ...] = (
            True,
            down_w.data_ptr(),
            down_w._version,
            up_src.data_ptr(),
            up_src._version,
            norm_w.data_ptr(),
            norm_w._version,
        )
    else:
        key = (
            False,
            up_src.data_ptr(),
            up_src._version,
            norm_w.data_ptr(),
            norm_w._version,
        )
    if getattr(runner, "_k3_sp_tail_key", None) != key:
        full = sp.tp.all_gather(up_src.contiguous(), dim=0)
        cw = full.shape[1] // sp.world
        cols = slice(sp.rank * cw, (sp.rank + 1) * cw)
        up_slice = full[:, cols]
        runner._k3_sp_norm_weight = norm_w[cols].contiguous()
        if fuse:
            down_w = mlp.down_proj.weight
            target_shape = (down_w.shape[0], down_w.shape[1] + cw)
            prev = getattr(runner, "_k3_sp_down_up_weight", None)
            if (
                prev is not None
                and prev.shape == target_shape
                and prev.dtype == down_w.dtype
                and prev.device == down_w.device
            ):
                prev[:, : down_w.shape[1]].copy_(down_w)
                prev[:, down_w.shape[1] :].copy_(up_slice)
            else:
                runner._k3_sp_down_up_weight = torch.cat(
                    [down_w, up_slice], dim=1
                ).contiguous()
            runner._k3_sp_up_proj = None
        else:
            runner._k3_sp_up_proj = up_slice.contiguous()
            runner._k3_sp_down_up_weight = None
        runner._k3_sp_tail_key = key
    return (
        runner._k3_sp_down_up_weight,
        runner._k3_sp_norm_weight,
        runner._k3_sp_up_proj,
    )


def _moe(sp: _SPState, moe, y: torch.Tensor, rows: int) -> torch.Tensor:
    """KimiMoE on own rows y [R, H] -> own rows of its reduced output."""
    from aiter import dtypes
    from aiter.ops.quant import per_1x32_mx_quant_hip

    from vllm.model_executor.layers.linear import ReplicatedLinear

    runner = moe.experts
    proj = runner.routed_input_transform
    R, H = y.shape
    T = R * sp.world
    main = torch.cuda.current_stream()
    ctas_crit = sp._ctas_budget(overlap=False)
    ctas_ovl = sp._ctas_budget(overlap=True)

    # Router, top-k and the routed input projection on own rows; one
    # all-gather carries the MXFP4 latent, its scales and the routing.
    logits, _ = moe.gate(y)
    topk_w, topk_ids = runner.router.select_experts(
        hidden_states=y,
        router_logits=logits,
        topk_indices_dtype=runner._quant_method.topk_indices_dtype,
    )
    lat_own = ReplicatedLinear.forward(proj, y)[0]
    vals, scales = per_1x32_mx_quant_hip(
        lat_own, quant_dtype=dtypes.fp4x2, shuffle=False
    )
    L, k = lat_own.shape[1], topk_ids.shape[1]
    fields = (vals, scales, topk_ids.to(torch.int32), topk_w.to(torch.float32))
    widths = (L // 2, L // 32, 4 * k, 4 * k)  # bytes per row
    packed = torch.empty(
        R, cdiv(sum(widths), 128) * 64, dtype=torch.bfloat16, device=sp.dev
    )
    pb, o = packed.view(torch.uint8), 0
    for t, n in zip(fields, widths):
        pb[:, o : o + n] = t.contiguous().view(torch.uint8).view(R, n)
        o += n
    if sp.comm.opt_barriers:
        # Both `packed` and `y` are already ready: stage both into separate
        # quiescent buffers behind a single barrier, wait only for routing, and
        # let the shared-expert pull continue beside the routed experts.
        # Buffer "r" stays full-width (max_width=None) so aux/final AGs can
        # reuse it without colliding with "x".
        gathered, ev_r, x, ev_x = sp.ag_pair_async(
            packed,
            "r",
            ctas_crit,
            y,
            "x",
            ctas_ovl,
        )
        main.wait_event(ev_r[-1])
    else:
        gathered = sp.ag(packed, "p")
        # The shared experts' input, gathered beside the routed experts.
        x, ev_x = sp.ag_async(y, "x", ctas_ovl)
    gb, o, parts = gathered.view(torch.uint8), 0, []
    for n in widths:
        parts.append(gb[:, o : o + n].contiguous())
        o += n
    vals_all = parts[0].view(dtypes.fp4x2)
    scales_all = parts[1].view(dtypes.fp8_e8m0)
    ids_all = parts[2].view(torch.int32).to(topk_ids.dtype)
    w_all = parts[3].view(torch.float32).to(topk_w.dtype)

    # Routed experts on all tokens through the layer's modular kernel: its
    # Kimi prepare step asks the projection for the quantized input, which is
    # the gathered one.
    runner.routed_experts._ensure_moe_quant_config_init()
    proj.forward_quantized = lambda a1: (vals_all, scales_all)
    proj.min_sharded_tokens = 0
    try:
        lat = runner.routed_experts.forward_modular(
            x=torch.empty(T, H, dtype=y.dtype, device=sp.dev),
            topk_weights=w_all,
            topk_ids=ids_all,
            shared_experts=None,
            shared_experts_input=None,
        )
    finally:
        del proj.forward_quantized
        del proj.min_sharded_tokens
    lat = lat[..., : runner.moe_config.hidden_dim].contiguous()

    mlp = moe.shared_experts
    down_up, norm_w, up = _down_up_weights(sp, runner, mlp)
    cw = lat.shape[1] // sp.world
    lat_cols = torch.empty(T, cw, dtype=torch.bfloat16, device=sp.dev)
    ss_part = torch.empty(T, dtype=torch.float32, device=sp.dev)
    ss = torch.empty(T, dtype=torch.float32, device=sp.dev)

    def latent_rs(lat=lat):
        sp.comm.rs_cols(lat, "p", ctas_crit, out=lat_cols, ss=ss_part)
        sp.comm.allreduce_vec(ss_part, "v", out=ss)

    ev_lat = sp.on_side(latent_rs)
    main.wait_event(ev_x[-1])
    act = mlp.act_fn(mlp.gate_up_proj(x)[0])
    main.wait_event(ev_lat)
    norm = runner.routed_output_transform.norm
    if down_up is not None:
        fused_in = _fused_norm_cols_concat(
            act, lat_cols, ss, norm_w, lat.shape[1], norm.variance_epsilon
        )

        def shared_and_up(j):
            return _bf16_mm(fused_in[sp.chunk(j, rows)], down_up)
    else:
        assert up is not None
        lat_norm = torch.empty_like(lat_cols)
        _norm_cols[(triton.cdiv(T, 8),)](
            lat_cols,
            ss,
            norm_w,
            lat_norm,
            T,
            cw,
            lat.shape[1],
            norm.variance_epsilon,
            BR=8,
            BN=triton.next_power_of_2(cw),
        )

        def shared_and_up(j):
            # Chunk j of the shared experts' down projection (partial: no
            # all-reduce) plus this rank's latent block times its up_proj slice.
            r = sp.chunk(j, rows)
            part = mlp.down_proj.quant_method.apply(mlp.down_proj, act[r], None)
            return part.addmm_(lat_norm[r], up.t())

    out = sp.rs_pipelined(rows, H, shared_and_up)
    # packed, gathered, x and lat were read on the side stream; the waits above
    # ordered those reads before any reuse of their memory.
    del packed, gathered, x, lat
    return out


def _dense_mlp(sp: _SPState, mlp, y, rows: int) -> torch.Tensor:
    x = sp.ag(y)
    with _NoReduce(mlp.down_proj):
        partial = mlp(x)
    return sp.rs_rows(partial, rows)


def _layer(
    sp, lin, layer, positions, prefix_sum, block_residual, prefix_delta, T, rows
):
    """KimiDecoderLayer.forward_attn_residual on own rows."""
    attn_quant_key = (
        layer.self_attn.get_input_quant_key()
        if isinstance(layer.self_attn, (lin.KimiK3DeltaAttention, lin.KimiMLAAttention))
        else None
    )
    x = lin._apply_attn_res(
        prefix_sum,
        block_residual,
        layer.self_attention_res_proj,
        layer.self_attention_res_norm,
        layer.prev_valid_blocks,
        delta=prefix_delta,
        output_norm=layer.input_layernorm,
        block_write_idx=(layer.block_write_idx if layer.is_block_write_layer else -1),
        quant_key=attn_quant_key,
    )
    if layer.is_block_write_layer:
        prefix_sum = None
    attn = layer.self_attn
    in_proj = _input_proj(attn) if not isinstance(x, QuantizedActivation) else None
    override_in: contextlib.AbstractContextManager[Any]
    if in_proj is not None:
        x_all, evs = sp.ag_async(x, "x", chunked=True)
        override_in = _Override(in_proj, _pipelined_input_proj(in_proj, evs, rows))
    else:
        x_all, override_in = _first_rows(sp.ag(x), T), contextlib.nullcontext()
    result: list[torch.Tensor] = []
    with override_in, _Override(attn.o_proj, _o_proj_rs(sp, attn.o_proj, rows, result)):
        layer._run_self_attn(positions, x_all[:T] if in_proj is not None else x_all)
    (hidden,) = result
    del x_all
    if prefix_sum is None:
        prefix_sum, prefix_delta = hidden, None
    else:
        prefix_delta = hidden
    mlp_valid_blocks = layer.prev_valid_blocks + (
        1 if layer.is_block_write_layer else 0
    )
    y = lin._apply_attn_res(
        prefix_sum,
        block_residual,
        layer.mlp_res_proj,
        layer.mlp_res_norm,
        mlp_valid_blocks,
        delta=prefix_delta,
        output_norm=layer.post_attention_layernorm,
        quant_key=(
            layer.mlp.get_input_quant_key()
            if isinstance(layer.mlp, lin.KimiMLP)
            else None
        ),
    )
    if isinstance(layer.mlp, lin.KimiMoE):
        out = _moe(sp, layer.mlp, y, rows)
    else:
        out = _dense_mlp(sp, layer.mlp, y, rows)
    return prefix_sum, block_residual, out


def eligible(
    model: "KimiLinearModel", num_tokens: int, intermediate_tensors, step
) -> bool:
    if (
        not envs.VLLM_K3_SP_PREFILL
        or num_tokens < envs.VLLM_K3_SP_PREFILL_MIN_TOKENS
        or step is not None
        or intermediate_tensors is not None
    ):
        return False
    ok = getattr(model, "_k3_sp_supported", None)
    if ok is None:
        from vllm.distributed import get_pp_group
        from vllm.models.kimi_k3.amd import linear as lin

        ok = (
            model.config.attn_res_block_size is not None
            and get_pp_group().world_size == 1
        )
        for layer in model.layers[model.start_layer : model.end_layer]:
            if ok and isinstance(layer.mlp, lin.KimiMoE):
                ok = _moe_supported(layer.mlp)
        model_any: Any = model
        model_any._k3_sp_supported = ok
        logger.info_once(
            "Kimi-K3 sequence-parallel prefill %s (batches of >= %d tokens).",
            "enabled" if ok else "unsupported by this configuration",
            envs.VLLM_K3_SP_PREFILL_MIN_TOKENS,
            scope="local",
        )
    return ok


def forward(
    model: "KimiLinearModel",
    input_ids: torch.Tensor | None,
    positions: torch.Tensor,
    inputs_embeds: torch.Tensor | None,
):
    """KimiLinearModel.forward (attn-res, single PP rank) with the residual
    stream token-sharded across TP. Returns full-batch outputs like it."""
    global _state
    from vllm.config import get_current_vllm_config
    from vllm.models.kimi_k3.amd import linear as lin

    if inputs_embeds is not None:
        hidden = inputs_embeds
    else:
        assert input_ids is not None
        hidden = model.embed_input_ids(input_ids)
    T, H = hidden.shape
    rows = cdiv(T, _ROW_ALIGN) * _ROW_ALIGN
    if _state is None:
        # Symmetric buffers are collective allocations: this first call must
        # be eager (the profile run's max-size batch), never under capture.
        mnbt = get_current_vllm_config().scheduler_config.max_num_batched_tokens
        _state = _SPState(
            cdiv(max(mnbt, rows), _ROW_ALIGN) * _ROW_ALIGN, max_width=max(7168, H)
        )
    sp = _state
    assert rows <= sp.max_rows, (rows, sp.max_rows)
    R = rows // sp.world
    Cr = R // _CHUNKS
    h = torch.zeros(R, H, dtype=hidden.dtype, device=hidden.device)
    for j, r in enumerate(sp.own_rows(rows)):
        src = hidden[min(r.start, T) : min(r.stop, T)]
        h[j * Cr : j * Cr + src.shape[0]].copy_(src)
    nblocks = cdiv(model.end_layer, model.config.attn_res_block_size)
    residual = h.new_empty(R, nblocks, H)
    prefix_delta = None
    aux = [hidden] if model.start_layer in model.aux_hidden_state_layers else []
    for layer_idx, layer in enumerate(
        model.layers[model.start_layer : model.end_layer], start=model.start_layer
    ):
        h, residual, prefix_delta = _layer(
            sp, lin, layer, positions, h, residual, prefix_delta, T, rows
        )
        if (layer_idx + 1) in model.aux_hidden_state_layers:
            aux.append(sp.ag(h + prefix_delta, "r")[:T])
    out = lin._apply_attn_res(
        h,
        residual,
        model.output_attn_res_proj,
        model.output_attn_res_norm,
        nblocks,
        delta=prefix_delta,
    )
    if lin.akr_final.applied(model):  # compute_logits skips the final norm then
        out = model.norm(out, None)
    final_buf = "x" if model.end_layer in model.aux_hidden_state_layers else "r"
    out = sp.ag(out, final_buf)[:T]
    if aux:
        return out, aux
    return out
