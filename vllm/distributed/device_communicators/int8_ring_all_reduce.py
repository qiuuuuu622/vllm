# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""INT8 ring all-reduce over CUDA IPC for large messages on PCIe.

Each step of a ring has every rank store into the next rank only. PCIe
fabrics carry that permutation at full rate while many-to-many traffic
(two-shot or all-to-all) collapses. Partial sums and gathered chunks travel
as INT8 with one fp32 scale per group of 64, half the bytes of a bf16 ring;
the reduce-scatter dequantizes, adds and requantizes at every hop, and the
all-gather forwards each chunk unchanged, so every rank returns identical
values. Every thread signals with an idempotent release exchange and spins
with acquire loads on per-program, per-step epoch flags; data regions
alternate by call parity because a rank runs at most one call ahead of its
successor.
"""

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as torch_symm_mem
from torch.distributed import ProcessGroup

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

_GROUP = 64
_BLOCK = 4096
_PROGRAMS = 32
_WARPS = 16


@triton.jit
def _signal(flag, epoch):
    tl.atomic_xchg(flag, epoch, sem="release", scope="sys")


@triton.jit
def _wait(flag, epoch):
    while tl.atomic_add(flag, 0, sem="acquire", scope="sys") < epoch:
        pass


@triton.jit
def _quantize(v, BLOCK: tl.constexpr, G: tl.constexpr):
    g = tl.reshape(v, (BLOCK // G, G))
    amax = tl.maximum(tl.max(tl.abs(g), axis=1), 1e-20)
    q = g * (127.0 / amax)[:, None]
    q = tl.where(q >= 0, tl.floor(q + 0.5), tl.ceil(q - 0.5))
    return tl.reshape(q, (BLOCK,)).to(tl.int8), amax / 127.0


@triton.jit
def _dequantize(q, scale, BLOCK: tl.constexpr, G: tl.constexpr):
    g = tl.reshape(q.to(tl.float32), (BLOCK // G, G)) * scale[:, None]
    return tl.reshape(g, (BLOCK,))


@triton.jit
def _int8_ring_kernel(
    buffers,
    x,
    out,
    chunk,
    epoch,
    data_off,
    rs_scale_off,
    ag_off,
    ag_scale_off,
    flag_off,
    rank: tl.constexpr,
    WORLD: tl.constexpr,
    PROGRAMS: tl.constexpr,
    BLOCK: tl.constexpr,
    G: tl.constexpr,
):
    program = tl.program_id(0)
    ptrs = buffers.to(tl.pointer_type(tl.uint64))
    me = tl.multiple_of(tl.load(ptrs + rank).to(tl.pointer_type(tl.int8)), 16)
    nxt = tl.load(ptrs + (rank + 1) % WORLD).to(tl.pointer_type(tl.int8))
    nxt = tl.multiple_of(nxt, 16)
    my_flags = (me + flag_off).to(tl.pointer_type(tl.int32)) + program
    next_flags = (nxt + flag_off).to(tl.pointer_type(tl.int32)) + program
    groups = chunk // G
    # This program owns elements [lo, hi) of every chunk.
    span = tl.cdiv(chunk, PROGRAMS * BLOCK) * BLOCK
    lo = program * span
    hi = tl.minimum(lo + span, chunk)
    # Reduce-scatter: step s stores the partial of chunk (rank - s) into the
    # next rank's receive slot s.
    for s in tl.static_range(WORLD - 1):
        c = (rank - s + WORLD) % WORLD
        if s > 0:
            _wait(my_flags + (s - 1) * PROGRAMS, epoch)
        for start in range(lo, hi, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            gidx = start // G + tl.arange(0, BLOCK // G)
            v = tl.load(x + c * chunk + offs, offs < hi, 0.0).to(tl.float32)
            if s > 0:
                q = tl.load(me + data_off + (s - 1) * chunk + offs, offs < hi, 0)
                scales = (me + rs_scale_off).to(tl.pointer_type(tl.float32))
                scale = tl.load(scales + (s - 1) * groups + gidx, gidx < hi // G, 0.0)
                v += _dequantize(q, scale, BLOCK, G)
            q, scale = _quantize(v, BLOCK, G)
            tl.store(nxt + data_off + s * chunk + offs, q, offs < hi)
            scales = (nxt + rs_scale_off).to(tl.pointer_type(tl.float32))
            tl.store(scales + s * groups + gidx, scale, gidx < hi // G)
        tl.debug_barrier()
        _signal(next_flags + s * PROGRAMS, epoch)
    # This rank completes chunk (rank + 1), quantizes it once and starts the
    # all-gather with it.
    own = (rank + 1) % WORLD
    _wait(my_flags + (WORLD - 2) * PROGRAMS, epoch)
    for start in range(lo, hi, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        gidx = start // G + tl.arange(0, BLOCK // G)
        q = tl.load(me + data_off + (WORLD - 2) * chunk + offs, offs < hi, 0)
        scales = (me + rs_scale_off).to(tl.pointer_type(tl.float32))
        scale = tl.load(scales + (WORLD - 2) * groups + gidx, gidx < hi // G, 0.0)
        v = tl.load(x + own * chunk + offs, offs < hi, 0.0).to(tl.float32)
        q, scale = _quantize(v + _dequantize(q, scale, BLOCK, G), BLOCK, G)
        for target in tl.static_range(2):
            base = me if target == 0 else nxt
            tl.store(base + ag_off + own * chunk + offs, q, offs < hi)
            scales = (base + ag_scale_off).to(tl.pointer_type(tl.float32))
            tl.store(scales + own * groups + gidx, scale, gidx < hi // G)
    tl.debug_barrier()
    _signal(next_flags + (WORLD - 1) * PROGRAMS, epoch)
    # All-gather: step s forwards chunk (rank + 1 - s), received at step s - 1.
    for s in tl.static_range(1, WORLD - 1):
        c = (rank + 1 - s + WORLD) % WORLD
        _wait(my_flags + (WORLD - 2 + s) * PROGRAMS, epoch)
        for start in range(lo, hi, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            gidx = start // G + tl.arange(0, BLOCK // G)
            q = tl.load(me + ag_off + c * chunk + offs, offs < hi, 0)
            tl.store(nxt + ag_off + c * chunk + offs, q, offs < hi)
            scales = (me + ag_scale_off).to(tl.pointer_type(tl.float32))
            scale = tl.load(scales + c * groups + gidx, gidx < hi // G, 0.0)
            next_scales = (nxt + ag_scale_off).to(tl.pointer_type(tl.float32))
            tl.store(next_scales + c * groups + gidx, scale, gidx < hi // G)
        tl.debug_barrier()
        _signal(next_flags + (WORLD - 1 + s) * PROGRAMS, epoch)
    _wait(my_flags + (2 * WORLD - 3) * PROGRAMS, epoch)
    for c in tl.static_range(WORLD):
        for start in range(lo, hi, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            gidx = start // G + tl.arange(0, BLOCK // G)
            q = tl.load(me + ag_off + c * chunk + offs, offs < hi, 0)
            scales = (me + ag_scale_off).to(tl.pointer_type(tl.float32))
            scale = tl.load(scales + c * groups + gidx, gidx < hi // G, 0.0)
            value = _dequantize(q, scale, BLOCK, G).to(tl.bfloat16)
            tl.store(out + c * chunk + offs, value, offs < hi)


class Int8RingAllReduce:
    """INT8 ring all-reduce for bf16 messages of at least `min_bytes`."""

    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device,
        min_bytes: int,
        max_bytes: int,
    ):
        self.disabled = True
        self.world_size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.min_bytes = min_bytes
        self.max_numel = max_bytes // 2
        chunk = self.max_numel // self.world_size
        # Per call parity: receive slots and scales, then gather slots and scales.
        self.rs_scale_off = (self.world_size - 1) * chunk
        self.ag_off = self.rs_scale_off + (self.world_size - 1) * chunk // _GROUP * 4
        self.ag_scale_off = self.ag_off + self.world_size * chunk
        self.parity = self.ag_scale_off + self.world_size * chunk // _GROUP * 4
        self.flag_off = 2 * self.parity
        size = self.flag_off + (2 * self.world_size - 2) * _PROGRAMS * 4
        self.epoch = 0
        try:
            self.buffer = torch_symm_mem.empty(
                (size,), dtype=torch.uint8, device=device
            )
            self.buffer.zero_()
            self.handle = torch_symm_mem.rendezvous(self.buffer, group.group_name)
        except RuntimeError as error:
            logger.warning("INT8 ring all-reduce unavailable: %s", error)
            return
        self.disabled = False

    def should_use(self, inp: torch.Tensor) -> bool:
        n = inp.numel()
        return (
            not self.disabled
            and inp.dtype == torch.bfloat16
            and inp.is_contiguous()
            and self.min_bytes <= n * 2
            and n <= self.max_numel
            and n % (self.world_size * _GROUP) == 0
        )

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(inp)
        self.epoch += 1
        parity = (self.epoch % 2) * self.parity
        _int8_ring_kernel[(_PROGRAMS,)](
            self.handle.buffer_ptrs_dev,
            inp,
            out,
            inp.numel() // self.world_size,
            self.epoch,
            parity,
            parity + self.rs_scale_off,
            parity + self.ag_off,
            parity + self.ag_scale_off,
            self.flag_off,
            rank=self.rank,
            WORLD=self.world_size,
            PROGRAMS=_PROGRAMS,
            BLOCK=_BLOCK,
            G=_GROUP,
            num_warps=_WARPS,
        )
        return out
