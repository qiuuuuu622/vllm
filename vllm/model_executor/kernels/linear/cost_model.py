# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Predicted time of a linear-kernel launch, shared by the tactic selectors.

A tactic of a kernel is one launch of `W` CTAs. Each CTA streams its share of
the operands and the launch finishes when its slowest SM does. The model is

    t = max(bytes / BW_eff, flops / peak) * (1 + tail * (1 / eta - 1))
        + t_wave + t_reduce + t_launch

with the terms below; with `tail = 1` the wave factor is `1 / eta`. `cost`
returns `t * BW`, in DRAM-byte equivalents; the device bandwidth only
converts it to seconds.

Occupancy and waves. A CTA of `threads`, `smem` bytes and `regs` registers per
thread fits `c = min(smem_SM / (smem + reserved), threads_SM / threads,
regs_SM / (regs * threads))` times on an SM. `S = SMs * min(c, slots_per_sm)`
CTAs run at once, so the grid runs in `ceil(W / S)` waves and the slots are
busy a fraction `eta = W / (ceil(W / S) * S)` of the time. `tail` is the share
of the idle slots of the last wave that costs time: 1 when each CTA runs at a
fixed rate (`t / eta`), less when the CTAs of a short last wave draw more
bandwidth each. A grid smaller than one wave has no last-wave loss
(`eta = 1`); it loses bandwidth instead.

Effective bandwidth (Little's law). An SM keeps `depth` pipeline stages of
each resident CTA in flight, and DRAM delivers full bandwidth once the SMs
together keep `saturating_depth` stages each in flight:
`BW_eff = BW * min(1, active * depth / (saturating_depth * SMs))` with
`active = min(W, S)`.

Bytes. `bytes = dram + reread_cost * reread + step_bytes * steps`: the unique
DRAM bytes, the bytes CTAs read again after another CTA brought them on chip
(an L2 hit costs `reread_cost` DRAM bytes while their working set fits in
half the L2, a full DRAM byte otherwise), and `steps` serial pipeline steps
summed over the CTAs, each as costly as streaming `step_bytes`.

Compute. `peak = SMs * clock * flops_per_clock`, the dense rate of the
kernel's MMA instruction per SM and clock, on the SMs the active CTAs occupy.

Waves, split-K and launch. Each wave costs the busiest SM a fill and drain
(`wave_bytes` at its share `BW / SMs` of the bandwidth). A launch that splits
K pays the reduction of its partial sums: a fixed synchronization on one SM
(`split_bytes`), the reducing CTA's reads of the partial sums
(`split_partial_cost` per byte, on one SM), a per-CTA cost `split_cta_bytes`
and a per-output-element cost `split_elem_bytes` per split, machine wide.
`t_launch` is a constant per launch and does not order the tactics of a kernel.

Preferred grid. A kernel may need `grid_min * SMs` CTAs to keep DRAM busy and
pay launch and tail costs above `grid_max * SMs`; tactics outside that range
lose to any inside it.

Hardware numbers come from the device (`device_spec`). The coefficients in
`Calibration` describe how one kernel's pipeline approaches the roofline: they
are properties of the kernel and are calibrated against its measured winners.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TypeVar

import torch

# A CUDA graph node launch with programmatic dependent launch.
LAUNCH_SECONDS = 2e-6

T = TypeVar("T")


@dataclass(frozen=True)
class DeviceSpec:
    """The limits of one GPU the model needs, as the driver reports them."""

    sms: int
    smem_per_sm: int
    smem_per_block: int
    regs_per_sm: int
    threads_per_sm: int
    l2_bytes: int
    # Peak DRAM bandwidth in bytes per second.
    dram_bandwidth: float
    clock_hz: float

    @property
    def smem_reserved(self) -> int:
        """Shared memory the driver keeps per resident CTA."""
        return max(self.smem_per_sm - self.smem_per_block, 0)


@functools.cache
def device_spec(device_index: int) -> DeviceSpec:
    """Query `DeviceSpec` from the CUDA driver (`cudaGetDeviceProperties`)."""
    props = torch.cuda.get_device_properties(device_index)
    # DDR transfers twice per memory clock; the rates are in kHz, the bus in bits.
    dram = 2.0 * props.memory_clock_rate * 1e3 * props.memory_bus_width / 8
    # The properties exist at runtime; torch's type stub does not list them.
    smem_per_block = props.shared_memory_per_block_optin  # type: ignore[attr-defined]
    regs_per_sm = props.regs_per_multiprocessor  # type: ignore[attr-defined]
    return DeviceSpec(
        sms=props.multi_processor_count,
        smem_per_sm=props.shared_memory_per_multiprocessor,
        smem_per_block=smem_per_block,
        regs_per_sm=regs_per_sm,
        threads_per_sm=props.max_threads_per_multi_processor,
        l2_bytes=props.L2_cache_size,
        dram_bandwidth=dram,
        clock_hz=props.clock_rate * 1e3,
    )


@dataclass(frozen=True)
class Launch:
    """One candidate tactic as the resources and traffic of its launch."""

    ctas: int
    threads: int
    smem: int
    dram_bytes: float
    # Registers per thread; 0 when registers do not limit occupancy.
    regs: int = 0
    reread_bytes: float = 0.0
    # Bytes that must stay in L2 for the re-reads to hit.
    reread_working_set: float = 0.0
    steps: float = 0.0
    depth: int = 1
    flops: float = 0.0
    splits: int = 1
    # Output elements; with `splits > 1` each split writes a partial sum.
    out_elems: float = 0.0
    # Bytes of partial sums the reducing CTA reads.
    partial_bytes: float = 0.0


@dataclass(frozen=True)
class Calibration:
    """How one kernel approaches the roofline (module docstring)."""

    tail: float = 1.0
    saturating_depth: float = 1.0
    slots_per_sm: int = 1
    max_ctas_per_sm: int = 32
    reread_cost: float = 1.0
    step_bytes: float = 0.0
    wave_bytes: float = 0.0
    split_bytes: float = 0.0
    split_partial_cost: float = 0.0
    split_cta_bytes: float = 0.0
    split_elem_bytes: float = 0.0
    flops_per_clock: float = math.inf
    # Preferred grid, in CTAs per SM: enough CTAs to keep DRAM busy, few enough
    # that the launch and tail stay small. Grids outside lose to grids inside.
    grid_min: float = 0.0
    grid_max: float = math.inf


# Costs this close are ties (rounding of the model's own arithmetic); a tie
# goes to the earlier candidate.
_TIE = 1e-12


@dataclass(frozen=True)
class Cost:
    """Orders tactics: preferred grid first, then the predicted time."""

    outside_grid: bool
    dram_byte_equivalents: float

    def seconds(self, device: DeviceSpec) -> float:
        return self.dram_byte_equivalents / device.dram_bandwidth + LAUNCH_SECONDS

    def beats(self, other: Cost) -> bool:
        if self.outside_grid != other.outside_grid:
            return other.outside_grid
        return self.dram_byte_equivalents < other.dram_byte_equivalents * (1 - _TIE)


def resident_ctas(device: DeviceSpec, launch: Launch, cap: int) -> int:
    """CTAs of `launch` one SM holds at once."""
    limits = [
        device.smem_per_sm // (launch.smem + device.smem_reserved),
        device.threads_per_sm // launch.threads,
        cap,
    ]
    if launch.regs:
        limits.append(device.regs_per_sm // (launch.regs * launch.threads))
    return min(limits)


def cost(launch: Launch, device: DeviceSpec, cal: Calibration) -> Cost | None:
    """The predicted cost of `launch`, None if a CTA does not fit an SM."""
    if launch.smem > device.smem_per_block:
        return None
    ctas_per_sm = resident_ctas(device, launch, cal.max_ctas_per_sm)
    if ctas_per_sm < 1:
        return None
    sms = device.sms
    slots = sms * min(ctas_per_sm, cal.slots_per_sm)
    waves = -(-launch.ctas // slots)
    active = min(launch.ctas, slots)
    in_flight = max(1.0, cal.saturating_depth * sms / (active * launch.depth))
    tail = 1.0 + cal.tail * (waves * active / launch.ctas - 1.0)
    reread_cost = (
        cal.reread_cost if 2 * launch.reread_working_set <= device.l2_bytes else 1.0
    )
    work = (
        launch.dram_bytes
        + reread_cost * launch.reread_bytes
        + cal.step_bytes * launch.steps
    )
    compute = _flop_bytes(launch, device, cal, active)
    total = max(in_flight * tail * work, compute * tail)
    total += sms * waves * cal.wave_bytes
    if launch.splits > 1:
        total += (
            launch.ctas * cal.split_cta_bytes
            + launch.splits * launch.out_elems * cal.split_elem_bytes
            + sms * (cal.split_bytes + cal.split_partial_cost * launch.partial_bytes)
        )
    grid_min = math.floor(cal.grid_min * sms)
    return Cost(not grid_min <= launch.ctas <= cal.grid_max * sms, total)


def _flop_bytes(
    launch: Launch, device: DeviceSpec, cal: Calibration, active: int
) -> float:
    """`flops / peak` in DRAM-byte equivalents."""
    if not launch.flops or math.isinf(cal.flops_per_clock):
        return 0.0
    busy = min(1.0, active / device.sms)
    peak = device.sms * device.clock_hz * cal.flops_per_clock * busy
    return launch.flops / peak * device.dram_bandwidth


def cheapest(
    candidates: Iterable[tuple[T, Launch]], device: DeviceSpec, cal: Calibration
) -> T | None:
    """The tactic of least cost; ties go to the earlier candidate."""
    best: tuple[Cost, T] | None = None
    for tactic, launch in candidates:
        c = cost(launch, device, cal)
        if c is not None and (best is None or c.beats(best[0])):
            best = (c, tactic)
    return None if best is None else best[1]
