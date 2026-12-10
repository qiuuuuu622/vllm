# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The shared linear-kernel cost model (`kernels/linear/cost_model.py`)."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.kernels.linear import cost_model
from vllm.model_executor.kernels.linear.cost_model import (
    Calibration,
    DeviceSpec,
    Launch,
    cheapest,
    cost,
)

DEVICE = DeviceSpec(188, 102400, 101376, 65536, 1536, 128 << 20, 1.792e12, 2.43e9)


def test_device_spec_reads_the_driver(monkeypatch):
    props = SimpleNamespace(
        multi_processor_count=188,
        shared_memory_per_multiprocessor=102400,
        shared_memory_per_block_optin=101376,
        regs_per_multiprocessor=65536,
        max_threads_per_multi_processor=1536,
        L2_cache_size=128 << 20,
        memory_clock_rate=14_001_000,  # kHz
        memory_bus_width=512,
        clock_rate=2_430_000,  # kHz
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: props)
    cost_model.device_spec.cache_clear()
    try:
        spec = cost_model.device_spec(0)
    finally:
        cost_model.device_spec.cache_clear()
    assert spec == replace(DEVICE, dram_bandwidth=2 * 14_001_000e3 * 512 / 8)
    assert spec.smem_reserved == 1024


def _per_cta(ctas: int, **kwargs) -> Launch:
    """A launch whose CTAs each stream 1 MiB."""
    return Launch(ctas=ctas, threads=256, smem=1024, dram_bytes=ctas << 20, **kwargs)


def test_last_wave_costs_a_full_wave_at_tail_one():
    one_wave = cost(_per_cta(188), DEVICE, Calibration())
    two_waves = cost(_per_cta(189), DEVICE, Calibration())
    assert one_wave is not None and two_waves is not None
    assert two_waves.dram_byte_equivalents == pytest.approx(
        2 * one_wave.dram_byte_equivalents
    )
    partial = cost(_per_cta(189), DEVICE, Calibration(tail=0.35))
    assert partial is not None
    assert partial.dram_byte_equivalents == pytest.approx(
        (189 << 20) * (1 + 0.35 * (2 * 188 / 189 - 1))
    )


def test_small_grids_lose_bandwidth_until_enough_stages_are_in_flight():
    cal = Calibration(saturating_depth=4)
    full = cost(_per_cta(188, depth=4), DEVICE, cal)
    half = cost(_per_cta(94, depth=4), DEVICE, cal)
    shallow = cost(_per_cta(94, depth=2), DEVICE, cal)
    assert full is not None and half is not None and shallow is not None
    # Half the SMs move half the bytes in the same time; half the depth halves
    # their bandwidth again.
    assert half.dram_byte_equivalents == pytest.approx(full.dram_byte_equivalents)
    assert shallow.dram_byte_equivalents == pytest.approx(4 * (94 << 20), rel=1e-12)


def test_occupancy_limits():
    launch = Launch(ctas=1, threads=256, smem=36 << 10, dram_bytes=1, regs=64)
    # Shared memory with the driver's reserve: two CTAs, not three.
    assert cost_model.resident_ctas(DEVICE, launch, 32) == 2
    assert cost_model.resident_ctas(DEVICE, replace(launch, regs=168), 32) == 1
    assert (
        cost(replace(launch, smem=DEVICE.smem_per_block + 1), DEVICE, Calibration())
        is None
    )


def test_rereads_cost_dram_once_their_working_set_leaves_l2():
    cal = Calibration(reread_cost=0.25)
    in_l2 = _per_cta(188, reread_bytes=1 << 30, reread_working_set=1 << 20)
    spills = replace(in_l2, reread_working_set=DEVICE.l2_bytes)
    small, large = cost(in_l2, DEVICE, cal), cost(spills, DEVICE, cal)
    assert small is not None and large is not None
    assert large.dram_byte_equivalents - small.dram_byte_equivalents == pytest.approx(
        0.75 * (1 << 30)
    )


def test_compute_bound_launches_follow_the_peak():
    cal = Calibration(flops_per_clock=1024)
    flops = 1e15
    c = cost(_per_cta(188, flops=flops), DEVICE, cal)
    assert c is not None
    peak = DEVICE.sms * DEVICE.clock_hz * 1024
    assert c.seconds(DEVICE) == pytest.approx(flops / peak + cost_model.LAUNCH_SECONDS)


def test_cheapest_prefers_the_grid_then_the_cost_then_the_order():
    cal = Calibration(grid_min=1.0, grid_max=4.0)
    candidates = [
        ("small grid", _per_cta(8)),
        ("first", _per_cta(188)),
        ("same cost", _per_cta(188)),
        ("too many", Launch(ctas=1000, threads=256, smem=1024, dram_bytes=1)),
    ]
    assert cheapest(candidates, DEVICE, cal) == "first"
    assert cheapest([], DEVICE, cal) is None
