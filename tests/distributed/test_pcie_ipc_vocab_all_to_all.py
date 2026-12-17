# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for PCIe-IPC vocab all-to-all layout, bounds, and 4+4 topology routing."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm.distributed.device_communicators.pcie_ipc_vocab_all_to_all import (
    PcieIpcVocabAllToAll,
    compute_hier_slab_layout,
    compute_slab_layout,
    decide_vocab_all_to_all_mode,
)


def _make_links(
    sys_fn,
    *,
    host: str = "node0",
    probe_error_rank: int | None = None,
    pair_error: tuple[int, int] | None = None,
    asymmetric: tuple[int, int] | None = None,
) -> list[Any]:
    uuids = [f"GPU-{r:08d}" for r in range(8)]
    out = []
    for r in range(8):
        peer_sys: dict[str, bool] = {}
        pair_errs: dict[str, str] = {}
        for p in range(8):
            if p == r:
                continue
            if pair_error == (r, p):
                pair_errs[uuids[p]] = "nvml error"
                continue
            val = bool(sys_fn(r, p))
            if asymmetric == (r, p):
                val = not val
            peer_sys[uuids[p]] = val
        out.append(
            SimpleNamespace(
                rank=r,
                hostname=host,
                device_uuid=uuids[r],
                peer_system=peer_sys,
                pair_errors=pair_errs,
                probe_error="nvml failed" if probe_error_rank == r else None,
            )
        )
    return out


def test_compute_slab_layout_alignment() -> None:
    slot_bytes = 16 * 1024 * 1024
    done_off, ready_off, total_bytes = compute_slab_layout(8, slot_bytes, 4)
    assert done_off == 2 * slot_bytes
    assert done_off % 256 == 0
    assert ready_off % 128 == 0
    assert total_bytes > ready_off


def test_compute_hier_slab_layout_alignment_and_disjoint_regions() -> None:
    slot_bytes = 16 * 1024 * 1024
    ce_stage_bytes = 16 * 1024 * 1024
    (
        ce_stage_off,
        island_done_off,
        island_ready_off,
        ce_arrived_off,
        ce_consumed_off,
        ce_read_cnt_off,
        total_bytes,
    ) = compute_hier_slab_layout(slot_bytes, ce_stage_bytes, ctas_per_peer=4)

    assert ce_stage_off == 2 * slot_bytes
    assert ce_stage_off % 256 == 0
    assert island_done_off == ce_stage_off + ce_stage_bytes
    assert island_done_off % 256 == 0
    assert island_ready_off - island_done_off == 2 * 4 * 4 * 128
    assert ce_arrived_off - island_ready_off == 2 * 4 * 4 * 128
    assert ce_consumed_off == ce_arrived_off + 128
    assert ce_read_cnt_off == ce_consumed_off + 128
    assert total_bytes == ce_read_cnt_off + 128


def test_decide_mode_tp2_and_tp4_use_flat() -> None:
    for tp in (2, 4):
        mode, _ = decide_vocab_all_to_all_mode(tp, None)
        assert mode == "flat"


def test_decide_mode_tp8_ordered_4plus4_uses_hier() -> None:
    links = _make_links(lambda a, b: (a < 4) != (b < 4))
    mode, reason = decide_vocab_all_to_all_mode(8, links)
    assert mode == "hier_4plus4", reason


def test_decide_mode_tp8_single_socket_no_sys_uses_flat() -> None:
    links = _make_links(lambda _a, _b: False)
    mode, reason = decide_vocab_all_to_all_mode(8, links)
    assert mode == "flat", reason


def test_decide_mode_tp8_scrambled_sys_is_vetoed() -> None:
    # Even/odd alternating sockets across logical ranks -> must disable (SYS veto).
    links = _make_links(lambda a, b: (a % 2) != (b % 2))
    mode, reason = decide_vocab_all_to_all_mode(8, links)
    assert mode == "disabled", reason


def test_decide_mode_tp8_missing_or_failed_probe_is_disabled() -> None:
    assert decide_vocab_all_to_all_mode(8, None)[0] == "disabled"
    assert (
        decide_vocab_all_to_all_mode(
            8, _make_links(lambda a, b: (a < 4) != (b < 4), probe_error_rank=3)
        )[0]
        == "disabled"
    )
    assert (
        decide_vocab_all_to_all_mode(
            8, _make_links(lambda a, b: (a < 4) != (b < 4), pair_error=(0, 4))
        )[0]
        == "disabled"
    )
    assert (
        decide_vocab_all_to_all_mode(
            8, _make_links(lambda a, b: (a < 4) != (b < 4), asymmetric=(1, 5))
        )[0]
        == "disabled"
    )


def _fake_ws(
    *,
    mode: str = "hier_4plus4",
    tp_size: int = 8,
    rank: int = 0,
    slot_bytes: int = 16 * 1024 * 1024,
    ce_stage_bytes: int = 16 * 1024 * 1024,
) -> PcieIpcVocabAllToAll:
    ws = object.__new__(PcieIpcVocabAllToAll)
    ws.disabled = False
    ws.tp_size = tp_size
    ws.rank = rank
    ws.slot_bytes = slot_bytes
    ws.ce_stage_bytes = ce_stage_bytes
    ws.ctas_per_peer = 4
    ws._mode = mode  # type: ignore[assignment]
    ws._cta_gen = torch.zeros(16, dtype=torch.int32)
    ws._device_index = 0
    return ws


def _fake_cuda_tensor(rows: int, width: int, dtype: torch.dtype = torch.bfloat16):
    return SimpleNamespace(
        is_cuda=True,
        dtype=dtype,
        dim=lambda: 2,
        shape=(rows, width),
        device=SimpleNamespace(index=0),
        element_size=lambda: dtype.itemsize,
    )


def test_supports_collective_safe_bounds_unequal_and_zero_splits() -> None:
    # W=16160 BF16 -> row_bytes = 32,320 B
    # slot_bytes = 1 MiB -> max_rows_per_rank = floor(1048576 / (8 * 32320)) = 4
    # ce_stage_bytes = 512 KiB -> max_island_rows = floor(524288 / 32320) = 16
    slot = 1 * 1024 * 1024
    ce = 512 * 1024
    splits_ok = [4, 3, 2, 0, 4, 4, 0, 1]  # island0=9, island1=9, max_row=4
    for r in range(8):
        ws = _fake_ws(mode="hier_4plus4", rank=r, slot_bytes=slot, ce_stage_bytes=ce)
        t = _fake_cuda_tensor(sum(splits_ok), 16160)
        assert ws.supports(t, splits_ok, splits_ok[r]) is True

    # Mismatched num_local_rows rejected
    ws0 = _fake_ws(mode="hier_4plus4", rank=0, slot_bytes=slot, ce_stage_bytes=ce)
    assert ws0.supports(_fake_cuda_tensor(sum(splits_ok), 16160), splits_ok, 3) is False

    # Exceeding slot_bytes on any rank rejected uniformly across ALL ranks
    splits_slot_overflow = [5, 0, 0, 0, 0, 0, 0, 0]
    for r in range(8):
        ws = _fake_ws(mode="hier_4plus4", rank=r, slot_bytes=slot, ce_stage_bytes=ce)
        t = _fake_cuda_tensor(sum(splits_slot_overflow), 16160)
        assert ws.supports(t, splits_slot_overflow, splits_slot_overflow[r]) is False

    # Exceeding ce_stage_bytes on one island rejected uniformly across ALL ranks
    ce_small = 256 * 1024  # holds max 8 rows per island
    splits_ce_overflow = [3, 3, 3, 0, 1, 1, 1, 1]  # island0=9 > 8, max_row=3 <= 4
    for r in range(8):
        ws = _fake_ws(
            mode="hier_4plus4", rank=r, slot_bytes=slot, ce_stage_bytes=ce_small
        )
        t = _fake_cuda_tensor(sum(splits_ce_overflow), 16160)
        assert ws.supports(t, splits_ce_overflow, splits_ce_overflow[r]) is False

    # Unaligned row_bytes or unsupported dtype rejected
    assert (
        ws0.supports(_fake_cuda_tensor(sum(splits_ok), 16161), splits_ok, splits_ok[0])
        is False
    )
    assert (
        ws0.supports(
            _fake_cuda_tensor(sum(splits_ok), 16160, dtype=torch.float32),
            splits_ok,
            splits_ok[0],
        )
        is False
    )


@pytest.mark.parametrize("splits", [[0, 0, 0, 0, 0, 0, 0, 0], [2, 1, 0, 0, 0, 0, 0, 0]])
def test_supports_all_zero_and_sparse_splits(splits: list[int]) -> None:
    for r in range(8):
        ws = _fake_ws(mode="hier_4plus4", rank=r)
        t = _fake_cuda_tensor(sum(splits), 16160)
        assert ws.supports(t, splits, splits[r]) is True
