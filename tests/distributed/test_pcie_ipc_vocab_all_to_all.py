# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for PCIe-IPC vocab all-to-all layout, bounds, and 4+4 topology routing."""

from __future__ import annotations

import importlib.util
import inspect
import sys
import types
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist


def _install_cuda_cutlass_stubs_if_missing() -> None:
    """Allow pure-CPU unit tests to import `pcie_ipc_vocab_all_to_all` on hosts
    without `cuda-python` or `cutlass` (no-op on CUDA Linux environments)."""
    if importlib.util.find_spec("cuda") is None:
        cuda_pkg = types.ModuleType("cuda")
        bindings_pkg = types.ModuleType("cuda.bindings")
        driver_mod = types.ModuleType("cuda.bindings.driver")
        driver_mod.CUstream = lambda x=0: x  # type: ignore[attr-defined]
        driver_mod.CUdeviceptr = lambda x=0: x  # type: ignore[attr-defined]
        driver_mod.CUresult = SimpleNamespace(CUDA_SUCCESS=0)  # type: ignore[attr-defined]
        driver_mod.CUstreamWriteValue_flags = SimpleNamespace(  # type: ignore[attr-defined]
            CU_STREAM_WRITE_VALUE_DEFAULT=0,
        )
        driver_mod.CUstreamWaitValue_flags = SimpleNamespace(  # type: ignore[attr-defined]
            CU_STREAM_WAIT_VALUE_GEQ=1,
            CU_STREAM_WAIT_VALUE_FLUSH=1 << 30,
        )
        driver_mod.CUdevice_attribute = SimpleNamespace(  # type: ignore[attr-defined]
            CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES=101,
        )
        bindings_pkg.driver = driver_mod  # type: ignore[attr-defined]
        cuda_pkg.bindings = bindings_pkg  # type: ignore[attr-defined]
        sys.modules["cuda"] = cuda_pkg
        sys.modules["cuda.bindings"] = bindings_pkg
        sys.modules["cuda.bindings.driver"] = driver_mod

    if importlib.util.find_spec("cutlass") is None:
        cutlass_pkg = types.ModuleType("cutlass")
        cutlass_pkg.Int32 = int  # type: ignore[attr-defined]
        cutlass_pkg.Int64 = int  # type: ignore[attr-defined]
        cutlass_pkg.Uint32 = int  # type: ignore[attr-defined]
        cute_mod = types.ModuleType("cutlass.cute")
        cute_mod.jit = lambda fn: fn  # type: ignore[attr-defined]
        cute_mod.kernel = lambda fn: fn  # type: ignore[attr-defined]
        cute_runtime = types.ModuleType("cutlass.cute.runtime")
        cute_runtime.make_fake_stream = lambda: 0  # type: ignore[attr-defined]
        mlir_pkg = types.ModuleType("cutlass._mlir")
        dialects_mod = types.ModuleType("cutlass._mlir.dialects")
        dialects_mod.llvm = SimpleNamespace()  # type: ignore[attr-defined]
        dsl_mod = types.ModuleType("cutlass.cutlass_dsl")
        dsl_mod.T = SimpleNamespace()  # type: ignore[attr-defined]
        dsl_mod.dsl_user_op = lambda fn: fn  # type: ignore[attr-defined]
        cutlass_pkg.cute = cute_mod  # type: ignore[attr-defined]
        sys.modules["cutlass"] = cutlass_pkg
        sys.modules["cutlass.cute"] = cute_mod
        sys.modules["cutlass.cute.runtime"] = cute_runtime
        sys.modules["cutlass._mlir"] = mlir_pkg
        sys.modules["cutlass._mlir.dialects"] = dialects_mod
        sys.modules["cutlass.cutlass_dsl"] = dsl_mod


_install_cuda_cutlass_stubs_if_missing()

from vllm.distributed.device_communicators import (  # noqa: E402
    pcie_ipc_vocab_all_to_all as vocab_a2a,
)
from vllm.distributed.device_communicators.pcie_ipc_vocab_all_to_all import (  # noqa: E402
    HierStage2LandKernel,
    HierStage2RelayKernel,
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


def test_no_redundant_fence_sys_before_st_release_sys() -> None:
    """`st.release.sys.global.u32` already provides system-scope release
    ordering on SM80+/SM120; verify no redundant `fence.acq_rel.sys;` PTX remains."""
    src = inspect.getsource(vocab_a2a)
    assert "fence.acq_rel.sys;" not in src
    assert "_fence_sys" not in src
    assert "st.release.sys.global.u32" in src


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, True),
        ("", True),
        ("1", True),
        ("full", True),
        ("true", True),
        ("0", False),
        ("false", False),
        ("off", False),
        ("no", False),
    ],
)
def test_vocab_stream_memops_env_parsing(
    monkeypatch: pytest.MonkeyPatch, raw: str | None, expected: bool
) -> None:
    if raw is None:
        monkeypatch.delenv("B12X_PCIE_DMA_STREAM_MEMOPS", raising=False)
    else:
        monkeypatch.setenv("B12X_PCIE_DMA_STREAM_MEMOPS", raw)
    assert vocab_a2a._vocab_stream_memops_requested() is expected


def test_resolve_vocab_stream_memops_env_disable_and_collective_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Explicit env disable skips probing completely.
    monkeypatch.setenv("B12X_PCIE_DMA_STREAM_MEMOPS", "0")
    monkeypatch.setattr(
        vocab_a2a,
        "_probe_local_stream_memops",
        lambda _dev: (_ for _ in ()).throw(AssertionError("should not probe")),
    )
    assert vocab_a2a._resolve_vocab_stream_memops(object(), 0, None, 100, 200) == (
        False,
        False,
    )

    monkeypatch.delenv("B12X_PCIE_DMA_STREAM_MEMOPS", raising=False)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 8)

    # 2. If any rank fails local probe, collective fallback disables memops.
    monkeypatch.setattr(
        vocab_a2a, "_probe_local_stream_memops", lambda _dev: (True, False)
    )

    def _gather_local_fail(out_list, obj, group=None):
        out_list[:] = [(True, False)] * 7 + [(False, False)]

    monkeypatch.setattr(dist, "all_gather_object", _gather_local_fail)
    assert vocab_a2a._resolve_vocab_stream_memops(object(), 0, None, 100, 200) == (
        False,
        False,
    )

    # 3. Local probe passes on all ranks, remote IPC probe fails -> fallback.
    def _gather_local_ok(out_list, obj, group=None):
        out_list[:] = [(True, False)] * 8

    monkeypatch.setattr(dist, "all_gather_object", _gather_local_ok)
    monkeypatch.setattr(
        vocab_a2a, "_probe_remote_ipc_stream_memops", lambda *_a, **_kw: False
    )
    assert vocab_a2a._resolve_vocab_stream_memops(object(), 0, None, 100, 200) == (
        False,
        False,
    )

    # 4. Both local and remote IPC probes pass -> enabled!
    monkeypatch.setattr(
        vocab_a2a, "_probe_remote_ipc_stream_memops", lambda *_a, **_kw: True
    )
    assert vocab_a2a._resolve_vocab_stream_memops(object(), 0, None, 100, 200) == (
        True,
        False,
    )


@pytest.mark.parametrize("use_memops", [True, False])
@pytest.mark.parametrize("remote_rows_nonzero", [True, False])
def test_hier_4plus4_launch_sequence_memops_and_sm_fallback(
    monkeypatch: pytest.MonkeyPatch,
    use_memops: bool,
    remote_rows_nonzero: bool,
) -> None:
    """Verify exact stream/event ordering, zero SM sync kernels in memops mode,
    clean SM kernel fallback when memops disabled, and Stage 2 relay + land split."""
    events: list[tuple[Any, ...]] = []

    class _FakeEvent:
        def __init__(self, name: str) -> None:
            self.name = name

        def record(self, stream: Any) -> None:
            events.append(("record", self.name, stream.name))

    class _FakeStream:
        def __init__(self, name: str, sid: int) -> None:
            self.name = name
            self.cuda_stream = sid

        def wait_event(self, ev: _FakeEvent) -> None:
            events.append(("wait_event", self.name, ev.name))

    main_stream = _FakeStream("main", 101)
    copy_stream = _FakeStream("copy", 202)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev=None: main_stream)

    monkeypatch.setattr(
        vocab_a2a,
        "_stream_wait_value32",
        lambda stream, addr, val, *, flush=False: events.append(
            ("memop_wait", stream, addr, val, flush)
        ),
    )
    monkeypatch.setattr(
        vocab_a2a,
        "_stream_write_value32",
        lambda stream, addr, val: events.append(("memop_write", stream, addr, val)),
    )

    ce_wait_fn = Mock(side_effect=lambda *a: events.append(("ce_wait_sm", a[0], a[2])))
    ce_sig_fn = Mock(side_effect=lambda *a: events.append(("ce_sig_sm", a[0], a[2])))
    stage1_fn = Mock(side_effect=lambda *a: events.append(("stage1", a[-1])))
    stage2_relay_fn = Mock(
        side_effect=lambda *a: events.append(("stage2_relay", a[-1]))
    )
    stage2_land_fn = Mock(side_effect=lambda *a: events.append(("stage2_land", a[-1])))

    monkeypatch.setattr(
        vocab_a2a,
        "_compiled_hier_kernels",
        lambda dev, slot, ce, ctas, land_ctas, memops: (
            None if memops else ce_wait_fn,
            None if memops else ce_sig_fn,
            stage1_fn,
            stage2_relay_fn,
            stage2_land_fn,
        ),
    )

    ws = _fake_ws(mode="hier_4plus4", rank=1)
    ws.landing_ctas_per_peer = 32
    ws._use_stream_memops = use_memops
    ws._stream_memops_flush = False
    ws._land_cnt = torch.zeros(4 * 32, dtype=torch.int32)
    ws._ce_wait_gen = None if use_memops else torch.zeros(1, dtype=torch.int32)
    ws._ce_send_gen = None if use_memops else torch.zeros(1, dtype=torch.int32)
    ws._copy_stream = copy_stream  # type: ignore[assignment]
    ws._input_ready = _FakeEvent("input_ready")  # type: ignore[assignment]
    ws._copy_done = _FakeEvent("copy_done")  # type: ignore[assignment]
    ws._peer_ptrs = [0x1000_0000 * (r + 1) for r in range(8)]
    offsets = compute_hier_slab_layout(
        ws.slot_bytes, ws.ce_stage_bytes, ws.ctas_per_peer
    )
    ws._hier_offsets = offsets[:6]
    ws._cudart = SimpleNamespace(
        cudaMemcpyAsync=lambda dst, src, nbytes, stream: events.append(
            ("memcpy", dst.value, nbytes, stream.value)
        )
    )

    splits = (
        [2, 3, 1, 0, 4, 2, 1, 1] if remote_rows_nonzero else [2, 3, 1, 0, 0, 0, 0, 0]
    )
    src = torch.zeros((sum(splits), 16), dtype=torch.bfloat16)
    out = torch.empty((splits[1], 8 * 16), dtype=torch.bfloat16)
    row_bytes = 16 * 2

    res = ws._all_to_all_hier_4plus4(src, out, splits, splits[1], row_bytes)
    assert res is out

    ce_stage_off, _, _, ce_arrived_off, ce_consumed_off, _ = ws._hier_offsets
    local_base = ws._peer_ptrs[1]
    partner_base = ws._peer_ptrs[5]  # 1 ^ 4

    expected: list[tuple[Any, ...]] = [
        ("record", "input_ready", "main"),
        ("wait_event", "copy", "input_ready"),
    ]
    if use_memops:
        expected.append(("memop_wait", 202, local_base + ce_consumed_off, 1, False))
        expected.append(("memop_write", 202, local_base + ce_consumed_off, 0))
    else:
        expected.append(("ce_wait_sm", local_base + ce_consumed_off, 202))
    if remote_rows_nonzero:
        expected.append(("memcpy", partner_base + ce_stage_off, 8 * row_bytes, 202))
    if use_memops:
        expected.append(("memop_write", 202, partner_base + ce_arrived_off, 1))
    else:
        expected.append(("ce_sig_sm", partner_base + ce_arrived_off, 202))
    expected.extend(
        [
            ("record", "copy_done", "copy"),
            ("stage1", 101),
            ("wait_event", "main", "copy_done"),
        ]
    )
    if use_memops:
        expected.append(("memop_wait", 101, local_base + ce_arrived_off, 1, False))
        expected.append(("memop_write", 101, local_base + ce_arrived_off, 0))
    expected.extend(
        [
            ("stage2_relay", 101),
            ("stage2_land", 101),
        ]
    )
    assert events == expected
    if use_memops:
        ce_wait_fn.assert_not_called()
        ce_sig_fn.assert_not_called()
    else:
        ce_wait_fn.assert_called_once()
        ce_sig_fn.assert_called_once()


def test_stage2_landing_grid_config_and_tiling_bijection() -> None:
    """Verify `HierStage2LandKernel` widens landing grid to 96 CTAs by default,
    rejects non-power-of-two configs, and covers every `(col, row, vec4)` cell
    exactly once across all edge-case shapes (including `num_local_rows=0`)."""
    slot = 16 * 1024 * 1024
    relay = HierStage2RelayKernel(slot, slot, ctas_per_peer=4, use_stream_memops=True)
    assert relay.total_ctas == 16
    assert relay.use_stream_memops is True

    land = HierStage2LandKernel(slot, slot, ctas_per_peer=4)
    assert land.landing_ctas_per_peer == 32
    assert land.total_ctas == 96
    assert land.v_ctas == 4
    assert land.r_ctas == 8

    with pytest.raises(AssertionError):
        HierStage2LandKernel(slot, slot, ctas_per_peer=4, landing_ctas_per_peer=12)

    # Exact simulation of HierStage2LandKernel block/thread coordinate mapping.
    threads = vocab_a2a._THREADS
    for landing_ctas in (1, 4, 32):
        k = HierStage2LandKernel(
            slot, slot, ctas_per_peer=4, landing_ctas_per_peer=landing_ctas
        )
        for my_rank in (0, 3, 5):
            local_rank = my_rank & 3
            island_base = my_rank & 4
            partner = my_rank ^ 4
            expected_cols = {c for c in range(8) if c not in (my_rank, partner)}
            for num_local_rows, vec4_per_row in (
                (0, 2020),
                (1, 1),
                (1, 2020),
                (7, 1024),
                (8, 2020),
                (9, 2420),
                (17, 500),
            ):
                touched: dict[tuple[int, int, int], int] = {}
                peer_retire_hits: dict[int, int] = {}
                v_stride = k.v_ctas * threads
                n_v_iters = (vec4_per_row + v_stride - 1) // v_stride
                n_r_iters = (num_local_rows + k.r_ctas - 1) // k.r_ctas
                for cta_id in range(k.total_ctas):
                    peer_step = 1 + cta_id // k.landing_ctas_per_peer
                    lsub = cta_id % k.landing_ctas_per_peer
                    v_sub = lsub & (k.v_ctas - 1)
                    r_sub = lsub // k.v_ctas
                    dst_local = (local_rank + peer_step) & 3
                    dst = island_base + dst_local
                    dst_partner = dst ^ 4
                    peer_retire_hits[dst_local] = peer_retire_hits.get(dst_local, 0) + 1
                    for r_it in range(n_r_iters):
                        row = r_it * k.r_ctas + r_sub
                        if row < num_local_rows:
                            for it in range(n_v_iters):
                                v_lo = it * v_stride + v_sub * threads
                                v_hi = min(v_lo + threads, vec4_per_row)
                                for v in range(v_lo, v_hi):
                                    for col in (dst, dst_partner):
                                        key = (col, row, v)
                                        touched[key] = touched.get(key, 0) + 1
                expected_cells = len(expected_cols) * num_local_rows * vec4_per_row
                assert len(touched) == expected_cells
                assert all(cnt == 1 for cnt in touched.values())
                assert set(peer_retire_hits.keys()) == {
                    p for p in range(4) if p != local_rank
                }
                assert all(
                    cnt == k.landing_ctas_per_peer for cnt in peer_retire_hits.values()
                )
