# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for bounded MADV_COLLAPSE and Engram THP startup behavior."""

from __future__ import annotations

import ctypes
import errno
import logging
import mmap
import types

import pytest
import torch
from torch import nn

import vllm.envs as envs
from vllm.model_executor.model_loader import weight_snapshot, weight_snapshot_key
from vllm.utils import host_memory

HUGE_PAGE = 2 << 20


class _FakeClock:
    def __init__(self, step_s: float = 0.0) -> None:
        self.now = 100.0
        self.step_s = step_s

    def monotonic(self) -> float:
        return self.now

    def advance(self, seconds: float | None = None) -> None:
        self.now += self.step_s if seconds is None else seconds


class _FakeLibc:
    def __init__(
        self,
        *,
        is_bad_page=None,
        err: int = errno.ENOMEM,
        clock: _FakeClock | None = None,
        per_call_s: float = 0.0,
    ) -> None:
        self.calls: list[tuple[int, int, int]] = []
        self._is_bad_page = is_bad_page
        self._err = err
        self._clock = clock
        self._per_call_s = per_call_s

        def _madvise(addr: int, length: int, advice: int) -> int:
            self.calls.append((addr, length, advice))
            if advice != host_memory.MADV_COLLAPSE:
                return 0
            if self._clock is not None and self._per_call_s > 0:
                self._clock.advance(self._per_call_s)
            if self._is_bad_page is not None:
                for page in range(addr, addr + length, HUGE_PAGE):
                    if self._is_bad_page(page):
                        ctypes.set_errno(self._err)
                        return -1
            return 0

        self.madvise = _madvise


def _patch_collapse_env(
    monkeypatch: pytest.MonkeyPatch,
    fake_libc: _FakeLibc,
    clock: _FakeClock | None = None,
) -> None:
    monkeypatch.setattr(host_memory, "huge_page_bytes", lambda: HUGE_PAGE)
    monkeypatch.setattr(host_memory.ctypes, "CDLL", lambda *a, **kw: fake_libc)
    if clock is not None:
        monkeypatch.setattr(host_memory.time, "monotonic", clock.monotonic)


def test_collapse_huge_pages_healthy_completes_full_range(
    monkeypatch: pytest.MonkeyPatch, caplog_vllm: pytest.LogCaptureFixture
) -> None:
    fake_libc = _FakeLibc()
    _patch_collapse_env(monkeypatch, fake_libc)

    base = HUGE_PAGE * 64
    total = 256 << 20  # 4 x 64 MiB default chunks
    with caplog_vllm.at_level(logging.WARNING, logger=host_memory.__name__):
        huge, span = host_memory.collapse_huge_pages(base, total)

    assert (huge, span) == (total, total)
    assert len(fake_libc.calls) == 4
    assert all(advice == host_memory.MADV_COLLAPSE for _, _, advice in fake_libc.calls)
    assert not caplog_vllm.records


def test_collapse_huge_pages_sparse_bad_pages_do_not_abort(
    monkeypatch: pytest.MonkeyPatch, caplog_vllm: pytest.LogCaptureFixture
) -> None:
    base = HUGE_PAGE * 64
    chunk = 64 << 20
    total = chunk * 4  # 256 MiB = 128 huge pages
    bad_pages = {base + chunk * i + HUGE_PAGE * 5 for i in range(4)}

    fake_libc = _FakeLibc(is_bad_page=lambda p: p in bad_pages, err=errno.ENOMEM)
    _patch_collapse_env(monkeypatch, fake_libc)

    with caplog_vllm.at_level(logging.WARNING, logger=host_memory.__name__):
        huge, span = host_memory.collapse_huge_pages(base, total, chunk_bytes=chunk)

    assert (huge, span) == (total - len(bad_pages) * HUGE_PAGE, total)
    assert all(advice == host_memory.MADV_COLLAPSE for _, _, advice in fake_libc.calls)
    assert not caplog_vllm.records


@pytest.mark.parametrize("err", [errno.ENOMEM, errno.EAGAIN, errno.EBUSY])
def test_collapse_huge_pages_aborts_on_consecutive_failures(
    monkeypatch: pytest.MonkeyPatch, caplog_vllm: pytest.LogCaptureFixture, err: int
) -> None:
    base = HUGE_PAGE * 64
    total = 512 << 20  # 256 huge pages

    fake_libc = _FakeLibc(is_bad_page=lambda _p: True, err=err)
    _patch_collapse_env(monkeypatch, fake_libc)

    with caplog_vllm.at_level(logging.WARNING, logger=host_memory.__name__):
        huge, span = host_memory.collapse_huge_pages(
            base, total, max_consecutive_failures=8
        )

    assert (huge, span) == (0, total)
    collapse_calls = [c for c in fake_libc.calls if c[2] == host_memory.MADV_COLLAPSE]
    leaf_calls = [c for c in collapse_calls if c[1] == HUGE_PAGE]
    assert len(leaf_calls) == 8
    assert len(collapse_calls) < 40
    madv_hugepage = getattr(mmap, "MADV_HUGEPAGE", None)
    if madv_hugepage is not None:
        assert fake_libc.calls[-1] == (base, total, madv_hugepage)
    assert any(
        "consecutive huge-page failures" in r.message for r in caplog_vllm.records
    )


def test_collapse_huge_pages_aborts_on_low_yield_after_healthy_prefix(
    monkeypatch: pytest.MonkeyPatch, caplog_vllm: pytest.LogCaptureFixture
) -> None:
    base = HUGE_PAGE * 64
    chunk = 64 << 20
    healthy_prefix = chunk * 2  # 128 MiB clean prefix
    fragmented_tail = chunk * 8  # 512 MiB (256 pages), ~12.5% huge checkerboard
    total = healthy_prefix + fragmented_tail

    def is_bad_page(page: int) -> bool:
        if page < base + healthy_prefix:
            return False
        idx = (page - (base + healthy_prefix)) // HUGE_PAGE
        # 1 in 8 pages succeeds (~12.5% yield), so consecutive failures <= 7.
        return idx % 8 != 0

    fake_libc = _FakeLibc(is_bad_page=is_bad_page, err=errno.ENOMEM)
    _patch_collapse_env(monkeypatch, fake_libc)

    with caplog_vllm.at_level(logging.WARNING, logger=host_memory.__name__):
        huge, span = host_memory.collapse_huge_pages(
            base,
            total,
            chunk_bytes=chunk,
            max_consecutive_failures=16,
            min_yield=0.5,
            min_failed_pages_for_yield=32,
        )

    assert span == total
    # Collapsed the full healthy prefix plus only a small slice of the fragmented tail.
    assert healthy_prefix <= huge < healthy_prefix + chunk * 3
    madv_hugepage = getattr(mmap, "MADV_HUGEPAGE", None)
    if madv_hugepage is not None:
        assert fake_libc.calls[-1] == (base, total, madv_hugepage)
    assert any("low collapse yield" in r.message for r in caplog_vllm.records)


def test_collapse_huge_pages_aborts_on_time_budget_and_zero_timeout(
    monkeypatch: pytest.MonkeyPatch, caplog_vllm: pytest.LogCaptureFixture
) -> None:
    base = HUGE_PAGE * 64
    total = 512 << 20
    clock = _FakeClock()

    # Slow failing madvise syscalls: 1.5s each with a 3.0s env budget.
    fake_libc = _FakeLibc(
        is_bad_page=lambda _p: True,
        err=errno.ENOMEM,
        clock=clock,
        per_call_s=1.5,
    )
    _patch_collapse_env(monkeypatch, fake_libc, clock)
    monkeypatch.setenv("VLLM_ENGRAM_THP_COLLAPSE_TIMEOUT_S", "3.0")

    with caplog_vllm.at_level(logging.WARNING, logger=host_memory.__name__):
        huge, span = host_memory.collapse_huge_pages(
            base,
            total,
            max_consecutive_failures=None,
            min_yield=None,
        )

    assert (huge, span) == (0, total)
    collapse_calls = [c for c in fake_libc.calls if c[2] == host_memory.MADV_COLLAPSE]
    assert len(collapse_calls) == 2
    madv_hugepage = getattr(mmap, "MADV_HUGEPAGE", None)
    if madv_hugepage is not None:
        assert fake_libc.calls[-1] == (base, total, madv_hugepage)
    assert any("time budget" in r.message for r in caplog_vllm.records)

    # timeout_s=0 skips synchronous MADV_COLLAPSE completely and advises MADV_HUGEPAGE.
    fake_libc.calls.clear()
    monkeypatch.setenv("VLLM_ENGRAM_THP_COLLAPSE_TIMEOUT_S", "0")
    huge, span = host_memory.collapse_huge_pages(base, total)
    assert (huge, span) == (0, total)
    assert not [c for c in fake_libc.calls if c[2] == host_memory.MADV_COLLAPSE]
    if madv_hugepage is not None:
        assert fake_libc.calls == [(base, total, madv_hugepage)]


def test_collapse_huge_pages_fatal_errno_mid_bisection_stops_immediately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = HUGE_PAGE * 64
    total = 128 << 20  # 2 chunks
    call_count = 0

    class _FatalOnSecondLibc:
        def __init__(self) -> None:
            def _madvise(addr: int, length: int, advice: int) -> int:
                nonlocal call_count
                call_count += 1
                if call_count == 1:
                    ctypes.set_errno(errno.ENOMEM)
                    return -1
                ctypes.set_errno(errno.ENOSYS)
                return -1

            self.madvise = _madvise

    monkeypatch.setattr(host_memory, "huge_page_bytes", lambda: HUGE_PAGE)
    monkeypatch.setattr(
        host_memory.ctypes, "CDLL", lambda *a, **kw: _FatalOnSecondLibc()
    )

    huge, span = host_memory.collapse_huge_pages(base, total)
    assert (huge, span) == (0, total)
    assert call_count == 2


def test_engram_collapse_huge_pages_retry_control(
    monkeypatch: pytest.MonkeyPatch, caplog_vllm: pytest.LogCaptureFixture
) -> None:
    import vllm.models.deepseek_v41.common.engram as engram_mod
    from vllm.models.deepseek_v41.common.engram import ParallelEngramEmbedding

    emb = object.__new__(ParallelEngramEmbedding)
    nn.Module.__init__(emb)
    emb.cpu_offload = True
    emb._shared_memory = None
    emb._packed = torch.zeros(4096, dtype=torch.uint8)

    events: list[str] = []

    def _fake_collapse(_addr: int, nbytes: int) -> tuple[int, int]:
        events.append("collapse")
        return nbytes, nbytes

    monkeypatch.setattr(engram_mod, "unpin_tensor", lambda _t: events.append("unpin"))
    monkeypatch.setattr(engram_mod, "pin_tensor", lambda _t: events.append("pin"))
    monkeypatch.setattr(engram_mod, "collapse_huge_pages", _fake_collapse)

    # 1. Weight-snapshot restore (retry=False) on fragmented pre-pin table must
    #    not unpin/re-collapse/re-pin, while still flagging small pages & warning.
    emb._huge_page_coverage = (400, 4096)
    with caplog_vllm.at_level(logging.WARNING, logger=engram_mod.__name__):
        emb.collapse_huge_pages(retry=False)
    assert events == []
    assert emb._small_host_pages is True
    assert emb._uses_small_host_pages is True
    assert any(
        "host memory is too fragmented" in r.message for r in caplog_vllm.records
    )

    # 2. Cold load (retry=True) with >=90% coverage already achieved skips retry.
    events.clear()
    emb._huge_page_coverage = (3800, 4096)
    emb.collapse_huge_pages(retry=True)
    assert events == []
    assert emb._small_host_pages is False

    # 3. Cold load (retry=True) with <90% coverage unpins, retries, and re-pins.
    events.clear()
    emb._huge_page_coverage = (400, 4096)
    emb.collapse_huge_pages(retry=True)
    assert events == ["unpin", "collapse", "pin"]
    assert emb._huge_page_coverage == (4096, 4096)
    assert emb._small_host_pages is False


def test_dsv41_process_weights_skips_engram_retry_on_snapshot_restore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm.models.deepseek_v41.nvidia.model as dsv41_model_mod

    lm = object.__new__(dsv41_model_mod.DeepseekV41LLMForCausalLM)
    nn.Module.__init__(lm)

    retry_args: list[bool] = []
    drop_calls: list[tuple[object, ...]] = []

    fake_embed = types.SimpleNamespace(
        collapse_huge_pages=lambda *, retry=True: retry_args.append(retry)
    )
    fake_layer = types.SimpleNamespace(
        engram=types.SimpleNamespace(embed_tokens=fake_embed)
    )
    lm.model = types.SimpleNamespace(
        finalize_mhc_broadcast_weights=lambda: None,
        vllm_config=types.SimpleNamespace(
            engram_config=types.SimpleNamespace(use_thp=True),
            model_config=types.SimpleNamespace(
                model="/fake/model", model_weights=None, revision=None
            ),
            load_config=types.SimpleNamespace(download_dir=None),
        ),
        layers=[fake_layer],
        start_layer=0,
        end_layer=1,
    )
    monkeypatch.setattr(
        dsv41_model_mod,
        "drop_checkpoint_cache",
        lambda *args, **kwargs: drop_calls.append(args),
    )
    monkeypatch.setattr(dsv41_model_mod, "shared_dspark_checkpoint", lambda _cfg: None)

    # Snapshot restore skips checkpoint eviction and sets retry=False.
    with weight_snapshot.weight_snapshot_restore_context():
        lm.process_weights_after_loading()
    assert drop_calls == []
    assert retry_args == [False]

    # Normal cold load evicts checkpoint cache and sets retry=True.
    retry_args.clear()
    lm.process_weights_after_loading()
    assert len(drop_calls) == 1
    assert retry_args == [True]


def test_thp_collapse_timeout_env_is_orthogonal_to_caches() -> None:
    assert "VLLM_ENGRAM_THP_COLLAPSE_TIMEOUT_S" not in envs.compile_factors()
    assert weight_snapshot_key._is_orthogonal_runtime_env(
        "VLLM_ENGRAM_THP_COLLAPSE_TIMEOUT_S"
    )


@pytest.mark.parametrize(
    ("use_thp", "fail_madvise"),
    [
        (False, False),
        (True, False),
        (True, True),
    ],
)
def test_dp_shared_engram_shm_best_effort_madv_hugepage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    caplog_vllm: pytest.LogCaptureFixture,
    use_thp: bool,
    fail_madvise: bool,
) -> None:
    """`DPSharedEngramStorage.share_shm_file` applies best-effort MADV_HUGEPAGE
    on Linux when `use_thp=True` and falls back cleanly on OSError."""
    import vllm.models.deepseek_v41.common.engram as engram_mod

    madvise_calls: list[int] = []
    real_mmap = mmap.mmap
    madv_hugepage = getattr(mmap, "MADV_HUGEPAGE", 14)

    class _TrackedMmap(real_mmap):
        def madvise(self, option: int, *args, **kwargs):  # type: ignore[override]
            madvise_calls.append(option)
            if fail_madvise:
                raise OSError(errno.EINVAL, "THP unsupported on tmpfs")
            return None

    class _FakeGroup:
        rank_in_group = 0

        def broadcast_object(self, obj):
            return obj

    fake_cudart = types.SimpleNamespace(
        cudaHostRegister=lambda _ptr, _nbytes, _flags: types.SimpleNamespace(value=0),
        cudaHostUnregister=lambda _ptr: types.SimpleNamespace(value=0),
    )

    monkeypatch.setattr(engram_mod, "SHM_PATH", str(tmp_path))
    monkeypatch.setattr(engram_mod, "_shm_shortfall", lambda _n: None)
    monkeypatch.setattr(engram_mod, "gather_errors", lambda _g, err: err or "")
    monkeypatch.setattr(engram_mod, "_allow_any_numa_node", lambda _p, _n: None)
    monkeypatch.setattr(engram_mod.sys, "platform", "linux")
    monkeypatch.setattr(engram_mod.mmap, "mmap", _TrackedMmap)
    monkeypatch.setattr(engram_mod.mmap, "MADV_HUGEPAGE", madv_hugepage, raising=False)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: fake_cudart)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    monkeypatch.setattr(engram_mod, "get_accelerator_view_from_cpu_tensor", lambda t: t)

    with caplog_vllm.at_level(logging.WARNING, logger=engram_mod.__name__):
        host, gpu, backing = engram_mod.DPSharedEngramStorage.share_shm_file(
            4096, _FakeGroup(), use_thp=use_thp
        )
    backing.close()
    assert host.numel() == 4096
    assert gpu.numel() == 4096

    if use_thp:
        assert madvise_calls == [madv_hugepage]
    else:
        assert madvise_calls == []
    if fail_madvise:
        assert any("MADV_HUGEPAGE failed" in r.message for r in caplog_vllm.records)
    else:
        assert not caplog_vllm.records
