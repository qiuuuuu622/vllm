# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for OnlineAcceptanceEstimator invalid-logit filtering (#68199).

Executes the real kernel functions in `acceptance_estimator.py` through a small
PyTorch CPU interpreter for the Triton subset they use, so NaN/+inf/all-masked
handling, `valid` tracking, and IRLS exclusion are verified without CUDA/Triton.
"""

from functools import reduce
from itertools import product
from types import SimpleNamespace

import pytest
import torch

from vllm.v1.worker.gpu.spec_decode import acceptance_estimator as ae
from vllm.v1.worker.gpu.spec_decode.acceptance_estimator import (
    _MAX_LOG_ODDS,
    OnlineAcceptanceEstimator,
)

MAX_NUM_REQS = 16
NUM_STEPS = 4
VOCAB_SIZE = 2048
VOCAB_BLOCK_SIZE = 4096
MULTI_BLOCK_VOCAB = 2 * VOCAB_BLOCK_SIZE + 1536


class _Ptr:
    """Flat view of a tensor supporting Triton-style pointer arithmetic."""

    def __init__(self, tensor: torch.Tensor, offset: torch.Tensor | int = 0):
        self.base = tensor.reshape(-1)
        self.offset = offset

    def __add__(self, delta):
        return _Ptr(self.base, self.offset + delta)


class _CpuVal:
    """Thin wrapper adding `.to(dtype)` on scalars/tensors to match Triton."""

    def __init__(self, value: torch.Tensor | int | float | bool):
        self.t = value if isinstance(value, torch.Tensor) else torch.tensor(value)

    def to(self, dtype: torch.dtype) -> "_CpuVal":
        return _CpuVal(self.t.to(dtype))

    def _raw(self, other):
        return other.t if isinstance(other, _CpuVal) else other

    def __add__(self, o):
        return _CpuVal(self.t + self._raw(o))

    def __radd__(self, o):
        return _CpuVal(self._raw(o) + self.t)

    def __sub__(self, o):
        return _CpuVal(self.t - self._raw(o))

    def __rsub__(self, o):
        return _CpuVal(self._raw(o) - self.t)

    def __mul__(self, o):
        return _CpuVal(self.t * self._raw(o))

    def __rmul__(self, o):
        return _CpuVal(self._raw(o) * self.t)

    def __truediv__(self, o):
        return _CpuVal(self.t / self._raw(o))

    def __floordiv__(self, o):
        return _CpuVal(torch.div(self.t, self._raw(o), rounding_mode="trunc"))

    def __neg__(self):
        return _CpuVal(-self.t)

    def __lt__(self, o):
        return _CpuVal(self.t < self._raw(o))

    def __le__(self, o):
        return _CpuVal(self.t <= self._raw(o))

    def __gt__(self, o):
        return _CpuVal(self.t > self._raw(o))

    def __ge__(self, o):
        return _CpuVal(self.t >= self._raw(o))

    def __eq__(self, o):  # type: ignore[override]
        return _CpuVal(self.t == self._raw(o))

    def __and__(self, o):
        return _CpuVal(self.t & self._raw(o))

    def __bool__(self):
        return bool(self.t.item())

    def __int__(self):
        return int(self.t.item())


def _as_tensor(x) -> torch.Tensor:
    if isinstance(x, _CpuVal):
        return x.t
    return x if isinstance(x, torch.Tensor) else torch.tensor(x)


def _cpu_triton_env():
    """Build CPU-runnable `(tl_shim, triton_shim)` for acceptance_estimator."""
    pid = [0, 0, 0]

    class _PropagateNan:
        NONE = 0
        ALL = 1

    def _load(ptr, mask=None, other=0):
        base = ptr.base if isinstance(ptr, _Ptr) else ptr.reshape(-1)
        idx = _as_tensor(ptr.offset if isinstance(ptr, _Ptr) else 0).long()
        if mask is None:
            return _CpuVal(base[idx].clone())
        mask_t = _as_tensor(mask).bool()
        out = torch.full(idx.shape, other, dtype=base.dtype)
        valid_idx = idx[mask_t]
        out[mask_t] = base[valid_idx]
        return _CpuVal(out)

    def _store(ptr, val, mask=None):
        base = ptr.base if isinstance(ptr, _Ptr) else ptr.reshape(-1)
        idx = _as_tensor(ptr.offset if isinstance(ptr, _Ptr) else 0).long()
        val_t = _as_tensor(val).to(base.dtype)
        if mask is None:
            base[idx] = val_t
            return
        mask_t = _as_tensor(mask).bool()
        base[idx[mask_t]] = val_t[mask_t]

    def _maximum(a, b, propagate_nan=_PropagateNan.NONE):
        at, bt = _as_tensor(a), _as_tensor(b)
        at, bt = torch.broadcast_tensors(at, bt)
        if propagate_nan == _PropagateNan.ALL:
            return _CpuVal(torch.maximum(at, bt))
        # Triton's default tl.maximum ignores NaN if the other operand is non-NaN.
        a_nan, b_nan = torch.isnan(at), torch.isnan(bt)
        out = torch.maximum(at, bt)
        out = torch.where(a_nan & ~b_nan, bt, out)
        out = torch.where(b_nan & ~a_nan, at, out)
        return _CpuVal(out)

    def _tl_max(x, axis=0, return_indices=False):
        # Match Triton tl.max: drop NaNs unless every entry is NaN.
        xt = _as_tensor(x)
        all_nan = torch.isnan(xt).all(dim=axis)
        cleaned = torch.where(torch.isnan(xt), float("-inf"), xt)
        vals, idx = cleaned.max(dim=axis)
        vals = torch.where(all_nan, float("nan"), vals)
        if return_indices:
            return _CpuVal(vals), _CpuVal(idx)
        return _CpuVal(vals)

    def _tl_reduce(x, axis, combine_fn):
        xt = _as_tensor(x)
        # Fast exact pairwise reduction matching `combine_fn` semantics.
        if combine_fn is ae._max_with_nan:
            has_nan = torch.isnan(xt).any(dim=axis)
            vals = torch.where(has_nan, float("nan"), xt.max(dim=axis).values)
            return _CpuVal(vals)
        items = [_CpuVal(v) for v in xt.unbind(dim=axis)]
        return reduce(combine_fn, items)

    tl_shim = SimpleNamespace(
        int64=torch.int64,
        int32=torch.int32,
        float32=torch.float32,
        PropagateNan=_PropagateNan,
        program_id=lambda axis: _CpuVal(pid[axis]),
        arange=lambda start, end: _CpuVal(torch.arange(start, end, dtype=torch.int64)),
        load=_load,
        store=_store,
        maximum=_maximum,
        minimum=lambda a, b: _CpuVal(torch.minimum(_as_tensor(a), _as_tensor(b))),
        max=_tl_max,
        reduce=_tl_reduce,
        sum=lambda x, axis=0: _CpuVal(_as_tensor(x).sum(dim=axis)),
        exp=lambda x: _CpuVal(torch.exp(_as_tensor(x))),
        log=lambda x: _CpuVal(torch.log(_as_tensor(x))),
        sigmoid=lambda x: _CpuVal(torch.sigmoid(_as_tensor(x))),
        abs=lambda x: _CpuVal(torch.abs(_as_tensor(x))),
        where=lambda c, a, b: _CpuVal(
            torch.where(_as_tensor(c).bool(), _as_tensor(a), _as_tensor(b))
        ),
    )

    def _wrap_kernel(fn):
        raw_fn = getattr(fn, "fn", fn)

        class _Launcher:
            def __getitem__(self, grid):
                dims = grid if isinstance(grid, tuple) else (grid,)

                def _call(*args, **kwargs):
                    kwargs.pop("num_warps", None)
                    wrapped = [
                        _Ptr(a) if isinstance(a, torch.Tensor) else a for a in args
                    ]
                    for coords in product(*(range(int(d)) for d in dims)):
                        pid[0] = coords[0] if len(coords) > 0 else 0
                        pid[1] = coords[1] if len(coords) > 1 else 0
                        pid[2] = coords[2] if len(coords) > 2 else 0
                        raw_fn(*wrapped, **kwargs)

                return _call

        return _Launcher()

    triton_shim = SimpleNamespace(
        cdiv=lambda a, b: (a + b - 1) // b,
        next_power_of_2=lambda n: 1 << (n - 1).bit_length() if n > 0 else 1,
    )
    return tl_shim, triton_shim, _wrap_kernel


@pytest.fixture(autouse=True)
def cpu_triton_kernels(monkeypatch):
    tl_shim, triton_shim, wrap = _cpu_triton_env()
    monkeypatch.setattr(ae, "tl", tl_shim)
    monkeypatch.setattr(ae, "triton", triton_shim)
    monkeypatch.setattr(
        ae, "_max_with_nan", getattr(ae._max_with_nan, "fn", ae._max_with_nan)
    )
    monkeypatch.setattr(
        ae,
        "_max_and_excl_sumexp",
        getattr(ae._max_and_excl_sumexp, "fn", ae._max_and_excl_sumexp),
    )
    monkeypatch.setattr(ae, "_accumulate_kernel", wrap(ae._accumulate_kernel))
    monkeypatch.setattr(ae, "_refit_kernel", wrap(ae._refit_kernel))
    monkeypatch.setattr(
        ae, "_local_max_sumexp_kernel", wrap(ae._local_max_sumexp_kernel)
    )
    monkeypatch.setattr(ae, "_predict_kernel", wrap(ae._predict_kernel))


def _make_estimator() -> OnlineAcceptanceEstimator:
    estimator = OnlineAcceptanceEstimator(MAX_NUM_REQS, NUM_STEPS, torch.device("cpu"))
    estimator.slope.fill_(0.7)
    estimator.intercepts[:] = torch.tensor([1.5, 1.0, 0.5, 0.0])
    return estimator


@pytest.mark.parametrize("vocab_size", [VOCAB_SIZE, MULTI_BLOCK_VOCAB])
@pytest.mark.parametrize("invalid", ["all_masked", "nan", "inf", "overflow"])
def test_cpu_invalid_logits_use_fallback_and_do_not_train(
    vocab_size: int, invalid: str
):
    """Invalid rows replace stale predictions with zero confidence and skip IRLS."""
    estimator = _make_estimator()
    healthy = _make_estimator()
    slots = torch.tensor([7, 2], dtype=torch.int32)
    draft_step = torch.tensor(0, dtype=torch.int32)
    temperature = torch.ones(MAX_NUM_REQS)
    confidence = torch.zeros(MAX_NUM_REQS, NUM_STEPS)
    logits = torch.full((2, vocab_size), float("-inf"))
    logits[0, :2] = 0.0
    logits[1, -1] = 0.0
    estimator.predict(logits, slots, draft_step, confidence, temperature)
    assert estimator.features[slots[1].long(), 0].item() == _MAX_LOG_ODDS
    assert estimator.valid[slots.long(), 0].all()

    logits[1].fill_(float("-inf"))
    if invalid != "all_masked":
        # In the multi-block case, NaN shares block 0 only with -inf.
        logits[1, -1] = 0.0
        logits[1, 0] = {
            "nan": float("nan"),
            "inf": float("inf"),
            "overflow": torch.finfo(torch.float32).max,
        }[invalid]
    if invalid == "overflow":
        temperature[slots[1].long()] = 0.01
    estimator.predict(logits, slots, draft_step, confidence, temperature)

    assert confidence[1, 0].item() == 0.0
    assert estimator.predictions[slots[1].long(), 0].item() == 0.0
    assert estimator.features[slots[1].long(), 0].item() == 0.0
    assert not estimator.valid[slots[1].long(), 0].item()

    healthy.predict(logits[:1], slots[:1], draft_step, confidence, temperature)
    num_sampled = torch.ones(2, dtype=torch.int32)
    num_rejected = torch.ones_like(num_sampled)
    estimator.step(slots, num_sampled, num_rejected)
    healthy.step(slots[:1], num_sampled[:1], num_rejected[:1])
    torch.testing.assert_close(estimator.info, healthy.info, rtol=0, atol=0)
    torch.testing.assert_close(estimator.grad, healthy.grad, rtol=0, atol=0)
    torch.testing.assert_close(estimator.counts, healthy.counts, rtol=0, atol=0)
    assert estimator.counts[0].item() == 1.0

    # Once logits become valid again, the slot resumes training.
    logits[1].fill_(float("-inf"))
    logits[1, :2] = 0.0
    estimator.predict(logits, slots, draft_step, confidence, temperature)
    assert estimator.valid[slots.long(), 0].all()
    estimator.step(slots, num_sampled, num_rejected)
    assert estimator.counts[0].item() == 3.0


@pytest.mark.parametrize("tokens_per_req", [1, NUM_STEPS])
@pytest.mark.parametrize("invalid_step", range(NUM_STEPS))
def test_cpu_invalid_position_leaves_other_positions_in_fit(
    tokens_per_req: int, invalid_step: int
):
    """One invalid draft position is masked alone, leaving neighbors untouched."""
    torch.manual_seed(0)
    slot = torch.tensor([5], dtype=torch.int32)
    temperature = torch.ones(MAX_NUM_REQS)
    logits = torch.randn(NUM_STEPS, VOCAB_SIZE) * 4.0
    corrupted = logits.clone()
    corrupted[invalid_step, 0] = float("nan")

    def predict_all(estimator, batch_logits):
        confidence = torch.zeros(MAX_NUM_REQS, NUM_STEPS)
        if tokens_per_req == NUM_STEPS:
            steps = torch.arange(NUM_STEPS, dtype=torch.int32)
            estimator.predict(
                batch_logits, slot.repeat(NUM_STEPS), steps, confidence, temperature
            )
        else:
            for step in range(NUM_STEPS):
                draft_step = torch.tensor(step, dtype=torch.int32)
                estimator.predict(
                    batch_logits[step : step + 1],
                    slot,
                    draft_step,
                    confidence,
                    temperature,
                )
        return confidence

    estimator = _make_estimator()
    healthy = _make_estimator()
    confidence = predict_all(estimator, corrupted)
    healthy_confidence = predict_all(healthy, logits)

    expected_valid = torch.zeros_like(estimator.valid)
    expected_valid[slot.long()] = True
    expected_valid[slot.long(), invalid_step] = False
    assert torch.equal(estimator.valid, expected_valid)
    others = torch.arange(NUM_STEPS) != invalid_step
    assert confidence[0, invalid_step].item() == 0.0
    torch.testing.assert_close(
        confidence[0, others], healthy_confidence[0, others], rtol=0, atol=0
    )

    num_sampled = torch.full_like(slot, NUM_STEPS)
    num_rejected = torch.ones_like(slot)
    estimator.step(slot, num_sampled, num_rejected)
    healthy.step(slot, num_sampled, num_rejected)
    assert estimator.counts.tolist() == [
        0.0 if step == invalid_step else 1.0 for step in range(NUM_STEPS)
    ]
    assert not estimator.info[invalid_step].any()
    assert not estimator.grad[invalid_step].any()
    torch.testing.assert_close(
        estimator.info[others], healthy.info[others], rtol=0, atol=0
    )
    torch.testing.assert_close(
        estimator.grad[others], healthy.grad[others], rtol=0, atol=0
    )


@pytest.mark.parametrize("max_block", [0, 1, 2])
def test_cpu_one_hot_logits_remain_valid_across_empty_blocks(max_block: int):
    """A zero complement stays valid beside empty or partial vocab blocks."""
    estimator = _make_estimator()
    logits = torch.full((1, MULTI_BLOCK_VOCAB), float("-inf"))
    logits[0, max_block * VOCAB_BLOCK_SIZE + 7] = 0.0
    slot = torch.zeros(1, dtype=torch.int32)
    draft_step = torch.tensor(0, dtype=torch.int32)
    temperature = torch.ones(MAX_NUM_REQS)
    confidence = torch.zeros(MAX_NUM_REQS, NUM_STEPS)

    estimator.predict(logits, slot, draft_step, confidence, temperature)
    assert estimator.features[0, 0].item() == _MAX_LOG_ODDS
    assert estimator.valid[0, 0].item()
    estimator.step(slot, torch.full_like(slot, 2), torch.zeros_like(slot))
    assert estimator.counts[0].item() == 1.0


def test_cpu_predict_skips_padded_rows_without_marking_valid():
    """Cudagraph-padded rows (-1) leave untouched slots invalid and zero."""
    torch.manual_seed(0)
    estimator = _make_estimator()
    slots = torch.tensor([7, 2, 11], dtype=torch.int32)
    idx_mapping = torch.cat([slots, torch.full((4,), -1, dtype=torch.int32)])
    logits = torch.randn(7, VOCAB_SIZE) * 4.0
    confidence = torch.zeros(MAX_NUM_REQS, NUM_STEPS)
    temperature = torch.ones(MAX_NUM_REQS)

    estimator.predict(
        logits, idx_mapping, torch.tensor(1, dtype=torch.int32), confidence, temperature
    )
    live = (slots.long(), torch.full((3,), 1))
    untouched = torch.ones(MAX_NUM_REQS, NUM_STEPS, dtype=torch.bool)
    untouched[live] = False
    assert estimator.valid[live].all()
    assert not estimator.valid[untouched].any()
    assert not confidence[3:].any()
