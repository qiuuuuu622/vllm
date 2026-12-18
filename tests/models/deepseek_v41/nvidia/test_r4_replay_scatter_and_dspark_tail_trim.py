# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Round-4 0-ULP prefill copy/compute elimination:

1. `VLLM_DSV41_REPLAY_DIRECT_SCATTER`: direct in-place scatter into
   `DecoderReplayLayers._break_outputs` with previous-row zeroing (eliminating
   per-step full-batch `new_zeros` + 5x `Memcpy DtoD` bursts inside PIECEWISE
   graph breaks).
2. `VLLM_DSPARK_UNIFIED_SWA_TAIL_TRIM`: unified (non-`context_kv_only`)
   DFlash/DSpark prefill context-KV SWA tail-row trimming and direct handoff
   (eliminating 95%+ redundant `torch.cat`, `main_proj`, `hidden_states.copy_`,
   and `context_wkv_proj` work on prefill chunks).
"""

from __future__ import annotations

import base64
import importlib.machinery
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.cpu_test

_REPO_ROOT = Path(__file__).resolve().parents[4]


def _load_modules_for_cpu() -> tuple[Any, Any]:
    class _StubType(type):
        def __getattr__(cls, name: str) -> Any:
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return _StubType(name, (), {})

    class _StubBase(metaclass=_StubType):
        def __init_subclass__(cls, **kwargs: Any) -> None:
            pass

        def __new__(cls, *args: Any, **kwargs: Any) -> Any:
            return object.__new__(cls)

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __class_getitem__(cls, item: Any) -> Any:
            return cls

    def _make_stub(name: str) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__path__ = []  # type: ignore[attr-defined]
        mod.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)

        def _ga(attr: str) -> Any:
            if attr.startswith("__") and attr.endswith("__"):
                raise AttributeError(attr)
            return _StubType(attr, (_StubBase,), {})

        mod.__getattr__ = _ga  # type: ignore[attr-defined]
        return mod

    for _ in range(40):
        try:
            import vllm.v1.worker.gpu.spec_decode.dflash.speculator as dflash_mod

            break
        except ModuleNotFoundError as exc:
            missing = exc.name
            if not missing or missing.startswith("vllm"):
                raise
            parts = missing.split(".")
            for i in range(1, len(parts) + 1):
                sub = ".".join(parts[:i])
                if sub not in sys.modules:
                    sys.modules[sub] = base64 if sub == "pybase64" else _make_stub(sub)
    else:
        raise RuntimeError("Exceeded optional stub limit loading dflash.speculator")

    try:
        import vllm.models.deepseek_v41.decoder_replay_layers as replay_mod
    except ImportError:
        # `vllm/models/deepseek_v41/__init__.py` eagerly imports VL/transformers
        # (requiring compiled scipy). Load `decoder_replay_layers.py` directly on
        # minimal CPU test environments without polluting `sys.modules`.
        mod_path = (
            _REPO_ROOT / "vllm" / "models" / "deepseek_v41" / "decoder_replay_layers.py"
        )
        spec = importlib.util.spec_from_file_location(
            "_r4_decoder_replay_layers_cpu", mod_path
        )
        assert spec is not None and spec.loader is not None
        replay_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(replay_mod)

    return replay_mod, dflash_mod


_replay_mod, _dflash_mod = _load_modules_for_cpu()

import vllm.envs as envs  # noqa: E402
from vllm.envs_compile_factors import (  # noqa: E402
    COMPILE_FACTORS,
    NOT_COMPILE_FACTORS,
)
from vllm.forward_context import ForwardContext  # noqa: E402
from vllm.v1.core.single_type_kv_cache_manager import (  # noqa: E402
    SlidingWindowManager,
)

DecoderReplayLayers = _replay_mod.DecoderReplayLayers
ReplayBatch = _replay_mod.ReplayBatch
DFlashSpeculator = _dflash_mod.DFlashSpeculator

# ---------------------------------------------------------------------------
# 1. Env var registration & compile-factor classification
# ---------------------------------------------------------------------------


def test_r4_env_vars_registered_and_default_off(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("VLLM_DSV41_REPLAY_DIRECT_SCATTER", raising=False)
    monkeypatch.delenv("VLLM_DSPARK_UNIFIED_SWA_TAIL_TRIM", raising=False)
    assert envs.VLLM_DSV41_REPLAY_DIRECT_SCATTER is False
    assert envs.VLLM_DSPARK_UNIFIED_SWA_TAIL_TRIM is False
    assert "VLLM_DSV41_REPLAY_DIRECT_SCATTER" in COMPILE_FACTORS
    assert "VLLM_DSPARK_UNIFIED_SWA_TAIL_TRIM" in NOT_COMPILE_FACTORS

    monkeypatch.setenv("VLLM_DSV41_REPLAY_DIRECT_SCATTER", "1")
    monkeypatch.setenv("VLLM_DSPARK_UNIFIED_SWA_TAIL_TRIM", "1")
    assert envs.VLLM_DSV41_REPLAY_DIRECT_SCATTER is True
    assert envs.VLLM_DSPARK_UNIFIED_SWA_TAIL_TRIM is True


# ---------------------------------------------------------------------------
# 2. DecoderReplayLayers direct break-output scatter
# ---------------------------------------------------------------------------


def _make_replay_outputs(
    num_rows: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mimic DSv4.1 5-tensor replay output: (hidden_states, pre_mix, 3x aux)."""
    gen = torch.Generator().manual_seed(seed)
    hidden = torch.randn((num_rows, 4, 16), generator=gen, dtype=torch.bfloat16)
    pre_mix = torch.randn((num_rows, 4), generator=gen, dtype=torch.float32)
    aux0 = torch.randn((num_rows, 16), generator=gen, dtype=torch.bfloat16)
    aux1 = torch.randn((num_rows, 16), generator=gen, dtype=torch.bfloat16)
    aux2 = torch.randn((num_rows, 16), generator=gen, dtype=torch.bfloat16)
    return hidden, pre_mix, aux0, aux1, aux2


def _make_replay_layers(row_fn: Any) -> DecoderReplayLayers:
    return DecoderReplayLayers(
        window=128,
        run_layers=row_fn,
        write_batch_kv=MagicMock(),
        metadata_prefixes=set(),
        first_swa_prefix="swa",
    )


def _dummy_fc() -> ForwardContext:
    return ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})


def test_replay_direct_scatter_bit_exact_multistep_and_pointer_stability(
    monkeypatch: pytest.MonkeyPatch,
):
    """Multi-step stress test: trimmed -> disjoint -> empty -> dense -> trimmed
    -> untrimmed(shorter) -> trimmed(full). Must match reference bit-for-bit
    while preserving static `_break_outputs` data_ptr addresses."""
    step_outputs: dict[int, tuple[torch.Tensor, ...]] = {}
    current_step = {"id": 0}

    def run_layers(hidden: torch.Tensor, *rest: Any) -> tuple[torch.Tensor, ...]:
        return step_outputs[current_step["id"]]

    ref_layers = _make_replay_layers(run_layers)
    opt_layers = _make_replay_layers(run_layers)

    # Sequence of (num_tokens, rows_or_None)
    # Largest graph (M=2048) runs first, matching PIECEWISE capture order.
    schedule: list[tuple[int, list[int] | None]] = [
        (2048, list(range(1920, 2048))),  # 128 tail rows
        (1024, list(range(0, 16)) + list(range(896, 1024))),  # disjoint 144 rows
        (2048, []),  # empty rows (prefix-only DBO ubatch)
        (1536, list(range(0, 1200))),  # >50% buf_cap -> full-zero clean next
        (2048, [10, 20, 30]),  # sparse after dense
        (2048, list(range(1920, 2048))),  # dirty tail at high indices
        (1024, None),  # untrimmed shorter batch (replay_batch=None)
        (2048, list(range(0, 8))),  # must NOT leak high-index tail from step 5!
    ]

    initial_ptrs: list[int] | None = None

    for step_idx, (num_tokens, row_list) in enumerate(schedule):
        current_step["id"] = step_idx
        n_out = num_tokens if row_list is None else len(row_list)
        step_outputs[step_idx] = _make_replay_outputs(
            max(n_out, 1), seed=100 + step_idx
        )

        x = torch.zeros((num_tokens, 4, 16), dtype=torch.bfloat16)
        for layers in (ref_layers, opt_layers):
            if row_list is None:
                layers.replay_batch = None
            else:
                layers.replay_batch = ReplayBatch(
                    torch.tensor(row_list, dtype=torch.int64), _dummy_fc()
                )

        monkeypatch.setenv("VLLM_DSV41_REPLAY_DIRECT_SCATTER", "0")
        ref_out = ref_layers.run_in_graph_break(ref_layers._run, x)

        monkeypatch.setenv("VLLM_DSV41_REPLAY_DIRECT_SCATTER", "1")
        opt_out = opt_layers.run_in_graph_break(opt_layers._run, x)

        assert opt_layers._break_outputs is not None
        ptrs = [b.data_ptr() for b in opt_layers._break_outputs]
        if initial_ptrs is None:
            initial_ptrs = ptrs
        else:
            assert ptrs == initial_ptrs, f"step {step_idx} reallocated _break_outputs"

        assert len(opt_out) == len(ref_out) == 5
        for k, (o, r) in enumerate(zip(opt_out, ref_out, strict=True)):
            assert o.data_ptr() == opt_layers._break_outputs[k].data_ptr()
            assert o.shape == r.shape
            assert torch.equal(o, r), f"mismatch at step {step_idx} tensor {k}"


def test_replay_direct_scatter_external_reset_and_env_toggle(
    monkeypatch: pytest.MonkeyPatch,
):
    """External `_break_outputs = None` reset (as in `release_inner_cudagraphs`)
    and mid-process 0 -> 1 toggle must remain bit-exact with zero stale data."""
    payload = {"out": _make_replay_outputs(4, seed=7)}

    def run_layers(hidden: torch.Tensor, *rest: Any) -> tuple[torch.Tensor, ...]:
        return payload["out"]

    layers = _make_replay_layers(run_layers)
    x = torch.zeros((64, 4, 16), dtype=torch.bfloat16)

    # First run with DIRECT_SCATTER=0 (allocates empty_like break buffers).
    monkeypatch.setenv("VLLM_DSV41_REPLAY_DIRECT_SCATTER", "0")
    layers.replay_batch = ReplayBatch(
        torch.tensor([60, 61, 62, 63], dtype=torch.int64), _dummy_fc()
    )
    out0 = [t.clone() for t in layers.run_in_graph_break(layers._run, x)]
    assert out0[0][60:64].abs().sum() > 0

    # Toggle to DIRECT_SCATTER=1 on disjoint rows: old rows 60..63 MUST be 0.
    monkeypatch.setenv("VLLM_DSV41_REPLAY_DIRECT_SCATTER", "1")
    payload["out"] = _make_replay_outputs(4, seed=8)
    layers.replay_batch = ReplayBatch(
        torch.tensor([0, 1, 2, 3], dtype=torch.int64), _dummy_fc()
    )
    out1 = layers.run_in_graph_break(layers._run, x)
    assert out1[0][60:64].abs().sum() == 0
    assert torch.equal(out1[0][:4], payload["out"][0])

    # Simulate `release_inner_cudagraphs()` externally clearing `_break_outputs`.
    layers._break_outputs = None
    payload["out"] = _make_replay_outputs(2, seed=9)
    layers.replay_batch = ReplayBatch(
        torch.tensor([10, 20], dtype=torch.int64), _dummy_fc()
    )
    out2 = layers.run_in_graph_break(layers._run, x)
    assert torch.equal(out2[0][torch.tensor([10, 20])], payload["out"][0])
    assert out2[0][:10].abs().sum() == 0
    assert out2[0][11:20].abs().sum() == 0
    assert out2[0][21:].abs().sum() == 0


def test_replay_direct_scatter_run_rows_token_parallel(
    monkeypatch: pytest.MonkeyPatch,
):
    """Token-parallel `run_in_graph_break -> run_rows -> _scatter` path."""
    payload = _make_replay_outputs(8, seed=19)
    layers = _make_replay_layers(lambda *args: payload)
    rows = torch.tensor([50, 51, 52, 53, 120, 121, 122, 123], dtype=torch.int64)
    layers.replay_batch = ReplayBatch(rows, _dummy_fc())
    row_inputs = [torch.zeros((8, 4, 16), dtype=torch.bfloat16)]

    monkeypatch.setenv("VLLM_DSV41_REPLAY_DIRECT_SCATTER", "1")
    out = layers.run_in_graph_break(
        lambda *_s: layers.run_rows(row_inputs, 256), row_inputs[0]
    )
    assert layers._break_outputs is not None
    for k, t in enumerate(out):
        assert t.data_ptr() == layers._break_outputs[k].data_ptr()
        assert torch.equal(t[rows], payload[k])
        mask = torch.ones(256, dtype=torch.bool)
        mask[rows] = False
        assert t[mask].abs().sum() == 0


# ---------------------------------------------------------------------------
# 3. DFlashSpeculator unified prefill SWA tail trimming
# ---------------------------------------------------------------------------


class _FakeDraftModel:
    """Deterministic draft model recording combine/precompute calls and writing
    context K/V into an indexed cache so we can verify 0-ULP cache parity."""

    def __init__(self, in_dim: int, hidden_dim: int, cache_slots: int) -> None:
        gen = torch.Generator().manual_seed(42)
        self.w_combine = torch.randn((in_dim, hidden_dim), generator=gen) * 0.05
        self.w_kv = torch.randn((hidden_dim, 8), generator=gen) * 0.1
        self.kv_caches = [
            torch.full((cache_slots, 8), -999.0, dtype=torch.float32) for _ in range(3)
        ]
        self.combine_row_counts: list[int] = []
        self.precompute_row_counts: list[int] = []

    def combine_hidden_states(self, aux_cat: torch.Tensor) -> torch.Tensor:
        self.combine_row_counts.append(int(aux_cat.shape[0]))
        return (aux_cat.float() @ self.w_combine).to(aux_cat.dtype)

    def precompute_and_store_context_kv(
        self,
        main_x: torch.Tensor,
        positions: torch.Tensor,
        slot_mappings: list[torch.Tensor | None] | torch.Tensor | None = None,
    ) -> None:
        self.precompute_row_counts.append(int(main_x.shape[0]))
        kv = main_x.float() @ self.w_kv + positions.float().unsqueeze(-1) * 0.01
        assert isinstance(slot_mappings, list)
        for cache, slots in zip(self.kv_caches, slot_mappings, strict=True):
            assert slots is not None
            valid = slots >= 0
            if valid.any():
                cache[slots[valid]] = kv[valid]


def _make_dflash_speculator(
    *,
    max_num_reqs: int = 32,
    max_num_tokens: int = 4096,
    hidden_size: int = 16,
    n_aux: int = 3,
    num_spec_steps: int = 6,
    sliding_window: int | None = 128,
    prefix_cacheable: bool = False,
    with_aux_staging: bool = True,
    dtype: torch.dtype = torch.bfloat16,
    cls: type[DFlashSpeculator] = DFlashSpeculator,
) -> tuple[DFlashSpeculator, _FakeDraftModel]:
    spec = cls.__new__(cls)
    spec.context_kv_only = False
    spec.max_num_reqs = max_num_reqs
    spec.max_num_tokens = max_num_tokens
    spec.hidden_size = hidden_size
    spec.dtype = dtype
    spec.num_speculative_steps = num_spec_steps
    spec.num_draft_steps = num_spec_steps
    spec._context_kv_sliding_window = sliding_window
    spec._context_kv_prefix_cacheable = prefix_cacheable
    spec._layer_group_idx = [0, 1, 2]
    spec.hidden_states = torch.full(
        (max_num_tokens, hidden_size), -777.0, dtype=dtype
    )
    aux_rows = max_num_reqs * (num_spec_steps + 1)
    spec._aux_staging = (
        torch.zeros((aux_rows, hidden_size * n_aux), dtype=dtype)
        if with_aux_staging
        else None
    )
    spec._num_rejected = torch.zeros(max_num_reqs, dtype=torch.int32)
    spec.target_input_buffers = SimpleNamespace(
        query_start_loc=torch.zeros(max_num_reqs + 1, dtype=torch.int32)
    )
    spec.context_positions = torch.arange(max_num_tokens, dtype=torch.int64)
    # Unique valid cache slot per token across 3 draft SWA groups.
    spec._context_slot_mappings = torch.stack(
        [torch.arange(max_num_tokens, dtype=torch.int64) for _ in range(3)], dim=0
    )
    model = _FakeDraftModel(
        hidden_size * n_aux, hidden_size, cache_slots=max_num_tokens
    )
    spec.model = model
    return spec, model


def _make_input_batch(query_lens: list[int]) -> SimpleNamespace:
    qsl = np.zeros(len(query_lens) + 1, dtype=np.int32)
    np.cumsum(query_lens, out=qsl[1:])
    return SimpleNamespace(
        num_reqs=len(query_lens),
        num_tokens=int(qsl[-1]),
        query_start_loc_np=qsl,
    )


def test_dspark_unified_tail_trim_graph_replay_single_prefill(
    monkeypatch: pytest.MonkeyPatch,
):
    """Single 3072-token prefill chunk with FULL draft graph (`num_context=7`):
    contiguous slice fast path trims 3065 -> 134 rows, skips `hidden_states.copy_`,
    and produces bit-exact SWA KV cache entries for all trailing window rows."""
    n_tok = 3072
    window = 128
    k_spec = 6
    gen = torch.Generator().manual_seed(11)
    aux = [
        torch.randn((n_tok, 16), generator=gen, dtype=torch.bfloat16) for _ in range(3)
    ]
    last_h = torch.randn((n_tok, 16), generator=gen, dtype=torch.bfloat16)
    num_rej = torch.zeros(1, dtype=torch.int32)
    batch = _make_input_batch([n_tok])

    ref_spec, ref_model = _make_dflash_speculator(
        num_spec_steps=k_spec, sliding_window=window
    )
    opt_spec, opt_model = _make_dflash_speculator(
        num_spec_steps=k_spec, sliding_window=window
    )

    monkeypatch.setenv("VLLM_DSPARK_UNIFIED_SWA_TAIL_TRIM", "0")
    ref_spec._prepare_graph_replay(batch, 1, last_h, aux, num_rej, dummy_run=False)
    # Simulate FULL graph consuming `_aux_staging[:7]`
    ref_spec._prepare_graph_forward(1, attn_metadata=None)

    monkeypatch.setenv("VLLM_DSPARK_UNIFIED_SWA_TAIL_TRIM", "1")
    opt_spec._prepare_graph_replay(batch, 1, last_h, aux, num_rej, dummy_run=False)
    opt_spec._prepare_graph_forward(1, attn_metadata=None)

    # Eager overflow ran on 134 rows (128+6) instead of 3065!
    assert ref_model.combine_row_counts == [n_tok - 7, 7]
    assert opt_model.combine_row_counts == [window + k_spec, 7]
    assert opt_model.precompute_row_counts == [window + k_spec, 7]
    # `hidden_states[7:]` was NEVER touched on the trimmed path (no copy_!).
    assert bool((opt_spec.hidden_states[7:] == -777.0).all())
    # `_aux_staging[:7]` matches identically.
    assert opt_spec._aux_staging is not None and ref_spec._aux_staging is not None
    assert torch.equal(opt_spec._aux_staging[:7], ref_spec._aux_staging[:7])

    # Every slot in the trailing SWA window [n_tok - window : n_tok] is bit-exact!
    tail_slots = slice(n_tok - window, n_tok)
    for c_opt, c_ref in zip(opt_model.kv_caches, ref_model.kv_caches, strict=True):
        assert torch.equal(c_opt[tail_slots], c_ref[tail_slots])
        # Graph prefix [0:7] is also bit-exact.
        assert torch.equal(c_opt[:7], c_ref[:7])


def test_dspark_unified_tail_trim_graph_replay_mixed_multispan(
    monkeypatch: pytest.MonkeyPatch,
):
    """Mixed batch: 2 decode reqs (len=7,7) + 2 long prefill reqs (len=1500,1500).
    Exercises non-contiguous `index_select` multi-span path and verifies bit-exact
    SWA KV parity for ALL 4 requests' active windows."""
    window = 128
    k_spec = 6
    lens = [7, 7, 1500, 1500]
    n_tok = sum(lens)
    num_graph_reqs = 4  # num_context = 4 * 7 = 28
    gen = torch.Generator().manual_seed(22)
    aux = [
        torch.randn((n_tok, 16), generator=gen, dtype=torch.bfloat16) for _ in range(3)
    ]
    last_h = torch.randn((n_tok, 16), generator=gen, dtype=torch.bfloat16)
    num_rej = torch.zeros(4, dtype=torch.int32)
    batch = _make_input_batch(lens)

    ref_spec, ref_model = _make_dflash_speculator(
        num_spec_steps=k_spec, sliding_window=window
    )
    opt_spec, opt_model = _make_dflash_speculator(
        num_spec_steps=k_spec, sliding_window=window
    )

    monkeypatch.setenv("VLLM_DSPARK_UNIFIED_SWA_TAIL_TRIM", "0")
    ref_spec._prepare_graph_replay(
        batch, num_graph_reqs, last_h, aux, num_rej, dummy_run=False
    )
    ref_spec._prepare_graph_forward(num_graph_reqs, attn_metadata=None)

    monkeypatch.setenv("VLLM_DSPARK_UNIFIED_SWA_TAIL_TRIM", "1")
    opt_spec._prepare_graph_replay(
        batch, num_graph_reqs, last_h, aux, num_rej, dummy_run=False
    )
    opt_spec._prepare_graph_forward(num_graph_reqs, attn_metadata=None)

    # Eager overflow processes ONLY 2 * (128 + 6) = 268 rows instead of 2986!
    assert opt_model.combine_row_counts == [2 * (window + k_spec), 28]
    assert ref_model.combine_row_counts == [n_tok - 28, 28]

    # All decode rows [0:14] + trailing window of both prefills are bit-exact!
    active_ranges = [
        slice(0, 14),
        slice(14 + 1500 - window, 14 + 1500),
        slice(n_tok - window, n_tok),
    ]
    for c_opt, c_ref in zip(opt_model.kv_caches, ref_model.kv_caches, strict=True):
        for r in active_ranges:
            assert torch.equal(c_opt[r], c_ref[r])


def test_dspark_unified_tail_trim_store_context_kv_and_no_aux_dtype_cast(
    monkeypatch: pytest.MonkeyPatch,
):
    """`_store_context_kv` (`num_speculative_tokens == 0`) on unified engine
    trims 3072 -> 128 rows; also validates `aux_hidden_states=None` + dtype cast."""
    n_tok = 3072
    window = 128
    gen = torch.Generator().manual_seed(33)
    aux = [
        torch.randn((n_tok, 16), generator=gen, dtype=torch.bfloat16) for _ in range(3)
    ]
    last_h_fp32 = torch.randn((n_tok, 16), generator=gen, dtype=torch.float32)
    batch = _make_input_batch([n_tok])

    # Case 1: with aux_hidden_states
    ref_spec, ref_model = _make_dflash_speculator(sliding_window=window)
    opt_spec, opt_model = _make_dflash_speculator(sliding_window=window)

    monkeypatch.setenv("VLLM_DSPARK_UNIFIED_SWA_TAIL_TRIM", "0")
    ref_spec._store_context_kv(
        n_tok, last_h_fp32, aux, dummy_run=False, input_batch=batch
    )
    monkeypatch.setenv("VLLM_DSPARK_UNIFIED_SWA_TAIL_TRIM", "1")
    opt_spec._store_context_kv(
        n_tok, last_h_fp32, aux, dummy_run=False, input_batch=batch
    )

    assert ref_model.combine_row_counts == [n_tok]
    assert opt_model.combine_row_counts == [window]
    for c_opt, c_ref in zip(opt_model.kv_caches, ref_model.kv_caches, strict=True):
        assert torch.equal(c_opt[n_tok - window : n_tok], c_ref[n_tok - window : n_tok])

    # Case 2: without aux_hidden_states, target fp32 -> draft bf16 cast parity
    ref_spec2, ref_model2 = _make_dflash_speculator(
        sliding_window=window, with_aux_staging=False, dtype=torch.bfloat16
    )
    opt_spec2, opt_model2 = _make_dflash_speculator(
        sliding_window=window, with_aux_staging=False, dtype=torch.bfloat16
    )
    monkeypatch.setenv("VLLM_DSPARK_UNIFIED_SWA_TAIL_TRIM", "0")
    ref_spec2._store_context_kv(
        n_tok, last_h_fp32, None, dummy_run=False, input_batch=batch
    )
    monkeypatch.setenv("VLLM_DSPARK_UNIFIED_SWA_TAIL_TRIM", "1")
    opt_spec2._store_context_kv(
        n_tok, last_h_fp32, None, dummy_run=False, input_batch=batch
    )
    assert opt_model2.precompute_row_counts == [window]
    for c_opt, c_ref in zip(opt_model2.kv_caches, ref_model2.kv_caches, strict=True):
        assert torch.equal(c_opt[n_tok - window : n_tok], c_ref[n_tok - window : n_tok])


def test_dspark_unified_tail_trim_safety_guards(monkeypatch: pytest.MonkeyPatch):
    """Trimming MUST stay off when env=0, prefix_cacheable=True, dummy_run=True,
    is_profile=True, sliding_window=None, or custom prepare_context_anchor."""
    batch = _make_input_batch([2048])

    spec, _ = _make_dflash_speculator(sliding_window=128, prefix_cacheable=False)
    monkeypatch.setenv("VLLM_DSPARK_UNIFIED_SWA_TAIL_TRIM", "0")
    assert spec._can_trim_unified_context_kv(batch, dummy_run=False) is False

    monkeypatch.setenv("VLLM_DSPARK_UNIFIED_SWA_TAIL_TRIM", "1")
    assert spec._can_trim_unified_context_kv(batch, dummy_run=False) is True
    assert spec._can_trim_unified_context_kv(batch, dummy_run=True) is False
    assert (
        spec._can_trim_unified_context_kv(batch, dummy_run=False, is_profile=True)
        is False
    )
    assert spec._can_trim_unified_context_kv(None, dummy_run=False) is False

    # Prefix-cacheable draft SWA group -> must NOT trim!
    spec_pc, _ = _make_dflash_speculator(sliding_window=128, prefix_cacheable=True)
    assert spec_pc._can_trim_unified_context_kv(batch, dummy_run=False) is False

    # Non-sliding-window draft -> must NOT trim!
    spec_full, _ = _make_dflash_speculator(sliding_window=None, prefix_cacheable=False)
    assert spec_full._can_trim_unified_context_kv(batch, dummy_run=False) is False

    # Subclass overriding `prepare_context_anchor` (e.g. LiliCorr) -> must NOT trim!
    class _CustomAnchorSpeculator(DFlashSpeculator):
        def prepare_context_anchor(self, num_reqs, query_start_loc, num_rejected):
            _ = self.hidden_states

    spec_custom, _ = _make_dflash_speculator(
        sliding_window=128, prefix_cacheable=False, cls=_CustomAnchorSpeculator
    )
    assert spec_custom._can_trim_unified_context_kv(batch, dummy_run=False) is False

    # SlidingWindowManager.prefix_cacheable semantics match DSv4.1 bounded_replay.
    bounded_cfg = SimpleNamespace(
        params=SlidingWindowManager.Params(sliding_window=128, bounded_replay=True)
    )
    unbounded_cfg = SimpleNamespace(
        params=SlidingWindowManager.Params(sliding_window=128, bounded_replay=False)
    )
    assert SlidingWindowManager.prefix_cacheable(bounded_cfg) is False
    assert SlidingWindowManager.prefix_cacheable(unbounded_cfg) is True

    # DSparkSpeculator does not override prepare_context_anchor -> eligible!
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    dspark_spec, _ = _make_dflash_speculator(
        sliding_window=128, prefix_cacheable=False, cls=DSparkSpeculator
    )
    assert dspark_spec._can_trim_unified_context_kv(batch, dummy_run=False) is True


def test_dspark_unified_tail_trim_decode_only_and_short_prefill_noop(
    monkeypatch: pytest.MonkeyPatch,
):
    """Decode-only (`num_target_tokens <= num_context`) keeps FULL-graph fast
    path untouched; short prefill (`query_len <= window`) keeps all rows without
    copying through `self.hidden_states`."""
    window = 128
    k_spec = 6
    gen = torch.Generator().manual_seed(55)

    # Decode-only: 4 reqs x 7 tokens = 28 == num_context
    batch_dec = _make_input_batch([7, 7, 7, 7])
    aux_dec = [
        torch.randn((28, 16), generator=gen, dtype=torch.bfloat16) for _ in range(3)
    ]
    last_dec = torch.randn((28, 16), generator=gen, dtype=torch.bfloat16)
    num_rej = torch.zeros(4, dtype=torch.int32)
    spec_dec, model_dec = _make_dflash_speculator(
        num_spec_steps=k_spec, sliding_window=window
    )
    monkeypatch.setenv("VLLM_DSPARK_UNIFIED_SWA_TAIL_TRIM", "1")
    spec_dec._prepare_graph_replay(
        batch_dec, 4, last_dec, aux_dec, num_rej, dummy_run=False
    )
    # Zero eager overflow combine/precompute calls; only `_aux_staging[:28]` staged.
    assert model_dec.combine_row_counts == []
    assert model_dec.precompute_row_counts == []

    # Short prefill: 1 req x 64 tokens (<= window=128), num_context=7
    batch_short = _make_input_batch([64])
    aux_short = [
        torch.randn((64, 16), generator=gen, dtype=torch.bfloat16) for _ in range(3)
    ]
    last_short = torch.randn((64, 16), generator=gen, dtype=torch.bfloat16)
    spec_short, model_short = _make_dflash_speculator(
        num_spec_steps=k_spec, sliding_window=window
    )
    spec_short._prepare_graph_replay(
        batch_short, 1, last_short, aux_short, num_rej[:1], dummy_run=False
    )
    # All overflow rows [7..64) = 57 rows processed directly, no hidden_states copy!
    assert model_short.combine_row_counts == [64 - 7]
    assert bool((spec_short.hidden_states[7:] == -777.0).all())
