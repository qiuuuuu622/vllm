# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Decode safe micro-chunked prefill CUDA Graph support on
DeepSeek-V4.1 (`FULL_AND_PIECEWISE` opt-in while preserving `FULL_DECODE_ONLY`
default behavior)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm.config.compilation import CompilationConfig, CUDAGraphMode
from vllm.models.deepseek_v41.nvidia import (
    decoder_replay_cudagraph as replay_cg_mod,
)
from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
from vllm.v1.worker.gpu.model_states.default import DefaultModelState


def _make_model_state(
    *,
    max_num_reqs: int = 8,
    window: int = 128,
    trim_threshold: int = 768,
    skip_tail_min_remaining: int = 256,
    piecewise_prefill: bool = True,
) -> DeepseekV41ModelState:
    state = object.__new__(DeepseekV41ModelState)
    state.max_num_reqs = max_num_reqs
    state.max_num_tokens = 1024
    state.pcp_size = 1
    state.device = torch.device("cpu")
    state.vllm_config = SimpleNamespace(
        is_dsv41_encoder_only_prefill=False,
        parallel_config=SimpleNamespace(data_parallel_size=1),
        aux_output_config=SimpleNamespace(enable_return_routed_experts=False),
    )
    state._boundary_cache = None
    state._piecewise_prefill = piecewise_prefill
    state._skip_tail_min_remaining = skip_tail_min_remaining
    state._replay_start_np = np.zeros(max_num_reqs, dtype=np.int32)
    state._boundary_replay_end_np = np.zeros(max_num_reqs, dtype=np.int32)
    state._keeps_rows_np = np.zeros(max_num_reqs, dtype=np.bool_)
    state._trimmed_replay_np = np.zeros(max_num_reqs, dtype=np.bool_)
    state.replay_cudagraphs = []
    state.boundary_encoder_cudagraphs = []
    state.boundary_decoder_cudagraphs = []
    state._replay_attn_groups = None
    state._encoder_prefix_attn_groups = None
    state._boundary_decoder_attn_groups = None
    state.decoder_replay_layers = SimpleNamespace(
        window=window,
        trim_threshold=trim_threshold,
        graph_uses_replay_batch=lambda n: n >= trim_threshold,
        set_replay_batch=lambda batch, ubatch_idx=0: None,
        _break_outputs=None,
    )
    return state


def test_micro_chunk_untrimmed_stays_piecewise_and_trimmed_runs_eager() -> None:
    """Under FULL_AND_PIECEWISE with small micro-chunks (< trim_threshold),
    chunk 1 runs untrimmed inside PIECEWISE so chunk 2+ stay on PIECEWISE.
    If chunk 1 actually trimmed replay rows, chunk 2+ still force eager."""
    state = _make_model_state(
        window=128, trim_threshold=768, skip_tail_min_remaining=256
    )

    prefill_len = np.array([1024], dtype=np.int32)
    is_prefilling = np.array([True], dtype=np.bool_)
    idx_mapping = np.array([0], dtype=np.int32)

    # Chunk 1 (0..256): untrimmed PIECEWISE(256 < 768) -> _prepare_replay_batch
    # returns early without marking _trimmed_replay_np.
    assert not state.requires_eager(
        prefill_len,
        np.array([0], dtype=np.int32),
        is_prefilling,
        256,
        idx_mapping,
    )
    chunk1_batch = SimpleNamespace(
        num_reqs=1,
        num_tokens_after_padding=256,
        is_prefilling_np=is_prefilling,
        idx_mapping_np=idx_mapping,
        query_start_loc_np=np.array([0, 256], dtype=np.int32),
        seq_lens_cpu_upper_bound=torch.tensor([256], dtype=torch.int32),
        prefill_len_np=prefill_len,
        num_computed_prefill_tokens_np=np.array([0], dtype=np.int32),
        pcp=None,
    )
    state._prepare_replay_batch(
        chunk1_batch,  # type: ignore[arg-type]
        CUDAGraphMode.PIECEWISE,
        (),
        torch.empty((1, 256), dtype=torch.int64),
        [],
        SimpleNamespace(),  # type: ignore[arg-type]
        torch.zeros(1, dtype=torch.int32),
    )
    assert not state._trimmed_replay_np[0]

    # Chunk 2 (256..512): since chunk 1 wrote full SWA KV, stays PIECEWISE.
    assert not state.requires_eager(
        prefill_len,
        np.array([256], dtype=np.int32),
        is_prefilling,
        256,
        idx_mapping,
    )

    # Now simulate a request (slot 1) whose chunk 1 ran Eager and trimmed rows.
    idx_mapping_1 = np.array([1], dtype=np.int32)
    eager_chunk1 = SimpleNamespace(
        num_reqs=1,
        num_tokens_after_padding=256,
        is_prefilling_np=is_prefilling,
        idx_mapping_np=idx_mapping_1,
        query_start_loc_np=np.array([0, 256], dtype=np.int32),
        seq_lens_cpu_upper_bound=torch.tensor([256], dtype=torch.int32),
        prefill_len_np=prefill_len,
        num_computed_prefill_tokens_np=np.array([0], dtype=np.int32),
        pcp=None,
    )

    # Stub the downstream replay-batch buffer copy after trimming check.
    class _StopAfterMark(RuntimeError):
        pass

    state._replay_batch_buffers = [SimpleNamespace()]  # type: ignore[list-item]
    state._kept_input_batch = lambda *a, **kw: (_ for _ in ()).throw(_StopAfterMark())  # type: ignore[method-assign]
    with pytest.raises(_StopAfterMark):
        state._prepare_replay_batch(
            eager_chunk1,  # type: ignore[arg-type]
            CUDAGraphMode.NONE,
            (),
            torch.empty((1, 256), dtype=torch.int64),
            [],
            SimpleNamespace(),  # type: ignore[arg-type]
            torch.zeros(1, dtype=torch.int32),
        )
    assert state._trimmed_replay_np[1]

    # Chunk 2 for slot 1 MUST force eager when num_tokens < trim_threshold.
    assert state.requires_eager(
        prefill_len,
        np.array([256], dtype=np.int32),
        is_prefilling,
        256,
        idx_mapping_1,
    )

    # Reusing slot 1 for a new request resets _trimmed_replay_np[1] to False.
    new_req = SimpleNamespace(
        req_id="req-reused",
        prompt_token_ids=[1, 2, 3],
        sampling_params=None,
        mm_features=[],
        replay_start=0,
        boundary_replay_end=0,
    )
    state._trimmed_replay_np[1] = True
    orig_super_add = DefaultModelState.add_request
    try:
        DefaultModelState.add_request = lambda self, idx, data: None  # type: ignore[method-assign]
        state.add_request(1, new_req)  # type: ignore[arg-type]
    finally:
        DefaultModelState.add_request = orig_super_add  # type: ignore[method-assign]
    assert not state._trimmed_replay_np[1]


def test_cudagraph_dispatch_full_decode_only_vs_opt_in_full_and_piecewise() -> None:
    """Default FULL_DECODE_ONLY keeps mixed micro-chunk prefill on NONE while
    opt-in FULL_AND_PIECEWISE keeps pure decode 100% on FULL and routes mixed
    micro-chunk prefill to PIECEWISE."""

    def _make_manager(mode: CUDAGraphMode) -> CudaGraphManager:
        comp = CompilationConfig(
            cudagraph_mode=mode,
            cudagraph_capture_sizes=[4, 8, 64, 256, 512],
            max_cudagraph_capture_size=512,
        )
        comp.decode_cudagraph_capture_request_sizes = [4, 8]
        comp.prefill_cudagraph_capture_token_sizes = (
            [8, 64, 256, 512] if mode.has_piecewise_cudagraphs() else []
        )
        mgr = object.__new__(CudaGraphManager)
        mgr.vllm_config = SimpleNamespace(
            compilation_config=comp,
            model_config=SimpleNamespace(max_model_len=4096),
            parallel_config=SimpleNamespace(tensor_parallel_size=1),
            scheduler_config=SimpleNamespace(max_num_seqs=8),
        )
        mgr.decode_request_sizes = None
        mgr.max_num_reqs = 8
        mgr.compilation_config = comp
        mgr.cudagraph_mode = mode
        mgr.decode_max_reqs = {1: 8}
        mgr.decode_query_len = 1
        mgr.varlen_decode = False
        mgr.ubatch_runner = None
        mgr.lora_capture_cases = [0]
        mgr._lora_dispatch_map = {}
        mgr._max_lora_case = 0
        mgr._candidates = {}
        mgr._decode_descs = {}
        mgr._capture_descs = {}
        mgr._init_candidates()
        mgr._graphs_captured = True
        return mgr

    default_mgr = _make_manager(CUDAGraphMode.FULL_DECODE_ONLY)
    assert (
        default_mgr.dispatch(
            num_reqs=4, num_tokens=4, uniform_token_count=1, num_active_loras=0
        ).cg_mode
        == CUDAGraphMode.FULL
    )
    assert (
        default_mgr.dispatch(
            num_reqs=5,
            num_tokens=260,
            uniform_token_count=None,
            num_active_loras=0,
            max_query_len=None,
        ).cg_mode
        == CUDAGraphMode.NONE
    )

    opt_in_mgr = _make_manager(CUDAGraphMode.FULL_AND_PIECEWISE)
    # Pure decode stays 100% on FULL.
    decode_desc = opt_in_mgr.dispatch(
        num_reqs=4, num_tokens=4, uniform_token_count=1, num_active_loras=0
    )
    assert decode_desc.cg_mode == CUDAGraphMode.FULL
    assert decode_desc.num_tokens == 4
    # Mixed micro-chunk prefill (e.g. 4 decode + 256-tok prefill chunk) hits PIECEWISE.
    mixed_desc = opt_in_mgr.dispatch(
        num_reqs=5,
        num_tokens=260,
        uniform_token_count=None,
        num_active_loras=0,
        max_query_len=None,
    )
    assert mixed_desc.cg_mode == CUDAGraphMode.PIECEWISE
    assert mixed_desc.num_tokens == 512


def test_release_inner_cudagraphs_and_replay_pool_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """release_inner_cudagraphs drops replay_cudagraphs and _break_outputs;
    DecoderReplayCudaGraphManager releases only its own wrapper and refreshes
    its graph pool before capture."""
    state = _make_model_state()
    replay_cg = MagicMock()
    enc_cg = MagicMock()
    dec_cg = MagicMock()
    state.replay_cudagraphs = [replay_cg]
    state.boundary_encoder_cudagraphs = [enc_cg]
    state.boundary_decoder_cudagraphs = [dec_cg]
    state.decoder_replay_layers._break_outputs = (torch.zeros(1),)  # type: ignore[union-attr]
    state._replay_attn_groups = ([], [])

    state.release_inner_cudagraphs()
    replay_cg.release_graphs.assert_called_once()
    enc_cg.release_graphs.assert_called_once()
    dec_cg.release_graphs.assert_called_once()
    assert state.decoder_replay_layers._break_outputs is None  # type: ignore[union-attr]
    assert state._replay_attn_groups is None

    # Verify DecoderReplayCudaGraphManager.release_graphs is isolated and
    # capture_replay_graphs refreshes pool & breakable_cg_runner.graph_pool.
    mgr = object.__new__(replay_cg_mod.DecoderReplayCudaGraphManager)
    mgr.graphs = {object(): object()}  # type: ignore[dict-item]
    mgr._warmed_full_regimes = {object()}  # type: ignore[assignment]
    mgr._graphs_captured = True
    mgr.cudagraph_mode = CUDAGraphMode.PIECEWISE
    mgr.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.PIECEWISE)
    )
    mgr.layers = SimpleNamespace(
        has_early_aux=lambda: False,
        get_replay_batch=lambda _ub: None,
        set_replay_batch=lambda _b, _ub: None,
    )
    mgr.ubatch_idx = 0
    mgr.pool = "stale-pool"
    mgr.breakable_cg_runner = SimpleNamespace(
        clear_graphs=MagicMock(),
        graph_pool="stale-pool",
    )
    warmed = {64, 128}
    mgr._warmed_sizes = lambda: warmed  # type: ignore[method-assign]
    monkeypatch.setattr(
        replay_cg_mod, "collect_dispatch_breakpoints", lambda *a, **kw: ()
    )
    monkeypatch.setattr(
        replay_cg_mod, "collect_pre_capture_planners", lambda *a, **kw: ()
    )
    monkeypatch.setattr(
        replay_cg_mod.current_platform,
        "get_global_graph_pool",
        lambda: "fresh-pool",
    )
    monkeypatch.setattr(
        replay_cg_mod.BreakableCUDAGraphWrapper,
        "clear_all_graphs",
        classmethod(
            lambda cls: (_ for _ in ()).throw(
                AssertionError("must not wipe outer model graphs")
            )
        ),
    )
    captured: list[bool] = []
    mgr.capture = lambda *a, **kw: captured.append(True)  # type: ignore[method-assign]

    mgr.capture_replay_graphs(lambda _desc: None)
    assert not mgr.graphs
    assert not warmed
    mgr.breakable_cg_runner.clear_graphs.assert_called_once()
    assert mgr.pool == "fresh-pool"
    assert mgr.breakable_cg_runner.graph_pool == "fresh-pool"
    assert captured == [True]
