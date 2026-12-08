# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Dispatch Breakpoint Equivalence-Class refinement."""

from collections.abc import Iterable
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from vllm.config import (
    CompilationConfig,
    CUDAGraphMode,
    ParallelConfig,
    PassConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.v1.worker.gpu import cudagraph_utils as gpu_cudagraph_utils
from vllm.v1.worker.gpu.cudagraph_regimes import (
    DEFAULT_DISPATCH_BREAKPOINTS,
    DEFAULT_SMALL_M_THRESHOLD,
    DispatchBreakpointProvider,
    collect_dispatch_breakpoints,
    full_warmup_regime_key,
    interval_index,
    normalize_breakpoints,
    resolve_model_from_capture_args,
)
from vllm.v1.worker.gpu.cudagraph_utils import (
    AttentionState,
    BatchExecutionDescriptor,
    CudaGraphManager,
    ModelCudaGraphManager,
)
from vllm.v1.worker.gpu.spec_decode.autoregressive import (
    cudagraph_utils as spec_cudagraph_utils,
)
from vllm.v1.worker.gpu.spec_decode.autoregressive.cudagraph_utils import (
    SpeculatorBatchDescriptor,
    SpeculatorCudaGraphManager,
)
from vllm.v1.worker.gpu.spec_decode.dflash import cudagraph as dflash_cudagraph
from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import DFlashCudaGraphManager

pytestmark = pytest.mark.cpu_test


class _BreakpointModule(nn.Module):
    def __init__(self, breakpoints: Iterable[int]) -> None:
        super().__init__()
        self._breakpoints = tuple(breakpoints)

    def cudagraph_warmup_breakpoints(self) -> Iterable[int]:
        return self._breakpoints


class _DelegateProvider:
    def __init__(self, breakpoints: Iterable[int]) -> None:
        self._breakpoints = tuple(breakpoints)

    def cudagraph_warmup_breakpoints(self) -> Iterable[int]:
        return self._breakpoints


class _CompositeModel(nn.Module):
    """Model-agnostic composite with module, quant_method, and impl providers."""

    def __init__(
        self,
        *,
        layer_breakpoints: Iterable[int] = (),
        quant_breakpoints: Iterable[int] = (),
        attn_breakpoints: Iterable[int] = (),
        token_parallel_min_tokens: int | None = None,
        max_tokens_per_rank: int | None = None,
    ) -> None:
        super().__init__()
        self.layer = _BreakpointModule(layer_breakpoints)
        self.linear = nn.Linear(4, 4, bias=False)
        if quant_breakpoints:
            self.linear.quant_method = _DelegateProvider(quant_breakpoints)  # type: ignore[attr-defined]
        self.attn = nn.Identity()
        if attn_breakpoints:
            self.attn.impl = _DelegateProvider(attn_breakpoints)  # type: ignore[attr-defined]
        if token_parallel_min_tokens is not None:
            self.token_parallel_min_tokens = token_parallel_min_tokens
        if max_tokens_per_rank is not None:
            self.max_tokens_per_rank = max_tokens_per_rank


def _make_vllm_config(
    *,
    max_num_seqs: int = 4,
    tp_size: int = 1,
    pass_config: PassConfig | None = None,
    hidden_size: int | None = None,
    dtype: torch.dtype | None = None,
    cudagraph_num_of_warmups: int = 1,
) -> MagicMock:
    compilation_config = CompilationConfig(
        cudagraph_mode=CUDAGraphMode.FULL,
        cudagraph_capture_sizes=[4],
        cudagraph_num_of_warmups=cudagraph_num_of_warmups,
        pass_config=pass_config or PassConfig(),
    )
    compilation_config.max_cudagraph_capture_size = 4
    compilation_config.post_init_cudagraph_sizes()

    vllm_config = MagicMock(spec=VllmConfig)
    vllm_config.compilation_config = compilation_config
    vllm_config.scheduler_config = SchedulerConfig.default_factory(
        max_num_seqs=max_num_seqs
    )
    vllm_config.parallel_config = ParallelConfig(tensor_parallel_size=tp_size)
    vllm_config.speculative_config = None
    vllm_config.num_speculative_tokens = 0
    vllm_config.use_cumem_cudagraph_pool = False
    vllm_config.model_config.max_model_len = 8192
    if hidden_size is not None:
        vllm_config.model_config.get_hidden_size.return_value = hidden_size
    if dtype is not None:
        vllm_config.model_config.dtype = dtype
    return vllm_config


def _patch_manager_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils.current_platform,
        "get_global_graph_pool",
        lambda: object(),
    )


@contextmanager
def _fake_cuda_capture():
    @contextmanager
    def _fake_graph_capture(*args, **kwargs):
        yield SimpleNamespace(stream=MagicMock())

    with (
        patch.object(gpu_cudagraph_utils, "graph_capture", _fake_graph_capture),
        patch.object(gpu_cudagraph_utils, "current_stream", return_value=MagicMock()),
        patch.object(gpu_cudagraph_utils, "get_offloader", return_value=MagicMock()),
        patch.object(gpu_cudagraph_utils, "is_global_first_rank", return_value=False),
        patch.object(gpu_cudagraph_utils.torch.cuda, "CUDAGraph"),
        patch.object(
            gpu_cudagraph_utils.torch.cuda, "graph", return_value=nullcontext()
        ),
    ):
        yield


def _make_full_desc(
    num_tokens: int,
    *,
    uniform_token_count: int | None = 1,
    num_reqs: int | None = None,
) -> BatchExecutionDescriptor:
    return BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL,
        num_tokens=num_tokens,
        num_reqs=num_tokens if num_reqs is None else num_reqs,
        uniform_token_count=uniform_token_count,
    )


def test_interval_index_and_normalize_breakpoints():
    assert normalize_breakpoints([96, 24, 48, 24, 0, -5, True, False]) == (24, 48, 96)

    bps = (24, 48, 96)
    assert interval_index(1, bps) == 0
    assert interval_index(24, bps) == 0
    assert interval_index(25, bps) == 1
    assert interval_index(48, bps) == 1
    assert interval_index(49, bps) == 2
    assert interval_index(96, bps) == 2
    assert interval_index(97, bps) == 3
    assert interval_index(512, ()) == 0


def test_common_refinement_boundary_completeness_and_largest_representative(
    monkeypatch: pytest.MonkeyPatch,
):
    """Common Refinement protects every declared dispatch boundary (e.g. 24|25,
    48|49, 96|97) and warms only the largest representative per alignment class
    within each interval."""
    monkeypatch.delenv("VLLM_CUDAGRAPH_WARMUP_ALL", raising=False)
    _patch_manager_env(monkeypatch)

    # Mock model representing any architecture declaring cutoffs {24, 48, 96}
    # across distinct layers/delegates (quant_method, module, attention impl).
    model = _CompositeModel(
        layer_breakpoints=(48,),
        quant_breakpoints=(24,),
        attn_breakpoints=(96,),
    )
    assert isinstance(model.layer, DispatchBreakpointProvider)
    assert collect_dispatch_breakpoints(model, baseline_breakpoints=()) == (24, 48, 96)

    # Pure model breakpoints: 24 and 25 land in DIFFERENT equivalence classes,
    # while 26, 28, 30, 32, ..., 48 share one interval (24..48] partitioned only
    # by Triton alignment class, warming the largest representative per class.
    pure_bps = collect_dispatch_breakpoints(model, baseline_breakpoints=())
    assert full_warmup_regime_key(
        _make_full_desc(24), pure_bps
    ) != full_warmup_regime_key(_make_full_desc(25), pure_bps)
    # Equal Triton alignment (align=8) across 24|25 still stays separate.
    assert full_warmup_regime_key(
        _make_full_desc(24), pure_bps
    ) != full_warmup_regime_key(_make_full_desc(40), pure_bps)
    # 32 and 48 (both align=16 in (24..48]) share one equivalence class.
    assert full_warmup_regime_key(
        _make_full_desc(32), pure_bps
    ) == full_warmup_regime_key(_make_full_desc(48), pure_bps)

    even_tokens = list(range(24, 50, 2)) + [25, 49, 64, 80, 96, 97]
    descs = [_make_full_desc(t) for t in sorted(set(even_tokens), reverse=True)]
    manager = CudaGraphManager(
        vllm_config=_make_vllm_config(),
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL,
        decode_query_lens={1: 4},
    )
    manager._capture_descs = {CUDAGraphMode.FULL: descs}

    warmed: list[int] = []
    captured: list[int] = []

    def create_forward_fn(desc: BatchExecutionDescriptor):
        def forward_fn(cg_mode: CUDAGraphMode) -> None:
            if cg_mode == CUDAGraphMode.NONE:
                warmed.append(desc.num_tokens)
            else:
                captured.append(desc.num_tokens)

        return forward_fn

    with _fake_cuda_capture():
        manager.capture(create_forward_fn, breakpoints=pure_bps)

    assert len(captured) == len(descs)
    # Both sides of every cutoff warm: 24 & 25, 48 & 49, 96 & 97.
    for boundary in (24, 25, 48, 49, 96, 97):
        assert boundary in warmed
    # Within (24..48], align=16 ({32, 48}) warms only 48; align=4 ({28, 36, 44})
    # warms only 44; align=2 ({26, 30, 34, 38, 42, 46}) warms only 46; align=8
    # warms 40. Smaller duplicates are skipped.
    assert 48 in warmed and 32 not in warmed
    assert 46 in warmed and all(t not in warmed for t in (26, 30, 34, 38, 42))
    assert 44 in warmed and all(t not in warmed for t in (28, 36))
    assert 40 in warmed
    # Within (48..96], align=16 ({64, 80, 96}) warms only 96.
    assert 96 in warmed and 80 not in warmed and 64 not in warmed


def test_collect_dispatch_breakpoints_refines_baseline_and_extractors():
    """Default collection monotonically refines baseline CTA tile boundaries
    with module providers, generic attributes, static context, and config."""
    # PassConfig disables ROCm-only fuse_rope_kvcache on non-ROCm hosts during
    # __post_init__; set the active flag directly to test config extraction.
    pass_config = PassConfig(
        rope_kvcache_fusion_max_token_num=192,
        fuse_allreduce_rms=True,
        fi_allreduce_fusion_max_size_mb=0.75,
    )
    pass_config.fuse_rope_kvcache = True
    vllm_config = _make_vllm_config(
        max_num_seqs=512,
        tp_size=8,
        pass_config=pass_config,
        hidden_size=4096,
        dtype=torch.bfloat16,
    )
    # 0.75 MiB = 786432 bytes; 786432 // (4096 * 2 bytes) = 96 tokens.
    vllm_config.compilation_config.static_forward_context = {
        "attn.0": _DelegateProvider((72,))
    }

    model = _CompositeModel(
        layer_breakpoints=(12, 48),
        quant_breakpoints=(24,),
        token_parallel_min_tokens=40,  # >= 40 switches at upper bound 39
        max_tokens_per_rank=160,
    )

    breakpoints = collect_dispatch_breakpoints(model, vllm_config)
    expected = tuple(
        sorted(
            {
                *DEFAULT_DISPATCH_BREAKPOINTS,
                12,
                24,
                39,
                48,
                72,
                96,
                160,
                192,
                512,
            }
        )
    )
    assert breakpoints == expected

    # Small-M tokens <= DEFAULT_SMALL_M_THRESHOLD remain exact singletons.
    keys = {
        full_warmup_regime_key(_make_full_desc(t), breakpoints)
        for t in range(1, DEFAULT_SMALL_M_THRESHOLD + 1)
    }
    assert len(keys) == DEFAULT_SMALL_M_THRESHOLD


def test_speculator_cudagraph_manager_uses_model_breakpoints(
    monkeypatch: pytest.MonkeyPatch,
):
    """SpeculatorCudaGraphManager resolves draft model breakpoints from
    model_state.model and warms every speculative depth and interval boundary."""
    monkeypatch.delenv("VLLM_CUDAGRAPH_WARMUP_ALL", raising=False)
    _patch_manager_env(monkeypatch)

    draft_model = _CompositeModel(layer_breakpoints=(24, 48, 96))
    model_state = SimpleNamespace(model=draft_model)
    assert resolve_model_from_capture_args(model_state) is draft_model

    manager = SpeculatorCudaGraphManager(
        vllm_config=_make_vllm_config(),
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL,
        decode_query_lens={1: 4},
    )
    descs: list[BatchExecutionDescriptor] = [
        SpeculatorBatchDescriptor(
            cg_mode=CUDAGraphMode.FULL,
            num_tokens=t,
            num_reqs=t,
            uniform_token_count=1,
            num_speculative_tokens=k,
        )
        for t in (96, 80, 48, 25, 24)
        for k in (4, 2)
    ]
    manager._capture_descs = {CUDAGraphMode.FULL: descs}

    warmed: list[tuple[int, int]] = []

    def forward_fn(
        num_reqs,
        num_tokens,
        attn_metadata,
        slot_mappings,
        num_tokens_across_dp,
        cg_mode,
        num_speculative_steps=0,
    ) -> None:
        if cg_mode == CUDAGraphMode.NONE:
            warmed.append((num_tokens, num_speculative_steps))

    with (
        _fake_cuda_capture(),
        patch.object(
            spec_cudagraph_utils,
            "prepare_inputs_to_capture",
            return_value=AttentionState(None, {}),
        ),
    ):
        manager.capture(
            forward_fn=forward_fn,
            model_state=model_state,  # type: ignore[arg-type]
            input_buffers=MagicMock(),
            block_tables=MagicMock(),
            attn_groups=[],
            kv_cache_config=MagicMock(),
        )

    assert {24, 48, 96}.issubset(manager._warmup_breakpoints)
    # 96 & 80 share (align=16, interval=(64..96]) -> only 96 warms per depth;
    # 48, 25, and 24 sit in distinct intervals -> all warm per depth.
    assert warmed == [
        (96, 4),
        (96, 2),
        (48, 4),
        (48, 2),
        (25, 4),
        (25, 2),
        (24, 4),
        (24, 2),
    ]


def test_dflash_cudagraph_manager_uses_model_breakpoints(
    monkeypatch: pytest.MonkeyPatch,
):
    """DFlashCudaGraphManager resolves draft model breakpoints from bound
    forward_fn.__self__.model and supports explicit breakpoints override."""
    monkeypatch.delenv("VLLM_CUDAGRAPH_WARMUP_ALL", raising=False)
    _patch_manager_env(monkeypatch)

    class _FakeDFlashSpeculator:
        def __init__(self) -> None:
            self.model = _CompositeModel(layer_breakpoints=(24, 48, 96))
            self.warmed: list[int] = []
            self.captured: list[int] = []

        def generate_draft(
            self,
            num_reqs,
            num_tokens,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cg_mode,
        ) -> None:
            if cg_mode == CUDAGraphMode.NONE:
                self.warmed.append(num_tokens)
            else:
                self.captured.append(num_tokens)

    speculator = _FakeDFlashSpeculator()
    assert resolve_model_from_capture_args(speculator.generate_draft) is (
        speculator.model
    )

    manager = DFlashCudaGraphManager(
        vllm_config=_make_vllm_config(),
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL,
        decode_query_lens={1: 4},
    )
    descs = [_make_full_desc(t) for t in (96, 80, 48, 25, 24)]
    manager._capture_descs = {CUDAGraphMode.FULL: descs}

    with (
        _fake_cuda_capture(),
        patch.object(
            dflash_cudagraph,
            "_prepare_dflash_inputs_to_capture",
            return_value=AttentionState(None, {}),
        ),
    ):
        manager.capture(
            forward_fn=speculator.generate_draft,
            input_buffers=MagicMock(),
            block_tables=MagicMock(),
            attn_groups=[],
            kv_cache_config=MagicMock(),
            max_model_len=8192,
            causal=True,
            prepare_forward=lambda _n, _m: None,
        )

    assert {24, 48, 96}.issubset(manager._warmup_breakpoints)
    assert speculator.captured == [96, 80, 48, 25, 24]
    # 80 shares (align=16, interval=(64..96]) with 96 -> skipped;
    # 96, 48, 25, 24 all warm.
    assert speculator.warmed == [96, 48, 25, 24]


def test_warmup_all_override_and_piecewise_always_warm(
    monkeypatch: pytest.MonkeyPatch,
):
    """VLLM_CUDAGRAPH_WARMUP_ALL=1 and PIECEWISE mode warm every descriptor."""
    _patch_manager_env(monkeypatch)
    full_descs = [_make_full_desc(t) for t in (96, 80, 64)]
    pw_descs = [
        BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.PIECEWISE, num_tokens=t, num_reqs=None
        )
        for t in (96, 80, 64)
    ]

    # With VLLM_CUDAGRAPH_WARMUP_ALL=1, every FULL descriptor warms.
    monkeypatch.setenv("VLLM_CUDAGRAPH_WARMUP_ALL", "1")
    manager_all = CudaGraphManager(
        vllm_config=_make_vllm_config(),
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        decode_query_lens={1: 4},
    )
    manager_all._capture_descs = {
        CUDAGraphMode.PIECEWISE: pw_descs,
        CUDAGraphMode.FULL: full_descs,
    }
    warmed_all: list[tuple[CUDAGraphMode, int]] = []

    def make_fn(records: list[tuple[CUDAGraphMode, int]]):
        def create_forward_fn(desc: BatchExecutionDescriptor):
            def forward_fn(cg_mode: CUDAGraphMode) -> None:
                if cg_mode == CUDAGraphMode.NONE:
                    records.append((desc.cg_mode, desc.num_tokens))

            return forward_fn

        return create_forward_fn

    with _fake_cuda_capture():
        manager_all.capture(make_fn(warmed_all), breakpoints=(48, 96))

    assert warmed_all == [
        (CUDAGraphMode.PIECEWISE, 96),
        (CUDAGraphMode.PIECEWISE, 80),
        (CUDAGraphMode.PIECEWISE, 64),
        (CUDAGraphMode.FULL, 96),
        (CUDAGraphMode.FULL, 80),
        (CUDAGraphMode.FULL, 64),
    ]

    # Without override, PIECEWISE still warms all 3 while FULL deduplicates
    # {96, 80, 64} in (48..96] to 96.
    monkeypatch.delenv("VLLM_CUDAGRAPH_WARMUP_ALL", raising=False)
    manager_dedup = CudaGraphManager(
        vllm_config=_make_vllm_config(),
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        decode_query_lens={1: 4},
    )
    manager_dedup._capture_descs = {
        CUDAGraphMode.PIECEWISE: pw_descs,
        CUDAGraphMode.FULL: full_descs,
    }
    warmed_dedup: list[tuple[CUDAGraphMode, int]] = []

    with _fake_cuda_capture():
        manager_dedup.capture(make_fn(warmed_dedup), breakpoints=(48, 96))

    assert warmed_dedup == [
        (CUDAGraphMode.PIECEWISE, 96),
        (CUDAGraphMode.PIECEWISE, 80),
        (CUDAGraphMode.PIECEWISE, 64),
        (CUDAGraphMode.FULL, 96),
    ]


def test_model_cudagraph_manager_wires_model_breakpoints(
    monkeypatch: pytest.MonkeyPatch,
):
    """ModelCudaGraphManager.capture() forwards `model` so model-declared
    breakpoints partition FULL warmups without manual wiring."""
    monkeypatch.delenv("VLLM_CUDAGRAPH_WARMUP_ALL", raising=False)
    _patch_manager_env(monkeypatch)

    class _DummyModel(_CompositeModel):
        def forward(self, input_ids, positions, inputs_embeds=None, **kwargs):
            return torch.zeros((input_ids.shape[0], 4))

    model = _DummyModel(layer_breakpoints=(24, 48, 96))
    vllm_config = _make_vllm_config()
    vllm_config.model_config.supports_multimodal_inputs = False
    vllm_config.model_config.enable_prompt_embeds = False
    manager = ModelCudaGraphManager(
        vllm_config=vllm_config,
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL,
        decode_query_lens={1: 4},
    )
    descs = [_make_full_desc(t) for t in (96, 80, 25, 24)]
    manager._capture_descs = {CUDAGraphMode.FULL: descs}

    input_buffers = SimpleNamespace(
        input_ids=torch.zeros(128, dtype=torch.int32),
        positions=torch.zeros(128, dtype=torch.int64),
        is_padding=torch.zeros(128, dtype=torch.bool),
    )
    model_state = SimpleNamespace(prepare_dummy_inputs=lambda _r, _t: {})

    warmed: list[int] = []
    orig_warmup = manager._warmup_for_capture

    def record_warmup(fn):
        orig_warmup(fn)

    orig_on_complete = manager._on_warmup_for_capture_complete

    def record_complete(desc: BatchExecutionDescriptor) -> None:
        warmed.append(desc.num_tokens)
        orig_on_complete(desc)

    monkeypatch.setattr(manager, "_warmup_for_capture", record_warmup)
    monkeypatch.setattr(manager, "_on_warmup_for_capture_complete", record_complete)

    with (
        _fake_cuda_capture(),
        patch.object(
            gpu_cudagraph_utils,
            "prepare_inputs_to_capture",
            return_value=AttentionState(None, {}),
        ),
        patch.object(
            gpu_cudagraph_utils,
            "set_forward_context",
            return_value=nullcontext(),
        ),
    ):
        manager.capture(
            model=model,
            model_state=model_state,  # type: ignore[arg-type]
            input_buffers=input_buffers,  # type: ignore[arg-type]
            intermediate_tensors=None,
            block_tables=MagicMock(),
            attn_groups=[],
            kv_cache_config=MagicMock(),
        )

    assert {24, 48, 96}.issubset(manager._warmup_breakpoints)
    # 80 shares (align=16, interval=(64..96]) with 96 -> skipped; 96, 25, 24 warm.
    assert warmed == [96, 25, 24]


def test_recursive_delegate_discovery_finds_moe_fused_experts():
    """Nested `quant_method -> moe_kernel -> fused_experts` delegates are
    discovered by both `collect_dispatch_breakpoints` and
    `collect_pre_capture_planners`."""
    from vllm.v1.worker.gpu.cudagraph_regimes import (
        CudagraphPreCapturePlanner,
        collect_pre_capture_planners,
    )

    class _NestedExperts:
        def cudagraph_warmup_breakpoints(self):
            return (72,)

        def cudagraph_pre_capture_key(self):
            return ("nested", id(self))

        def prepare_for_cudagraph_capture(self, num_tokens, attn_metadata):
            del num_tokens, attn_metadata

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.experts = _NestedExperts()
            self.routed = nn.Identity()
            self.routed.quant_method = SimpleNamespace(  # type: ignore[attr-defined]
                moe_kernel=SimpleNamespace(fused_experts=self.experts)
            )

    model = _Model()
    assert isinstance(model.experts, CudagraphPreCapturePlanner)
    assert collect_dispatch_breakpoints(model, baseline_breakpoints=()) == (72,)
    planners = collect_pre_capture_planners(model)
    assert model.experts in planners
