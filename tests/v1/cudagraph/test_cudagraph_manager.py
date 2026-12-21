# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from transformers import Gemma3Config

import vllm.envs as envs
from vllm.config import (
    CompilationConfig,
    CompilationMode,
    CUDAGraphMode,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.distributed.device_communicators import pynccl_allocator
from vllm.sequence import IntermediateTensors
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu import cudagraph_utils as gpu_cudagraph_utils
from vllm.v1.worker.gpu import dp_utils
from vllm.v1.worker.gpu.cudagraph_regimes import interval_index
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.cudagraph_warmup import descs_to_warm
from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.pcp_manager import PCPManager
from vllm.v1.worker.gpu.spec_decode.autoregressive import (
    cudagraph_utils as spec_cudagraph_utils,
)
from vllm.v1.worker.gpu.spec_decode.autoregressive.cudagraph_utils import (
    SpeculatorBatchDescriptor,
    SpeculatorCudaGraphManager,
)
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar import (
    speculator as spec_module,
)

pytestmark = pytest.mark.cpu_test


@pytest.fixture(autouse=True)
def _reset_graph_pool_id():
    pynccl_allocator._graph_pool_id = None
    yield
    pynccl_allocator._graph_pool_id = None


def _create_vllm_config() -> MagicMock:
    compilation_config = CompilationConfig(
        cudagraph_mode=CUDAGraphMode.FULL,
        cudagraph_capture_sizes=[4],
    )
    compilation_config.max_cudagraph_capture_size = 4
    compilation_config.post_init_cudagraph_sizes()

    vllm_config = MagicMock(spec=VllmConfig)
    vllm_config.compilation_config = compilation_config
    vllm_config.model_config.max_model_len = 8192
    vllm_config.scheduler_config = SchedulerConfig.default_factory(max_num_seqs=4)
    vllm_config.parallel_config = ParallelConfig()
    vllm_config.speculative_config = None
    vllm_config.num_speculative_tokens = 0
    vllm_config.use_cumem_cudagraph_pool = False
    return vllm_config


def test_full_capture_sets_graph_pool_id_before_cuda_graph(monkeypatch):
    """FULL capture must set graph_pool_id before entering torch.cuda.graph().

    NCCL symmetric memory checks this global during graph capture; without
    it, capture fails with:
    AssertionError: graph_pool_id is not set under graph capture
    """
    graph_pool = object()
    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils.current_platform,
        "get_global_graph_pool",
        lambda: graph_pool,
    )

    manager = gpu_cudagraph_utils.CudaGraphManager(
        vllm_config=_create_vllm_config(),
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL,
        decode_query_lens={1: 4},
    )

    desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL,
        num_tokens=4,
        num_reqs=4,
        uniform_token_count=1,
    )
    manager._capture_descs[CUDAGraphMode.FULL] = [desc]

    def create_forward_fn(desc):
        return lambda _mode: None

    @contextmanager
    def fake_graph_capture(*args, **kwargs):
        yield SimpleNamespace(stream=MagicMock())

    fake_offloader = MagicMock()

    def cuda_graph_enter(*args, **kwargs):
        assert pynccl_allocator._graph_pool_id is graph_pool

    mock_cuda_graph_ctx = MagicMock()
    mock_cuda_graph_ctx.__enter__ = cuda_graph_enter
    mock_cuda_graph_ctx.__exit__ = MagicMock(return_value=False)

    with (
        patch.object(gpu_cudagraph_utils, "graph_capture", fake_graph_capture),
        patch.object(gpu_cudagraph_utils, "current_stream", return_value=MagicMock()),
        patch.object(gpu_cudagraph_utils, "get_offloader", lambda: fake_offloader),
        patch.object(gpu_cudagraph_utils.torch.cuda, "CUDAGraph"),
        patch.object(
            gpu_cudagraph_utils.torch.cuda,
            "graph",
            return_value=mock_cuda_graph_ctx,
        ) as mock_cuda_graph,
    ):
        manager.capture(create_forward_fn)

    mock_cuda_graph.assert_called_once()


@pytest.mark.parametrize("once", [False, True])
def test_descs_to_warm_preserves_each_regime(monkeypatch, once):
    monkeypatch.setenv("VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME", str(int(once)))
    config = CompilationConfig(mode=CompilationMode.NONE)
    full = CUDAGraphMode.FULL
    pw = CUDAGraphMode.PIECEWISE
    base = BatchExecutionDescriptor(full, 8, 8, uniform_token_count=1)
    largest = [
        replace(base, cg_mode=pw, num_reqs=None, uniform_token_count=None),
        base,
        replace(base, num_reqs=4, uniform_token_count=2),
        replace(base, num_active_loras=1),
        replace(base, num_ubatches=2),
        replace(base, uniform_token_count=None, max_query_len=2),
        spec_cudagraph_utils.SpeculatorBatchDescriptor(
            **vars(base), num_speculative_tokens=2
        ),
        spec_cudagraph_utils.SpeculatorBatchDescriptor(
            **vars(base), num_speculative_tokens=4
        ),
    ]
    smaller = [
        replace(d, num_tokens=4, num_reqs=d.num_reqs // 2 if d.num_reqs else None)
        for d in largest
    ]
    descs = largest + smaller

    selected = descs_to_warm(descs, config, max_num_reqs=8)
    assert selected == set(largest if once else descs)


def test_descs_to_warm_distinguishes_compiled_shapes_and_mixed_dummy_batches(
    monkeypatch,
):
    monkeypatch.setenv("VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME", "1")
    config = CompilationConfig(
        mode=CompilationMode.VLLM_COMPILE,
        compile_ranges_endpoints=[8, 16],
        compile_sizes=[12],
    )
    pw_descs = [
        BatchExecutionDescriptor(CUDAGraphMode.PIECEWISE, n, None)
        for n in (16, 12, 10, 8, 4, 2)
    ]
    # 16 covers range [9, 16] (skipping 10); 12 is an exact compile size;
    # 8 (> max_num_reqs) and 4 (one token per req) split range [1, 8] (skipping 2).
    assert descs_to_warm(pw_descs, config, max_num_reqs=4) == {
        pw_descs[0],
        pw_descs[1],
        pw_descs[3],
        pw_descs[4],
    }

    mixed = BatchExecutionDescriptor(CUDAGraphMode.FULL, 8, 4)
    mixed_descs = [mixed, replace(mixed, num_tokens=6)]
    assert descs_to_warm(mixed_descs, config, max_num_reqs=4) == set(mixed_descs)

    twin = replace(mixed, uniform_token_count=2, num_ubatches=2)
    dbo_descs = [twin, replace(twin, num_tokens=6, num_reqs=3)]
    assert descs_to_warm(dbo_descs, config, max_num_reqs=4) == set(dbo_descs)

    stock_config = CompilationConfig(mode=CompilationMode.STOCK_TORCH_COMPILE)
    stock_descs = [pw_descs[0], pw_descs[3]]
    assert descs_to_warm(stock_descs, stock_config, max_num_reqs=4) == set(stock_descs)


@pytest.mark.parametrize(
    ("cg_mode", "breakable", "expected_warmed", "expected_skipped"),
    [
        (
            CUDAGraphMode.PIECEWISE,
            False,
            ["prepare", CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE],
            ["prepare", CUDAGraphMode.PIECEWISE],
        ),
        (
            CUDAGraphMode.PIECEWISE,
            True,
            ["prepare", CUDAGraphMode.NONE, "prepare", CUDAGraphMode.PIECEWISE],
            ["prepare", CUDAGraphMode.PIECEWISE],
        ),
        (
            CUDAGraphMode.FULL,
            False,
            ["prepare", CUDAGraphMode.NONE, "prepare", CUDAGraphMode.FULL],
            ["prepare", CUDAGraphMode.FULL],
        ),
        (
            CUDAGraphMode.FULL,
            True,
            ["prepare", CUDAGraphMode.NONE, "prepare", CUDAGraphMode.FULL],
            ["prepare", CUDAGraphMode.FULL],
        ),
    ],
)
def test_capture_prepare_order_for_warmed_and_skipped_descs(
    monkeypatch, cg_mode, breakable, expected_warmed, expected_skipped
):
    manager = _make_spec_decode_manager(monkeypatch)
    manager.compilation_config.mode = CompilationMode.NONE
    manager.use_breakable_cg = breakable
    monkeypatch.setattr(manager.vllm_config, "use_cumem_cudagraph_pool", False)
    monkeypatch.setenv("VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME", "1")
    monkeypatch.delenv("VLLM_CUDAGRAPH_WARMUP_ALL", raising=False)
    if cg_mode == CUDAGraphMode.FULL:
        warmed = BatchExecutionDescriptor(cg_mode, 8, 8, uniform_token_count=1)
        skipped = BatchExecutionDescriptor(cg_mode, 4, 4, uniform_token_count=1)
    else:
        warmed = BatchExecutionDescriptor(cg_mode, 8, None)
        skipped = BatchExecutionDescriptor(cg_mode, 4, None)
    manager._capture_descs = {cg_mode: [warmed, skipped]}
    calls = defaultdict(list)

    def prepare(desc):
        calls[desc].append("prepare")
        return calls[desc].append

    with (
        patch.object(
            gpu_cudagraph_utils, "graph_capture", return_value=nullcontext(MagicMock())
        ),
        patch.object(gpu_cudagraph_utils, "current_stream", MagicMock()),
        patch.object(gpu_cudagraph_utils, "get_offloader", MagicMock()),
        patch.object(torch.cuda, "CUDAGraph"),
        patch.object(torch.cuda, "graph", return_value=nullcontext()),
    ):
        manager.capture(prepare)

    assert calls[warmed] == expected_warmed
    assert calls[skipped] == expected_skipped


def test_warmup_once_per_regime_still_runs_pre_capture_planners_for_skipped(
    monkeypatch,
):
    """Skipped descriptors under VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME=1 still
    invoke CudagraphPreCapturePlanner hooks (e.g. b12x / flashinfer_sparse)."""
    manager = _make_spec_decode_manager(monkeypatch)
    manager.compilation_config.mode = CompilationMode.NONE
    manager.use_breakable_cg = False
    monkeypatch.setattr(manager.vllm_config, "use_cumem_cudagraph_pool", False)
    monkeypatch.setenv("VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME", "1")
    monkeypatch.delenv("VLLM_CUDAGRAPH_WARMUP_ALL", raising=False)
    assert "VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME" not in envs.compile_factors()

    planned = []

    class _DummyPlanner:
        def cudagraph_pre_capture_key(self):
            return "dummy"

        def prepare_for_cudagraph_capture(self, num_tokens, attn_metadata):
            planned.append((num_tokens, attn_metadata))

    manager._pre_capture_planners = (_DummyPlanner(),)
    warmed = BatchExecutionDescriptor(CUDAGraphMode.FULL, 8, 8, uniform_token_count=1)
    skipped = BatchExecutionDescriptor(CUDAGraphMode.FULL, 4, 4, uniform_token_count=1)
    manager._capture_descs = {CUDAGraphMode.FULL: [warmed, skipped]}

    def prepare(desc):
        manager._set_capture_attn_metadatas([(desc.num_tokens, {"t": desc.num_tokens})])
        return lambda _mode: None

    with (
        patch.object(
            gpu_cudagraph_utils, "graph_capture", return_value=nullcontext(MagicMock())
        ),
        patch.object(gpu_cudagraph_utils, "current_stream", MagicMock()),
        patch.object(gpu_cudagraph_utils, "get_offloader", MagicMock()),
        patch.object(torch.cuda, "CUDAGraph"),
        patch.object(torch.cuda, "graph", return_value=nullcontext()),
    ):
        manager.capture(prepare)

    assert planned == [(4, {"t": 4})]


def test_piecewise_capture_uses_pcp_dummy_slot_mappings():
    num_reqs = 32
    num_tokens = 56
    pcp_world_size = 2
    input_buffers = InputBuffers(num_reqs, num_tokens, torch.device("cpu"))

    pcp_block_tables = SimpleNamespace(
        num_kv_cache_groups=1,
        input_block_tables=(torch.zeros(num_reqs * 2, 1, dtype=torch.int32),),
        cp_interleave=1,
    )
    pcp_manager = PCPManager(
        pcp_world_size=pcp_world_size,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=False,
        max_num_reqs=num_reqs,
        max_num_tokens=num_tokens,
        block_tables=pcp_block_tables,
    )

    block_tables = MagicMock()
    block_tables.cp_size = 1
    block_tables.get_dummy_block_tables.return_value = ()
    block_tables.get_dummy_slot_mappings.return_value = torch.zeros(
        1, num_tokens, dtype=torch.int64
    )
    model_state = MagicMock()
    model_state.prepare_attn.return_value = {}
    kv_cache_config = KVCacheConfig(
        num_blocks=0,
        kv_cache_tensors=[],
        kv_cache_groups=[],
    )

    gpu_cudagraph_utils.prepare_inputs_to_capture(
        num_reqs,
        num_tokens,
        model_state,
        input_buffers,
        block_tables,
        [],
        kv_cache_config,
        full_cudagraph=False,
        pcp_manager=pcp_manager,
    )

    slot_mappings = model_state.prepare_attn.call_args.args[3]
    assert slot_mappings.shape == (1, num_tokens * pcp_world_size)
    block_tables.get_dummy_slot_mappings.assert_not_called()


@pytest.mark.parametrize("full_cudagraph,expected_context_len", [(True, 2), (False, 0)])
def test_dcp_full_capture_has_kv_context(
    monkeypatch, full_cudagraph, expected_context_len
):
    """DCP skips context attention on the host when no request has context, so a
    FULL graph captured without context would ignore the KV cache on replay."""
    monkeypatch.setattr(
        gpu_cudagraph_utils, "prepare_dcp_local_seq_lens", lambda *a, **kw: None
    )
    num_tokens = num_reqs = 8
    buffers = InputBuffers(num_reqs, num_tokens, torch.device("cpu"))
    block_tables = MagicMock()
    block_tables.cp_size = 2
    block_tables.cp_interleave = 1
    block_tables.block_sizes = [16]
    block_tables.get_dummy_block_tables.return_value = (
        torch.zeros(num_reqs, 4, dtype=torch.int32),
    )
    block_tables.get_dummy_slot_mappings.return_value = torch.empty(
        1, num_tokens, dtype=torch.int64
    )
    model_state = MagicMock()
    model_state.max_model_len = 1024
    kv_cache_config = KVCacheConfig(
        num_blocks=8, kv_cache_tensors=[], kv_cache_groups=[]
    )

    gpu_cudagraph_utils.prepare_inputs_to_capture(
        num_reqs,
        num_tokens,
        model_state,
        buffers,
        block_tables,
        [],
        kv_cache_config,
        full_cudagraph=full_cudagraph,
        max_query_len=1,
    )

    batch = model_state.prepare_attn.call_args.args[0]
    context_lens = batch.seq_lens_cpu_upper_bound[:num_reqs] - torch.from_numpy(
        batch.num_scheduled_tokens[:num_reqs]
    )
    assert (context_lens == expected_context_len).all()


@pytest.mark.parametrize(
    "full_cudagraph,max_query_len,expected_max_query_len",
    [(False, None, None), (True, None, 8), (True, 1, 1), (True, 3, 3)],
)
def test_capture_query_length_covers_replay_batches(
    full_cudagraph, max_query_len, expected_max_query_len
):
    """Mixed FULL graphs must capture prefill kernels as well as decode kernels."""
    num_tokens = num_reqs = 8
    buffers = InputBuffers(num_reqs, num_tokens, torch.device("cpu"))
    block_tables = MagicMock()
    block_tables.cp_size = 1
    block_tables.get_dummy_block_tables.return_value = ()
    block_tables.get_dummy_slot_mappings.return_value = torch.empty(
        0, num_tokens, dtype=torch.int64
    )
    model_state = MagicMock()
    kv_cache_config = KVCacheConfig(
        num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]
    )

    gpu_cudagraph_utils.prepare_inputs_to_capture(
        num_reqs,
        num_tokens,
        model_state,
        buffers,
        block_tables,
        [],
        kv_cache_config,
        full_cudagraph=full_cudagraph,
        max_query_len=max_query_len,
    )

    batch = model_state.prepare_attn.call_args.args[0]
    assert batch.num_scheduled_tokens.max() == 1
    assert batch.max_query_len == expected_max_query_len


@pytest.mark.parametrize(
    "uniform_token_count,max_query_len,expected_max_query_len",
    [(1, None, 1), (None, 3, 3), (None, None, 8)],
)
def test_speculator_capture_preserves_decode_query_bounds(
    monkeypatch, uniform_token_count, max_query_len, expected_max_query_len
):
    """Draft decode graphs keep narrow queries while mixed graphs cover prefill."""
    num_tokens = num_reqs = 8
    desc = BatchExecutionDescriptor(
        CUDAGraphMode.FULL,
        num_tokens,
        num_reqs,
        uniform_token_count=uniform_token_count,
        max_query_len=max_query_len,
    )
    manager = SpeculatorCudaGraphManager.__new__(SpeculatorCudaGraphManager)
    manager.max_num_reqs = num_reqs
    manager.decode_query_len = uniform_token_count or max_query_len or num_tokens
    manager.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=1),
        num_speculative_tokens=3,
        num_spec_tokens_for_verification=3,
    )
    buffers = InputBuffers(num_reqs, num_tokens, torch.device("cpu"))
    block_tables = MagicMock()
    block_tables.cp_size = 1
    block_tables.get_dummy_block_tables.return_value = ()
    block_tables.get_dummy_slot_mappings.return_value = torch.empty(
        0, num_tokens, dtype=torch.int64
    )
    model_state = MagicMock()
    kv_cache_config = KVCacheConfig(
        num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]
    )

    def capture(self, create_forward_fn, progress_bar_desc):
        for mode in (CUDAGraphMode.NONE, desc.cg_mode):
            create_forward_fn(desc)(mode)

    monkeypatch.setattr(gpu_cudagraph_utils.CudaGraphManager, "capture", capture)
    manager.capture(
        MagicMock(), model_state, buffers, block_tables, [], kv_cache_config
    )

    assert model_state.prepare_attn.call_count == 2
    for call in model_state.prepare_attn.call_args_list:
        assert call.args[0].max_query_len == expected_max_query_len


@pytest.mark.parametrize(
    (
        "supports_mm",
        "enable_prompt_embeds",
        "state_embeds",
        "self_supplies_embeds",
        "raw_tokens",
        "is_first_pp_rank",
        "expects_input_ids",
        "expects_inputs_embeds",
        "expects_dummy_embeds_calls",
    ),
    [
        (True, False, True, False, False, True, False, True, 1),
        (False, True, True, False, False, True, False, True, 1),
        (True, False, True, False, True, True, True, True, 1),
        (True, False, False, True, False, True, True, True, 1),
        (False, False, False, True, False, True, True, True, 0),
        (True, False, True, False, False, False, False, False, 0),
    ],
)
def test_capture_inputs_match_execute_model(
    monkeypatch,
    supports_mm,
    enable_prompt_embeds,
    state_embeds,
    self_supplies_embeds,
    raw_tokens,
    is_first_pp_rank,
    expects_input_ids,
    expects_inputs_embeds,
    expects_dummy_embeds_calls,
):
    """Capture must match execute_model's input_ids / inputs_embeds selection."""
    num_tokens = 4
    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=is_first_pp_rank, is_last_rank=True),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils.current_platform,
        "get_global_graph_pool",
        lambda: object(),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils, "prepare_inputs_to_capture", lambda *a, **kw: ({}, {})
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils, "set_forward_context", lambda *a, **kw: nullcontext()
    )
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, num_tokens, num_tokens)

    def capture(self, create_forward_fn, progress_bar_desc):
        create_forward_fn(desc)(CUDAGraphMode.NONE)

    monkeypatch.setattr(gpu_cudagraph_utils.CudaGraphManager, "capture", capture)

    embeds = torch.zeros(num_tokens, 8)

    class _RecordingModelState:
        def __init__(self):
            self.dummy_embeds_calls = 0

        def dummy_inputs_embeds(self, n: int) -> torch.Tensor | None:
            self.dummy_embeds_calls += 1
            return embeds[:n] if state_embeds else None

        def prepare_dummy_inputs(
            self, num_reqs: int, n: int
        ) -> dict[str, torch.Tensor]:
            if self_supplies_embeds:
                return {"inputs_embeds": embeds[:n]}
            return {}

    model_state = _RecordingModelState()
    calls = []

    class Model:
        requires_raw_input_tokens = raw_tokens

        def __call__(self, **kwargs):
            calls.append(kwargs)
            return torch.zeros(num_tokens, 8)

    vllm_config = _create_vllm_config()
    vllm_config.model_config.supports_multimodal_inputs = supports_mm
    vllm_config.model_config.enable_prompt_embeds = enable_prompt_embeds
    intermediate = (
        None
        if is_first_pp_rank
        else IntermediateTensors({"hidden_states": torch.zeros(num_tokens, 8)})
    )

    manager = gpu_cudagraph_utils.ModelCudaGraphManager(
        vllm_config, torch.device("cpu"), CUDAGraphMode.FULL, {1: num_tokens}
    )
    manager.capture(
        Model(),
        model_state,
        InputBuffers(num_tokens, num_tokens, torch.device("cpu")),
        intermediate,
        MagicMock(),
        [],
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]),
        pp_handler=SimpleNamespace(intermediate_tensor_inputs=lambda t, n: t[:n]),
    )

    assert len(calls) == 1
    assert (calls[0]["input_ids"] is not None) == expects_input_ids
    assert (calls[0]["inputs_embeds"] is not None) == expects_inputs_embeds
    assert model_state.dummy_embeds_calls == expects_dummy_embeds_calls
    assert list(calls[0].keys())[:4] == [
        "input_ids",
        "positions",
        "inputs_embeds",
        "intermediate_tensors",
    ]


def test_capture_default_model_state_clears_input_ids(monkeypatch, tmp_path):
    """Real DefaultModelState + ModelCudaGraphManager clears input_ids at capture."""
    num_tokens = 4
    Gemma3Config(
        architectures=["Gemma3ForConditionalGeneration"],
        text_config={
            "model_type": "gemma3_text",
            "hidden_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "num_hidden_layers": 1,
            "intermediate_size": 256,
            "head_dim": 32,
        },
        vision_config={
            "model_type": "siglip_vision_model",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "image_size": 28,
            "patch_size": 14,
        },
    ).save_pretrained(tmp_path)

    vllm_config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path), max_model_len=32, dtype="float32"
        ),
        scheduler_config=SchedulerConfig(
            is_encoder_decoder=False,
            max_num_seqs=num_tokens,
            max_num_batched_tokens=16,
            max_model_len=32,
        ),
        compilation_config=CompilationConfig(
            cudagraph_mode=CUDAGraphMode.FULL,
            prefill_cudagraph_capture_token_sizes=[num_tokens],
            decode_cudagraph_capture_request_sizes=[num_tokens],
        ),
    )
    assert vllm_config.model_config.supports_multimodal_inputs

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
    monkeypatch.setattr(
        gpu_cudagraph_utils, "prepare_inputs_to_capture", lambda *a, **kw: ({}, {})
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils, "set_forward_context", lambda *a, **kw: nullcontext()
    )
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, num_tokens, num_tokens)

    def capture(self, create_forward_fn, progress_bar_desc):
        create_forward_fn(desc)(CUDAGraphMode.NONE)

    monkeypatch.setattr(gpu_cudagraph_utils.CudaGraphManager, "capture", capture)

    calls = []

    class _Model(torch.nn.Module):
        def forward(self, **kwargs):
            calls.append(kwargs)
            return torch.zeros(num_tokens, 128)

    model = _Model()
    model_state = DefaultModelState(
        vllm_config, model, EncoderCache(), torch.device("cpu")
    )
    assert model_state.rope_state is None
    manager = gpu_cudagraph_utils.ModelCudaGraphManager(
        vllm_config, torch.device("cpu"), CUDAGraphMode.FULL, {1: num_tokens}
    )
    manager.capture(
        model,
        model_state,
        InputBuffers(num_tokens, num_tokens, torch.device("cpu")),
        None,
        MagicMock(),
        [],
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]),
    )

    assert len(calls) == 1
    assert calls[0]["input_ids"] is None
    assert calls[0]["inputs_embeds"] is not None
    assert (
        calls[0]["inputs_embeds"].data_ptr()
        == model_state.encoder_runner.inputs_embeds[:num_tokens].data_ptr()
    )
    assert list(calls[0].keys())[:4] == [
        "input_ids",
        "positions",
        "inputs_embeds",
        "intermediate_tensors",
    ]


_DECODE_QUERY_LEN = 3


def _create_decode_vllm_config(
    capture_sizes: list[int],
    num_speculative_tokens: int = 0,
    dynamic_spec_schedule: list[tuple[int, int, int]] | None = None,
    max_num_seqs: int = 8,
    use_kda_recoverssm: bool = False,
    decode_sizes: list[int] | None = None,
    max_decode_tokens: int | None = None,
    max_model_len: int = 8192,
) -> MagicMock:
    if decode_sizes is None:
        # The deprecated shared sizes set both kinds of graphs.
        compilation_config = CompilationConfig(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            cudagraph_capture_sizes=capture_sizes,
        )
        compilation_config.max_cudagraph_capture_size = capture_sizes[-1]
    else:
        compilation_config = CompilationConfig(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            prefill_cudagraph_capture_token_sizes=capture_sizes,
            decode_cudagraph_capture_request_sizes=decode_sizes,
            max_decode_cudagraph_capture_tokens=max_decode_tokens,
        )

    vllm_config = MagicMock(spec=VllmConfig)
    vllm_config.compilation_config = compilation_config
    vllm_config.model_config.max_model_len = max_model_len
    vllm_config.scheduler_config = SchedulerConfig.default_factory(
        max_num_seqs=max_num_seqs
    )
    vllm_config.parallel_config = ParallelConfig()
    vllm_config.cache_config = SimpleNamespace(use_kda_recoverssm=use_kda_recoverssm)
    vllm_config.num_speculative_tokens = num_speculative_tokens
    vllm_config.num_spec_tokens_for_verification = num_speculative_tokens
    if dynamic_spec_schedule is None:
        vllm_config.speculative_config = None
    else:
        speculative_config = MagicMock()
        speculative_config.uses_dynamic_speculative_decoding.return_value = True
        speculative_config.num_speculative_tokens_per_batch_size = dynamic_spec_schedule
        speculative_config.enable_adaptive_verification = False
        vllm_config.speculative_config = speculative_config
    _split_capture_sizes(vllm_config, legacy_sizes=decode_sizes is None)
    return vllm_config


def _split_capture_sizes(vllm_config: MagicMock, legacy_sizes: bool) -> None:
    """Resolve the prefill and decode sizes, as config resolution does."""
    vllm_config.uniform_decode_query_len = vllm_config.num_speculative_tokens + 1
    vllm_config.get_decode_cudagraph_query_lens = lambda decode_query_len: (
        VllmConfig.get_decode_cudagraph_query_lens(vllm_config, decode_query_len)
    )
    vllm_config.get_varlen_decode_cudagraph_token_sizes = lambda decode_query_len: (
        VllmConfig.get_varlen_decode_cudagraph_token_sizes(
            vllm_config, decode_query_len
        )
    )
    VllmConfig._split_cudagraph_capture_sizes(
        vllm_config,
        legacy_sizes,
        VllmConfig.get_decode_cudagraph_query_lens(
            vllm_config, vllm_config.uniform_decode_query_len
        ),
    )
    vllm_config.compilation_config.post_init_cudagraph_sizes()


def _make_spec_decode_manager(
    monkeypatch,
    decode_query_len: int = _DECODE_QUERY_LEN,
    capture_sizes: list[int] | None = None,
    num_speculative_tokens: int | None = None,
    dynamic_spec_schedule: list[tuple[int, int, int]] | None = None,
    max_num_seqs: int = 8,
    use_kda_recoverssm: bool = False,
    varlen_decode: bool = False,
    decode_sizes: list[int] | None = None,
) -> gpu_cudagraph_utils.CudaGraphManager:
    if num_speculative_tokens is None:
        num_speculative_tokens = decode_query_len - 1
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
    vllm_config = _create_decode_vllm_config(
        capture_sizes or [1, 2, 4, 8, 16, 24],
        num_speculative_tokens=num_speculative_tokens,
        dynamic_spec_schedule=dynamic_spec_schedule,
        max_num_seqs=max_num_seqs,
        use_kda_recoverssm=use_kda_recoverssm,
        decode_sizes=decode_sizes,
    )
    manager = gpu_cudagraph_utils.CudaGraphManager(
        vllm_config=vllm_config,
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        decode_query_lens=VllmConfig.get_decode_cudagraph_query_lens(
            vllm_config, decode_query_len
        ),
        varlen_decode=varlen_decode,
    )
    manager._graphs_captured = True
    return manager


@pytest.mark.parametrize("decode_query_len", [1, 3])
def test_decode_capture_sizes_are_request_counts(monkeypatch, decode_query_len):
    """Each runner captures the uniform decode sizes at its own query length,
    and the mixed sizes alone back other batches; `[]` captures none of a kind."""
    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils.current_platform, "get_global_graph_pool", lambda: None
    )

    def capture_plan(decode_sizes, mixed_sizes):
        vllm_config = _create_decode_vllm_config(
            [1, 2, 4, 8, 16, 24], num_speculative_tokens=2
        )
        compilation_config = vllm_config.compilation_config
        compilation_config.decode_cudagraph_capture_request_sizes = decode_sizes
        compilation_config.prefill_cudagraph_capture_token_sizes = mixed_sizes
        manager = gpu_cudagraph_utils.CudaGraphManager(
            vllm_config=vllm_config,
            device=torch.device("cpu"),
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            decode_query_lens={decode_query_len: 8},
        )
        descs = manager._capture_descs
        return (
            sorted(
                (d.num_reqs, d.num_tokens) for d in descs.get(CUDAGraphMode.FULL, [])
            ),
            sorted(d.num_tokens for d in descs.get(CUDAGraphMode.PIECEWISE, [])),
        )

    q = decode_query_len
    assert capture_plan([1, 2, 5], [8, 16]) == (
        [(1, q), (2, 2 * q), (5, 5 * q)],
        [8, 16],
    )
    assert capture_plan([], [8]) == ([], [8])
    assert capture_plan([2], []) == ([(2, 2 * q)], [])


def test_recoverssm_keeps_mixed_graphs_past_the_decode_token_cap(monkeypatch):
    """KDA RecoverSSM keeps the mixed graphs above max_num_seqs * (num_spec + 1)
    tokens."""

    def mixed_sizes(use_kda_recoverssm: bool) -> list[int]:
        manager = _make_spec_decode_manager(
            monkeypatch, max_num_seqs=2, use_kda_recoverssm=use_kda_recoverssm
        )
        return sorted(
            d.num_tokens for d in manager._capture_descs[CUDAGraphMode.PIECEWISE]
        )

    assert max(mixed_sizes(True)) > 2 * _DECODE_QUERY_LEN
    assert mixed_sizes(True) == mixed_sizes(False)


def test_varlen_decode_graphs_take_the_decode_cap_as_a_token_budget(monkeypatch):
    """Adaptive verification's decode graphs are token-keyed up to the decode
    request cap times the query length, whatever the prefill sizes are."""
    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils.current_platform, "get_global_graph_pool", lambda: None
    )

    def varlen_tokens(prefill_sizes, max_decode_tokens=None):
        vllm_config = _create_decode_vllm_config(
            prefill_sizes,
            num_speculative_tokens=3,
            decode_sizes=[1, 2, 4],
            max_decode_tokens=max_decode_tokens,
        )
        manager = gpu_cudagraph_utils.CudaGraphManager(
            vllm_config=vllm_config,
            device=torch.device("cpu"),
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            decode_query_lens={4: 8},
            varlen_decode=True,
        )
        return sorted(
            d.num_tokens
            for d in manager._capture_descs[CUDAGraphMode.FULL]
            if d.max_query_len is not None
        )

    assert varlen_tokens([8, 64]) == varlen_tokens([24]) == [1, 2, 4, 8, 10, 12, 14, 16]
    # The decode token budget bounds them like uniform decode graphs.
    assert varlen_tokens([24], max_decode_tokens=10) == [1, 2, 4, 8, 10]


def test_decode_graphs_stay_within_the_recorded_max(monkeypatch):
    """A drafter that runs a query length at more requests than the target does
    (DFlash's K + 1 under dynamic speculative decoding) captures no graph wider
    than the recorded max_cudagraph_capture_size, which backends size by."""
    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils.current_platform, "get_global_graph_pool", lambda: None
    )
    vllm_config = _create_decode_vllm_config(
        [1, 2, 4, 8, 16, 24],
        num_speculative_tokens=3,
        dynamic_spec_schedule=[(1, 2, 3), (3, 8, 1)],
        decode_sizes=[1, 2, 4, 8],
    )
    manager = gpu_cudagraph_utils.CudaGraphManager(
        vllm_config=vllm_config,
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        decode_query_lens={4: 8},
    )
    widest = max(d.num_tokens for d in manager._capture_descs[CUDAGraphMode.FULL])
    assert widest <= vllm_config.compilation_config.max_cudagraph_capture_size


@pytest.mark.parametrize(
    "max_decode_tokens,dynamic_spec_schedule",
    [(None, None), (32, None), (40, None), (None, [(1, 2, 3), (3, 16, 1)])],
)
def test_deepseek_v41_metadata_graphs_match_the_forward_graphs(
    monkeypatch, max_decode_tokens, dynamic_spec_schedule
):
    """DeepSeek-V4.1's recorded metadata builds serve exactly the FULL decode
    graphs: a budget-truncated boundary graph has its key, and no key is
    recorded past the budget or the widest query length's reach."""
    from vllm.models.deepseek_v41.nvidia.specialized_decode.runtime import (
        metadata_graphs,
    )

    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils.current_platform, "get_global_graph_pool", lambda: None
    )
    vllm_config = _create_decode_vllm_config(
        [8, 16, 32, 64],
        num_speculative_tokens=3,
        dynamic_spec_schedule=dynamic_spec_schedule,
        max_num_seqs=16,
        decode_sizes=[1, 2, 4, 8, 12, 16],
        max_decode_tokens=max_decode_tokens,
    )
    vllm_config.get_decode_cudagraph_query_lens = lambda q: (
        VllmConfig.get_decode_cudagraph_query_lens(vllm_config, q)
    )
    manager = gpu_cudagraph_utils.CudaGraphManager(
        vllm_config=vllm_config,
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        decode_query_lens=vllm_config.get_decode_cudagraph_query_lens(4),
    )
    forward = {
        d.num_reqs
        for d in manager._capture_descs[CUDAGraphMode.FULL]
        if d.uniform_token_count == 4 and d.num_reqs is not None
    }

    keys = metadata_graphs.AttnMetadataCudaGraphs(vllm_config, 4).capture_keys()

    assert {padded for _, padded, _, _ in keys} == forward
    assert sorted(n for n, _, _, _ in keys) == list(range(1, max(forward) + 1))


def test_decode_graph_must_hold_every_request(monkeypatch):
    """A decode batch with more requests than its tokens imply (prefill context
    parallel shards the tokens) takes no decode graph too small for it, and
    falls back to a token-keyed graph."""
    manager = _make_spec_decode_manager(
        monkeypatch, decode_query_len=1, capture_sizes=[1, 2, 4, 8, 16], max_num_seqs=16
    )
    rank_a = manager.dispatch(
        num_reqs=10, num_tokens=5, uniform_token_count=1, num_active_loras=0
    )
    rank_b = manager.dispatch(
        num_reqs=4, num_tokens=5, uniform_token_count=1, num_active_loras=0
    )
    assert (rank_a.cg_mode, rank_a.num_tokens) == (CUDAGraphMode.PIECEWISE, 8)
    assert (rank_b.cg_mode, rank_b.num_tokens) == (CUDAGraphMode.FULL, 8)


def _dispatch_dp_pair(manager, batches, parallel_config=None):
    allow_ubatching = parallel_config is not None
    votes = []
    for num_reqs, num_tokens, query_len in batches:
        desc = manager.dispatch(num_reqs, num_tokens, query_len, num_active_loras=0)
        # Tokens, mode, uniform length, max query length, ubatching, requests, drafts.
        votes.append(
            torch.tensor(
                [
                    num_tokens,
                    desc.cg_mode.value,
                    query_len,
                    -1,
                    int(allow_ubatching),
                    num_reqs,
                    0,
                ],
                dtype=torch.int32,
            )
        )

    results = []
    with patch.object(dp_utils, "get_dp_group") as group:
        for rank, (num_reqs, num_tokens, query_len) in enumerate(batches):
            peer = 1 - rank

            def all_reduce(tensor, peer=peer):
                tensor[:, peer] += votes[peer]

            group.return_value.cpu_all_reduce_ = all_reduce
            results.append(
                dispatch_cg_and_sync_dp(
                    manager,
                    num_reqs,
                    num_tokens,
                    query_len,
                    dp_size=2,
                    dp_rank=rank,
                    parallel_config=parallel_config,
                    allow_ubatching=allow_ubatching,
                    uniform_decode=query_len == 1,
                )
            )
    return results


@pytest.mark.parametrize(
    ("batches", "expected_mode", "expected_tokens"),
    [
        pytest.param(
            [(2, 1, 1), (3, 2, 1)], CUDAGraphMode.FULL, 4, id="full-fits-after-padding"
        ),
        pytest.param(
            [(10, 5, 1), (4, 2, 1)], CUDAGraphMode.PIECEWISE, 16, id="full-too-small"
        ),
    ],
)
def test_dp_redispatch_agrees_on_a_graph_that_fits(
    monkeypatch, batches, expected_mode, expected_tokens
):
    manager = _make_spec_decode_manager(
        monkeypatch,
        decode_query_len=1,
        capture_sizes=[16],
        decode_sizes=[1, 4, 8],
        max_num_seqs=16,
    )
    results = _dispatch_dp_pair(manager, batches)
    desc = results[0][0]
    assert desc == results[1][0]
    assert (desc.cg_mode, desc.num_tokens) == (expected_mode, expected_tokens)
    max_num_reqs = max(num_reqs for num_reqs, _, _ in batches)
    assert desc.num_reqs is None or desc.num_reqs >= max_num_reqs
    for _, sync in results:
        assert sync is not None and not sync.eager
        assert sync.num_tokens_across_dp.tolist() == [expected_tokens, expected_tokens]


def test_dp_redispatch_without_a_shared_graph_keeps_local_eager_sizes(monkeypatch):
    manager = _make_spec_decode_manager(
        monkeypatch,
        capture_sizes=[1],
        decode_sizes=[1, 2],
        max_num_seqs=2,
        dynamic_spec_schedule=[(1, 1, 2), (2, 2, 0)],
    )
    # Both ranks have FULL graphs for their own query length, but no shared graph.
    batches = [(1, 3, 3), (2, 2, 1)]
    for (desc, sync), (num_reqs, num_tokens, _) in zip(
        _dispatch_dp_pair(manager, batches), batches, strict=True
    ):
        assert desc == BatchExecutionDescriptor(
            CUDAGraphMode.NONE, num_tokens, num_reqs
        )
        assert sync is not None and sync.eager
        assert sync.num_tokens_across_dp.tolist() == [3, 2]


def test_dp_eager_microbatches_keep_local_request_counts(monkeypatch):
    manager = _make_spec_decode_manager(monkeypatch, decode_query_len=1)
    parallel_config = ParallelConfig(enable_dbo=True, dbo_decode_token_threshold=2)
    batches = [(2, 2, 1), (3, 3, 1)]
    # Only whole-batch graphs are available, so both ranks microbatch eagerly.
    results = _dispatch_dp_pair(manager, batches, parallel_config=parallel_config)
    for (desc, sync), (num_reqs, _, _) in zip(results, batches, strict=True):
        assert desc == BatchExecutionDescriptor(
            CUDAGraphMode.NONE, 3, num_reqs, num_ubatches=2
        )
        assert sync is not None and sync.eager
        assert sync.num_reqs == 3
        assert sync.num_tokens_across_dp.tolist() == [3, 3]


def test_uniform_decode_pads_up_to_full_graph(monkeypatch):
    manager = _make_spec_decode_manager(monkeypatch)
    # A non-uniform batch of the same size takes the PIECEWISE graph.
    desc = manager.dispatch(
        num_reqs=5, num_tokens=15, uniform_token_count=None, num_active_loras=0
    )
    assert (desc.cg_mode, desc.num_tokens) == (CUDAGraphMode.PIECEWISE, 16)

    desc = manager.dispatch(
        num_reqs=5,
        num_tokens=15,
        uniform_token_count=_DECODE_QUERY_LEN,
        num_active_loras=0,
    )

    assert desc.cg_mode == CUDAGraphMode.FULL
    assert desc.uniform_token_count == _DECODE_QUERY_LEN
    assert desc.num_tokens == 18
    assert desc.num_reqs == 6


def test_uniform_decode_exact_match_is_not_over_padded(monkeypatch):
    manager = _make_spec_decode_manager(monkeypatch)

    desc = manager.dispatch(
        num_reqs=3,
        num_tokens=9,
        uniform_token_count=_DECODE_QUERY_LEN,
        num_active_loras=0,
    )

    assert desc.cg_mode == CUDAGraphMode.FULL
    assert desc.num_tokens == 9
    assert desc.num_reqs == 3


def test_mixed_batch_never_selects_a_uniform_decode_graph(monkeypatch):
    manager = _make_spec_decode_manager(monkeypatch)

    desc = manager.dispatch(
        num_reqs=2,
        num_tokens=12,
        uniform_token_count=None,
        num_active_loras=0,
    )

    assert desc.cg_mode == CUDAGraphMode.PIECEWISE
    assert desc.uniform_token_count is None
    assert desc.num_tokens == 16


def test_varlen_decode_graph_takes_bounded_decode_batches_only(monkeypatch):
    """A varlen decode graph replays any decode batch within its query-length
    bound. The runner passes no bound for a batch that is not decode-eligible,
    which must not replay one however short the prefill is."""
    manager = _make_spec_decode_manager(monkeypatch, varlen_decode=True)

    def dispatch(max_query_len):
        return manager.dispatch(
            num_reqs=3,
            num_tokens=6,
            uniform_token_count=None,
            num_active_loras=0,
            max_query_len=max_query_len,
        )

    desc = dispatch(_DECODE_QUERY_LEN)
    assert desc.cg_mode == CUDAGraphMode.FULL
    assert desc.max_query_len == _DECODE_QUERY_LEN
    assert dispatch(None).cg_mode == CUDAGraphMode.PIECEWISE
    assert dispatch(_DECODE_QUERY_LEN + 1).cg_mode == CUDAGraphMode.PIECEWISE


def test_varlen_decode_keeps_uniform_decode_graphs(monkeypatch):
    """Under adaptive verification, a batch that verifies every draft is a
    uniform decode batch: it replays the decode graph of its request count
    rather than padding to the next token-keyed graph."""
    manager = _make_spec_decode_manager(monkeypatch, varlen_decode=True)

    desc = manager.dispatch(
        num_reqs=1,
        num_tokens=_DECODE_QUERY_LEN,
        uniform_token_count=_DECODE_QUERY_LEN,
        num_active_loras=0,
        max_query_len=_DECODE_QUERY_LEN,
    )
    assert desc.cg_mode == CUDAGraphMode.FULL
    assert desc.uniform_token_count == _DECODE_QUERY_LEN
    assert desc.num_tokens == _DECODE_QUERY_LEN


@pytest.mark.parametrize(
    "adaptive,num_tokens,has_prefill,decode_eligible,dp_size,peer_query_len",
    [
        (False, 16, False, True, 1, None),
        (True, 16, False, True, 1, None),
        (True, 8, False, True, 1, None),
        (True, 16, True, False, 1, None),
        pytest.param(True, 16, True, True, 1, None, id="decode-eligible-prefill-tail"),
        pytest.param(True, 16, False, True, 2, None, id="dp-peer-prefill"),
        pytest.param(True, 8, False, True, 2, 4, id="dp-peer-longer-decode"),
    ],
)
def test_draft_prefill_matches_shared_target_metadata_shape(
    monkeypatch,
    adaptive,
    num_tokens,
    has_prefill,
    decode_eligible,
    dp_size,
    peer_query_len,
):
    """Draft prefill must reuse the target's padded request layout, even after AV."""
    target = _make_spec_decode_manager(
        monkeypatch,
        decode_query_len=4,
        capture_sizes=[1, 2, 4, 8, 16, 32],
        varlen_decode=adaptive,
    )
    collective_calls = 0

    def all_reduce(tensor):
        nonlocal collective_calls
        collective_calls += 1
        assert collective_calls == 1, "Draft prefill must reuse the target's DP sync"
        tensor[:, 1] = torch.tensor(
            [
                16,
                CUDAGraphMode.PIECEWISE.value
                if peer_query_len is None
                else CUDAGraphMode.FULL.value,
                peer_query_len or 0,
                peer_query_len or -1,
                0,
                4,
                0,
            ]
        )

    monkeypatch.setattr(
        dp_utils, "get_dp_group", lambda: SimpleNamespace(cpu_all_reduce_=all_reduce)
    )
    max_query_len = num_tokens // 4
    target_desc, target_sync = dispatch_cg_and_sync_dp(
        target,
        4,
        num_tokens,
        max_query_len if decode_eligible else None,
        dp_size=dp_size,
        dp_rank=0,
        max_query_len=max_query_len if decode_eligible else None,
    )
    hidden_states = torch.zeros(target_desc.num_tokens, 1)

    class _Speculator(spec_module.TargetDependentARSpeculator):
        max_model_len = 4096

        def load_draft_model(self, target_model, target_attn_layer_names):
            raise NotImplementedError

    speculator = object.__new__(_Speculator)
    speculator.__dict__.update(
        vllm_config=target.vllm_config,
        device=torch.device("cpu"),
        num_speculative_steps=3,
        enable_adaptive_verification=adaptive,
        max_num_reqs=8,
        dp_size=dp_size,
        dp_rank=0,
        pcp_manager=None,
        hidden_states=torch.empty_like(hidden_states),
        last_token_indices=None,
        current_draft_step=None,
        input_buffers=None,
        early_exit=None,
        _copy_request_inputs=lambda *a, **kw: None,
    )
    speculator.init_cudagraph_manager(CUDAGraphMode.FULL_AND_PIECEWISE)
    assert speculator.prefill_cudagraph_manager is not None
    speculator.prefill_cudagraph_manager._graphs_captured = True
    batch = SimpleNamespace(
        num_reqs=4,
        num_tokens=num_tokens,
        num_tokens_after_padding=target_desc.num_tokens,
        num_scheduled_tokens=torch.full((4,), max_query_len).numpy(),
        seq_lens_cpu_upper_bound=torch.full((8,), 128),
        idx_mapping=None,
        has_prefill=has_prefill,
        decode_graph_eligible=decode_eligible,
    )
    monkeypatch.setattr(spec_module, "prepare_prefill_inputs", lambda *a: None)
    dispatch = spec_module.dispatch_cg_and_sync_dp

    class Dispatched(Exception):
        pass

    def stop_after_dispatch(*args, **kwargs):
        raise Dispatched(dispatch(*args, **kwargs)[0])

    monkeypatch.setattr(spec_module, "dispatch_cg_and_sync_dp", stop_after_dispatch)
    with pytest.raises(Dispatched) as result:
        spec_module.TargetDependentARSpeculator.propose(
            speculator,
            batch,
            {},
            {},
            hidden_states,
            None,
            num_sampled=None,
            num_rejected=None,
            last_sampled=None,
            next_prefill_tokens=None,
            temperature=None,
            seeds=None,
            dp_sync_state=target_sync,
        )

    assert result.value.args[0] == target_desc
    if dp_size > 1:
        assert collective_calls == 1
        assert target_sync is not None
        assert target_sync.max_query_len == peer_query_len


def test_mixed_batch_at_decode_only_token_count_still_gets_a_graph(monkeypatch):
    """A mixed batch must not fall to eager where only decode graphs are staged.

    `round_up(size, decode_query_len)` lands FULL decode graphs on token counts
    the PIECEWISE ladder never uses -- with capture sizes [1, 2, 4, 8, 16, 24]
    and query length 3, FULL covers 3, 6, 9 and 18 while PIECEWISE has only
    1, 2, 4, 8, 16, 24. Building each mode's candidate ranges independently keeps
    a PIECEWISE graph reachable there. Deriving the ranges from the staged sizes
    instead offers a mixed batch nothing but decode descriptors, whose
    `uniform_token_count` it can never match, so it runs fully eager.
    """
    manager = _make_spec_decode_manager(monkeypatch)

    decode_only_token_counts = sorted(
        {desc.num_tokens for desc in manager._capture_descs[CUDAGraphMode.FULL]}
        - {desc.num_tokens for desc in manager._capture_descs[CUDAGraphMode.PIECEWISE]}
    )
    # Guard the premise: with no such token counts this test would cover nothing.
    assert decode_only_token_counts

    for num_tokens in decode_only_token_counts:
        desc = manager.dispatch(
            num_reqs=1,
            num_tokens=num_tokens,
            uniform_token_count=None,
            num_active_loras=0,
        )
        assert desc.cg_mode == CUDAGraphMode.PIECEWISE, num_tokens
        assert desc.uniform_token_count is None, num_tokens
        assert desc.num_tokens >= num_tokens, num_tokens


def test_uniform_decode_beyond_capture_ladder_falls_back(monkeypatch):
    manager = _make_spec_decode_manager(monkeypatch)

    desc = manager.dispatch(
        num_reqs=9,
        num_tokens=27,
        uniform_token_count=_DECODE_QUERY_LEN,
        num_active_loras=0,
    )

    assert desc.cg_mode == CUDAGraphMode.NONE


def test_dynamic_spec_decode_shared_token_count_stays_reachable(monkeypatch):
    """Every captured decode graph must remain reachable from dispatch().

    Under dynamic speculative decoding `decode_query_lens` is a list, and the
    staging loop rounds each capture size up to *every* query length. Several
    decode graphs therefore land on the same `num_tokens` -- e.g. capture size
    2 stages both `round_up(2, 1) == 2` and `round_up(2, 2) == 2`. Building
    the candidate ranges one descriptor at a time would give all but the first
    of those an empty range, so they would never enter a candidate list and
    their batches would silently fall through to PIECEWISE.
    """
    manager = _make_spec_decode_manager(
        monkeypatch,
        decode_query_len=4,
        capture_sizes=[2, 4, 6, 8],
        num_speculative_tokens=3,
        # max_num_seqs is 8, and K narrows as the batch grows, so the schedule
        # covers K 3, 2, 1 and 0, giving decode_query_lens [1, 2, 3, 4].
        dynamic_spec_schedule=[(1, 2, 3), (3, 4, 2), (5, 6, 1), (7, 8, 0)],
    )

    full_descs = manager._capture_descs[CUDAGraphMode.FULL]
    by_num_tokens: dict[int, list] = defaultdict(list)
    for desc in full_descs:
        by_num_tokens[desc.num_tokens].append(desc)
    # Guard the premise: without collisions this test would not cover the bug.
    assert any(len(descs) > 1 for descs in by_num_tokens.values())

    for desc in full_descs:
        assert desc.num_reqs is not None
        assert (
            manager.dispatch(
                num_reqs=desc.num_reqs,
                num_tokens=desc.num_tokens,
                uniform_token_count=desc.uniform_token_count,
                num_active_loras=0,
            )
            == desc
        ), desc


@pytest.mark.parametrize("specialize", [False, True])
def test_speculator_replays_graph_for_runtime_width(monkeypatch, specialize):
    """Equal batch shapes must replay the graph captured for the selected K."""
    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils.current_platform, "get_global_graph_pool", lambda: object()
    )
    monkeypatch.setattr(gpu_cudagraph_utils, "get_offloader", MagicMock)
    monkeypatch.setattr(
        spec_cudagraph_utils, "prepare_inputs_to_capture", lambda *a, **kw: ({}, {})
    )
    forward = MagicMock()
    replayed_widths: list[int] = []

    def capture(manager, create_forward_fn, progress_bar_desc):
        for desc in manager._capture_descs[CUDAGraphMode.FULL]:
            create_forward_fn(desc)(CUDAGraphMode.FULL)
            k = forward.call_args.kwargs["num_speculative_steps"]
            graph = MagicMock()
            graph.replay.side_effect = lambda k=k: replayed_widths.append(k)
            manager.graphs[desc] = graph
        manager._graphs_captured = True

    monkeypatch.setattr(gpu_cudagraph_utils.CudaGraphManager, "capture", capture)
    manager = spec_cudagraph_utils.SpeculatorCudaGraphManager(
        _create_decode_vllm_config(
            capture_sizes=[8],
            num_speculative_tokens=4,
            dynamic_spec_schedule=[(1, 2, 4), (3, 4, 2), (5, 6, 1), (7, 8, 0)],
            decode_sizes=[1, 4, 8],
        ),
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        decode_query_lens={1: 8},
    )
    manager.capture(
        forward,
        MagicMock(),
        MagicMock(),
        MagicMock(),
        [],
        MagicMock(),
        specialize_spec_tokens=specialize,
    )
    # Batch 2 pads to 4, so that graph needs both K=4 and K=2. Batches
    # padding to 8 only use K=0 or K=1 and never enter multi-step decode.
    captured = [
        (c.args[0], c.kwargs["num_speculative_steps"]) for c in forward.call_args_list
    ]
    if specialize:
        assert captured == [(4, 4), (4, 2), (1, 4)]
    else:
        assert captured == [(8, 4), (4, 4), (1, 4)]

    for n, k in [(3, 2), (2, 4), (4, 2), (3, 3)]:
        desc, _ = dispatch_cg_and_sync_dp(
            manager,
            num_reqs=n,
            num_tokens=n,
            uniform_token_count=1,
            dp_size=1,
            dp_rank=0,
        )
        desc = manager.specialize_spec_tokens(desc, k)
        captured_k = k if specialize else 4
        if (4, captured_k) in captured:
            assert desc.cg_mode == CUDAGraphMode.FULL
            assert desc.num_tokens == 4
            manager.run_fullgraph(desc)
            assert replayed_widths[-1] == captured_k
        else:
            assert desc.cg_mode == CUDAGraphMode.NONE


@pytest.mark.parametrize(
    "decode_query_len,capture_sizes",
    [(1, [1, 2, 4, 8]), (2, [2, 4, 8, 16]), (8, [8, 16, 32, 64])],
)
def test_divisor_query_len_dispatch_is_unchanged(
    monkeypatch, decode_query_len, capture_sizes
):
    manager = _make_spec_decode_manager(
        monkeypatch,
        decode_query_len=decode_query_len,
        capture_sizes=capture_sizes,
    )

    max_reqs = capture_sizes[-1] // decode_query_len
    for num_reqs in range(1, max_reqs + 1):
        num_tokens = num_reqs * decode_query_len
        desc = manager.dispatch(
            num_reqs=num_reqs,
            num_tokens=num_tokens,
            uniform_token_count=decode_query_len,
            num_active_loras=0,
        )
        expected = min(s for s in capture_sizes if s >= num_tokens)
        assert desc.cg_mode == CUDAGraphMode.FULL, num_tokens
        assert desc.num_tokens == expected, num_tokens
        assert desc.num_reqs == expected // decode_query_len, num_tokens


def test_cudagraph_candidates_skip_sizes_exceeding_max_model_len(monkeypatch):
    """Full/mixed CUDA graph candidates must not exceed max_num_reqs * max_model_len."""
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
    vllm_config = _create_decode_vllm_config(
        [1, 8, 512],
        num_speculative_tokens=0,
        max_num_seqs=1,
        max_model_len=448,
    )

    with patch.object(gpu_cudagraph_utils.logger, "warning") as warning:
        manager = gpu_cudagraph_utils.CudaGraphManager(
            vllm_config=vllm_config,
            device=torch.device("cpu"),
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            decode_query_lens={1: 1},
        )
    warning.assert_called_once()
    assert warning.call_args.args[1:] == ([512], 448)

    all_descs = [desc for descs in manager._capture_descs.values() for desc in descs]
    assert all(desc.num_tokens <= 448 for desc in all_descs)
    assert any(desc.num_tokens == 8 for desc in all_descs)


def test_decoder_replay_skips_duplicate_warmup_across_ubatches(monkeypatch):
    """Under DBO, ubatch 1 shares the same replay layers and sizes as ubatch 0
    and skips repeating eager warmup before capturing."""
    from vllm.models.deepseek_v41.decoder_replay_layers import (
        DecoderReplayLayers,
        ReplayBatch,
    )
    from vllm.models.deepseek_v41.nvidia.decoder_replay_cudagraph import (
        DecoderReplayCudaGraphManager,
    )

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
    def fake_graph_capture(*args, **kwargs):
        yield SimpleNamespace(stream=MagicMock())

    monkeypatch.setattr(gpu_cudagraph_utils, "graph_capture", fake_graph_capture)
    monkeypatch.setattr(gpu_cudagraph_utils, "is_global_first_rank", lambda: False)

    compilation = CompilationConfig(
        decoder_replay_cudagraph_capture_sizes=[4, 8],
        use_breakable_cudagraph=True,
    )
    cfg = MagicMock(spec=VllmConfig)
    cfg.compilation_config = compilation
    cfg.scheduler_config = MagicMock(max_num_seqs=2, max_num_batched_tokens=64)
    cfg.model_config.hf_config = MagicMock(hc_mult=2, hidden_size=8)
    cfg.model_config.dtype = torch.float32
    cfg.model_config.max_model_len = 64
    cfg.kernel_config.moe_backend = "humming"
    cfg.parallel_config = ParallelConfig()
    cfg.speculative_config = None
    cfg.num_speculative_tokens = 0
    cfg.use_cumem_cudagraph_pool = False

    calls: list[tuple[int, CUDAGraphMode, int]] = []
    layers = DecoderReplayLayers(4, lambda *a: a, MagicMock(), set(), "swa")
    m0 = DecoderReplayCudaGraphManager(cfg, torch.device("cpu"), layers, ubatch_idx=0)
    m1 = DecoderReplayCudaGraphManager(cfg, torch.device("cpu"), layers, ubatch_idx=1)

    for idx, mgr in enumerate((m0, m1)):

        def make_runner(ubatch_idx: int):
            def runner(*inputs):
                from vllm.forward_context import get_forward_context

                mode = get_forward_context().cudagraph_runtime_mode
                calls.append((ubatch_idx, mode, inputs[0].shape[0]))
                return inputs

            return runner

        mgr.breakable_cg_runner = make_runner(idx)  # type: ignore[assignment]

    from dataclasses import dataclass

    @dataclass
    class _FakeForwardContext:
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE

    def prepare(desc, ubatch_idx: int):
        fc = _FakeForwardContext(cudagraph_runtime_mode=CUDAGraphMode.NONE)
        layers.set_replay_batch(
            ReplayBatch(torch.arange(desc.num_tokens), fc), ubatch_idx
        )

    m0.capture_replay_graphs(lambda d: prepare(d, 0))
    m1.capture_replay_graphs(lambda d: prepare(d, 1))

    m0_warmups = [c for c in calls if c[0] == 0 and c[1] == CUDAGraphMode.NONE]
    m0_captures = [c for c in calls if c[0] == 0 and c[1] == CUDAGraphMode.PIECEWISE]
    m1_warmups = [c for c in calls if c[0] == 1 and c[1] == CUDAGraphMode.NONE]
    m1_captures = [c for c in calls if c[0] == 1 and c[1] == CUDAGraphMode.PIECEWISE]

    assert len(m0_warmups) == 2
    assert len(m0_captures) == 2
    assert m1_warmups == []
    assert len(m1_captures) == 2

    # release_graphs clears warmed sizes so a subsequent recapture re-warms.
    m1.release_graphs()
    calls.clear()
    m1.capture_replay_graphs(lambda d: prepare(d, 1))
    assert len([c for c in calls if c[1] == CUDAGraphMode.NONE]) == 2


def _make_warmup_test_manager(
    monkeypatch: pytest.MonkeyPatch,
    *,
    full_descs: list[BatchExecutionDescriptor] | None = None,
    piecewise_descs: list[BatchExecutionDescriptor] | None = None,
    cudagraph_num_of_warmups: int = 1,
    manager_cls: type[gpu_cudagraph_utils.CudaGraphManager] = (
        gpu_cudagraph_utils.CudaGraphManager
    ),
) -> gpu_cudagraph_utils.CudaGraphManager:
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
    vllm_config = _create_vllm_config()
    vllm_config.compilation_config.cudagraph_num_of_warmups = cudagraph_num_of_warmups
    mode = (
        CUDAGraphMode.FULL_AND_PIECEWISE
        if full_descs and piecewise_descs
        else CUDAGraphMode.PIECEWISE
        if piecewise_descs
        else CUDAGraphMode.FULL
    )
    manager = manager_cls(
        vllm_config=vllm_config,
        device=torch.device("cpu"),
        cudagraph_mode=mode,
        decode_query_lens={1: 4},
    )
    manager._capture_descs = {}
    if piecewise_descs is not None:
        manager._capture_descs[CUDAGraphMode.PIECEWISE] = sorted(
            piecewise_descs, key=lambda d: d.num_tokens, reverse=True
        )
    if full_descs is not None:
        manager._capture_descs[CUDAGraphMode.FULL] = sorted(
            full_descs, key=lambda d: d.num_tokens, reverse=True
        )
    return manager


def _capture_and_record(
    manager: gpu_cudagraph_utils.CudaGraphManager,
) -> tuple[
    list[BatchExecutionDescriptor],
    list[BatchExecutionDescriptor],
    dict[BatchExecutionDescriptor, int],
]:
    warmed: list[BatchExecutionDescriptor] = []
    captured: list[BatchExecutionDescriptor] = []
    prepare_counts: dict[BatchExecutionDescriptor, int] = defaultdict(int)

    def create_forward_fn(desc: BatchExecutionDescriptor):
        prepare_counts[desc] += 1

        def forward_fn(cg_mode: CUDAGraphMode) -> None:
            if cg_mode == CUDAGraphMode.NONE:
                warmed.append(desc)
            else:
                captured.append(desc)

        return forward_fn

    @contextmanager
    def fake_graph_capture(*args, **kwargs):
        yield SimpleNamespace(stream=MagicMock())

    with (
        patch.object(gpu_cudagraph_utils, "graph_capture", fake_graph_capture),
        patch.object(gpu_cudagraph_utils, "current_stream", return_value=MagicMock()),
        patch.object(gpu_cudagraph_utils, "get_offloader", return_value=MagicMock()),
        patch.object(gpu_cudagraph_utils, "is_global_first_rank", return_value=False),
        patch.object(gpu_cudagraph_utils.torch.cuda, "CUDAGraph"),
        patch.object(
            gpu_cudagraph_utils.torch.cuda, "graph", return_value=nullcontext()
        ),
    ):
        gpu_cudagraph_utils.CudaGraphManager.capture(manager, create_forward_fn)

    return warmed, captured, prepare_counts


def test_full_warmup_deduplicates_regimes_and_warms_boundaries(monkeypatch):
    """FULL capture warms largest num_tokens per group, all num_tokens <= 16,
    and one representative per (align_class, breakpoint_interval) for
    num_tokens > 16."""
    monkeypatch.delenv("VLLM_CUDAGRAPH_WARMUP_ALL", raising=False)
    req_sizes = [
        1,
        2,
        3,
        4,
        6,
        7,
        8,
        10,
        11,
        12,
        14,
        15,
        16,
        18,
        19,
        20,
        22,
        23,
        24,
        26,
        27,
        28,
        30,
        31,
        32,
        34,
        35,
        36,
        38,
        39,
        40,
        42,
        43,
        46,
        48,
        51,
        54,
        56,
        59,
        62,
        64,
    ]
    descs = [
        BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL,
            num_tokens=n * q,
            num_reqs=n,
            uniform_token_count=q,
        )
        for q in (1, 2, 3, 4, 5, 6)
        for n in req_sizes
    ]
    manager = _make_warmup_test_manager(monkeypatch, full_descs=descs)
    warmed, captured, prepare_counts = _capture_and_record(manager)

    assert len(captured) == len(descs) == 246
    assert len(warmed) == 119
    warmed_set = set(warmed)

    # Largest num_tokens per uniform_token_count always warms.
    for q in (1, 2, 3, 4, 5, 6):
        largest = max(
            (d for d in descs if d.uniform_token_count == q),
            key=lambda d: d.num_tokens,
        )
        assert largest in warmed_set

    # Every num_tokens <= 16 warms.
    for desc in descs:
        if desc.num_tokens <= 16:
            assert desc in warmed_set

    # For num_tokens > 16, each (uniform_token_count, align_class, interval_id)
    # warms exactly once on its largest num_tokens descriptor.
    by_regime: dict[tuple[int | None, int, int], list[BatchExecutionDescriptor]] = (
        defaultdict(list)
    )
    breakpoints = manager._warmup_breakpoints
    for desc in descs:
        if desc.num_tokens > 16:
            align_class = min(16, desc.num_tokens & -desc.num_tokens)
            by_regime[
                (
                    desc.uniform_token_count,
                    align_class,
                    interval_index(desc.num_tokens, breakpoints),
                )
            ].append(desc)

    for group in by_regime.values():
        group_warmed = [d for d in group if d in warmed_set]
        expected_largest = max(group, key=lambda d: d.num_tokens)
        assert group_warmed == [expected_largest]

    # Skipped descriptors prepare inputs only once (for capture).
    for desc in descs:
        assert prepare_counts[desc] == (2 if desc in warmed_set else 1)


def test_full_warmup_separates_structural_dimensions(monkeypatch):
    """Distinct (uniform_token_count, max_query_len, num_ubatches, num_active_loras)
    groups each warm independently, while duplicates within a group skip warmup."""
    monkeypatch.delenv("VLLM_CUDAGRAPH_WARMUP_ALL", raising=False)
    # 64 and 48 share (align_class=16, interval=(32..64]); 64 warms, 48 skips per group.
    groups = [
        dict(
            uniform_token_count=2,
            max_query_len=None,
            num_ubatches=1,
            num_active_loras=0,
        ),
        dict(
            uniform_token_count=None,
            max_query_len=2,
            num_ubatches=1,
            num_active_loras=0,
        ),
        dict(
            uniform_token_count=None,
            max_query_len=None,
            num_ubatches=1,
            num_active_loras=0,
        ),
        dict(
            uniform_token_count=2,
            max_query_len=None,
            num_ubatches=2,
            num_active_loras=0,
        ),
        dict(
            uniform_token_count=2,
            max_query_len=None,
            num_ubatches=1,
            num_active_loras=1,
        ),
    ]
    descs = [
        BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL,
            num_tokens=num_tokens,
            num_reqs=num_tokens // 2,
            **group,
        )
        for group in groups
        for num_tokens in (64, 48)
    ]
    manager = _make_warmup_test_manager(monkeypatch, full_descs=descs)
    manager.ubatch_runner = MagicMock(capture_stream=MagicMock())

    warmed, captured, _ = _capture_and_record(manager)

    assert len(captured) == len(descs) == 10
    assert len(warmed) == len(groups) == 5
    assert all(d.num_tokens == 64 for d in warmed)


def test_full_warmup_release_graphs_resets_regimes(monkeypatch):
    """release_graphs() clears warmed regimes so recapture re-warms each regime."""
    monkeypatch.delenv("VLLM_CUDAGRAPH_WARMUP_ALL", raising=False)
    descs = [
        BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL, num_tokens=t, num_reqs=t, uniform_token_count=1
        )
        for t in (64, 48)
    ]
    manager = _make_warmup_test_manager(monkeypatch, full_descs=descs)

    warmed_first, _, _ = _capture_and_record(manager)
    assert [d.num_tokens for d in warmed_first] == [64]

    manager.release_graphs()
    assert manager._warmed_full_regimes == set()

    warmed_second, captured_second, _ = _capture_and_record(manager)
    assert [d.num_tokens for d in warmed_second] == [64]
    assert [d.num_tokens for d in captured_second] == [64, 48]


def test_full_warmup_all_env_var_restores_warm_all(monkeypatch):
    """VLLM_CUDAGRAPH_WARMUP_ALL=1 forces eager warmup on every FULL descriptor
    and is excluded from compile_factors()."""
    monkeypatch.setenv("VLLM_CUDAGRAPH_WARMUP_ALL", "1")
    assert "VLLM_CUDAGRAPH_WARMUP_ALL" not in envs.compile_factors()

    descs = [
        BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL, num_tokens=t, num_reqs=t, uniform_token_count=1
        )
        for t in (64, 48)
    ]
    manager = _make_warmup_test_manager(monkeypatch, full_descs=descs)
    warmed, captured, _ = _capture_and_record(manager)

    assert [d.num_tokens for d in warmed] == [64, 48]
    assert [d.num_tokens for d in captured] == [64, 48]


def test_full_warmup_zero_warmups_and_piecewise_preserved(monkeypatch):
    """cudagraph_num_of_warmups=0 skips FULL eager warmup while PIECEWISE always
    warms every descriptor regardless of cudagraph_num_of_warmups or dedup."""
    monkeypatch.delenv("VLLM_CUDAGRAPH_WARMUP_ALL", raising=False)
    pw_descs = [
        BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.PIECEWISE, num_tokens=t, num_reqs=None
        )
        for t in (64, 48)
    ]
    full_descs = [
        BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL, num_tokens=t, num_reqs=t, uniform_token_count=1
        )
        for t in (64, 48, 8)
    ]

    manager_zero = _make_warmup_test_manager(
        monkeypatch,
        full_descs=full_descs,
        piecewise_descs=pw_descs,
        cudagraph_num_of_warmups=0,
    )
    warmed_zero, captured_zero, _ = _capture_and_record(manager_zero)
    assert [d for d in warmed_zero if d.cg_mode == CUDAGraphMode.FULL] == []
    assert [
        d.num_tokens for d in warmed_zero if d.cg_mode == CUDAGraphMode.PIECEWISE
    ] == [64, 48]
    assert len(captured_zero) == len(pw_descs) + len(full_descs)

    manager_one = _make_warmup_test_manager(
        monkeypatch,
        piecewise_descs=pw_descs,
        cudagraph_num_of_warmups=1,
    )
    warmed_pw, captured_pw, _ = _capture_and_record(manager_one)
    assert [d.num_tokens for d in warmed_pw] == [64, 48]
    assert [d.num_tokens for d in captured_pw] == [64, 48]


def test_speculator_full_warmup_separates_speculative_depths(monkeypatch):
    """SpeculatorCudaGraphManager warms each speculative depth independently."""
    monkeypatch.delenv("VLLM_CUDAGRAPH_WARMUP_ALL", raising=False)
    descs: list[BatchExecutionDescriptor] = [
        SpeculatorBatchDescriptor(
            cg_mode=CUDAGraphMode.FULL,
            num_tokens=t,
            num_reqs=t,
            uniform_token_count=1,
            num_speculative_tokens=k,
        )
        for t in (64, 48)
        for k in (4, 2)
    ]
    manager = _make_warmup_test_manager(
        monkeypatch,
        full_descs=descs,
        manager_cls=SpeculatorCudaGraphManager,
    )
    warmed, captured, _ = _capture_and_record(manager)

    assert len(captured) == 4
    assert [
        (d.num_tokens, d.num_speculative_tokens)
        for d in warmed
        if isinstance(d, SpeculatorBatchDescriptor)
    ] == [(64, 4), (64, 2)]


def test_full_warmup_runs_deduplicated_pre_capture_planners_on_skip(monkeypatch):
    """Skipped FULL descriptors run deduplicated CudagraphPreCapturePlanners
    outside CUDA graph capture, while warmed descriptors do not re-invoke them."""
    monkeypatch.delenv("VLLM_CUDAGRAPH_WARMUP_ALL", raising=False)
    calls: list[tuple[str, int, str]] = []

    class FakePlanner(torch.nn.Module):
        def __init__(self, key: str, tag: str) -> None:
            super().__init__()
            self._key = key
            self._tag = tag

        def cudagraph_pre_capture_key(self) -> str:
            return self._key

        def prepare_for_cudagraph_capture(
            self, num_tokens: int, attn_metadata: dict[str, object] | None
        ) -> None:
            marker = attn_metadata["marker"] if attn_metadata is not None else "missing"
            calls.append((self._tag, num_tokens, marker))

    model = torch.nn.Sequential(
        FakePlanner("swa", "swa-0"),
        FakePlanner("swa", "swa-1"),  # duplicate key: must be deduplicated
        FakePlanner("compressed", "comp-0"),
    )
    descs = [
        BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL, num_tokens=t, num_reqs=t, uniform_token_count=1
        )
        for t in (64, 48, 32)
    ]
    manager = _make_warmup_test_manager(monkeypatch, full_descs=descs)
    manager.configure_warmup_breakpoints(model=model)

    events: list[tuple[str, int]] = []

    def create_forward_fn(desc: BatchExecutionDescriptor):
        manager._set_capture_attn_metadatas(
            [(desc.num_tokens, {"marker": f"tok-{desc.num_tokens}"})]
        )

        def forward_fn(cg_mode: CUDAGraphMode) -> None:
            events.append((cg_mode.name, desc.num_tokens))

        return forward_fn

    @contextmanager
    def fake_graph_capture(*args, **kwargs):
        yield SimpleNamespace(stream=MagicMock())

    with (
        patch.object(gpu_cudagraph_utils, "graph_capture", fake_graph_capture),
        patch.object(gpu_cudagraph_utils, "current_stream", return_value=MagicMock()),
        patch.object(gpu_cudagraph_utils, "get_offloader", return_value=MagicMock()),
        patch.object(gpu_cudagraph_utils, "is_global_first_rank", return_value=False),
        patch.object(gpu_cudagraph_utils.torch.cuda, "CUDAGraph"),
        patch.object(
            gpu_cudagraph_utils.torch.cuda, "graph", return_value=nullcontext()
        ),
    ):
        gpu_cudagraph_utils.CudaGraphManager.capture(manager, create_forward_fn)

    # 64 and 32 are warmed (interval (32, 64] vs [1..32]); 48 skips warmup and
    # triggers each unique planner once outside capture.
    assert events == [
        ("NONE", 64),
        ("FULL", 64),
        ("FULL", 48),
        ("NONE", 32),
        ("FULL", 32),
    ]
    assert calls == [
        ("swa-0", 48, "tok-48"),
        ("comp-0", 48, "tok-48"),
    ]
    assert manager._pending_pre_capture_metadatas == ()


def test_collect_pre_capture_planners_includes_tp_communicator(monkeypatch):
    """TP device_communicator sub-communicators implementing
    CudagraphPreCapturePlanner are automatically collected."""
    from vllm.v1.worker.gpu.cudagraph_regimes import collect_pre_capture_planners

    prepared: list[int] = []

    class FakePcieArComm:
        def cudagraph_pre_capture_key(self):
            return (type(self), id(self))

        def prepare_for_cudagraph_capture(self, num_tokens: int, attn_metadata) -> None:
            prepared.append(num_tokens)

    ar_comm = FakePcieArComm()
    fake_tp_group = SimpleNamespace(
        device_communicator=SimpleNamespace(
            fi_pcie_ipc_ar_comm=ar_comm,
            fi_pcie_ipc_ag_comm=None,
        )
    )

    import vllm.distributed.parallel_state as parallel_state

    monkeypatch.setattr(parallel_state, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: fake_tp_group)

    planners = collect_pre_capture_planners(None, None)
    assert planners == (ar_comm,)
    planners[0].prepare_for_cudagraph_capture(85, None)
    assert prepared == [85]


def test_collect_pre_capture_planners_scopes_to_model_modules(monkeypatch):
    """When `model` is passed, unrelated layers in `static_forward_context`
    (such as a `prefill_context_kv_only` draft model whose weights were freed)
    must not be collected into target-model pre-capture planners."""
    from vllm.v1.worker.gpu.cudagraph_regimes import collect_pre_capture_planners

    class FakePlanner(torch.nn.Module):
        def __init__(self, key: str) -> None:
            super().__init__()
            self._key = key

        def cudagraph_pre_capture_key(self) -> str:
            return self._key

        def prepare_for_cudagraph_capture(self, num_tokens: int, attn_metadata) -> None:
            pass

    target_planner = FakePlanner("target")
    draft_planner = FakePlanner("draft-freed")
    target_model = torch.nn.Sequential(target_planner)
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            static_forward_context={
                "target.0": target_planner,
                "draft.0": draft_planner,
            }
        )
    )

    import vllm.distributed.parallel_state as parallel_state

    monkeypatch.setattr(parallel_state, "model_parallel_is_initialized", lambda: False)

    assert collect_pre_capture_planners(target_model, vllm_config) == (target_planner,)
    assert collect_pre_capture_planners(None, vllm_config) == (
        target_planner,
        draft_planner,
    )


def test_dbo_helpers_ignore_other_threads_contexts(monkeypatch):
    """DBO thread-context helpers return defaults on non-DBO threads even while
    peer DBO worker threads have active contexts registered."""
    from vllm.v1.worker import ubatching

    fake_ctx = SimpleNamespace(id=0, token_offset=16, num_yields=3)
    monkeypatch.setattr(ubatching, "_CURRENT_CONTEXTS", [fake_ctx])
    monkeypatch.setattr(ubatching, "_THREAD_ID_TO_CONTEXT", {-999: 0})
    monkeypatch.setattr(ubatching, "_SCHEDULE", "default")

    assert not ubatching.dbo_enabled()
    assert ubatching.dbo_current_ubatch_id() == 0
    assert ubatching.dbo_current_ubatch_token_offset() == 0
    assert ubatching.dbo_yield_count() == 0
    buf = torch.arange(10)
    assert torch.equal(ubatching.dbo_token_rows(buf), buf)


def test_varlen_decode_captures_logits_within_byte_budget(monkeypatch):
    """Varlen FULL decode graphs capture in-graph logits up to
    CAPTURED_LOGITS_MAX_BYTES (128 MiB default, covering B=68 M=408 BF16)
    and cleanly skip wider buckets."""
    assert gpu_cudagraph_utils.CAPTURED_LOGITS_MAX_BYTES == 128 << 20
    assert (gpu_cudagraph_utils.CAPTURED_LOGITS_MAX_BYTES // (129280 * 2)) >= 408
    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils.current_platform,
        "get_global_graph_pool",
        lambda: None,
    )
    monkeypatch.setattr(gpu_cudagraph_utils, "CAPTURED_LOGITS_MAX_BYTES", 259 * 2 * 16)

    vllm_config = _create_vllm_config()
    vllm_config.model_config.supports_multimodal_inputs = False
    vllm_config.model_config.enable_prompt_embeds = False
    vllm_config.compilation_config.cudagraph_capture_sizes = [240, 256, 320]
    vllm_config.compilation_config.max_cudagraph_capture_size = 320

    manager = gpu_cudagraph_utils.ModelCudaGraphManager(
        vllm_config=vllm_config,
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL,
        decode_query_lens={6: 64},
    )
    desc_240 = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=240, num_reqs=64, max_query_len=6
    )
    desc_256 = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=256, num_reqs=64, max_query_len=6
    )
    desc_320 = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=320, num_reqs=64, max_query_len=6
    )
    manager._capture_descs[CUDAGraphMode.FULL] = [desc_320, desc_256, desc_240]

    capturing = {"active": False}
    monkeypatch.setattr(
        gpu_cudagraph_utils.torch.cuda,
        "is_current_stream_capturing",
        lambda: capturing["active"],
    )

    def fake_super_capture(self, create_forward_fn, progress_bar_desc=None):
        # Warmup pass (eager), then capture pass for each descriptor.
        for desc in [desc_320, desc_256, desc_240]:
            fn = create_forward_fn(desc)
            capturing["active"] = False
            fn(CUDAGraphMode.FULL)
            capturing["active"] = True
            fn(CUDAGraphMode.FULL)
        capturing["active"] = False

    monkeypatch.setattr(
        gpu_cudagraph_utils.CudaGraphManager, "capture", fake_super_capture
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "prepare_inputs_to_capture",
        lambda *args, **kwargs: ({}, {}),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils, "set_forward_context", lambda *a, **kw: nullcontext()
    )

    class TinyModel(torch.nn.Module):
        def forward(self, input_ids, positions, **kwargs):
            return torch.ones((input_ids.shape[0], 4), dtype=torch.bfloat16)

    class TinyModelState:
        def prepare_inputs(self, *args, **kwargs):
            return {}

        def prepare_dummy_inputs(self, num_reqs, num_tokens):
            return {}

        def compute_sample_logits(self, hidden_states):
            return torch.full((hidden_states.shape[0], 16), 3.0, dtype=torch.bfloat16)

    input_buffers = InputBuffers(
        max_num_reqs=64, max_num_tokens=320, device=torch.device("cpu")
    )
    manager.capture(
        model=TinyModel(),
        model_state=TinyModelState(),
        input_buffers=input_buffers,
        intermediate_tensors=None,
        block_tables=SimpleNamespace(cp_size=1),
        attn_groups=[],
        kv_cache_config=MagicMock(spec=KVCacheConfig),
        capture_logits=True,
    )

    assert manager.logits is not None
    assert manager.logits.shape == (259, 16)
    assert desc_240 in manager.logits_descs
    assert desc_256 in manager.logits_descs
    assert desc_320 not in manager.logits_descs
    assert manager.captured_logits(desc_240).shape == (240, 16)
    assert manager.captured_logits(desc_256).shape == (256, 16)
    assert manager.captured_logits(desc_320) is None


def test_sample_uses_captured_logits_for_trimmed_adaptive_verification():
    """Trimmed adaptive-verification pure-decode batches keep an untrimmed host
    cu_num_logits_np upper bound, so sample() must check logits_indices length."""
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    captured_calls: list[torch.Tensor] = []
    compute_calls: list[torch.Tensor] = []

    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.vocab_sharded_verifier = None
    runner.batch_sharder = None
    runner.masked_token_ids = None
    runner.structured_outputs_worker = None
    fake_output = SimpleNamespace(
        num_sampled=torch.ones(58, dtype=torch.int32),
        num_rejected=torch.zeros(58, dtype=torch.int32),
    )

    def _fake_sampler(logits, batch):
        captured_calls.append(logits)
        return fake_output

    runner.sampler = _fake_sampler
    runner.rejection_sampler = None
    runner.speculator = None
    runner.model_state = SimpleNamespace(
        compute_sample_logits=lambda hs: (
            compute_calls.append(hs) or torch.zeros((hs.shape[0], 8))
        )
    )

    token_logits = torch.arange(240 * 8, dtype=torch.float32).view(240, 8)
    hidden_states = torch.ones((240, 4), dtype=torch.float32)

    # Pure decode under AV: num_tokens=240, logits_indices has 240 entries,
    # while host cu_num_logits_np[-1] is the untrimmed upper bound 348.
    av_decode_batch = SimpleNamespace(
        num_reqs=58,
        num_tokens=240,
        num_draft_tokens=0,
        cu_num_logits_np=torch.tensor([0, 348], dtype=torch.int32).numpy(),
        logits_indices=torch.arange(240, dtype=torch.int64),
    )
    out, _, _ = runner.sample(
        hidden_states, av_decode_batch, None, token_logits=token_logits
    )
    assert out is fake_output
    assert len(captured_calls) == 1
    assert captured_calls[0].shape == (240, 8)
    assert torch.equal(captured_calls[0], token_logits[:240])
    assert len(compute_calls) == 0

    # Mixed prefill: fewer logits than tokens -> must gather and call LM head.
    mixed_batch = SimpleNamespace(
        num_reqs=10,
        num_tokens=240,
        num_draft_tokens=0,
        cu_num_logits_np=torch.tensor([0, 240], dtype=torch.int32).numpy(),
        logits_indices=torch.arange(10, dtype=torch.int64),
    )
    runner.sample(hidden_states, mixed_batch, None, token_logits=token_logits)
    assert len(compute_calls) == 1
    assert compute_calls[0].shape == (10, 4)


def test_full_decode_only_spec_ladder_varlen_and_gdn_capture(monkeypatch):
    """Regression test for c33-174 (5d7847b6):
    With `FULL_DECODE_ONLY`, `max_num_seqs=64`, `spec_tokens=4`,
    `num_speculative_tokens_per_batch_size=[[1,8,4],[9,20,3],[21,40,2],[41,64,1]]`,
    and `decode_cudagraph_capture_request_sizes=[1,4,8,16,32,48,64]`:
    - Uniform decode caps `max_cudagraph_capture_size` at `64 * (1 + 1) = 128`
      (and GDN sizes `decode_cudagraph_max_bs = min(64 * 5, 128) = 128`).
    - Varlen decode graphs MUST also respect the spec ladder and recorded
      `max_cudagraph_capture_size` (<= 128, never `64 * 5 = 320`), so GDN's
      `build_for_cudagraph_capture()` succeeds for every captured descriptor.
    - Runtime uniform decode at every batch size 1..64 dispatches to an exact
      captured FULL decode graph for its ladder tier."""
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
    from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup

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

    ladder = [(1, 8, 4), (9, 20, 3), (21, 40, 2), (41, 64, 1)]
    decode_sizes = [1, 4, 8, 16, 32, 48, 64]

    compilation_config = CompilationConfig(
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        prefill_cudagraph_capture_token_sizes=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
        decode_cudagraph_capture_request_sizes=decode_sizes,
    )
    vllm_config = MagicMock(spec=VllmConfig)
    vllm_config.compilation_config = compilation_config
    vllm_config.model_config.max_model_len = 8192
    vllm_config.scheduler_config = SchedulerConfig.default_factory(
        max_num_seqs=64,
        max_num_batched_tokens=8192,
    )
    vllm_config.parallel_config = ParallelConfig()
    vllm_config.cache_config = SimpleNamespace(use_kda_recoverssm=False)
    vllm_config.performance_mode = "balanced"
    vllm_config.num_speculative_tokens = 4
    vllm_config.num_spec_tokens_for_verification = 4
    speculative_config = MagicMock()
    speculative_config.uses_dynamic_speculative_decoding.return_value = True
    speculative_config.num_speculative_tokens_per_batch_size = ladder
    speculative_config.enable_adaptive_verification = False
    vllm_config.speculative_config = speculative_config
    vllm_config.get_draft_decode_cudagraph_request_sizes.return_value = []
    _split_capture_sizes(vllm_config, legacy_sizes=False)

    assert compilation_config.max_cudagraph_capture_size == 128
    varlen_sizes = vllm_config.get_varlen_decode_cudagraph_token_sizes(5)
    assert varlen_sizes[-1] == 128

    query_lens = vllm_config.get_decode_cudagraph_query_lens(5)
    assert query_lens == {5: 8, 4: 20, 3: 40, 2: 64}

    manager = gpu_cudagraph_utils.CudaGraphManager(
        vllm_config=vllm_config,
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        decode_query_lens=query_lens,
        varlen_decode=True,
    )
    manager._graphs_captured = True

    full_descs = manager._capture_descs[CUDAGraphMode.FULL]
    assert full_descs
    assert max(d.num_tokens for d in full_descs) == 128

    # Exercise the exact GDN `build_for_cudagraph_capture()` guard on every
    # captured descriptor (uniform and varlen).
    gdn_builder = object.__new__(GDNAttentionMetadataBuilder)
    gdn_builder.decode_cudagraph_max_bs = min(
        vllm_config.scheduler_config.max_num_seqs * (4 + 1),
        compilation_config.max_cudagraph_capture_size,
    )
    assert gdn_builder.decode_cudagraph_max_bs == 128
    called_shapes: list[tuple[int, int]] = []
    gdn_builder.build = lambda _idx, m, *_args, **_kwargs: called_shapes.append(
        (m.num_reqs, m.num_actual_tokens)
    )
    for desc in full_descs:
        num_reqs = desc.dummy_num_reqs(64)
        num_tokens = desc.num_tokens
        qsl = torch.zeros(num_reqs + 1, dtype=torch.int32)
        qsl[1:] = torch.linspace(1, num_tokens, steps=num_reqs).to(torch.int32)
        qsl[-1] = num_tokens
        common = SimpleNamespace(
            num_reqs=num_reqs,
            num_actual_tokens=num_tokens,
            query_start_loc=qsl,
            query_start_loc_cpu=qsl,
        )
        gdn_builder.build_for_cudagraph_capture(common)
    assert len(called_shapes) == len(full_descs)

    # Every runtime batch size 1..64 at its ladder K hits an exact FULL graph.
    dense_schedule = build_dynamic_sd_schedule_lookup(ladder, 64, 4)
    for batch_size in range(1, 65):
        q = 1 + dense_schedule[batch_size]
        desc = manager.dispatch(
            num_reqs=batch_size,
            num_tokens=batch_size * q,
            uniform_token_count=q,
            num_active_loras=0,
            max_query_len=q,
        )
        assert desc.cg_mode == CUDAGraphMode.FULL
        assert desc.uniform_token_count == q
        assert desc.num_reqs is not None and desc.num_reqs >= batch_size
        assert desc.num_tokens == desc.num_reqs * q <= 128

    # A drafter with wider decode_query_len (e.g. StandaloneAR's q + 1 = 6) and
    # varlen_decode=True must also stay within max_cudagraph_capture_size (128).
    drafter_manager = gpu_cudagraph_utils.CudaGraphManager(
        vllm_config=vllm_config,
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        decode_query_lens=vllm_config.get_decode_cudagraph_query_lens(6),
        varlen_decode=True,
    )
    assert (
        max(d.num_tokens for d in drafter_manager._capture_descs[CUDAGraphMode.FULL])
        <= compilation_config.max_cudagraph_capture_size
    )

    # Edge case: ladder dropping all the way to K=0 at high batch caps at 64.
    speculative_config.num_speculative_tokens_per_batch_size = [
        (1, 8, 4),
        (9, 64, 0),
    ]
    vllm_config.compilation_config = CompilationConfig(
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        prefill_cudagraph_capture_token_sizes=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
        decode_cudagraph_capture_request_sizes=decode_sizes,
    )
    _split_capture_sizes(vllm_config, legacy_sizes=False)
    assert vllm_config.compilation_config.max_cudagraph_capture_size == 64
    assert vllm_config.get_varlen_decode_cudagraph_token_sizes(5)[-1] == 64

    # Edge case: empty decode request sizes -> empty varlen sizes.
    vllm_config.compilation_config = CompilationConfig(
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        prefill_cudagraph_capture_token_sizes=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
        decode_cudagraph_capture_request_sizes=[],
    )
    _split_capture_sizes(vllm_config, legacy_sizes=False)
    assert vllm_config.get_varlen_decode_cudagraph_token_sizes(5) == []


def test_full_decode_only_c33_ladder_tiers_only_and_explicit_varlen_sizes(
    monkeypatch,
):
    """Regression test for c33 DSpark + FULL_DECODE_ONLY capture explosion:
    With `max_num_seqs=64`, `spec_tokens=4`,
    `ladder=[[1,8,4],[9,18,3],[19,48,2],[49,64,1]]`, and
    `decode_cudagraph_capture_request_sizes=[1,8,32,64]`:
    - Default behavior keeps 13 uniform + 21 varlen = 34 FULL graphs.
    - Enabling `decode_cudagraph_ladder_tiers_only=True` and explicit
      `varlen_decode_cudagraph_capture_token_sizes=[40, 160]` limits capture to
      8 FULL graphs (6 reachable uniform shapes + 2 varlen shapes) with zero
      eager fallback for every uniform batch 1..64, out-of-tier DP uniform
      batches, 1-token newly admitted PD requests, and mixed-query varlen
      decode batches up to 160 tokens / 64 requests."""
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
    from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup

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

    ladder = [(1, 8, 4), (9, 18, 3), (19, 48, 2), (49, 64, 1)]
    decode_sizes = [1, 8, 32, 64]

    def _build_manager(
        *,
        ladder_tiers_only: bool,
        varlen_token_sizes: list[int] | None,
    ) -> tuple[VllmConfig, gpu_cudagraph_utils.CudaGraphManager]:
        compilation_config = CompilationConfig(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            decode_cudagraph_capture_request_sizes=list(decode_sizes),
            decode_cudagraph_ladder_tiers_only=ladder_tiers_only,
            varlen_decode_cudagraph_capture_token_sizes=varlen_token_sizes,
        )
        vllm_config = MagicMock(spec=VllmConfig)
        vllm_config.compilation_config = compilation_config
        vllm_config.model_config.max_model_len = 8192
        vllm_config.model_config.enforce_eager = False
        vllm_config.scheduler_config = SchedulerConfig.default_factory(
            max_num_seqs=64,
            max_num_batched_tokens=8192,
        )
        vllm_config.parallel_config = ParallelConfig()
        vllm_config.cache_config = SimpleNamespace(use_kda_recoverssm=False)
        vllm_config.performance_mode = "balanced"
        vllm_config.num_speculative_tokens = 4
        vllm_config.num_spec_tokens_for_verification = 4
        vllm_config.uniform_decode_query_len = 5
        speculative_config = MagicMock()
        speculative_config.uses_dynamic_speculative_decoding.return_value = True
        speculative_config.dynamic_speculative_tokens = False
        speculative_config.num_speculative_tokens_per_batch_size = ladder
        speculative_config.enable_adaptive_verification = False
        vllm_config.speculative_config = speculative_config
        vllm_config.get_draft_decode_cudagraph_request_sizes.return_value = []
        vllm_config.get_decode_cudagraph_query_lens = lambda decode_query_len: (
            VllmConfig.get_decode_cudagraph_query_lens(vllm_config, decode_query_len)
        )
        vllm_config.get_decode_cudagraph_min_query_reqs = lambda decode_query_len: (
            VllmConfig.get_decode_cudagraph_min_query_reqs(
                vllm_config, decode_query_len
            )
        )
        vllm_config.get_varlen_decode_cudagraph_token_sizes = lambda decode_query_len: (
            VllmConfig.get_varlen_decode_cudagraph_token_sizes(
                vllm_config, decode_query_len
            )
        )
        vllm_config._split_cudagraph_capture_sizes = lambda *args: (
            VllmConfig._split_cudagraph_capture_sizes(vllm_config, *args)
        )
        VllmConfig._set_cudagraph_sizes(vllm_config)
        manager = gpu_cudagraph_utils.CudaGraphManager(
            vllm_config=vllm_config,
            device=torch.device("cpu"),
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            decode_query_lens=vllm_config.get_decode_cudagraph_query_lens(5),
            varlen_decode=True,
        )
        manager._graphs_captured = True
        return vllm_config, manager

    _, default_mgr = _build_manager(ladder_tiers_only=False, varlen_token_sizes=None)
    assert len(default_mgr._capture_descs[CUDAGraphMode.FULL]) == 34

    cfg, slim_mgr = _build_manager(ladder_tiers_only=True, varlen_token_sizes=[40, 160])
    full_descs = slim_mgr._capture_descs[CUDAGraphMode.FULL]
    assert len(full_descs) == 8
    assert cfg.compilation_config.max_cudagraph_capture_size == 160

    uniform_shapes = sorted(
        (d.num_reqs, d.uniform_token_count)
        for d in full_descs
        if d.uniform_token_count is not None
    )
    assert uniform_shapes == [
        (1, 5),
        (8, 5),
        (18, 4),
        (32, 3),
        (48, 3),
        (64, 2),
    ]
    varlen_shapes = sorted(
        (d.num_tokens, d.num_reqs, d.max_query_len)
        for d in full_descs
        if d.uniform_token_count is None
    )
    assert varlen_shapes == [(40, 40, 5), (160, 64, 5)]

    # GDN metadata capture guard passes for every captured descriptor.
    gdn_builder = object.__new__(GDNAttentionMetadataBuilder)
    gdn_builder.decode_cudagraph_max_bs = min(
        cfg.scheduler_config.max_num_seqs * (4 + 1),
        cfg.compilation_config.max_cudagraph_capture_size,
    )
    assert gdn_builder.decode_cudagraph_max_bs == 160
    for desc in full_descs:
        num_reqs = desc.dummy_num_reqs(64)
        num_tokens = desc.num_tokens
        qsl = torch.zeros(num_reqs + 1, dtype=torch.int32)
        qsl[1:] = torch.linspace(1, num_tokens, steps=num_reqs).to(torch.int32)
        qsl[-1] = num_tokens
        common = SimpleNamespace(
            num_reqs=num_reqs,
            num_actual_tokens=num_tokens,
            query_start_loc=qsl,
            query_start_loc_cpu=qsl,
        )
        gdn_builder.build = lambda *_a, **_kw: None
        gdn_builder.build_for_cudagraph_capture(common)

    # Every ladder uniform batch 1..64 hits an exact tier FULL graph.
    dense_schedule = build_dynamic_sd_schedule_lookup(ladder, 64, 4)
    for batch_size in range(1, 65):
        q = 1 + dense_schedule[batch_size]
        desc = slim_mgr.dispatch(
            num_reqs=batch_size,
            num_tokens=batch_size * q,
            uniform_token_count=q,
            num_active_loras=0,
            max_query_len=q,
        )
        assert desc.cg_mode == CUDAGraphMode.FULL
        assert desc.uniform_token_count == q

    # Out-of-tier smaller uniform batches (e.g. DP peer sync or max_tokens cap)
    # and 1-token newly admitted PD decode requests never fall back to eager.
    for n, q in [(1, 4), (4, 3), (8, 2), (1, 1), (64, 1)]:
        desc = slim_mgr.dispatch(
            num_reqs=n,
            num_tokens=n * q,
            uniform_token_count=q,
            num_active_loras=0,
            max_query_len=q,
        )
        assert desc.cg_mode == CUDAGraphMode.FULL

    # Mixed-query varlen decode batches (e.g. 16 new q=1 joiners + 48 q=3
    # running requests = 160 tokens, 64 reqs) hit FULL varlen decode graphs.
    for num_reqs, num_tokens, max_q in [(2, 6, 5), (9, 41, 5), (64, 160, 3)]:
        desc = slim_mgr.dispatch(
            num_reqs=num_reqs,
            num_tokens=num_tokens,
            uniform_token_count=None,
            num_active_loras=0,
            max_query_len=max_q,
        )
        assert desc.cg_mode == CUDAGraphMode.FULL
        assert desc.uniform_token_count is None
        assert desc.num_tokens in (40, 160)

    # Re-resolving `VllmConfig._set_cudagraph_sizes` is idempotent.
    snapshot_sizes = list(cfg.compilation_config.cudagraph_capture_sizes)
    snapshot_varlen = list(
        cfg.compilation_config.varlen_decode_cudagraph_capture_token_sizes or ()
    )
    VllmConfig._set_cudagraph_sizes(cfg)
    assert cfg.compilation_config.cudagraph_capture_sizes == snapshot_sizes
    assert (
        cfg.compilation_config.varlen_decode_cudagraph_capture_token_sizes
        == snapshot_varlen
    )

    # Narrowed DSpark drafter (`{4: 8, 3: 18, 2: 48, 1: 64}`) also prunes from
    # 13 down to the 6 reachable tier shapes.
    narrowed_dspark_mgr = gpu_cudagraph_utils.CudaGraphManager(
        vllm_config=cfg,
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        decode_query_lens={4: 8, 3: 18, 2: 48, 1: 64},
        varlen_decode=False,
    )
    assert sorted(
        (d.num_reqs, d.uniform_token_count)
        for d in narrowed_dspark_mgr._capture_descs[CUDAGraphMode.FULL]
    ) == [(1, 4), (8, 4), (18, 3), (32, 2), (48, 2), (64, 1)]

    # Single-tier DSpark drafter (`{4: 64}`) is not filtered by multi-tier
    # floors and respects `max_cudagraph_capture_size // 4 = 40`.
    dspark_mgr = gpu_cudagraph_utils.CudaGraphManager(
        vllm_config=cfg,
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        decode_query_lens={4: 64},
        varlen_decode=False,
    )
    assert sorted(
        (d.num_reqs, d.uniform_token_count)
        for d in dspark_mgr._capture_descs[CUDAGraphMode.FULL]
    ) == [(1, 4), (8, 4), (32, 4), (40, 4)]
