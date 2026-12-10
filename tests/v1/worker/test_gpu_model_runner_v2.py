# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import contextlib
from collections.abc import Generator
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import torch

import vllm.distributed.aux_output_connector.worker as aux_output_worker
import vllm.v1.worker.gpu.model_runner as model_runner_module
from tests.v1.core.utils import new_kv_cache_group
from vllm.config import (
    AttentionConfig,
    AuxOutputConfig,
    CacheConfig,
    KernelConfig,
    LoadConfig,
    LoRAConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
)
from vllm.v1.outputs import AsyncModelRunnerOutput
from vllm.v1.worker.gpu.async_utils import AsyncCacheOnlyOutput, async_copy_to_np
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.ec_connector import NO_OP_EC_CONNECTOR
from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_runner import ExecuteModelState, GPUModelRunner
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.spec_decode.standalone_ar import speculator as ar_module
from vllm.v1.worker.gpu.spec_decode.utils import get_drafter_hidden_states


@pytest.mark.parametrize("eligible,expected_bound", [(True, 8), (False, None)])
def test_prompt_tail_keeps_decode_graph_bound(monkeypatch, eligible, expected_bound):
    """A decode-eligible prompt tail must not lose its varlen graph bound."""
    runner = Mock(
        lora_config=None,
        aux_output_connector=None,
        encoder_cache=None,
        pcp_manager=None,
        is_encoder_decoder=False,
    )
    runner.gather_batch_req_state.return_value = (
        SimpleNamespace(num_tokens=8, has_prefill=True, decode_graph_eligible=eligible),
        None,
    )
    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.num_scheduled_tokens = {"request": 8}
    scheduler_output.total_num_scheduled_tokens = 8
    dispatch = Mock(side_effect=RuntimeError("stop before forward"))
    monkeypatch.setattr(model_runner_module, "dispatch_cg_and_sync_dp", dispatch)

    with pytest.raises(RuntimeError, match="stop before forward"):
        GPUModelRunner.execute_model(runner, scheduler_output)

    assert dispatch.call_args.kwargs["max_query_len"] == expected_bound


class _StopAfterDummyBatch(Exception):
    pass


@pytest.mark.parametrize(
    "padded_tokens,max_model_len,max_num_reqs,expected_num_reqs",
    [
        (1024, 1024, 8, 1),
        (1025, 1024, 8, 2),
        (8190, 1536, 32, 6),
        # max_num_batched_tokens > max_num_seqs * max_model_len, which
        # SchedulerConfig only warns about: stay within the request buffers.
        (16384, 2048, 4, 4),
    ],
)
def test_idle_dp_dummy_batch_respects_max_model_len(
    monkeypatch, padded_tokens, max_model_len, max_num_reqs, expected_num_reqs
):
    """An idle DP rank schedules one dummy request, which the DP sync pads to
    the token count its peers agreed on. Kept as one request past
    max_model_len, its attention reads past its block-table row."""
    runner = Mock(
        lora_config=None,
        is_encoder_decoder=False,
        pcp_manager=None,
        max_model_len=max_model_len,
        max_num_reqs=max_num_reqs,
        input_buffers=InputBuffers(
            max_num_reqs=max_num_reqs,
            max_num_tokens=padded_tokens,
            device=torch.device("cpu"),
        ),
    )
    runner.gather_batch_req_state.return_value = (None, 1)
    dummy_batches = []

    def stop(input_batch, *args):
        dummy_batches.append(input_batch)
        raise _StopAfterDummyBatch

    runner.prepare_dummy_attn.side_effect = stop
    # A PIECEWISE descriptor leaves num_reqs to the caller.
    padded_desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.PIECEWISE, num_tokens=padded_tokens, num_reqs=None
    )
    monkeypatch.setattr(
        model_runner_module,
        "dispatch_cg_and_sync_dp",
        Mock(return_value=(padded_desc, None)),
    )
    # What GPUWorker.execute_dummy_batch schedules: one request, one token.
    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.num_scheduled_tokens = {"_dummy_req_0": 1}
    scheduler_output.total_num_scheduled_tokens = 1

    with pytest.raises(_StopAfterDummyBatch):
        GPUModelRunner.execute_model(runner, scheduler_output, dummy_run=True)

    (batch,) = dummy_batches
    seq_lens = batch.seq_lens.tolist()
    assert sum(seq_lens) == padded_tokens
    assert max(seq_lens) <= max(max_model_len, -(-padded_tokens // max_num_reqs))
    assert batch.num_reqs == len(seq_lens) == expected_num_reqs


def test_non_last_pp_rank_uses_global_batch_for_sample_feedback(monkeypatch):
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.is_last_pp_rank = False
    local_batch = object()
    global_batch = SimpleNamespace(idx_mapping=object())
    # Keep handles on the mocks: the runner's attributes are typed as the real
    # PCPManager / PPHandler / ModelState, which have no assert_* methods.
    restore_for_sampling = Mock()
    runner.pcp_manager = SimpleNamespace(
        global_batch=global_batch,
        restore_for_sampling=restore_for_sampling,
    )
    pp_receive = Mock(return_value=False)
    runner.pp_handler = SimpleNamespace(receive=pp_receive)
    postprocess_num_computed_tokens = Mock()
    monkeypatch.setattr(
        runner, "postprocess_num_computed_tokens", postprocess_num_computed_tokens
    )
    postprocess_state = Mock()
    runner.model_state = SimpleNamespace(postprocess_state=postprocess_state)
    runner.kv_connector = SimpleNamespace(post_forward=Mock(return_value=None))
    runner.eplb = SimpleNamespace(step=Mock())
    runner.execute_model_state = ExecuteModelState(
        input_batch=local_batch,
        attn_metadata=None,
        slot_mappings_by_layer=None,
        hidden_states=None,
        aux_hidden_states=None,
        dp_sync_state=None,
        finished_req_ids=set(),
        ec_connector_output=None,
        cudagraph_stats=None,
        num_spec_tokens_to_schedule=0,
    )

    runner.sample_tokens(None)

    pp_receive.assert_called_once_with(global_batch, recv_drafts=False)
    postprocess_num_computed_tokens.assert_called_once_with(global_batch)
    postprocess_state.assert_called_once_with(global_batch.idx_mapping, 0)
    restore_for_sampling.assert_not_called()


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
def test_cache_only_runner_waits_for_kv_writes_before_output(monkeypatch):
    events = []
    main_stream = object()
    taken_outputs = []

    class FakeEvent:
        def __init__(self, blocking=False):
            assert blocking

        def record(self, stream):
            events.append(("record", stream))

        def synchronize(self):
            events.append(("synchronize", None))

    monkeypatch.setattr(torch, "Event", FakeEvent)
    runner = GPUModelRunner.__new__(GPUModelRunner)
    input_batch = SimpleNamespace(
        req_ids=["req"], idx_mapping=torch.tensor([0], dtype=torch.int32)
    )
    runner.execute_model_state = ExecuteModelState(
        input_batch=input_batch,
        attn_metadata=None,
        slot_mappings_by_layer=None,
        hidden_states=torch.ones(1, 1),
        aux_hidden_states=None,
        dp_sync_state=None,
        finished_req_ids=set(),
        ec_connector_output=None,
        cudagraph_stats=None,
        num_spec_tokens_to_schedule=0,
    )
    runner.is_last_pp_rank = True
    runner.is_dsv41_encoder_only_prefill = True
    monkeypatch.setattr(runner, "postprocess_num_computed_tokens", MagicMock())
    runner.model_state = SimpleNamespace(postprocess_state=MagicMock())

    def _make_taker():
        events.append(("taker", None))
        return lambda out: taken_outputs.append(out)

    runner.kv_connector = SimpleNamespace(
        post_forward=MagicMock(
            side_effect=lambda *a, **k: events.append(("post_forward", None))
        ),
        transfer_results_taker=MagicMock(side_effect=_make_taker),
    )
    runner.main_stream = main_stream
    runner.eplb = SimpleNamespace(step=MagicMock())

    output = runner.sample_tokens(None)

    assert isinstance(output, AsyncModelRunnerOutput)
    assert isinstance(output, AsyncCacheOnlyOutput)
    assert events == [
        ("taker", None),
        ("post_forward", None),
        ("record", main_stream),
    ]
    result = output.get_output()
    assert result.sampled_token_ids == [[]]
    assert events == [
        ("taker", None),
        ("post_forward", None),
        ("record", main_stream),
        ("synchronize", None),
    ]
    assert taken_outputs == [result]


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
def test_cache_only_runner_skips_sampler_in_profile_run(monkeypatch):
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.vllm_config = SimpleNamespace(cache_config=None)
    runner.max_num_tokens = 8
    runner.is_last_pp_rank = True
    runner.is_dsv41_encoder_only_prefill = True
    runner.pooling_runner = None
    monkeypatch.setattr(runner, "_maybe_init_aux_output_connector", MagicMock())
    monkeypatch.setattr(runner, "_maybe_profile_mm_encoder", MagicMock())
    runner._dummy_run = MagicMock(return_value=(torch.ones(2, 4), torch.ones(2, 4)))
    runner._dummy_sampler_run = MagicMock()
    monkeypatch.setattr(runner, "reset_encoder_cache", MagicMock())
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)

    runner.profile_run()

    runner._dummy_run.assert_called_once()
    runner._dummy_sampler_run.assert_not_called()


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("encoder_only", [True, False])
def test_cache_only_dummy_sampler_run_skips_logits(monkeypatch, encoder_only):
    """Encoder-only prefill omits lm_head as PPMissingLayer, so warmup's direct
    `_dummy_sampler_run()` call must return early without invoking
    `compute_logits()`."""
    sampler = MagicMock()
    dummy_sampler_run = MagicMock(return_value=False)
    logits = torch.zeros(2, 8)
    compute_logits = MagicMock(return_value=logits)

    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.is_dsv41_encoder_only_prefill = encoder_only
    runner.vllm_config = SimpleNamespace()  # type: ignore[assignment]
    runner.sampler = sampler
    runner.model_state = SimpleNamespace(dummy_sampler_run=dummy_sampler_run)  # type: ignore[assignment]
    runner.model = SimpleNamespace(compute_logits=compute_logits)  # type: ignore[assignment]
    runner.input_buffers = SimpleNamespace()  # type: ignore[assignment]

    dummy_batch = object()
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.model_runner.maybe_reserve_topk_topp_workspace",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.model_runner.InputBatch.make_dummy",
        lambda *args, **kwargs: dummy_batch,
    )
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.model_runner.current_platform.is_cpu",
        lambda: True,
    )

    hidden_states = torch.ones(2, 4)
    runner._dummy_sampler_run(hidden_states)

    if encoder_only:
        dummy_sampler_run.assert_not_called()
        compute_logits.assert_not_called()
        sampler.assert_not_called()
    else:
        dummy_sampler_run.assert_called_once_with(sampler, hidden_states)
        compute_logits.assert_called_once_with(hidden_states)
        sampler.assert_called_once_with(logits, dummy_batch)


@pytest.mark.parametrize("every_token", [True, False])
def test_sample_reads_graph_logits_when_every_token_is_sampled(every_token):
    """A step that samples every token, in order, takes the logits its FULL
    graph computed; any other step projects its sampled hidden states."""
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.batch_sharder = None
    runner.masked_token_ids = None
    runner.rejection_sampler = None
    projected = torch.full((2, 5), 2.0)
    project = Mock(return_value=projected)
    runner.model_state = SimpleNamespace(compute_sample_logits=project)
    sampled = []

    def sampler(logits, batch):
        sampled.append(logits)
        return SimpleNamespace(num_sampled=1, num_rejected=0)

    runner.sampler = sampler
    graph_logits = torch.ones(4, 5)
    batch = SimpleNamespace(
        num_tokens=3,
        num_reqs=1,
        num_draft_tokens=0,
        cu_num_logits_np=np.array([0, 3 if every_token else 2]),
        logits_indices=torch.tensor([1, 2]),
    )

    runner.sample(torch.zeros(3, 8), batch, None, graph_logits)

    if every_token:
        assert sampled[0].data_ptr() == graph_logits.data_ptr()
        assert sampled[0].shape == (3, 5)
        project.assert_not_called()
    else:
        assert sampled[0] is projected
        project.assert_called_once()


@pytest.mark.parametrize(
    "enabled,expected_events",
    [
        (True, ["allocate", "bind", "dummy_run"]),
        (False, ["dummy_run"]),
    ],
    ids=["aux-output-enabled", "aux-output-disabled"],
)
def test_profile_run_creates_aux_output_connector_before_forward(
    monkeypatch, enabled, expected_events
):
    events = []
    capturer = object()
    model = torch.nn.Module()
    vllm_config = SimpleNamespace(
        aux_output_config=AuxOutputConfig(enable_return_routed_experts=enabled),
        max_concurrent_batches=1,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
    )

    def allocate(**kwargs):
        assert kwargs == {"max_num_batched_tokens": 8, "vllm_config": vllm_config}
        events.append("allocate")
        return capturer

    def bind(bind_model, bind_capturer):
        assert bind_model is model and bind_capturer is capturer
        events.append("bind")

    def dummy_run(*args, **kwargs):
        events.append("dummy_run")
        return None, None

    monkeypatch.setattr(aux_output_worker, "RoutedExpertsCapturer", allocate)
    monkeypatch.setattr(aux_output_worker, "bind_routed_experts_capturer", bind)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.vllm_config = vllm_config
    runner.model = model
    runner.aux_output_connector = None
    runner.supports_mm_inputs = False
    runner.is_last_pp_rank = False
    runner.max_num_tokens = 8
    runner.encoder_cache = None
    runner.pooling_runner = None
    runner.ec_connector = NO_OP_EC_CONNECTOR
    monkeypatch.setattr(runner, "_dummy_run", dummy_run)

    runner.profile_run()

    assert events == expected_events
    connector = runner.aux_output_connector
    if enabled:
        assert connector is not None and connector._capturer is capturer
    else:
        assert connector is None


@pytest.mark.parametrize(
    "max_num_tokens,max_num_reqs,max_model_len,spec,expected",
    [
        # max_num_batched_tokens > max_num_reqs * max_model_len, as after
        # auto-fit (first case) or when set explicitly (second case).
        (2048, 1, 32, None, [32]),
        (8192, 2, 2048, None, [2048, 2048]),
        # No cap applies, so the split is unchanged.
        (2048, 4, 2048, None, [512] * 4),
        (10, 4, 2048, None, [2, 2, 3, 3]),
        # Draft model (num_query_per_req, draft_slots): each request also
        # reserves a draft slot, leaving one token per request.
        (256, 256, 256, (1, 1), [1] * 128),
        (256, 200, 256, (1, 1), [1] * 128),
        # DFlash-style query rows with no draft slots.
        (512, 512, 512, (4, 0), [4] * 128),
    ],
)
def test_dummy_run_requests_fit_in_budget(
    max_num_tokens, max_num_reqs, max_model_len, spec, expected
):
    """Dummy requests must fit in max_model_len (the block table row) and,
    with their draft slots, in max_num_batched_tokens."""
    scheduled = []
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.max_num_tokens = max_num_tokens
    runner.max_num_reqs = max_num_reqs
    runner.max_model_len = max_model_len
    runner.num_speculative_steps = 0
    runner.speculator = None
    if spec is not None:
        num_query_per_req, draft_slots = spec
        runner.speculator = SimpleNamespace(num_query_per_req=num_query_per_req)
        runner.speculative_config = SimpleNamespace(
            max_num_new_slots_for_drafting=draft_slots
        )
    runner.lora_config = None
    runner.is_first_pp_rank = True
    runner.is_last_pp_rank = False
    runner.kv_connector = Mock()
    runner.eplb = Mock()
    runner.execute_model = lambda scheduler_output, **kwargs: scheduled.append(
        list(scheduler_output.num_scheduled_tokens.values())
    )

    runner._dummy_run(max_num_tokens)

    assert scheduled == [expected]


def test_qsa_circular_group_uses_custom_slot_mapping(monkeypatch):
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.max_model_len = 262144
    runner.is_encoder_decoder = False
    runner.dcp_size = 1
    runner.dcp_rank = 0
    runner.cp_interleave = 1
    runner.cache_config = SimpleNamespace(enable_prefix_caching=True)
    parallel_config = SimpleNamespace(
        decode_context_parallel_size=1,
        cp_kv_cache_interleave_size=1,
    )
    runner.parallel_config = parallel_config
    runner.vllm_config = SimpleNamespace(
        parallel_config=parallel_config,
        cache_config=SimpleNamespace(enable_prefix_caching=False),
    )
    runner.jit_warmup_registry = JitWarmupRegistry(runner.vllm_config)
    runner.model_state = SimpleNamespace(
        get_additional_cg_support=lambda: (),
        num_new_sampled_tokens_per_step=1,
    )
    runner.speculator = None
    runner.batch_sharder = None
    runner.req_states = []
    runner.input_buffers = SimpleNamespace(query_start_loc=None)
    runner.vocab_size = 1
    runner.max_num_reqs = 1
    runner.max_num_tokens = 2
    runner.device = torch.device("cuda")

    raw_layer = CircularBufferManager.layer_config(
        AttentionSpec(block_size=8, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    )
    compressed_spec = AttentionSpec(
        block_size=262144,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=1,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(["raw"], raw_layer),
            new_kv_cache_group(["compressed"], compressed_spec),
        ],
    )

    class FakeAttnCGSupport:
        def narrow(self, *args):
            return self

    attn_cg_support = FakeAttnCGSupport()
    monkeypatch.setattr(
        model_runner_module,
        "init_attn_backend",
        lambda *args, **kwargs: ([], attn_cg_support, [8, 262144]),
    )
    monkeypatch.setattr(
        model_runner_module,
        "maybe_create_adaptive_verification_manager",
        lambda **kwargs: None,
    )

    captured = {}

    class BlockTablesCaptured(Exception):
        pass

    def capture_block_tables(**kwargs):
        captured.update(kwargs)
        raise BlockTablesCaptured

    monkeypatch.setattr(model_runner_module, "BlockTables", capture_block_tables)

    with pytest.raises(BlockTablesCaptured):
        runner.initialize_kv_cache(kv_cache_config)

    assert captured["max_num_blocks_per_group"] == [1, 1]
    assert captured["slot_mapping_enabled"] == [False, True]


@pytest.mark.parametrize(
    ("enable_prefix_caching", "num_speculative_blocks", "expected"),
    [
        pytest.param(True, 0, 65_536, id="prefix-cache"),
        pytest.param(False, 7, 8, id="no-prefix-cache-with-speculation"),
    ],
)
def test_initialize_kv_cache_does_not_dcp_shard_mamba_block_table(
    monkeypatch,
    enable_prefix_caching: bool,
    num_speculative_blocks: int,
    expected: int,
):
    """Mamba/GDN block-table rows index global positions, unlike DCP KV."""
    max_model_len = 1_048_576
    attention_block_size = 1_536
    mamba_block_size = 16
    dcp_size = 8
    full_attention_spec = AttentionSpec(
        block_size=attention_block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.bfloat16,
    )
    mamba_spec = MambaSpec(
        shapes=((1,),),
        dtypes=(torch.bfloat16,),
        block_size=mamba_block_size,
    )
    mamba_config = MambaManager.config(
        enable_prefix_caching=enable_prefix_caching,
        num_speculative_blocks=num_speculative_blocks,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=1,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(["attention"], full_attention_spec),
            new_kv_cache_group(["kda"], mamba_spec, mamba_config),
        ],
    )
    parallel_config = SimpleNamespace(
        decode_context_parallel_size=dcp_size,
        cp_kv_cache_interleave_size=1,
    )
    vllm_config = SimpleNamespace(
        parallel_config=parallel_config,
        cache_config=SimpleNamespace(enable_prefix_caching=enable_prefix_caching),
    )
    runner = SimpleNamespace(
        max_model_len=max_model_len,
        is_encoder_decoder=False,
        vllm_config=vllm_config,
        parallel_config=parallel_config,
    )

    class _CapturedWidths(Exception):
        pass

    captured: list[int] = []

    def capture_width(max_num_blocks: int, *_args, **_kwargs) -> int:
        captured.append(max_num_blocks)
        if len(captured) == 2:
            raise _CapturedWidths
        return max_num_blocks

    monkeypatch.setattr(
        "vllm.v1.kv_cache_interface.get_block_table_width", capture_width
    )

    with pytest.raises(_CapturedWidths):
        GPUModelRunner.initialize_kv_cache(runner, kv_cache_config)

    # Attention KV is local to one of eight DCP ranks; KDA state is replicated
    # and therefore needs one table entry for every global 16-token page.
    assert captured == [86, expected]


def test_append_block_ids_rejects_write_past_row_capacity():
    """Reject an oversized staged write before it can corrupt the next row."""

    class _BlockTable:
        gpu = torch.empty((2, 4), dtype=torch.int32)

        def stage_write(self, *_args):
            pytest.fail("an oversized write must not be staged")

    block_tables = BlockTables.__new__(BlockTables)
    block_tables.num_kv_cache_groups = 1
    # append_block_ids only touches .gpu and .stage_write on each table.
    block_tables.block_tables = [_BlockTable()]  # type: ignore[list-item]  # duck-typed stub
    block_tables.num_blocks = SimpleNamespace(
        np=torch.tensor([[0, 3]], dtype=torch.int32)
    )

    with pytest.raises(
        RuntimeError,
        match=r"request 1, group 0 exceeds row capacity \(5 > 4\)",
    ):
        block_tables.append_block_ids(
            req_index=1,
            new_block_ids=([4, 5],),
            overwrite=False,
        )

    assert block_tables.num_blocks.np[0, 1] == 3


@contextlib.contextmanager
def _no_dummy_loras(
    lora_config: LoRAConfig | None, remove_lora: bool = True
) -> Generator[None]:
    """No-op stand-in for LoRAModelRunnerMixin.maybe_setup_dummy_loras."""
    yield


def _make_capture_runner(
    monkeypatch: pytest.MonkeyPatch, captured: bool, inner: bool = False
) -> GPUModelRunner:
    """Minimal V2 runner for capture_model: fakes everything except the
    cudagraph_manager's needs_capture and the model state's inner graphs."""
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.model_state = SimpleNamespace(
        supports_mm_inputs=False,
        capture_inner_cudagraphs=Mock(),
        has_inner_cudagraphs=lambda: inner,
    )
    runner.cudagraph_manager = SimpleNamespace(
        needs_capture=lambda: captured,
        capture=Mock(),
        capture_stream=object(),
    )
    runner.lora_config = None
    monkeypatch.setattr(runner, "maybe_setup_dummy_loras", _no_dummy_loras)
    runner.speculator = None
    runner.adaptive_verification = None
    runner.model = None
    runner.input_buffers = object()
    runner.pcp_manager = None
    runner.intermediate_tensors = None
    runner.pp_handler = None
    runner.block_tables = object()
    runner.attn_groups = object()
    runner.kv_cache_config = object()
    runner.use_aux_hidden_state_outputs = False
    runner.kv_connector = model_runner_module.NO_OP_KV_CONNECTOR
    return runner


@pytest.mark.parametrize(("captured", "inner"), [(True, False), (False, True)])
def test_capture_model_locks_workspace_after_capture(monkeypatch, captured, inner):
    """A workspace resize after capture frees the buffer the captured graphs
    baked in, so capture_model must lock the workspace before returning
    (https://github.com/vllm-project/vllm/issues/55336). Graphs the model state
    runs inside eager steps are captured without model graphs too."""
    runner = _make_capture_runner(monkeypatch, captured=captured, inner=inner)
    monkeypatch.setattr(
        model_runner_module, "freeze_gc_for_cudagraph_capture", contextlib.nullcontext
    )
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(
        torch.accelerator, "get_memory_info", lambda: (1 << 30, 1 << 30)
    )
    lock_calls = []
    monkeypatch.setattr(
        model_runner_module, "lock_workspace", lambda: lock_calls.append("lock")
    )

    runner.capture_model()

    assert lock_calls == ["lock"]
    assert runner.cudagraph_manager is not None
    capture = runner.cudagraph_manager.capture
    assert isinstance(capture, Mock) and capture.called == captured
    capture_inner_cudagraphs = runner.model_state.capture_inner_cudagraphs
    assert isinstance(capture_inner_cudagraphs, Mock)
    capture_inner_cudagraphs.assert_called_once_with(
        runner.input_buffers,
        runner.block_tables,
        runner.attn_groups,
        runner.kv_cache_config,
        runner.cudagraph_manager.capture_stream,
    )


def test_capture_model_skips_lock_when_nothing_captured(monkeypatch):
    """With no graphs to capture (e.g. enforce_eager) there is nothing baked
    into the workspace, so the early return must not lock it."""
    runner = _make_capture_runner(monkeypatch, captured=False)
    lock_calls = []
    monkeypatch.setattr(
        model_runner_module, "lock_workspace", lambda: lock_calls.append("lock")
    )

    assert runner.capture_model() == 0
    assert lock_calls == []


def test_capture_model_profile_only_skips_lock(monkeypatch):
    """The memory-profiling capture pass runs before kernel warmup and the
    real capture; locking there would stop the warmup from growing the
    workspace to its scheduler-realistic size."""
    runner = _make_capture_runner(monkeypatch, captured=True)
    monkeypatch.setattr(
        model_runner_module, "freeze_gc_for_cudagraph_capture", contextlib.nullcontext
    )
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(
        torch.accelerator, "get_memory_info", lambda: (1 << 30, 1 << 30)
    )
    lock_calls = []
    monkeypatch.setattr(
        model_runner_module, "lock_workspace", lambda: lock_calls.append("lock")
    )

    runner.capture_model(profile_only=True)

    assert lock_calls == []


@pytest.mark.parametrize("profile_only", [False, True])
def test_capture_model_excludes_adaptive_verification_profiling_cache(
    monkeypatch, profile_only
):
    """Adaptive verification's cost-profiling dummy runs execute inside
    capture_model's free-memory window. The activations they leave in the
    allocator cache must not be counted as CUDA graph memory, which is taken
    from the KV cache. The memory-profiling pass skips them entirely: it runs
    on a throwaway KV cache and the real capture recalibrates."""
    runner = _make_capture_runner(monkeypatch, captured=True)
    monkeypatch.setattr(
        runner.cudagraph_manager, "captured_token_counts", lambda: [1, 2], raising=False
    )
    runner.step_timing = SimpleNamespace(collect=lambda: contextlib.nullcontext([]))
    curves: list[list] = []
    runner.adaptive_verification = SimpleNamespace(
        batches_to_profile=lambda sizes: [{"num_tokens": n} for n in sizes],
        set_initial_cost_curves=curves.append,
    )
    total, cached = 16 << 30, [0]

    def _dummy_run(num_tokens, **kwargs):
        cached[0] = 2 << 30

    monkeypatch.setattr(runner, "_dummy_run", _dummy_run)
    monkeypatch.setattr(
        model_runner_module, "freeze_gc_for_cudagraph_capture", contextlib.nullcontext
    )
    monkeypatch.setattr(
        torch.accelerator, "empty_cache", lambda: cached.__setitem__(0, 0)
    )
    monkeypatch.setattr(
        torch.accelerator, "get_memory_info", lambda: (total - cached[0], total)
    )
    monkeypatch.setattr(model_runner_module, "lock_workspace", lambda: None)

    assert runner.capture_model(profile_only=profile_only) == 0
    assert curves == ([] if profile_only else [[]])


@pytest.mark.parametrize("target_buffer", ["absent", "none", "tensor"])
def test_get_drafter_hidden_states_tolerates_missing_target_buffer(target_buffer):
    """Targets allocate the MTP hidden buffer only for hidden-state drafters."""
    hidden_states = torch.zeros(4, 8)
    buffer = torch.arange(16 * 8, dtype=torch.float32).view(16, 8)
    if target_buffer == "absent":
        model = SimpleNamespace()
    else:
        returned = buffer if target_buffer == "tensor" else None
        model = SimpleNamespace(get_mtp_target_hidden_states=lambda: returned)

    out = get_drafter_hidden_states(model, hidden_states)

    if target_buffer == "tensor":
        assert torch.equal(out, buffer[:4])
    else:
        assert out is hidden_states


def test_async_copy_to_np_does_not_alias_reused_buffer():
    buffer = torch.zeros(4, dtype=torch.int64)

    snapshot = async_copy_to_np(buffer)
    buffer.fill_(1)

    assert snapshot.tolist() == [0, 0, 0, 0]


@pytest.mark.parametrize(
    ("draft_dtype", "expected_dtype"),
    [("auto", "auto"), ("bfloat16", "bfloat16"), (None, "fp8_e4m3")],
)
@pytest.mark.parametrize("data_parallel_index", [0, 3])
@pytest.mark.parametrize(
    ("draft_moe", "draft_attn"),
    [(None, None), ("triton", AttentionBackendEnum.TRITON_ATTN)],
)
def test_standalone_draft_kv_dtype_override(
    monkeypatch, draft_dtype, expected_dtype, data_parallel_index, draft_moe, draft_attn
):
    @dataclass(slots=True)
    class Config:
        cache_config: CacheConfig
        parallel_config: ParallelConfig
        model_config: object
        kernel_config: KernelConfig
        attention_config: AttentionConfig
        quant_config: object | None = None

    target = Config(
        CacheConfig(cache_dtype="fp8_e4m3"),
        ParallelConfig(),
        object(),
        KernelConfig(moe_backend="flashinfer_cutlass"),
        AttentionConfig(backend=AttentionBackendEnum.FLASHINFER),
    )
    target.parallel_config.data_parallel_index = data_parallel_index
    speculator = object.__new__(ar_module.StandaloneARSpeculator)
    speculator.vllm_config = target
    speculator.draft_model_config = object()
    spec = SimpleNamespace(
        kv_cache_dtype=draft_dtype,
        moe_backend=draft_moe,
        attention_backend=draft_attn,
        draft_enable_eplb=True,
        resolved_draft_num_redundant_experts=None,
        draft_parallel_config=ParallelConfig(),
    )
    spec.apply_draft_overrides = partial(SpeculativeConfig.apply_draft_overrides, spec)
    spec.apply_draft_eplb_overrides = partial(
        SpeculativeConfig.apply_draft_eplb_overrides, spec
    )
    speculator.speculative_config = spec
    get_model = Mock(return_value=object())
    monkeypatch.setattr(ar_module, "get_model", get_model)
    monkeypatch.setattr(ar_module, "set_model_tag", lambda _: contextlib.nullcontext())
    monkeypatch.setattr(ar_module, "get_draft_load_config", lambda _: LoadConfig())

    speculator.load_draft_model(object(), set())
    # Post-load layout resolution on the target config reaches attn_vllm_config
    # even when kv_cache_dtype overrides the draft's CacheConfig.
    target.cache_config.kv_cache_layout = "BLHNC"

    draft_config = get_model.call_args.kwargs["vllm_config"]
    assert draft_config.cache_config.cache_dtype == expected_dtype
    assert speculator.attn_vllm_config.cache_config.cache_dtype == expected_dtype
    assert speculator.attn_vllm_config.cache_config.kv_cache_layout == "BLHNC"
    assert target.cache_config.cache_dtype == "fp8_e4m3"
    assert draft_config.parallel_config.data_parallel_index == data_parallel_index
    assert target.parallel_config.data_parallel_index == data_parallel_index
    assert draft_config.kernel_config.moe_backend == (draft_moe or "flashinfer_cutlass")
    assert draft_config.attention_config.backend == (
        draft_attn or AttentionBackendEnum.FLASHINFER
    )
    assert target.kernel_config.moe_backend == "flashinfer_cutlass"
    assert target.attention_config.backend == AttentionBackendEnum.FLASHINFER


class _EmbeddingModel(torch.nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(vocab_size, hidden_size)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)


@pytest.mark.parametrize("multimodal", [True, False])
def test_dummy_inputs_embeds_holds_random_input_id_embeddings(multimodal):
    """Models fed inputs_embeds must see the randomized dummy ids, not zeros."""
    model_config = ModelConfig(
        model="facebook/opt-125m", dtype="float32", enable_prompt_embeds=True
    )
    vllm_config = VllmConfig(
        model_config=model_config,
        scheduler_config=SchedulerConfig(
            max_num_seqs=4,
            max_num_batched_tokens=16,
            max_model_len=64,
            is_encoder_decoder=False,
        ),
    )
    model = _EmbeddingModel(32, model_config.get_inputs_embeds_size())
    encoder_cache = EncoderCache() if multimodal else None
    state = DefaultModelState(vllm_config, model, encoder_cache, torch.device("cpu"))
    input_ids = torch.tensor([3, 7, 7, 1, 30])

    with torch.inference_mode():
        inputs_embeds = state.dummy_inputs_embeds(6, input_ids)
        expected = model.embed_input_ids(input_ids)

    assert inputs_embeds.shape == (6, model_config.get_inputs_embeds_size())
    torch.testing.assert_close(inputs_embeds[:5], expected)
    torch.testing.assert_close(state.dummy_inputs_embeds(5), expected)


def test_speculator_request_hooks(gpu_model_runner_for_requests):
    runner = gpu_model_runner_for_requests
    slots = runner.req_states.req_id_to_index
    events: list[tuple[str, str]] = []

    class RecordingSpeculator:
        def add_request(self, req_index, new_req_data):
            events.append(("add", new_req_data.req_id))

        # A hook called after its slot is freed records nothing.
        def on_requests_finished(self, req_ids):
            events.extend(("finished", r) for r in req_ids if r in slots)

    runner.speculator = RecordingSpeculator()

    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.scheduled_new_reqs = [
        NewRequestData(r, [1], [], None, None, ([0],), 0, None, prefill_token_ids=[1])
        for r in ("a", "b")
    ]
    runner.add_requests(scheduler_output)
    scheduler_output.finished_req_ids = {"a"}
    scheduler_output.preempted_req_ids = {"b"}
    runner.finish_requests(scheduler_output)

    assert events == [("add", "a"), ("add", "b"), ("finished", "a")]


@pytest.mark.parametrize(
    (
        "kv_cache_memory_bytes",
        "comp_mode",
        "compile_mm_encoder",
        "expect_mm_profile",
    ),
    [
        (1024, CompilationMode.NONE, False, False),
        (1024, CompilationMode.NONE, True, True),
        (1024, CompilationMode.VLLM_COMPILE, False, False),
        (None, CompilationMode.NONE, False, True),
    ],
)
def test_profile_run_skips_mm_profiling_when_kv_memory_pinned(
    monkeypatch,
    kv_cache_memory_bytes,
    comp_mode,
    compile_mm_encoder,
    expect_mm_profile,
):
    dummy_tokens: list[int] = []
    mm_profiled: list[bool] = []

    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.model_runner.MultiModalBudget",
        lambda *a, **kw: SimpleNamespace(
            get_dummy_encoder_profile_inputs=lambda: ["img"]
        ),
    )

    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.vllm_config = SimpleNamespace(
        aux_output_config=SimpleNamespace(enabled=False),
        cache_config=SimpleNamespace(kv_cache_memory_bytes=kv_cache_memory_bytes),
        compilation_config=SimpleNamespace(
            mode=comp_mode, compile_mm_encoder=compile_mm_encoder
        ),
    )
    runner.model_config = SimpleNamespace(
        multimodal_config=SimpleNamespace(skip_mm_profiling=False)
    )
    runner.lora_config = None
    runner.supports_mm_inputs = True
    runner.is_first_pp_rank = True
    runner.is_last_pp_rank = False
    runner.max_num_tokens = 16384
    runner.mm_registry = None
    runner.encoder_cache = None
    runner.pooling_runner = None
    runner.ec_connector = NO_OP_EC_CONNECTOR
    runner.model_state = SimpleNamespace(
        encoder_runner=SimpleNamespace(
            profile_encoder_cache=lambda inputs, budget: mm_profiled.append(True)
        )
    )

    def _fake_dummy_run(num_tokens: int, **kw):
        dummy_tokens.append(num_tokens)
        return None, None

    monkeypatch.setattr(runner, "_dummy_run", _fake_dummy_run)

    runner.profile_run()

    # Keep max_num_tokens so WorkspaceManager reaches its high-water mark
    # before CUDA graph capture locks workspace addresses.
    assert dummy_tokens == [16384]
    assert bool(mm_profiled) is expect_mm_profile


@pytest.mark.parametrize(
    (
        "aux_enabled",
        "compile_mm_encoder",
        "skip_mm_profiling",
        "is_first_pp_rank",
        "expect_mm_profile",
    ),
    [
        (False, False, False, True, False),
        (True, False, False, True, False),
        (False, True, False, True, True),
        (True, True, False, True, True),
        (False, True, True, True, False),
        (False, True, False, False, False),
    ],
)
def test_prepare_for_pinned_kv_cache_skips_dummy_runs(
    monkeypatch,
    aux_enabled,
    compile_mm_encoder,
    skip_mm_profiling,
    is_first_pp_rank,
    expect_mm_profile,
):
    """Pinned KV cache setup initializes aux output and optionally compiles
    the MM encoder without invoking `_dummy_run` or `_dummy_sampler_run`."""
    events: list[str] = []
    capturer = object()
    model = torch.nn.Module()
    vllm_config = SimpleNamespace(
        aux_output_config=SimpleNamespace(enabled=aux_enabled),
        max_concurrent_batches=1,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16384),
        cache_config=SimpleNamespace(kv_cache_memory_bytes=1024),
        compilation_config=SimpleNamespace(
            mode=CompilationMode.NONE, compile_mm_encoder=compile_mm_encoder
        ),
    )

    def allocate(**kwargs):
        events.append("aux_allocate")
        return capturer

    def bind(bind_model, bind_capturer):
        assert bind_model is model and bind_capturer is capturer
        events.append("aux_bind")

    monkeypatch.setattr(aux_output_worker, "RoutedExpertsCapturer", allocate)
    monkeypatch.setattr(aux_output_worker, "bind_routed_experts_capturer", bind)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: events.append("sync"))
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.model_runner.MultiModalBudget",
        lambda *a, **kw: SimpleNamespace(
            get_dummy_encoder_profile_inputs=lambda: ["img"]
        ),
    )

    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.vllm_config = vllm_config
    runner.model = model
    runner.aux_output_connector = None
    runner.model_config = SimpleNamespace(
        multimodal_config=SimpleNamespace(skip_mm_profiling=skip_mm_profiling)
    )
    runner.supports_mm_inputs = True
    runner.is_first_pp_rank = is_first_pp_rank
    runner.is_last_pp_rank = True
    runner.max_num_tokens = 16384
    runner.mm_registry = None
    runner.encoder_cache = SimpleNamespace(
        reset_encoder_cache=lambda: events.append("reset_encoder_cache")
    )
    runner.pooling_runner = None
    runner.ec_connector = NO_OP_EC_CONNECTOR
    runner.model_state = SimpleNamespace(
        encoder_runner=SimpleNamespace(
            profile_encoder_cache=lambda inputs, budget: events.append("mm_profile")
        )
    )

    def _fail(*args, **kwargs):
        raise AssertionError("dummy forward/sampler/pooler must not run")

    monkeypatch.setattr(runner, "_dummy_run", _fail)
    monkeypatch.setattr(runner, "_dummy_sampler_run", _fail)
    monkeypatch.setattr(runner, "_dummy_pooler_run", _fail)

    runner.prepare_for_pinned_kv_cache()

    expected_events: list[str] = []
    if aux_enabled:
        expected_events.extend(["aux_allocate", "aux_bind"])
    if expect_mm_profile:
        expected_events.extend(["mm_profile", "sync", "reset_encoder_cache"])
    assert events == expected_events
    if aux_enabled:
        assert (
            runner.aux_output_connector is not None
            and runner.aux_output_connector._capturer is capturer
        )
    else:
        assert runner.aux_output_connector is None
