# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import parallel_state
from vllm.v1.attention.backend import AttentionCGSupport, AttentionMetadataBuilder
from vllm.v1.worker.gpu.async_utils import StepTimingSample
from vllm.v1.worker.gpu.spec_decode import adaptive_verification as adaptive_module
from vllm.v1.worker.gpu.spec_decode import draft_early_exit as early_exit_module
from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
    AdaptiveVerificationManager,
    UndraftedConfidence,
    assign_draft_token_budget,
    fill_undrafted,
    maybe_create_adaptive_verification_manager,
    merge_rank_cost_points,
    resolve_adaptive_cudagraph_mode,
)


def make_manager(
    confidences: np.ndarray, verify_cost_ms: np.ndarray
) -> AdaptiveVerificationManager:
    num_reqs, num_steps = confidences.shape
    manager = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
    manager.num_speculative_steps = num_steps
    manager._stale_confidences = [SimpleNamespace(np=confidences)]  # type: ignore[list-item]  # CPU-only confidence buffer.
    manager._stale_idx = 0
    manager.req_states = SimpleNamespace(
        num_computed_tokens_np=np.ones(num_reqs, dtype=np.int32),
        prefill_len=SimpleNamespace(np=np.ones(num_reqs, dtype=np.int32)),
    )
    manager.cost_tables = (np.zeros(num_reqs + 1), verify_cost_ms)
    manager.uniform_verify_cost = None
    manager._max_total_logits = 1 << 30
    manager.num_bonus_tokens = 1
    manager._undrafted = None
    manager._early_exit = None
    return manager


@pytest.fixture(autouse=True)
def single_rank_tp_group(monkeypatch):
    """In-process tests have no TP group: its broadcasts return their input."""
    group = SimpleNamespace(
        broadcast_object=lambda obj, src=0: obj,
        broadcast=lambda t, src=0: t,
        rank_in_group=0,
    )
    monkeypatch.setattr(adaptive_module, "get_tp_group", lambda: group)


def tp_consensus_worker(rank: int, world_size: int, store: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{store}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    # A real TP group, minus the device communicator so it runs on CPU.
    parallel_state._TP = parallel_state.GroupCoordinator(
        group_ranks=[list(range(world_size))],
        local_rank=0,
        torch_distributed_backend="gloo",
        use_device_communicator=False,
        use_message_queue_broadcaster=True,
        group_name="tp",
    )

    # CPU stand-ins for the Triton budget kernel and the pinned H2D copy.
    def assign_budget(probs, idx_mapping, capacities, budget, survival):
        capacities.copy_(global_topk_budget(probs, idx_mapping, capacities, budget))

    def tensor_h2d(array, *, out):
        return out.copy_(torch.from_numpy(array))

    adaptive_module.assign_draft_token_budget = assign_budget
    adaptive_module.async_tensor_h2d = tensor_h2d

    def layout(stale, current, verify_cost_ms):
        """Each rank's batch layout for one step with one draft per request."""
        manager = make_manager(stale, np.array(verify_cost_ms))
        manager._confidence_probs = torch.from_numpy(current)
        manager._batch_draft_capacity = torch.empty(2, dtype=torch.int32)
        manager._num_non_draft_tokens = torch.empty(2, dtype=torch.int32)
        manager._cu_num_logits = torch.empty(3, dtype=torch.int32)
        manager.query_start_loc = torch.empty(3, dtype=torch.int32)
        manager._draft_survival = None
        manager._copy_admitted_drafts_to_host = False
        # Batch rows use slots [1, 0] and have different non-draft counts.
        slots = np.array([1, 0], dtype=np.int32)
        num_tokens = manager.get_num_tokens(
            np.array([3, 2], dtype=np.int32), np.ones(2, dtype=np.int32), slots
        )
        cu_num_logits, query_start_loc, *_ = manager.reallocate_drafts(
            torch.from_numpy(slots)
        )
        layouts: list = [None] * world_size
        dist.all_gather_object(
            layouts, (num_tokens, cu_num_logits.tolist(), query_start_loc.tolist())
        )
        return layouts

    # Confidences differ across ranks by one fp32 ULP around a tie.
    up = np.nextafter(np.float32(0.5), np.float32(1))
    down = np.nextafter(np.float32(0.5), np.float32(0))
    # Budget: accepted/cost of 0 and 1 drafts tie at exactly 0.5.
    stale = np.array([[up if rank == 0 else down], [0.1]], dtype=np.float32)
    budget_layouts = layout(stale, stale, [1, 1, 1, 1, 1.25, 100])
    # Boundaries: same budget (1 of 2 drafts), but the requests' current
    # confidences swap order, so each rank would admit a different draft.
    stale = np.full((2, 1), 0.5, dtype=np.float32)
    current = np.array([[up], [down]] if rank == 0 else [[down], [up]])
    boundary_layouts = layout(stale, current, [1, 1, 1, 1, 1, 100])

    parallel_state._TP.destroy()
    dist.destroy_process_group()
    for layouts in (budget_layouts, boundary_layouts):
        assert layouts == [(4, [0, 1, 3], [0, 2, 4])] * world_size


@pytest.mark.parametrize("world_size", [2, 4])
def test_tp_ranks_agree_on_batch_layout(world_size, tmp_path):
    """TP ranks must agree on the draft budget and request boundaries even when
    their draft confidences differ slightly."""
    mp.spawn(
        tp_consensus_worker,
        args=(world_size, str(tmp_path / "store")),
        nprocs=world_size,
    )


@pytest.mark.parametrize(
    ("mode", "piecewise_capture_available", "expected"),
    [
        ("FULL_DECODE_ONLY", True, "FULL_DECODE_ONLY"),
        ("FULL_DECODE_ONLY", False, "FULL_DECODE_ONLY"),
        ("FULL", True, "FULL_AND_PIECEWISE"),
        ("FULL", False, "FULL_DECODE_ONLY"),
        ("FULL_AND_PIECEWISE", True, "FULL_AND_PIECEWISE"),
        ("FULL_AND_PIECEWISE", False, "FULL_DECODE_ONLY"),
    ],
)
def test_resolve_adaptive_cudagraph_mode(mode, piecewise_capture_available, expected):
    assert (
        resolve_adaptive_cudagraph_mode(
            CUDAGraphMode[mode], piecewise_capture_available=piecewise_capture_available
        )
        == CUDAGraphMode[expected]
    )


@pytest.mark.parametrize(
    "target_support,target_bound,device_offsets,additional,error",
    [
        pytest.param(AttentionCGSupport.ALWAYS, None, True, None, None, id="always"),
        pytest.param(
            AttentionCGSupport.UNIFORM_BATCH, 8, True, None, None, id="bounded"
        ),
        pytest.param(
            AttentionCGSupport.UNIFORM_BATCH,
            None,
            True,
            None,
            "TargetBackend allows none",
            id="unsupported",
        ),
        pytest.param(
            AttentionCGSupport.UNIFORM_BATCH,
            7,
            True,
            None,
            "up to 8, but TargetBackend allows at most 7",
            id="too-narrow",
        ),
        pytest.param(
            AttentionCGSupport.UNIFORM_BATCH,
            8,
            False,
            None,
            "trims verification requests",
            id="host-query-lens",
        ),
        pytest.param(
            AttentionCGSupport.ALWAYS,
            None,
            True,
            (AttentionCGSupport.UNIFORM_BATCH, "EncoderBackend"),
            "EncoderBackend allows none",
            id="additional-group",
        ),
    ],
)
def test_manager_checks_target_varlen_cudagraph_bound(
    monkeypatch, target_support, target_bound, device_offsets, additional, error
):
    """Target builders must replay varlen decode graphs of the verification
    width; draft-only groups are not checked."""

    def group(backend_name, layer_name, support, bound=None, mismatch=True):
        class Builder(AttentionMetadataBuilder):
            _cudagraph_support = support

            def __init__(self):
                pass

            def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
                raise NotImplementedError

            if bound is not None:

                @classmethod
                def get_varlen_cudagraph_max_query_len(cls, *_args):
                    return bound

        backend = type(
            backend_name,
            (),
            {"supports_device_cpu_query_lens_mismatch": staticmethod(lambda: mismatch)},
        )
        builder = Builder()
        return SimpleNamespace(
            layer_names=[layer_name],
            backend=backend,
            kv_cache_spec=None,
            metadata_builders=[builder],
            get_metadata_builder=lambda _index: builder,
        )

    groups = [
        [
            group(
                "TargetBackend", "target", target_support, target_bound, device_offsets
            ),
            group("DraftBackend", "draft", AttentionCGSupport.UNIFORM_BATCH),
        ]
    ]
    created = object()
    monkeypatch.setattr(
        adaptive_module,
        "AdaptiveVerificationManager",
        lambda *_args, **_kwargs: created,
    )

    with pytest.raises(ValueError, match=error) if error else nullcontext():
        manager = maybe_create_adaptive_verification_manager(
            enable_adaptive_verification=True,
            attn_groups=groups,
            req_states=SimpleNamespace(num_speculative_steps=7),
            query_start_loc=object(),
            num_bonus_tokens=1,
            max_total_logits=1,
            vllm_config=SimpleNamespace(max_concurrent_batches=2),
            target_layer_names={"target"},
            additional_attn_cg_support=additional,
        )
        assert manager is created


@pytest.mark.skipif(
    not torch.accelerator.is_available(), reason="needs an accelerator device"
)
def test_manager_uses_accelerator_generic_events_and_stream() -> None:
    """The manager must not call CUDA-only APIs; NPU/XPU builds use torch.Event
    and torch.accelerator streams."""
    accelerator = torch.accelerator.current_accelerator()
    assert accelerator is not None
    device = torch.device(accelerator.type, torch.accelerator.current_device_index())
    req_states = SimpleNamespace(
        device=device,
        num_speculative_steps=2,
        max_num_reqs=2,
    )
    manager = AdaptiveVerificationManager(
        req_states,
        torch.zeros(3, dtype=torch.int32, device=device),
        num_bonus_tokens=1,
        max_total_logits=16,
        copy_admitted_drafts_to_host=True,
    )

    manager._copy_events[0].record()
    manager._copy_events[0].synchronize()
    assert manager._admitted_drafts_event is not None
    manager._admitted_drafts_event.record()
    manager._admitted_drafts_event.synchronize()


@pytest.mark.skipif(
    not torch.accelerator.is_available(), reason="needs an accelerator device"
)
def test_budgets_read_confidences_of_oldest_in_flight_step() -> None:
    """With 3 batches in flight, budgets read the confidences recorded 2 steps
    earlier, and a request added since then reads as fully confident."""
    accelerator = torch.accelerator.current_accelerator()
    assert accelerator is not None
    device = torch.device(accelerator.type, torch.accelerator.current_device_index())
    req_states = SimpleNamespace(device=device, num_speculative_steps=1, max_num_reqs=2)
    manager = AdaptiveVerificationManager(
        req_states,
        torch.zeros(3, dtype=torch.int32, device=device),
        num_bonus_tokens=1,
        max_total_logits=16,
        max_concurrent_batches=3,
    )
    batch = SimpleNamespace(num_reqs=2, idx_mapping=torch.arange(2, device=device))

    def record_and_read(step: int) -> list[float]:
        probs = torch.full((2, 1), step / 10, dtype=torch.float32, device=device)
        manager.record_confidences(probs, batch)
        return manager._stale_confidences[manager._stale_idx].np[:, 0].tolist()

    assert record_and_read(1) == [1.0, 1.0]
    assert record_and_read(2) == [1.0, 1.0]
    assert record_and_read(3) == pytest.approx([0.1, 0.1])
    assert record_and_read(4) == pytest.approx([0.2, 0.2])
    # Slots copied before the add hold the previous request's row.
    manager.add_request(1)
    assert record_and_read(5) == pytest.approx([0.3, 1.0])
    assert record_and_read(6) == pytest.approx([0.4, 1.0])
    # Copied after the add: the new request's own confidences.
    assert record_and_read(7) == pytest.approx([0.5, 0.5])


def test_budget_stops_where_marginal_drafts_stop_paying_for_themselves():
    # Only the high-confidence request has drafts. Its confidence lives in
    # slot 1 even though it is first in batch order.
    manager = make_manager(
        np.array([[0.1, 0.1], [0.9, 0.9]], dtype=np.float32),
        np.array([1.0, 1.0, 1.0, 1.25, 100.0]),
    )

    num_tokens = manager.get_num_tokens(
        np.array([3, 1], dtype=np.int32),
        np.array([2, 0], dtype=np.int32),
        np.array([1, 0], dtype=np.int32),
    )
    assert num_tokens == 3  # Two non-draft tokens and one admitted draft.


def test_budget_verifies_every_draft_unless_trimming_saves_enough():
    # Low-confidence drafts would raise the modeled rate, but dropping them
    # saves under MIN_TRIM_SAVING of the step: verify them all.
    manager = make_manager(
        np.array([[0.1, 0.1], [0.9, 0.9]], dtype=np.float32),
        np.array([10.0, 10.0, 10.0, 10.1, 10.2, 10.3, 10.4]),
    )

    manager.get_num_tokens(
        np.array([3, 3], dtype=np.int32),
        np.array([2, 2], dtype=np.int32),
        np.arange(2, dtype=np.int32),
    )
    assert manager._batch_budget is not None
    assert manager._batch_budget[2] == 4


def test_draft_stop_params_price_one_draft_position(monkeypatch):
    """With draft early exit, each step hands the drafter the tokens one more draft
    position must add (the drafter's cost over k, at the step's best tokens per ms)
    and the draft budget."""
    verify_cost_ms = np.array([1.0, 1.0, 1.0, 1.0, 100.0, 100.0, 100.0])
    manager = make_manager(
        np.array([[0.1, 0.1], [0.9, 0.9]], dtype=np.float32), verify_cost_ms
    )
    manager.cost_tables = (np.array([0.0, 0.3, 0.6]), verify_cost_ms)
    manager._confidence_probs = torch.tensor([[0.1, 0.1], [0.9, 0.9]])
    manager._batch_draft_capacity = torch.empty(2, dtype=torch.int32)
    manager._num_non_draft_tokens = torch.empty(2, dtype=torch.int32)
    manager._cu_num_logits = torch.empty(3, dtype=torch.int32)
    manager.query_start_loc = torch.empty(3, dtype=torch.int32)
    manager._draft_survival = None
    manager._copy_admitted_drafts_to_host = False
    early_exit = early_exit_module.DraftEarlyExit(
        max_num_reqs=2, num_speculative_steps=2, device=torch.device("cpu")
    )
    manager._early_exit = early_exit
    for module in (adaptive_module, early_exit_module):
        monkeypatch.setattr(
            module,
            "async_tensor_h2d",
            lambda array, *, out: out.copy_(torch.from_numpy(array)),
        )
    monkeypatch.setattr(
        adaptive_module,
        "assign_draft_token_budget",
        lambda probs, idx_mapping, capacities, budget, survival: capacities.copy_(
            global_topk_budget(probs, idx_mapping, capacities, budget)
        ),
    )

    manager.get_num_tokens(np.array([3, 3]), np.array([2, 2]), np.arange(2))
    manager.reallocate_drafts(torch.arange(2))

    # One draft (survival 0.9) is verified: 2.9 tokens in 0.6 + 1.0 ms.
    tokens_per_ms = 2.9 / 1.6
    assert early_exit.stop_params.tolist() == pytest.approx(
        [0.6 / 2 * tokens_per_ms, 1.0]
    )


def test_budget_estimates_positions_a_stopped_drafter_skipped():
    """Positions a drafter that stopped early did not draft hold confidence 0, which
    would never be verified; with draft early exit, budgets read estimates there."""
    manager = make_manager(
        np.array([[0.9, 0.0], [0.9, 0.0]], dtype=np.float32),
        np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.08, 1.15, 1.20]),
    )
    scheduled, drafts, slots = np.array([3, 3]), np.array([2, 2]), np.arange(2)
    manager.get_num_tokens(scheduled, drafts, slots)
    assert manager._batch_budget is not None
    assert manager._batch_budget[2] == 2

    manager._undrafted = UndraftedConfidence(max_num_reqs=2, num_steps=2)
    num_drafted = SimpleNamespace(np=np.array([1, 1], dtype=np.int32))
    manager._stale_num_drafted = [num_drafted]  # type: ignore[list-item]
    manager.get_num_tokens(scheduled, drafts, slots)
    assert manager._batch_budget is not None
    assert manager._batch_budget[2] == 4


def test_verify_all_budget_leaves_the_batch_as_scheduled():
    """A budget verifying every draft is dropped, so the runner skips the
    device reallocation; a trimmed budget stays for compaction."""
    costs = np.array([10.0, 10.0, 10.0, 10.1, 10.2, 10.3, 10.4])
    manager = make_manager(np.array([[0.1, 0.1], [0.9, 0.9]], dtype=np.float32), costs)
    manager.get_num_tokens(
        np.array([3, 3], dtype=np.int32),
        np.array([2, 2], dtype=np.int32),
        np.arange(2, dtype=np.int32),
    )
    assert manager.verifies_every_draft()
    assert manager._batch_budget is None

    trimming = np.array([10.0, 10.0, 10.0, 20.0, 30.0, 40.0, 50.0])
    manager = make_manager(
        np.array([[0.1, 0.1], [0.9, 0.9]], dtype=np.float32), trimming
    )
    manager.get_num_tokens(
        np.array([3, 3], dtype=np.int32),
        np.array([2, 2], dtype=np.int32),
        np.arange(2, dtype=np.int32),
    )
    assert manager._batch_budget is not None and manager._batch_budget[2] < 4
    assert not manager.verifies_every_draft()
    assert manager._batch_budget is not None


def test_full_budget_is_priced_on_the_uniform_decode_graph():
    # Token-keyed graphs pad 6 tokens to 8, so dropping two drafts looks 20%
    # cheaper; the uniform graph runs all 6 at the 4-token cost: keep them.
    manager = make_manager(
        np.array([[0.9, 0.9, 0.5, 0.5, 0.5]], dtype=np.float32),
        np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.25, 1.25, 1.25, 1.25]),
    )
    scheduled = np.array([6], dtype=np.int32)
    drafts = np.array([5], dtype=np.int32)
    slots = np.array([0], dtype=np.int32)

    manager.get_num_tokens(scheduled, drafts, slots)
    assert manager._batch_budget is not None
    assert manager._batch_budget[2] == 3

    manager.uniform_verify_cost = np.array([np.nan, 1.0])
    manager.get_num_tokens(scheduled, drafts, slots)
    assert manager._batch_budget[2] == 5


def test_undrafted_confidence_averages_drafted_positions():
    """Per slot and position, the mean confidence over the proposals that drafted the
    position, shrunk towards the mean over all slots; a reset forgets the slot."""
    estimates = UndraftedConfidence(max_num_reqs=2, num_steps=3)
    confidences = np.array([[0.8, 0.6, 0.4], [0.2, 0.9, 0.7]])
    estimates.update(confidences, np.array([2, 3], dtype=np.int32), np.arange(2))

    # Each position's population mean starts from one pseudo-observation of 0.5.
    population = np.array([1.5 / 3, 2.0 / 3, 1.2 / 2])
    prior = estimates.PRIOR_COUNT * population
    expected = (np.array([0.8, 0.6, 0.0]) + prior) / (np.array([1, 1, 0]) + 20.0)
    assert estimates.mean(np.array([0]))[0] == pytest.approx(expected)
    estimates.reset(0)
    assert estimates.mean(np.array([0]))[0] == pytest.approx(population)


def test_fill_undrafted_replaces_positions_past_each_draft_count():
    confidences = np.array([[0.9, 0.8, 0.7], [0.6, 0.5, 0.4]])
    filled = fill_undrafted(confidences, np.array([1, 3]), np.full((2, 3), 0.1))
    assert filled.tolist() == [[0.9, 0.1, 0.1], [0.6, 0.5, 0.4]]


@pytest.mark.skipif(
    not torch.accelerator.is_available(), reason="needs an accelerator device"
)
def test_undrafted_estimates_fold_the_oldest_step_drafted_positions() -> None:
    """With 3 batches in flight, a step's confidences enter the estimates when
    budgets start reading them, at the positions each slot drafted."""
    accelerator = torch.accelerator.current_accelerator()
    assert accelerator is not None
    device = torch.device(accelerator.type, torch.accelerator.current_device_index())
    req_states = SimpleNamespace(device=device, num_speculative_steps=2, max_num_reqs=2)
    manager = AdaptiveVerificationManager(
        req_states,
        torch.zeros(3, dtype=torch.int32, device=device),
        num_bonus_tokens=1,
        max_total_logits=16,
        max_concurrent_batches=3,
    )
    early_exit = early_exit_module.DraftEarlyExit(
        max_num_reqs=2, num_speculative_steps=2, device=device
    )
    early_exit.num_drafted_per_req.copy_(torch.tensor([1, 2], dtype=torch.int32))
    manager.enable_draft_early_exit(early_exit)
    batch = SimpleNamespace(
        num_reqs=2,
        idx_mapping=torch.arange(2, device=device),
        idx_mapping_np=np.arange(2),
    )
    probs = torch.tensor([[0.8, 0.0], [0.6, 0.4]], device=device)
    for _ in range(3):
        manager.record_confidences(probs, batch)  # type: ignore[arg-type]

    assert manager._undrafted is not None
    assert manager._undrafted.counts.tolist() == [[1, 0], [1, 1]]
    assert manager._stale_num_drafted[manager._stale_idx].np.tolist() == [1, 2]


def test_profiled_batches_seed_cost_curves_via_consumer(monkeypatch):
    manager = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
    manager.req_states = SimpleNamespace(max_num_batched_tokens=4096, max_num_reqs=64)
    manager.num_speculative_steps = 7
    manager.num_bonus_tokens = 1
    curves: dict[str, list[tuple[int, float]]] = {}
    monkeypatch.setattr(
        manager,
        "set_cost_curves",
        lambda draft, verify, uniform, sigma_curves=None: curves.update(
            draft=draft, verify=verify, uniform=uniform
        ),
    )
    monkeypatch.setattr(manager, "_log_cost_model", lambda *args: None)

    timings = [
        StepTimingSample(
            forward_ms=float(batch["num_tokens"]) / (2 if uniform else 1),
            drafter_ms=1.0,
            num_target_tokens=batch["num_tokens"],
            num_reqs=batch["num_tokens"] // 8,
            # Only the captured sizes replay a graph; the tail sizes run eager.
            full_cudagraph=batch["num_tokens"] <= 1024,
            uniform_token_count=8 if uniform else None,
        )
        for batch in manager.batches_to_profile([8, 1024], [1, 4])
        for uniform in (bool(batch.get("uniform_decode")),)
    ]
    manager.set_initial_cost_curves(timings)

    # Tail beyond the last capture size: 1.5x then doubling to the max.
    assert curves["verify"] == [
        (8, 8.0),
        (1024, 1024.0),
        (1536, 1536.0),
        (2048, 2048.0),
        (4096, 4096.0),
    ]
    # Eager batches must not contribute to the draft curve: keyed by request
    # count they would land inside the captured range and, once made monotonic,
    # smear that eager cost across every larger request count.
    assert curves["draft"] == [(1, 1.0), (4, 1.0), (128, 1.0)]
    # Uniform decode graphs: 1 and 4 requests of 8 tokens, keyed by requests.
    assert curves["uniform"] == [(1, 4.0), (4, 16.0)]


def test_merge_rank_cost_points_prices_the_slowest_rank_with_pooled_noise():
    costs, sigmas, spread = merge_rank_cost_points(
        [{1: [10.0, 10.2, 9.8], 4: [10.5]}, {1: [10.4, 10.4, 10.4], 8: [11.0]}]
    )
    assert costs == [(1, 10.4), (4, 10.5), (8, 11.0)]
    # Every replay on every rank: 9.8, 10.0, 10.2 and three times 10.4.
    pooled = np.std([10.0, 10.2, 9.8, 10.4, 10.4, 10.4], ddof=1)
    assert sigmas == [(1, pytest.approx(pooled)), (4, 0.0), (8, 0.0)]
    assert spread == pytest.approx(0.04)


def test_trim_must_clear_the_profile_noise():
    # Two non-draft tokens plus up to four drafts: verifying the two confident
    # drafts costs 9.4 ms, all four 10 ms. Dropping the low-confidence pair saves
    # 6% of the step, above MIN_TRIM_SAVING; with noisy profiles it no longer
    # clears the margin.
    costs = np.array([10.0, 10.0, 9.4, 9.4, 9.4, 10.0, 10.0])
    confidences = np.array([[0.1, 0.1], [0.9, 0.9]], dtype=np.float32)

    def budget(sigma_ms: float) -> int:
        manager = make_manager(confidences, costs)
        manager.verify_sigma = np.full(len(costs), sigma_ms)
        manager.get_num_tokens(
            np.array([3, 3], dtype=np.int32),
            np.array([2, 2], dtype=np.int32),
            np.arange(2, dtype=np.int32),
        )
        assert manager._batch_budget is not None
        return manager._batch_budget[2]

    assert budget(0.0) == 2
    # 2 std of two 0.1 ms costs is 0.28 ms, about 3% of the step: verify all.
    assert budget(0.1) == 4


def profiling_manager(
    cost_scale: float,
) -> tuple[AdaptiveVerificationManager, list[StepTimingSample], dict]:
    """A manager whose profiled steps cost `cost_scale` ms per token, and the
    curves and dispersions it hands to set_cost_curves."""
    manager = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
    manager.req_states = SimpleNamespace(max_num_batched_tokens=64, max_num_reqs=8)
    manager.num_speculative_steps = 5
    manager.num_bonus_tokens = 1
    curves: dict = {}

    def capture(draft, verify, uniform=None, sigma_curves=None) -> None:
        curves.update(draft=draft, verify=verify, uniform=uniform, sigma=sigma_curves)

    setattr(manager, "set_cost_curves", capture)  # noqa: B010  # Instance override.
    setattr(manager, "_log_cost_model", lambda *args: None)  # noqa: B010
    timings = [
        StepTimingSample(
            forward_ms=cost_scale * batch["num_tokens"] * (1 + 0.01 * replay),
            drafter_ms=cost_scale,
            num_target_tokens=batch["num_tokens"],
            num_reqs=max(1, batch["num_tokens"] // 6),
            full_cudagraph=True,
            uniform_token_count=6 if batch.get("uniform_decode") else None,
        )
        for replay, batch in enumerate(manager.batches_to_profile([4, 8], [1]))
    ]
    return manager, timings, curves


def dp_cost_curve_worker(rank: int, world_size: int, store: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{store}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    parallel_state._DP = parallel_state.GroupCoordinator(
        group_ranks=[list(range(world_size))],
        local_rank=0,
        torch_distributed_backend="gloo",
        use_device_communicator=False,
        use_message_queue_broadcaster=False,
        group_name="dp",
    )
    tp_group = SimpleNamespace(broadcast_object=lambda obj, src=0: obj, rank_in_group=0)
    setattr(adaptive_module, "get_tp_group", lambda: tp_group)  # noqa: B010

    # The last rank profiles slowest, as a straggler does under EP.
    manager, timings, curves = profiling_manager(cost_scale=1.0 + rank / 10)
    manager.set_initial_cost_curves(timings)
    gathered: list = [None] * world_size
    dist.all_gather_object(gathered, curves)

    parallel_state._DP.destroy()
    parallel_state._DP = None
    dist.destroy_process_group()
    assert all(c == gathered[0] for c in gathered), gathered
    # Per point, the slowest rank's median replay.
    _, slowest_timings, _ = profiling_manager(cost_scale=1.0 + (world_size - 1) / 10)
    verify: dict[int, list[float]] = {}
    for t in slowest_timings:
        if t.uniform_token_count is None:
            verify.setdefault(t.num_target_tokens, []).append(t.forward_ms)
    assert gathered[0]["verify"] == [
        (k, float(np.median(v))) for k, v in verify.items()
    ]
    # Dispersions pool every replay of every rank, so they cover the rank spread.
    sigma = dict(gathered[0]["sigma"][1])
    assert all(sigma[k] > 0 for k in verify)


@pytest.mark.parametrize("world_size", [2, 4])
def test_dp_ranks_share_one_cost_table(world_size, tmp_path):
    """DP ranks step together, so all of them must price draft budgets with the
    same table, taken from the slowest rank, however their own profiles vary."""
    mp.spawn(
        dp_cost_curve_worker,
        args=(world_size, str(tmp_path / "store")),
        nprocs=world_size,
    )


def test_compact_batch_preserves_totals_and_bounds():
    # The CPU placeholder layout must keep the batch total equal to the GPU
    # total and every verification row within decode_query_len, or downstream
    # CPU metadata desyncs from the reallocated GPU boundaries.
    manager = make_manager(
        np.array([[0.9, 0.9], [0.9, 0.9], [1.0, 1.0]], dtype=np.float32),
        np.array([1.0] * 44 + [100.0] * 3),
    )
    manager.req_states.num_computed_tokens_np = np.zeros(3, dtype=np.int32)
    manager.req_states.prefill_len.np = np.array([0, 0, 60], dtype=np.int32)
    scheduled = np.array([3, 3, 40], dtype=np.int32)
    drafts = np.array([2, 2, 0], dtype=np.int32)
    num_tokens = manager.get_num_tokens(scheduled, drafts, np.arange(3))
    cu_num_logits_np = np.array([0, 3, 6, 7], dtype=np.int32)
    compacted, _ = manager.compact_batch(drafts, scheduled, cu_num_logits_np)

    assert int(compacted.sum()) == num_tokens
    num_steps = manager.num_speculative_steps
    assert (compacted[:2] <= 1 + num_steps).all()
    assert compacted[2] == 40


def test_budget_caps_at_one_rejection_sampler_chunk():
    # The chunked verification path cannot address the compacted logits
    # layout, so the budget must keep total logits within a single chunk.
    manager = make_manager(
        np.array([[0.9, 0.9], [0.9, 0.9]], dtype=np.float32),
        np.ones(7),
    )
    manager._max_total_logits = 3  # 2 bonus logits + at most 1 draft
    manager.get_num_tokens(np.array([3, 3]), np.array([2, 2]), np.arange(2))
    assert manager._batch_budget is not None
    _, _, draft_budget = manager._batch_budget
    assert draft_budget <= 1


@pytest.mark.parametrize(
    ("graph_tokens", "max_total_logits", "expected_budget"),
    [(5, 16, 3), (8, 16, 4), (8, 3, 1)],
    ids=["graph", "scheduled-drafts", "logits"],
)
def test_refill_draft_budget_limits(graph_tokens, max_total_logits, expected_budget):
    """Refilling a DP-synced graph stops at the tightest of its three limits."""
    # Any draft is too expensive, so the initial budget is zero.
    manager = make_manager(
        np.full((2, 2), 0.9, dtype=np.float32), np.array([1.0] * 3 + [100.0] * 4)
    )
    manager._max_total_logits = max_total_logits
    num_tokens = manager.get_num_tokens(
        np.array([3, 3]), np.array([2, 2]), np.arange(2)
    )
    assert num_tokens == 2

    batch_desc = SimpleNamespace(
        cg_mode=CUDAGraphMode.FULL, max_query_len=3, num_tokens=graph_tokens
    )
    num_tokens = manager.refill_draft_budget(
        batch_desc, SimpleNamespace(), num_tokens, decode_graph_eligible=True
    )
    assert isinstance(num_tokens, int)
    assert num_tokens == 2 + expected_budget
    assert manager._batch_budget is not None
    assert manager._batch_budget[2] == expected_budget


@pytest.mark.parametrize(
    (
        "dp_sync_state",
        "decode_graph_eligible",
        "cg_mode",
        "max_query_len",
        "graph_toks",
    ),
    [
        (None, True, CUDAGraphMode.FULL, 3, 8),
        (SimpleNamespace(), False, CUDAGraphMode.FULL, 3, 8),
        (SimpleNamespace(), True, CUDAGraphMode.PIECEWISE, 3, 8),
        (SimpleNamespace(), True, CUDAGraphMode.NONE, 3, 8),
        (SimpleNamespace(), True, CUDAGraphMode.FULL, None, 8),
        (SimpleNamespace(), True, CUDAGraphMode.FULL, 3, 2),
    ],
    ids=[
        "no-dp-sync",
        "not-decode-eligible",
        "piecewise",
        "eager",
        "no-max-query-len",
        "no-spare-graph-slots",
    ],
)
def test_refill_draft_budget_noop_guards(
    dp_sync_state, decode_graph_eligible, cg_mode, max_query_len, graph_toks
):
    """Refill must stay a no-op outside a DP-synced varlen FULL decode graph."""
    manager = make_manager(
        np.full((2, 2), 0.9, dtype=np.float32), np.array([1.0] * 3 + [100.0] * 4)
    )
    num_tokens = manager.get_num_tokens(
        np.array([3, 3], dtype=np.int32),
        np.array([2, 2], dtype=np.int32),
        np.arange(2, dtype=np.int32),
    )
    assert num_tokens == 2

    batch_desc = SimpleNamespace(
        cg_mode=cg_mode, max_query_len=max_query_len, num_tokens=graph_toks
    )
    refilled = manager.refill_draft_budget(
        batch_desc,
        dp_sync_state,
        num_tokens,
        decode_graph_eligible=decode_graph_eligible,
    )
    assert refilled == 2
    assert manager._batch_budget is not None
    assert manager._batch_budget[2] == 0


def test_refill_draft_budget_edge_cases_and_verifies_every_draft(monkeypatch):
    """Cover None budget, negative logit headroom, full refill skipping GPU
    reallocation via verifies_every_draft(), and partial refill compaction."""
    manager = make_manager(
        np.array([[0.1, 0.1], [0.9, 0.9]], dtype=np.float32),
        np.array([1.0] * 3 + [100.0] * 4),
    )
    varlen_full_8 = SimpleNamespace(
        cg_mode=CUDAGraphMode.FULL, max_query_len=3, num_tokens=8
    )

    # No stashed budget (e.g., batch had no scheduled drafts): safe no-op.
    manager._batch_budget = None
    assert (
        manager.refill_draft_budget(
            varlen_full_8, SimpleNamespace(), 4, decode_graph_eligible=True
        )
        == 4
    )

    # Negative logit headroom (_max_total_logits < num_reqs * num_bonus_tokens)
    # must leave draft_budget clamped at 0.
    manager._max_total_logits = 1
    scheduled = np.array([3, 3], dtype=np.int32)
    drafts = np.array([2, 2], dtype=np.int32)
    slots = np.array([1, 0], dtype=np.int32)
    num_tokens = manager.get_num_tokens(scheduled, drafts, slots)
    assert num_tokens == 2
    assert (
        manager.refill_draft_budget(
            varlen_full_8, SimpleNamespace(), num_tokens, decode_graph_eligible=True
        )
        == 2
    )
    assert manager._batch_budget is not None and manager._batch_budget[2] == 0

    # Full refill restores all scheduled drafts, so verifies_every_draft()
    # drops _batch_budget and lets the runner skip device reallocation.
    manager._max_total_logits = 16
    num_tokens = manager.get_num_tokens(scheduled, drafts, slots)
    assert num_tokens == 2
    refilled = manager.refill_draft_budget(
        varlen_full_8, SimpleNamespace(), num_tokens, decode_graph_eligible=True
    )
    assert refilled == 6
    assert manager.verifies_every_draft()
    assert manager._batch_budget is None

    # Partial refill keeps the batch trimmed with the expanded budget through
    # compact_batch and reallocate_drafts without rebuilding dicts.
    num_tokens = manager.get_num_tokens(scheduled, drafts, slots)
    assert num_tokens == 2
    varlen_full_5 = SimpleNamespace(
        cg_mode=CUDAGraphMode.FULL, max_query_len=3, num_tokens=5
    )
    refilled = manager.refill_draft_budget(
        varlen_full_5, SimpleNamespace(), num_tokens, decode_graph_eligible=True
    )
    assert refilled == 5
    assert not manager.verifies_every_draft()

    cu_num_logits_np = np.array([0, 3, 6], dtype=np.int32)
    compacted, _ = manager.compact_batch(drafts, scheduled, cu_num_logits_np)
    assert int(compacted.sum()) == 5

    monkeypatch.setattr(
        adaptive_module,
        "assign_draft_token_budget",
        lambda probs, idx_mapping, capacities, budget, survival: capacities.copy_(
            global_topk_budget(probs, idx_mapping, capacities, budget)
        ),
    )
    monkeypatch.setattr(
        adaptive_module,
        "async_tensor_h2d",
        lambda array, *, out: out.copy_(torch.from_numpy(array)),
    )
    manager._confidence_probs = torch.tensor(
        [[0.1, 0.1], [0.9, 0.9]], dtype=torch.float32
    )
    manager._batch_draft_capacity = torch.empty(2, dtype=torch.int32)
    manager._num_non_draft_tokens = torch.empty(2, dtype=torch.int32)
    manager._cu_num_logits = torch.empty(3, dtype=torch.int32)
    manager.query_start_loc = torch.empty(3, dtype=torch.int32)
    manager._draft_survival = None
    manager._copy_admitted_drafts_to_host = False
    cu_logits, q_start, total_drafts, admitted = manager.reallocate_drafts(
        torch.from_numpy(slots)
    )
    assert total_drafts == 3
    assert admitted is None
    # Row 0 maps to slot 1 (0.9, 0.9) -> gets 2 drafts; row 1 maps to slot 0 -> gets 1.
    assert cu_logits.tolist() == [0, 3, 5]
    assert q_start.tolist() == [0, 3, 5]
    assert manager._batch_budget is None


def test_zero_budget_rebuilds_cpu_cu_num_logits():
    # When one bonus row per request already overflows a verification chunk, the
    # budget clamps to zero but the batch still needs chunking. Every capacity is
    # zeroed on device, so the CPU can name that layout exactly -- and must, since
    # _iter_request_chunks slices the compacted logits with these offsets.
    #
    # The third request is a chunked prefill (no drafts, still mid-prompt). The
    # runner gives *every* request num_bonus_tokens logits rows regardless
    # (num_logits = num_draft_tokens_per_req + num_bonus_tokens), so the rebuilt
    # offsets stay uniform rather than skipping non-verification rows.
    manager = make_manager(
        np.array([[0.9, 0.9], [0.9, 0.9], [1.0, 1.0]], dtype=np.float32),
        np.ones(64),
    )
    manager.req_states.num_computed_tokens_np = np.zeros(3, dtype=np.int32)
    manager.req_states.prefill_len.np = np.array([0, 0, 60], dtype=np.int32)
    manager._max_total_logits = 2  # < 3 requests * 1 bonus token

    scheduled = np.array([3, 3, 40], dtype=np.int32)
    drafts = np.array([2, 2, 0], dtype=np.int32)
    manager.get_num_tokens(scheduled, drafts, np.arange(3))
    assert manager._batch_budget is not None
    _, _, draft_budget = manager._batch_budget
    assert draft_budget == 0

    scheduled_cu_num_logits = np.array([0, 3, 6, 7], dtype=np.int32)
    compacted, cu_num_logits_np = manager.compact_batch(
        drafts, scheduled, scheduled_cu_num_logits
    )

    # One bonus row per request, matching cumsum(capacities + num_bonus_tokens)
    # with every capacity zeroed -- the prefill row included.
    expected = np.arange(4, dtype=np.int32) * manager.num_bonus_tokens
    assert np.array_equal(cu_num_logits_np, expected)
    assert cu_num_logits_np.dtype == scheduled_cu_num_logits.dtype
    # The prefill keeps its scheduled tokens; only drafts are dropped.
    assert np.array_equal(compacted, np.array([1, 1, 40], dtype=np.int32))


def global_topk_budget(
    confidence_probs: torch.Tensor,
    idx_mapping: torch.Tensor,
    capacities: torch.Tensor,
    draft_budget: int,
) -> torch.Tensor:
    survival = confidence_probs[idx_mapping].cumprod(dim=1)
    steps = torch.arange(survival.shape[1], device=survival.device)
    survival = survival.masked_fill(steps >= capacities[:, None], -float("inf"))
    admitted = torch.zeros(survival.numel(), dtype=torch.bool, device=survival.device)
    admitted[survival.flatten().topk(draft_budget).indices] = True
    return admitted.view_as(survival).sum(dim=1, dtype=torch.int32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("num_steps", [3, 8])
@pytest.mark.parametrize("num_reqs", [1, 2, 300])
def test_draft_budget_kernel_matches_global_topk(num_steps, num_reqs):
    """With distinct survivals the per-request admits equal a global top-k."""
    max_num_reqs = 512
    gen = torch.Generator(device="cuda").manual_seed(num_reqs * num_steps)
    confidence_probs = torch.rand(max_num_reqs, num_steps, device="cuda", generator=gen)
    idx_mapping = torch.randperm(max_num_reqs, device="cuda", generator=gen)
    idx_mapping = idx_mapping[:num_reqs]
    scheduled = torch.randint(
        1, num_steps + 1, (num_reqs,), dtype=torch.int32, device="cuda", generator=gen
    )
    scheduled[0] = num_steps
    survival = torch.empty(max_num_reqs * num_steps, dtype=torch.int32, device="cuda")
    num_scheduled = int(scheduled.sum())
    # The caller only invokes the kernel when the budget binds.
    budgets = {1, num_scheduled // 2, num_scheduled - 1}
    for draft_budget in sorted(b for b in budgets if 0 < b < num_scheduled):
        capacities = scheduled.clone()
        assign_draft_token_budget(
            confidence_probs, idx_mapping, capacities, draft_budget, survival
        )
        expected = global_topk_budget(
            confidence_probs, idx_mapping, scheduled, draft_budget
        )
        assert torch.equal(capacities, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_draft_budget_kernel_admits_exact_budget_on_ties():
    """Tied survivals are handed out in request order, across request blocks."""
    num_reqs, num_steps = 300, 3
    confidence_probs = torch.ones(num_reqs, num_steps, device="cuda")
    idx_mapping = torch.arange(num_reqs, device="cuda")
    capacities = torch.full((num_reqs,), num_steps, dtype=torch.int32, device="cuda")
    survival = torch.empty(num_reqs * num_steps, dtype=torch.int32, device="cuda")
    assign_draft_token_budget(confidence_probs, idx_mapping, capacities, 800, survival)
    assert capacities.tolist() == [3] * 266 + [2] + [0] * 33


def test_max_verify_tokens_caps_get_num_tokens_and_refill(monkeypatch):
    """VLLM_ADAPTIVE_VERIFICATION_MAX_VERIFY_TOKENS hard-caps total verify
    tokens in both get_num_tokens() and refill_draft_budget()."""
    num_reqs, num_steps = 58, 5
    # High confidence everywhere and flat cost curve would normally verify all
    # 58 * 6 = 348 tokens (or pick uniform_verify_cost).
    verify_costs = np.ones(400, dtype=np.float64)
    manager = make_manager(
        np.full((num_reqs, num_steps), 0.99, dtype=np.float32), verify_costs
    )
    manager.uniform_verify_cost = np.full(num_reqs + 1, 0.5, dtype=np.float64)
    scheduled = np.full(num_reqs, 1 + num_steps, dtype=np.int32)
    drafts = np.full(num_reqs, num_steps, dtype=np.int32)
    slots = np.arange(num_reqs, dtype=np.int32)

    # Default 0: uncapped, verifies every draft (58 * 6 = 348).
    monkeypatch.setenv("VLLM_ADAPTIVE_VERIFICATION_MAX_VERIFY_TOKENS", "0")
    assert manager.get_num_tokens(scheduled, drafts, slots) == 348
    assert manager.verifies_every_draft()

    # Capped at 240: draft budget clamped to 240 - 58 = 182; uniform cost must
    # not override and drag the rank back up to 348.
    monkeypatch.setenv("VLLM_ADAPTIVE_VERIFICATION_MAX_VERIFY_TOKENS", "240")
    num_tokens = manager.get_num_tokens(scheduled, drafts, slots)
    assert num_tokens == 240
    assert not manager.verifies_every_draft()
    assert manager._batch_budget is not None
    assert manager._batch_budget[2] == 182

    # Refill inside a wider DP-synced varlen bucket (256) stays capped at 240.
    wider_desc = SimpleNamespace(
        cg_mode=CUDAGraphMode.FULL, max_query_len=6, num_tokens=256
    )
    assert (
        manager.refill_draft_budget(
            wider_desc, SimpleNamespace(), num_tokens, decode_graph_eligible=True
        )
        == 240
    )

    # Low batch (20 reqs -> 120 tokens <= 240) stays uncapped and verifies all.
    small_sched = np.full(20, 1 + num_steps, dtype=np.int32)
    small_drafts = np.full(20, num_steps, dtype=np.int32)
    small_slots = np.arange(20, dtype=np.int32)
    assert manager.get_num_tokens(small_sched, small_drafts, small_slots) == 120
    assert manager.verifies_every_draft()

    # Non-draft tokens already >= cap (e.g. mixed prefill): draft budget -> 0.
    prefill_sched = np.array([300, 6], dtype=np.int32)
    prefill_drafts = np.array([0, 5], dtype=np.int32)
    assert (
        manager.get_num_tokens(
            prefill_sched, prefill_drafts, np.array([0, 1], dtype=np.int32)
        )
        == 301
    )
    assert manager._batch_budget is not None
    assert manager._batch_budget[2] == 0
