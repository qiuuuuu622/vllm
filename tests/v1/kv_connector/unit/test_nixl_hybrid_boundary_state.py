# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NIXL P/D for Mamba hybrids with prefix caching and `ssm_boundary_state_xfer`:
the decode pod caches the prompt's reusable boundary state, so a later turn
sent to it alone gets a prefix hit. Drives real P and D schedulers."""

from unittest.mock import patch

import pytest
import torch

from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, MambaSpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

from .utils import (
    EOS_TOKEN_ID,
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
    make_kv_cache_config,
    make_kv_cache_group,
)

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 16
FA_GROUP, MAMBA_GROUP = 0, 1


@pytest.fixture(autouse=True)
def _cpu_device_type():
    with patch.object(current_platform, "device_type", "cpu"):
        yield


def _make_scheduler(
    kv_role: str,
    num_mamba_groups: int = 1,
    ssm_boundary_state_xfer: bool = True,
    block_size: int = BLOCK_SIZE,
    hash_block_size: int | None = None,
    num_prefill_checkpoint_blocks: int = 0,
    use_multi_connector: bool = False,
    num_speculative_blocks: int = 0,
):
    resolved_hash_block_size = hash_block_size or block_size
    nixl_extra = {"ssm_boundary_state_xfer": ssm_boundary_state_xfer}
    if use_multi_connector:
        kv_connector = "MultiConnector"
        kv_connector_extra_config = {
            "connectors": [
                {
                    "kv_connector": "NixlConnector",
                    "kv_role": kv_role,
                    "kv_connector_extra_config": nixl_extra,
                }
            ]
        }
    else:
        kv_connector = "NixlConnector"
        kv_connector_extra_config = nixl_extra

    vllm_config = create_vllm_config(
        block_size=block_size,
        max_num_batched_tokens=max(256, block_size * 4),
        kv_connector=kv_connector,
        kv_role=kv_role,
        kv_connector_extra_config=kv_connector_extra_config,
    )
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = False
    vllm_config.scheduler_config.async_scheduling = False
    if hash_block_size is not None and hash_block_size < block_size:
        vllm_config.cache_config.prefix_match_unit = hash_block_size

    if num_prefill_checkpoint_blocks > 0 or num_speculative_blocks > 0:
        kv_cache_groups = [
            make_kv_cache_group(
                ["layer0", "layer2"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=4,
                    head_size=16,
                    dtype=torch.float16,
                ),
            ),
            make_kv_cache_group(
                ["mamba0", "mamba1"],
                MambaSpec(
                    block_size=block_size,
                    shapes=((16,), (16,)),
                    dtypes=(torch.float16,),
                ),
                MambaManager,
                MambaManager.config(
                    enable_prefix_caching=True,
                    num_speculative_blocks=num_speculative_blocks,
                    num_prefill_checkpoint_blocks=num_prefill_checkpoint_blocks,
                    prefill_checkpoint_alignment=resolved_hash_block_size,
                ),
            ),
        ]
        kv_cache_config = KVCacheConfig(
            num_blocks=200, kv_cache_tensors=[], kv_cache_groups=kv_cache_groups
        )
    else:
        kv_cache_config = make_kv_cache_config(
            block_size=block_size,
            mamba_enabled=True,
            enable_prefix_caching=True,
            num_blocks=200,
        )
    kv_cache_config.hash_block_size = resolved_hash_block_size
    mamba_group = kv_cache_config.kv_cache_groups[MAMBA_GROUP]
    mamba_spec = next(iter(mamba_group.kv_cache_specs.values()))
    for i in range(1, num_mamba_groups):
        kv_cache_config.kv_cache_groups.append(
            make_kv_cache_group(
                [f"mamba_extra{i}"],
                mamba_spec,
                MambaManager,
                mamba_group.manager_config,
            )
        )
    return create_scheduler(
        vllm_config,
        kv_cache_config=kv_cache_config,
        hash_block_size=resolved_hash_block_size,
    )


def _make_request(
    request_id: str,
    prompt: list[int],
    max_tokens: int,
    hash_block_size: int = BLOCK_SIZE,
) -> Request:
    # Ensures the NONE hash is initialized, as create_request does.
    create_request(num_tokens=1, block_size=hash_block_size)
    sampling_params = SamplingParams(max_tokens=max_tokens)
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    return Request(
        request_id=request_id,
        prompt_token_ids=list(prompt),
        sampling_params=sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=get_request_block_hasher(hash_block_size, sha256),
    )


def _run_prefill(
    prefiller,
    prompt: list[int],
    request_id: str = "p-1",
    hash_block_size: int = BLOCK_SIZE,
) -> tuple[Request, dict]:
    """Prefill `prompt` on the producer until it finishes; return the
    request and the kv_transfer_params handed to the decoder."""
    request = _make_request(
        request_id, prompt, max_tokens=1, hash_block_size=hash_block_size
    )
    request.kv_transfer_params = dict(do_remote_prefill=False, do_remote_decode=True)
    prefiller.add_request(request)
    for _ in range(8):
        scheduler_output = prefiller.schedule()
        if request.num_computed_tokens >= request.num_prompt_tokens:
            model_output = create_model_runner_output([request])
        else:
            model_output = ModelRunnerOutput(
                req_ids=[request.request_id],
                sampled_token_ids=[[]],
            )
        engine_outputs = prefiller.update_from_output(scheduler_output, model_output)
        if engine_outputs and engine_outputs[0].outputs:
            return request, engine_outputs[0].outputs[0].kv_transfer_params
    raise AssertionError("prefill did not finish")


def _run_decode(
    decoder,
    prompt: list[int],
    params: dict,
    num_output: int,
    request_id: str = "d-1",
    hash_block_size: int = BLOCK_SIZE,
):
    """Receive `prompt` from the prefiller, decode `num_output` tokens and
    finish. Returns the local SSM block ids the decoder asked to receive into
    and the generated tokens."""
    request = _make_request(
        request_id, prompt, max_tokens=num_output, hash_block_size=hash_block_size
    )
    request.kv_transfer_params = dict(
        params, do_remote_prefill=True, do_remote_decode=False
    )
    decoder.add_request(request)

    scheduler_output = decoder.schedule()
    recv = scheduler_output.kv_connector_metadata.reqs_to_recv[request.request_id]
    local_ssm_block_ids = list(recv.local_block_ids[MAMBA_GROUP])
    decoder.update_from_output(
        scheduler_output,
        create_model_runner_output([], finished_recving={request.request_id}),
    )

    output_tokens: list[int] = []
    for i in range(num_output):
        scheduler_output = decoder.schedule()
        token = 1000 + i
        last = i == num_output - 1
        decoder.update_from_output(
            scheduler_output,
            create_model_runner_output([request], use_eos=last, token_id=token),
        )
        output_tokens.append(EOS_TOKEN_ID if last else token)
    decoder.schedule()
    assert request.is_finished()
    return local_ssm_block_ids, output_tokens


def _decode_pod_hit(
    decoder,
    prompt: list[int],
    output_tokens: list[int],
    hash_block_size: int = BLOCK_SIZE,
) -> int:
    turn2 = prompt + output_tokens + [500 + i for i in range(10)]
    request = _make_request(
        "d-next", turn2, max_tokens=1, hash_block_size=hash_block_size
    )
    _, num_hit_tokens, _ = decoder.kv_cache_manager.get_computed_blocks(request)
    return num_hit_tokens


def _turn1_prompt(num_tokens: int) -> list[int]:
    return [7 + i for i in range(num_tokens)]


def test_decode_pod_hits_prompt_boundary_after_nixl_receive():
    """58-token prompt, block 16: P computes 57 tokens and also sends its state
    at 48, so the decode pod resumes the next turn from 48."""
    prefiller = _make_scheduler("kv_producer")
    decoder = _make_scheduler("kv_consumer")
    prompt = _turn1_prompt(58)

    _, params = _run_prefill(prefiller, prompt)
    assert params["remote_ssm_boundary_tokens"] == 48
    assert len(params["remote_block_ids"][MAMBA_GROUP]) == 2

    local_ssm_block_ids, output_tokens = _run_decode(
        decoder, prompt, params, num_output=3
    )
    assert len(local_ssm_block_ids) == 2
    assert _decode_pod_hit(decoder, prompt, output_tokens) == 48


@pytest.mark.parametrize(
    "p_xfer,d_xfer", [(False, False), (False, True), (True, False)]
)
def test_boundary_state_needs_flag_on_both_sides(p_xfer, d_xfer):
    """Off by default; with the flag on only one side, the decode pod receives
    only the running state as today and caches no boundary state. P still
    frees every block, including a boundary pin D never reads, once D is done."""
    prefiller = _make_scheduler("kv_producer", ssm_boundary_state_xfer=p_xfer)
    decoder = _make_scheduler("kv_consumer", ssm_boundary_state_xfer=d_xfer)
    pool = prefiller.kv_cache_manager.block_pool
    num_free = pool.get_num_free_blocks()
    prompt = _turn1_prompt(58)

    request, params = _run_prefill(prefiller, prompt)
    local_ssm_block_ids, output_tokens = _run_decode(
        decoder, prompt, params, num_output=2
    )
    assert len(local_ssm_block_ids) == 1
    assert _decode_pod_hit(decoder, prompt, output_tokens) == 0

    scheduler_output = prefiller.schedule()
    prefiller.update_from_output(
        scheduler_output,
        create_model_runner_output([], finished_sending={request.request_id}),
    )
    prefiller.schedule()
    assert pool.get_num_free_blocks() == num_free


def test_decoder_without_boundary_slot_drops_it_from_the_remote_list():
    """P sends a boundary state D keeps no slot for (flag off on D): D drops
    it from the remote list, so local and remote SSM lists pair slot for slot
    on every read path, not only the ones that trim from the tail."""
    prefiller = _make_scheduler("kv_producer")
    decoder = _make_scheduler("kv_consumer", ssm_boundary_state_xfer=False)
    prompt = _turn1_prompt(58)

    _, params = _run_prefill(prefiller, prompt)
    sent = list(params["remote_block_ids"][MAMBA_GROUP])
    assert len(sent) == 2

    request = _make_request("d-1", prompt, max_tokens=2)
    request.kv_transfer_params = dict(
        params, do_remote_prefill=True, do_remote_decode=False
    )
    decoder.add_request(request)
    recv = decoder.schedule().kv_connector_metadata.reqs_to_recv["d-1"]
    assert list(recv.local_block_ids[MAMBA_GROUP]) == [
        recv.local_block_ids[MAMBA_GROUP][0]
    ]
    assert recv.remote is not None
    assert list(recv.remote.block_ids[MAMBA_GROUP]) == sent[1:]


def test_prompt_ending_on_boundary_sends_running_state_only():
    """49 tokens: P computes exactly 48, so its running state is the boundary
    state and one slot is enough."""
    prefiller = _make_scheduler("kv_producer")
    decoder = _make_scheduler("kv_consumer")
    prompt = _turn1_prompt(49)

    _, params = _run_prefill(prefiller, prompt)
    assert "remote_ssm_boundary_tokens" not in params
    assert len(params["remote_block_ids"][MAMBA_GROUP]) == 1

    _, output_tokens = _run_decode(decoder, prompt, params, num_output=2)
    assert _decode_pod_hit(decoder, prompt, output_tokens) == 48


def test_prefiller_holds_boundary_state_until_sent():
    """The boundary block must not be recycled while D may still read it."""
    prefiller = _make_scheduler("kv_producer")
    request, params = _run_prefill(prefiller, _turn1_prompt(58))
    boundary = prefiller.kv_cache_manager.block_pool.blocks[
        params["remote_block_ids"][MAMBA_GROUP][0]
    ]
    assert boundary.ref_cnt > 0

    scheduler_output = prefiller.schedule()
    prefiller.update_from_output(
        scheduler_output,
        create_model_runner_output([], finished_sending={request.request_id}),
    )
    prefiller.schedule()
    assert boundary.ref_cnt == 0
    assert boundary.block_hash is not None


@pytest.mark.parametrize("num_prefill_checkpoint_blocks", [0, 1])
def test_prefiller_holds_only_the_sent_ssm_blocks(num_prefill_checkpoint_blocks):
    """A finished P/D request returns its speculative SSM scratch slots at once
    and holds the states D reads until they are sent."""
    prefiller = _make_scheduler(
        "kv_producer",
        num_prefill_checkpoint_blocks=num_prefill_checkpoint_blocks,
        num_speculative_blocks=2,
    )
    pool = prefiller.kv_cache_manager.block_pool
    num_free = pool.get_num_free_blocks()
    request, params = _run_prefill(prefiller, _turn1_prompt(58))
    mamba = prefiller.kv_cache_manager.coordinator.single_type_managers[MAMBA_GROUP]
    held = {
        b.block_id for b in mamba.req_to_blocks[request.request_id] if not b.is_null
    }
    sent = params["remote_block_ids"][MAMBA_GROUP]
    assert len(sent) == 2
    assert held <= set(sent)
    assert all(pool.blocks[block_id].ref_cnt > 0 for block_id in sent)

    scheduler_output = prefiller.schedule()
    prefiller.update_from_output(
        scheduler_output,
        create_model_runner_output([], finished_sending={request.request_id}),
    )
    prefiller.schedule()
    assert pool.get_num_free_blocks() == num_free


def test_aborted_prefill_releases_boundary_pin():
    prefiller = _make_scheduler("kv_producer")
    pool = prefiller.kv_cache_manager.block_pool
    num_free = pool.get_num_free_blocks()
    request = _make_request("p-1", _turn1_prompt(58), max_tokens=1)
    request.kv_transfer_params = dict(do_remote_prefill=False, do_remote_decode=True)
    prefiller.add_request(request)
    scheduler_output = prefiller.schedule()
    prefiller.update_from_output(
        scheduler_output,
        ModelRunnerOutput(
            req_ids=[request.request_id],
            sampled_token_ids=[[]],
        ),
    )
    prefiller.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    assert pool.get_num_free_blocks() == num_free


def test_decoder_local_hit_past_boundary_reserves_nothing():
    """A decode pod that already caches the prompt has the boundary state."""
    prefiller = _make_scheduler("kv_producer")
    decoder = _make_scheduler("kv_consumer")
    prompt = _turn1_prompt(58)

    _, params = _run_prefill(prefiller, prompt)
    _run_decode(decoder, prompt, params, num_output=2)

    _, params = _run_prefill(prefiller, prompt, request_id="p-2")
    local_ssm_block_ids, _ = _run_decode(
        decoder, prompt, params, num_output=2, request_id="d-2"
    )
    assert len(local_ssm_block_ids) == 1


def test_every_mamba_group_sends_and_caches_its_boundary_state():
    """Hybrids such as Qwen3.5 / GLM-5.3 have several GDN/KDA groups."""
    prefiller = _make_scheduler("kv_producer", num_mamba_groups=3)
    decoder = _make_scheduler("kv_consumer", num_mamba_groups=3)
    prompt = _turn1_prompt(58)

    _, params = _run_prefill(prefiller, prompt)
    assert [len(g) for g in params["remote_block_ids"]] == [4, 2, 2, 2]

    _, output_tokens = _run_decode(decoder, prompt, params, num_output=3)
    assert _decode_pod_hit(decoder, prompt, output_tokens) == 48


def test_fine_grained_prefix_match_unit_boundary_transfer():
    """With `hash_block_size < block_size` and prefill checkpoints (as in
    GLM-5.3-Flash), P transfers the sub-block checkpoint and D hits it."""
    prefiller = _make_scheduler(
        "kv_producer",
        block_size=64,
        hash_block_size=16,
        num_prefill_checkpoint_blocks=1,
    )
    decoder = _make_scheduler(
        "kv_consumer",
        block_size=64,
        hash_block_size=16,
        num_prefill_checkpoint_blocks=1,
    )
    prompt = _turn1_prompt(175)

    _, params = _run_prefill(prefiller, prompt, hash_block_size=16)
    assert params["remote_ssm_boundary_tokens"] == 160
    assert len(params["remote_block_ids"][MAMBA_GROUP]) == 2

    local_ssm_block_ids, output_tokens = _run_decode(
        decoder, prompt, params, num_output=3, hash_block_size=16
    )
    assert len(local_ssm_block_ids) == 2
    assert _decode_pod_hit(decoder, prompt, output_tokens, hash_block_size=16) == 160


def test_heterogeneous_prefix_match_unit_degrades_safely():
    """When P sends a sub-block checkpoint boundary that D's coarser hash
    alignment cannot key, D ignores the boundary slot and P frees its pin."""
    prefiller = _make_scheduler(
        "kv_producer",
        block_size=64,
        hash_block_size=16,
        num_prefill_checkpoint_blocks=1,
    )
    decoder = _make_scheduler(
        "kv_consumer",
        block_size=64,
        hash_block_size=64,
    )
    pool = prefiller.kv_cache_manager.block_pool
    num_free = pool.get_num_free_blocks()
    prompt = _turn1_prompt(175)

    request, params = _run_prefill(prefiller, prompt, hash_block_size=16)
    assert params["remote_ssm_boundary_tokens"] == 160

    local_ssm_block_ids, output_tokens = _run_decode(
        decoder, prompt, params, num_output=2, hash_block_size=64
    )
    assert len(local_ssm_block_ids) == 1
    assert _decode_pod_hit(decoder, prompt, output_tokens, hash_block_size=64) == 0

    scheduler_output = prefiller.schedule()
    prefiller.update_from_output(
        scheduler_output,
        create_model_runner_output([], finished_sending={request.request_id}),
    )
    prefiller.schedule()
    assert pool.get_num_free_blocks() == num_free


def test_multi_connector_binds_and_transfers_boundary_state():
    """Wrapping NixlConnector inside MultiConnector still binds the KV cache
    manager and transfers the Mamba boundary state."""
    prefiller = _make_scheduler("kv_producer", use_multi_connector=True)
    decoder = _make_scheduler("kv_consumer")
    prompt = _turn1_prompt(58)

    _, params = _run_prefill(prefiller, prompt)
    assert params["remote_ssm_boundary_tokens"] == 48
    assert len(params["remote_block_ids"][MAMBA_GROUP]) == 2

    local_ssm_block_ids, output_tokens = _run_decode(
        decoder, prompt, params, num_output=3
    )
    assert len(local_ssm_block_ids) == 2
    assert _decode_pod_hit(decoder, prompt, output_tokens) == 48
