# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NIXL P/D for Mamba hybrids with prefix caching and speculative decoding: a
finished request the decoder has not pulled yet holds only the SSM state blocks
it sends. Drives a real prefill scheduler."""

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
from vllm.v1.request import Request

from .utils import (
    EOS_TOKEN_ID,
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
    make_kv_cache_group,
)

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 16
MAMBA_GROUP = 1


@pytest.fixture(autouse=True)
def _cpu_device_type():
    with patch.object(current_platform, "device_type", "cpu"):
        yield


def _make_prefiller(num_speculative_blocks: int, num_prefill_checkpoint_blocks: int):
    vllm_config = create_vllm_config(
        block_size=BLOCK_SIZE,
        max_num_batched_tokens=256,
        kv_connector="NixlConnector",
        kv_role="kv_producer",
    )
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = False
    vllm_config.scheduler_config.async_scheduling = False
    kv_cache_config = KVCacheConfig(
        num_blocks=200,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                ["layer0", "layer2"],
                AttentionSpec(
                    block_size=BLOCK_SIZE,
                    num_kv_heads=4,
                    head_size=16,
                    dtype=torch.float16,
                ),
            ),
            make_kv_cache_group(
                ["mamba0", "mamba1"],
                MambaSpec(
                    block_size=BLOCK_SIZE,
                    shapes=((16,), (16,)),
                    dtypes=(torch.float16,),
                ),
                MambaManager,
                MambaManager.config(
                    enable_prefix_caching=True,
                    num_speculative_blocks=num_speculative_blocks,
                    num_prefill_checkpoint_blocks=num_prefill_checkpoint_blocks,
                    prefill_checkpoint_alignment=BLOCK_SIZE,
                ),
            ),
        ],
    )
    kv_cache_config.hash_block_size = BLOCK_SIZE
    return create_scheduler(
        vllm_config, kv_cache_config=kv_cache_config, hash_block_size=BLOCK_SIZE
    )


def _run_prefill(prefiller, num_tokens: int) -> tuple[Request, dict]:
    """Prefill a P/D request until it finishes; return the request and the
    kv_transfer_params handed to the decoder."""
    # Ensures the NONE hash is initialized, as create_request does.
    create_request(num_tokens=1, block_size=BLOCK_SIZE)
    sampling_params = SamplingParams(max_tokens=1)
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    request = Request(
        request_id="p-1",
        prompt_token_ids=[7 + i for i in range(num_tokens)],
        sampling_params=sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256),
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


@pytest.mark.parametrize("num_prefill_checkpoint_blocks", [0, 1])
def test_prefiller_holds_only_the_sent_ssm_blocks(num_prefill_checkpoint_blocks):
    """A finished P/D request returns its speculative SSM scratch slots at once
    and holds the state D reads until it is sent."""
    prefiller = _make_prefiller(
        num_speculative_blocks=2,
        num_prefill_checkpoint_blocks=num_prefill_checkpoint_blocks,
    )
    pool = prefiller.kv_cache_manager.block_pool
    num_free = pool.get_num_free_blocks()
    request, params = _run_prefill(prefiller, num_tokens=58)
    mamba = prefiller.kv_cache_manager.coordinator.single_type_managers[MAMBA_GROUP]
    held = {
        b.block_id for b in mamba.req_to_blocks[request.request_id] if not b.is_null
    }
    sent = params["remote_block_ids"][MAMBA_GROUP]
    assert len(sent) == 1
    assert held == set(sent)
    assert pool.blocks[sent[0]].ref_cnt > 0

    scheduler_output = prefiller.schedule()
    prefiller.update_from_output(
        scheduler_output,
        create_model_runner_output([], finished_sending={request.request_id}),
    )
    prefiller.schedule()
    assert pool.get_num_free_blocks() == num_free
