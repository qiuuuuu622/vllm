# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""After warmup, serving-shaped batches JIT-compile nothing: chunked prompts
beside decodes of every count, prefix hits that continue a session, full-budget
steps, and the sampling features a request can switch on."""

import os

import pytest

from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from vllm.platforms import current_platform
from vllm.sampling_params import StructuredOutputsParams

from ..models.utils import dummy_hf_overrides
from ..utils import create_new_process_for_each_test

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="Needs CUDA")

MAX_NUM_BATCHED_TOKENS = 512
MAX_NUM_SEQS = 8


def _run_serving_battery(llm: LLM) -> None:
    long_prompt = list(range(1, 3 * MAX_NUM_BATCHED_TOKENS + 7))
    params = SamplingParams(temperature=0.0, max_tokens=12)
    short = [TokensPrompt(prompt_token_ids=list(range(1, n))) for n in range(3, 11)]
    # A chunked prompt beside decodes, then its continuation as a prefix hit.
    llm.generate([TokensPrompt(prompt_token_ids=long_prompt), *short[:5]], params)
    llm.generate(
        [TokensPrompt(prompt_token_ids=long_prompt + [5, 6, 7]), *short[5:]], params
    )
    # Decodes of every count up to the request limit.
    for num_reqs in range(1, MAX_NUM_SEQS + 1):
        llm.generate(short[:num_reqs], SamplingParams(temperature=0.8, max_tokens=4))
    # Sampling features one request can switch on alone.
    feature_params = [
        SamplingParams(max_tokens=4, logit_bias={1: 1.0}),
        SamplingParams(max_tokens=4, allowed_token_ids=[1, 2, 3]),
        SamplingParams(max_tokens=4, min_tokens=2, stop_token_ids=[1]),
        SamplingParams(
            max_tokens=4,
            min_tokens=2,
            stop_token_ids=[1],
            structured_outputs=StructuredOutputsParams(regex="[0-9]+"),
        ),
    ]
    for sampling_params in feature_params:
        llm.generate(short[:3], sampling_params)


@create_new_process_for_each_test("spawn")
def _run(model: str) -> None:
    llm = LLM(
        model,
        max_model_len=4096,
        max_num_seqs=MAX_NUM_SEQS,
        max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
        enable_prefix_caching=True,
        gpu_memory_utilization=0.5,
        load_format="dummy",
        hf_overrides=dummy_hf_overrides,
        jit_monitor_mode="error",
    )
    try:
        _run_serving_battery(llm)
    except Exception as e:
        if "during inference" in str(e):
            pytest.fail(f"{model}: JIT compilation after warmup.\n{e}")
        raise


@pytest.mark.parametrize(
    "model", [os.environ.get("VLLM_JIT_SERVING_TEST_MODEL", "Qwen/Qwen3-0.6B")]
)
def test_serving_shapes_compile_nothing_after_warmup(
    model: str, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    _run(model)
