# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests of the Kimi K3 specialized decode deployment checks."""

from types import SimpleNamespace

import pytest
import torch

from vllm.config import CUDAGraphMode
from vllm.models.kimi_k3.nvidia.specialized_decode import runtime
from vllm.v1.attention.backends.mla import flashinfer_mla_sparse as fims

pytestmark = pytest.mark.cpu_test


def _b300_config(**parallel) -> SimpleNamespace:
    """The B300 Kimi-K3.1 deployment: TP8 x DCP8, DSA layers on a per-tensor fp8
    cache, FULL decode graphs."""
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8,
            pipeline_parallel_size=1,
            enable_expert_parallel=False,
            decode_context_parallel_size=8,
            use_ubatching=False,
            **parallel,
        ),
        speculative_config=None,
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            enable_sleep_mode=False,
            hf_text_config=SimpleNamespace(
                hidden_act="situ",
                activation_situ_beta=4.0,
                activation_situ_linear_beta=25.0,
                num_experts=896,
                num_experts_per_token=16,
                num_expert_group=1,
                topk_group=1,
                moe_router_activation_func="sigmoid",
                dsa_config=SimpleNamespace(
                    index_rope_dim=0, index_k_norm_type="layernorm"
                ),
                kv_lora_rank=512,
                qk_rope_head_dim=64,
            ),
        ),
        compilation_config=SimpleNamespace(
            mode=0, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY
        ),
        cache_config=SimpleNamespace(
            cache_dtype="fp8", mamba_cache_dtype="auto", mamba_ssm_cache_dtype="float32"
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
        kernel_config=SimpleNamespace(
            moe_backend="auto", flashinfer_sparse_mla_kernel="auto"
        ),
        lora_config=None,
    )


@pytest.mark.parametrize("schedule", ["all-reduce-overlap", "dispatch-combine-overlap"])
def test_unsupported_rejects_every_dbo_schedule(monkeypatch, schedule):
    """DBO (prefill-only all-reduce-overlap included) keeps the stock decode."""
    monkeypatch.setattr(
        "vllm.platforms.current_platform.is_device_capability_family",
        lambda family: family == 100,
    )
    monkeypatch.setattr(fims, "has_flashinfer_prims_ts_sparse_mla", lambda: True)
    monkeypatch.setattr(fims, "prims_ts_sparse_mla_format_error", lambda _fmt: None)

    assert runtime.unsupported(_b300_config()) is None
    config = _b300_config(dbo_schedule=schedule, dbo_decode_token_threshold=1 << 20)
    config.parallel_config.use_ubatching = True
    assert runtime.unsupported(config) == "DBO"
