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


# The B300 Kimi-K3.1 deployment's decode graphs (llm-serving
# k8s/workloads/b300/kimi-k31-pro.yaml) and the pending llm-serving#137 grid.
B300_SIZES = (1, 2, 4, 5, 7, 8, 10, 12, 16, 24, 32, 48, 64, 80, 96, 128, 160)
B300_137_SIZES = (*range(1, 13), 14, 16, 20, 24, 32, 48, 64, 80, 96, 128, 160)
B300_LADDER = [[1, 12, 4], [13, 32, 3], [33, 160, 2]]


def _shapes(sizes, ladder, max_tokens, max_num_seqs=256, k=4):
    """`specialized_decode_config`'s (num_reqs, q) decode graphs."""
    from vllm.config.compilation import decode_cudagraph_capture_shapes
    from vllm.v1.spec_decode.dynamic.utils import get_dynamic_sd_cudagraph_query_lens

    query_lens = {1 + k: max_num_seqs}
    if ladder is not None:
        query_lens = get_dynamic_sd_cudagraph_query_lens(
            SimpleNamespace(num_speculative_tokens_per_batch_size=ladder),
            max_batch_size=max_num_seqs,
            max_k=k,
        )
    return decode_cudagraph_capture_shapes(sizes, query_lens, max_tokens)


def _verify_runtime(shapes, capture_sizes=(), q=5):
    """`SpecializedDecode`'s captured rows, queries and verify shapes."""
    if shapes:
        rows = sorted({n * s_q for n, s_q in shapes})
        queries = (1, *sorted({s_q for _, s_q in shapes if s_q > 1}))
        return rows, queries, {(n * s_q, s_q) for n, s_q in shapes if s_q > 1}
    return sorted({-(-s // q) * q for s in capture_sizes}), (1, q), None


# The derivations `runtime.verify_keys` replaces, as each call site wrote them.
def _providers_kda(batches, queries, verify_shapes, pitch, tp):
    policies = {}
    for q in queries:
        if q > 1:
            verify = [
                b // q
                for b in batches
                if b % q == 0 and (verify_shapes is None or (b, q) in verify_shapes)
            ]
            policies.update({(b, q): (pitch, int(tp == 8)) for b in verify})
    return policies


def _dep_kda(batches, queries, verify_shapes, pitch):
    policies = {}
    for q in queries:
        if q > 1:
            policies.update(
                {
                    (b // q, q): (pitch, 0)
                    for b in batches
                    if b % q == 0 and (verify_shapes is None or (b, q) in verify_shapes)
                }
            )
    return policies


def _hybrid_kda(batches, queries, verify_shapes, pitch, tp):
    return {
        (b // q, q): (pitch, int(tp == 8))
        for q in queries
        if q > 1
        for b in batches
        if b % q == 0 and (verify_shapes is None or (b, q) in verify_shapes)
    }


def _hybrid_wide(rounded, queries, verify_shapes, tp, tokens):
    verify_qs = tuple(q for q in queries if q > 1)
    return tuple(
        sorted(
            m
            for m in rounded
            if any(
                m % q == 0 and (verify_shapes is None or (m, q) in verify_shapes)
                for q in verify_qs
            )
            and -(-m // tp) <= tokens
        )
    )


@pytest.mark.parametrize(
    "rows, queries, verify_shapes",
    [
        _verify_runtime(_shapes(B300_SIZES, B300_LADDER, max_tokens=512)),
        _verify_runtime(_shapes(B300_137_SIZES, B300_LADDER, max_tokens=8192)),
        _verify_runtime(_shapes(B300_SIZES, None, max_tokens=512)),
        _verify_runtime((), capture_sizes=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512)),
    ],
    ids=["b300", "b300-137", "static-k4", "no-request-sizes"],
)
@pytest.mark.parametrize("tp", [1, 8, 16])
def test_verify_keys_match_each_call_site(rows, queries, verify_shapes, tp):
    """`runtime.verify_keys` gives the KDA verify policies of the TP, DEP and
    hybrid providers and the hybrid wide steps exactly (keys and order)."""
    pitch = 6288
    for batches in (rows, [b for b in rows if b <= 64], range(1, 513)):
        keys = runtime.verify_keys(batches, queries, verify_shapes)
        tp_policies = {key: (pitch, int(tp == 8)) for key in keys}
        dep_policies = {key: (pitch, 0) for key in keys}
        want = _providers_kda(batches, queries, verify_shapes, pitch, tp)
        assert list(tp_policies.items()) == list(want.items())
        want = _dep_kda(batches, queries, verify_shapes, pitch)
        assert list(dep_policies.items()) == list(want.items())
        want = _hybrid_kda(batches, queries, verify_shapes, pitch, tp)
        assert list(tp_policies.items()) == list(want.items())
    for tokens in (0, 16, 128, 1 << 20):
        wide = tuple(
            sorted(
                m
                for m in rows
                if runtime.verify_keys((m,), queries, verify_shapes)
                and -(-m // tp) <= tokens
            )
        )
        assert wide == _hybrid_wide(rows, queries, verify_shapes, tp, tokens)


def test_b300_verify_keys():
    """The B300 ladder captures q5 to 12 requests, q4 to 32 and q3 to 160: one
    verify key per captured (requests, q), so 160 x 3 = 480 rows at most."""
    rows, queries, verify_shapes = _verify_runtime(
        _shapes(B300_SIZES, B300_LADDER, max_tokens=512)
    )
    keys = runtime.verify_keys(rows, queries, verify_shapes)
    assert queries == (1, 3, 4, 5)
    assert sorted(keys) == sorted(
        [(n, 5) for n in B300_SIZES if n <= 12]
        + [(n, 4) for n in B300_SIZES if n <= 32]
        + [(n, 3) for n in B300_SIZES]
    )
    assert max(rows) == 480
