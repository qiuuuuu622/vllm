# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for multi-q specialized decode under dynamic speculative depth."""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.kimi_k3.nvidia.specialized_decode.runtime.decode import (
    SpecializedDecode,
    step_query_len,
)

pytestmark = pytest.mark.cpu_test


def test_step_query_len_infers_uniform_dynamic_q():
    kda_q5 = SimpleNamespace(num_spec_decodes=4, num_spec_decode_tokens=20)
    kda_q3 = SimpleNamespace(num_spec_decodes=16, num_spec_decode_tokens=48)
    kda_nonuniform = SimpleNamespace(num_spec_decodes=2, num_spec_decode_tokens=7)
    kda_plain = SimpleNamespace(num_spec_decodes=0, num_spec_decode_tokens=0)
    mla = SimpleNamespace(num_decodes=16, num_decode_tokens=48)

    queries = (1, 3, 5)
    assert step_query_len([mla, kda_q5], queries) == 5
    assert step_query_len([mla, kda_q3], queries) == 3
    assert step_query_len([mla, kda_plain], queries) == 1
    assert step_query_len([mla, kda_nonuniform], queries) == 0
    assert step_query_len([mla, kda_q3], (1, 5)) == 0


def test_plan_accepts_multiple_verify_query_lens(monkeypatch):
    from vllm.config import CUDAGraphMode
    from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import decode as dec_mod

    kda_layer = SimpleNamespace(self_attn=SimpleNamespace(prefix="kda.0"))
    dsa_layer = SimpleNamespace(self_attn=SimpleNamespace(layer_name="dsa.0"))

    runtime = object.__new__(SpecializedDecode)
    runtime.batches = (5, 10, 48, 60)
    runtime.wide = (96, 144, 192)
    runtime.queries = (1, 3, 5)
    runtime.verify_shapes = {
        (5, 5),
        (10, 5),
        (60, 5),
        (48, 3),
        (96, 3),
        (144, 3),
        (192, 3),
    }
    runtime.kv_prepared = True
    runtime.dep = False
    runtime.layers = (kda_layer, dsa_layer)

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(dec_mod, "is_forward_context_available", lambda: True)

    def make_ctx(num_reqs: int, q: int):
        kda_md = SimpleNamespace(
            num_prefills=0,
            num_decodes=0,
            num_spec_decodes=num_reqs,
            num_spec_decode_tokens=num_reqs * q,
            spec_state_indices_tensor=torch.zeros((num_reqs, q), dtype=torch.int32),
        )
        dsa_md = SimpleNamespace(
            num_prefills=0,
            num_decodes=num_reqs,
            num_decode_tokens=num_reqs * q,
        )
        return SimpleNamespace(
            cudagraph_runtime_mode=CUDAGraphMode.FULL,
            attn_metadata={"kda.0": kda_md, "dsa.0": dsa_md},
            slot_mapping={},
        )

    # Low concurrency K=4 (q=5, 12 reqs -> 60 rows, full specialized step).
    monkeypatch.setattr(dec_mod, "get_forward_context", lambda: make_ctx(12, 5))
    step_q5 = runtime.plan(torch.zeros(60, dtype=torch.int64), None)
    assert step_q5 is not None and step_q5.q == 5 and not step_q5.wide

    # Mid concurrency K=2 (q=3, 16 reqs -> 48 rows, full specialized step).
    monkeypatch.setattr(dec_mod, "get_forward_context", lambda: make_ctx(16, 3))
    step_q3_small = runtime.plan(torch.zeros(48, dtype=torch.int64), None)
    assert step_q3_small is not None and step_q3_small.q == 3 and not step_q3_small.wide

    # High concurrency K=2 (q=3, 48 reqs -> 144 rows, wide specialized DSA step).
    monkeypatch.setattr(dec_mod, "get_forward_context", lambda: make_ctx(48, 3))
    step_q3_wide = runtime.plan(torch.zeros(144, dtype=torch.int64), None)
    assert step_q3_wide is not None and step_q3_wide.q == 3 and step_q3_wide.wide

    # Unprepared (b, q) pair (e.g., 20 reqs x q=3 = 60, only prepared for q=5) -> None.
    monkeypatch.setattr(dec_mod, "get_forward_context", lambda: make_ctx(20, 3))
    assert runtime.plan(torch.zeros(60, dtype=torch.int64), None) is None
