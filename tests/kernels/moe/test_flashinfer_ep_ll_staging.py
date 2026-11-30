# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import inspect
import sys
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest import mock

import pytest
import torch

from vllm.model_executor.layers.fused_moe.config import FUSED_MOE_UNQUANTIZED_CONFIG
from vllm.model_executor.layers.fused_moe.prepare_finalize import (
    flashinfer_ep_ll as ep_ll,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_ep_ll import (
    FlashInferEPLLPrepareAndFinalize,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_ep_ll_kernels import (  # noqa: E501
    _DEFAULT_BLOCK_SIZE,
    _DEFAULT_NUM_WARPS,
    _STAGE_EP_LL_ROUTING_KERNEL,
    StageEpLlRoutingKernel,
    stage_ep_ll_routing,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
)
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, triton


@dataclass
class _HandleParams:
    topk_ids: torch.Tensor


@dataclass
class _DispatchInputParams:
    x: list[torch.Tensor]


@dataclass
class _CombineInputParams:
    x: list[torch.Tensor]
    out: torch.Tensor
    out_is_stable: bool = False


@dataclass
class _HandleAlgoKnobUserStream:
    stream: int


@dataclass
class _HandleAlgoKnobTopKWeights:
    weights: torch.Tensor


class _FakeHandle:
    def __init__(self, topk_ids: torch.Tensor, weights: torch.Tensor):
        self.bound_ids, self.bound_weights = topk_ids, weights
        self.dispatched: list[torch.Tensor] = []

    def update(self, params: _HandleParams) -> None:
        assert params.topk_ids is self.bound_ids

    def dispatch(self, params: _DispatchInputParams) -> SimpleNamespace:
        x = params.x[0]
        self.dispatched.append(x.clone())
        return SimpleNamespace(
            expert_tensors=torch.zeros(2, 32, x.shape[1]),
            expert_counts=torch.zeros(2, dtype=torch.int32),
        )

    def combine(self, params: _CombineInputParams) -> None:
        valid = (self.bound_ids >= 0).to(self.bound_weights.dtype)
        scale = (self.bound_weights * valid).sum(-1, keepdim=True)
        params.out.copy_((self.dispatched[-1].float() * scale).to(params.out.dtype))

    def complete(self) -> None:
        pass


class _FakeFleet:
    def __init__(self) -> None:
        self.handles: list[_FakeHandle] = []

    def create_handle(
        self, params: _HandleParams, algo_knobs: list[Any]
    ) -> _FakeHandle:
        weights = next(
            k.weights for k in algo_knobs if isinstance(k, _HandleAlgoKnobTopKWeights)
        )
        handle = _FakeHandle(params.topk_ids, weights)
        self.handles.append(handle)
        return handle


@pytest.fixture
def fake_moe_ep(monkeypatch):
    module = ModuleType("flashinfer.moe_ep")
    for name, cls in (
        ("HandleParams", _HandleParams),
        ("DispatchInputParams", _DispatchInputParams),
        ("CombineInputParams", _CombineInputParams),
        ("HandleAlgoKnobUserStream", _HandleAlgoKnobUserStream),
        ("HandleAlgoKnobTopKWeights", _HandleAlgoKnobTopKWeights),
    ):
        setattr(module, name, cls)
    monkeypatch.setitem(sys.modules, "flashinfer.moe_ep", module)
    stream = SimpleNamespace(cuda_stream=0)
    with (
        mock.patch("torch.cuda.is_current_stream_capturing", return_value=False),
        mock.patch("torch.cuda.current_stream", return_value=stream),
    ):
        yield


def _assert_staged(
    src_ids: torch.Tensor,
    src_weights: torch.Tensor,
    dst_ids: torch.Tensor,
    dst_weights: torch.Tensor,
) -> None:
    n = src_ids.shape[0]
    assert dst_ids.dtype == torch.int64 and dst_weights.dtype == torch.float32
    if n > 0:
        assert torch.equal(dst_ids[:n], src_ids.to(torch.int64))
        assert torch.allclose(dst_weights[:n], src_weights.to(torch.float32))
    if n < dst_ids.shape[0]:
        assert bool((dst_ids[n:] == -1).all()) and bool((dst_weights[n:] == 0.0).all())


@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(
    "weights_dtype", [torch.float32, torch.bfloat16, torch.float16]
)
@pytest.mark.parametrize(
    ("num_tokens", "dst_tokens", "top_k"),
    [(1, 1, 8), (5, 5, 6), (3, 8, 8), (0, 8, 8), (0, 0, 8), (4, 4, 1)],
)
def test_stage_ep_ll_routing_exact_padded_and_empty(
    ids_dtype: torch.dtype,
    weights_dtype: torch.dtype,
    num_tokens: int,
    dst_tokens: int,
    top_k: int,
) -> None:
    g = torch.Generator().manual_seed(42)
    src_ids = torch.randint(0, 64, (num_tokens, top_k), generator=g, dtype=ids_dtype)
    src_weights = torch.rand((num_tokens, top_k), generator=g).to(weights_dtype)
    dst_ids = torch.full((dst_tokens, top_k), 99, dtype=torch.int64)
    dst_weights = torch.full((dst_tokens, top_k), 7.5, dtype=torch.float32)

    stage_ep_ll_routing(src_ids, src_weights, dst_ids, dst_weights, launch_pdl=False)
    _assert_staged(src_ids, src_weights, dst_ids, dst_weights)


def test_stage_ep_ll_routing_non_contiguous_inputs() -> None:
    g = torch.Generator().manual_seed(7)
    full_ids = torch.randint(0, 128, (12, 16), generator=g, dtype=torch.int32)
    full_weights = torch.rand((12, 16), generator=g, dtype=torch.bfloat16)

    for src_ids, src_weights in (
        (full_ids[1:9:2, ::2], full_weights[1:9:2, ::2]),
        (full_ids[:8, :4].t(), full_weights[:8, :4].t()),
    ):
        assert not src_ids.is_contiguous() and not src_weights.is_contiguous()
        dst_ids = torch.full((7, src_ids.shape[1]), 123, dtype=torch.int64)
        dst_weights = torch.full((7, src_weights.shape[1]), 3.0, dtype=torch.float32)
        stage_ep_ll_routing(src_ids, src_weights, dst_ids, dst_weights)
        _assert_staged(src_ids, src_weights, dst_ids, dst_weights)


def test_prepare_exact_padded_and_apply_router_weight_on_input(
    fake_moe_ep, monkeypatch
) -> None:
    calls = 0
    orig_stage = ep_ll.stage_ep_ll_routing

    def _counting_stage(*args: Any, **kwargs: Any) -> None:
        nonlocal calls
        calls += 1
        orig_stage(*args, **kwargs)

    monkeypatch.setattr(ep_ll, "stage_ep_ll_routing", _counting_stage)

    def _run_case(
        max_exact: int,
        top_k: int,
        apply_weight_on_input: bool,
        batch_sizes: tuple[int, ...],
    ) -> _FakeFleet:
        monkeypatch.setattr(ep_ll, "MAX_EXACT_HANDLES", max_exact)
        fleet = _FakeFleet()
        pf = FlashInferEPLLPrepareAndFinalize(
            fleet, 8, 4, top_k, 16, torch.device("cpu")
        )
        for seed, num_tokens in enumerate(batch_sizes):
            g = torch.Generator().manual_seed(seed + 1)
            a1 = torch.randn(num_tokens, 16, generator=g).to(torch.bfloat16)
            ids = torch.randint(
                0, 16, (num_tokens, top_k), generator=g, dtype=torch.int32
            )
            weights = torch.rand(num_tokens, top_k, generator=g) + 0.25
            before = calls
            expert_x, *_ = pf.prepare(
                a1,
                weights,
                ids,
                16,
                None,
                apply_weight_on_input,
                FUSED_MOE_UNQUANTIZED_CONFIG,
            )
            assert calls == before + 1
            handle = fleet.handles[-1]
            expected_w = torch.ones_like(weights) if apply_weight_on_input else weights
            _assert_staged(ids, expected_w, handle.bound_ids, handle.bound_weights)
            out = torch.empty_like(a1)
            pf.finalize(
                out,
                expert_x,
                weights,
                ids,
                apply_weight_on_input,
                TopKWeightAndReduceDelegate(),
            )
            ref = (
                a1 * weights.to(a1.dtype)
                if apply_weight_on_input
                else (a1.float() * weights.sum(-1, keepdim=True)).to(torch.bfloat16)
            )
            assert torch.equal(out, ref)
        return fleet

    assert len(_run_case(64, 4, False, (5,)).handles) == 2  # exact handle
    assert len(_run_case(1, 4, False, (6, 2)).handles) == 1  # padded + tail zeroing
    assert len(_run_case(64, 1, True, (3,)).handles) == 2  # topk=1 exact
    assert len(_run_case(1, 1, True, (5, 2)).handles) == 1  # topk=1 padded


def test_warmup_keys_registration_and_compile_key_match(monkeypatch) -> None:
    owner = StageEpLlRoutingKernel()
    pdl = current_platform.is_arch_support_pdl()

    cfg_getter = SimpleNamespace(
        model_config=SimpleNamespace(get_num_experts_per_tok=lambda: 8)
    )
    cfg_hf = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(num_experts_per_tok=6)
        )
    )
    cfg_attr = SimpleNamespace(model_config=SimpleNamespace(experts_per_token=4))

    assert owner.get_warmup_keys(cfg_getter) == [
        owner.CompileKey(torch.int32, torch.float32, 8, _DEFAULT_BLOCK_SIZE, pdl),
        owner.CompileKey(torch.int64, torch.float32, 8, _DEFAULT_BLOCK_SIZE, pdl),
    ]
    assert [k.top_k for k in owner.get_warmup_keys(cfg_hf)] == [6, 6]
    assert [k.top_k for k in owner.get_warmup_keys(cfg_attr)] == [4, 4]
    assert [k.top_k for k in owner.get_warmup_keys(top_k=2)] == [2, 2]
    assert owner.get_warmup_keys(SimpleNamespace(model_config=SimpleNamespace())) == []

    class _SpyKernel:
        arg_names = tuple(
            getattr(StageEpLlRoutingKernel.kernel, "arg_names", None)
            or inspect.signature(StageEpLlRoutingKernel.kernel).parameters
        )

        def __init__(self) -> None:
            self.warmup_calls: list[dict[str, Any]] = []
            self.runtime_calls: list[tuple[Any, dict[str, Any]]] = []

        def warmup(self, **kwargs: Any) -> None:
            self.warmup_calls.append(kwargs)

        def __getitem__(self, grid: Any) -> Any:
            return lambda **kwargs: self.runtime_calls.append((grid, kwargs))

    spy = _SpyKernel()
    owner.kernel = spy
    key = owner.dispatch(
        ids_dtype=torch.int32,
        weights_dtype=torch.float32,
        top_k=8,
        block_size=_DEFAULT_BLOCK_SIZE,
        launch_pdl=True,
    )
    owner.compile(key)
    owner(
        torch.zeros((3, 8), dtype=torch.int32),
        torch.zeros((3, 8), dtype=torch.float32),
        torch.zeros((16, 8), dtype=torch.int64),
        torch.zeros((16, 8), dtype=torch.float32),
        num_tokens=3,
        dst_tokens=16,
        top_k=8,
        block_size=_DEFAULT_BLOCK_SIZE,
        launch_pdl=True,
    )
    w_call = dict(spy.warmup_calls[0])
    w_call.pop("grid")
    r_grid, r_call = spy.runtime_calls[0]
    assert r_grid == (1,) and w_call.keys() == r_call.keys()
    for field in ("TOP_K", "BLOCK_SIZE", "launch_pdl", "num_warps"):
        assert w_call[field] == r_call[field]
    assert w_call["num_warps"] == _DEFAULT_NUM_WARPS

    registry = JitWarmupRegistry(cfg_getter)
    monkeypatch.setattr(current_platform, "is_cuda", lambda: False)
    with registry.activate():
        FlashInferEPLLPrepareAndFinalize(_FakeFleet(), 8, 4, 8, 16, torch.device("cpu"))
    assert len(registry) == 0

    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    with registry.activate():
        fleet = _FakeFleet()
        FlashInferEPLLPrepareAndFinalize(fleet, 8, 4, 8, 16, torch.device("cpu"))
        FlashInferEPLLPrepareAndFinalize(fleet, 8, 4, 8, 16, torch.device("cpu"))
    assert len(registry) == 1
    assert registry._registrations[_STAGE_EP_LL_ROUTING_KERNEL] == [((), {"top_k": 8})]


@pytest.mark.skipif(not HAS_TRITON, reason="Requires Triton")
def test_triton_sm120_binder_and_ptx_compilation() -> None:
    import triton.compiler as tc
    from triton.backends.compiler import GPUTarget
    from triton.backends.nvidia.compiler import CUDABackend
    from triton.runtime.jit import create_function_from_signature

    jit_fn = StageEpLlRoutingKernel.kernel
    target = GPUTarget("cuda", 120, 32)
    binder = create_function_from_signature(
        jit_fn.signature, jit_fn.params, CUDABackend(target)
    )
    owner = StageEpLlRoutingKernel()
    key = owner.dispatch(
        ids_dtype=torch.int32, weights_dtype=torch.float32, top_k=8, launch_pdl=True
    )
    w = owner.warmup_inputs(key)
    base = dict(
        TOP_K=8,
        BLOCK_SIZE=_DEFAULT_BLOCK_SIZE,
        launch_pdl=True,
        num_warps=_DEFAULT_NUM_WARPS,
    )
    _, warmup_spec, warmup_opts = binder(
        src_ids=w["src_ids"],
        src_weights=w["src_weights"],
        dst_ids=w["dst_ids"],
        dst_weights=w["dst_weights"],
        num_tokens=1,
        dst_tokens=1,
        src_ids_stride0=8,
        src_ids_stride1=1,
        src_weights_stride0=8,
        src_weights_stride1=1,
        **base,
    )
    for nt, dt, s0, s1, aligned in (
        (0, 64, 8, 1, True),
        (1, 1, 8, 1, True),
        (16, 16, 8, 1, True),
        (37, 64, 16, 1, False),
        (5, 16, 1, 5, False),
    ):
        _, r_spec, r_opts = binder(
            src_ids=TritonWarmupTensor(
                torch.int32, aligned=aligned, shape=(max(nt, 1), 8), strides=(s0, s1)
            ),
            src_weights=TritonWarmupTensor(
                torch.float32, aligned=aligned, shape=(max(nt, 1), 8), strides=(s0, s1)
            ),
            dst_ids=TritonWarmupTensor(torch.int64, aligned=True, shape=(dt, 8)),
            dst_weights=TritonWarmupTensor(torch.float32, aligned=True, shape=(dt, 8)),
            num_tokens=nt,
            dst_tokens=dt,
            src_ids_stride0=s0,
            src_ids_stride1=s1,
            src_weights_stride0=s0,
            src_weights_stride1=s1,
            **base,
        )
        assert (r_spec, r_opts) == (warmup_spec, warmup_opts)

    sig = {
        "src_ids": "*i32",
        "src_weights": "*fp32",
        "dst_ids": "*i64",
        "dst_weights": "*fp32",
        **{
            n: "i32"
            for n in (
                "num_tokens",
                "dst_tokens",
                "src_ids_stride0",
                "src_ids_stride1",
                "src_weights_stride0",
                "src_weights_stride1",
            )
        },
        "TOP_K": "constexpr",
        "BLOCK_SIZE": "constexpr",
        "launch_pdl": "constexpr",
    }
    for pdl in (True, False):
        src = tc.ASTSource(
            fn=jit_fn,
            signature=sig,
            constexprs={
                "TOP_K": 8,
                "BLOCK_SIZE": _DEFAULT_BLOCK_SIZE,
                "launch_pdl": pdl,
            },
            attrs={(2,): [["tt.divisibility", 16]], (3,): [["tt.divisibility", 16]]},
        )
        compiled = triton.compile(
            src,
            target=target,
            options={"num_warps": _DEFAULT_NUM_WARPS, "launch_pdl": pdl},
        )
        ptx = compiled.asm["ptx"]
        assert compiled.metadata.shared == 0 and "bar.sync" not in ptx
        assert ("griddepcontrol.wait" in ptx) is pdl
        assert ("griddepcontrol.launch_dependents" in ptx) is pdl


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(
    "weights_dtype", [torch.float32, torch.bfloat16, torch.float16]
)
@pytest.mark.parametrize(
    ("num_tokens", "dst_tokens", "top_k"),
    [(1, 1, 8), (64, 64, 8), (100, 100, 8), (7, 64, 8), (0, 16, 8), (0, 0, 8)],
)
def test_stage_ep_ll_routing_cuda(
    ids_dtype: torch.dtype,
    weights_dtype: torch.dtype,
    num_tokens: int,
    dst_tokens: int,
    top_k: int,
) -> None:
    device = torch.device("cuda")
    src_ids = torch.randint(0, 128, (num_tokens, top_k), dtype=ids_dtype, device=device)
    src_weights = torch.rand((num_tokens, top_k), device=device).to(weights_dtype)
    dst_ids = torch.full((dst_tokens, top_k), 99, dtype=torch.int64, device=device)
    dst_weights = torch.full(
        (dst_tokens, top_k), 7.5, dtype=torch.float32, device=device
    )

    stage_ep_ll_routing(src_ids, src_weights, dst_ids, dst_weights)
    _assert_staged(src_ids, src_weights, dst_ids, dst_weights)
