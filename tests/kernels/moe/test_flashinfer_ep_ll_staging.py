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
import torch.nn.functional as F

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.distributed.eplb.eplb_state import EplbLayerState, compute_logical_maps
from vllm.model_executor.layers.fused_moe.config import (
    FUSED_MOE_UNQUANTIZED_CONFIG,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize import (
    flashinfer_ep_ll as ep_ll,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize import (
    flashinfer_ep_ll_kernels as ep_ll_kernels,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_ep_ll import (
    FlashInferEPLLPrepareAndFinalize,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_ep_ll_kernels import (  # noqa: E501
    _DEFAULT_BLOCK_SIZE,
    _DEFAULT_NUM_WARPS,
    _EPLB_BLOCK_SIZE,
    _KNUTH_MULTIPLIER,
    _STAGE_EP_LL_ROUTING_KERNEL,
    StageEpLlRoutingKernel,
    stage_ep_ll_routing,
)
from vllm.model_executor.layers.fused_moe.router.base_router import (
    BaseRouter,
    eplb_map_to_physical_and_record,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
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
    cfg_eplb = SimpleNamespace(
        model_config=SimpleNamespace(get_num_experts_per_tok=lambda: 8),
        parallel_config=SimpleNamespace(enable_eplb=True),
    )
    cfg_hf = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(num_experts_per_tok=6)
        )
    )
    cfg_attr = SimpleNamespace(model_config=SimpleNamespace(experts_per_token=4))

    assert owner.get_warmup_keys(cfg_getter) == [
        owner.CompileKey(
            torch.int32, torch.float32, 8, _DEFAULT_BLOCK_SIZE, pdl, False
        ),
        owner.CompileKey(
            torch.int64, torch.float32, 8, _DEFAULT_BLOCK_SIZE, pdl, False
        ),
    ]
    assert owner.get_warmup_keys(cfg_eplb) == [
        owner.CompileKey(
            torch.int32, torch.float32, 8, _DEFAULT_BLOCK_SIZE, pdl, False
        ),
        owner.CompileKey(
            torch.int64, torch.float32, 8, _DEFAULT_BLOCK_SIZE, pdl, False
        ),
        owner.CompileKey(torch.int32, torch.float32, 8, _EPLB_BLOCK_SIZE, pdl, True),
        owner.CompileKey(torch.int64, torch.float32, 8, _EPLB_BLOCK_SIZE, pdl, True),
    ]
    assert [k.top_k for k in owner.get_warmup_keys(cfg_hf)] == [6, 6]
    assert [k.top_k for k in owner.get_warmup_keys(cfg_attr)] == [4, 4]
    assert [k.top_k for k in owner.get_warmup_keys(top_k=2)] == [2, 2]
    assert [
        (k.enable_eplb, k.block_size)
        for k in owner.get_warmup_keys(top_k=2, enable_eplb=True)
    ] == [
        (False, _DEFAULT_BLOCK_SIZE),
        (False, _DEFAULT_BLOCK_SIZE),
        (True, _EPLB_BLOCK_SIZE),
        (True, _EPLB_BLOCK_SIZE),
    ]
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
    for idx, (enable_eplb, block_size) in enumerate(
        ((False, _DEFAULT_BLOCK_SIZE), (True, _EPLB_BLOCK_SIZE))
    ):
        key = owner.dispatch(
            ids_dtype=torch.int32,
            weights_dtype=torch.float32,
            top_k=8,
            block_size=block_size,
            launch_pdl=True,
            enable_eplb=enable_eplb,
        )
        owner.compile(key)
        eplb_args = (
            (
                torch.zeros((8, 2), dtype=torch.int64),
                torch.ones((8,), dtype=torch.int64),
                torch.zeros((10,), dtype=torch.int32),
                torch.tensor(True),
                torch.tensor(3, dtype=torch.int32),
            )
            if enable_eplb
            else (None, None, None, None, None)
        )
        owner(
            torch.zeros((3, 8), dtype=torch.int32),
            torch.zeros((3, 8), dtype=torch.float32),
            torch.zeros((16, 8), dtype=torch.int64),
            torch.zeros((16, 8), dtype=torch.float32),
            *eplb_args,
            num_tokens=3,
            dst_tokens=16,
            num_logical=8 if enable_eplb else 0,
            map_stride=2 if enable_eplb else 0,
            num_physical=10 if enable_eplb else 0,
            top_k=8,
            block_size=block_size,
            launch_pdl=True,
        )
        w_call = dict(spy.warmup_calls[idx])
        w_call.pop("grid")
        r_grid, r_call = spy.runtime_calls[idx]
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
        FlashInferEPLLPrepareAndFinalize(
            fleet, 8, 4, 8, 16, torch.device("cpu"), enable_eplb=True
        )
    assert len(registry) == 2
    assert registry._registrations[_STAGE_EP_LL_ROUTING_KERNEL] == [
        ((), {"top_k": 8, "enable_eplb": False}),
        ((), {"top_k": 8, "enable_eplb": True}),
    ]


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
    for enable_eplb, block_size in (
        (False, _DEFAULT_BLOCK_SIZE),
        (True, _EPLB_BLOCK_SIZE),
    ):
        key = owner.dispatch(
            ids_dtype=torch.int32,
            weights_dtype=torch.float32,
            top_k=8,
            block_size=block_size,
            launch_pdl=True,
            enable_eplb=enable_eplb,
        )
        w = owner.warmup_inputs(key)
        base = dict(
            TOP_K=8,
            BLOCK_SIZE=block_size,
            launch_pdl=True,
            num_warps=_DEFAULT_NUM_WARPS,
        )
        _, warmup_spec, warmup_opts = binder(
            src_ids=w["src_ids"],
            src_weights=w["src_weights"],
            dst_ids=w["dst_ids"],
            dst_weights=w["dst_weights"],
            logical_to_physical=w.get("logical_to_physical"),
            replica_count=w.get("replica_count"),
            expert_load=w.get("expert_load"),
            record_enabled=w.get("record_enabled"),
            num_unpadded_tokens=w.get("num_unpadded_tokens"),
            num_tokens=1,
            dst_tokens=1,
            src_ids_stride0=8,
            src_ids_stride1=1,
            src_weights_stride0=8,
            src_weights_stride1=1,
            num_logical=w.get("num_logical", 0),
            map_stride=w.get("map_stride", 0),
            num_physical=w.get("num_physical", 0),
            **base,
        )
        # Exercise R=0 (map_stride=1), R=15 (div16), R=16 (non-div16), elastic
        # (1024), exact/padded/empty batch sizes, and unaligned sliced views.
        for nt, dt, s0, s1, nl, ms, np_, aligned in (
            (0, 64, 8, 1, 256, 1, 256, True),
            (1, 1, 8, 1, 256, 1, 256, False),
            (32, 32, 8, 1, 256, 16, 272, True),
            (44, 64, 16, 1, 256, 17, 272, False),
            (5, 16, 1, 5, 128, 1024, 144, False),
        ):
            eplb_rt = (
                dict(
                    logical_to_physical=TritonWarmupTensor(
                        torch.int64, aligned=aligned, shape=(nl, ms)
                    ),
                    replica_count=TritonWarmupTensor(
                        torch.int64, aligned=aligned, shape=(nl,)
                    ),
                    expert_load=TritonWarmupTensor(
                        torch.int32, aligned=aligned, shape=(np_,)
                    ),
                    record_enabled=TritonWarmupTensor(
                        torch.bool, aligned=aligned, shape=()
                    ),
                    num_unpadded_tokens=TritonWarmupTensor(
                        torch.int32, aligned=aligned, shape=()
                    ),
                    num_logical=nl,
                    map_stride=ms,
                    num_physical=np_,
                )
                if enable_eplb
                else dict(
                    logical_to_physical=None,
                    replica_count=None,
                    expert_load=None,
                    record_enabled=None,
                    num_unpadded_tokens=None,
                    num_logical=0,
                    map_stride=0,
                    num_physical=0,
                )
            )
            _, r_spec, r_opts = binder(
                src_ids=TritonWarmupTensor(
                    torch.int32,
                    aligned=aligned,
                    shape=(max(nt, 1), 8),
                    strides=(s0, s1),
                ),
                src_weights=TritonWarmupTensor(
                    torch.float32,
                    aligned=aligned,
                    shape=(max(nt, 1), 8),
                    strides=(s0, s1),
                ),
                dst_ids=TritonWarmupTensor(torch.int64, aligned=True, shape=(dt, 8)),
                dst_weights=TritonWarmupTensor(
                    torch.float32, aligned=True, shape=(dt, 8)
                ),
                num_tokens=nt,
                dst_tokens=dt,
                src_ids_stride0=s0,
                src_ids_stride1=s1,
                src_weights_stride0=s0,
                src_weights_stride1=s1,
                **eplb_rt,
                **base,
            )
            assert (r_spec, r_opts) == (warmup_spec, warmup_opts)

        sig = {
            "src_ids": "*i32",
            "src_weights": "*fp32",
            "dst_ids": "*i64",
            "dst_weights": "*fp32",
            "logical_to_physical": "*i64" if enable_eplb else "constexpr",
            "replica_count": "*i64" if enable_eplb else "constexpr",
            "expert_load": "*i32" if enable_eplb else "constexpr",
            "record_enabled": "*u1" if enable_eplb else "constexpr",
            "num_unpadded_tokens": "*i32" if enable_eplb else "constexpr",
            **{
                n: "i32"
                for n in (
                    "num_tokens",
                    "dst_tokens",
                    "src_ids_stride0",
                    "src_ids_stride1",
                    "src_weights_stride0",
                    "src_weights_stride1",
                    "num_logical",
                    "map_stride",
                    "num_physical",
                )
            },
            "TOP_K": "constexpr",
            "BLOCK_SIZE": "constexpr",
            "launch_pdl": "constexpr",
        }
        for pdl in (True, False):
            constexprs: dict[str, Any] = {
                "TOP_K": 8,
                "BLOCK_SIZE": block_size,
                "launch_pdl": pdl,
            }
            if not enable_eplb:
                constexprs.update(
                    logical_to_physical=None,
                    replica_count=None,
                    expert_load=None,
                    record_enabled=None,
                    num_unpadded_tokens=None,
                )
            src = tc.ASTSource(
                fn=jit_fn,
                signature=sig,
                constexprs=constexprs,
                attrs={
                    (2,): [["tt.divisibility", 16]],
                    (3,): [["tt.divisibility", 16]],
                },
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
            assert ("atom.global" in ptx or "red.global" in ptx) is enable_eplb


def _make_eplb_state(
    num_logical: int,
    num_redundant: int,
    *,
    num_unpadded: int | tuple[int, ...],
    should_record: bool,
    device: torch.device,
    extra_map_slots: int = 0,
    seed: int = 123,
) -> EplbLayerState:
    g = torch.Generator().manual_seed(seed)
    base = torch.randperm(num_logical, generator=g, dtype=torch.int64)
    if num_redundant > 0:
        extra = torch.randint(0, num_logical, (num_redundant,), generator=g)
        phys_to_log = torch.cat([base, extra])
        phys_to_log = phys_to_log[torch.randperm(phys_to_log.numel(), generator=g)]
    else:
        phys_to_log = base
    num_physical = phys_to_log.numel()
    l2p, replicas = compute_logical_maps(phys_to_log, num_logical)
    if extra_map_slots > 0:
        l2p = F.pad(l2p, (0, extra_map_slots), value=-1)
    unpadded_vals = (
        (num_unpadded,) if isinstance(num_unpadded, int) else tuple(num_unpadded)
    )
    return EplbLayerState(
        expert_load_view=torch.zeros(num_physical, dtype=torch.int32, device=device),
        logical_to_physical_map=l2p.to(device),
        logical_replica_count=replicas.to(device),
        should_record_tensor=torch.tensor(
            should_record, dtype=torch.bool, device=device
        ),
        num_unpadded_tokens_tensors=[
            torch.tensor(v, dtype=torch.int32, device=device) for v in unpadded_vals
        ],
    )


def _reference_eplb_stage(
    src_ids: torch.Tensor,
    src_weights: torch.Tensor,
    dst_tokens: int,
    state: EplbLayerState,
    ubatch_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent scalar-loop reference matching `eplb_triton.eplb_map_and_record`."""
    assert state.logical_to_physical_map is not None
    assert state.logical_replica_count is not None
    assert state.expert_load_view is not None
    assert state.should_record_tensor is not None
    l2p = state.logical_to_physical_map.cpu()
    replicas = state.logical_replica_count.cpu()
    num_logical = l2p.shape[0]
    num_physical = state.expert_load_view.numel()
    record_on = bool(state.should_record_tensor.item())
    unpadded = (
        int(state.num_unpadded_tokens_tensors[ubatch_id].item())
        if state.num_unpadded_tokens_tensors is not None
        else None
    )
    num_tokens, top_k = src_ids.shape
    ref_ids = torch.full((dst_tokens, top_k), -1, dtype=torch.int64)
    ref_weights = torch.zeros((dst_tokens, top_k), dtype=torch.float32)
    ref_load = torch.zeros(num_physical, dtype=torch.int32)
    src_ids_cpu = src_ids.cpu().tolist()
    src_weights_cpu = src_weights.to(torch.float32).cpu()
    for t in range(num_tokens):
        ref_weights[t] = src_weights_cpu[t]
        hashed = (t * _KNUTH_MULTIPLIER) & 0xFFFFFFFF
        for k in range(top_k):
            lid = int(src_ids_cpu[t][k])
            if 0 <= lid < num_logical:
                pid = int(l2p[lid, hashed % int(replicas[lid])].item())
            else:
                pid = -1
            ref_ids[t, k] = pid
            if (
                record_on
                and 0 <= pid < num_physical
                and (unpadded is None or t < unpadded)
            ):
                ref_load[pid] += 1
    return ref_ids, ref_weights, ref_load


@pytest.mark.parametrize("num_redundant", [0, 16])
@pytest.mark.parametrize("should_record", [True, False])
@pytest.mark.parametrize(
    ("num_tokens", "dst_tokens", "num_unpadded", "top_k"),
    [
        (16, 16, 16, 8),
        (16, 16, 9, 8),
        (11, 24, 7, 8),
        (11, 24, 24, 6),
        (0, 8, 8, 8),
    ],
)
def test_stage_ep_ll_routing_with_eplb_cpu(
    monkeypatch,
    num_redundant: int,
    should_record: bool,
    num_tokens: int,
    dst_tokens: int,
    num_unpadded: int,
    top_k: int,
) -> None:
    num_logical = 32
    g = torch.Generator().manual_seed(17 + num_redundant + num_tokens)
    src_ids = torch.randint(
        0, num_logical, (num_tokens, top_k), generator=g, dtype=torch.int32
    )
    if num_tokens >= 3:
        # Padded (-1) and out-of-range logical ids must map to -1 and not count.
        src_ids[1, :] = -1
        src_ids[2, 0] = num_logical
    src_weights = torch.rand((num_tokens, top_k), generator=g, dtype=torch.float32)

    state = _make_eplb_state(
        num_logical,
        num_redundant,
        num_unpadded=(0, num_unpadded),
        should_record=should_record,
        device=torch.device("cpu"),
        extra_map_slots=2 if num_redundant > 0 else 0,
    )
    # Verify dbo_current_ubatch_id() selects ubatch 1 rather than ubatch 0 (0).
    monkeypatch.setattr(ep_ll_kernels, "dbo_current_ubatch_id", lambda: 1)

    dst_ids = torch.full((dst_tokens, top_k), 99, dtype=torch.int64)
    dst_weights = torch.full((dst_tokens, top_k), 7.5, dtype=torch.float32)
    stage_ep_ll_routing(
        src_ids, src_weights, dst_ids, dst_weights, eplb_state=state, launch_pdl=False
    )

    ref_ids, ref_weights, ref_load = _reference_eplb_stage(
        src_ids, src_weights, dst_tokens, state, ubatch_id=1
    )
    assert torch.equal(dst_ids, ref_ids)
    assert torch.equal(dst_weights, ref_weights)
    assert state.expert_load_view is not None
    assert torch.equal(state.expert_load_view, ref_load)
    if num_tokens >= 3:
        assert bool((dst_ids[1, :] == -1).all()) and int(dst_ids[2, 0].item()) == -1
    if num_tokens < dst_tokens:
        assert bool((dst_ids[num_tokens:] == -1).all())
        assert bool((dst_weights[num_tokens:] == 0.0).all())
    if not should_record:
        assert int(state.expert_load_view.sum().item()) == 0


class _DummyBaseRouter(BaseRouter):
    def __init__(
        self,
        top_k: int,
        global_num_experts: int,
        fixed_ids: torch.Tensor,
        fixed_weights: torch.Tensor,
        eplb_state: EplbLayerState | None = None,
    ) -> None:
        super().__init__(
            top_k=top_k,
            global_num_experts=global_num_experts,
            eplb_state=eplb_state,
        )
        self._fixed_ids = fixed_ids
        self._fixed_weights = fixed_weights
        self.eplb_mapping_calls = 0

    @property
    def routing_method_type(self) -> RoutingMethodType:
        return RoutingMethodType.Default

    def _compute_routing(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        indices_type: torch.dtype | None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._fixed_weights.clone(), self._fixed_ids.clone()

    def _apply_eplb_mapping(self, topk_ids: torch.Tensor) -> torch.Tensor:
        self.eplb_mapping_calls += 1
        return super()._apply_eplb_mapping(topk_ids)


def test_moe_runner_and_base_router_eplb_coordination(fake_moe_ep) -> None:
    """Verify MoERunner skips BaseRouter EPLB mapping iff prepare_finalize fuses
    it, keeps capture_fn on logical ids, validates EPLB state, cleans up bound
    state after forward, and leaves non-fusing backends unchanged."""
    num_tokens, top_k, hidden, num_logical = 6, 4, 16, 16
    g = torch.Generator().manual_seed(99)
    hidden_states = torch.randn(num_tokens, hidden, generator=g).to(torch.bfloat16)
    router_logits = torch.randn(num_tokens, num_logical, generator=g)
    logical_ids = torch.randint(
        0, num_logical, (num_tokens, top_k), generator=g, dtype=torch.int32
    )
    logical_ids[5, :] = -1
    weights = torch.rand(num_tokens, top_k, generator=g, dtype=torch.float32)

    # Verify implicit TLS side-channel is completely removed.
    assert not hasattr(mk.FusedMoEPrepareAndFinalize, "bind_eplb_state")
    assert not hasattr(FlashInferEPLLPrepareAndFinalize, "bind_eplb_state")

    # 1. Fusing backend (FlashInferEPLLPrepareAndFinalize) + EPLB + capture_fn.
    fleet = _FakeFleet()
    pf = FlashInferEPLLPrepareAndFinalize(
        fleet, 8, 4, top_k, hidden, torch.device("cpu"), enable_eplb=True
    )
    assert not hasattr(pf, "_eplb_tls")
    state = _make_eplb_state(
        num_logical,
        8,
        num_unpadded=4,
        should_record=True,
        device=torch.device("cpu"),
    )
    router = _DummyBaseRouter(
        top_k, num_logical + 8, logical_ids, weights, eplb_state=state
    )
    captured: list[torch.Tensor] = []
    router.set_capture_fn(lambda ids: captured.append(ids.clone()))

    mk_impl = object.__new__(mk.FusedMoEKernelModularImpl)
    mk_impl.prepare_finalize = pf
    mk_impl.fused_experts = SimpleNamespace(
        quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
        expects_unquantized_inputs=False,
    )

    def _forward_modular(
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any = None,
        shared_experts_input: Any = None,
        eplb_state: Any = None,
    ) -> torch.Tensor:
        expert_x, *_ = mk_impl._prepare(
            x,
            topk_weights,
            topk_ids,
            num_logical + 8,
            None,
            False,
            eplb_state=eplb_state,
        )
        out = torch.empty_like(x)
        pf.finalize(
            out,
            expert_x,
            topk_weights,
            topk_ids,
            False,
            TopKWeightAndReduceDelegate(),
        )
        return out

    runner = object.__new__(MoERunner)
    torch.nn.Module.__init__(runner)
    runner.router = router
    runner.routing_front = None
    runner._shared_experts = None
    runner.routed_experts = SimpleNamespace(
        quant_method=SimpleNamespace(
            is_monolithic=False,
            topk_indices_dtype=pf.topk_indices_dtype(),
            moe_kernel=SimpleNamespace(prepare_finalize=pf),
        ),
        forward_modular=_forward_modular,
    )

    _, out = runner._apply_quant_method(hidden_states, router_logits, None)
    assert router.eplb_mapping_calls == 0
    assert len(captured) == 1 and torch.equal(captured[0], logical_ids)
    ref_ids, ref_weights, ref_load = _reference_eplb_stage(
        logical_ids, weights, num_tokens, state
    )
    handle = fleet.handles[-1]
    assert torch.equal(handle.bound_ids, ref_ids)
    assert torch.equal(handle.bound_weights, ref_weights)
    assert state.expert_load_view is not None
    assert torch.equal(state.expert_load_view, ref_load)
    assert isinstance(out, torch.Tensor) and out.shape == hidden_states.shape

    # 2. Uninitialized EplbLayerState still fails validation even when fused.
    bad_router = _DummyBaseRouter(
        top_k, num_logical, logical_ids, weights, eplb_state=EplbLayerState()
    )
    runner.router = bad_router
    with pytest.raises(ValueError, match="EPLB requires"):
        runner._apply_quant_method(hidden_states, router_logits, None)

    # 3. Non-fusing backend still invokes BaseRouter._apply_eplb_mapping() and
    #    receives eplb_state=None; passing eplb_state to _prepare fails loudly.
    non_fusing_pf = SimpleNamespace(
        supports_fused_eplb=lambda: False,
        supports_async=lambda: False,
    )
    non_fusing_router = _DummyBaseRouter(
        top_k, num_logical + 8, logical_ids, weights, eplb_state=state
    )
    seen_eplb_args: list[Any] = []

    def _capture_eplb_arg(**kw: Any) -> torch.Tensor:
        seen_eplb_args.append(kw.get("eplb_state"))
        return kw["x"]

    runner.router = non_fusing_router
    runner.routed_experts = SimpleNamespace(
        quant_method=SimpleNamespace(
            is_monolithic=False,
            topk_indices_dtype=torch.int32,
            moe_kernel=SimpleNamespace(prepare_finalize=non_fusing_pf),
        ),
        forward_modular=_capture_eplb_arg,
    )
    runner._apply_quant_method(hidden_states, router_logits, None)
    assert non_fusing_router.eplb_mapping_calls == 1
    assert seen_eplb_args == [None]

    non_fusing_mk = object.__new__(mk.FusedMoEKernelModularImpl)
    non_fusing_mk.prepare_finalize = non_fusing_pf
    non_fusing_mk.fused_experts = mk_impl.fused_experts
    with pytest.raises(AssertionError, match="does not support fused EPLB"):
        non_fusing_mk._prepare(
            hidden_states,
            weights,
            logical_ids,
            num_logical + 8,
            None,
            False,
            eplb_state=state,
        )

    # 4. Direct BaseRouter.select_experts() without skip_eplb still maps EPLB.
    direct_router = _DummyBaseRouter(
        top_k, num_logical + 8, logical_ids, weights, eplb_state=state
    )
    direct_router.select_experts(hidden_states, router_logits, torch.int32)
    assert direct_router.eplb_mapping_calls == 1

    # 5. _routing_replay_out disables fusion so replay sees router-mapped ids.
    replay_router = _DummyBaseRouter(
        top_k, num_logical + 8, logical_ids, weights, eplb_state=state
    )
    replay_router._routing_replay_out = torch.empty(
        (num_tokens, top_k), dtype=torch.int16
    )
    seen_eplb_args.clear()

    runner.router = replay_router
    runner.routed_experts = SimpleNamespace(
        quant_method=SimpleNamespace(
            is_monolithic=False,
            topk_indices_dtype=torch.int32,
            moe_kernel=SimpleNamespace(prepare_finalize=pf),
        ),
        forward_modular=_capture_eplb_arg,
    )
    runner._apply_quant_method(hidden_states, router_logits, None)
    assert replay_router.eplb_mapping_calls == 1
    assert seen_eplb_args == [None]

    # 6. routing_front returning precomputed routes disables fused EPLB.
    seen_eplb_args.clear()
    runner.router = router
    runner.routing_front = lambda *_args: (weights, logical_ids)
    runner.routed_experts = SimpleNamespace(
        quant_method=SimpleNamespace(
            is_monolithic=False,
            topk_indices_dtype=torch.int32,
            moe_kernel=SimpleNamespace(prepare_finalize=pf),
        ),
        forward_modular=_capture_eplb_arg,
    )
    runner._apply_quant_method(hidden_states, router_logits, None)
    assert seen_eplb_args == [None]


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("num_redundant", [0, 16])
@pytest.mark.parametrize("should_record", [True, False])
@pytest.mark.parametrize(
    ("num_tokens", "dst_tokens", "num_unpadded", "top_k"),
    [(32, 32, 32, 8), (44, 64, 30, 8), (100, 100, 77, 8), (0, 16, 16, 8)],
)
def test_stage_ep_ll_routing_eplb_matches_unfused_cuda(
    num_redundant: int,
    should_record: bool,
    num_tokens: int,
    dst_tokens: int,
    num_unpadded: int,
    top_k: int,
) -> None:
    """Fused staging matches separate eplb_map_to_physical_and_record +
    stage_ep_ll_routing bit-for-bit across R=0/R=16, padding, and record flags."""
    device = torch.device("cuda")
    num_logical = 64
    torch.manual_seed(101 + num_redundant + num_tokens)
    src_ids = torch.randint(
        0, num_logical, (num_tokens, top_k), dtype=torch.int32, device=device
    )
    if num_tokens >= 3:
        src_ids[1, :] = -1
        src_ids[2, 0] = num_logical
    src_weights = torch.rand((num_tokens, top_k), dtype=torch.float32, device=device)

    fused_state = _make_eplb_state(
        num_logical,
        num_redundant,
        num_unpadded=num_unpadded,
        should_record=should_record,
        device=device,
    )
    ref_load = torch.zeros_like(fused_state.expert_load_view)
    assert fused_state.logical_to_physical_map is not None
    assert fused_state.logical_replica_count is not None
    assert fused_state.should_record_tensor is not None
    assert fused_state.num_unpadded_tokens_tensors is not None

    mapped_ids = eplb_map_to_physical_and_record(
        topk_ids=src_ids,
        expert_load_view=ref_load,
        logical_to_physical_map=fused_state.logical_to_physical_map,
        logical_replica_count=fused_state.logical_replica_count,
        record_enabled=fused_state.should_record_tensor,
        num_unpadded_tokens=fused_state.num_unpadded_tokens_tensors[0],
    )
    ref_ids = torch.full((dst_tokens, top_k), 99, dtype=torch.int64, device=device)
    ref_weights = torch.full(
        (dst_tokens, top_k), 7.5, dtype=torch.float32, device=device
    )
    stage_ep_ll_routing(mapped_ids, src_weights, ref_ids, ref_weights)

    fused_ids = torch.full((dst_tokens, top_k), 99, dtype=torch.int64, device=device)
    fused_weights = torch.full(
        (dst_tokens, top_k), 7.5, dtype=torch.float32, device=device
    )
    stage_ep_ll_routing(
        src_ids, src_weights, fused_ids, fused_weights, eplb_state=fused_state
    )

    assert torch.equal(fused_ids, ref_ids)
    assert torch.equal(fused_weights, ref_weights)
    assert fused_state.expert_load_view is not None
    assert torch.equal(fused_state.expert_load_view, ref_load)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_stage_ep_ll_routing_eplb_cuda_graph_replay(monkeypatch) -> None:
    """Replayed CUDA graph observes in-place EPLB map, record-flag, and
    per-ubatch unpadded-token updates without re-capturing."""
    device = torch.device("cuda")
    num_tokens, dst_tokens, top_k, num_logical, num_redundant = 32, 64, 8, 32, 16
    src_ids = torch.randint(
        0, num_logical, (num_tokens, top_k), dtype=torch.int32, device=device
    )
    src_ids[1, :] = -1
    src_weights = torch.rand((num_tokens, top_k), dtype=torch.float32, device=device)
    dst_ids = torch.empty((dst_tokens, top_k), dtype=torch.int64, device=device)
    dst_weights = torch.empty((dst_tokens, top_k), dtype=torch.float32, device=device)

    state = _make_eplb_state(
        num_logical,
        num_redundant,
        num_unpadded=(0, 20),
        should_record=True,
        device=device,
    )
    monkeypatch.setattr(ep_ll_kernels, "dbo_current_ubatch_id", lambda: 1)

    stage_ep_ll_routing(src_ids, src_weights, dst_ids, dst_weights, eplb_state=state)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        stage_ep_ll_routing(
            src_ids, src_weights, dst_ids, dst_weights, eplb_state=state
        )

    assert state.logical_to_physical_map is not None
    assert state.expert_load_view is not None
    assert state.should_record_tensor is not None
    assert state.num_unpadded_tokens_tensors is not None
    num_physical = state.expert_load_view.numel()
    for record, unpadded in ((False, 20), (True, 12), (True, 32)):
        l2p = state.logical_to_physical_map
        l2p.copy_(torch.where(l2p >= 0, num_physical - 1 - l2p, l2p))
        state.should_record_tensor.fill_(record)
        state.num_unpadded_tokens_tensors[1].fill_(unpadded)
        state.expert_load_view.zero_()
        graph.replay()
        ref_ids, ref_weights, ref_load = _reference_eplb_stage(
            src_ids, src_weights, dst_tokens, state, ubatch_id=1
        )
        assert torch.equal(dst_ids.cpu(), ref_ids)
        assert torch.equal(dst_weights.cpu(), ref_weights)
        assert torch.equal(state.expert_load_view.cpu(), ref_load)
