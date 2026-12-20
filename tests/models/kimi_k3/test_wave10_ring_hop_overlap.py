# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for Wave 10 Kimi-K3.1 Ring-Hop CE<->SM overlap:
1. `VLLM_KIMI_K3_RING_HOP_OVERLAP` env var & compile factor
2. `KimiK3DeltaAttention.process_weights_after_loading` (`_can_fuse_in_proj_mxfp8`)
3. `run_b12x_mxfp8_prequantized_out` guardrails & in-place dispatch
4. `ring_hop_overlap`: KDA `AG || (in_proj + f_b_proj)` (direct MXFP8 + BF16)
   and `(rms_norm_gated_mxfp8 + o_proj) || RS` (full, partial tail, dummy)
5. `ring_hop_overlap`: DSA `AG || (wkv + quant + fused_qkv_a + g_proj)` and
   `(gate_sigmoid_mul_mxfp8 + o_proj) || RS`
6. `sp_embed_tokens_lossless_rs`: lossless BF16 `compressed=False` DMA RS,
   SP padding parity, NCCL fallback, decode-size passthrough
7. `PcieDmaRing` streamed & lossless RS wrapper methods
8. `MultiHeadLatentAttentionWrapper.forward` precomputed kwargs
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import torch

_VLLM_ROOT = Path(__file__).resolve().parents[3]


def _extract_method(
    rel_path: str, class_name: str, method_name: str, ns: dict[str, Any]
):
    src_path = _VLLM_ROOT / rel_path
    src = src_path.read_text()
    tree = ast.parse(src, filename=str(src_path))
    fn_node = next(
        n
        for cls in tree.body
        if isinstance(cls, ast.ClassDef) and cls.name == class_name
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == method_name
    )
    snippet = ast.get_source_segment(src, fn_node)
    assert snippet is not None
    lines = snippet.splitlines()
    indent = len(lines[0]) - len(lines[0].lstrip())
    dedented = "\n".join(line[indent:] for line in lines)
    exec(compile(dedented, str(src_path), "exec"), ns)
    return ns[method_name]


def _extract_function(rel_path: str, fn_name: str, ns: dict[str, Any]):
    src_path = _VLLM_ROOT / rel_path
    src = src_path.read_text()
    tree = ast.parse(src, filename=str(src_path))
    fn_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name
    )
    snippet = ast.get_source_segment(src, fn_node)
    assert snippet is not None
    exec(compile(snippet, str(src_path), "exec"), ns)
    return ns[fn_name]


def _load_envs_and_compile_factors():
    envs_path = _VLLM_ROOT / "vllm/envs.py"
    spec_e = importlib.util.spec_from_file_location("vllm_envs_wave10_test", envs_path)
    assert spec_e is not None and spec_e.loader is not None
    envs_mod = importlib.util.module_from_spec(spec_e)
    spec_e.loader.exec_module(envs_mod)

    cf_path = _VLLM_ROOT / "vllm/envs_compile_factors.py"
    spec_c = importlib.util.spec_from_file_location("vllm_cf_wave10_test", cf_path)
    assert spec_c is not None and spec_c.loader is not None
    cf_mod = importlib.util.module_from_spec(spec_c)

    saved: dict[str, types.ModuleType | None] = {}
    for key in ("vllm", "vllm.envs"):
        saved[key] = sys.modules.get(key)
    pkg = types.ModuleType("vllm")
    pkg.__path__ = [str(_VLLM_ROOT / "vllm")]
    pkg.envs = envs_mod  # type: ignore[attr-defined]
    sys.modules["vllm"] = pkg
    sys.modules["vllm.envs"] = envs_mod
    try:
        spec_c.loader.exec_module(cf_mod)
    finally:
        for key, prev in saved.items():
            if prev is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = prev
    return envs_mod, cf_mod


def _load_ring_hop_module(monkeypatch, *, stubs: dict[str, Any]):
    """Load `ring_hop_overlap.py` cleanly on CPU with stubbed vLLM imports."""
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    path = _VLLM_ROOT / "vllm/models/kimi_k3/nvidia/ring_hop_overlap.py"
    spec = importlib.util.spec_from_file_location(
        "vllm_wave10_ring_hop_overlap_under_test", path
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeQuantizedActivation:
    def __init__(self, data, scale, orig_dtype, orig_shape, quant_key):
        self.data = data
        self.scale = scale
        self.orig_dtype = orig_dtype
        self.orig_shape = orig_shape
        self.quant_key = quant_key


class _FakeUnquantizedLinearMethod:
    pass


class _FakeVocabParallelEmbedding(torch.nn.Module):
    def __init__(
        self,
        weight: torch.Tensor,
        *,
        tp_size: int = 4,
        tp_rank: int = 1,
        reduce_results: bool = True,
        parallel_group=None,
    ):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.reduce_results = reduce_results
        self.parallel_group = parallel_group
        self.unreduced_calls = 0

    def forward_unreduced(self, input_ids: torch.Tensor) -> torch.Tensor:
        self.unreduced_calls += 1
        # Simulate local shard contribution (rank-offset rows).
        return self.weight[input_ids % self.weight.shape[0]]


class _FakeLinear(torch.nn.Module):
    def __init__(
        self,
        weight: torch.Tensor,
        *,
        unquant: bool = False,
        reduce_results: bool = False,
        gather_output: bool = False,
        bias=None,
    ):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.quant_method = _FakeUnquantizedLinearMethod() if unquant else object()
        self.reduce_results = reduce_results
        self.gather_output = gather_output
        self.bias = bias
        self.output_size_per_partition = int(weight.shape[0])
        self.call_count = 0

    def forward(self, x):
        self.call_count += 1
        if isinstance(x, _FakeQuantizedActivation):
            # Decode fake quantized activation (scale holds bf16 in stub).
            x_bf16 = x.scale
            return (torch.mm(x_bf16, self.weight.t()), None)
        return (torch.mm(x, self.weight.t()), None)


class _FakeKimiK3DeltaAttention:
    pass


class _FakeKimiK3DSAAttention:
    pass


class _FakeStreamedRing:
    def __init__(
        self,
        *,
        world_size: int = 4,
        rank: int = 1,
        all_shards: torch.Tensor | None = None,
        peer_rs_contribs: list[torch.Tensor] | None = None,
        allow_mxfp8_direct: bool = True,
        allow_mxfp8_bf16_dual: bool = False,
        allow_stream_ag: bool = True,
        allow_stream_rs: bool = True,
        supports_lossless_rs: bool = True,
        sharded_min_bytes: int = 1,
        disabled: bool = False,
    ):
        self.world_size = world_size
        self.rank = rank
        self.all_shards = all_shards
        self.peer_rs_contribs = peer_rs_contribs
        self.allow_mxfp8_direct = allow_mxfp8_direct
        self.allow_mxfp8_bf16_dual = allow_mxfp8_bf16_dual
        self.allow_stream_ag = allow_stream_ag
        self.allow_stream_rs = allow_stream_rs
        self._supports_lossless_rs = supports_lossless_rs
        self.sharded_min_bytes = sharded_min_bytes
        self.disabled = disabled
        self.ag_calls: list[dict[str, Any]] = []
        self.rs_calls: list[dict[str, Any]] = []
        self.plain_rs_calls: list[dict[str, Any]] = []

    def supports_streamed_ag_mxfp8_bf16_dual(self) -> bool:
        return self.allow_mxfp8_bf16_dual

    def supports_streamed_ag_cyclic_mxfp8(self) -> bool:
        return self.allow_mxfp8_bf16_dual

    def supports_lossless_reduce_scatter(self) -> bool:
        return self._supports_lossless_rs

    def supports_sharded(self, inp, total_numel, *, min_bytes=0) -> bool:
        return inp.numel() * 2 >= min_bytes

    def reduce_scatter(self, inp: torch.Tensor, *, compressed=None) -> torch.Tensor:
        self.plain_rs_calls.append(
            {"shape": tuple(inp.shape), "compressed": compressed}
        )
        # Return rank's dim-0 shard.
        chunk = inp.shape[0] // self.world_size
        r0 = self.rank * chunk
        return inp[r0 : r0 + chunk].clone()

    def can_stream_ring_hop_ag(
        self,
        inp,
        *,
        mxfp8_direct=False,
        mxfp8_bf16_dual=False,
        min_shard_rows=1024,
    ) -> bool:
        if inp.shape[0] < min_shard_rows:
            return False
        if mxfp8_bf16_dual:
            return self.allow_mxfp8_direct and self.allow_mxfp8_bf16_dual
        if mxfp8_direct:
            return self.allow_mxfp8_direct
        return self.allow_stream_ag

    def can_stream_ring_hop_rs(
        self,
        shard_rows,
        cols,
        *,
        dtype=torch.bfloat16,
        device=None,
        min_shard_rows=1024,
        compressed=None,
    ) -> bool:
        return self.allow_stream_rs and shard_rows >= min_shard_rows

    def all_gather_ring_streamed(
        self,
        inp: torch.Tensor,
        *,
        on_chunk_ready,
        out=None,
        mxfp8_codes=None,
        mxfp8_scales=None,
        bf16_out=None,
        compressed=None,
    ):
        mxfp8_direct = mxfp8_codes is not None
        mxfp8_cyclic = mxfp8_direct and mxfp8_codes.ndim == 3
        bf16_cyclic = bf16_out is not None and bf16_out.ndim == 3
        self.ag_calls.append(
            {
                "mxfp8_direct": mxfp8_direct,
                "mxfp8_codes_shape": (
                    None if mxfp8_codes is None else tuple(mxfp8_codes.shape)
                ),
                "bf16_out_shape": None if bf16_out is None else tuple(bf16_out.shape),
                "shard_shape": tuple(inp.shape),
                "owners": [],
            }
        )
        assert self.all_shards is not None
        shard_rows = int(inp.shape[0])
        num_slots = int(mxfp8_codes.shape[0]) if mxfp8_cyclic else 0
        for hop in range(self.world_size):
            owner = (self.rank - hop) % self.world_size
            self.ag_calls[-1]["owners"].append(owner)
            r0 = owner * shard_rows
            r1 = r0 + shard_rows
            shard_val = self.all_shards[r0:r1]
            if mxfp8_direct:
                assert mxfp8_codes is not None and mxfp8_scales is not None
                if mxfp8_cyclic:
                    slot = hop % num_slots
                    mxfp8_codes[slot].copy_(shard_val.to(torch.float8_e4m3fn))
                    c_view = mxfp8_codes[slot]
                    s_view = mxfp8_scales[slot]
                else:
                    mxfp8_codes[r0:r1].copy_(shard_val.to(torch.float8_e4m3fn))
                    c_view = mxfp8_codes[r0:r1]
                    s_view = mxfp8_scales[owner]
                if bf16_out is not None:
                    if bf16_cyclic:
                        b_slot = hop % int(bf16_out.shape[0])
                        bf16_out[b_slot].copy_(shard_val)
                        b_view = bf16_out[b_slot]
                    else:
                        bf16_out[r0:r1].copy_(shard_val)
                        b_view = bf16_out[r0:r1]
                    on_chunk_ready(owner, c_view, s_view, b_view)
                else:
                    on_chunk_ready(owner, c_view, s_view)
            else:
                assert out is not None
                out[r0:r1].copy_(shard_val)
                on_chunk_ready(owner, out[r0:r1])
        return (mxfp8_codes, mxfp8_scales) if mxfp8_direct else out

    def reduce_scatter_ring_streamed(
        self,
        out: torch.Tensor,
        *,
        produce_chunk,
        slot_bufs=None,
        compressed=None,
    ):
        num_slots = min(3, self.world_size)
        if slot_bufs is None:
            slot_bufs = torch.empty(
                (num_slots, *out.shape), dtype=out.dtype, device=out.device
            )
        order = [(self.rank - 1 - s) % self.world_size for s in range(self.world_size)]
        self.rs_calls.append({"order": list(order), "out_shape": tuple(out.shape)})
        produced: dict[int, torch.Tensor] = {}
        for idx, chunk_idx in enumerate(order):
            slot = idx % num_slots
            produce_chunk(chunk_idx, slot_bufs[slot])
            produced[chunk_idx] = slot_bufs[slot].clone()
        # Final rank shard is `order[-1] == self.rank`.
        res = produced[self.rank].clone()
        if self.peer_rs_contribs is not None:
            for contrib in self.peer_rs_contribs:
                res = res + contrib
        out.copy_(res)
        return out


def _build_stubs(
    monkeypatch,
    *,
    ring: _FakeStreamedRing | None,
    ring_hop_enabled: bool = True,
    dsa_ag_direct_mxfp8: bool = False,
    batch_invariant: bool = False,
    prefill_quant_fusion: bool = True,
    dbo_active: bool = False,
    capturing: bool = False,
    warmup: bool = False,
):
    envs_mod = types.ModuleType("vllm.envs")
    envs_mod.VLLM_KIMI_K3_RING_HOP_OVERLAP = ring_hop_enabled  # type: ignore[attr-defined]
    envs_mod.VLLM_KIMI_K3_DSA_AG_DIRECT_MXFP8 = dsa_ag_direct_mxfp8  # type: ignore[attr-defined]
    envs_mod.VLLM_BATCH_INVARIANT = batch_invariant  # type: ignore[attr-defined]
    envs_mod.VLLM_PREFILL_QUANT_FUSION = prefill_quant_fusion  # type: ignore[attr-defined]

    vllm_pkg = types.ModuleType("vllm")
    vllm_pkg.envs = envs_mod  # type: ignore[attr-defined]

    nccl_rs_calls: list[tuple[tuple[int, ...], int]] = []
    sp_rs_calls: list[tuple[int, ...]] = []

    dist_mod = types.ModuleType("vllm.distributed")
    dist_mod.__path__ = []  # type: ignore[attr-defined]
    comm = types.SimpleNamespace(pcie_dma_ring=ring)
    dist_mod.get_tp_group = lambda: types.SimpleNamespace(device_communicator=comm)  # type: ignore[attr-defined]

    dev_comm_pkg = types.ModuleType("vllm.distributed.device_communicators")
    dev_comm_pkg.__path__ = []  # type: ignore[attr-defined]
    pcie_transport_mod = types.ModuleType(
        "vllm.distributed.device_communicators.pcie_transport"
    )
    pcie_transport_mod.TransportContext = types.SimpleNamespace(SM_FREE="sm_free")  # type: ignore[attr-defined]
    pcie_transport_mod.dma_ring_wins = lambda *a, **kw: True  # type: ignore[attr-defined]

    def _nccl_rs(x: torch.Tensor, dim: int = 0) -> torch.Tensor:
        nccl_rs_calls.append((tuple(x.shape), dim))
        tp_size = ring.world_size if ring is not None else 4
        tp_rank = ring.rank if ring is not None else 1
        chunk = x.shape[0] // tp_size
        return x[tp_rank * chunk : (tp_rank + 1) * chunk].clone()

    dist_mod.tensor_model_parallel_reduce_scatter = _nccl_rs  # type: ignore[attr-defined]

    quant_act_mod = types.ModuleType(
        "vllm.model_executor.layers.fusion.quant_activation"
    )
    quant_act_mod.QuantizedActivation = _FakeQuantizedActivation  # type: ignore[attr-defined]

    linear_mod = types.ModuleType("vllm.model_executor.layers.linear")
    linear_mod.UnquantizedLinearMethod = _FakeUnquantizedLinearMethod  # type: ignore[attr-defined]

    qutils_mod = types.ModuleType(
        "vllm.model_executor.layers.quantization.utils.quant_utils"
    )
    qutils_mod.kMxfp8Dynamic = "mxfp8_dynamic"  # type: ignore[attr-defined]

    embed_mod = types.ModuleType("vllm.model_executor.layers.vocab_parallel_embedding")
    embed_mod.VocabParallelEmbedding = _FakeVocabParallelEmbedding  # type: ignore[attr-defined]

    sp_mod = types.ModuleType("vllm.models.common.ops.sequence_parallel")

    def _sp_rs(x: torch.Tensor) -> torch.Tensor:
        sp_rs_calls.append(tuple(x.shape))
        tp_size = ring.world_size if ring is not None else 4
        tp_rank = ring.rank if ring is not None else 1
        chunk = x.shape[0] // tp_size
        return x[tp_rank * chunk : (tp_rank + 1) * chunk].clone()

    sp_mod.sp_reduce_scatter = _sp_rs  # type: ignore[attr-defined]

    ubatch_mod = types.ModuleType("vllm.v1.worker.ubatching")
    ubatch_mod.dbo_enabled = lambda _kind=None: dbo_active  # type: ignore[attr-defined]

    kda_mod = types.ModuleType("vllm.models.kimi_k3.nvidia.kda")
    kda_mod.KimiK3DeltaAttention = _FakeKimiK3DeltaAttention  # type: ignore[attr-defined]

    dsa_mod = types.ModuleType("vllm.models.kimi_k3.nvidia.dsa")
    dsa_mod.KimiK3DSAAttention = _FakeKimiK3DSAAttention  # type: ignore[attr-defined]

    decode_gemv_mod = types.ModuleType("vllm.model_executor.kernels.linear.decode_gemv")
    decode_gemv_mod.SM12X_DECODE_GEMV = types.SimpleNamespace(max_rows=128)  # type: ignore[attr-defined]

    b12x_in_place_calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    b12x_mod = types.ModuleType("vllm.model_executor.kernels.linear.mxfp8.b12x")

    def _fake_prequant_out(linear, q_act, out, bias=None) -> bool:
        b12x_in_place_calls.append((tuple(q_act.data.shape), tuple(out.shape)))
        # Emulate in-place MXFP8 matmul using fp8 codes cast to bf16.
        out.copy_(torch.mm(q_act.data.to(torch.bfloat16), linear.weight.t()))
        return True

    b12x_mod.run_b12x_mxfp8_prequantized_out = _fake_prequant_out  # type: ignore[attr-defined]
    b12x_mod.apply_cublas_mxfp8_packed_linear_out = lambda *a, **kw: False  # type: ignore[attr-defined]
    b12x_mod._attach_m16_padded_out = lambda out_v, out_p: setattr(  # type: ignore[attr-defined]
        out_v, "_m16_padded_out", out_p
    )
    b12x_mod._CUBLAS_MXFP8_MIN_M = 1024  # type: ignore[attr-defined]

    mxfp8_act_calls: list[dict[str, Any]] = []
    mxfp8_act_mod = types.ModuleType(
        "vllm.model_executor.layers.quantization.utils.mxfp8_activation"
    )

    def _fake_quant_rows(x: torch.Tensor):
        mxfp8_act_calls.append({"op": "quant", "shape": tuple(x.shape)})
        return _FakeQuantizedActivation(
            data=x.to(torch.float8_e4m3fn),
            scale=torch.zeros(1, dtype=torch.uint8),
            orig_dtype=x.dtype,
            orig_shape=x.shape,
            quant_key="mxfp8_dynamic",
        )

    def _fake_rms_norm_gated(
        x: torch.Tensor,
        g: torch.Tensor,
        weight: torch.Tensor,
        eps: float = 1e-5,
        *,
        activation: str = "sigmoid",
        num_valid_tokens: int | None = None,
    ):
        mxfp8_act_calls.append(
            {
                "op": "rms_norm_gated",
                "shape": tuple(x.shape),
                "num_valid_tokens": num_valid_tokens,
            }
        )
        xf = x.float()
        rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        y = xf * rstd * weight.float() * torch.sigmoid(g.float())
        out_2d = y.to(torch.bfloat16).reshape(x.shape[0], -1)
        if num_valid_tokens is not None and num_valid_tokens < out_2d.shape[0]:
            out_2d[num_valid_tokens:].zero_()
        return _FakeQuantizedActivation(
            data=out_2d.to(torch.float8_e4m3fn),
            scale=torch.zeros(1, dtype=torch.uint8),
            orig_dtype=torch.bfloat16,
            orig_shape=out_2d.shape,
            quant_key="mxfp8_dynamic",
        )

    def _fake_gate_sigmoid_mul(attn_out: torch.Tensor, gate: torch.Tensor):
        mxfp8_act_calls.append(
            {"op": "gate_sigmoid_mul", "shape": tuple(attn_out.shape)}
        )
        out = (attn_out.float() * torch.sigmoid(gate.float())).to(torch.bfloat16)
        return _FakeQuantizedActivation(
            data=out.to(torch.float8_e4m3fn),
            scale=torch.zeros(1, dtype=torch.uint8),
            orig_dtype=torch.bfloat16,
            orig_shape=out.shape,
            quant_key="mxfp8_dynamic",
        )

    mxfp8_act_mod.quantize_mxfp8_rows_swizzled_activation = _fake_quant_rows  # type: ignore[attr-defined]
    mxfp8_act_mod.quantize_mxfp8_rows_swizzled_with_linear = lambda x, w: (  # type: ignore[attr-defined]
        _fake_quant_rows(x),
        torch.mm(x, w.t()),
    )
    mxfp8_act_mod.rms_norm_gated_mxfp8_swizzled = _fake_rms_norm_gated  # type: ignore[attr-defined]
    mxfp8_act_mod.gate_sigmoid_mul_mxfp8_swizzled = _fake_gate_sigmoid_mul  # type: ignore[attr-defined]

    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda *a, **kw: capturing
    )
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))

    fwd_ctx_mod = types.ModuleType("vllm.forward_context")
    fwd_ctx_mod.in_cudagraph_capture_or_warmup = (  # type: ignore[attr-defined]
        lambda: warmup or torch.cuda.is_current_stream_capturing()
    )

    stubs = {
        "vllm": vllm_pkg,
        "vllm.envs": envs_mod,
        "vllm.distributed": dist_mod,
        "vllm.distributed.device_communicators": dev_comm_pkg,
        "vllm.distributed.device_communicators.pcie_transport": pcie_transport_mod,
        "vllm.forward_context": fwd_ctx_mod,
        "vllm.model_executor.layers.fusion.quant_activation": quant_act_mod,
        "vllm.model_executor.layers.linear": linear_mod,
        "vllm.model_executor.layers.quantization.utils.quant_utils": qutils_mod,
        "vllm.model_executor.layers.vocab_parallel_embedding": embed_mod,
        "vllm.models.common.ops.sequence_parallel": sp_mod,
        "vllm.v1.worker.ubatching": ubatch_mod,
        "vllm.models.kimi_k3.nvidia.kda": kda_mod,
        "vllm.models.kimi_k3.nvidia.dsa": dsa_mod,
        "vllm.model_executor.kernels.linear.decode_gemv": decode_gemv_mod,
        "vllm.model_executor.kernels.linear.mxfp8.b12x": b12x_mod,
        "vllm.model_executor.layers.quantization.utils.mxfp8_activation": mxfp8_act_mod,
    }
    return stubs, {
        "nccl_rs_calls": nccl_rs_calls,
        "sp_rs_calls": sp_rs_calls,
        "b12x_in_place_calls": b12x_in_place_calls,
        "mxfp8_act_calls": mxfp8_act_calls,
    }


# ---------------------------------------------------------------------------
# 1. Env var & compile factor
# ---------------------------------------------------------------------------


def test_env_var_and_compile_factor(monkeypatch):
    envs_mod, cf_mod = _load_envs_and_compile_factors()
    assert "VLLM_KIMI_K3_RING_HOP_OVERLAP" in envs_mod.environment_variables
    assert "VLLM_KIMI_K3_RING_HOP_OVERLAP" in cf_mod.COMPILE_FACTORS

    monkeypatch.delenv("VLLM_KIMI_K3_RING_HOP_OVERLAP", raising=False)
    assert envs_mod.VLLM_KIMI_K3_RING_HOP_OVERLAP is False
    for truthy in ("1", "true", "TRUE", "yes", "on"):
        monkeypatch.setenv("VLLM_KIMI_K3_RING_HOP_OVERLAP", truthy)
        assert envs_mod.VLLM_KIMI_K3_RING_HOP_OVERLAP is True
    monkeypatch.setenv("VLLM_KIMI_K3_RING_HOP_OVERLAP", "0")
    assert envs_mod.VLLM_KIMI_K3_RING_HOP_OVERLAP is False


# ---------------------------------------------------------------------------
# 2. KDA process_weights_after_loading sets _can_fuse_in_proj_mxfp8
# ---------------------------------------------------------------------------


def test_kda_process_weights_sets_can_fuse_in_proj_mxfp8(monkeypatch):
    class _FakeKernel:
        pass

    b12x_mod = types.ModuleType("vllm.model_executor.kernels.linear.mxfp8.b12x")
    b12x_mod.B12xMxfp8LinearKernel = _FakeKernel  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.kernels.linear.mxfp8.b12x", b12x_mod
    )
    envs_ns = types.SimpleNamespace(
        VLLM_PREFILL_QUANT_FUSION=True,
        VLLM_KIMI_K3_RING_HOP_OVERLAP=True,
    )
    fn = _extract_method(
        "vllm/models/kimi_k3/nvidia/kda.py",
        "KimiK3DeltaAttention",
        "process_weights_after_loading",
        {
            "envs": envs_ns,
            "current_platform": types.SimpleNamespace(
                is_cuda=lambda: True,
                is_device_capability_family=lambda fam: fam == 120,
            ),
        },
    )

    kda = types.SimpleNamespace(
        gemm_rs_ar=None,
        hidden_size=7168,
        head_dim=128,
        local_num_heads=12,
        in_proj_qkvgfab=types.SimpleNamespace(
            bias=None,
            requires_unquantized_input=False,
            prequantized_input=False,
            b12x_mxfp8_packed_weight=types.SimpleNamespace(
                in_features=7168, padded_in_features=7168
            ),
            quant_method=types.SimpleNamespace(kernel=_FakeKernel()),
        ),
        o_norm=types.SimpleNamespace(bias=None, weight=object(), activation="sigmoid"),
        o_proj=types.SimpleNamespace(
            bias=None,
            input_is_parallel=True,
            requires_unquantized_input=False,
            prequantized_input=False,
            b12x_mxfp8_packed_weight=types.SimpleNamespace(
                in_features=1536, padded_in_features=1536
            ),
            quant_method=types.SimpleNamespace(kernel=_FakeKernel()),
        ),
        _can_fuse_o_norm_o_proj_mxfp8=False,
        _can_fuse_in_proj_mxfp8=False,
    )
    fn(kda)
    assert kda._can_fuse_in_proj_mxfp8 is True
    assert kda.in_proj_qkvgfab.prequantized_input is True
    assert kda._can_fuse_o_norm_o_proj_mxfp8 is True

    # Reject if ring-hop overlap env flag is off (restores pure baseline warmup).
    envs_ns.VLLM_KIMI_K3_RING_HOP_OVERLAP = False
    kda.in_proj_qkvgfab.prequantized_input = False
    fn(kda)
    assert kda._can_fuse_in_proj_mxfp8 is False
    assert kda.in_proj_qkvgfab.prequantized_input is False
    envs_ns.VLLM_KIMI_K3_RING_HOP_OVERLAP = True

    # Reject if in_proj has bias.
    kda.in_proj_qkvgfab.bias = torch.zeros(16)
    kda.in_proj_qkvgfab.prequantized_input = False
    fn(kda)
    assert kda._can_fuse_in_proj_mxfp8 is False
    assert kda.in_proj_qkvgfab.prequantized_input is False


# ---------------------------------------------------------------------------
# 3. run_b12x_mxfp8_prequantized_out guardrails
# ---------------------------------------------------------------------------


def test_run_b12x_mxfp8_prequantized_out_guards(monkeypatch):
    mm_calls: list[dict[str, Any]] = []

    def _fake_scaled_mm_out(
        a, b, a_sf, a_st, a_sw, b_sf, b_st, b_sw, bias, out_dtype, *rest, out=None
    ):
        mm_calls.append({"a_shape": tuple(a.shape), "out_shape": tuple(out.shape)})
        out.fill_(3.5)

    ns: dict[str, Any] = {
        "torch": torch,
        "QuantizedActivation": _FakeQuantizedActivation,
        "kMxfp8Dynamic": "mxfp8_dynamic",
        "MXFP8_VALUE_DTYPE": torch.float8_e4m3fn,
        "MXFP8_BLOCK_SIZE": 32,
        "envs": types.SimpleNamespace(VLLM_SHARED_EXPERTS_SILU_MXFP8_PAD_K=False),
        "_ATEN_SCALED_MM_V2_OUT": _fake_scaled_mm_out,
        "_SCALING_TYPE": types.SimpleNamespace(
            BlockWise1x32=types.SimpleNamespace(value=1)
        ),
        "_SWIZZLE_TYPE": types.SimpleNamespace(
            SWIZZLE_32_4_4=types.SimpleNamespace(value=2)
        ),
        "_E8M0_DTYPE": torch.uint8,
        "_get_cublas_mxfp8_weight_views": lambda layer, pw, m, k, dtype, bias: (
            torch.empty((64, k), dtype=torch.float8_e4m3fn),
            torch.empty((1,), dtype=torch.uint8),
        ),
        "_cuda_device_index": lambda dev: 0,
        "_CUBLAS_MXFP8_WARMED_DEVICES": set(),
    }
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    fn = _extract_function(
        "vllm/model_executor/kernels/linear/mxfp8/b12x.py",
        "run_b12x_mxfp8_prequantized_out",
        ns,
    )
    a_val = torch.zeros((128, 256), dtype=torch.float8_e4m3fn)
    a_sf = torch.zeros((1 * 2 * 512,), dtype=torch.uint8)
    q_act = _FakeQuantizedActivation(
        a_val, a_sf, torch.bfloat16, torch.Size((128, 256)), "mxfp8_dynamic"
    )
    out = torch.empty((128, 64), dtype=torch.bfloat16)

    layer = types.SimpleNamespace(
        b12x_mxfp8_packed_weight=object(),
        reduce_results=False,
        gather_output=False,
        bias=None,
    )
    assert fn(layer, q_act, out) is True
    assert len(mm_calls) == 1
    assert torch.all(out == 3.5)

    # Reject reduce_results=True, gather_output=True, bias!=None, bad out shape.
    layer.reduce_results = True
    assert fn(layer, q_act, out) is False
    layer.reduce_results = False
    layer.gather_output = True
    assert fn(layer, q_act, out) is False
    layer.gather_output = False
    layer.bias = torch.zeros(64)
    assert fn(layer, q_act, out) is False
    layer.bias = None
    assert fn(layer, q_act, torch.empty((128, 32), dtype=torch.bfloat16)) is False
    bad_key = _FakeQuantizedActivation(
        a_val, a_sf, torch.bfloat16, torch.Size((128, 256)), "other_quant"
    )
    assert fn(layer, bad_key, out) is False


# ---------------------------------------------------------------------------
# 4. KDA ring-hop streamed AG || in_proj + (o_norm + o_proj) || RS
# ---------------------------------------------------------------------------


def _pad_sp_rows(x: torch.Tensor, rows: int) -> torch.Tensor:
    """Zero-pad ``x`` to ``rows`` rows, as ``sp_reduce_scatter`` pads its input."""
    return torch.nn.functional.pad(x, (0, 0, 0, rows - x.shape[0]))


@pytest.mark.parametrize("use_mxfp8_direct", [True, False])
@pytest.mark.parametrize("skipped_mode", ["full", "partial_tail", "none"])
@pytest.mark.parametrize("fb_unquant", [True, False])
@pytest.mark.parametrize(("rank", "pad_rows"), [(1, 0), (3, 3)])
def test_kda_ring_hop_exact_parity(
    monkeypatch,
    use_mxfp8_direct: bool,
    skipped_mode: str,
    fb_unquant: bool,
    rank: int,
    pad_rows: int,
):
    torch.manual_seed(42)
    world = 4
    shard_rows = 1024
    gathered_rows = world * shard_rows
    # `pad_rows` SP padding rows end the last rank's shard (rank 3).
    full_m = gathered_rows - pad_rows
    hidden = 256
    local_proj = 256
    head_dim = 128
    local_heads = 2
    in_proj_pad = 14  # 4*256 + 128 + 2 + 14 = 1168 (16-aligned)
    in_proj_w_dim = 4 * local_proj + head_dim + local_heads + in_proj_pad

    gathered_hidden = (torch.randn(gathered_rows, hidden) * 0.25).to(torch.bfloat16)
    full_hidden = gathered_hidden[:full_m]
    local_shard = gathered_hidden[
        rank * shard_rows : (rank + 1) * shard_rows
    ].contiguous()
    positions = torch.arange(full_m, dtype=torch.long)

    w_in = (torch.randn(in_proj_w_dim, hidden) * 0.05).to(torch.bfloat16)
    w_fb = (torch.randn(local_proj, head_dim) * 0.05).to(torch.bfloat16)
    w_o = (torch.randn(hidden, local_proj) * 0.05).to(torch.bfloat16)
    o_norm_w = (torch.randn(head_dim) * 0.1 + 1.0).to(torch.bfloat16)

    skipped_val = (
        full_m
        if skipped_mode == "full"
        else (full_m - 300 if skipped_mode == "partial_tail" else None)
    )

    ring = _FakeStreamedRing(
        world_size=world,
        rank=rank,
        all_shards=gathered_hidden,
        allow_mxfp8_direct=use_mxfp8_direct,
    )
    stubs, rec = _build_stubs(monkeypatch, ring=ring)
    mod = _load_ring_hop_module(monkeypatch, stubs=stubs)

    captured_core_inputs: dict[str, Any] = {}

    class _MockKDA(_FakeKimiK3DeltaAttention):
        def __init__(self):
            self.hidden_size = hidden
            self.local_projection_size = local_proj
            self.head_dim = head_dim
            self.local_num_heads = local_heads
            self.in_proj_padding = in_proj_pad
            self.gemm_rs_ar = None
            self._can_fuse_in_proj_mxfp8 = use_mxfp8_direct
            self._can_fuse_o_norm_o_proj_mxfp8 = True
            self.in_proj_qkvgfab = _FakeLinear(w_in)
            self.f_b_proj = _FakeLinear(w_fb, unquant=fb_unquant)
            self.o_proj = _FakeLinear(w_o, reduce_results=False)
            self.o_norm = types.SimpleNamespace(
                weight=o_norm_w, eps=1e-5, activation="sigmoid"
            )

        def forward_preprojected_core(
            self, projected_qkvgfab, g1_flat, *, skip_o_norm: bool
        ):
            captured_core_inputs["projected"] = projected_qkvgfab.clone()
            captured_core_inputs["g1_flat"] = g1_flat.clone()
            captured_core_inputs["skip_o_norm"] = skip_o_norm
            # Deterministic core output from qkv + g1.
            q_part = projected_qkvgfab[:, :local_proj]
            g_part = projected_qkvgfab[:, 3 * local_proj : 4 * local_proj]
            core = (q_part + g1_flat).reshape(1, full_m, local_heads, head_dim)
            g2 = g_part.reshape(full_m, local_heads, head_dim)
            return core, g2, skipped_val

    layer = types.SimpleNamespace(use_sequence_parallel=True, self_attn=_MockKDA())
    actual = mod.try_run_ring_hop_attention(layer, local_shard, positions)
    assert actual is not None
    assert tuple(actual.shape) == (shard_rows, hidden)

    # Check ring hop invocations.
    assert len(ring.ag_calls) == 1
    assert ring.ag_calls[0]["mxfp8_direct"] is use_mxfp8_direct
    assert ring.ag_calls[0]["owners"] == [(rank - hop) % world for hop in range(world)]
    assert len(ring.rs_calls) == 1
    assert ring.rs_calls[0]["order"] == [(rank - 1 - s) % world for s in range(world)]

    # Compute sequential reference matching the exact same quantization boundary.
    ref_in = (
        full_hidden.to(torch.float8_e4m3fn).to(torch.bfloat16)
        if use_mxfp8_direct
        else full_hidden
    )
    ref_proj = torch.mm(ref_in, w_in.t())
    ref_f_a = ref_proj[:, 4 * local_proj : 4 * local_proj + head_dim]
    ref_g1 = torch.mm(ref_f_a, w_fb.t())
    assert torch.equal(captured_core_inputs["projected"], ref_proj)
    assert torch.equal(captured_core_inputs["g1_flat"], ref_g1)

    ref_core = (ref_proj[:, :local_proj] + ref_g1).reshape(
        full_m, local_heads, head_dim
    )
    ref_g2 = ref_proj[:, 3 * local_proj : 4 * local_proj].reshape(
        full_m, local_heads, head_dim
    )
    if skipped_val is not None:
        xf = ref_core.float()
        rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        y = (xf * rstd * o_norm_w.float() * torch.sigmoid(ref_g2.float())).to(
            torch.bfloat16
        )
        y_2d = y.reshape(full_m, local_proj)
        if skipped_val < full_m:
            y_2d[skipped_val:].zero_()
        ref_full_o = torch.mm(y_2d.to(torch.float8_e4m3fn).to(torch.bfloat16), w_o.t())
        # Verify per-chunk num_valid_tokens clamped properly.
        valid_counts = [
            c["num_valid_tokens"]
            for c in rec["mxfp8_act_calls"]
            if c["op"] == "rms_norm_gated"
        ]
        expected_valid = [
            max(
                0,
                min(
                    min(shard_rows, full_m - chunk_idx * shard_rows),
                    skipped_val - chunk_idx * shard_rows,
                ),
            )
            for chunk_idx in ring.rs_calls[0]["order"]
        ]
        assert valid_counts == expected_valid
    else:
        ref_full_o = torch.mm(ref_core.reshape(full_m, local_proj), w_o.t())

    ref_full_o = _pad_sp_rows(ref_full_o, gathered_rows)
    ref_shard = ref_full_o[rank * shard_rows : (rank + 1) * shard_rows]
    assert torch.equal(actual, ref_shard)


# ---------------------------------------------------------------------------
# 5. DSA ring-hop streamed AG || (wkv + quant + qkv_a + g) + (gate*o) || RS
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fuse_wkv", [True, False])
@pytest.mark.parametrize("has_gate", [True, False])
@pytest.mark.parametrize(("rank", "pad_rows"), [(2, 0), (3, 1), (3, 3)])
def test_dsa_ring_hop_exact_parity(
    monkeypatch, fuse_wkv: bool, has_gate: bool, rank: int, pad_rows: int
):
    torch.manual_seed(7)
    world = 4
    shard_rows = 1024
    gathered_rows = world * shard_rows
    # `pad_rows` SP padding rows end the last rank's shard (rank 3).
    full_m = gathered_rows - pad_rows
    hidden = 256
    q_lora = 128
    kv_lora = 64
    rope_dim = 32
    qkv_dim = q_lora + kv_lora + rope_dim
    num_heads, v_dim = 2, 128
    gate_dim = num_heads * v_dim
    wkv_dim = 64

    gathered_hidden = (torch.randn(gathered_rows, hidden) * 0.25).to(torch.bfloat16)
    full_hidden = gathered_hidden[:full_m]
    local_shard = gathered_hidden[
        rank * shard_rows : (rank + 1) * shard_rows
    ].contiguous()
    positions = torch.arange(full_m, dtype=torch.long)

    w_qkv = (torch.randn(qkv_dim, hidden) * 0.05).to(torch.bfloat16)
    w_g = (torch.randn(gate_dim, hidden) * 0.05).to(torch.bfloat16)
    w_wkv = (torch.randn(wkv_dim, hidden) * 0.05).to(torch.bfloat16)
    w_o = (torch.randn(hidden, gate_dim) * 0.05).to(torch.bfloat16)

    ring = _FakeStreamedRing(world_size=world, rank=rank, all_shards=gathered_hidden)
    stubs, _ = _build_stubs(monkeypatch, ring=ring)
    mod = _load_ring_hop_module(monkeypatch, stubs=stubs)

    captured_mla: dict[str, Any] = {}

    class _MockMLA:
        def __init__(self):
            self.q_lora_rank = q_lora
            self.kv_lora_rank = kv_lora
            self.qk_rope_head_dim = rope_dim
            self.num_heads = num_heads
            self.v_head_dim = v_dim
            self.fused_qkv_a_proj = _FakeLinear(w_qkv)
            self.g_proj = _FakeLinear(w_g) if has_gate else None
            self.o_proj = _FakeLinear(w_o, reduce_results=False)
            self.indexer = types.SimpleNamespace(
                wkv_index=_FakeLinear(w_wkv, unquant=True)
            )
            self.is_sparse = True
            self.skip_topk = False
            self._can_share_qkv_g_mxfp8_input = has_gate
            self._can_fuse_wkv_index_mxfp8_input = fuse_wkv
            self._can_fuse_gate_o_proj_mxfp8 = has_gate

        def __call__(
            self,
            pos,
            h,
            *,
            skip_o_proj=False,
            precomputed_qkv_lora=None,
            precomputed_gate=None,
            precomputed_wkv=None,
            return_gate_with_skip_o_proj=False,
        ):
            captured_mla["num_hidden_rows"] = int(h.shape[0])
            captured_mla["precomputed_qkv_lora"] = precomputed_qkv_lora.clone()
            captured_mla["precomputed_gate"] = (
                None if precomputed_gate is None else precomputed_gate.clone()
            )
            captured_mla["precomputed_wkv"] = (
                None if precomputed_wkv is None else precomputed_wkv.clone()
            )
            assert skip_o_proj is True and return_gate_with_skip_o_proj is True
            # Deterministic attention output of shape [full_m, gate_dim].
            attn_out = torch.cat(
                [precomputed_qkv_lora[:, :q_lora], precomputed_qkv_lora[:, :q_lora]],
                dim=-1,
            ).contiguous()
            return attn_out, precomputed_gate

    class _MockDSA(_FakeKimiK3DSAAttention):
        def __init__(self):
            self.hidden_size = hidden
            self._packed = None
            self.mla_attn = _MockMLA()

    layer = types.SimpleNamespace(use_sequence_parallel=True, self_attn=_MockDSA())
    actual = mod.try_run_ring_hop_attention(layer, local_shard, positions)
    assert actual is not None
    assert tuple(actual.shape) == (shard_rows, hidden)

    assert captured_mla["num_hidden_rows"] == full_m
    use_shared = has_gate or fuse_wkv
    ref_qkv_in = (
        full_hidden.to(torch.float8_e4m3fn).to(torch.bfloat16)
        if use_shared
        else full_hidden
    )
    ref_qkv = torch.mm(ref_qkv_in, w_qkv.t())
    assert torch.equal(captured_mla["precomputed_qkv_lora"], ref_qkv)

    if fuse_wkv:
        assert torch.equal(
            captured_mla["precomputed_wkv"], torch.mm(full_hidden, w_wkv.t())
        )
    else:
        assert captured_mla["precomputed_wkv"] is None

    ref_attn = torch.cat([ref_qkv[:, :q_lora], ref_qkv[:, :q_lora]], dim=-1)
    if has_gate:
        ref_gate = torch.mm(ref_qkv_in, w_g.t())
        assert torch.equal(captured_mla["precomputed_gate"], ref_gate)
        gated = (ref_attn.float() * torch.sigmoid(ref_gate.float())).to(torch.bfloat16)
        ref_full_o = torch.mm(gated.to(torch.float8_e4m3fn).to(torch.bfloat16), w_o.t())
    else:
        assert captured_mla["precomputed_gate"] is None
        ref_full_o = torch.mm(ref_attn, w_o.t())

    ref_full_o = _pad_sp_rows(ref_full_o, gathered_rows)
    assert torch.equal(actual, ref_full_o[rank * shard_rows : (rank + 1) * shard_rows])


# ---------------------------------------------------------------------------
# 6. Guardrails & fallbacks
# ---------------------------------------------------------------------------


def test_try_run_ring_hop_attention_guards(monkeypatch):
    ring = _FakeStreamedRing(world_size=4, rank=0)
    stubs, _ = _build_stubs(monkeypatch, ring=ring)
    mod = _load_ring_hop_module(monkeypatch, stubs=stubs)

    x = torch.zeros((1024, 256), dtype=torch.bfloat16)
    pos = torch.arange(4096)
    layer = types.SimpleNamespace(use_sequence_parallel=True, self_attn=object())

    # SP padding (up to world - 1 rows) passes the shape gate and routes on the
    # gathered bytes; positions the shards do not cover that way are rejected.
    routed: list[tuple[int, str]] = []
    real_router = mod._router_allows_dma

    def _record_router(comm, ring_, full_bytes, op):
        routed.append((full_bytes, op))
        return real_router(comm, ring_, full_bytes, op)

    monkeypatch.setattr(mod, "_router_allows_dma", _record_router)
    assert mod.try_run_ring_hop_attention(layer, x, torch.arange(4093)) is None
    assert routed == [(4096 * 256 * 2, "all_gather")]
    routed.clear()
    for num_tokens in (4092, 4097):
        assert (
            mod.try_run_ring_hop_attention(layer, x, torch.arange(num_tokens)) is None
        )
    assert routed == []
    # Below min shard rows.
    assert (
        mod.try_run_ring_hop_attention(
            layer, torch.zeros((512, 256), dtype=torch.bfloat16), torch.arange(2048)
        )
        is None
    )
    # Unsupported attention type returns None cleanly.
    assert mod.try_run_ring_hop_attention(layer, x, pos) is None
    # SP off.
    assert (
        mod.try_run_ring_hop_attention(
            types.SimpleNamespace(use_sequence_parallel=False, self_attn=object()),
            x,
            pos,
        )
        is None
    )

    # Env flag off.
    stubs_off, _ = _build_stubs(monkeypatch, ring=ring, ring_hop_enabled=False)
    mod_off = _load_ring_hop_module(monkeypatch, stubs=stubs_off)
    assert mod_off.try_run_ring_hop_attention(layer, x, pos) is None

    # Capturing off.
    stubs_cg, _ = _build_stubs(monkeypatch, ring=ring, capturing=True)
    mod_cg = _load_ring_hop_module(monkeypatch, stubs=stubs_cg)
    monkeypatch.setattr(
        mod_cg,
        "_get_tp_comm_and_ring",
        lambda: (_ for _ in ()).throw(AssertionError("should short-circuit")),
    )
    assert mod_cg.try_run_ring_hop_attention(layer, x, pos) is None

    # CUDA Graph warmup off (even when is_current_stream_capturing() is False).
    stubs_wu, _ = _build_stubs(monkeypatch, ring=ring, capturing=False, warmup=True)
    mod_wu = _load_ring_hop_module(monkeypatch, stubs=stubs_wu)
    monkeypatch.setattr(
        mod_wu,
        "_get_tp_comm_and_ring",
        lambda: (_ for _ in ()).throw(AssertionError("should short-circuit")),
    )
    assert torch.cuda.is_current_stream_capturing() is False
    assert mod_wu.try_run_ring_hop_attention(layer, x, pos) is None

    # DBO off.
    stubs_dbo, _ = _build_stubs(monkeypatch, ring=ring, dbo_active=True)
    mod_dbo = _load_ring_hop_module(monkeypatch, stubs=stubs_dbo)
    assert mod_dbo.try_run_ring_hop_attention(layer, x, pos) is None


def test_ring_hop_skips_cudagraph_warmup_and_capture(monkeypatch):
    """`try_run_ring_hop_attention` and `sp_embed_tokens_lossless_rs` must both
    return `None` during CUDA Graph warmup (even when
    `is_current_stream_capturing()` is False) AND during capture, using the
    real `vllm.forward_context` warmup/capture helper."""
    src = (_VLLM_ROOT / "vllm/models/kimi_k3/nvidia/ring_hop_overlap.py").read_text()
    assert "is_current_stream_capturing" not in src
    assert "in_cudagraph_capture_or_warmup" in src

    capturing_state = {"active": False}
    fc_ns: dict[str, Any] = {
        "Any": Any,
        "CUDAGraphMode": str,
        "contextmanager": contextmanager,
        "_cudagraph_capture_warmup_modes": [],
        "current_platform": types.SimpleNamespace(
            is_current_stream_capturing=lambda: capturing_state["active"]
        ),
    }
    _extract_function("vllm/forward_context.py", "in_cudagraph_capture_warmup", fc_ns)
    in_cg_or_wu = _extract_function(
        "vllm/forward_context.py", "in_cudagraph_capture_or_warmup", fc_ns
    )
    cg_warmup_ctx = contextmanager(
        _extract_function("vllm/forward_context.py", "cudagraph_capture_warmup", fc_ns)
    )

    torch.manual_seed(120)
    world, rank, shard_rows = 4, 0, 1024
    gathered_rows = world * shard_rows
    hidden, local_proj, head_dim, local_heads = 256, 256, 128, 2
    in_proj_w_dim = 4 * local_proj + head_dim + local_heads

    gathered_hidden = (torch.randn(gathered_rows, hidden) * 0.25).to(torch.bfloat16)
    local_shard = gathered_hidden[:shard_rows].contiguous()
    positions = torch.arange(gathered_rows, dtype=torch.long)

    ring = _FakeStreamedRing(
        world_size=world,
        rank=rank,
        all_shards=gathered_hidden,
        allow_mxfp8_direct=True,
        supports_lossless_rs=True,
    )
    stubs, _ = _build_stubs(monkeypatch, ring=ring)
    monkeypatch.setattr(
        torch.cuda,
        "is_current_stream_capturing",
        lambda *a, **kw: capturing_state["active"],
    )
    stubs["vllm.forward_context"].in_cudagraph_capture_or_warmup = in_cg_or_wu
    mod = _load_ring_hop_module(monkeypatch, stubs=stubs)

    w_in = (torch.randn(in_proj_w_dim, hidden) * 0.05).to(torch.bfloat16)
    w_fb = (torch.randn(local_proj, head_dim) * 0.05).to(torch.bfloat16)
    w_o = (torch.randn(hidden, local_proj) * 0.05).to(torch.bfloat16)
    o_norm_w = torch.ones(head_dim, dtype=torch.bfloat16)

    class _EligibleKDA(_FakeKimiK3DeltaAttention):
        def __init__(self):
            self.hidden_size = hidden
            self.local_projection_size = local_proj
            self.head_dim = head_dim
            self.local_num_heads = local_heads
            self.in_proj_padding = 0
            self.gemm_rs_ar = None
            self._can_fuse_in_proj_mxfp8 = True
            self._can_fuse_o_norm_o_proj_mxfp8 = True
            self.in_proj_qkvgfab = _FakeLinear(w_in)
            self.f_b_proj = _FakeLinear(w_fb, unquant=True)
            self.o_proj = _FakeLinear(w_o, reduce_results=False)
            self.o_norm = types.SimpleNamespace(
                weight=o_norm_w, eps=1e-5, activation="sigmoid"
            )

        def forward_preprojected_core(
            self, projected_qkvgfab, g1_flat, *, skip_o_norm: bool
        ):
            q_part = projected_qkvgfab[:, :local_proj]
            g_part = projected_qkvgfab[:, 3 * local_proj : 4 * local_proj]
            core = (q_part + g1_flat).reshape(1, gathered_rows, local_heads, head_dim)
            g2 = g_part.reshape(gathered_rows, local_heads, head_dim)
            return core, g2, gathered_rows

    layer = types.SimpleNamespace(use_sequence_parallel=True, self_attn=_EligibleKDA())
    embed = _FakeVocabParallelEmbedding(
        (torch.randn(64, 128) * 0.5).to(torch.bfloat16), tp_size=world, tp_rank=rank
    )
    ids = torch.arange(world * 128, dtype=torch.long)

    # 1. Eager (outside warmup and capture): both fast paths execute.
    assert torch.cuda.is_current_stream_capturing() is False
    assert mod.try_run_ring_hop_attention(layer, local_shard, positions) is not None
    assert mod.sp_embed_tokens_lossless_rs(embed, ids) is not None
    assert len(ring.ag_calls) == 1
    assert len(ring.rs_calls) == 1
    assert len(ring.plain_rs_calls) == 1
    assert embed.unreduced_calls == 1

    # 2. CUDA Graph warmup with is_current_stream_capturing() == False:
    #    both must return None without touching the ring or embedding.
    with cg_warmup_ctx("FULL"):
        assert torch.cuda.is_current_stream_capturing() is False
        assert mod.try_run_ring_hop_attention(layer, local_shard, positions) is None
        assert mod.sp_embed_tokens_lossless_rs(embed, ids) is None
    assert len(ring.ag_calls) == 1
    assert len(ring.rs_calls) == 1
    assert len(ring.plain_rs_calls) == 1
    assert embed.unreduced_calls == 1

    # 3. CUDA Graph capture (is_current_stream_capturing() == True):
    #    both must return None without touching the ring or embedding.
    capturing_state["active"] = True
    try:
        assert torch.cuda.is_current_stream_capturing() is True
        assert mod.try_run_ring_hop_attention(layer, local_shard, positions) is None
        assert mod.sp_embed_tokens_lossless_rs(embed, ids) is None
    finally:
        capturing_state["active"] = False
    assert len(ring.ag_calls) == 1
    assert len(ring.rs_calls) == 1
    assert len(ring.plain_rs_calls) == 1
    assert embed.unreduced_calls == 1

    # 4. Eager again after capture ends: both fast paths execute again.
    assert mod.try_run_ring_hop_attention(layer, local_shard, positions) is not None
    assert mod.sp_embed_tokens_lossless_rs(embed, ids) is not None
    assert len(ring.ag_calls) == 2
    assert len(ring.plain_rs_calls) == 2


# ---------------------------------------------------------------------------
# 7. sp_embed_tokens_lossless_rs
# ---------------------------------------------------------------------------


def test_sp_embed_tokens_lossless_rs_and_nccl_fallback(monkeypatch):
    torch.manual_seed(99)
    vocab, hidden = 64, 128
    weight = (torch.randn(vocab, hidden) * 0.5).to(torch.bfloat16)
    embed = _FakeVocabParallelEmbedding(weight, tp_size=4, tp_rank=1)

    # 1. Lossless DMA RS with non-multiple-of-4 token count (verifies SP padding).
    ring = _FakeStreamedRing(world_size=4, rank=1, supports_lossless_rs=True)
    stubs, rec = _build_stubs(monkeypatch, ring=ring)
    mod = _load_ring_hop_module(monkeypatch, stubs=stubs)

    ids = torch.randint(0, vocab, (515,), dtype=torch.long)  # >= 4*128=512, needs pad=1
    out = mod.sp_embed_tokens_lossless_rs(embed, ids)
    assert out is not None
    assert len(ring.plain_rs_calls) == 1
    assert ring.plain_rs_calls[0]["compressed"] is False
    assert ring.plain_rs_calls[0]["shape"] == (516, hidden)
    assert len(rec["nccl_rs_calls"]) == 0
    # Verify exact shard parity with padded unreduced lookup.
    ref = torch.nn.functional.pad(weight[ids % vocab], (0, 0, 0, 1))
    assert torch.equal(out, ref[129:258])

    # 2. Older PCIe DMA runtime lacking compressed= kwarg MUST return None
    #    (never fall through to TP RS router which could run lossy fp4_ring!).
    ring_old = _FakeStreamedRing(world_size=4, rank=1, supports_lossless_rs=False)
    stubs_old, rec_old = _build_stubs(monkeypatch, ring=ring_old)
    mod_old = _load_ring_hop_module(monkeypatch, stubs=stubs_old)
    assert mod_old.sp_embed_tokens_lossless_rs(embed, ids) is None
    assert len(ring_old.plain_rs_calls) == 0
    assert len(rec_old["nccl_rs_calls"]) == 0

    # 3. Pure non-PCIe cluster (ring=None, no pcie router) uses lossless NCCL RS.
    stubs_nccl, rec_nccl = _build_stubs(monkeypatch, ring=None)
    mod_nccl = _load_ring_hop_module(monkeypatch, stubs=stubs_nccl)
    out_nccl = mod_nccl.sp_embed_tokens_lossless_rs(embed, ids)
    assert out_nccl is not None
    assert rec_nccl["nccl_rs_calls"] == [((516, hidden), 0)]
    assert torch.equal(out_nccl, ref[129:258])

    # 4. Env flag off restores 100% baseline (returns None).
    stubs_off, _ = _build_stubs(monkeypatch, ring=ring, ring_hop_enabled=False)
    mod_off = _load_ring_hop_module(monkeypatch, stubs=stubs_off)
    assert mod_off.sp_embed_tokens_lossless_rs(embed, ids) is None

    # 5. Small decode batch (< tp_size * 128) returns None (preserves Lamport AR).
    assert mod.sp_embed_tokens_lossless_rs(embed, torch.arange(32)) is None

    # 6. Capturing returns None.
    stubs_cg, _ = _build_stubs(monkeypatch, ring=ring, capturing=True)
    mod_cg = _load_ring_hop_module(monkeypatch, stubs=stubs_cg)
    assert mod_cg.sp_embed_tokens_lossless_rs(embed, ids) is None

    # 7. CUDA Graph warmup returns None (even when capturing is False).
    stubs_wu, _ = _build_stubs(monkeypatch, ring=ring, capturing=False, warmup=True)
    mod_wu = _load_ring_hop_module(monkeypatch, stubs=stubs_wu)
    assert torch.cuda.is_current_stream_capturing() is False
    assert mod_wu.sp_embed_tokens_lossless_rs(embed, ids) is None


# ---------------------------------------------------------------------------
# 8. PcieDmaRing wrapper methods (supports_lossless_reduce_scatter / streamed)
# ---------------------------------------------------------------------------


def test_pcie_dma_ring_wrapper_methods(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    ns = {
        "torch": torch,
        "Any": Any,
        "_is_stream_capturing": lambda _inp: False,
    }
    supports_lossless = _extract_method(
        "vllm/distributed/device_communicators/pcie_dma_ring.py",
        "PcieDmaRing",
        "supports_lossless_reduce_scatter",
        ns,
    )
    rs_method = _extract_method(
        "vllm/distributed/device_communicators/pcie_dma_ring.py",
        "PcieDmaRing",
        "reduce_scatter",
        ns,
    )
    can_ag = _extract_method(
        "vllm/distributed/device_communicators/pcie_dma_ring.py",
        "PcieDmaRing",
        "can_stream_ring_hop_ag",
        ns,
    )
    can_rs = _extract_method(
        "vllm/distributed/device_communicators/pcie_dma_ring.py",
        "PcieDmaRing",
        "can_stream_ring_hop_rs",
        ns,
    )

    class _RtNew:
        def reduce_scatter(self, inp, *, plan, out, compressed=None):
            return out

        def all_gather_ring_streamed(self, *a, **kw):
            pass

        def reduce_scatter_ring_streamed(self, *a, **kw):
            pass

        def can_stream_flat_ring_ag(self, shard_elems, dtype, *, cols, mxfp8_direct):
            return True

        def can_stream_flat_ring_rs(self, shard_elems, dtype, *, cols, compressed):
            return True

    class _RtOld:
        def reduce_scatter(self, inp, *, plan, out):
            return out

    ran_sharded: list[dict[str, Any]] = []
    obj = types.SimpleNamespace(
        disabled=False,
        runtime=_RtNew(),
        rs_codec="fp4_ring",
        world_size=8,
        device=torch.device("cpu"),
        sharded_min_bytes=1024,
        max_numel=16384 * 7168,
        supports_sharded=lambda inp, total, min_bytes=0: True,
        supports_lossless_reduce_scatter=lambda: supports_lossless(obj),
        _run_sharded=lambda op, inp, out, extra_kwargs=None: (
            ran_sharded.append(extra_kwargs or {}) or out
        ),
    )
    assert supports_lossless(obj) is True
    rs_method(obj, torch.zeros((8, 128), dtype=torch.bfloat16), compressed=False)
    assert ran_sharded == [{"compressed": False}]

    # Old runtime lacking `compressed=` reports False and raises TypeError if forced.
    obj_old = types.SimpleNamespace(
        disabled=False,
        runtime=_RtOld(),
        rs_codec="fp4_ring",
        world_size=8,
        supports_lossless_reduce_scatter=lambda: supports_lossless(obj_old),
        _run_sharded=lambda op, inp, out, extra_kwargs=None: out,
    )
    assert supports_lossless(obj_old) is False
    with pytest.raises(TypeError, match="compressed="):
        rs_method(
            obj_old,
            torch.zeros((8, 128), dtype=torch.bfloat16),
            compressed=False,
        )

    # Streamed capability probes.
    assert can_ag(obj, torch.zeros((1024, 128), dtype=torch.bfloat16)) is True
    assert can_ag(obj, torch.zeros((512, 128), dtype=torch.bfloat16)) is False
    assert can_rs(obj, 1024, 128, dtype=torch.bfloat16) is True
    assert can_rs(obj, 512, 128, dtype=torch.bfloat16) is False


# ---------------------------------------------------------------------------
# 9. MultiHeadLatentAttentionWrapper.forward precomputed kwargs AST check
# ---------------------------------------------------------------------------


def test_mla_forward_signature_has_precomputed_kwargs():
    src = (_VLLM_ROOT / "vllm/model_executor/layers/mla.py").read_text()
    tree = ast.parse(src)
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "MultiHeadLatentAttentionWrapper"
    )
    fwd = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward"
    )
    all_args = [a.arg for a in fwd.args.args] + [a.arg for a in fwd.args.kwonlyargs]
    for required in (
        "precomputed_qkv_lora",
        "precomputed_gate",
        "precomputed_wkv",
        "return_gate_with_skip_o_proj",
    ):
        assert required in all_args


def test_router_curve_respected_for_ag_rs_and_embed(monkeypatch):
    ring = _FakeStreamedRing(world_size=4, rank=0)
    ring.curves = {"all_gather": object(), "reduce_scatter": object()}  # type: ignore[attr-defined]
    stubs, _ = _build_stubs(monkeypatch, ring=ring)
    # Attach an enabled pcie router to comm and stub dma_ring_wins -> False.
    comm = stubs["vllm.distributed"].get_tp_group().device_communicator
    comm.pcie = types.SimpleNamespace(enabled=True)
    pcie_transport_mod = types.ModuleType(
        "vllm.distributed.device_communicators.pcie_transport"
    )
    pcie_transport_mod.TransportContext = types.SimpleNamespace(SM_FREE="sm_free")  # type: ignore[attr-defined]
    pcie_transport_mod.dma_ring_wins = lambda *a, **kw: False  # type: ignore[attr-defined]
    stubs["vllm.distributed.device_communicators.pcie_transport"] = pcie_transport_mod

    mod = _load_ring_hop_module(monkeypatch, stubs=stubs)
    x = torch.zeros((1024, 256), dtype=torch.bfloat16)
    pos = torch.arange(4096)
    layer = types.SimpleNamespace(
        use_sequence_parallel=True, self_attn=_FakeKimiK3DeltaAttention()
    )
    assert mod.try_run_ring_hop_attention(layer, x, pos) is None

    embed = _FakeVocabParallelEmbedding(
        torch.zeros((64, 128), dtype=torch.bfloat16), tp_size=4, tp_rank=0
    )
    assert mod.sp_embed_tokens_lossless_rs(embed, torch.arange(512)) is None
    assert embed.unreduced_calls == 0


# ---------------------------------------------------------------------------
# 10. Wave 17B-2: Non-cyclic 2D KDA MXFP8 & DSA dual FP4->(MXFP8+BF16)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("rank", "pad_rows"), [(3, 0), (7, 5)])
def test_kda_ring_hop_noncyclic_2d_mxfp8(monkeypatch, rank: int, pad_rows: int):
    """KDA always allocates non-cyclic 2D (gathered rows, hidden) MXFP8 staging
    (zero 3D cyclic AG buffers / zero reverse compute->ring event waits)."""
    torch.manual_seed(17)
    world = 8
    shard_rows = 1024
    gathered_rows = world * shard_rows
    # `pad_rows` SP padding rows end the last rank's shard (rank 7).
    full_m = gathered_rows - pad_rows
    hidden = 256
    local_proj = 256
    head_dim = 128
    local_heads = 2
    in_proj_pad = 14
    in_proj_w_dim = 4 * local_proj + head_dim + local_heads + in_proj_pad

    gathered_hidden = (torch.randn(gathered_rows, hidden) * 0.25).to(torch.bfloat16)
    full_hidden = gathered_hidden[:full_m]
    local_shard = gathered_hidden[
        rank * shard_rows : (rank + 1) * shard_rows
    ].contiguous()
    positions = torch.arange(full_m, dtype=torch.long)

    w_in = (torch.randn(in_proj_w_dim, hidden) * 0.05).to(torch.bfloat16)
    w_fb = (torch.randn(local_proj, head_dim) * 0.05).to(torch.bfloat16)
    w_o = (torch.randn(hidden, local_proj) * 0.05).to(torch.bfloat16)
    o_norm_w = (torch.randn(head_dim) * 0.1 + 1.0).to(torch.bfloat16)

    ring = _FakeStreamedRing(
        world_size=world,
        rank=rank,
        all_shards=gathered_hidden,
        allow_mxfp8_direct=True,
        allow_mxfp8_bf16_dual=True,
    )
    stubs, _ = _build_stubs(monkeypatch, ring=ring, dsa_ag_direct_mxfp8=True)
    mod = _load_ring_hop_module(monkeypatch, stubs=stubs)

    captured_proj: list[torch.Tensor] = []

    class _MockKDA(_FakeKimiK3DeltaAttention):
        def __init__(self):
            self.hidden_size = hidden
            self.local_projection_size = local_proj
            self.head_dim = head_dim
            self.local_num_heads = local_heads
            self.in_proj_padding = in_proj_pad
            self.gemm_rs_ar = None
            self._can_fuse_in_proj_mxfp8 = True
            self._can_fuse_o_norm_o_proj_mxfp8 = True
            self.in_proj_qkvgfab = _FakeLinear(w_in)
            self.f_b_proj = _FakeLinear(w_fb, unquant=True)
            self.o_proj = _FakeLinear(w_o, reduce_results=False)
            self.o_norm = types.SimpleNamespace(
                weight=o_norm_w, eps=1e-5, activation="sigmoid"
            )

        def forward_preprojected_core(self, projected_qkvgfab, g1_flat, *, skip_o_norm):
            captured_proj.append(projected_qkvgfab.clone())
            q_part = projected_qkvgfab[:, :local_proj]
            g_part = projected_qkvgfab[:, 3 * local_proj : 4 * local_proj]
            return (
                (q_part + g1_flat).reshape(1, full_m, local_heads, head_dim),
                g_part.reshape(full_m, local_heads, head_dim),
                full_m,
            )

    layer = types.SimpleNamespace(use_sequence_parallel=True, self_attn=_MockKDA())
    actual = mod.try_run_ring_hop_attention(layer, local_shard, positions)
    assert actual is not None
    assert len(ring.ag_calls) == 1
    assert ring.ag_calls[0]["mxfp8_direct"] is True
    assert ring.ag_calls[0]["mxfp8_codes_shape"] == (gathered_rows, hidden)
    assert ring.ag_calls[0]["bf16_out_shape"] is None
    ref_proj = torch.mm(
        full_hidden.to(torch.float8_e4m3fn).to(torch.bfloat16), w_in.t()
    )
    assert torch.equal(captured_proj[0], ref_proj)


@pytest.mark.parametrize("has_gate", [True, False])
@pytest.mark.parametrize("is_sparse", [True, False])
@pytest.mark.parametrize(("rank", "pad_rows"), [(2, 0), (7, 5)])
def test_dsa_ring_hop_dual_fp4_mxfp8_bf16_zero_quant_launch(
    monkeypatch, has_gate: bool, is_sparse: bool, rank: int, pad_rows: int
):
    """DSA uses single-pass dual FP4->(MXFP8+BF16) with non-cyclic 2D staging
    when wkv_index runs, or pure non-cyclic 2D MXFP8 direct when non-sparse,
    with 0 quantize_mxfp8 calls and a 2-byte zero-initialized hidden proxy."""
    torch.manual_seed(171)
    world = 8
    shard_rows = 1024
    gathered_rows = world * shard_rows
    # `pad_rows` SP padding rows end the last rank's shard (rank 7).
    full_m = gathered_rows - pad_rows
    hidden = 256
    q_lora, kv_lora, rope_dim = 128, 64, 32
    qkv_dim = q_lora + kv_lora + rope_dim
    num_heads, v_dim = 2, 128
    gate_dim = num_heads * v_dim
    wkv_dim = 64

    gathered_hidden = (torch.randn(gathered_rows, hidden) * 0.25).to(torch.bfloat16)
    full_hidden = gathered_hidden[:full_m]
    local_shard = gathered_hidden[
        rank * shard_rows : (rank + 1) * shard_rows
    ].contiguous()
    positions = torch.arange(full_m, dtype=torch.long)

    w_qkv = (torch.randn(qkv_dim, hidden) * 0.05).to(torch.bfloat16)
    w_g = (torch.randn(gate_dim, hidden) * 0.05).to(torch.bfloat16)
    w_wkv = (torch.randn(wkv_dim, hidden) * 0.05).to(torch.bfloat16)
    w_o = (torch.randn(hidden, gate_dim) * 0.05).to(torch.bfloat16)

    ring = _FakeStreamedRing(
        world_size=world,
        rank=rank,
        all_shards=gathered_hidden,
        allow_mxfp8_direct=True,
        allow_mxfp8_bf16_dual=True,
    )
    stubs, rec = _build_stubs(monkeypatch, ring=ring, dsa_ag_direct_mxfp8=True)
    mod = _load_ring_hop_module(monkeypatch, stubs=stubs)

    captured_mla: dict[str, Any] = {}

    class _MockMLA:
        def __init__(self):
            self.q_lora_rank = q_lora
            self.kv_lora_rank = kv_lora
            self.qk_rope_head_dim = rope_dim
            self.num_heads = num_heads
            self.v_head_dim = v_dim
            self.fused_qkv_a_proj = _FakeLinear(w_qkv)
            self.g_proj = _FakeLinear(w_g) if has_gate else None
            self.o_proj = _FakeLinear(w_o, reduce_results=False)
            self.indexer = (
                types.SimpleNamespace(wkv_index=_FakeLinear(w_wkv, unquant=True))
                if is_sparse
                else None
            )
            self.is_sparse = is_sparse
            self.skip_topk = False
            self._can_share_qkv_g_mxfp8_input = has_gate or (not is_sparse)
            self._can_fuse_wkv_index_mxfp8_input = is_sparse
            self._can_fuse_gate_o_proj_mxfp8 = has_gate

        def __call__(
            self,
            pos,
            h,
            *,
            skip_o_proj=False,
            precomputed_qkv_lora=None,
            precomputed_gate=None,
            precomputed_wkv=None,
            return_gate_with_skip_o_proj=False,
        ):
            captured_mla["hidden_shape"] = tuple(h.shape)
            captured_mla["hidden_storage_bytes"] = h.untyped_storage().nbytes()
            captured_mla["hidden_proxy"] = h.clone()
            captured_mla["precomputed_qkv_lora"] = precomputed_qkv_lora.clone()
            captured_mla["precomputed_gate"] = (
                None if precomputed_gate is None else precomputed_gate.clone()
            )
            captured_mla["precomputed_wkv"] = (
                None if precomputed_wkv is None else precomputed_wkv.clone()
            )
            attn_out = torch.cat(
                [precomputed_qkv_lora[:, :q_lora], precomputed_qkv_lora[:, :q_lora]],
                dim=-1,
            ).contiguous()
            return attn_out, precomputed_gate

    class _MockDSA(_FakeKimiK3DSAAttention):
        def __init__(self):
            self.hidden_size = hidden
            self._packed = None
            self.mla_attn = _MockMLA()

    layer = types.SimpleNamespace(use_sequence_parallel=True, self_attn=_MockDSA())
    actual = mod.try_run_ring_hop_attention(layer, local_shard, positions)
    assert actual is not None

    # Verify direct FP4->MXFP8 (non-cyclic 2D) and ZERO separate quant launches.
    assert len(ring.ag_calls) == 1
    assert ring.ag_calls[0]["mxfp8_direct"] is True
    assert ring.ag_calls[0]["mxfp8_codes_shape"] == (gathered_rows, hidden)
    if is_sparse:
        assert ring.ag_calls[0]["bf16_out_shape"] == (gathered_rows, hidden)
    else:
        assert ring.ag_calls[0]["bf16_out_shape"] is None
    assert not any(c["op"] == "quant" for c in rec["mxfp8_act_calls"])
    # Verify MLA received zero-initialized 2-byte metadata proxy instead of full ag_buf.
    assert captured_mla["hidden_shape"] == (full_m, hidden)
    assert captured_mla["hidden_storage_bytes"] <= 16
    assert bool((captured_mla["hidden_proxy"] == 0).all().item())

    # Bit-exact parity against reference.
    ref_mxfp8 = full_hidden.to(torch.float8_e4m3fn).to(torch.bfloat16)
    ref_qkv = torch.mm(ref_mxfp8, w_qkv.t())
    assert torch.equal(captured_mla["precomputed_qkv_lora"], ref_qkv)
    if is_sparse:
        assert torch.equal(
            captured_mla["precomputed_wkv"], torch.mm(full_hidden, w_wkv.t())
        )
    else:
        assert captured_mla["precomputed_wkv"] is None
    ref_attn = torch.cat([ref_qkv[:, :q_lora], ref_qkv[:, :q_lora]], dim=-1)
    if has_gate:
        ref_gate = torch.mm(ref_mxfp8, w_g.t())
        assert torch.equal(captured_mla["precomputed_gate"], ref_gate)
        gated = (ref_attn.float() * torch.sigmoid(ref_gate.float())).to(torch.bfloat16)
        ref_full_o = torch.mm(gated.to(torch.float8_e4m3fn).to(torch.bfloat16), w_o.t())
    else:
        ref_full_o = torch.mm(ref_attn, w_o.t())
    ref_full_o = _pad_sp_rows(ref_full_o, gathered_rows)
    assert torch.equal(actual, ref_full_o[rank * shard_rows : (rank + 1) * shard_rows])


def test_pcie_dma_ring_dual_capability_detection_backward_compat(monkeypatch):
    """PcieDmaRing detects Wave 17B-2 dual AG support and degrades on old runtimes."""
    ns: dict[str, Any] = {
        "torch": torch,
        "Any": Any,
        "_is_stream_capturing": lambda _t: False,
    }
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    supports_dual = _extract_method(
        "vllm/distributed/device_communicators/pcie_dma_ring.py",
        "PcieDmaRing",
        "supports_streamed_ag_mxfp8_bf16_dual",
        ns,
    )
    can_ag = _extract_method(
        "vllm/distributed/device_communicators/pcie_dma_ring.py",
        "PcieDmaRing",
        "can_stream_ring_hop_ag",
        ns,
    )

    class _RtDual:
        def can_stream_flat_ring_ag(
            self, shard_elems, dtype, *, cols, mxfp8_direct=False, mxfp8_bf16_dual=False
        ):
            return bool(mxfp8_bf16_dual or mxfp8_direct)

        def all_gather_ring_streamed(
            self,
            inp,
            *,
            plan,
            on_chunk_ready,
            comm_stream=None,
            out=None,
            mxfp8_codes=None,
            mxfp8_scales=None,
            bf16_out=None,
            compressed=None,
        ):
            pass

    class _RtOld:
        def can_stream_flat_ring_ag(
            self, shard_elems, dtype, *, cols, mxfp8_direct=False
        ):
            return True

        def all_gather_ring_streamed(
            self,
            inp,
            *,
            plan,
            on_chunk_ready,
            comm_stream=None,
            out=None,
            mxfp8_codes=None,
            mxfp8_scales=None,
            compressed=None,
        ):
            pass

    obj_dual = types.SimpleNamespace(
        disabled=False,
        runtime=_RtDual(),
        world_size=8,
        sharded_min_bytes=1024,
        supports_sharded=lambda inp, total, min_bytes=0: True,
        supports_streamed_ag_mxfp8_bf16_dual=lambda: supports_dual(obj_dual),
    )
    obj_old = types.SimpleNamespace(
        disabled=False,
        runtime=_RtOld(),
        world_size=8,
        sharded_min_bytes=1024,
        supports_sharded=lambda inp, total, min_bytes=0: True,
        supports_streamed_ag_mxfp8_bf16_dual=lambda: supports_dual(obj_old),
    )
    x = torch.zeros((1024, 256), dtype=torch.bfloat16)
    assert supports_dual(obj_dual) is True
    assert can_ag(obj_dual, x, mxfp8_direct=True, mxfp8_bf16_dual=True) is True
    assert supports_dual(obj_old) is False
    assert can_ag(obj_old, x, mxfp8_direct=True, mxfp8_bf16_dual=True) is False
    assert can_ag(obj_old, x, mxfp8_direct=True) is True

    # Verify VLLM_KIMI_K3_DSA_AG_DIRECT_MXFP8 env var & compile factor default=False.
    envs_mod, cf_mod = _load_envs_and_compile_factors()
    monkeypatch.delenv("VLLM_KIMI_K3_DSA_AG_DIRECT_MXFP8", raising=False)
    assert envs_mod.VLLM_KIMI_K3_DSA_AG_DIRECT_MXFP8 is False
    monkeypatch.setenv("VLLM_KIMI_K3_DSA_AG_DIRECT_MXFP8", "1")
    assert envs_mod.VLLM_KIMI_K3_DSA_AG_DIRECT_MXFP8 is True
    assert "VLLM_KIMI_K3_DSA_AG_DIRECT_MXFP8" in cf_mod.COMPILE_FACTORS

    # Verify cyclic AG MXFP8 is unconditionally disabled on PcieDmaRing.
    supports_cyclic = _extract_method(
        "vllm/distributed/device_communicators/pcie_dma_ring.py",
        "PcieDmaRing",
        "supports_streamed_ag_cyclic_mxfp8",
        ns,
    )
    obj_dual.runtime.supports_streamed_ag_cyclic_mxfp8 = lambda: True
    assert supports_cyclic(obj_dual) is False
    obj_dual.runtime.supports_streamed_ag_cyclic_mxfp8 = lambda: False
    assert supports_cyclic(obj_dual) is False
