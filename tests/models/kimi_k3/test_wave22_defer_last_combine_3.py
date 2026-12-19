# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU/mock unit tests for ``VLLM_KIMI_K3_DEFER_LAST_COMBINE=3``.

Validates:
1. Opt-in env ``VLLM_KIMI_K3_DEFER_LAST_COMBINE`` levels 0/1/2/3 registration,
   ``_enable_kimi_defer_last_combine`` gating, ``KimiK3DeltaAttention`` weight
   fusion opt-in, and ``#67`` Rule #3 ``in_cudagraph_capture_or_warmup()``
   guards (no bare ``is_current_stream_capturing`` in new eager paths).
2. ``attn_res_with_mxfp8(..., out=...)`` direct-out slice parity.
3. KDA + SP ``RING_HOP_OVERLAP=1`` Level 3 vs Level 2:
   - NaN-poisoned ``delta[ready_rows:]`` race detection
   - Call-order proof: ``attn_res[:ready]`` + ``in_proj_qkvgfab[:ready]`` +
     ``f_b_proj[:ready]`` execute BEFORE ``wait_pending_chunk_combine()``
   - Local hop skips precomputed rows (both 128-aligned 2-chunk ``1024`` and
     non-128-aligned 3-chunk ``1376``) + SP padding on last rank
   - ``ATTN_RES_MXFP8_FUSE`` 0 and 1, exact 0.0 max abs diff vs Level 2
4. DSA + SP ``RING_HOP_OVERLAP=1`` Level 3 vs Level 2:
   - NaN-poisoned ``delta[ready_rows:]`` race detection
   - Call-order proof: ``attn_res[:ready]`` + ``wkv_index[:ready]`` +
     ``fused_qkv_a_proj[:ready]`` + ``g_proj[:ready]`` +
     ``fused_q_kv_rmsnorm[:ready]`` + ``q_b_proj[:ready]`` +
     ``indexer.wq_index[:ready]`` execute BEFORE ``wait_pending_chunk_combine()``
   - Real ``MultiHeadLatentAttentionWrapper.forward`` + ``project_q_prep_slice``
     + ``KimiK3DSAIndexer.forward`` across DCP local slice, full rows,
     non-contiguous tensor rows, ``dcp_q_replicate=False/True``,
     dual FP4->MXFP8+BF16 vs BF16 AG, 2-chunk & 3-chunk, SP padding
   - Exact 0.0 max abs diff vs Level 2
5. Non-ring-hop SP (``RING_HOP_OVERLAP=0``) and non-SP (``TP=1``) Level 3 for
   both KDA and DSA (zero extra collectives, call-order + exact 0.0 parity).
6. Fallbacks & safety: short-head/short-tail/single-chunk, unsupported
   ``self_attn`` fallback to Level 2, ``in_cudagraph_capture_or_warmup()``
   bypass (warmup=True AND capturing=True), Phase-3A OOM/exception comm-only
   abort + ``_RING_HOP_ACTIVE_DEVICES`` cleanup, and final-layer flush.
"""

from __future__ import annotations

import ast
import importlib.util
import os
import sys
import threading
import types
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import pytest
import torch

_VLLM_ROOT = Path(__file__).resolve().parents[3]


class _FakeCompilationMode(Enum):
    NONE = 0
    VLLM_COMPILE = 3


class _FakeCUDAGraphMode(Enum):
    NONE = 0
    PIECEWISE = 1
    FULL = 2
    FULL_DECODE_ONLY = 3


def _extract_top_level(rel_path: str, names: tuple[str, ...], ns: dict[str, Any]):
    src_path = _VLLM_ROOT / rel_path
    src = src_path.read_text()
    tree = ast.parse(src, filename=str(src_path))
    wanted = set(names)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted:
            snippet = ast.get_source_segment(src, node)
            assert snippet is not None
            exec(compile(snippet, str(src_path), "exec"), ns)
    return {name: ns[name] for name in names}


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


@dataclass(slots=True)
class _PendingChunkCombine:
    tensor_data_ptr: int
    ready_rows: int
    done_event: Any
    keepalive: tuple[Any, ...]


class _FakeQuantizedActivation:
    def __init__(self, data, scale, orig_dtype, orig_shape, quant_key):
        self.data = data
        self.scale = scale
        self.orig_dtype = orig_dtype
        self.orig_shape = orig_shape
        self.quant_key = quant_key


class _FakeUnquantizedLinearMethod:
    pass


class _FakeKimiK3DeltaAttention:
    pass


class _FakeKimiK3DSAAttention:
    pass


class _RecordingLinear(torch.nn.Module):
    """Exact BF16/FP8-stub linear that records `(name, rows)` into `timeline`."""

    def __init__(
        self,
        weight: torch.Tensor,
        *,
        name: str,
        timeline: list[tuple[str, int]],
        unquant: bool = False,
        reduce_results: bool = False,
        gather_output: bool = False,
        group_size: int = 1,
        fail_on_call: int | None = None,
    ):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.name = name
        self.timeline = timeline
        self.quant_method = _FakeUnquantizedLinearMethod() if unquant else object()
        self.reduce_results = reduce_results
        self.gather_output = gather_output
        self.bias = None
        self.requires_unquantized_input = False
        self.b12x_mxfp8_packed_weight = None
        self.output_size_per_partition = int(weight.shape[0])
        self.group_size = group_size
        self.qrep_active = group_size > 1
        self.fail_on_call = fail_on_call
        self.calls: list[int] = []

    def _local_view(self, out: torch.Tensor) -> torch.Tensor:
        if self.group_size == 1:
            return out
        n = out.shape[-2] // self.group_size
        return out[..., :n, :].contiguous()

    def forward(self, x):
        rows = int(
            x.data.shape[0] if isinstance(x, _FakeQuantizedActivation) else x.shape[0]
        )
        self.calls.append(rows)
        self.timeline.append((self.name, rows))
        if self.fail_on_call is not None and len(self.calls) == self.fail_on_call:
            raise RuntimeError(f"injected failure in {self.name}")
        if isinstance(x, _FakeQuantizedActivation):
            x_bf16 = x.data.to(torch.bfloat16)
            return (torch.mm(x_bf16, self.weight.t()), None)
        return (torch.mm(x, self.weight.t()), None)


class _SimpleRMSNorm(torch.nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float = 1e-6):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (xf * rstd * self.weight.float()).to(x.dtype)


def _reference_fused_q_kv_rmsnorm(
    qr: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    kv_weight: torch.Tensor,
    eps: float,
    *,
    qr_out: torch.Tensor | None = None,
    kv_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    def _rmsnorm(t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        tf = t.float()
        rstd = torch.rsqrt(tf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (tf * rstd * w.float()).to(t.dtype)

    q_res = _rmsnorm(qr, q_weight)
    kv_res = _rmsnorm(kv, kv_weight)
    if qr_out is not None:
        qr_out.copy_(q_res)
        q_res = qr_out
    if kv_out is not None:
        kv_out.copy_(kv_res)
        kv_res = kv_out
    return q_res, kv_res


def _reference_attn_res(
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor | None,
    num_blocks: int,
    block_write_idx: int,
    eps: float,
    output_norm_eps: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    updated = prefix.float()
    if delta is not None:
        assert not torch.isnan(delta).any(), "NaN race: read unready delta tail!"
        updated = (updated + delta.float()).to(prefix.dtype).float()
        prefix.copy_(updated.to(prefix.dtype))
    if block_write_idx >= 0:
        blocks[:, block_write_idx, :].copy_(updated.to(blocks.dtype))
    if num_blocks == 0:
        mixed = updated
    else:
        w = norm_weight.float() * qk_weight.float()
        sources = [blocks[:, b, :].float() for b in range(num_blocks)] + [updated]
        logits = []
        for s in sources:
            rstd = torch.rsqrt(s.pow(2).mean(dim=-1, keepdim=True) + eps)
            logits.append(((s * rstd) * w).sum(dim=-1, keepdim=True))
        weights = torch.softmax(torch.cat(logits, dim=-1), dim=-1)
        mixed = sum(weights[:, i : i + 1] * s for i, s in enumerate(sources))
    if output_norm_weight is not None:
        rstd = torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + output_norm_eps)
        mixed = (mixed * rstd) * output_norm_weight.float()
    res = mixed.to(prefix.dtype)
    if out is not None:
        assert out.shape == res.shape
        out.copy_(res)
        return out
    return res


def _make_pending_runtime():
    tls = threading.local()

    def has_pending() -> bool:
        return getattr(tls, "pending", None) is not None

    def wait_pending(pending: _PendingChunkCombine) -> None:
        ev = pending.done_event
        if ev is None:
            return
        wait_fn = getattr(ev, "wait", None)
        if callable(wait_fn):
            wait_fn()

    def flush_pending() -> None:
        pending = getattr(tls, "pending", None)
        if pending is None:
            return
        tls.pending = None
        wait_pending(pending)

    def abort_pending() -> None:
        pending = getattr(tls, "pending", None)
        if pending is None:
            return
        tls.pending = None
        ev = pending.done_event
        abort_fn = getattr(ev, "abort_wait", None)
        if callable(abort_fn):
            abort_fn()
        else:
            wait_pending(pending)

    def register_pending(pending: _PendingChunkCombine) -> None:
        flush_pending()
        tls.pending = pending

    def pop_pending(tensor: torch.Tensor) -> _PendingChunkCombine | None:
        pending = getattr(tls, "pending", None)
        if pending is None:
            return None
        tls.pending = None
        if tensor.data_ptr() == pending.tensor_data_ptr:
            return pending
        wait_pending(pending)
        return None

    return types.SimpleNamespace(
        tls=tls,
        PendingChunkCombine=_PendingChunkCombine,
        has_pending_chunk_combine=has_pending,
        wait_pending_chunk_combine=wait_pending,
        flush_pending_chunk_combine=flush_pending,
        abort_pending_chunk_combine=abort_pending,
        register_pending_chunk_combine=register_pending,
        pop_pending_chunk_combine=pop_pending,
    )


class _FakeStreamedRing:
    """Simulated multi-rank PCIe DMA ring using live local `inp` for `owner==rank`
    and pre-populated peer shards for `owner!=rank`."""

    def __init__(
        self,
        *,
        world_size: int,
        rank: int,
        peer_shards: torch.Tensor,
        timeline: list[tuple[str, int]],
        allow_mxfp8_direct: bool = True,
        allow_mxfp8_bf16_dual: bool = False,
        allow_stream_ag: bool = True,
        allow_stream_rs: bool = True,
    ):
        self.world_size = world_size
        self.rank = rank
        self.peer_shards = peer_shards
        self.timeline = timeline
        self.allow_mxfp8_direct = allow_mxfp8_direct
        self.allow_mxfp8_bf16_dual = allow_mxfp8_bf16_dual
        self.allow_stream_ag = allow_stream_ag
        self.allow_stream_rs = allow_stream_rs
        self.sharded_min_bytes = 1
        self.disabled = False
        self.ag_calls: list[dict[str, Any]] = []
        self.rs_calls: list[dict[str, Any]] = []

    def supports_streamed_ag_mxfp8_bf16_dual(self) -> bool:
        return self.allow_mxfp8_bf16_dual

    def supports_sharded(self, inp, total_numel, *, min_bytes=0) -> bool:
        return inp.numel() * 2 >= min_bytes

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
        assert not torch.isnan(inp).any(), "NaN in all_gather_ring_streamed input!"
        self.timeline.append(("all_gather_ring_streamed", int(inp.shape[0])))
        mxfp8_direct = mxfp8_codes is not None
        self.ag_calls.append({"mxfp8_direct": mxfp8_direct, "owners": []})
        shard_rows = int(inp.shape[0])
        for hop in range(self.world_size):
            owner = (self.rank - hop) % self.world_size
            self.ag_calls[-1]["owners"].append(owner)
            r0 = owner * shard_rows
            r1 = r0 + shard_rows
            shard_val = inp if owner == self.rank else self.peer_shards[r0:r1]
            if mxfp8_direct:
                assert mxfp8_codes is not None and mxfp8_scales is not None
                mxfp8_codes[r0:r1].copy_(shard_val.to(torch.float8_e4m3fn))
                if bf16_out is not None:
                    bf16_out[r0:r1].copy_(shard_val)
                    on_chunk_ready(
                        owner, mxfp8_codes[r0:r1], mxfp8_scales[owner], bf16_out[r0:r1]
                    )
                else:
                    on_chunk_ready(owner, mxfp8_codes[r0:r1], mxfp8_scales[owner])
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
        self.timeline.append(("reduce_scatter_ring_streamed", int(out.shape[0])))
        num_slots = min(3, self.world_size)
        if slot_bufs is None:
            slot_bufs = torch.empty(
                (num_slots, *out.shape), dtype=out.dtype, device=out.device
            )
        order = [(self.rank - 1 - s) % self.world_size for s in range(self.world_size)]
        self.rs_calls.append({"order": list(order)})
        produced: dict[int, torch.Tensor] = {}
        for idx, chunk_idx in enumerate(order):
            slot = idx % num_slots
            produce_chunk(chunk_idx, slot_bufs[slot])
            produced[chunk_idx] = slot_bufs[slot].clone()
        out.copy_(produced[self.rank])
        return out


def _load_ring_hop_with_stubs(
    monkeypatch,
    *,
    ring: _FakeStreamedRing | None,
    tp_size: int = 4,
    tp_rank: int = 1,
    ring_hop_enabled: bool = True,
    dsa_ag_direct_mxfp8: bool = False,
    attn_res_mxfp8_fuse: bool = False,
    prefill_quant_fusion: bool = True,
    batch_invariant: bool = False,
    capturing: bool = False,
    warmup: bool = False,
    timeline: list[tuple[str, int]] | None = None,
):
    tl = timeline if timeline is not None else []
    envs_mod = types.ModuleType("vllm.envs")
    envs_mod.VLLM_KIMI_K3_RING_HOP_OVERLAP = ring_hop_enabled  # type: ignore[attr-defined]
    envs_mod.VLLM_KIMI_K3_DSA_AG_DIRECT_MXFP8 = dsa_ag_direct_mxfp8  # type: ignore[attr-defined]
    envs_mod.VLLM_KIMI_K3_ATTN_RES_MXFP8_FUSE = attn_res_mxfp8_fuse  # type: ignore[attr-defined]
    envs_mod.VLLM_PREFILL_QUANT_FUSION = prefill_quant_fusion  # type: ignore[attr-defined]
    envs_mod.VLLM_BATCH_INVARIANT = batch_invariant  # type: ignore[attr-defined]

    vllm_pkg = types.ModuleType("vllm")
    vllm_pkg.envs = envs_mod  # type: ignore[attr-defined]

    dist_mod = types.ModuleType("vllm.distributed")
    dist_mod.__path__ = []  # type: ignore[attr-defined]
    comm = types.SimpleNamespace(pcie_dma_ring=ring)
    dist_mod.get_tp_group = lambda: types.SimpleNamespace(  # type: ignore[attr-defined]
        device_communicator=comm,
        world_size=tp_size,
        rank_in_group=tp_rank,
    )
    dist_mod.tensor_model_parallel_reduce_scatter = lambda x, dim=0: x  # type: ignore[attr-defined]

    dev_comm_pkg = types.ModuleType("vllm.distributed.device_communicators")
    dev_comm_pkg.__path__ = []  # type: ignore[attr-defined]
    pcie_transport_mod = types.ModuleType(
        "vllm.distributed.device_communicators.pcie_transport"
    )
    pcie_transport_mod.TransportContext = types.SimpleNamespace(SM_FREE="sm_free")  # type: ignore[attr-defined]
    pcie_transport_mod.dma_ring_wins = lambda *a, **kw: True  # type: ignore[attr-defined]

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
    embed_mod.VocabParallelEmbedding = type("_FakeEmbed", (), {})  # type: ignore[attr-defined]

    sp_rs_calls: list[tuple[int, ...]] = []
    sp_mod = types.ModuleType("vllm.models.common.ops.sequence_parallel")

    def _sp_rs(x: torch.Tensor) -> torch.Tensor:
        sp_rs_calls.append(tuple(x.shape))
        tl.append(("sp_reduce_scatter", int(x.shape[0])))
        pad = (-x.shape[0]) % tp_size
        if pad:
            x = torch.nn.functional.pad(x, (0, 0, 0, pad))
        chunk = x.shape[0] // tp_size
        return x[tp_rank * chunk : (tp_rank + 1) * chunk].clone()

    sp_mod.sp_reduce_scatter = _sp_rs  # type: ignore[attr-defined]

    ubatch_mod = types.ModuleType("vllm.v1.worker.ubatching")
    ubatch_mod.dbo_enabled = lambda _kind=None: False  # type: ignore[attr-defined]

    kda_mod = types.ModuleType("vllm.models.kimi_k3.nvidia.kda")
    kda_mod.KimiK3DeltaAttention = _FakeKimiK3DeltaAttention  # type: ignore[attr-defined]

    dsa_mod = types.ModuleType("vllm.models.kimi_k3.nvidia.dsa")
    dsa_mod.KimiK3DSAAttention = _FakeKimiK3DSAAttention  # type: ignore[attr-defined]

    decode_gemv_mod = types.ModuleType("vllm.model_executor.kernels.linear.decode_gemv")
    decode_gemv_mod.SM12X_DECODE_GEMV = types.SimpleNamespace(max_rows=128)  # type: ignore[attr-defined]

    b12x_mod = types.ModuleType("vllm.model_executor.kernels.linear.mxfp8.b12x")
    b12x_calls: list[tuple[str, int]] = []

    def _fake_prequant_out(linear, q_act, out, bias=None) -> bool:
        rows = int(q_act.data.shape[0])
        b12x_calls.append((getattr(linear, "name", "linear"), rows))
        tl.append((f"{getattr(linear, 'name', 'linear')}_mxfp8_out", rows))
        if getattr(linear, "fail_on_call", None) is not None:
            linear.calls.append(rows)
            if len(linear.calls) == linear.fail_on_call:
                raise RuntimeError(f"injected failure in {linear.name}")
        else:
            linear.calls.append(rows)
        out.copy_(torch.mm(q_act.data.to(torch.bfloat16), linear.weight.t()))
        return True

    b12x_mod.run_b12x_mxfp8_prequantized_out = _fake_prequant_out  # type: ignore[attr-defined]
    b12x_mod.apply_cublas_mxfp8_packed_linear_out = (  # type: ignore[attr-defined]
        lambda linear, x, out, **kw: False
    )

    mxfp8_act_mod = types.ModuleType(
        "vllm.model_executor.layers.quantization.utils.mxfp8_activation"
    )

    def _fake_quant_rows(x: torch.Tensor):
        tl.append(("quant_mxfp8", int(x.shape[0])))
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
    mxfp8_act_mod.is_gate_sigmoid_mul_mxfp8_swizzled_warmed = (  # type: ignore[attr-defined]
        lambda *a, **kw: True
    )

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
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)

    path = _VLLM_ROOT / "vllm/models/kimi_k3/nvidia/ring_hop_overlap.py"
    spec = importlib.util.spec_from_file_location(
        "vllm_wave22_ring_hop_under_test", path
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, envs_mod, {"b12x_calls": b12x_calls, "sp_rs_calls": sp_rs_calls}


def _extract_decoder_defer3(
    ring_mod: Any,
    rt: Any,
    envs_mod: Any,
    *,
    timeline: list[tuple[str, int]],
    sp_all_gather_fn: Any,
    sp_reduce_scatter_fn: Any,
    in_cg_or_warmup: bool = False,
    in_piecewise_cg: bool = False,
    uses_sm100_native: bool = False,
):
    def _attn_res_logged(*args, **kwargs):
        rows = int(args[0].shape[0])
        timeline.append(("attn_res", rows))
        return _reference_attn_res(*args, **kwargs)

    def _attn_res_with_mxfp8_logged(*args, out=None, **kwargs):
        rows = int(args[0].shape[0])
        timeline.append(("attn_res_mxfp8", rows))
        res = _reference_attn_res(*args, out=out, **kwargs)
        q_act = _FakeQuantizedActivation(
            data=res.to(torch.float8_e4m3fn),
            scale=torch.zeros(1, dtype=torch.uint8),
            orig_dtype=res.dtype,
            orig_shape=res.shape,
            quant_key="mxfp8_dynamic",
        )
        return res, q_act

    ns: dict[str, Any] = {
        "torch": torch,
        "Any": Any,
        "envs": envs_mod,
        "QuantizedActivation": _FakeQuantizedActivation,
        "has_pending_chunk_combine": rt.has_pending_chunk_combine,
        "pop_pending_chunk_combine": rt.pop_pending_chunk_combine,
        "wait_pending_chunk_combine": rt.wait_pending_chunk_combine,
        "flush_pending_chunk_combine": rt.flush_pending_chunk_combine,
        "uses_native_sm100_attn_res": lambda *a, **kw: uses_sm100_native,
        "in_piecewise_cudagraph": lambda: in_piecewise_cg,
        "in_cudagraph_capture_warmup": lambda: in_cg_or_warmup,
        "in_cudagraph_capture_or_warmup": lambda: in_cg_or_warmup,
        "attn_res": _attn_res_logged,
        "attn_res_with_mxfp8": _attn_res_with_mxfp8_logged,
        "try_run_ring_hop_attention_with_deferred_combine": (
            ring_mod.try_run_ring_hop_attention_with_deferred_combine
        ),
        "try_run_eager_attention_with_deferred_combine": (
            ring_mod.try_run_eager_attention_with_deferred_combine
        ),
        "try_run_ring_hop_attention": ring_mod.try_run_ring_hop_attention,
        "sp_all_gather": sp_all_gather_fn,
        "sp_reduce_scatter": sp_reduce_scatter_fn,
    }
    _extract_top_level(
        "vllm/models/kimi_k3/nvidia/model.py",
        ("_abort_pending_combine_comm_only", "_attn_res_with_pending_combine"),
        ns,
    )
    fn_defer3 = _extract_method(
        "vllm/models/kimi_k3/nvidia/model.py",
        "KimiDecoderLayer",
        "_try_pre_attn_and_attention_defer3",
        ns,
    )
    fn_pre_norm = _extract_method(
        "vllm/models/kimi_k3/nvidia/model.py",
        "KimiDecoderLayer",
        "_pre_attn_norm",
        ns,
    )
    return fn_defer3, fn_pre_norm, ns["_attn_res_with_pending_combine"]


def _build_real_mla_wrapper(
    *,
    hidden_size: int,
    q_lora_rank: int,
    kv_lora_rank: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    v_head_dim: int,
    num_heads: int,
    index_num_heads: int,
    index_head_dim: int,
    dcp_q_replicate: bool,
    group_size: int,
    indexer_rows: slice | torch.Tensor | None,
    timeline: list[tuple[str, int]],
    envs_mod: Any,
    use_shared_mxfp8: bool = True,
    fuse_qkv_rmsnorm: bool = True,
    seed: int = 7,
):
    """Build a real-method `MultiHeadLatentAttentionWrapper` + real-method
    `KimiK3DSAIndexer` running exact PyTorch math on CPU."""
    torch.manual_seed(seed)
    qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
    qkv_dim = q_lora_rank + kv_lora_rank + qk_rope_head_dim
    q_b_out = num_heads * (group_size if dcp_q_replicate else 1) * qk_head_dim
    gate_dim = num_heads * v_head_dim
    wkv_dim = index_head_dim + index_num_heads
    wq_idx_dim = index_num_heads * index_head_dim

    fused_qkv_a_proj = _RecordingLinear(
        (torch.randn(qkv_dim, hidden_size) * 0.05).to(torch.bfloat16),
        name="fused_qkv_a_proj",
        timeline=timeline,
    )
    g_proj = _RecordingLinear(
        (torch.randn(gate_dim, hidden_size) * 0.05).to(torch.bfloat16),
        name="g_proj",
        timeline=timeline,
    )
    q_b_proj = _RecordingLinear(
        (torch.randn(q_b_out, q_lora_rank) * 0.05).to(torch.bfloat16),
        name="q_b_proj",
        timeline=timeline,
        group_size=group_size if dcp_q_replicate else 1,
    )
    o_proj = _RecordingLinear(
        (torch.randn(hidden_size, gate_dim) * 0.05).to(torch.bfloat16),
        name="o_proj",
        timeline=timeline,
        reduce_results=False,
    )
    wkv_index = _RecordingLinear(
        (torch.randn(wkv_dim, hidden_size) * 0.05).to(torch.bfloat16),
        name="wkv_index",
        timeline=timeline,
        unquant=True,
    )
    wq_index = _RecordingLinear(
        (torch.randn(wq_idx_dim, q_lora_rank) * 0.05).to(torch.bfloat16),
        name="wq_index",
        timeline=timeline,
    )
    q_a_norm = _SimpleRMSNorm((torch.randn(q_lora_rank) * 0.1 + 1.0).to(torch.bfloat16))
    kv_a_norm = _SimpleRMSNorm(
        (torch.randn(kv_lora_rank) * 0.1 + 1.0).to(torch.bfloat16)
    )

    indexer_records: dict[str, Any] = {}

    class _Indexer:
        def __init__(self):
            self.index_head_dim = index_head_dim
            self.index_num_heads = index_num_heads
            self.wq_index = wq_index
            self.wkv_index = wkv_index
            self.supports_precomputed_wkv = True
            self.use_fused_k_insert = True
            self.index_rope_dim = 0

        def _shardq_indexer_rows(self):
            return None

        def _dcp_kv_gather_plan(self, num_tokens: int, device: torch.device):
            return indexer_rows, False

        def _fused_k_insert(self, index_k, num_tokens, *, skip_topk_clear=False):
            indexer_records["index_k"] = index_k.clone()

        def score(self, hidden_states, index_q, index_weights, index_k):
            indexer_records["index_q"] = index_q.clone()
            indexer_records["index_weights"] = index_weights.clone()
            return index_q

    idx_ns: dict[str, Any] = {"torch": torch, "nn": torch.nn}
    _Indexer.plan_scored_rows = _extract_method(  # type: ignore[attr-defined]
        "vllm/models/kimi_k3/nvidia/dsa.py",
        "KimiK3DSAIndexer",
        "plan_scored_rows",
        idx_ns,
    )
    _Indexer.forward = _extract_method(  # type: ignore[attr-defined]
        "vllm/models/kimi_k3/nvidia/dsa.py", "KimiK3DSAIndexer", "forward", idx_ns
    )
    _Indexer.__call__ = lambda self, *a, **kw: self.forward(*a, **kw)  # type: ignore[attr-defined]
    indexer = _Indexer()

    mla_records: dict[str, Any] = {}

    class _CoreMLA:
        def __init__(self):
            self.impl = types.SimpleNamespace(
                record_logical_topk_ready=lambda: None,
                supports_dense_mha_prefill=False,
            )

        def __call__(
            self, q, kv_c_normed, k_pe, *, output_shape, q_dcp_replicated=None
        ):
            mla_records["q"] = q.clone()
            mla_records["kv_c_normed"] = kv_c_normed.clone()
            mla_records["k_pe"] = k_pe.clone()
            if q_dcp_replicated is not None:
                mla_records["q_dcp_replicated"] = q_dcp_replicated.clone()
            # Deterministic combination of q, kv_c_normed, k_pe -> (T, D_out).
            q_flat = q.reshape(q.shape[0], -1)[:, : output_shape[1]]
            kv_rep = kv_c_normed.repeat(
                1, (output_shape[1] + kv_c_normed.shape[1] - 1) // kv_c_normed.shape[1]
            )[:, : output_shape[1]]
            kpe_s = k_pe.squeeze(1).mean(dim=-1, keepdim=True)
            return (q_flat * 0.5 + kv_rep * 0.25 + kpe_s * 0.1).to(q.dtype)

    mla_ns: dict[str, Any] = {
        "torch": torch,
        "envs": envs_mod,
        "QuantizedActivation": _FakeQuantizedActivation,
        "in_cudagraph_capture_or_warmup": lambda: False,
        "can_pdl_fp8_token_quant": lambda *a, **kw: False,
        "per_token_fp8_quant_pdl": lambda x: x,
        "fused_q_kv_rmsnorm": _reference_fused_q_kv_rmsnorm,
        "fused_q_kv_rmsnorm_fp8_quant": _reference_fused_q_kv_rmsnorm,
    }
    _extract_top_level(
        "vllm/model_executor/layers/mla.py",
        ("_mla_linear_supports_cublas_mxfp8", "_mla_linear_direct_out"),
        mla_ns,
    )

    class _MLAWrapper:
        def __init__(self):
            self.q_lora_rank = q_lora_rank
            self.kv_lora_rank = kv_lora_rank
            self.qk_nope_head_dim = qk_nope_head_dim
            self.qk_rope_head_dim = qk_rope_head_dim
            self.qk_head_dim = qk_head_dim
            self.v_head_dim = v_head_dim
            self.num_heads = num_heads
            self.dcp_q_replicate = dcp_q_replicate
            self.fused_qkv_a_proj = fused_qkv_a_proj
            self.kv_a_proj_with_mqa = None
            self.q_a_layernorm = q_a_norm
            self.kv_a_layernorm = kv_a_norm
            self.q_b_proj = q_b_proj
            self.q_proj = None
            self.g_proj = g_proj
            self.o_proj = o_proj
            self.rotary_emb = None
            self.indexer_rope_emb = None
            self.indexer = indexer
            self.is_sparse = True
            self.skip_topk = False
            self.fuse_qkv_rmsnorm = fuse_qkv_rmsnorm
            self._can_share_qkv_g_mxfp8_input = use_shared_mxfp8
            self._can_fuse_wkv_index_mxfp8_input = use_shared_mxfp8
            self._can_fuse_gate_o_proj_mxfp8 = use_shared_mxfp8
            self.mla_attn = _CoreMLA()

    for mname in (
        "_uses_fused_q_fp8_quant",
        "can_precompute_q_prep_slice",
        "project_q_prep_slice",
        "forward",
    ):
        setattr(
            _MLAWrapper,
            mname,
            _extract_method(
                "vllm/model_executor/layers/mla.py",
                "MultiHeadLatentAttentionWrapper",
                mname,
                mla_ns,
            ),
        )
    _MLAWrapper.__call__ = lambda self, *a, **kw: self.forward(*a, **kw)  # type: ignore[attr-defined]
    mla = _MLAWrapper()
    return mla, indexer_records, mla_records


# ---------------------------------------------------------------------------
# 1. Level 0/1/2/3 env parsing, enablement & #67 Rule #3 guard verification
# ---------------------------------------------------------------------------


def test_env_levels_0_1_2_3_and_enable_gating(monkeypatch: pytest.MonkeyPatch):
    envs_src = (_VLLM_ROOT / "vllm/envs.py").read_text()
    cf_src = (_VLLM_ROOT / "vllm/envs_compile_factors.py").read_text()
    assert "VLLM_KIMI_K3_DEFER_LAST_COMBINE: int = 0" in envs_src
    assert '"VLLM_KIMI_K3_DEFER_LAST_COMBINE":' in cf_src
    assert "3=" in cf_src

    tree = ast.parse(envs_src)
    env_dict = next(
        n.value
        for n in tree.body
        if isinstance(n, ast.AnnAssign)
        and isinstance(n.target, ast.Name)
        and n.target.id == "environment_variables"
    )
    assert isinstance(env_dict, ast.Dict)
    val_node = next(
        v
        for k, v in zip(env_dict.keys, env_dict.values)
        if isinstance(k, ast.Constant) and k.value == "VLLM_KIMI_K3_DEFER_LAST_COMBINE"
    )
    parse_fn = eval(compile(ast.Expression(val_node), "envs.py", "eval"), {"os": os})
    monkeypatch.delenv("VLLM_KIMI_K3_DEFER_LAST_COMBINE", raising=False)
    assert parse_fn() == 0
    for expected in (0, 1, 2, 3):
        monkeypatch.setenv("VLLM_KIMI_K3_DEFER_LAST_COMBINE", str(expected))
        assert parse_fn() == expected

    # Verify _enable_kimi_defer_last_combine sets layer._defer_last_combine_mode
    # and experts._defer_chunk_combine_separate_shared_mode ONLY in eager SP/TP1.
    class _FakeMoERunner:
        def __init__(self):
            self._defer_chunk_combine_separate_shared_mode = 0

    ns: dict[str, Any] = {
        "envs": types.SimpleNamespace(VLLM_KIMI_K3_DEFER_LAST_COMBINE=0),
        "CompilationMode": _FakeCompilationMode,
        "CUDAGraphMode": _FakeCUDAGraphMode,
        "MoERunner": _FakeMoERunner,
        "Iterable": Any,
        "nn": torch.nn,
    }
    _extract_top_level(
        "vllm/models/kimi_k3/nvidia/model.py",
        ("_enable_kimi_defer_last_combine",),
        ns,
    )
    enable_fn = ns["_enable_kimi_defer_last_combine"]

    def _mk_layers():
        e = _FakeMoERunner()
        return [
            types.SimpleNamespace(_defer_last_combine_mode=0),
            types.SimpleNamespace(
                _defer_last_combine_mode=0,
                block_sparse_moe=types.SimpleNamespace(experts=e),
            ),
        ], e

    # FULL_DECODE_ONLY (c33 decode!) MUST keep level 3 disabled.
    for cg in (
        _FakeCUDAGraphMode.FULL_DECODE_ONLY,
        _FakeCUDAGraphMode.PIECEWISE,
        _FakeCUDAGraphMode.FULL,
    ):
        layers, exp = _mk_layers()
        enable_fn(
            layers,
            use_sequence_parallel=True,
            tp_size=8,
            compilation_mode=_FakeCompilationMode.NONE,
            cudagraph_mode=cg,
            defer_mode=3,
        )
        assert all(layer._defer_last_combine_mode == 0 for layer in layers)
        assert exp._defer_chunk_combine_separate_shared_mode == 0

    # Pure eager SP/TP1 opts in level 3 on BOTH dense and MoE layers.
    for use_sp, tp in ((True, 8), (False, 1)):
        layers, exp = _mk_layers()
        enable_fn(
            layers,
            use_sequence_parallel=use_sp,
            tp_size=tp,
            compilation_mode=_FakeCompilationMode.NONE,
            cudagraph_mode=_FakeCUDAGraphMode.NONE,
            defer_mode=3,
        )
        assert all(layer._defer_last_combine_mode == 3 for layer in layers)
        assert exp._defer_chunk_combine_separate_shared_mode == 3


def test_rule67_no_bare_stream_capturing_in_new_defer3_paths():
    """#67 Rule #3: every new Level-3 eager-only gate MUST use
    `in_cudagraph_capture_or_warmup()`, never bare `is_current_stream_capturing()`."""
    targets = [
        ("vllm/models/kimi_k3/nvidia/model.py", "_try_pre_attn_and_attention_defer3"),
        (
            "vllm/models/kimi_k3/nvidia/ring_hop_overlap.py",
            "try_run_ring_hop_attention_with_deferred_combine",
        ),
        (
            "vllm/models/kimi_k3/nvidia/ring_hop_overlap.py",
            "try_run_eager_attention_with_deferred_combine",
        ),
        ("vllm/model_executor/layers/mla.py", "can_precompute_q_prep_slice"),
    ]
    for rel_path, fn_name in targets:
        src = (_VLLM_ROOT / rel_path).read_text()
        tree = ast.parse(src, filename=rel_path)
        matches = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == fn_name
        ]
        assert len(matches) == 1, f"Expected 1 {fn_name} in {rel_path}"
        snippet = ast.get_source_segment(src, matches[0])
        assert snippet is not None
        assert "in_cudagraph_capture_or_warmup()" in snippet, (
            f"{rel_path}:{fn_name} missing in_cudagraph_capture_or_warmup()"
        )
        assert "is_current_stream_capturing" not in snippet, (
            f"{rel_path}:{fn_name} must not call bare is_current_stream_capturing()"
        )


def test_kda_process_weights_enables_in_proj_mxfp8_for_defer_level_3(monkeypatch):
    class _FakeKernel:
        pass

    b12x_mod = types.ModuleType("vllm.model_executor.kernels.linear.mxfp8.b12x")
    b12x_mod.B12xMxfp8LinearKernel = _FakeKernel  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.kernels.linear.mxfp8.b12x", b12x_mod
    )
    envs_ns = types.SimpleNamespace(
        VLLM_PREFILL_QUANT_FUSION=True,
        VLLM_KIMI_K3_RING_HOP_OVERLAP=False,
        VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE=False,
        VLLM_KIMI_K3_DEFER_LAST_COMBINE=2,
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

    def _mk_kda():
        return types.SimpleNamespace(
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
            o_norm=types.SimpleNamespace(
                bias=None, weight=object(), activation="sigmoid"
            ),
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

    # Level 2 + RING_HOP_OVERLAP=0 keeps _can_fuse_in_proj_mxfp8 False.
    kda2 = _mk_kda()
    fn(kda2)
    assert kda2._can_fuse_in_proj_mxfp8 is False
    assert kda2.in_proj_qkvgfab.prequantized_input is False

    # Level 3 enables _can_fuse_in_proj_mxfp8 even when RING_HOP_OVERLAP=0.
    envs_ns.VLLM_KIMI_K3_DEFER_LAST_COMBINE = 3
    kda3 = _mk_kda()
    fn(kda3)
    assert kda3._can_fuse_in_proj_mxfp8 is True
    assert kda3.in_proj_qkvgfab.prequantized_input is True


def test_attn_res_with_mxfp8_out_slice_zero_copy(monkeypatch):
    """Verify `attn_res_with_mxfp8(..., out=out_slice)` writes directly into
    `out_slice` with exact bit-for-bit parity vs standalone allocation."""
    quant_act_mod = types.ModuleType(
        "vllm.model_executor.layers.fusion.quant_activation"
    )
    quant_act_mod.QuantizedActivation = _FakeQuantizedActivation  # type: ignore[attr-defined]
    qutils_mod = types.ModuleType(
        "vllm.model_executor.layers.quantization.utils.quant_utils"
    )
    qutils_mod.kMxfp8Dynamic = "mxfp8_dynamic"  # type: ignore[attr-defined]
    mxfp8_mod = types.ModuleType(
        "vllm.model_executor.layers.quantization.utils.mxfp8_activation"
    )
    mxfp8_mod.MXFP8_VALUE_DTYPE = torch.float8_e4m3fn  # type: ignore[attr-defined]
    mxfp8_mod._resolve_m16_pad = lambda m: m  # type: ignore[attr-defined]
    mxfp8_mod.quantize_mxfp8_activation_swizzled = lambda x: _FakeQuantizedActivation(  # type: ignore[attr-defined]
        data=x.to(torch.float8_e4m3fn),
        scale=torch.zeros(1, dtype=torch.uint8),
        orig_dtype=x.dtype,
        orig_shape=x.shape,
        quant_key="mxfp8_dynamic",
    )
    for k, v in (
        ("vllm.model_executor.layers.fusion.quant_activation", quant_act_mod),
        ("vllm.model_executor.layers.quantization.utils.quant_utils", qutils_mod),
        ("vllm.model_executor.layers.quantization.utils.mxfp8_activation", mxfp8_mod),
    ):
        monkeypatch.setitem(sys.modules, k, v)

    ns: dict[str, Any] = {
        "torch": torch,
        "envs": types.SimpleNamespace(
            VLLM_KIMI_K3_ATTN_RES_MXFP8_FUSE=False,
            VLLM_KIMI_K3_ATTN_RES_7168=False,
        ),
        "_validate_attn_res_shapes": lambda *a, **kw: None,
        "_sm120_decode_fuse_eligible": lambda *a, **kw: False,
        "select_sm120_decode_splits": lambda *a, **kw: None,
        "_sm120_eager_eligible": lambda *a, **kw: False,
        "attn_res": _reference_attn_res,
    }
    _extract_top_level(
        "vllm/models/kimi_k3/nvidia/ops/attn_res.py",
        ("attn_res_with_mxfp8",),
        ns,
    )
    fn = ns["attn_res_with_mxfp8"]

    torch.manual_seed(11)
    T, H = 64, 128
    prefix = (torch.randn(T, H) * 0.25).to(torch.bfloat16)
    delta = (torch.randn(T, H) * 0.25).to(torch.bfloat16)
    blocks = (torch.randn(T, 2, H) * 0.25).to(torch.bfloat16)
    nw = (torch.randn(H) * 0.1 + 1.0).to(torch.bfloat16)
    qw = (torch.randn(H) * 0.1 + 1.0).to(torch.bfloat16)
    ow = (torch.randn(H) * 0.1 + 1.0).to(torch.bfloat16)

    ref_out, ref_q = fn(
        prefix.clone(), delta, blocks.clone(), nw, qw, ow, 1, 1, 1e-6, 1e-6
    )
    prealloc = torch.empty_like(prefix)
    p2, b2 = prefix.clone(), blocks.clone()
    out_h, q_h = fn(
        p2[:32], delta[:32], b2[:32], nw, qw, ow, 1, 1, 1e-6, 1e-6, out=prealloc[:32]
    )
    out_t, q_t = fn(
        p2[32:], delta[32:], b2[32:], nw, qw, ow, 1, 1, 1e-6, 1e-6, out=prealloc[32:]
    )
    assert out_h.data_ptr() == prealloc[:32].data_ptr()
    assert out_t.data_ptr() == prealloc[32:].data_ptr()
    assert torch.equal(prealloc, ref_out)
    assert torch.equal(torch.cat([q_h.data, q_t.data], dim=0), ref_q.data)


# ---------------------------------------------------------------------------
# 2. KDA + SP + RING_HOP_OVERLAP=1: Level 3 vs Level 2 parity & call order
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("attn_res_mxfp8_fuse", [False, True])
@pytest.mark.parametrize("use_mxfp8_direct", [True, False])
@pytest.mark.parametrize("ready_rows", [1024, 1376])  # 2-chunk (128-aligned) & 3-chunk
@pytest.mark.parametrize(("rank", "pad_rows"), [(1, 0), (3, 3)])
@pytest.mark.parametrize("is_block_write", [False, True])
def test_kda_ring_hop_defer3_exact_parity_and_call_order(
    monkeypatch,
    attn_res_mxfp8_fuse: bool,
    use_mxfp8_direct: bool,
    ready_rows: int,
    rank: int,
    pad_rows: int,
    is_block_write: bool,
):
    torch.manual_seed(101)
    world = 4
    shard_rows = 2048
    gathered_rows = world * shard_rows
    num_tokens = gathered_rows - pad_rows
    hidden = 256
    local_proj = 128
    head_dim = 64
    local_heads = 2
    in_proj_pad = 14  # 4*128 + 64 + 2 + 14 = 592 (16-aligned)
    in_proj_w = 4 * local_proj + head_dim + local_heads + in_proj_pad

    peer_shards = (torch.randn(gathered_rows, hidden) * 0.2).to(torch.bfloat16)
    prefix0 = (torch.randn(shard_rows, hidden) * 0.2).to(torch.bfloat16)
    delta_full = (torch.randn(shard_rows, hidden) * 0.2).to(torch.bfloat16)
    blocks0 = (torch.randn(shard_rows, 3, hidden) * 0.2).to(torch.bfloat16)
    norm_w = (torch.randn(hidden) * 0.1 + 1.0).to(torch.bfloat16)
    qk_w = (torch.randn(hidden) * 0.1 + 1.0).to(torch.bfloat16)
    out_norm_w = (torch.randn(hidden) * 0.1 + 1.0).to(torch.bfloat16)
    positions = torch.arange(num_tokens, dtype=torch.long)

    w_in = (torch.randn(in_proj_w, hidden) * 0.05).to(torch.bfloat16)
    w_fb = (torch.randn(local_proj, head_dim) * 0.05).to(torch.bfloat16)
    w_o = (torch.randn(hidden, local_proj) * 0.05).to(torch.bfloat16)
    o_norm_w = (torch.randn(head_dim) * 0.1 + 1.0).to(torch.bfloat16)

    def _run_mode(level: int):
        timeline: list[tuple[str, int]] = []
        ring = _FakeStreamedRing(
            world_size=world,
            rank=rank,
            peer_shards=peer_shards,
            timeline=timeline,
            allow_mxfp8_direct=use_mxfp8_direct,
        )
        ring_mod, envs_mod, _rec = _load_ring_hop_with_stubs(
            monkeypatch,
            ring=ring,
            tp_size=world,
            tp_rank=rank,
            ring_hop_enabled=True,
            attn_res_mxfp8_fuse=attn_res_mxfp8_fuse,
            timeline=timeline,
        )
        rt = _make_pending_runtime()
        fn_defer3, fn_pre_norm, _ = _extract_decoder_defer3(
            ring_mod,
            rt,
            envs_mod,
            timeline=timeline,
            sp_all_gather_fn=lambda x: x,
            sp_reduce_scatter_fn=lambda x: x,
        )

        # Poison delta[ready_rows:] with NaNs until wait_pending_chunk_combine!
        delta_live = delta_full.clone()
        delta_live[ready_rows:].fill_(float("nan"))

        def _complete_c_last():
            timeline.append(("wait_pending_chunk_combine", shard_rows - ready_rows))
            delta_live[ready_rows:].copy_(delta_full[ready_rows:])

        rt.register_pending_chunk_combine(
            rt.PendingChunkCombine(
                tensor_data_ptr=delta_live.data_ptr(),
                ready_rows=ready_rows,
                done_event=types.SimpleNamespace(wait=_complete_c_last),
                keepalive=(delta_live,),
            )
        )

        in_proj_lin = _RecordingLinear(w_in, name="in_proj_qkvgfab", timeline=timeline)
        fb_lin = _RecordingLinear(
            w_fb, name="f_b_proj", timeline=timeline, unquant=True
        )
        o_lin = _RecordingLinear(w_o, name="o_proj", timeline=timeline)

        class _KDA(_FakeKimiK3DeltaAttention):
            def __init__(self):
                self.hidden_size = hidden
                self.local_projection_size = local_proj
                self.head_dim = head_dim
                self.local_num_heads = local_heads
                self.in_proj_padding = in_proj_pad
                self.gemm_rs_ar = None
                self.in_proj_qkvgfab = in_proj_lin
                self.f_b_proj = fb_lin
                self.o_proj = o_lin
                self.o_norm = types.SimpleNamespace(
                    weight=o_norm_w, eps=1e-5, activation="sigmoid"
                )
                self._can_fuse_in_proj_mxfp8 = use_mxfp8_direct
                self._can_fuse_o_norm_o_proj_mxfp8 = True

            def forward_preprojected_core(
                self, projected_qkvgfab, g1_flat, *, skip_o_norm, core_attn_out=None
            ):
                timeline.append(("kda_core", int(projected_qkvgfab.shape[0])))
                t = projected_qkvgfab.shape[0]
                q = projected_qkvgfab[:, :local_proj]
                g2 = projected_qkvgfab[:, 3 * local_proj : 4 * local_proj]
                out = (q * 0.5 + g1_flat * 0.25).reshape(1, t, local_heads, head_dim)
                return (
                    out,
                    g2.reshape(t, local_heads, head_dim),
                    (t if skip_o_norm else None),
                )

        layer = types.SimpleNamespace(
            use_sequence_parallel=True,
            use_attn_res=True,
            _defer_last_combine_mode=level,
            is_block_write_layer=is_block_write,
            block_write_idx=2,
            prev_valid_blocks=2,
            self_attention_res_norm=types.SimpleNamespace(
                weight=norm_w, variance_epsilon=1e-6
            ),
            self_attention_res_proj=types.SimpleNamespace(weight=qk_w.unsqueeze(0)),
            input_layernorm=types.SimpleNamespace(
                weight=out_norm_w, variance_epsilon=1e-6
            ),
            self_attn=_KDA(),
        )
        prefix = prefix0.clone()
        blocks = blocks0.clone()
        if level == 2:
            norm_out, prefix, blocks = fn_pre_norm(layer, delta_live, blocks, prefix)
            attn_out = ring_mod.try_run_ring_hop_attention(layer, norm_out, positions)
        else:
            res = fn_defer3(layer, positions, delta_live, blocks, prefix)
            assert res is not None
            attn_out, attn_done = res
            assert attn_done is True
        assert not rt.has_pending_chunk_combine()
        return attn_out, prefix, blocks, timeline, in_proj_lin.calls, ring

    out2, pref2, blk2, tl2, calls2, _ = _run_mode(2)
    out3, pref3, blk3, tl3, calls3, ring3 = _run_mode(3)

    # 1. Exact mathematical equivalence (0.0 max abs diff!)
    assert (out3 - out2).abs().max().item() == 0.0
    assert torch.equal(out3, out2)
    assert torch.equal(pref3, pref2)
    assert torch.equal(blk3, blk2)

    # 2. Call-order proof: in_proj_qkvgfab[:ready_rows] runs STRICTLY BEFORE wait!
    wait_idx = next(
        i for i, (op, _) in enumerate(tl3) if op == "wait_pending_chunk_combine"
    )
    in_proj_indices = [
        (i, rows)
        for i, (op, rows) in enumerate(tl3)
        if op.startswith("in_proj_qkvgfab")
    ]
    assert in_proj_indices[0][0] < wait_idx, (
        f"Expected in_proj_qkvgfab head before wait; timeline={tl3}"
    )
    assert in_proj_indices[0][1] == ready_rows
    # Local hop after AG processes ONLY the remaining tail (shard_rows - ready_rows).
    assert calls3 == [ready_rows, shard_rows - ready_rows] + [shard_rows] * (world - 1)
    assert len(ring3.ag_calls) == 1
    assert len(ring3.rs_calls) == 1


# ---------------------------------------------------------------------------
# 3. DSA + SP + RING_HOP_OVERLAP=1: Level 3 vs Level 2 parity & call order
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("attn_res_mxfp8_fuse", [False, True])
@pytest.mark.parametrize("use_dual_ag", [True, False])
@pytest.mark.parametrize(
    "indexer_rows_mode", ["dcp_local_slice", "full", "non_contiguous_tensor"]
)
@pytest.mark.parametrize("dcp_q_replicate", [False, True])
@pytest.mark.parametrize("ready_rows", [1024, 1376])
@pytest.mark.parametrize(("rank", "pad_rows"), [(1, 0), (3, 3)])
def test_dsa_ring_hop_defer3_exact_parity_and_call_order(
    monkeypatch,
    attn_res_mxfp8_fuse: bool,
    use_dual_ag: bool,
    indexer_rows_mode: str,
    dcp_q_replicate: bool,
    ready_rows: int,
    rank: int,
    pad_rows: int,
):
    torch.manual_seed(202)
    world = 4
    shard_rows = 2048
    gathered_rows = world * shard_rows
    num_tokens = gathered_rows - pad_rows
    hidden = 256
    q_lora_rank = 128
    kv_lora_rank = 64
    qk_nope = 32
    qk_rope = 16
    v_head_dim = 32
    num_heads = 4
    index_heads = 4
    index_head_dim = 32
    group_size = 2 if dcp_q_replicate else 1

    my_r0 = rank * shard_rows
    my_r1 = min(my_r0 + shard_rows, num_tokens)
    if indexer_rows_mode == "dcp_local_slice":
        indexer_rows: slice | torch.Tensor | None = slice(my_r0, my_r1)
    elif indexer_rows_mode == "full":
        indexer_rows = None
    else:
        # Non-contiguous tensor of rows -> falls back safely to q_c_full.
        indexer_rows = torch.arange(0, num_tokens, 3, dtype=torch.long)

    peer_shards = (torch.randn(gathered_rows, hidden) * 0.2).to(torch.bfloat16)
    prefix0 = (torch.randn(shard_rows, hidden) * 0.2).to(torch.bfloat16)
    delta_full = (torch.randn(shard_rows, hidden) * 0.2).to(torch.bfloat16)
    blocks0 = (torch.randn(shard_rows, 3, hidden) * 0.2).to(torch.bfloat16)
    norm_w = (torch.randn(hidden) * 0.1 + 1.0).to(torch.bfloat16)
    qk_w = (torch.randn(hidden) * 0.1 + 1.0).to(torch.bfloat16)
    out_norm_w = (torch.randn(hidden) * 0.1 + 1.0).to(torch.bfloat16)
    positions = torch.arange(num_tokens, dtype=torch.long)

    def _run_mode(level: int):
        timeline: list[tuple[str, int]] = []
        ring = _FakeStreamedRing(
            world_size=world,
            rank=rank,
            peer_shards=peer_shards,
            timeline=timeline,
            allow_mxfp8_direct=use_dual_ag,
            allow_mxfp8_bf16_dual=use_dual_ag,
        )
        ring_mod, envs_mod, _rec = _load_ring_hop_with_stubs(
            monkeypatch,
            ring=ring,
            tp_size=world,
            tp_rank=rank,
            ring_hop_enabled=True,
            dsa_ag_direct_mxfp8=use_dual_ag,
            attn_res_mxfp8_fuse=attn_res_mxfp8_fuse,
            timeline=timeline,
        )
        rt = _make_pending_runtime()
        fn_defer3, fn_pre_norm, _ = _extract_decoder_defer3(
            ring_mod,
            rt,
            envs_mod,
            timeline=timeline,
            sp_all_gather_fn=lambda x: x,
            sp_reduce_scatter_fn=lambda x: x,
        )

        delta_live = delta_full.clone()
        delta_live[ready_rows:].fill_(float("nan"))

        def _complete_c_last():
            timeline.append(("wait_pending_chunk_combine", shard_rows - ready_rows))
            delta_live[ready_rows:].copy_(delta_full[ready_rows:])

        rt.register_pending_chunk_combine(
            rt.PendingChunkCombine(
                tensor_data_ptr=delta_live.data_ptr(),
                ready_rows=ready_rows,
                done_event=types.SimpleNamespace(wait=_complete_c_last),
                keepalive=(delta_live,),
            )
        )

        mla, idx_rec, mla_rec = _build_real_mla_wrapper(
            hidden_size=hidden,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            qk_nope_head_dim=qk_nope,
            qk_rope_head_dim=qk_rope,
            v_head_dim=v_head_dim,
            num_heads=num_heads,
            index_num_heads=index_heads,
            index_head_dim=index_head_dim,
            dcp_q_replicate=dcp_q_replicate,
            group_size=group_size,
            indexer_rows=indexer_rows,
            timeline=timeline,
            envs_mod=envs_mod,
            use_shared_mxfp8=True,
        )

        class _DSA(_FakeKimiK3DSAAttention):
            def __init__(self):
                self.hidden_size = hidden
                self._packed = None
                self.mla_attn = mla

        layer = types.SimpleNamespace(
            use_sequence_parallel=True,
            use_attn_res=True,
            _defer_last_combine_mode=level,
            is_block_write_layer=True,
            block_write_idx=1,
            prev_valid_blocks=1,
            self_attention_res_norm=types.SimpleNamespace(
                weight=norm_w, variance_epsilon=1e-6
            ),
            self_attention_res_proj=types.SimpleNamespace(weight=qk_w.unsqueeze(0)),
            input_layernorm=types.SimpleNamespace(
                weight=out_norm_w, variance_epsilon=1e-6
            ),
            self_attn=_DSA(),
        )
        prefix = prefix0.clone()
        blocks = blocks0.clone()
        if level == 2:
            norm_out, prefix, blocks = fn_pre_norm(layer, delta_live, blocks, prefix)
            attn_out = ring_mod.try_run_ring_hop_attention(layer, norm_out, positions)
        else:
            res = fn_defer3(layer, positions, delta_live, blocks, prefix)
            assert res is not None
            attn_out, attn_done = res
            assert attn_done is True
        assert not rt.has_pending_chunk_combine()
        return attn_out, prefix, blocks, timeline, idx_rec, mla_rec, mla, ring

    out2, pref2, blk2, _tl2, idx2, mla2, _, _ = _run_mode(2)
    out3, pref3, blk3, tl3, idx3, mla3, mla_obj3, ring3 = _run_mode(3)

    # 1. Exact mathematical equivalence across EVERY intermediate & output!
    assert (out3 - out2).abs().max().item() == 0.0
    assert torch.equal(out3, out2)
    assert torch.equal(pref3, pref2)
    assert torch.equal(blk3, blk2)
    assert torch.equal(mla3["q"], mla2["q"])
    assert torch.equal(mla3["kv_c_normed"], mla2["kv_c_normed"])
    assert torch.equal(mla3["k_pe"], mla2["k_pe"])
    assert torch.equal(idx3["index_q"], idx2["index_q"])
    assert torch.equal(idx3["index_k"], idx2["index_k"])
    assert torch.equal(idx3["index_weights"], idx2["index_weights"])

    # 2. Call-order proof: fused_qkv_a_proj, g_proj, q_b_proj (and wq_index when
    #    rows cover [my_r0:my_split]) ALL run STRICTLY BEFORE wait!
    wait_idx = next(
        i for i, (op, _) in enumerate(tl3) if op == "wait_pending_chunk_combine"
    )
    pre_wait_ops = [(op, rows) for op, rows in tl3[:wait_idx]]
    assert ("fused_qkv_a_proj_mxfp8_out", ready_rows) in pre_wait_ops
    assert ("g_proj_mxfp8_out", ready_rows) in pre_wait_ops
    assert ("q_b_proj", ready_rows) in pre_wait_ops
    if indexer_rows_mode in ("dcp_local_slice", "full"):
        assert ("wq_index", ready_rows) in pre_wait_ops
    else:
        assert not any(op == "wq_index" for op, _ in pre_wait_ops)
    # Local hop after AG only projects the remaining tail.
    assert mla_obj3.fused_qkv_a_proj.calls == [
        ready_rows,
        shard_rows - ready_rows,
    ] + [shard_rows] * (world - 1)
    assert len(ring3.ag_calls) == 1
    assert len(ring3.rs_calls) == 1


# ---------------------------------------------------------------------------
# 4. Non-ring-hop SP (RING_HOP_OVERLAP=0) and non-SP (TP=1): KDA & DSA
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layer_kind", ["kda", "dsa"])
@pytest.mark.parametrize("use_sp", [True, False])
@pytest.mark.parametrize("attn_res_mxfp8_fuse", [False, True])
@pytest.mark.parametrize("ready_rows", [256, 384])
def test_eager_non_ring_hop_defer3_sp_and_tp1_parity(
    monkeypatch,
    layer_kind: str,
    use_sp: bool,
    attn_res_mxfp8_fuse: bool,
    ready_rows: int,
):
    torch.manual_seed(303)
    world = 4 if use_sp else 1
    rank = 2 if use_sp else 0
    shard_rows = 640  # < 1024 so ring-hop is ineligible even if enabled
    gathered_rows = world * shard_rows
    pad_rows = 2 if use_sp else 0
    num_tokens = gathered_rows - pad_rows
    hidden = 256
    local_proj = 128
    head_dim = 64
    local_heads = 2
    in_proj_pad = 14
    in_proj_w = 4 * local_proj + head_dim + local_heads + in_proj_pad

    peer_shards = (torch.randn(gathered_rows, hidden) * 0.2).to(torch.bfloat16)
    prefix0 = (torch.randn(shard_rows, hidden) * 0.2).to(torch.bfloat16)
    delta_full = (torch.randn(shard_rows, hidden) * 0.2).to(torch.bfloat16)
    blocks0 = (torch.randn(shard_rows, 2, hidden) * 0.2).to(torch.bfloat16)
    norm_w = (torch.randn(hidden) * 0.1 + 1.0).to(torch.bfloat16)
    qk_w = (torch.randn(hidden) * 0.1 + 1.0).to(torch.bfloat16)
    out_norm_w = (torch.randn(hidden) * 0.1 + 1.0).to(torch.bfloat16)
    positions = torch.arange(num_tokens, dtype=torch.long)

    w_in = (torch.randn(in_proj_w, hidden) * 0.05).to(torch.bfloat16)
    w_fb = (torch.randn(local_proj, head_dim) * 0.05).to(torch.bfloat16)
    w_o = (torch.randn(hidden, local_proj) * 0.05).to(torch.bfloat16)
    o_norm_w = (torch.randn(head_dim) * 0.1 + 1.0).to(torch.bfloat16)

    def _run_mode(level: int):
        timeline: list[tuple[str, int]] = []
        ag_count = [0]
        rs_count = [0]

        def _sp_ag(local_x: torch.Tensor) -> torch.Tensor:
            assert not torch.isnan(local_x).any()
            ag_count[0] += 1
            timeline.append(("sp_all_gather", int(local_x.shape[0])))
            full = peer_shards.clone()
            full[rank * shard_rows : (rank + 1) * shard_rows].copy_(local_x)
            return full

        def _sp_rs(full_x: torch.Tensor) -> torch.Tensor:
            rs_count[0] += 1
            timeline.append(("sp_reduce_scatter", int(full_x.shape[0])))
            pad = (-full_x.shape[0]) % world
            if pad:
                full_x = torch.nn.functional.pad(full_x, (0, 0, 0, pad))
            return full_x[rank * shard_rows : (rank + 1) * shard_rows].clone()

        ring_mod, envs_mod, _ = _load_ring_hop_with_stubs(
            monkeypatch,
            ring=None,
            tp_size=world,
            tp_rank=rank,
            ring_hop_enabled=False,
            attn_res_mxfp8_fuse=attn_res_mxfp8_fuse,
            timeline=timeline,
        )
        rt = _make_pending_runtime()
        fn_defer3, fn_pre_norm, _ = _extract_decoder_defer3(
            ring_mod,
            rt,
            envs_mod,
            timeline=timeline,
            sp_all_gather_fn=_sp_ag,
            sp_reduce_scatter_fn=_sp_rs,
        )

        delta_live = delta_full.clone()
        delta_live[ready_rows:].fill_(float("nan"))

        def _complete_c_last():
            timeline.append(("wait_pending_chunk_combine", shard_rows - ready_rows))
            delta_live[ready_rows:].copy_(delta_full[ready_rows:])

        rt.register_pending_chunk_combine(
            rt.PendingChunkCombine(
                tensor_data_ptr=delta_live.data_ptr(),
                ready_rows=ready_rows,
                done_event=types.SimpleNamespace(wait=_complete_c_last),
                keepalive=(delta_live,),
            )
        )

        if layer_kind == "kda":
            in_lin = _RecordingLinear(w_in, name="in_proj_qkvgfab", timeline=timeline)
            fb_lin = _RecordingLinear(
                w_fb, name="f_b_proj", timeline=timeline, unquant=True
            )
            o_lin = _RecordingLinear(w_o, name="o_proj", timeline=timeline)

            class _KDA(_FakeKimiK3DeltaAttention):
                def __init__(self):
                    self.hidden_size = hidden
                    self.local_projection_size = local_proj
                    self.head_dim = head_dim
                    self.local_num_heads = local_heads
                    self.in_proj_padding = in_proj_pad
                    self.gemm_rs_ar = None
                    self.in_proj_qkvgfab = in_lin
                    self.f_b_proj = fb_lin
                    self.o_proj = o_lin
                    self.o_norm = types.SimpleNamespace(
                        weight=o_norm_w, eps=1e-5, activation="sigmoid"
                    )
                    self._can_fuse_in_proj_mxfp8 = True
                    self._can_fuse_o_norm_o_proj_mxfp8 = False

                def forward_preprojected_core(
                    self, projected_qkvgfab, g1_flat, *, skip_o_norm, core_attn_out=None
                ):
                    t = projected_qkvgfab.shape[0]
                    q = projected_qkvgfab[:, :local_proj]
                    g2 = projected_qkvgfab[:, 3 * local_proj : 4 * local_proj]
                    out = (q * 0.5 + g1_flat * 0.25).reshape(
                        1, t, local_heads, head_dim
                    )
                    return out, g2.reshape(t, local_heads, head_dim), None

                def __call__(self, *, hidden_states, positions):
                    q_in = _FakeQuantizedActivation(
                        data=hidden_states.to(torch.float8_e4m3fn),
                        scale=torch.zeros(1, dtype=torch.uint8),
                        orig_dtype=hidden_states.dtype,
                        orig_shape=hidden_states.shape,
                        quant_key="mxfp8_dynamic",
                    )
                    proj = self.in_proj_qkvgfab(q_in)[0]
                    f_a = proj[:, 4 * local_proj : 4 * local_proj + head_dim]
                    g1 = self.f_b_proj(f_a)[0]
                    core, _, _ = self.forward_preprojected_core(
                        proj, g1, skip_o_norm=False
                    )
                    return self.o_proj(
                        core.reshape(hidden_states.shape[0], local_proj)
                    )[0]

            self_attn: Any = _KDA()
        else:
            my_r0 = rank * shard_rows
            my_r1 = min(my_r0 + shard_rows, num_tokens)
            mla, _, _ = _build_real_mla_wrapper(
                hidden_size=hidden,
                q_lora_rank=128,
                kv_lora_rank=64,
                qk_nope_head_dim=32,
                qk_rope_head_dim=16,
                v_head_dim=32,
                num_heads=4,
                index_num_heads=4,
                index_head_dim=32,
                dcp_q_replicate=False,
                group_size=1,
                indexer_rows=slice(my_r0, my_r1) if use_sp else None,
                timeline=timeline,
                envs_mod=envs_mod,
                use_shared_mxfp8=True,
            )

            class _DSA(_FakeKimiK3DSAAttention):
                def __init__(self):
                    self.hidden_size = hidden
                    self._packed = None
                    self.mla_attn = mla

                def __call__(self, *, hidden_states, positions):
                    return self.mla_attn(positions, hidden_states)

            self_attn = _DSA()

        layer = types.SimpleNamespace(
            use_sequence_parallel=use_sp,
            use_attn_res=True,
            _defer_last_combine_mode=level,
            is_block_write_layer=False,
            block_write_idx=0,
            prev_valid_blocks=1,
            self_attention_res_norm=types.SimpleNamespace(
                weight=norm_w, variance_epsilon=1e-6
            ),
            self_attention_res_proj=types.SimpleNamespace(weight=qk_w.unsqueeze(0)),
            input_layernorm=types.SimpleNamespace(
                weight=out_norm_w, variance_epsilon=1e-6
            ),
            self_attn=self_attn,
        )
        prefix = prefix0.clone()
        blocks = blocks0.clone()
        if level == 2:
            norm_out, prefix, blocks = fn_pre_norm(layer, delta_live, blocks, prefix)
            if use_sp:
                gathered = _sp_ag(norm_out)[:num_tokens]
                attn_out = _sp_rs(
                    self_attn(hidden_states=gathered, positions=positions)
                )
            else:
                attn_out = self_attn(hidden_states=norm_out, positions=positions)
        else:
            res = fn_defer3(layer, positions, delta_live, blocks, prefix)
            assert res is not None
            attn_out, attn_done = res
            assert attn_done is True
        assert not rt.has_pending_chunk_combine()
        return attn_out, prefix, blocks, timeline, ag_count[0], rs_count[0]

    out2, pref2, blk2, _tl2, ag2, rs2 = _run_mode(2)
    out3, pref3, blk3, tl3, ag3, rs3 = _run_mode(3)

    assert (out3 - out2).abs().max().item() == 0.0
    assert torch.equal(out3, out2)
    assert torch.equal(pref3, pref2)
    assert torch.equal(blk3, blk2)
    assert ag3 == ag2 == (1 if use_sp else 0)
    assert rs3 == rs2 == (1 if use_sp else 0)

    wait_idx = next(
        i for i, (op, _) in enumerate(tl3) if op == "wait_pending_chunk_combine"
    )
    pre_wait_ops = tl3[:wait_idx]
    if layer_kind == "kda":
        assert any(
            op.startswith("in_proj_qkvgfab") and r == ready_rows
            for op, r in pre_wait_ops
        )
    else:
        assert ("fused_qkv_a_proj_mxfp8_out", ready_rows) in pre_wait_ops
        assert ("q_b_proj", ready_rows) in pre_wait_ops
        assert ("wq_index", ready_rows) in pre_wait_ops


# ---------------------------------------------------------------------------
# 5. Guards, fallbacks, exception/OOM abort, and final-layer flush
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("warmup", "capturing"), [(True, False), (False, True)])
def test_cudagraph_capture_or_warmup_bypasses_defer3(
    monkeypatch, warmup: bool, capturing: bool
):
    """#67 Rule #3: BOTH warmup=True (pre-capture warmup) AND capturing=True
    MUST bypass Level 3 cleanly without launching any eager projection."""
    timeline: list[tuple[str, int]] = []
    ring_mod, envs_mod, _ = _load_ring_hop_with_stubs(
        monkeypatch,
        ring=None,
        ring_hop_enabled=True,
        warmup=warmup,
        capturing=capturing,
        timeline=timeline,
    )
    rt = _make_pending_runtime()
    fn_defer3, _, _ = _extract_decoder_defer3(
        ring_mod,
        rt,
        envs_mod,
        timeline=timeline,
        sp_all_gather_fn=lambda x: x,
        sp_reduce_scatter_fn=lambda x: x,
        in_cg_or_warmup=True,
    )
    T, H = 1024, 256
    prefix = torch.zeros((T, H), dtype=torch.bfloat16)
    delta = torch.zeros((T, H), dtype=torch.bfloat16)
    blocks = torch.zeros((T, 1, H), dtype=torch.bfloat16)
    positions = torch.arange(T, dtype=torch.long)

    wait_called = [False]
    rt.register_pending_chunk_combine(
        rt.PendingChunkCombine(
            tensor_data_ptr=delta.data_ptr(),
            ready_rows=512,
            done_event=types.SimpleNamespace(
                wait=lambda: wait_called.__setitem__(0, True)
            ),
            keepalive=(delta,),
        )
    )
    layer = types.SimpleNamespace(
        use_sequence_parallel=True,
        use_attn_res=True,
        _defer_last_combine_mode=3,
        self_attn=types.SimpleNamespace(),
    )
    assert fn_defer3(layer, positions, delta, blocks, prefix) is None
    assert (
        ring_mod.try_run_ring_hop_attention_with_deferred_combine(
            layer,
            positions,
            prefix,
            ready_rows=512,
            run_head_norm=lambda *a: (_ for _ in ()).throw(AssertionError("ran")),
            wait_combine=lambda: (_ for _ in ()).throw(AssertionError("ran")),
            run_tail_norm=lambda *a: (_ for _ in ()).throw(AssertionError("ran")),
        )
        is None
    )
    assert (
        ring_mod.try_run_eager_attention_with_deferred_combine(
            layer,
            positions,
            prefix,
            ready_rows=512,
            run_head_norm=lambda *a: (_ for _ in ()).throw(AssertionError("ran")),
            wait_combine=lambda: (_ for _ in ()).throw(AssertionError("ran")),
            run_tail_norm=lambda *a: (_ for _ in ()).throw(AssertionError("ran")),
        )
        is None
    )
    assert timeline == []
    assert rt.has_pending_chunk_combine()
    rt.flush_pending_chunk_combine()
    assert wait_called == [True]


@pytest.mark.parametrize("bad_ready", [0, 128, 896, 1024])
def test_trailing_single_chunk_and_short_split_fallbacks(monkeypatch, bad_ready: int):
    """ready_rows <= 0, >= T, or < 256 from either edge falls back cleanly to
    waiting pending + single-pass attn_res and returns `(norm_out, False)`."""
    timeline: list[tuple[str, int]] = []
    ring_mod, envs_mod, _ = _load_ring_hop_with_stubs(
        monkeypatch, ring=None, ring_hop_enabled=False, timeline=timeline
    )
    rt = _make_pending_runtime()
    fn_defer3, _, _ = _extract_decoder_defer3(
        ring_mod,
        rt,
        envs_mod,
        timeline=timeline,
        sp_all_gather_fn=lambda x: x,
        sp_reduce_scatter_fn=lambda x: x,
    )
    torch.manual_seed(404)
    T, H = 1024, 128
    prefix = (torch.randn(T, H) * 0.2).to(torch.bfloat16)
    delta_full = (torch.randn(T, H) * 0.2).to(torch.bfloat16)
    blocks = (torch.randn(T, 1, H) * 0.2).to(torch.bfloat16)
    nw = torch.ones(H, dtype=torch.bfloat16)
    qw = torch.ones(H, dtype=torch.bfloat16)
    ow = torch.ones(H, dtype=torch.bfloat16)
    positions = torch.arange(T, dtype=torch.long)

    delta_live = delta_full.clone()
    delta_live[bad_ready:].fill_(float("nan"))

    def _finish():
        timeline.append(("wait_pending_chunk_combine", T - bad_ready))
        delta_live[bad_ready:].copy_(delta_full[bad_ready:])

    rt.register_pending_chunk_combine(
        rt.PendingChunkCombine(
            tensor_data_ptr=delta_live.data_ptr(),
            ready_rows=bad_ready,
            done_event=types.SimpleNamespace(wait=_finish),
            keepalive=(delta_live,),
        )
    )
    layer = types.SimpleNamespace(
        use_sequence_parallel=False,
        use_attn_res=True,
        _defer_last_combine_mode=3,
        is_block_write_layer=False,
        block_write_idx=0,
        prev_valid_blocks=1,
        self_attention_res_norm=types.SimpleNamespace(weight=nw, variance_epsilon=1e-6),
        self_attention_res_proj=types.SimpleNamespace(weight=qw.unsqueeze(0)),
        input_layernorm=types.SimpleNamespace(weight=ow, variance_epsilon=1e-6),
        self_attn=types.SimpleNamespace(),
    )
    ref = _reference_attn_res(
        prefix.clone(),
        delta_full,
        blocks.clone(),
        nw,
        qw,
        ow,
        num_blocks=1,
        block_write_idx=-1,
        eps=1e-6,
        output_norm_eps=1e-6,
    )
    res = fn_defer3(layer, positions, delta_live, blocks, prefix)
    assert res is not None
    norm_out, attn_done = res
    assert attn_done is False
    assert torch.equal(norm_out, ref)
    assert timeline[0][0] == "wait_pending_chunk_combine"
    assert not rt.has_pending_chunk_combine()


def test_unsupported_self_attn_falls_back_to_level2_split(monkeypatch):
    """Unsupported attention module (e.g. packed DSA decode or plain MLA) falls
    back identically to Level 2 (`attn_res[:ready]` -> wait -> `attn_res[ready:]`)."""
    timeline: list[tuple[str, int]] = []
    ring_mod, envs_mod, _ = _load_ring_hop_with_stubs(
        monkeypatch, ring=None, ring_hop_enabled=False, timeline=timeline
    )
    rt = _make_pending_runtime()
    fn_defer3, _, _ = _extract_decoder_defer3(
        ring_mod,
        rt,
        envs_mod,
        timeline=timeline,
        sp_all_gather_fn=lambda x: x,
        sp_reduce_scatter_fn=lambda x: x,
    )
    torch.manual_seed(505)
    T, H, ready = 1024, 128, 512
    prefix = (torch.randn(T, H) * 0.2).to(torch.bfloat16)
    delta_full = (torch.randn(T, H) * 0.2).to(torch.bfloat16)
    blocks = (torch.randn(T, 1, H) * 0.2).to(torch.bfloat16)
    nw = torch.ones(H, dtype=torch.bfloat16)
    qw = torch.ones(H, dtype=torch.bfloat16)
    ow = torch.ones(H, dtype=torch.bfloat16)
    positions = torch.arange(T, dtype=torch.long)

    delta_live = delta_full.clone()
    delta_live[ready:].fill_(float("nan"))

    def _finish():
        timeline.append(("wait_pending_chunk_combine", T - ready))
        delta_live[ready:].copy_(delta_full[ready:])

    rt.register_pending_chunk_combine(
        rt.PendingChunkCombine(
            tensor_data_ptr=delta_live.data_ptr(),
            ready_rows=ready,
            done_event=types.SimpleNamespace(wait=_finish),
            keepalive=(delta_live,),
        )
    )
    layer = types.SimpleNamespace(
        use_sequence_parallel=False,
        use_attn_res=True,
        _defer_last_combine_mode=3,
        is_block_write_layer=False,
        block_write_idx=0,
        prev_valid_blocks=1,
        self_attention_res_norm=types.SimpleNamespace(weight=nw, variance_epsilon=1e-6),
        self_attention_res_proj=types.SimpleNamespace(weight=qw.unsqueeze(0)),
        input_layernorm=types.SimpleNamespace(weight=ow, variance_epsilon=1e-6),
        self_attn=types.SimpleNamespace(_packed=object()),
    )
    ref = _reference_attn_res(
        prefix.clone(),
        delta_full,
        blocks.clone(),
        nw,
        qw,
        ow,
        num_blocks=1,
        block_write_idx=-1,
        eps=1e-6,
        output_norm_eps=1e-6,
    )
    res = fn_defer3(layer, positions, delta_live, blocks, prefix)
    assert res is not None
    norm_out, attn_done = res
    assert attn_done is False
    assert torch.equal(norm_out, ref)
    assert timeline == [
        ("attn_res", ready),
        ("wait_pending_chunk_combine", T - ready),
        ("attn_res", T - ready),
    ]
    assert not rt.has_pending_chunk_combine()


def test_phase3a_exception_aborts_comm_only_and_cleans_ring_hop_lock(monkeypatch):
    """If an exception/OOM happens during Phase 3A head projection BEFORE
    `wait_pending_chunk_combine`, `_abort_pending_combine_comm_only` runs
    without launching deferred tail GEMMs and `_RING_HOP_ACTIVE_DEVICES` is
    cleaned up."""
    timeline: list[tuple[str, int]] = []
    world, rank, shard_rows, ready_rows, hidden = 4, 1, 1024, 512, 256
    peer_shards = torch.zeros((world * shard_rows, hidden), dtype=torch.bfloat16)
    ring = _FakeStreamedRing(
        world_size=world,
        rank=rank,
        peer_shards=peer_shards,
        timeline=timeline,
        allow_mxfp8_direct=True,
    )
    ring_mod, envs_mod, _ = _load_ring_hop_with_stubs(
        monkeypatch,
        ring=ring,
        tp_size=world,
        tp_rank=rank,
        ring_hop_enabled=True,
        timeline=timeline,
    )
    rt = _make_pending_runtime()
    fn_defer3, _, _ = _extract_decoder_defer3(
        ring_mod,
        rt,
        envs_mod,
        timeline=timeline,
        sp_all_gather_fn=lambda x: x,
        sp_reduce_scatter_fn=lambda x: x,
    )

    events_called: list[str] = []
    delta_live = torch.zeros((shard_rows, hidden), dtype=torch.bfloat16)
    rt.register_pending_chunk_combine(
        rt.PendingChunkCombine(
            tensor_data_ptr=delta_live.data_ptr(),
            ready_rows=ready_rows,
            done_event=types.SimpleNamespace(
                wait=lambda: events_called.append("WAIT_WITH_TAIL_GEMM"),
                abort_wait=lambda: events_called.append("ABORT_COMM_ONLY"),
            ),
            keepalive=(delta_live,),
        )
    )

    local_proj, head_dim, local_heads, in_proj_pad = 128, 64, 2, 14
    in_proj_w = 4 * local_proj + head_dim + local_heads + in_proj_pad
    boom_in_proj = _RecordingLinear(
        torch.zeros((in_proj_w, hidden), dtype=torch.bfloat16),
        name="in_proj_qkvgfab",
        timeline=timeline,
        fail_on_call=1,
    )

    class _BoomKDA(_FakeKimiK3DeltaAttention):
        def __init__(self):
            self.hidden_size = hidden
            self.local_projection_size = local_proj
            self.head_dim = head_dim
            self.local_num_heads = local_heads
            self.in_proj_padding = in_proj_pad
            self.gemm_rs_ar = None
            self.in_proj_qkvgfab = boom_in_proj
            self.f_b_proj = _RecordingLinear(
                torch.zeros((local_proj, head_dim), dtype=torch.bfloat16),
                name="f_b_proj",
                timeline=timeline,
                unquant=True,
            )
            self.o_proj = _RecordingLinear(
                torch.zeros((hidden, local_proj), dtype=torch.bfloat16),
                name="o_proj",
                timeline=timeline,
            )
            self._can_fuse_in_proj_mxfp8 = True
            self._can_fuse_o_norm_o_proj_mxfp8 = False

    nw = torch.ones(hidden, dtype=torch.bfloat16)
    layer = types.SimpleNamespace(
        use_sequence_parallel=True,
        use_attn_res=True,
        _defer_last_combine_mode=3,
        is_block_write_layer=False,
        block_write_idx=0,
        prev_valid_blocks=1,
        self_attention_res_norm=types.SimpleNamespace(weight=nw, variance_epsilon=1e-6),
        self_attention_res_proj=types.SimpleNamespace(weight=nw.unsqueeze(0)),
        input_layernorm=types.SimpleNamespace(weight=nw, variance_epsilon=1e-6),
        self_attn=_BoomKDA(),
    )

    with pytest.raises(RuntimeError, match="injected failure in in_proj_qkvgfab"):
        fn_defer3(
            layer,
            torch.arange(world * shard_rows, dtype=torch.long),
            delta_live,
            torch.zeros((shard_rows, 1, hidden), dtype=torch.bfloat16),
            torch.zeros((shard_rows, hidden), dtype=torch.bfloat16),
        )
    assert events_called == ["ABORT_COMM_ONLY"]
    assert not rt.has_pending_chunk_combine()
    assert len(ring_mod._RING_HOP_ACTIVE_DEVICES) == 0


def test_final_layer_output_attn_res_consumes_pending_cleanly(monkeypatch):
    """After the final MoE layer under Level 3 (no next attention layer),
    `KimiLinearModel.forward`'s `_attn_res_with_pending_combine` consumes the
    pending combine cleanly with exact 0.0 parity and empty TLS."""
    timeline: list[tuple[str, int]] = []
    ring_mod, envs_mod, _ = _load_ring_hop_with_stubs(
        monkeypatch, ring=None, ring_hop_enabled=False, timeline=timeline
    )
    rt = _make_pending_runtime()
    _, _, attn_res_pending = _extract_decoder_defer3(
        ring_mod,
        rt,
        envs_mod,
        timeline=timeline,
        sp_all_gather_fn=lambda x: x,
        sp_reduce_scatter_fn=lambda x: x,
    )
    torch.manual_seed(606)
    T, H, ready = 1024, 128, 640
    prefix = (torch.randn(T, H) * 0.2).to(torch.bfloat16)
    delta_full = (torch.randn(T, H) * 0.2).to(torch.bfloat16)
    blocks = (torch.randn(T, 2, H) * 0.2).to(torch.bfloat16)
    nw = torch.ones(H, dtype=torch.bfloat16)
    qw = torch.ones(H, dtype=torch.bfloat16)

    delta_live = delta_full.clone()
    delta_live[ready:].fill_(float("nan"))

    def _finish():
        timeline.append(("wait_pending_chunk_combine", T - ready))
        delta_live[ready:].copy_(delta_full[ready:])

    rt.register_pending_chunk_combine(
        rt.PendingChunkCombine(
            tensor_data_ptr=delta_live.data_ptr(),
            ready_rows=ready,
            done_event=types.SimpleNamespace(wait=_finish),
            keepalive=(delta_live,),
        )
    )
    ref = _reference_attn_res(
        prefix.clone(),
        delta_full,
        blocks.clone(),
        nw,
        qw,
        None,
        num_blocks=2,
        block_write_idx=-1,
        eps=1e-6,
        output_norm_eps=0.0,
    )
    out = attn_res_pending(
        prefix,
        delta_live,
        blocks,
        nw,
        qw,
        None,
        num_blocks=2,
        block_write_idx=-1,
        eps=1e-6,
        output_norm_eps=0.0,
    )
    assert torch.equal(out, ref)
    assert timeline == [
        ("attn_res", ready),
        ("wait_pending_chunk_combine", T - ready),
        ("attn_res", T - ready),
    ]
    assert not rt.has_pending_chunk_combine()
