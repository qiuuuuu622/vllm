# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for SM120 Kimi-K3.1 ring-hop bubble & sync fixes:

1. Opt-in env vars & compile factors:
   - `VLLM_KIMI_K3_EMBED_STREAMED_RS` (default False)
   - `VLLM_KIMI_K3_RING_HOP_M16_ZEROCOPY` (default False)
2. `sp_embed_tokens_lossless_rs` streamed lossless BF16 RS + zero-F.pad fallback
   (including `#67` Rule #3 `in_cudagraph_capture_or_warmup()` guard).
3. `_resolve_m16_pad` `min_pad_tokens` override + warmup/capture guard.
4. `run_b12x_mxfp8_prequantized_out` unaligned-M M16 zero-copy direct-out path
   (1D/5D/2D scales, scale pad-row cleaning, warmup/capture guard).
5. `ring_hop_overlap` M16 zero-pad (`M >= 1024`) & direct-out zero-copy dispatch
   for KDA BF16 AG, DSA BF16 AG, and KDA/DSA `o_proj` SP-padded tail chunks.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch

_VLLM_ROOT = Path(__file__).resolve().parents[3]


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
    spec_e = importlib.util.spec_from_file_location("vllm_envs_bubbles_test", envs_path)
    assert spec_e is not None and spec_e.loader is not None
    envs_mod = importlib.util.module_from_spec(spec_e)
    spec_e.loader.exec_module(envs_mod)

    cf_path = _VLLM_ROOT / "vllm/envs_compile_factors.py"
    spec_c = importlib.util.spec_from_file_location("vllm_cf_bubbles_test", cf_path)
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
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    path = _VLLM_ROOT / "vllm/models/kimi_k3/nvidia/ring_hop_overlap.py"
    spec = importlib.util.spec_from_file_location(
        "vllm_bubbles_ring_hop_under_test", path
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
        use_fused_embedding: bool = True,
    ):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.embedding_dim = int(weight.shape[1])
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.reduce_results = reduce_results
        self.parallel_group = parallel_group
        self.use_fused_embedding = use_fused_embedding
        self.shard_indices = types.SimpleNamespace(
            org_vocab_start_index=tp_rank * 16,
            org_vocab_end_index=(tp_rank + 1) * 16,
            num_org_vocab_padding=0,
            added_vocab_start_index=64,
            added_vocab_end_index=64,
        )
        self.unreduced_calls: list[int] = []

    def forward_unreduced(self, input_ids: torch.Tensor) -> torch.Tensor:
        self.unreduced_calls.append(int(input_ids.numel()))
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
            return (torch.mm(x.data.to(torch.bfloat16), self.weight.t()), None)
        return (torch.mm(x, self.weight.t()), None)


class _FakeKimiK3DeltaAttention:
    pass


class _FakeKimiK3DSAAttention:
    pass


class _FakeRing:
    def __init__(
        self,
        *,
        world_size: int = 4,
        rank: int = 1,
        all_shards: torch.Tensor | None = None,
        allow_stream_ag: bool = True,
        allow_stream_rs: bool = True,
        supports_lossless_rs: bool = True,
        bidir_ring_enabled: bool = False,
    ):
        self.world_size = world_size
        self.rank = rank
        self.all_shards = all_shards
        self.allow_stream_ag = allow_stream_ag
        self.allow_stream_rs = allow_stream_rs
        self._supports_lossless_rs = supports_lossless_rs
        self.sharded_min_bytes = 1
        self.disabled = False
        self.runtime = types.SimpleNamespace(bidir_ring_enabled=bidir_ring_enabled)
        self.rs_streamed_calls: list[dict[str, Any]] = []
        self.plain_rs_calls: list[dict[str, Any]] = []
        self.can_stream_rs_calls: list[dict[str, Any]] = []

    def supports_lossless_reduce_scatter(self) -> bool:
        return self._supports_lossless_rs

    def supports_streamed_ag_mxfp8_bf16_dual(self) -> bool:
        return False

    def supports_sharded(self, inp, total_numel, *, min_bytes=0) -> bool:
        return inp.numel() * 2 >= min_bytes

    def reduce_scatter(self, inp: torch.Tensor, *, compressed=None) -> torch.Tensor:
        self.plain_rs_calls.append(
            {"shape": tuple(inp.shape), "compressed": compressed}
        )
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
        if mxfp8_direct or mxfp8_bf16_dual:
            return False
        return self.allow_stream_ag and int(inp.shape[0]) >= min_shard_rows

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
        self.can_stream_rs_calls.append(
            {
                "shard_rows": int(shard_rows),
                "cols": int(cols),
                "min_shard_rows": int(min_shard_rows),
                "compressed": compressed,
            }
        )
        return self.allow_stream_rs and int(shard_rows) >= int(min_shard_rows)

    def all_gather_ring_streamed(self, inp, *, on_chunk_ready, out=None, **kw):
        assert self.all_shards is not None and out is not None
        shard_rows = int(inp.shape[0])
        for hop in range(self.world_size):
            owner = (self.rank - hop) % self.world_size
            r0 = owner * shard_rows
            r1 = r0 + shard_rows
            out[r0:r1].copy_(self.all_shards[r0:r1])
            on_chunk_ready(owner, out[r0:r1])
        return out

    def reduce_scatter_ring_streamed(
        self,
        out: torch.Tensor,
        *,
        produce_chunk,
        slot_bufs=None,
        compressed=None,
    ):
        num_slots = int(slot_bufs.shape[0]) if slot_bufs is not None else 3
        if slot_bufs is None:
            slot_bufs = torch.empty(
                (num_slots, *out.shape), dtype=out.dtype, device=out.device
            )
        order = [(self.rank - 1 - s) % self.world_size for s in range(self.world_size)]
        self.rs_streamed_calls.append(
            {
                "order": list(order),
                "out_shape": tuple(out.shape),
                "slot_bufs_shape": tuple(slot_bufs.shape),
                "compressed": compressed,
            }
        )
        produced: dict[int, torch.Tensor] = {}
        for idx, chunk_idx in enumerate(order):
            slot = idx % num_slots
            # Fill slot with sentinel so missing zero-padding is caught immediately.
            slot_bufs[slot].fill_(7.5)
            produce_chunk(chunk_idx, slot_bufs[slot])
            produced[chunk_idx] = slot_bufs[slot].clone()
        out.copy_(produced[self.rank])
        return out


def _build_stubs(
    monkeypatch,
    *,
    ring: _FakeRing | None,
    ring_hop_enabled: bool = True,
    embed_streamed_rs: bool = False,
    m16_zerocopy: bool = False,
    capturing: bool = False,
    warmup: bool = False,
):
    envs_mod = types.ModuleType("vllm.envs")
    envs_mod.VLLM_KIMI_K3_RING_HOP_OVERLAP = ring_hop_enabled  # type: ignore[attr-defined]
    envs_mod.VLLM_KIMI_K3_EMBED_STREAMED_RS = embed_streamed_rs  # type: ignore[attr-defined]
    envs_mod.VLLM_KIMI_K3_RING_HOP_M16_ZEROCOPY = m16_zerocopy  # type: ignore[attr-defined]
    envs_mod.VLLM_KIMI_K3_DSA_AG_DIRECT_MXFP8 = False  # type: ignore[attr-defined]
    envs_mod.VLLM_BATCH_INVARIANT = False  # type: ignore[attr-defined]
    envs_mod.VLLM_PREFILL_QUANT_FUSION = True  # type: ignore[attr-defined]

    vllm_pkg = types.ModuleType("vllm")
    vllm_pkg.envs = envs_mod  # type: ignore[attr-defined]

    nccl_rs_calls: list[tuple[tuple[int, ...], int]] = []
    dist_mod = types.ModuleType("vllm.distributed")
    dist_mod.__path__ = []  # type: ignore[attr-defined]
    comm = types.SimpleNamespace(pcie_dma_ring=ring)
    dist_mod.get_tp_group = lambda: types.SimpleNamespace(device_communicator=comm)  # type: ignore[attr-defined]

    def _nccl_rs(x: torch.Tensor, dim: int = 0) -> torch.Tensor:
        nccl_rs_calls.append((tuple(x.shape), dim))
        tp_size = ring.world_size if ring is not None else 4
        tp_rank = ring.rank if ring is not None else 1
        chunk = x.shape[0] // tp_size
        return x[tp_rank * chunk : (tp_rank + 1) * chunk].clone()

    dist_mod.tensor_model_parallel_reduce_scatter = _nccl_rs  # type: ignore[attr-defined]

    dev_comm_pkg = types.ModuleType("vllm.distributed.device_communicators")
    dev_comm_pkg.__path__ = []  # type: ignore[attr-defined]
    pcie_t = types.ModuleType("vllm.distributed.device_communicators.pcie_transport")
    pcie_t.TransportContext = types.SimpleNamespace(SM_FREE="sm_free")  # type: ignore[attr-defined]
    pcie_t.dma_ring_wins = lambda *a, **kw: True  # type: ignore[attr-defined]

    fwd_ctx_mod = types.ModuleType("vllm.forward_context")
    fwd_ctx_mod.in_cudagraph_capture_or_warmup = lambda: bool(capturing or warmup)  # type: ignore[attr-defined]

    decode_gemv_mod = types.ModuleType("vllm.model_executor.kernels.linear.decode_gemv")
    decode_gemv_mod.SM12X_DECODE_GEMV = types.SimpleNamespace(max_rows=128)  # type: ignore[attr-defined]

    prequant_out_calls: list[dict[str, Any]] = []
    bf16_out_calls: list[dict[str, Any]] = []
    b12x_mod = types.ModuleType("vllm.model_executor.kernels.linear.mxfp8.b12x")

    def _fake_prequant_out(linear, q_act, out, bias=None) -> bool:
        m = int(q_act.data.shape[0])
        out_pad = getattr(out, "_m16_padded_out", None)
        prequant_out_calls.append(
            {
                "m": m,
                "out_shape": tuple(out.shape),
                "out_pad_shape": None if out_pad is None else tuple(out_pad.shape),
            }
        )
        if (m % 16) != 0 and out_pad is None:
            return False
        if out_pad is not None:
            # Emulate padded GEMM writing garbage into rows [m, m_pad) to verify
            # `_zero_sp_padding_rows` clears them.
            out_pad[m:].fill_(9.0)
        out.copy_(torch.mm(q_act.data.to(torch.bfloat16), linear.weight.t()))
        return True

    def _fake_bf16_out(linear, x, out, *, allow_capture=False) -> bool:
        if isinstance(x, _FakeQuantizedActivation):
            return False
        m = int(x.shape[0])
        out_pad = getattr(out, "_m16_padded_out", None)
        bf16_out_calls.append(
            {
                "m": m,
                "out_shape": tuple(out.shape),
                "out_pad_shape": None if out_pad is None else tuple(out_pad.shape),
            }
        )
        if out_pad is not None:
            out_pad[m:].fill_(9.0)
        out.copy_(torch.mm(x, linear.weight.t()))
        return True

    b12x_mod.run_b12x_mxfp8_prequantized_out = _fake_prequant_out  # type: ignore[attr-defined]
    b12x_mod.apply_cublas_mxfp8_packed_linear_out = _fake_bf16_out  # type: ignore[attr-defined]
    b12x_mod._attach_m16_padded_out = lambda out_v, out_p: setattr(  # type: ignore[attr-defined]
        out_v, "_m16_padded_out", out_p
    )
    b12x_mod._CUBLAS_MXFP8_MIN_M = 1024  # type: ignore[attr-defined]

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

    mxfp8_act_calls: list[dict[str, Any]] = []
    mxfp8_act_mod = types.ModuleType(
        "vllm.model_executor.layers.quantization.utils.mxfp8_activation"
    )

    def _fake_quant(x: torch.Tensor, *, min_pad_tokens: int | None = None):
        mxfp8_act_calls.append(
            {"op": "quant", "m": int(x.shape[0]), "min_pad_tokens": min_pad_tokens}
        )
        return _FakeQuantizedActivation(
            x.to(torch.float8_e4m3fn),
            torch.zeros(1, dtype=torch.uint8),
            x.dtype,
            x.shape,
            "mxfp8_dynamic",
        )

    def _fake_rms_norm_gated(
        x: torch.Tensor,
        g: torch.Tensor,
        weight: torch.Tensor,
        eps: float = 1e-5,
        *,
        activation: str = "sigmoid",
        num_valid_tokens: int | None = None,
        min_pad_tokens: int | None = None,
    ):
        mxfp8_act_calls.append(
            {
                "op": "rms_norm_gated",
                "m": int(x.shape[0]),
                "min_pad_tokens": min_pad_tokens,
            }
        )
        xf = x.float()
        rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        y = (xf * rstd * weight.float() * torch.sigmoid(g.float())).to(torch.bfloat16)
        out_2d = y.reshape(x.shape[0], -1)
        if num_valid_tokens is not None and num_valid_tokens < out_2d.shape[0]:
            out_2d[num_valid_tokens:].zero_()
        return _FakeQuantizedActivation(
            out_2d.to(torch.float8_e4m3fn),
            torch.zeros(1, dtype=torch.uint8),
            torch.bfloat16,
            out_2d.shape,
            "mxfp8_dynamic",
        )

    def _fake_gate_sigmoid_mul(
        attn_out: torch.Tensor,
        gate: torch.Tensor,
        *,
        min_pad_tokens: int | None = None,
    ):
        mxfp8_act_calls.append(
            {
                "op": "gate_sigmoid_mul",
                "m": int(attn_out.shape[0]),
                "min_pad_tokens": min_pad_tokens,
            }
        )
        y = (attn_out.float() * torch.sigmoid(gate.float())).to(torch.bfloat16)
        return _FakeQuantizedActivation(
            y.to(torch.float8_e4m3fn),
            torch.zeros(1, dtype=torch.uint8),
            torch.bfloat16,
            y.shape,
            "mxfp8_dynamic",
        )

    mxfp8_act_mod.quantize_mxfp8_rows_swizzled_activation = _fake_quant  # type: ignore[attr-defined]
    mxfp8_act_mod.quantize_mxfp8_rows_swizzled_with_linear = None  # type: ignore[attr-defined]
    mxfp8_act_mod.rms_norm_gated_mxfp8_swizzled = _fake_rms_norm_gated  # type: ignore[attr-defined]
    mxfp8_act_mod.gate_sigmoid_mul_mxfp8_swizzled = _fake_gate_sigmoid_mul  # type: ignore[attr-defined]

    embed_mod = types.ModuleType("vllm.model_executor.layers.vocab_parallel_embedding")
    embed_mod.VocabParallelEmbedding = _FakeVocabParallelEmbedding  # type: ignore[attr-defined]

    sp_mod = types.ModuleType("vllm.models.common.ops.sequence_parallel")
    sp_mod.sp_reduce_scatter = lambda x: x  # type: ignore[attr-defined]

    ubatch_mod = types.ModuleType("vllm.v1.worker.ubatching")
    ubatch_mod.dbo_enabled = lambda _kind=None: False  # type: ignore[attr-defined]

    kda_mod = types.ModuleType("vllm.models.kimi_k3.nvidia.kda")
    kda_mod.KimiK3DeltaAttention = _FakeKimiK3DeltaAttention  # type: ignore[attr-defined]

    dsa_mod = types.ModuleType("vllm.models.kimi_k3.nvidia.dsa")
    dsa_mod.KimiK3DSAAttention = _FakeKimiK3DSAAttention  # type: ignore[attr-defined]

    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)

    stubs = {
        "vllm": vllm_pkg,
        "vllm.envs": envs_mod,
        "vllm.distributed": dist_mod,
        "vllm.distributed.device_communicators": dev_comm_pkg,
        "vllm.distributed.device_communicators.pcie_transport": pcie_t,
        "vllm.forward_context": fwd_ctx_mod,
        "vllm.model_executor.kernels.linear.decode_gemv": decode_gemv_mod,
        "vllm.model_executor.kernels.linear.mxfp8.b12x": b12x_mod,
        "vllm.model_executor.layers.fusion.quant_activation": quant_act_mod,
        "vllm.model_executor.layers.linear": linear_mod,
        "vllm.model_executor.layers.quantization.utils.quant_utils": qutils_mod,
        "vllm.model_executor.layers.quantization.utils.mxfp8_activation": mxfp8_act_mod,
        "vllm.model_executor.layers.vocab_parallel_embedding": embed_mod,
        "vllm.models.common.ops.sequence_parallel": sp_mod,
        "vllm.v1.worker.ubatching": ubatch_mod,
        "vllm.models.kimi_k3.nvidia.kda": kda_mod,
        "vllm.models.kimi_k3.nvidia.dsa": dsa_mod,
    }
    rec = {
        "nccl_rs_calls": nccl_rs_calls,
        "prequant_out_calls": prequant_out_calls,
        "bf16_out_calls": bf16_out_calls,
        "mxfp8_act_calls": mxfp8_act_calls,
    }
    return stubs, rec


# ---------------------------------------------------------------------------
# 1. Opt-in env vars & compile factors
# ---------------------------------------------------------------------------


def test_opt_in_env_vars_default_off_and_registered(monkeypatch):
    envs_mod, cf_mod = _load_envs_and_compile_factors()
    for name in (
        "VLLM_KIMI_K3_EMBED_STREAMED_RS",
        "VLLM_KIMI_K3_RING_HOP_M16_ZEROCOPY",
    ):
        monkeypatch.delenv(name, raising=False)
        assert getattr(envs_mod, name) is False
        monkeypatch.setenv(name, "1")
        assert getattr(envs_mod, name) is True
        monkeypatch.setenv(name, "0")
        assert getattr(envs_mod, name) is False
        assert name in cf_mod.NOT_COMPILE_FACTORS
        assert name not in cf_mod.COMPILE_FACTORS


# ---------------------------------------------------------------------------
# 2. sp_embed_tokens_lossless_rs streamed lossless RS & zero-F.pad fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("num_tokens", "rank", "use_fused", "bidir"),
    [
        (512, 0, True, False),
        (515, 3, True, False),
        (515, 3, True, True),
        (515, 1, False, False),
    ],
)
def test_sp_embed_tokens_streamed_lossless_rs_parity(
    monkeypatch,
    num_tokens: int,
    rank: int,
    use_fused: bool,
    bidir: bool,
):
    torch.manual_seed(123)
    vocab, hidden, world = 64, 128, 4
    weight = (torch.randn(vocab, hidden) * 0.5).to(torch.bfloat16)
    embed = _FakeVocabParallelEmbedding(
        weight, tp_size=world, tp_rank=rank, use_fused_embedding=use_fused
    )
    ring = _FakeRing(world_size=world, rank=rank, bidir_ring_enabled=bidir)
    stubs, _ = _build_stubs(monkeypatch, ring=ring, embed_streamed_rs=True)
    mod = _load_ring_hop_module(monkeypatch, stubs=stubs)

    fused_calls: list[tuple[int, int]] = []

    def _fake_fused_op(
        out,
        input_ids,
        w,
        org_start,
        org_end,
        org_pad,
        added_start,
        added_end,
    ):
        fused_calls.append((int(out.shape[0]), int(input_ids.numel())))
        out.copy_(w[input_ids % w.shape[0]])

    fake_c = types.SimpleNamespace(vocab_parallel_embedding=_fake_fused_op)
    monkeypatch.setattr(torch.ops, "_C", fake_c, raising=False)

    ids = torch.randint(0, vocab, (num_tokens,), dtype=torch.long)
    out = mod.sp_embed_tokens_lossless_rs(embed, ids)
    assert out is not None

    padded_rows = ((num_tokens + world - 1) // world) * world
    shard_rows = padded_rows // world
    expected_slots = 4 if bidir else 3

    assert len(ring.plain_rs_calls) == 0
    assert len(ring.rs_streamed_calls) == 1
    assert ring.rs_streamed_calls[0]["compressed"] is False
    assert ring.rs_streamed_calls[0]["slot_bufs_shape"] == (
        expected_slots,
        shard_rows,
        hidden,
    )
    assert ring.can_stream_rs_calls[0]["compressed"] is False

    if use_fused:
        assert embed.unreduced_calls == []
        assert sum(n for _, n in fused_calls) == num_tokens
    else:
        assert sum(embed.unreduced_calls) == num_tokens
        assert fused_calls == []

    ref = torch.nn.functional.pad(
        weight[ids % vocab], (0, 0, 0, padded_rows - num_tokens)
    )
    assert torch.equal(out, ref[rank * shard_rows : (rank + 1) * shard_rows])


def test_sp_embed_tokens_non_streamed_zero_fpad_and_guards(monkeypatch):
    torch.manual_seed(7)
    vocab, hidden, world, rank = 64, 128, 4, 3
    weight = (torch.randn(vocab, hidden) * 0.5).to(torch.bfloat16)
    ids = torch.randint(0, vocab, (515,), dtype=torch.long)
    ref = torch.nn.functional.pad(weight[ids % vocab], (0, 0, 0, 1))

    fused_calls: list[int] = []

    def _fake_fused_op(out, input_ids, w, *args):
        fused_calls.append(int(out.shape[0]))
        out.copy_(w[input_ids % w.shape[0]])

    monkeypatch.setattr(
        torch.ops,
        "_C",
        types.SimpleNamespace(vocab_parallel_embedding=_fake_fused_op),
        raising=False,
    )

    # 1. Opt-in flag OFF preserves exact legacy non-streamed path.
    embed_off = _FakeVocabParallelEmbedding(weight, tp_size=world, tp_rank=rank)
    ring_off = _FakeRing(world_size=world, rank=rank, allow_stream_rs=True)
    stubs_off, _ = _build_stubs(monkeypatch, ring=ring_off, embed_streamed_rs=False)
    mod_off = _load_ring_hop_module(monkeypatch, stubs=stubs_off)
    out_off = mod_off.sp_embed_tokens_lossless_rs(embed_off, ids)
    assert out_off is not None
    assert len(ring_off.rs_streamed_calls) == 0
    assert len(ring_off.plain_rs_calls) == 1
    assert embed_off.unreduced_calls == [515]
    assert fused_calls == []
    assert torch.equal(out_off, ref[3 * 129 : 4 * 129])

    # 2. Streamed RS unavailable (e.g. hierarchical RS) with flag ON still
    #    avoids F.pad double-alloc + D2D copy by writing directly into padded buf.
    embed_hier = _FakeVocabParallelEmbedding(weight, tp_size=world, tp_rank=rank)
    ring_hier = _FakeRing(world_size=world, rank=rank, allow_stream_rs=False)
    stubs_hier, _ = _build_stubs(monkeypatch, ring=ring_hier, embed_streamed_rs=True)
    mod_hier = _load_ring_hop_module(monkeypatch, stubs=stubs_hier)

    def _forbid_fpad(*a, **kw):
        raise AssertionError("F.pad must not be called when zero-pad fused path runs")

    monkeypatch.setattr(torch.nn.functional, "pad", _forbid_fpad)
    out_hier = mod_hier.sp_embed_tokens_lossless_rs(embed_hier, ids)
    assert out_hier is not None
    assert len(ring_hier.plain_rs_calls) == 1
    assert ring_hier.plain_rs_calls[0]["compressed"] is False
    assert embed_hier.unreduced_calls == []
    assert fused_calls == [515]
    assert torch.equal(out_hier, ref[3 * 129 : 4 * 129])

    # 3. #67 Rule #3: CUDA graph warmup (capturing=False, warmup=True) & capture
    #    must both return None even when VLLM_KIMI_K3_EMBED_STREAMED_RS=1.
    for cap, wu in ((False, True), (True, False)):
        ring_cg = _FakeRing(world_size=world, rank=rank)
        stubs_cg, _ = _build_stubs(
            monkeypatch,
            ring=ring_cg,
            embed_streamed_rs=True,
            capturing=cap,
            warmup=wu,
        )
        mod_cg = _load_ring_hop_module(monkeypatch, stubs=stubs_cg)
        assert mod_cg.sp_embed_tokens_lossless_rs(embed_hier, ids) is None
        assert len(ring_cg.rs_streamed_calls) == 0


# ---------------------------------------------------------------------------
# 3. _resolve_m16_pad min_pad_tokens override & warmup/capture guard
# ---------------------------------------------------------------------------


def test_resolve_m16_pad_min_pad_tokens_and_warmup_guard(monkeypatch):
    state = {"warmup": False, "zeropad": True, "post_gemm": False}
    fwd_ctx_mod = types.ModuleType("vllm.forward_context")
    fwd_ctx_mod.in_cudagraph_capture_or_warmup = lambda: state["warmup"]  # type: ignore[attr-defined]
    b12x_mod = types.ModuleType("vllm.model_executor.kernels.linear.mxfp8.b12x")
    b12x_mod._m16_zeropad_enabled = lambda: state["zeropad"]  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm.forward_context", fwd_ctx_mod)
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.kernels.linear.mxfp8.b12x", b12x_mod
    )

    class _Envs:
        @property
        def VLLM_PREFILL_POST_GEMM_QUANT(self):
            return state["post_gemm"]

    ns = {"torch": torch, "envs": _Envs()}
    fn = _extract_function(
        "vllm/model_executor/layers/quantization/utils/mxfp8_activation.py",
        "_resolve_m16_pad",
        ns,
    )

    # Default min_pad_tokens=None preserves 4096 floor when post_gemm=False.
    assert fn(1946) == 1946
    assert fn(4098) == 4112
    # Explicit min_pad_tokens=1024 pads 1946 -> 1952 (<1024 and %16==0 untouched).
    assert fn(1946, min_pad_tokens=1024) == 1952
    assert fn(1023, min_pad_tokens=1024) == 1023
    assert fn(1024, min_pad_tokens=1024) == 1024
    # #67 Rule #3: warmup/capture disables padding even with min_pad_tokens=1024.
    state["warmup"] = True
    assert fn(1946, min_pad_tokens=1024) == 1946
    state["warmup"] = False
    # Disabled _m16_zeropad_enabled returns unpadded M.
    state["zeropad"] = False
    assert fn(1946, min_pad_tokens=1024) == 1946


# ---------------------------------------------------------------------------
# 4. run_b12x_mxfp8_prequantized_out M16-padded zero-copy path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scale_layout", ["1d", "5d", "2d"])
@pytest.mark.parametrize("scales_clean", [False, True])
def test_run_b12x_mxfp8_prequantized_out_m16_padded(
    monkeypatch, scale_layout: str, scales_clean: bool
):
    mm_calls: list[dict[str, Any]] = []
    fill_calls: list[tuple[int, int]] = []
    state = {"warmup": False, "zeropad": True}

    def _fake_scaled_mm_out(
        a, b, a_sf, a_st, a_sw, b_sf, b_st, b_sw, bias, out_dtype, *rest, out=None
    ):
        mm_calls.append({"a_shape": tuple(a.shape), "out_shape": tuple(out.shape)})
        out.fill_(2.25)

    def _fake_fill_pad(scale_u8, m, m_pad):
        fill_calls.append((m, m_pad))

    def _get_m16_2d(tensor, m_pad, k):
        p = getattr(tensor, "_m16_padded", None)
        return p if p is not None and tuple(p.shape) == (m_pad, k) else None

    def _get_m16_out(out, m_pad, n):
        p = getattr(out, "_m16_padded_out", None)
        return p if p is not None and tuple(p.shape) == (m_pad, n) else None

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
        "in_cudagraph_capture_or_warmup": lambda: state["warmup"],
        "_m16_zeropad_enabled": lambda: state["zeropad"],
        "_get_m16_padded_2d": _get_m16_2d,
        "_get_m16_padded_out": _get_m16_out,
        "_fill_swizzled_scale_pad_rows": _fake_fill_pad,
        "swizzle_mxfp8_scale": lambda s, m, k: torch.zeros(
            ((m + 127) // 128) * (k // 128) * 512, dtype=torch.uint8
        ),
    }
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    fn = _extract_function(
        "vllm/model_executor/kernels/linear/mxfp8/b12x.py",
        "run_b12x_mxfp8_prequantized_out",
        ns,
    )

    m, m_pad, k, n = 1034, 1040, 256, 64
    m_tiles, k_tiles = (m + 127) // 128, k // 128
    a_full = torch.zeros((m_pad, k), dtype=torch.float8_e4m3fn)
    a_val = a_full[:m]
    a_val._m16_padded = a_full  # type: ignore[attr-defined]
    if scales_clean:
        a_val._m16_scales_clean = True  # type: ignore[attr-defined]

    if scale_layout == "1d":
        scale = torch.zeros((m_tiles * k_tiles * 512,), dtype=torch.uint8)
    elif scale_layout == "5d":
        scale = torch.zeros((m_tiles, k_tiles, 32, 4, 4), dtype=torch.uint8)
    else:
        scale = torch.zeros((m, k // 32), dtype=torch.uint8)

    q_act = _FakeQuantizedActivation(
        a_val, scale, torch.bfloat16, torch.Size((m, k)), "mxfp8_dynamic"
    )
    out_full = torch.empty((m_pad, n), dtype=torch.bfloat16)
    out_view = out_full[:m]
    out_view._m16_padded_out = out_full  # type: ignore[attr-defined]

    layer = types.SimpleNamespace(
        b12x_mxfp8_packed_weight=object(),
        reduce_results=False,
        gather_output=False,
        bias=None,
    )

    assert fn(layer, q_act, out_view) is True
    assert mm_calls == [{"a_shape": (m_pad, k), "out_shape": (m_pad, n)}]
    assert torch.all(out_view == 2.25)
    if scale_layout in ("1d", "5d") and not scales_clean:
        assert fill_calls == [(m, m_pad)]
    else:
        assert fill_calls == []

    # Reject when warmup/capture active, zeropad off, or padded backing absent.
    state["warmup"] = True
    assert fn(layer, q_act, out_view) is False
    state["warmup"] = False
    state["zeropad"] = False
    assert fn(layer, q_act, out_view) is False
    state["zeropad"] = True
    assert fn(layer, q_act, torch.empty((m, n), dtype=torch.bfloat16)) is False
    q_unpadded = _FakeQuantizedActivation(
        torch.zeros((m, k), dtype=torch.float8_e4m3fn),
        scale,
        torch.bfloat16,
        torch.Size((m, k)),
        "mxfp8_dynamic",
    )
    assert fn(layer, q_unpadded, out_view) is False


# ---------------------------------------------------------------------------
# 5. ring_hop_overlap VLLM_KIMI_K3_RING_HOP_M16_ZEROCOPY dispatch & parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("shard_rows", "pad_rows", "m16_zerocopy"),
    [
        (1040, 0, True),  # %16==0, %128!=0 -> KDA BF16 direct-out zero copy
        (1040, 0, False),  # flag OFF -> legacy copy path
        (1034, 0, True),  # %16!=0 -> no 2-GEMM BF16 split, passes min_pad_tokens=1024
        (1024, 3, True),  # SP-padded last chunk 1021 -> m_pad=1024 <= slot_buf
    ],
)
def test_kda_ring_hop_m16_zerocopy_dispatch_and_parity(
    monkeypatch, shard_rows: int, pad_rows: int, m16_zerocopy: bool
):
    torch.manual_seed(55)
    world, rank = 4, 3
    gathered_rows = world * shard_rows
    full_m = gathered_rows - pad_rows
    hidden, local_proj, head_dim, local_heads = 256, 256, 128, 2
    in_proj_pad = 14
    in_proj_w_dim = 4 * local_proj + head_dim + local_heads + in_proj_pad

    full_hidden = (torch.randn(full_m, hidden) * 0.2).to(torch.bfloat16)
    gathered_hidden = torch.nn.functional.pad(
        full_hidden, (0, 0, 0, gathered_rows - full_m)
    )
    local_shard = gathered_hidden[rank * shard_rows : (rank + 1) * shard_rows].clone()
    positions = torch.arange(full_m, dtype=torch.long)

    w_in = (torch.randn(in_proj_w_dim, hidden) * 0.1).to(torch.bfloat16)
    w_fb = (torch.randn(local_proj, head_dim) * 0.1).to(torch.bfloat16)
    w_o = (torch.randn(hidden, local_proj) * 0.1).to(torch.bfloat16)
    o_norm_w = torch.ones(head_dim, dtype=torch.bfloat16)

    ring = _FakeRing(world_size=world, rank=rank, all_shards=gathered_hidden)
    stubs, rec = _build_stubs(monkeypatch, ring=ring, m16_zerocopy=m16_zerocopy)
    mod = _load_ring_hop_module(monkeypatch, stubs=stubs)

    class _MockKDA(_FakeKimiK3DeltaAttention):
        def __init__(self):
            self.hidden_size = hidden
            self.local_projection_size = local_proj
            self.head_dim = head_dim
            self.local_num_heads = local_heads
            self.in_proj_padding = in_proj_pad
            self.gemm_rs_ar = None
            self._can_fuse_in_proj_mxfp8 = False
            self._can_fuse_o_norm_o_proj_mxfp8 = True
            self.in_proj_qkvgfab = _FakeLinear(w_in)
            self.f_b_proj = _FakeLinear(w_fb, unquant=True)
            self.o_proj = _FakeLinear(w_o, reduce_results=False)
            self.o_norm = types.SimpleNamespace(
                weight=o_norm_w, eps=1e-5, activation="sigmoid"
            )

        def forward_preprojected_core(self, proj, g1, *, skip_o_norm=False):
            q = proj[:, :local_proj].view(1, full_m, local_heads, head_dim)
            g2 = g1.view(full_m, local_heads, head_dim)
            return q, g2, full_m

    attn = _MockKDA()
    layer = types.SimpleNamespace(use_sequence_parallel=True, self_attn=attn)
    actual = mod.try_run_ring_hop_attention(layer, local_shard, positions)
    assert actual is not None

    # Check KDA BF16 AG direct-out behavior.
    if m16_zerocopy and (shard_rows % 16) == 0:
        assert len(rec["bf16_out_calls"]) == world
        assert attn.in_proj_qkvgfab.call_count == 0
    else:
        assert len(rec["bf16_out_calls"]) == 0
        assert attn.in_proj_qkvgfab.call_count == world

    # Check min_pad_tokens forwarded to rms_norm_gated_mxfp8_swizzled.
    rms_calls = [c for c in rec["mxfp8_act_calls"] if c["op"] == "rms_norm_gated"]
    assert len(rms_calls) == world
    expected_min_pad = 1024 if m16_zerocopy else None
    assert all(c["min_pad_tokens"] == expected_min_pad for c in rms_calls)

    # Check SP-padded last chunk attaches `_m16_padded_out` and clears pad rows.
    if m16_zerocopy and pad_rows > 0:
        tail_call = [c for c in rec["prequant_out_calls"] if c["m"] < shard_rows]
        assert len(tail_call) == 1
        assert tail_call[0]["out_pad_shape"] == (shard_rows, hidden)
        assert torch.all(actual[shard_rows - pad_rows :] == 0)

    # Bit-exact parity against reference.
    ref_proj = torch.mm(full_hidden, w_in.t())
    ref_g1 = torch.mm(ref_proj[:, 4 * local_proj : 4 * local_proj + head_dim], w_fb.t())
    q = ref_proj[:, :local_proj].view(full_m, local_heads, head_dim).float()
    g2 = ref_g1.view(full_m, local_heads, head_dim).float()
    rstd = torch.rsqrt(q.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
    normed = (q * rstd * o_norm_w.float() * torch.sigmoid(g2)).to(torch.bfloat16)
    ref_o = torch.mm(
        normed.reshape(full_m, local_proj).to(torch.float8_e4m3fn).to(torch.bfloat16),
        w_o.t(),
    )
    ref_o = torch.nn.functional.pad(ref_o, (0, 0, 0, gathered_rows - full_m))
    assert torch.equal(actual, ref_o[rank * shard_rows : (rank + 1) * shard_rows])


def test_dsa_ring_hop_m16_zerocopy_and_warmup_guard(monkeypatch):
    torch.manual_seed(77)
    world, rank, shard_rows, pad_rows = 4, 3, 1024, 3
    gathered_rows = world * shard_rows
    full_m = gathered_rows - pad_rows
    hidden, q_lora, kv_lora, rope, num_heads, v_dim = 256, 128, 64, 64, 2, 128
    qkv_dim = q_lora + kv_lora + rope
    gate_dim = num_heads * v_dim

    full_hidden = (torch.randn(full_m, hidden) * 0.2).to(torch.bfloat16)
    gathered_hidden = torch.nn.functional.pad(
        full_hidden, (0, 0, 0, gathered_rows - full_m)
    )
    local_shard = gathered_hidden[rank * shard_rows : (rank + 1) * shard_rows].clone()
    positions = torch.arange(full_m, dtype=torch.long)

    w_qkv = (torch.randn(qkv_dim, hidden) * 0.1).to(torch.bfloat16)
    w_g = (torch.randn(gate_dim, hidden) * 0.1).to(torch.bfloat16)
    w_o = (torch.randn(hidden, gate_dim) * 0.1).to(torch.bfloat16)

    ring = _FakeRing(world_size=world, rank=rank, all_shards=gathered_hidden)
    stubs, rec = _build_stubs(monkeypatch, ring=ring, m16_zerocopy=True)
    mod = _load_ring_hop_module(monkeypatch, stubs=stubs)

    class _MockMLA:
        def __init__(self):
            self.q_lora_rank = q_lora
            self.kv_lora_rank = kv_lora
            self.qk_rope_head_dim = rope
            self.num_heads = num_heads
            self.v_head_dim = v_dim
            self.fused_qkv_a_proj = _FakeLinear(w_qkv)
            self.g_proj = _FakeLinear(w_g)
            self.o_proj = _FakeLinear(w_o, reduce_results=False)
            self.indexer = None
            self.is_sparse = False
            self.skip_topk = True
            self._can_share_qkv_g_mxfp8_input = True
            self._can_fuse_wkv_index_mxfp8_input = False
            self._can_fuse_gate_o_proj_mxfp8 = True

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

    quant_calls = [c for c in rec["mxfp8_act_calls"] if c["op"] == "quant"]
    gate_calls = [c for c in rec["mxfp8_act_calls"] if c["op"] == "gate_sigmoid_mul"]
    assert len(quant_calls) == world
    assert len(gate_calls) == world
    assert all(c["min_pad_tokens"] == 1024 for c in quant_calls)
    assert all(c["min_pad_tokens"] == 1024 for c in gate_calls)
    # SP-padded tail chunk (1021 rows) uses M16-padded backing slot_buf (1024) and
    # zeroes rows [1021:1024].
    tail_o = [c for c in rec["prequant_out_calls"] if c["m"] == shard_rows - pad_rows]
    assert len(tail_o) == 1
    assert tail_o[0]["out_pad_shape"] == (shard_rows, hidden)
    assert torch.all(actual[shard_rows - pad_rows :] == 0)

    # #67 Rule #3: warmup returns None even when both opt-in flags are ON.
    stubs_wu, _ = _build_stubs(
        monkeypatch,
        ring=ring,
        embed_streamed_rs=True,
        m16_zerocopy=True,
        capturing=False,
        warmup=True,
    )
    mod_wu = _load_ring_hop_module(monkeypatch, stubs=stubs_wu)
    assert mod_wu.try_run_ring_hop_attention(layer, local_shard, positions) is None
