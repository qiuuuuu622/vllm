# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regression tests for Kimi K3.1 B300 SM103 Decode Wave 11 patches:

- B300-1: `IndexerStage.run()` forwards `logits_dtype` to
  `torch.ops.vllm.sparse_attn_indexer`, and `VLLM_KIMI_K3_B300_INDEXER_LOGITS_DTYPE`
  overrides `KimiK3DSAIndexer.logits_dtype` only on SM100/SM103 (keeping SM120
  prefill untouched and profiling/decode consistent).
- B300-2: `WideMoE` opt-in `VLLM_KIMI_K3_B300_WIDE_MOE_SHARDED_FRONT` wires
  `WidePublish` + `WideUnpackTrtllm` onto the `B=321..1024` TRTLLM-Gen path
  with fail-closed guards, zero-overhead lazy scratch, and bit-exact Lamport
  publish/unpack/re-arm coverage for `M in {384, 576, 768, 1024}` at TP8/TP16.
- B300-3: `KdaFusedWS` fixes the `bars = smem.allocate(cutlass.Uint64, 12)`
  8-byte-only allocation bug (`allocate_array(Uint64, 12, byte_alignment=8)`
  in both `fused_ws.py` and `specialized.py`, eliminating the 32B OOB SMEM
  write on `done[0..3]` at `T=2`), enforces the 1-CTA/SM 120 KB SMEM occupancy
  floor for small `T=2` windows, and unlocks `q=2` via opt-in
  `VLLM_KIMI_K3_B300_KDA_FUSED_WS_Q2`.
"""

from __future__ import annotations

import ast
import pathlib
from types import SimpleNamespace

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[3]
KIMI = ROOT / "vllm/models/kimi_k3/nvidia"
SD = KIMI / "specialized_decode"


def _extract_functions(
    path: pathlib.Path,
    names: tuple[str, ...],
    extra_globals: dict | None = None,
) -> dict:
    """Compile selected top-level functions/methods from `path` without importing
    CUDA/CUTLASS runtime dependencies on CPU-only hosts."""
    tree = ast.parse(path.read_text())
    selected: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            selected.append(node)
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if (
                    isinstance(item, ast.FunctionDef)
                    and f"{node.name}.{item.name}" in names
                ):
                    selected.append(item)
    mod = ast.Module(body=selected, type_ignores=[])
    ns: dict = {"torch": torch}
    if extra_globals:
        ns.update(extra_globals)
    exec(compile(mod, str(path), "exec"), ns)
    return ns


# ---------------------------------------------------------------------------
# Env var registration check
# ---------------------------------------------------------------------------


def test_wave11_envs_registered():
    src = (ROOT / "vllm/envs.py").read_text()
    for name in (
        "VLLM_KIMI_K3_B300_INDEXER_LOGITS_DTYPE",
        "VLLM_KIMI_K3_B300_WIDE_MOE_SHARDED_FRONT",
        "VLLM_KIMI_K3_B300_KDA_FUSED_WS_Q2",
    ):
        assert f'"{name}":' in src
        assert f"{name}:" in src


# ---------------------------------------------------------------------------
# B300-1: IndexerStage logits_dtype forwarding + SM100/103 override
# ---------------------------------------------------------------------------


def test_b300_1_resolve_indexer_logits_dtype():
    fake_envs = SimpleNamespace(VLLM_KIMI_K3_B300_INDEXER_LOGITS_DTYPE="")
    platform_state = {"cuda": True, "sm100": True}
    fake_platform = SimpleNamespace(
        is_cuda=lambda: platform_state["cuda"],
        is_device_capability_family=lambda fam: platform_state["sm100"] and fam == 100,
    )
    str_to_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}
    ns = _extract_functions(
        KIMI / "dsa.py",
        ("_resolve_kimi_k3_indexer_logits_dtype",),
        {
            "envs": fake_envs,
            "current_platform": fake_platform,
            "STR_DTYPE_TO_TORCH_DTYPE": str_to_dtype,
            "VllmConfig": object,
            "_B300_INDEXER_LOGITS_DTYPES": {
                "bfloat16": torch.bfloat16,
                "bf16": torch.bfloat16,
                "float32": torch.float32,
                "fp32": torch.float32,
            },
        },
    )
    resolve = ns["_resolve_kimi_k3_indexer_logits_dtype"]

    def _cfg(resolved: str):
        return SimpleNamespace(
            attention_config=SimpleNamespace(
                resolve_indexer_logits_dtype=lambda default: resolved
            )
        )

    # Default empty env follows attention_config.
    assert resolve(_cfg("float32")) is torch.float32
    assert resolve(_cfg("bfloat16")) is torch.bfloat16

    # SM100/SM103 honors bfloat16/bf16 and float32/fp32 overrides.
    for val, expected in (
        ("bfloat16", torch.bfloat16),
        ("bf16", torch.bfloat16),
        ("float32", torch.float32),
        ("fp32", torch.float32),
    ):
        fake_envs.VLLM_KIMI_K3_B300_INDEXER_LOGITS_DTYPE = val
        assert resolve(_cfg("float32")) is expected
        assert resolve(_cfg("bfloat16")) is expected

    # Invalid value raises ValueError on SM100/SM103.
    fake_envs.VLLM_KIMI_K3_B300_INDEXER_LOGITS_DTYPE = "float16"
    with pytest.raises(ValueError, match="VLLM_KIMI_K3_B300_INDEXER_LOGITS_DTYPE"):
        resolve(_cfg("float32"))

    # SM120 (non-SM100 family) ignores the B300 override completely.
    platform_state["sm100"] = False
    fake_envs.VLLM_KIMI_K3_B300_INDEXER_LOGITS_DTYPE = "bfloat16"
    assert resolve(_cfg("float32")) is torch.float32


def test_b300_1_indexer_stage_forwards_logits_dtype():
    captured: list[dict] = []

    def _fake_op(*args, **kwargs):
        captured.append({"args": args, "kwargs": kwargs})
        return args[13]  # topk_indices_buffer

    fake_torch = SimpleNamespace(
        float32=torch.float32,
        bfloat16=torch.bfloat16,
        ops=SimpleNamespace(vllm=SimpleNamespace(sparse_attn_indexer=_fake_op)),
    )
    ns = _extract_functions(
        SD / "cutedsl/dsa/indexer_stage.py",
        ("IndexerStage.run",),
        {
            "torch": fake_torch,
            "_encode_layer_name": lambda s: s,
            "is_fp4_cache": lambda cache: False,
            "DIM": 128,
        },
    )
    run_fn = ns["run"]

    def _make_stage(logits_dtype=None, include_attr=True):
        idx = SimpleNamespace(
            k_cache=SimpleNamespace(
                prefix="layer.0.indexer",
                kv_cache=torch.zeros((1, 64, 132), dtype=torch.uint8),
            ),
            scale_fmt=None,
            topk_indices_buffer=torch.zeros((8, 2048), dtype=torch.int32),
            dcp_rank=0,
            dcp_world_size=1,
            cp_kv_cache_interleave_size=1,
            topk_backend="auto",
        )
        if include_attr:
            idx.logits_dtype = logits_dtype
        return SimpleNamespace(
            indexer=idx,
            k_cache_name="layer.0.indexer",
            fp4=False,
            topk=2048,
            max_model_len=1048576,
            max_total=16384,
            query=lambda q, rows: (q[:rows], None),
        )

    projected = torch.zeros((8, 16), dtype=torch.bfloat16)
    q_fp8 = torch.zeros((8, 32, 128), dtype=torch.uint8)
    weights = torch.zeros((8, 32), dtype=torch.float32)

    run_fn(_make_stage(torch.bfloat16), projected, q_fp8, weights)
    assert captured[-1]["kwargs"]["logits_dtype"] is torch.bfloat16
    assert captured[-1]["kwargs"]["topk_backend"] == "auto"

    run_fn(_make_stage(torch.float32), projected, q_fp8, weights)
    assert captured[-1]["kwargs"]["logits_dtype"] is torch.float32

    run_fn(_make_stage(include_attr=False), projected, q_fp8, weights)
    assert captured[-1]["kwargs"]["logits_dtype"] is torch.float32


# ---------------------------------------------------------------------------
# B300-2: WideMoE TRTLLM sharded front guards, scratch, and Lamport bit-exact sim
# ---------------------------------------------------------------------------


def test_b300_2_can_use_trtllm_sharded_front_fail_closed():
    class _Unquant:
        pass

    class _Quant:
        pass

    fake_envs = SimpleNamespace(VLLM_KIMI_K3_B300_WIDE_MOE_SHARDED_FRONT=False)
    ns = _extract_functions(
        SD / "cutedsl/moe/wide.py",
        ("_can_use_trtllm_sharded_front",),
        {
            "envs": fake_envs,
            "UnquantizedLinearMethod": _Unquant,
            "_SHARDED_FRONT_EXPERTS": 896,
            "_SHARDED_FRONT_LATENT": 3584,
            "_SHARDED_FRONT_HIDDEN": 7168,
        },
    )
    eligible = ns["_can_use_trtllm_sharded_front"]

    def _module(
        *,
        experts=896,
        latent=3584,
        hidden=7168,
        gate_dtype=torch.bfloat16,
        down_dtype=torch.bfloat16,
        gate_quant=None,
        down_quant=None,
        gate_bias=None,
        down_bias=None,
        gate_out_dtype=torch.float32,
    ):
        return SimpleNamespace(
            gate=SimpleNamespace(
                quant_method=_Unquant() if gate_quant is None else gate_quant,
                bias=gate_bias,
                out_dtype=gate_out_dtype,
                weight=torch.empty((experts, hidden), dtype=gate_dtype),
            ),
            routed_expert_down_proj=SimpleNamespace(
                quant_method=_Unquant() if down_quant is None else down_quant,
                bias=down_bias,
                weight=torch.empty((latent, hidden), dtype=down_dtype),
            ),
        )

    # Default off.
    assert not eligible(_module(), 8)
    assert not eligible(_module(), 16)

    # Enabled: TP8 and TP16 pass; non-TP8/16 fails closed.
    fake_envs.VLLM_KIMI_K3_B300_WIDE_MOE_SHARDED_FRONT = True
    assert eligible(_module(), 8)
    assert eligible(_module(), 16)
    assert eligible(_module(gate_out_dtype=None), 8)
    assert not eligible(_module(), 4)
    assert not eligible(_module(), 1)

    # Shape/EPLB/quant/dtype/bias/out_dtype fail-closed checks.
    assert not eligible(_module(experts=912), 8)
    assert not eligible(_module(latent=4096), 8)
    assert not eligible(_module(hidden=4096), 8)
    assert not eligible(_module(gate_dtype=torch.float32), 8)
    assert not eligible(_module(down_dtype=torch.float16), 8)
    assert not eligible(_module(gate_quant=_Quant()), 8)
    assert not eligible(_module(down_quant=_Quant()), 8)
    assert not eligible(_module(gate_bias=torch.zeros(896)), 8)
    assert not eligible(_module(down_bias=torch.zeros(3584)), 8)
    assert not eligible(_module(gate_out_dtype=torch.bfloat16), 8)


@pytest.mark.parametrize("tp", [8, 16])
@pytest.mark.parametrize("batch", [384, 576, 768, 1024])
def test_b300_2_wide_publish_and_unpack_trtllm_bit_exact(tp: int, batch: int):
    """Exact index, Lamport sentinel, and bit-level simulation of `pack_front`
    + `WidePublish` + `WideUnpackTrtllm` across `M in {384, 576, 768, 1024}`."""
    cap = 1024
    experts, latent_dim = 896, 3584
    valid = experts // tp
    shard = latent_dim // tp
    pad = -valid % 16
    n = valid + pad + shard
    mailbox_cols = latent_dim + 2 * experts  # 5376 BF16 = 672 x 16B fragments
    sentinel_i32 = -0x80000000  # 0x80000000 = -0.0f

    g = torch.Generator().manual_seed(1000 + tp * 17 + batch)
    # Keep small hidden matmul proxy by using exact FP32 front outputs with edge cases.
    ref_logits = torch.randn((batch, experts), dtype=torch.float32, generator=g)
    ref_latent_fp32 = torch.randn((batch, latent_dim), dtype=torch.float32, generator=g)
    # Inject -0.0f in logits and -0.0 in BF16 latent (Lamport sentinel hazards).
    ref_logits[0, 0] = -0.0
    ref_logits[-1, -1] = -0.0
    ref_latent_fp32[0, 0] = -0.0
    ref_latent_fp32[0, 1] = 0.0
    ref_latent_fp32[-1, -2] = -0.0
    ref_latent_fp32[-1, -1] = 0.0

    # Arm mailbox [1, cap, 5376] BF16 as int32 sentinel.
    mailbox_bf16 = torch.empty((1, cap, mailbox_cols), dtype=torch.bfloat16)
    mailbox_i32 = mailbox_bf16.view(torch.int32)
    mailbox_i32.fill_(sentinel_i32)

    # Track 16-byte (8 BF16) fragment writes to verify 100% disjoint full coverage.
    written_frags = torch.zeros((batch, mailbox_cols // 8), dtype=torch.int32)

    # Simulate WidePublish for every rank in 0..tp-1.
    logits_frags = valid // 4
    total_frags = valid // 4 + shard // 8
    for rank in range(tp):
        front = torch.zeros((batch, n), dtype=torch.float32)
        front[:, :valid] = ref_logits[:, rank * valid : (rank + 1) * valid]
        front[:, n - shard : n] = ref_latent_fp32[:, rank * shard : (rank + 1) * shard]

        # Logit threads: tid in [0, logits_frags).
        for tid in range(logits_frags):
            words = front[:, 4 * tid : 4 * tid + 4].contiguous().view(torch.int32)
            cleaned = torch.where(words == sentinel_i32, torch.zeros_like(words), words)
            col_bf16 = latent_dim + 2 * valid * rank + 8 * tid
            assert col_bf16 % 8 == 0
            col_i32 = col_bf16 // 2
            mailbox_i32[0, :batch, col_i32 : col_i32 + 4] = cleaned
            written_frags[:, col_bf16 // 8] += 1

        # Latent threads: tid in [logits_frags, total_frags).
        for tid in range(logits_frags, total_frags):
            frag = tid - logits_frags
            vals_bf16 = front[
                :, n - shard + 8 * frag : n - shard + 8 * frag + 8
            ].bfloat16()
            # Clean -0.0 bf16 (0x8000) -> +0.0 bf16 (0x0000), matching policy="latent".
            u16 = vals_bf16.view(torch.uint16)
            u16 = torch.where(u16 == 0x8000, torch.zeros_like(u16), u16)
            col_bf16 = shard * rank + 8 * frag
            assert col_bf16 % 8 == 0
            mailbox_bf16[0, :batch, col_bf16 : col_bf16 + 8] = u16.view(torch.bfloat16)
            written_frags[:, col_bf16 // 8] += 1

    # Every single 16B fragment in rows [0..batch-1] written exactly once.
    assert torch.all(written_frags == 1)
    # Zero sentinel words remain in published rows -> poll terminates immediately.
    assert not torch.any(mailbox_i32[0, :batch] == sentinel_i32)

    # Simulate WideUnpackTrtllm (256 threads per token).
    out_latent = torch.empty((batch, latent_dim), dtype=torch.bfloat16)
    out_logits = torch.empty((batch, experts), dtype=torch.float32)
    out_logits_i32 = out_logits.view(torch.int32)

    # Latent chunks: tid < 192 handles tid & tid + 256; tid >= 192 handles tid.
    for tid in range(256):
        chunks = (tid, tid + 256) if tid < 192 else (tid,)
        for chunk in chunks:
            col = chunk * 8
            got = mailbox_i32[0, :batch, col // 2 : col // 2 + 4].clone()
            assert not torch.any(got == sentinel_i32)
            mailbox_i32[0, :batch, col // 2 : col // 2 + 4] = sentinel_i32
            out_latent.view(torch.int32)[:, col // 2 : col // 2 + 4] = got
        if tid < 224:
            col = latent_dim + tid * 8
            got = mailbox_i32[0, :batch, col // 2 : col // 2 + 4].clone()
            assert not torch.any(got == sentinel_i32)
            mailbox_i32[0, :batch, col // 2 : col // 2 + 4] = sentinel_i32
            out_logits_i32[:, tid * 4 : tid * 4 + 4] = got

    # 100% of mailbox (active + inactive rows) is cleanly re-armed to sentinel.
    assert torch.all(mailbox_i32 == sentinel_i32)

    # Bit-exact comparison against cleaned FP32 logits and BF16 latent references.
    exp_logits_i32 = ref_logits.view(torch.int32)
    exp_logits_i32 = torch.where(
        exp_logits_i32 == sentinel_i32, torch.zeros_like(exp_logits_i32), exp_logits_i32
    )
    assert torch.equal(out_logits_i32, exp_logits_i32)

    exp_latent_u16 = ref_latent_fp32.bfloat16().view(torch.uint16)
    exp_latent_u16 = torch.where(
        exp_latent_u16 == 0x8000, torch.zeros_like(exp_latent_u16), exp_latent_u16
    )
    assert torch.equal(out_latent.view(torch.uint16), exp_latent_u16)


def test_b300_2_wide_scratch_lazy_trtllm_buffers():
    ns = _extract_functions(
        SD / "cutedsl/moe/wide.py",
        ("WideScratch.reserve_trtllm", "WideScratch.trtllm_buffers"),
        {"_SHARDED_FRONT_LATENT": 3584, "_SHARDED_FRONT_EXPERTS": 896},
    )

    class _FakeScratch:
        reserve_trtllm = ns["reserve_trtllm"]
        trtllm_buffers = ns["trtllm_buffers"]

        def __init__(self):
            self.empty = lambda s, t=torch.bfloat16: torch.empty(s, dtype=t)
            self.trtllm_latent = self.empty((0, 3584))
            self.trtllm_logits = self.empty((0, 896), torch.float32)
            self.trtllm_bound = False

    s = _FakeScratch()
    assert s.trtllm_latent.numel() == 0 and s.trtllm_logits.numel() == 0

    s.reserve_trtllm(1024)
    assert s.trtllm_latent.shape == (1024, 3584)
    assert s.trtllm_logits.shape == (1024, 896)
    lat, log = s.trtllm_buffers(576)
    assert lat.shape == (576, 3584) and lat.dtype == torch.bfloat16
    assert log.shape == (576, 896) and log.dtype == torch.float32

    # Subsequent layers reserving <= 1024 reuse the bound scratch cleanly.
    s.reserve_trtllm(1024)
    s.reserve_trtllm(768)
    with pytest.raises(RuntimeError, match="grown after binding"):
        s.reserve_trtllm(1025)


# ---------------------------------------------------------------------------
# B300-3: KdaFusedWS bars allocate_array fix + 1-CTA/SM SMEM floor + q=2 gate
# ---------------------------------------------------------------------------


def test_b300_3_kda_ws_bars_use_allocate_array():
    """Both `fused_ws.py` and `specialized.py` must allocate 12 Uint64 barriers
    with `allocate_array`, not `allocate(Uint64, 12)` (which only allocates 8 B
    and caused the 32B SMEM OOB fault on `done[0..3]` at `T = 2`)."""
    for rel in ("cutedsl/kda/fused_ws.py", "cutedsl/kda/specialized.py"):
        src = (SD / rel).read_text()
        assert "smem.allocate(cutlass.Uint64, 12)" not in src, rel
        assert (
            "bars = smem.allocate_array(cutlass.Uint64, 12, byte_alignment=8)" in src
        ), rel
    fused_src = (SD / "cutedsl/kda/fused_ws.py").read_text()
    assert "smem.allocate(cutlass.Uint8, pad)" not in fused_src
    assert "smem.allocate_array(cutlass.Uint8, pad, byte_alignment=16)" in fused_src


def test_b300_3_kda_fused_ws_smem_math_and_floor():
    ns = _extract_functions(
        SD / "cutedsl/kda/fused_ws.py",
        (
            "operand_bytes",
            "staging_bytes",
            "exact_smem_bytes",
            "smem_pad_bytes",
            "shared_bytes",
        ),
        {
            "K": 128,
            "PAGE_BYTES": 128 * 128 * 4,
            "SMEM_LIMIT": 227 * 1024,
            "SMEM_MIN_1CTA": 118 * 1024,
            "META": 8,
            "pair_count": lambda t: t * t,
        },
    )
    exact = ns["exact_smem_bytes"]
    pad = ns["smem_pad_bytes"]
    shared = ns["shared_bytes"]

    # Small test shape (RQ=2, win=4, bf16, T=2): exact < 118 KB -> padded to 118 KB.
    raw_small = exact(2, 2, True, 4, 2)
    pad_small = pad(2, 2, True, 4, 2)
    assert raw_small == 111776
    assert pad_small > 0 and pad_small % 16 == 0
    assert raw_small + pad_small >= 118 * 1024 > 114 * 1024
    assert shared(2, 2, True, 4, 2) == 118 * 1024 + 1024 <= 227 * 1024

    # Small FP32 test shape (RQ=2, win=4, fp32, T=2): exact = 117920 < 118 KB -> padded.
    assert exact(2, 2, True, 4, 4) == 117920
    assert pad(2, 2, True, 4, 4) > 0
    assert exact(2, 2, True, 4, 4) + pad(2, 2, True, 4, 4) >= 118 * 1024

    # Production B300 K3.1 shape (RQ=5, win=7, fp32): already >= 118 KB -> 0 padding!
    for t in (2, 3, 4, 5):
        assert pad(t, 5, True, 7, 4) == 0
        assert shared(t, 5, True, 7, 4) <= 227 * 1024

    # T >= 3 with RQ=2, win=4, bf16 also needs 0 padding.
    for t in (3, 4, 5):
        assert pad(t, 2, True, 4, 2) == 0


def test_b300_3_prepared_core_q2_env_gate():
    fake_envs = SimpleNamespace(VLLM_KIMI_K3_B300_KDA_FUSED_WS_Q2=False)

    class _FakeWS:
        def __init__(self, *args):
            self.args = args

    class _FakeFused:
        def __init__(self, *args):
            self.args = args

    fake_cuda = SimpleNamespace(
        get_device_properties=lambda dev: SimpleNamespace(multi_processor_count=152)
    )
    fake_torch = SimpleNamespace(
        empty=torch.empty,
        bfloat16=torch.bfloat16,
        float32=torch.float32,
        cuda=fake_cuda,
    )
    fused_ws_ns = _extract_functions(
        SD / "cutedsl/kda/fused_ws.py",
        ("operand_bytes", "staging_bytes", "exact_smem_bytes", "shared_bytes"),
        {
            "K": 128,
            "PAGE_BYTES": 128 * 128 * 4,
            "SMEM_LIMIT": 227 * 1024,
            "SMEM_MIN_1CTA": 118 * 1024,
            "META": 8,
            "pair_count": lambda t: t * t,
        },
    )
    fake_fused_ws = SimpleNamespace(
        shared_bytes=fused_ws_ns["shared_bytes"],
        SMEM_LIMIT=227 * 1024,
    )
    ns = _extract_functions(
        SD / "cutedsl/kda/prepared.py",
        ("kind_of", "replays", "fused_split", "stream_layout", "core"),
        {
            "torch": fake_torch,
            "envs": fake_envs,
            "FUSED_ITEMS": {12: 192},
            "FUSED_DEFAULT_ITEMS": 384,
            "FUSED_SPLIT": ((48, 8), (96, 4), (192, 2), (1 << 30, 1)),
            "FUSED_WS_ITEMS": 192,
            "fused_ws": fake_fused_ws,
            "KdaFusedWS": _FakeWS,
            "KdaFused": _FakeFused,
        },
    )
    core_fn = ns["core"]

    def _specs(heads: int, reqs: int, tokens: int, rq: int = 5, win: int = 7):
        batch = reqs * tokens
        dim = heads * 128
        pitch = 4 * dim + 128 + heads
        pitch = ((pitch + 15) // 16) * 16
        specs = [None] * 16
        specs[0] = ((batch, 3 * dim), (pitch, 1), torch.bfloat16)
        specs[3] = ((reqs + 1, 3 * dim, win), (3 * dim * win, win, 1), torch.float32)
        specs[15] = (
            (reqs + 1, heads, rq, 128),
            (heads * rq * 128, rq * 128, 128, 1),
            torch.float32,
        )
        return tuple(specs)

    # Default off: q=2 takes KdaFused; q=3 takes KdaFusedWS.
    k_q2_off = core_fn(_specs(12, 64, 2), 12, 0, False, 0, 2, True, fused=True)
    assert isinstance(k_q2_off, _FakeFused)
    k_q3_off = core_fn(_specs(12, 64, 3), 12, 0, False, 0, 3, True, fused=True)
    assert isinstance(k_q3_off, _FakeWS)

    # Opt-in on: q=2 with items >= 192 takes KdaFusedWS!
    fake_envs.VLLM_KIMI_K3_B300_KDA_FUSED_WS_Q2 = True
    k_q2_on_r64 = core_fn(_specs(12, 64, 2), 12, 0, False, 0, 2, True, fused=True)
    assert isinstance(k_q2_on_r64, _FakeWS)
    k_q2_on_r16 = core_fn(_specs(12, 16, 2), 12, 0, False, 0, 2, True, fused=True)
    assert isinstance(k_q2_on_r16, _FakeWS)
    # Also test H=96, R=4 (items=384 >= FUSED_DEFAULT_ITEMS, RQ=2, win=4).
    k_q2_small = core_fn(
        _specs(96, 4, 2, rq=2, win=4), 96, 0, False, 0, 2, True, fused=True
    )
    assert isinstance(k_q2_small, _FakeWS)
