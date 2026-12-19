# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for SM120 AttnRes + dual-output MXFP8 fusion (Modes C & D)."""

from __future__ import annotations

import ast
import pathlib

import pytest
import torch

REPO = pathlib.Path(__file__).resolve().parents[3]
ATTN_RES_PY = REPO / "vllm/models/kimi_k3/nvidia/ops/attn_res.py"
MODEL_PY = REPO / "vllm/models/kimi_k3/nvidia/model.py"
WARMUP_PY = REPO / "vllm/model_executor/warmup/kimi_k3_triton_warmup.py"
ENVS_PY = REPO / "vllm/envs.py"
L0_SCRIPT = REPO / "scripts/verify_kimi_k3_attn_res_mxfp8.py"


def _mxfp8_b12x_128_cpu(vals_f32: torch.Tensor):
    """Exact CPU mirror of mxfp8_activation._mxfp8_quantize_b12x_128."""
    n_rows = vals_f32.shape[0]
    vals_g = vals_f32.reshape(n_rows, 4, 32)
    amax = vals_g.abs().amax(dim=-1)
    scaled = amax * (1.0 / 448.0)
    bits = scaled.view(torch.int32)
    mant = bits & 0x7FFFFF
    bits = torch.where(mant != 0, (bits + 0x800000) & 0x7F800000, bits)
    sf = ((bits >> 23) & 0xFF).to(torch.int32)
    sf = torch.where(amax == 0.0, torch.full_like(sf, 127), sf)
    inv_bits = torch.where(
        (sf == 0) | (sf >= 255), torch.zeros_like(sf), (254 - sf) << 23
    ).to(torch.int32)
    inv_scale = inv_bits.view(torch.float32)
    codes_g = (vals_g * inv_scale[..., None]).to(torch.float8_e4m3fn).view(torch.uint8)
    return codes_g.reshape(n_rows, 128), sf.to(torch.uint8)


def _ref_mode_c_masked_swizzle(x: torch.Tensor, *, m_pad: int):
    """CPU mirror of Mode C (_attn_res_kernel FUSE_MXFP8=True, BLOCK_D=8192 masked)."""
    num_tokens, hidden = x.shape
    block_d = 8192
    k_tiles = hidden // 128
    block_k_tiles = block_d // 128
    m_tiles = (m_pad + 127) // 128 if m_pad > 0 else 0

    codes_full = torch.empty((m_pad, hidden), dtype=torch.uint8)
    scales_u8 = torch.empty((m_tiles * k_tiles * 512,), dtype=torch.uint8)
    d_mask = torch.arange(block_d) < hidden

    for row in range(m_tiles * 128):
        m_tile = row // 128
        r4 = (row % 128) // 32
        r32 = row % 32
        if row >= num_tokens:
            if row < m_pad:
                codes_full[row].zero_()
            for kt in range(k_tiles):
                base = (m_tile * k_tiles + kt) * 512 + r32 * 16 + r4 * 4
                scales_u8[base : base + 4] = 127
            continue
        padded = torch.zeros(block_d, dtype=torch.float32)
        padded[:hidden] = x[row].to(torch.bfloat16).to(torch.float32)
        padded = torch.where(d_mask, padded, torch.zeros_like(padded))
        codes, sf = _mxfp8_b12x_128_cpu(padded.view(block_k_tiles, 128))
        codes_full[row] = codes.reshape(block_d)[:hidden]
        for kt in range(k_tiles):
            base = (m_tile * k_tiles + kt) * 512 + r32 * 16 + r4 * 4
            scales_u8[base : base + 4] = sf[kt]
    return codes_full.view(torch.float8_e4m3fn), scales_u8


def _ref_mode_d_7x1024_swizzle(x: torch.Tensor, *, m_pad: int):
    """CPU mirror of Mode D (_attn_res_7168_kernel FUSE_MXFP8=True, 7x[8,128])."""
    num_tokens, hidden = x.shape
    assert hidden == 7168
    k_tiles = 56
    m_tiles = (m_pad + 127) // 128 if m_pad > 0 else 0

    codes_full = torch.empty((m_pad, hidden), dtype=torch.uint8)
    scales_u8 = torch.empty((m_tiles * k_tiles * 512,), dtype=torch.uint8)

    for row in range(m_tiles * 128):
        m_tile = row // 128
        r4 = (row % 128) // 32
        r32 = row % 32
        if row >= num_tokens:
            if row < m_pad:
                codes_full[row].zero_()
            for t in range(7):
                for kt_local in range(8):
                    base = (m_tile * 56 + t * 8 + kt_local) * 512 + r32 * 16 + r4 * 4
                    scales_u8[base : base + 4] = 127
            continue
        row_bf16_f32 = x[row].to(torch.bfloat16).to(torch.float32)
        for t in range(7):
            chunk = row_bf16_f32[t * 1024 : (t + 1) * 1024]
            codes, sf = _mxfp8_b12x_128_cpu(chunk.view(8, 128))
            codes_full[row, t * 1024 : (t + 1) * 1024] = codes.reshape(1024)
            for kt_local in range(8):
                base = (m_tile * 56 + t * 8 + kt_local) * 512 + r32 * 16 + r4 * 4
                scales_u8[base : base + 4] = sf[kt_local]
    return codes_full.view(torch.float8_e4m3fn), scales_u8


def _ref_mxfp8_standalone_swizzled(x: torch.Tensor, *, m_pad: int):
    """Exact copy of mxfp8_activation.mxfp8_quantize_b12x_swizzled_reference math."""
    num_tokens, width = x.shape
    m_tiles = (m_pad + 127) // 128 if m_pad > 0 else 0
    k_tiles = width // 128
    vals = torch.zeros((m_tiles * 128, width), dtype=torch.float32)
    if num_tokens > 0:
        vals[:num_tokens] = x.to(torch.float32)
    codes_all, sf_all = _mxfp8_b12x_128_cpu(vals.view(-1, 128))
    codes = codes_all.view(-1, width)[:m_pad].contiguous().view(torch.float8_e4m3fn)
    sf_u8 = sf_all.view(m_tiles * 128, k_tiles * 4)
    if m_tiles * 128 > m_pad:
        sf_u8[m_pad:] = 127
    swizzled = (
        sf_u8.view(m_tiles, 4, 32, k_tiles, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(-1)
    )
    return codes, swizzled


@pytest.mark.parametrize(
    ("num_tokens", "m_pad"),
    [(1, 1), (17, 32), (128, 128), (135, 144), (256, 256), (259, 272)],
)
def test_mode_c_and_mode_d_swizzled_mxfp8_bit_exact(num_tokens: int, m_pad: int):
    """Verify both Mode C (_attn_res_kernel) and Mode D (_attn_res_7168_kernel)
    match F8_128x4 standalone quantization byte-for-byte including M16/M128 padding."""
    torch.manual_seed(17 + num_tokens)
    x = torch.randn((num_tokens, 7168), dtype=torch.bfloat16)
    x[0, :64] = 0.0  # amax == 0 -> sf = 127 edge case
    ref_codes, ref_scales = _ref_mxfp8_standalone_swizzled(x, m_pad=m_pad)

    c_codes, c_scales = _ref_mode_c_masked_swizzle(x, m_pad=m_pad)
    assert torch.equal(c_codes.view(torch.uint8), ref_codes.view(torch.uint8))
    assert torch.equal(c_scales, ref_scales)

    d_codes, d_scales = _ref_mode_d_7x1024_swizzle(x, m_pad=m_pad)
    assert torch.equal(d_codes.view(torch.uint8), ref_codes.view(torch.uint8))
    assert torch.equal(d_scales, ref_scales)


def test_source_invariants_and_sm120_positive_guard():
    """Verify AST validity, strict SM120 guard, reuse, warmup, and safe defaults."""
    for path in (ATTN_RES_PY, MODEL_PY, WARMUP_PY, ENVS_PY):
        ast.parse(path.read_text(), filename=str(path))

    attn_src = ATTN_RES_PY.read_text()
    mxfp8_imp = "from vllm.model_executor.layers.quantization.utils.mxfp8_activation"
    assert mxfp8_imp in attn_src
    assert "_mxfp8_quantize_b12x_128" in attn_src
    assert "_mxfp8_quantize_b12x_1024" not in attn_src  # no duplicated bit math
    assert "is_device_capability(120)" in attn_src
    assert "is_device_capability_family(120)" not in attn_src
    assert "not (0 <= block_write_idx < num_blocks)" in attn_src
    assert "VLLM_BATCH_INVARIANT" in attn_src
    assert "os.environ" not in attn_src  # uses vllm.envs cleanly
    tree = ast.parse(attn_src)
    fn_7168 = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_attn_res_7168_kernel"
    )
    called_attrs = {
        node.func.attr
        for node in ast.walk(fn_7168)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert "debug_barrier" not in called_attrs

    envs_src = ENVS_PY.read_text()
    assert "VLLM_KIMI_K3_ATTN_RES_7168: bool = False" in envs_src
    assert "VLLM_KIMI_K3_ATTN_RES_MXFP8_FUSE: bool = False" in envs_src

    model_src = MODEL_PY.read_text()
    assert "def can_consume_prequantized_mxfp8(" in model_src
    assert "envs.VLLM_KIMI_K3_ATTN_RES_MXFP8_FUSE" in model_src
    can_consume_body = model_src.split("def can_consume_prequantized_mxfp8(", 1)[1][
        :1100
    ]
    assert "is_device_capability(120)" in can_consume_body
    assert "is_device_capability_family(120)" not in can_consume_body
    assert "def _post_attn_norm_impl(" in model_src

    warmup_src = WARMUP_PY.read_text()
    assert "VLLM_KIMI_K3_ATTN_RES_MXFP8_FUSE" in warmup_src
    assert "attn_res_with_mxfp8" in warmup_src
    assert "is_device_capability(120)" in warmup_src
    assert "(0, False, 0, True, False)" in warmup_src


def _extract_method(path: pathlib.Path, class_name: str, method_name: str, ns: dict):
    tree = ast.parse(path.read_text(), filename=str(path))
    cls_node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name
    )
    fn_node = next(
        n
        for n in cls_node.body
        if isinstance(n, ast.FunctionDef) and n.name == method_name
    )
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(path), "exec"), ns)
    return ns[method_name]


def test_can_consume_prequantized_mxfp8_and_post_attn_norm_wiring():
    """Execute the real AST-extracted `can_consume_prequantized_mxfp8` and
    `_post_attn_norm_impl` methods to verify SM120/M>=256/FUSE/object.__new__ guards."""
    from types import SimpleNamespace

    class _FakeCudaTensor:
        def __init__(self, shape, dtype=torch.bfloat16, is_cuda=True, contiguous=True):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.is_cuda = is_cuda
            self._contiguous = contiguous

        def is_contiguous(self):
            return self._contiguous

    envs_stub = SimpleNamespace(
        VLLM_KIMI_K3_ATTN_RES_MXFP8_FUSE=True,
        VLLM_PREFILL_QUANT_FUSION=True,
        VLLM_BATCH_INVARIANT=False,
    )
    platform_stub = SimpleNamespace(
        is_cuda=lambda: True,
        is_device_capability=lambda cap: cap == 120,
    )
    torch_stub = SimpleNamespace(
        bfloat16=torch.bfloat16,
        Tensor=object,
        compiler=SimpleNamespace(is_compiling=lambda: False),
        cuda=SimpleNamespace(is_current_stream_capturing=lambda: False),
    )
    in_graph = SimpleNamespace(value=False)
    ns_moe = {
        "envs": envs_stub,
        "current_platform": platform_stub,
        "torch": torch_stub,
        "in_cudagraph_capture_or_warmup": lambda: in_graph.value,
    }
    can_consume = _extract_method(
        MODEL_PY, "KimiMoE", "can_consume_prequantized_mxfp8", ns_moe
    )

    # Mock-safe for object.__new__ instances missing _can_share_mxfp8_input
    bare = SimpleNamespace()
    assert can_consume(bare, _FakeCudaTensor((256, 7168))) is False

    moe = SimpleNamespace(_can_share_mxfp8_input=True, use_mega_moe=False)
    assert can_consume(moe, _FakeCudaTensor((256, 7168))) is True
    assert can_consume(moe, _FakeCudaTensor((255, 7168))) is False  # below M=256 gate
    assert can_consume(moe, _FakeCudaTensor((256, 7100))) is False  # not % 128

    # CUDA graph capture and its eager warmup keep the unfused AttnRes
    in_graph.value = True
    assert can_consume(moe, _FakeCudaTensor((256, 7168))) is False
    in_graph.value = False

    # Must stay disabled when opt-in env is False
    envs_stub.VLLM_KIMI_K3_ATTN_RES_MXFP8_FUSE = False
    assert can_consume(moe, _FakeCudaTensor((256, 7168))) is False
    envs_stub.VLLM_KIMI_K3_ATTN_RES_MXFP8_FUSE = True

    # Must stay disabled on SM100 (B300) and SM121
    platform_stub.is_device_capability = lambda cap: False
    assert can_consume(moe, _FakeCudaTensor((256, 7168))) is False
    platform_stub.is_device_capability = lambda cap: cap == 120

    # Verify _post_attn_norm_impl dispatches cleanly to attn_res vs attn_res_with_mxfp8
    calls = []

    def _fake_attn_res(*args, **kwargs):
        calls.append(("attn_res", kwargs["num_blocks"], args[1] is None))
        return "bf16_out"

    def _fake_attn_res_mxfp8(*args, **kwargs):
        calls.append(("attn_res_with_mxfp8", kwargs["num_blocks"], args[1] is None))
        return "bf16_out", "mxfp8_q"

    ns_layer = {
        "torch": torch_stub,
        "QuantizedActivation": object,
        "attn_res": _fake_attn_res,
        "attn_res_with_mxfp8": _fake_attn_res_mxfp8,
    }
    post_impl = _extract_method(
        MODEL_PY, "KimiDecoderLayer", "_post_attn_norm_impl", ns_layer
    )
    w_stub = SimpleNamespace(weight=torch.zeros(1, 4), variance_epsilon=1e-5)
    layer = SimpleNamespace(
        use_attn_res=True,
        is_block_write_layer=False,
        prev_valid_blocks=4,
        mlp_res_norm=w_stub,
        mlp_res_proj=w_stub,
        post_attention_layernorm=w_stub,
    )
    out0, q0, _, _ = post_impl(layer, "h", "res", "pref", fuse_mxfp8=False)
    assert (out0, q0) == ("bf16_out", None)
    out1, q1, _, _ = post_impl(layer, "h", "res", "pref", fuse_mxfp8=True)
    assert (out1, q1) == ("bf16_out", "mxfp8_q")
    assert calls == [("attn_res", 4, False), ("attn_res_with_mxfp8", 4, False)]
