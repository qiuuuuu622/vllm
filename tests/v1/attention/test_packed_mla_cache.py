# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.v1.attention.ops.packed_mla_cache import (
    latent_rotation,
    packed_mla_row_bytes,
    write_mxfp6_mla_cache,
    write_nvfp4_mla_cache,
)

E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])


def _reference(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scale bytes, decoded values and the tie mask of the NVFP4 row quantizer."""
    blocks = x.float().view(-1, 32, 16)
    amax = blocks.abs().amax(-1, keepdim=True)
    sf = (amax / 6).clamp_min(2.0**-9).to(torch.float8_e4m3fn)
    q = blocks / sf.float()
    grid = E2M1.to(x.device)
    dist = (q.abs().clamp_max(6)[..., None] - grid).abs()
    nearest = grid[dist.argmin(-1)] * q.sign()
    top2 = dist.topk(2, largest=False).values
    ties = (top2[..., 1] - top2[..., 0]) < 1e-5
    decoded = (nearest * sf.float()).view(x.shape[0], 512)
    return sf.view(torch.uint8).view(-1, 32), decoded, ties.view(x.shape[0], 512)


def _decode(rows: torch.Tensor) -> torch.Tensor:
    lut = torch.cat((E2M1, -E2M1)).to(rows.device)
    nibbles = torch.stack((rows[:, :256] & 15, rows[:, :256] >> 4), -1).view(-1, 32, 16)
    scales = rows[:, 256:288].contiguous().view(torch.float8_e4m3fn).float()
    return (lut[nibbles.long()] * scales[..., None]).view(-1, 512)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("fmt", ["nvfp4_ds_mla", "mxfp6_ds_mla"])
def test_fused_rotation_preserves_packed_basis_rows(fmt):
    # A signed basis selects one Hadamard row; compare the full wire record.
    width = 512
    x = torch.eye(width, device="cuda", dtype=torch.bfloat16)
    x[::2] *= -8
    x[0].zero_()
    ref = latent_rotation(width, x.device).clone()
    ref[::2] *= -8
    ref[0].zero_()
    slots = torch.arange(width - 1, -1, -1, device=x.device)
    slots[1] = -1
    row_bytes = packed_mla_row_bytes(fmt, 0)
    packed = torch.full((8, 64, row_bytes), 0xA5, dtype=torch.uint8, device=x.device)
    expected = torch.full_like(packed, 0xA5)
    if fmt == "nvfp4_ds_mla":
        pe = x[:, :0]
        write_nvfp4_mla_cache(x, pe, packed, slots, rotate=True)
        write_nvfp4_mla_cache(ref, pe, expected, slots)
    else:
        write_mxfp6_mla_cache(x, packed, slots, rotate=True)
        write_mxfp6_mla_cache(ref, expected, slots)
    assert torch.equal(packed, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rope_dim", [0, 64])
def test_rows_match_reference_quantizer(rope_dim: int):
    torch.manual_seed(0)
    num_tokens, block_size, num_blocks = 200, 64, 8
    row_bytes = packed_mla_row_bytes("nvfp4_ds_mla", rope_dim)
    # Mixed magnitudes, including a zero block and blocks below the smallest
    # normal E4M3 scale.
    x = torch.randn(num_tokens, 512, device="cuda") * torch.logspace(
        -3, 2, num_tokens, device="cuda"
    ).unsqueeze(1)
    x[0, :16] = 0
    x = x.to(torch.bfloat16)
    k_pe = torch.randn(num_tokens, 1, rope_dim, device="cuda", dtype=torch.bfloat16)
    # Another layer's page sits between this cache's blocks.
    storage = torch.zeros(
        num_blocks, 2, block_size, row_bytes, dtype=torch.uint8, device="cuda"
    )
    cache = storage[:, 0]
    slots = torch.randperm(num_blocks * block_size, device="cuda")[:num_tokens]
    slots[5] = -1
    write_nvfp4_mla_cache(x, k_pe.flatten(1), cache, slots)

    rows = cache.reshape(-1, row_bytes)[slots.clamp_min(0)]
    written = slots >= 0
    sf_bytes, expected, ties = _reference(x)
    assert torch.equal(rows[written, 256:288], sf_bytes[written])
    agree = (_decode(rows) == expected) | ties
    assert agree[written].all()
    rope = rows[:, 288:].contiguous().view(torch.bfloat16)
    assert torch.equal(rope[written], k_pe.flatten(1)[written])
    # Only the written rows of this cache change; every scale byte is nonzero.
    assert not storage[:, 1].any()
    assert cache.reshape(-1, row_bytes).any(-1).sum() == written.sum()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="requires SM120",
)
@pytest.mark.parametrize("rope_dim", [0, 64])
@pytest.mark.parametrize("route", ["decode", "sg"])
@pytest.mark.parametrize("rotate", [False, True])
def test_flashinfer_sm120_reads_written_rows(rope_dim: int, route: str, rotate: bool):
    flashinfer_glm_nvfp4 = pytest.importorskip(
        "flashinfer.mla._sparse_mla_glm_nvfp4_sm120"
    )
    torch.manual_seed(1)
    num_rows, heads, tokens, topk = 512, 16, 3, 128
    row_bytes = packed_mla_row_bytes("nvfp4_ds_mla", rope_dim)
    latent = torch.randn(num_rows, 512, device="cuda", dtype=torch.bfloat16)
    k_pe = torch.randn(num_rows, rope_dim, device="cuda", dtype=torch.bfloat16)
    cache = torch.zeros(num_rows // 64, 64, row_bytes, dtype=torch.uint8, device="cuda")
    rotation = latent_rotation(512, torch.device("cuda")) if rotate else None
    slots = torch.arange(num_rows, device="cuda")
    write_nvfp4_mla_cache(latent, k_pe, cache, slots, rotate=rotate)

    stored = _decode(cache.view(-1, row_bytes))
    # The reference attends the stored latents in the original basis.
    kv = torch.cat(
        (stored if rotation is None else stored @ rotation.T, k_pe.float()), -1
    )
    q = torch.randn(tokens, heads, 512 + rope_dim, device="cuda", dtype=torch.bfloat16)
    indices = torch.randint(num_rows, (tokens, topk), device="cuda", dtype=torch.int32)
    scores = torch.einsum("thd,tkd->thk", q.float(), kv[indices.long()]) * 0.1
    expected = torch.einsum("thk,tkd->thd", scores.softmax(-1), kv[indices.long()])

    output = torch.empty(tokens, heads, 512, device="cuda", dtype=torch.bfloat16)
    q_kernel = q
    if rotation is not None:
        # The layer's rotated W_UK hands the kernel q_latent @ R.
        q_kernel = torch.cat(
            ((q[..., :512].float() @ rotation).to(q.dtype), q[..., 512:]), -1
        )
    flashinfer_glm_nvfp4.SparseMLAGlmNvfp4Sm120Wrapper().run(
        q_kernel,
        cache,
        indices,
        output,
        0.1,
        kv_global_scale=torch.ones(1, device="cuda"),
        kernel_variant=route,
    )
    # The kernels compute in FP8 (Q, the expanded latent and P): about 5%
    # relative error here, while a misread layout decorrelates the output.
    expected = expected[..., :512]
    result = output.float() if rotation is None else output.float() @ rotation.T
    err = (result - expected).norm() / expected.norm()
    assert err < 0.1, f"relative error {err:.4f}"


def _decode_mxfp6(rows: torch.Tensor) -> torch.Tensor:
    triples = rows[:, :384].view(-1, 128, 3).to(torch.int32)
    bits = triples[..., 0] | triples[..., 1] << 8 | triples[..., 2] << 16
    codes = torch.stack([(bits >> (6 * j)) & 63 for j in range(4)], -1).view(-1, 512)
    exponent, mantissa = codes >> 3 & 3, (codes & 7).float()
    magnitude = torch.where(
        exponent == 0, mantissa / 8, (1 + mantissa / 8) * torch.exp2(exponent - 1.0)
    )
    value = torch.where(codes >= 32, -magnitude, magnitude).view(-1, 16, 32)
    scales = torch.exp2(rows[:, 384:400].float() - 127)
    return (value * scales[..., None]).view(-1, 512)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_mxfp6_rows_round_to_the_e2m3_grid():
    torch.manual_seed(0)
    num_tokens, block_size, num_blocks = 200, 64, 8
    x = torch.randn(num_tokens, 512, device="cuda") * torch.logspace(
        -3, 2, num_tokens, device="cuda"
    ).unsqueeze(1)
    x[0, :32] = 0
    x = x.to(torch.bfloat16)
    storage = torch.zeros(
        num_blocks, 2, block_size, 400, dtype=torch.uint8, device="cuda"
    )
    cache = storage[:, 0]
    slots = torch.randperm(num_blocks * block_size, device="cuda")[:num_tokens]
    slots[5] = -1
    write_mxfp6_mla_cache(x, cache, slots)

    written = slots >= 0
    rows = cache.reshape(-1, 400)[slots.clamp_min(0)][written]
    ref = x.float()[written]
    blocks = ref.view(-1, 16, 32)
    # Smallest power-of-two scale with amax <= 7.5 * scale, from the exact FP64
    # quotient's binary exponent; zero blocks take the smallest scale.
    amax = blocks.abs().amax(-1).double()
    mantissa, exponent = torch.frexp(amax / 7.5)
    exponent = torch.where(amax > 0, exponent - (mantissa == 0.5).int(), -126)
    exponent = exponent.clamp(-126, 126).float()
    assert torch.equal(rows[:, 384:400].float(), exponent + 127)
    # Rounding to the nearest E2M3 value: the step is 1/8 below 2, 1/4 below
    # 4 and 1/2 up to 7.5 (in units of the block scale).
    unit = torch.exp2(exponent)[..., None]
    a = blocks.abs() / unit
    half_step = torch.where(a < 2, 1 / 16, torch.where(a < 4, 1 / 8, 1 / 4)) * unit
    err = (_decode_mxfp6(rows).view(-1, 16, 32) - blocks).abs()
    assert (err <= half_step * (1 + 1e-6)).all()
    assert not storage[:, 1].any()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="requires SM120",
)
@pytest.mark.parametrize("route", ["decode", "sg"])
def test_flashinfer_sm120_reads_mxfp6_rows(route: str):
    flashinfer_glm = pytest.importorskip("flashinfer.mla._sparse_mla_glm_nvfp4_sm120")
    torch.manual_seed(1)
    num_rows, heads, tokens, topk = 512, 16, 3, 128
    latent = torch.randn(num_rows, 512, device="cuda", dtype=torch.bfloat16)
    cache = torch.zeros(num_rows // 64, 64, 400, dtype=torch.uint8, device="cuda")
    rotation = latent_rotation(512, torch.device("cuda"))
    write_mxfp6_mla_cache(
        latent, cache, torch.arange(num_rows, device="cuda"), rotate=True
    )

    kv = _decode_mxfp6(cache.view(-1, 400)) @ rotation.T
    q = torch.randn(tokens, heads, 512, device="cuda", dtype=torch.bfloat16)
    indices = torch.randint(num_rows, (tokens, topk), device="cuda", dtype=torch.int32)
    scores = torch.einsum("thd,tkd->thk", q.float(), kv[indices.long()]) * 0.1
    expected = torch.einsum("thk,tkd->thd", scores.softmax(-1), kv[indices.long()])

    output = torch.empty(tokens, heads, 512, device="cuda", dtype=torch.bfloat16)
    flashinfer_glm.SparseMLAGlmNvfp4Sm120Wrapper().run(
        (q.float() @ rotation).to(q.dtype),
        cache,
        indices,
        output,
        0.1,
        kv_global_scale=torch.ones(1, device="cuda"),
        kernel_variant=route,
        kv_format="mxfp6",
    )
    # The expansion to FP8 is exact; Q and P go through FP8.
    err = (output.float() @ rotation.T - expected).norm() / expected.norm()
    assert err < 0.1, f"relative error {err:.4f}"
