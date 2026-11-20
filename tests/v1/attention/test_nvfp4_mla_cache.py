# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.v1.attention.ops.nvfp4_mla_cache import (
    nvfp4_latent_rotation,
    nvfp4_mla_row_bytes,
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
@pytest.mark.parametrize("rope_dim", [0, 64])
def test_rows_match_reference_quantizer(rope_dim: int):
    torch.manual_seed(0)
    num_tokens, block_size, num_blocks = 200, 64, 8
    row_bytes = nvfp4_mla_row_bytes(rope_dim)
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
    row_bytes = nvfp4_mla_row_bytes(rope_dim)
    latent = torch.randn(num_rows, 512, device="cuda", dtype=torch.bfloat16)
    k_pe = torch.randn(num_rows, rope_dim, device="cuda", dtype=torch.bfloat16)
    cache = torch.zeros(num_rows // 64, 64, row_bytes, dtype=torch.uint8, device="cuda")
    rotation = nvfp4_latent_rotation(512, torch.device("cuda")) if rotate else None
    slots = torch.arange(num_rows, device="cuda")
    write_nvfp4_mla_cache(latent, k_pe, cache, slots, rotation)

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
