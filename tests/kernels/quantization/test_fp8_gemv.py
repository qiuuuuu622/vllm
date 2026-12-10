# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The FP8 decode GEMV (`cute_dsl/fp8_gemv.py`) against an FP64 reference.

* Weight decoding, exact: rows of `x` that select single columns return
  the load-time BF16 dequantization of those weight columns exactly (as
  values; a negative-zero weight comes back as +0), over every E4M3 code
  and random scale bytes from 1 to 134.
* Decode-step shapes at 1, 6, 24 and 48 rows: within one BF16 ulp of the
  FP64 product of the dequantized weights plus an FP32-accumulation term
  (only the summation order differs); bitwise repeatable.
* Column splits over warps and CTAs (the ticket path), which change only
  the FP32 summation order, and the self-resetting ticket counters.
* The row-expanded scale copy the loader keeps, and CUDA-graph replay.
* FP32 scales of 128 x 128 blocks (block-FP8): the same bound against the
  FP64 product of the unrounded dequantized weights, over shapes and splits.
* Clamped SwiGLU on a gate/up-paired copy: bitwise the plain GEMV of the same
  split followed by the Triton activation kernel, in both output stages.
* A linear layer's copy (`decode_gemv.py`): the row-count dispatch in eager
  mode and in a compiled graph, the policy's pinned splits, the weights and
  steps it declines, reloads under a captured graph, gate/up pairing, and the
  b12x kernels on SM12x.

The kernel uses SM80 instructions only, so any SM80-or-newer GPU runs it.
"""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.has_device_capability(80),
    reason="needs an SM80-or-newer CUDA GPU",
)

DEVICE = "cuda"

# DeepSeek-V4.1-Flash per-rank [N, K] at TP8: fused qkv (q_a, kv, index
# key), q_b without and with the indexer's query projection, wo_b, the shared
# expert's w13 and w2.
SHAPES = [
    (1792, 5120),
    (4096, 1280),
    (8192, 1280),
    (5120, 1024),
    (576, 5120),
    (5120, 288),
]


def _weight(
    n: int, k: int, low: int, high: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random E4M3 bytes (no NaN codes) and UE8M0 bytes in `[low, high]`."""
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    codes = torch.randint(0, 256, (n, k), dtype=torch.uint8, device=DEVICE, generator=g)
    codes[(codes & 0x7F) == 0x7F] -= 1
    scales = torch.randint(
        low, high + 1, (n // 32, k // 32), dtype=torch.uint8, device=DEVICE, generator=g
    )
    return codes, scales


def _dequantize(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """The weight as BF16, as the load-time dequantization computes it: the
    FP32 product of each E4M3 value and its 32 x 32 block's `2^(s - 127)`,
    which is exact, rounded to BF16."""
    factors = torch.exp2(scales.float() - 127.0)
    factors = factors.repeat_interleave(32, 0).repeat_interleave(32, 1)
    return (codes.view(torch.float8_e4m3fn).float() * factors).to(torch.bfloat16)


def _reference(x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor):
    """`x . dequant(W)^T` in FP64."""
    return x.double() @ _dequantize(codes, scales).double().t()


def _bound(x: torch.Tensor, weight: torch.Tensor, want: torch.Tensor) -> torch.Tensor:
    """One BF16 ulp of `want` plus 2^-16 of the sum of absolute products."""
    magnitude = x.double().abs() @ weight.double().abs().t()
    ulp = torch.exp2(torch.floor(torch.log2(want.abs().clamp_min(2.0**-100))) - 7)
    return ulp + magnitude * 2.0**-16


def test_decode_bitwise():
    """Single-column rows of x return dequantized weights exactly."""
    from vllm.model_executor.kernels.linear.cute_dsl import fp8_gemv as gemv

    n, k = 576, 1024
    codes, scales = _weight(n, k, 1, 134, seed=0)
    # Every byte value b at column b of each row of the first 32-row block.
    codes[:32, :256] = torch.arange(256, device=DEVICE, dtype=torch.uint8).view(1, 256)
    codes[(codes & 0x7F) == 0x7F] -= 1
    weight, block_scales = gemv.pack_weight(codes, scales)
    dequantized = _dequantize(codes, scales)
    for start in range(0, k, 48):
        columns = torch.arange(start, min(start + 48, k), device=DEVICE)
        x = torch.zeros(columns.numel(), k, dtype=torch.bfloat16, device=DEVICE)
        x[torch.arange(columns.numel()), columns] = 1.0
        got = gemv.fp8_gemv(x, weight, block_scales)
        assert torch.equal(got.float(), dequantized[:, columns].t().float())


def test_pdl_graph_chain_bitwise():
    """Under programmatic dependent launch, a CUDA graph of GEMVs that each
    read the previous one's output returns the plain launches' bits."""
    from vllm.model_executor.kernels.linear.cute_dsl import fp8_gemv as gemv

    n = k = 1024
    weights = [gemv.pack_weight(*_weight(n, k, 115, 122, seed=s)) for s in range(4)]
    x = torch.randn(
        6, k, generator=torch.Generator(DEVICE).manual_seed(1), device=DEVICE
    ).bfloat16()

    def chain(pdl: bool) -> torch.Tensor:
        y = x
        for weight, scales in weights:
            y = gemv.fp8_gemv(y, weight, scales, pdl=pdl) * 0.03
        return y

    plain = chain(False)
    graph = torch.cuda.CUDAGraph()
    chain(True)
    torch.accelerator.synchronize()
    with torch.cuda.graph(graph):
        out = chain(True)
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(out, plain)


@pytest.mark.parametrize("pdl", [False, True])
@pytest.mark.parametrize(
    "rows,config", [(1, (2, 8, 4)), (6, (2, 8, 4)), (12, (2, 4, 8)), (24, None)]
)
def test_inverse_rope_matches_rotated_input(rows: int, config, pdl: bool):
    """With `InverseRope`, the GEMV on attention heads (inside a padded head
    buffer) returns the bits of the GEMV on the heads the inverse-RoPE kernel
    rotates, for DeepSeek-V4.1's TP8 `wo_a` (8 heads of 512, RoPE on 64)."""
    from vllm.model_executor.kernels.linear.cute_dsl import fp8_gemv as gemv
    from vllm.models.deepseek_v4.common.ops.fused_inv_rope_fp8_quant import (
        fused_inv_rope_fp8_quant,
    )

    heads, head_dim, rope_dim, n = 8, 512, 64, 1024
    g = torch.Generator(DEVICE).manual_seed(rows)
    weight, scales = gemv.pack_weight(*_weight(n, heads * head_dim, 115, 122, seed=3))
    padded = torch.randn(rows, 2 * heads, head_dim, generator=g, device=DEVICE)
    o = padded.bfloat16()[:, :heads]
    angles = torch.rand(4096, rope_dim // 2, generator=g, device=DEVICE) * 6.3
    cos_sin_cache = torch.cat([angles.cos(), angles.sin()], dim=1)
    positions = torch.randint(0, 4096, (rows,), generator=g, device=DEVICE)
    rotated, _ = fused_inv_rope_fp8_quant(
        o,
        positions,
        cos_sin_cache,
        n_groups=1,
        heads_per_group=heads,
        nope_dim=head_dim - rope_dim,
        rope_dim=rope_dim,
        quantize=False,
    )
    split = None if config is None else gemv.GemvConfig(*config)
    want = gemv.fp8_gemv(rotated.flatten(1), weight, scales, config=split)
    got = gemv.fp8_gemv(
        o.as_strided((rows, heads * head_dim), (o.stride(0), 1)),
        weight,
        scales,
        config=split,
        pdl=pdl,
        rope=gemv.InverseRope(head_dim, rope_dim),
        positions=positions,
        cos_sin_cache=cos_sin_cache,
    )
    assert torch.equal(got, want)


@pytest.mark.parametrize("rows", [1, 6, 24, 48])
@pytest.mark.parametrize("n,k", SHAPES)
def test_shapes(n: int, k: int, rows: int):
    from vllm.model_executor.kernels.linear.cute_dsl import fp8_gemv as gemv

    codes, scales = _weight(n, k, 112, 122, seed=n + k)
    weight, block_scales = gemv.pack_weight(codes, scales)
    g = torch.Generator(device=DEVICE).manual_seed(rows)
    x = torch.randn(rows, k, device=DEVICE, generator=g).to(torch.bfloat16)
    got = gemv.fp8_gemv(x, weight, block_scales)
    want = _reference(x, codes, scales)
    dequantized = _dequantize(codes, scales)
    bound = _bound(x, dequantized, want)
    assert ((got.double() - want).abs() <= bound).all()
    again = gemv.fp8_gemv(x, weight, block_scales)
    assert torch.equal(got, again)


@pytest.mark.parametrize(
    "config",
    [
        (1, 8, 1),  # 8 warps over K, 20 CTAs per row block
        (2, 4, 4),  # 10 splits
        (4, 2, 10),  # 8 splits, 10 blocks in flight per warp
        (6, 1, 10),  # 16 splits, one warp per tile
        (3, 2, 8),  # odd tiles per CTA: CTAs start mid scale block
        (2, 8, 4),  # 16 warps, 5 splits
    ],
)
def test_splits(config: tuple[int, int, int]):
    """Every split of the columns gives the reference within the bound;
    the counters are back at zero after each launch."""
    from vllm.model_executor.kernels.linear.cute_dsl import fp8_gemv as gemv

    n, k, rows = 576, 5120, 24
    codes, scales = _weight(n, k, 112, 122, seed=3)
    weight, block_scales = gemv.pack_weight(codes, scales)
    x = torch.randn(rows, k, device=DEVICE).to(torch.bfloat16)
    want = _reference(x, codes, scales)
    bound = _bound(x, _dequantize(codes, scales), want)
    split = gemv.GemvConfig(*config)
    for _ in range(3):
        got = gemv.fp8_gemv(x, weight, block_scales, config=split)
        assert ((got.double() - want).abs() <= bound).all()
    torch.accelerator.synchronize()
    assert not gemv._counters(torch.device(DEVICE).index or 0).any()


def test_expanded_scales_and_graph():
    """The row-expanded scales pack to the same layout; a captured launch
    replays on new inputs."""
    from vllm.model_executor.kernels.linear.cute_dsl import fp8_gemv as gemv

    n, k, rows = 1792, 5120, 6
    codes, scales = _weight(n, k, 112, 122, seed=4)
    weight, block_scales = gemv.pack_weight(codes, scales)
    weight2, block_scales2 = gemv.pack_weight(
        codes.view(torch.float8_e4m3fn), scales.repeat_interleave(32, 0)
    )
    assert torch.equal(weight, weight2) and torch.equal(block_scales, block_scales2)

    x = torch.randn(rows, k, device=DEVICE).to(torch.bfloat16)
    out = torch.empty(rows, n, dtype=torch.bfloat16, device=DEVICE)
    gemv.fp8_gemv(x, weight, block_scales, out=out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gemv.fp8_gemv(x, weight, block_scales, out=out)
    for _ in range(2):
        x.copy_(torch.randn(rows, k, device=DEVICE))
        out.zero_()
        graph.replay()
        assert torch.equal(out, gemv.fp8_gemv(x, weight, block_scales))


@pytest.mark.parametrize("rows", [1, 6, 24])
@pytest.mark.parametrize(
    "n,k,config",
    [
        (576, 5120, (4, 2, 10)),  # 8 splits: the last CTA activates
        (1152, 5120, (8, 1, 4)),  # 40 splits, two pairs per CTA
        (576, 512, (4, 2, 8)),  # one CTA per row block
        (1152, 512, (8, 2, 8)),  # one CTA per row block, two pairs
    ],
)
@pytest.mark.parametrize("alpha,beta", [(1.0, 0.0), (1.702, 1.0)])
def test_gated_silu(n: int, k: int, config, rows: int, alpha: float, beta: float):
    """The activation of a paired copy equals the plain GEMV of the same
    split followed by the Triton activation kernel, bit for bit."""
    from vllm.kernels.triton.activation import silu_and_mul_clamp_pdl
    from vllm.model_executor.kernels.linear.cute_dsl import fp8_gemv as gemv

    codes, scales = _weight(n, k, 116, 121, seed=7)
    weight, factors = gemv.pack_weight(codes, scales)
    g = torch.Generator(DEVICE).manual_seed(7)
    x = torch.randn(rows, k, generator=g, device=DEVICE).bfloat16()
    split = gemv.GemvConfig(*config)
    gate_up = gemv.fp8_gemv(x, weight, factors, config=split)
    # About half the gate and up values clamp.
    act = gemv.GatedSilu(float(gate_up.float().abs().median()), alpha, beta)
    want = torch.empty(rows, n // 2, dtype=torch.bfloat16, device=DEVICE)
    silu_and_mul_clamp_pdl(want, gate_up, act.limit, act.alpha, act.beta)
    paired = gemv.pair_rows(weight, factors)
    for pdl in (False, True):
        got = gemv.fp8_gemv(x, *paired, config=split, pdl=pdl, gated=act)
        assert torch.equal(got, want)
    torch.accelerator.synchronize()
    assert not gemv._counters(torch.device(DEVICE).index or 0).any()


# Per-rank [N, K] of block-FP8 checkpoints at TP8: Qwen3-235B-A22B qkv and o,
# MiniMax-M2 qkv and o, GLM-4.5 qkv.
BLOCK_SHAPES = [(1152, 4096), (4096, 1024), (1024, 3072), (3072, 768), (1792, 5120)]


def _block_fp8(n: int, k: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Random E4M3 bytes (no NaN codes) and FP32 scales of 128 x 128 blocks,
    none a power of two."""
    codes, _ = _weight(n, k, 112, 122, seed)
    g = torch.Generator(device=DEVICE).manual_seed(seed + 1)
    scales = torch.rand(n // 128, k // 128, device=DEVICE, generator=g)
    return codes, scales * 0.01 + 0.001


def _block_dequantize(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """The block-FP8 weight in FP64, unrounded."""
    factors = scales.double().repeat_interleave(128, 0).repeat_interleave(128, 1)
    return codes.view(torch.float8_e4m3fn).double() * factors


@pytest.mark.parametrize("rows", [1, 6, 24, 48])
@pytest.mark.parametrize("n,k", BLOCK_SHAPES)
def test_block_scales(n: int, k: int, rows: int):
    from vllm.model_executor.kernels.linear.cute_dsl import fp8_gemv as gemv

    codes, scales = _block_fp8(n, k, seed=n + k)
    weight = gemv.pack_codes(codes)
    x = torch.randn(rows, k, device=DEVICE).to(torch.bfloat16)
    got = gemv.fp8_gemv(x, weight, scales)
    dequantized = _block_dequantize(codes, scales)
    want = x.double() @ dequantized.t()
    assert ((got.double() - want).abs() <= _bound(x, dequantized, want)).all()
    assert torch.equal(got, gemv.fp8_gemv(x, weight, scales))


@pytest.mark.parametrize("config", [(1, 8, 4), (2, 4, 8), (4, 2, 4), (2, 2, 12)])
def test_block_scale_splits(config: tuple[int, int, int]):
    """Splits of whole 128-column blocks give the reference within the bound;
    the counters are back at zero after each launch."""
    from vllm.model_executor.kernels.linear.cute_dsl import fp8_gemv as gemv

    n, k, rows = 1024, 3072, 24
    codes, scales = _block_fp8(n, k, seed=5)
    weight = gemv.pack_codes(codes)
    x = torch.randn(rows, k, device=DEVICE).to(torch.bfloat16)
    dequantized = _block_dequantize(codes, scales)
    want = x.double() @ dequantized.t()
    for _ in range(3):
        got = gemv.fp8_gemv(x, weight, scales, config=gemv.GemvConfig(*config))
        assert ((got.double() - want).abs() <= _bound(x, dequantized, want)).all()
    torch.accelerator.synchronize()
    assert not gemv._counters(torch.device(DEVICE).index or 0).any()


def _layer(n: int, k: int, seed: int) -> torch.nn.Module:
    """A linear layer as the MXFP8 loader leaves it: E4M3 weights and UE8M0
    scales of 32 x 32 blocks expanded to one row of scales per weight row,
    with its BF16 dequantization for the stand-in kernel."""
    codes, scales = _weight(n, k, 112, 122, seed)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        codes.view(torch.float8_e4m3fn), requires_grad=False
    )
    layer.weight_scale = torch.nn.Parameter(
        scales.repeat_interleave(32, 0), requires_grad=False
    )
    layer.dequantized = _dequantize(codes, scales)
    return layer


def _cublas(layer: torch.nn.Module, x: torch.Tensor, bias) -> torch.Tensor:
    """The layer's own kernel in these tests: cuBLAS on the BF16 weights."""
    return torch.nn.functional.linear(x, layer.dequantized, bias)


def _attach(layer: torch.nn.Module, **policy) -> None:
    from vllm.model_executor.kernels.linear import decode_gemv

    decode_gemv.attach_decode_gemv(
        layer,
        layer.weight.data,
        layer.weight_scale.data,
        decode_gemv.DecodeGemvPolicy(**policy),
        _cublas,
    )


def test_layer_inverse_rope_dispatch():
    """`inverse_rope` runs GEMV-sized steps on the GEMV with the rotation in
    its x load and larger steps on the layer's own kernel after `rotate`."""
    from vllm.model_executor.kernels.linear import decode_gemv
    from vllm.model_executor.kernels.linear.cute_dsl import fp8_gemv as gemv

    heads, head_dim, rope_dim = 8, 512, 64
    layer = _layer(1024, heads * head_dim, seed=5)
    _attach(layer, max_rows=6)
    g = torch.Generator(DEVICE).manual_seed(5)
    angles = torch.rand(256, rope_dim // 2, generator=g, device=DEVICE)
    cos_sin_cache = torch.cat([angles.cos(), angles.sin()], dim=1)
    for rows, on_gemv in ((6, True), (7, False)):
        o = torch.randn(rows, 2 * heads, head_dim, generator=g, device=DEVICE)
        o = o.bfloat16()[:, :heads]
        positions = torch.randint(0, 256, (rows,), generator=g, device=DEVICE)
        x = o.reshape(rows, -1)
        rotated: list[bool] = []

        def rotate(x=x, rotated=rotated) -> torch.Tensor:
            rotated.append(True)
            return x

        got = layer.decode_gemv.inverse_rope(
            o, positions, cos_sin_cache, rope_dim, rotate
        )
        assert bool(rotated) is not on_gemv
        if on_gemv:
            want = gemv.fp8_gemv(
                o.as_strided(x.shape, (o.stride(0), 1)),
                layer.decode_gemv.blocks,
                layer.decode_gemv.scales,
                rope=gemv.InverseRope(head_dim, rope_dim),
                positions=positions,
                cos_sin_cache=cos_sin_cache,
            )
            assert torch.equal(got, want)
        else:
            assert torch.equal(got, _cublas(layer, x, None))
    assert decode_gemv.decode_gemv_of(layer.decode_gemv.index) is layer.decode_gemv


@pytest.mark.parametrize("compiled", [False, True])
def test_layer_dispatch(compiled: bool):
    """Steps of up to `max_rows` rows run on the GEMV, larger ones on the
    layer's own kernel, also in a graph compiled as vLLM compiles models: a
    dynamic row count and no guards, which freeze a Python branch on the row
    count at the traced size."""
    from vllm.model_executor.kernels.linear import decode_gemv
    from vllm.model_executor.kernels.linear.cute_dsl import fp8_gemv as gemv

    n, k = 576, 1024
    layer = _layer(n, k, seed=0)
    _attach(layer, max_rows=24)
    copy = layer.decode_gemv

    def apply(x):
        return decode_gemv.apply_decode_gemv(layer, x)

    if compiled:
        skip_guards = getattr(
            torch.compiler, "skip_all_guards_unsafe", lambda g: [False] * len(g)
        )
        apply = torch.compile(
            apply,
            backend="eager",
            dynamic=True,
            fullgraph=True,
            options={"guard_filter_fn": skip_guards},
        )
    for rows in (6, 24, 25, 64):
        x = torch.randn(rows, k, device=DEVICE).to(torch.bfloat16)
        if rows <= 24:
            want = gemv.fp8_gemv(x, copy.blocks, copy.scales)
        else:
            want = _cublas(layer, x, None)
        assert torch.equal(apply(x), want)


def test_layer_pinned_split():
    """A pin picks the split for its row counts, `default_config` the others;
    past `max_rows` the layer's own kernel runs."""
    from vllm.model_executor.kernels.linear import decode_gemv
    from vllm.model_executor.kernels.linear.cute_dsl import fp8_gemv as gemv
    from vllm.model_executor.kernels.linear.tactic_pins import Pin

    n, k = 576, 1024
    layer = _layer(n, k, seed=1)
    pins = {(n, k, False): (Pin(1, 6, gemv.GemvConfig(2, 2, 4)),)}
    _attach(layer, max_rows=12, pins=pins)
    copy = layer.decode_gemv
    x = torch.randn(6, k, device=DEVICE).to(torch.bfloat16)
    want = gemv.fp8_gemv(x, copy.blocks, copy.scales, config=gemv.GemvConfig(2, 2, 4))
    assert torch.equal(decode_gemv.apply_decode_gemv(layer, x), want)
    x = torch.randn(7, k, device=DEVICE).to(torch.bfloat16)
    want = gemv.fp8_gemv(x, copy.blocks, copy.scales)
    assert torch.equal(decode_gemv.apply_decode_gemv(layer, x), want)
    x = torch.randn(13, k, device=DEVICE).to(torch.bfloat16)
    assert torch.equal(decode_gemv.apply_decode_gemv(layer, x), _cublas(layer, x, None))


@pytest.mark.parametrize(
    "case", ["row scales differ", "scale above 2^7", "weight too large", "unaligned"]
)
def test_layer_declines(case: str):
    """Weights the GEMV cannot take get no copy; rows it cannot read run on
    the layer's own kernel."""
    from vllm.model_executor.kernels.linear import decode_gemv

    n, k = 576, 1024
    layer = _layer(n, k, seed=2)
    if case == "row scales differ":
        layer.weight_scale.data[1, 0] += 1
    elif case == "scale above 2^7":
        layer.weight_scale.data[:32, 0] = 135
    _attach(
        layer,
        max_rows=24,
        max_weight_bytes=n * k - 1 if case == "weight too large" else None,
    )
    x = torch.randn(6, k + 8, device=DEVICE).to(torch.bfloat16)[:, 1 : k + 1]
    if case != "unaligned":
        assert not hasattr(layer, "decode_gemv")
        assert decode_gemv.apply_decode_gemv(layer, x) is None
    else:
        got = decode_gemv.apply_decode_gemv(layer, x)
        assert torch.equal(got, _cublas(layer, x, None))


def test_layer_reload():
    """A reload writes the new packed copy into the first one, which a
    captured CUDA graph reads; weights it can no longer pack fail loudly."""
    from vllm.model_executor.kernels.linear import decode_gemv

    n, k, rows = 576, 1024, 6
    layer = _layer(n, k, seed=3)
    _attach(layer, max_rows=24)
    first = layer.decode_gemv
    x = torch.randn(rows, k, device=DEVICE).to(torch.bfloat16)
    out = torch.empty(rows, n, dtype=torch.bfloat16, device=DEVICE)
    out.copy_(decode_gemv.apply_decode_gemv(layer, x))
    before = out.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out.copy_(decode_gemv.apply_decode_gemv(layer, x))

    fresh = _layer(n, k, seed=4)
    layer.weight, layer.weight_scale = fresh.weight, fresh.weight_scale
    _attach(layer, max_rows=24)
    assert layer.decode_gemv is first
    graph.replay()
    want = decode_gemv.apply_decode_gemv(layer, x)
    assert torch.equal(out, want) and not torch.equal(out, before)

    layer.weight_scale.data[:32, 0] = 135
    with pytest.raises(RuntimeError, match="no longer fit"):
        _attach(layer, max_rows=24)


@pytest.mark.parametrize("compiled", [False, True])
def test_layer_gated_silu(compiled: bool):
    """A paired copy activates steps of up to `max_rows` rows in the GEMV and
    runs larger ones on the layer's own kernel and the activation kernel; its
    plain call takes the layer's own kernel; a reload is paired again."""
    from vllm.model_executor.kernels.linear import decode_gemv
    from vllm.model_executor.kernels.linear.cute_dsl import fp8_gemv as gemv
    from vllm.model_executor.kernels.linear.tactic_pins import Pin
    from vllm.model_executor.layers.activation import silu_and_mul_with_clamp

    n, k, limit = 576, 1024, 3.0
    # The same K split for both copies: the rows' sums match bit for bit.
    policy = dict(
        max_rows=24,
        pins={
            (n, k, False): (Pin(1, 24, gemv.GemvConfig(2, 4, 4)),),
            (n, k, True): (Pin(1, 24, gemv.GemvConfig(4, 4, 4)),),
        },
    )
    layer = _layer(n, k, seed=8)
    _attach(layer, **policy)
    copy = layer.decode_gemv
    plain = (copy.blocks.clone(), copy.scales.clone())
    assert decode_gemv.pair_gate_up(layer) and decode_gemv.pair_gate_up(layer)
    assert copy.pairs

    def apply(x):
        return decode_gemv.apply_gated_silu(layer, x, limit)

    if compiled:
        skip_guards = getattr(
            torch.compiler, "skip_all_guards_unsafe", lambda g: [False] * len(g)
        )
        apply = torch.compile(
            apply,
            backend="eager",
            dynamic=True,
            fullgraph=True,
            options={"guard_filter_fn": skip_guards},
        )
    for rows in (6, 24, 25):
        x = torch.randn(rows, k, device=DEVICE).to(torch.bfloat16)
        if rows <= 24:
            split = gemv.GemvConfig(2, 4, 4)
            gate_up = gemv.fp8_gemv(x, *plain, config=split)
        else:
            gate_up = _cublas(layer, x, None)
        assert torch.equal(apply(x), silu_and_mul_with_clamp(gate_up, limit))
    x = torch.randn(6, k, device=DEVICE).to(torch.bfloat16)
    assert torch.equal(decode_gemv.apply_decode_gemv(layer, x), _cublas(layer, x, None))

    fresh = _layer(n, k, seed=9)
    layer.weight, layer.weight_scale = fresh.weight, fresh.weight_scale
    _attach(layer, **policy)
    assert layer.decode_gemv is copy and not copy.pairs
    plain = (copy.blocks.clone(), copy.scales.clone())
    assert decode_gemv.pair_gate_up(layer)
    gate_up = gemv.fp8_gemv(x, *plain, config=gemv.GemvConfig(2, 4, 4))
    assert torch.equal(apply(x), silu_and_mul_with_clamp(gate_up, limit))


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(120),
    reason="b12x runs on SM12x",
)
def test_b12x_mxfp8_bmm_layer(default_vllm_config):
    """On SM12x the b12x MXFP8 BMM kernel runs a single-group layer
    (`[T, 1, K] -> [T, 1, N]`) as the b12x linear; a layer of more groups
    takes the emulation kernel's BF16 BMM."""
    from vllm.model_executor.kernels.linear import init_mxfp8_linear_kernel
    from vllm.model_executor.kernels.linear.cute_dsl import fp8_gemv as gemv
    from vllm.model_executor.kernels.linear.mxfp8 import b12x
    from vllm.model_executor.kernels.linear.mxfp8.emulation import (
        EmulationMxfp8LinearKernel,
    )
    from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (
        Mxfp8LinearLayerConfig,
    )

    if not b12x.B12xMxfp8BmmLinearKernel.is_supported()[0]:
        pytest.skip("b12x MXFP8 is not available")
    n, k = 1024, 4096
    grouped = init_mxfp8_linear_kernel(weight_shape=(2 * n, k), bmm_batch_size=2)
    assert isinstance(grouped, EmulationMxfp8LinearKernel)
    layer = _layer(n, k, seed=20)
    kernel = b12x.B12xMxfp8BmmLinearKernel(
        Mxfp8LinearLayerConfig(weight_shape=(n, k), bmm_batch_size=1)
    )
    kernel.process_weights_after_loading(layer)
    copy = layer.decode_gemv
    for rows in (6, 64):
        x = torch.randn(rows, 1, k, device=DEVICE).to(torch.bfloat16)
        if rows <= 24:
            want = gemv.fp8_gemv(
                x[:, 0], copy.blocks, copy.scales, config=gemv.GemvConfig(2, 8, 4)
            )
        else:
            want = b12x._apply_b12x_mxfp8_packed_linear(layer, x[:, 0], None)
        assert torch.equal(kernel.apply_weights(layer, x), want[:, None])


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(120),
    reason="b12x runs on SM12x",
)
def test_b12x_mxfp8_layer():
    """On SM12x the b12x MXFP8 kernel runs steps of up to 24 rows on its
    layer's GEMV copy and larger ones on b12x."""
    from vllm.model_executor.kernels.linear.cute_dsl import fp8_gemv as gemv
    from vllm.model_executor.kernels.linear.mxfp8 import b12x

    if not b12x.B12xMxfp8LinearKernel.is_supported()[0]:
        pytest.skip("b12x MXFP8 is not available")
    n, k = 576, 1024
    layer = _layer(n, k, seed=5)
    kernel = object.__new__(b12x.B12xMxfp8LinearKernel)
    kernel.process_weights_after_loading(layer)
    copy = layer.decode_gemv
    for rows in (6, 64):
        x = torch.randn(rows, k, device=DEVICE).to(torch.bfloat16)
        if rows <= 24:
            want = gemv.fp8_gemv(x, copy.blocks, copy.scales, counters=copy.counters)
        else:
            want = b12x._apply_b12x_mxfp8_packed_linear(layer, x, None)
        assert torch.equal(kernel.apply_weights(layer, x), want)


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(120),
    reason="b12x runs on SM12x",
)
def test_b12x_block_fp8_layer(default_vllm_config):
    """On SM12x the b12x block-FP8 kernel runs steps of up to 24 rows on its
    layer's GEMV copy and larger ones on its activation quantization and
    b12x GEMM."""
    from vllm.model_executor.kernels.linear.cute_dsl import fp8_gemv as gemv
    from vllm.model_executor.kernels.linear.scaled_mm import b12x
    from vllm.model_executor.kernels.linear.scaled_mm.BlockScaledMMLinearKernel import (  # noqa: E501
        Fp8BlockScaledMMLinearKernel,
        FP8ScaledMMLinearLayerConfig,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8Dynamic128Sym,
        kFp8Static128BlockSym,
    )

    if not b12x.B12xFp8BlockScaledMMKernel.is_supported()[0]:
        pytest.skip("b12x block-FP8 is not available")
    n, k = 1024, 3072
    codes, scales = _block_fp8(n, k, seed=6)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        codes.view(torch.float8_e4m3fn), requires_grad=False
    )
    layer.weight_scale_inv = torch.nn.Parameter(scales, requires_grad=False)
    layer.weight_block_size = [128, 128]
    kernel = b12x.B12xFp8BlockScaledMMKernel(
        FP8ScaledMMLinearLayerConfig(
            activation_quant_key=kFp8Dynamic128Sym,
            weight_quant_key=kFp8Static128BlockSym,
            weight_shape=(n, k),
            input_dtype=torch.bfloat16,
            out_dtype=torch.bfloat16,
        )
    )
    kernel.process_weights_after_loading(layer)
    copy = layer.decode_gemv
    for rows in (6, 64):
        x = torch.randn(rows, k, device=DEVICE).to(torch.bfloat16)
        if rows <= 24:
            want = gemv.fp8_gemv(x, copy.blocks, copy.scales, counters=copy.counters)
        else:
            want = Fp8BlockScaledMMLinearKernel.apply_weights(kernel, layer, x)
        assert torch.equal(kernel.apply_weights(layer, x), want)
