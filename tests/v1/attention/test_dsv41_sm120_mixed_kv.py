# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 KV on SM120: 528 B MXFP8 sliding-window rows with 528 B MXFP8
or 288 B NVFP4 (`nvfp4_ds_mla`) compressed rows."""

import itertools
import math
import os
from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils import flashinfer as fi_utils
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.mla.sparse_utils import block_stride_rows

WINDOW, SWA_BLOCK, CA_BLOCK, TOPK, HEADS = 128, 32, 64, 512, 8
ROW_BYTES = {"fp8_ds_mla": 528, "nvfp4_ds_mla": 288}
# A packed (BLHNC) block: another layer's page, then this layer's window and
# compressed pages; the stride is whole rows of both record widths.
LEAD = 1056
BLOCK_STRIDE = 18 * math.lcm(528, 288)

# The index kernels also run on CPU tensors under the Triton interpreter.
requires_triton = pytest.mark.skipif(
    not (current_platform.is_cuda() or os.environ.get("TRITON_INTERPRET") == "1"),
    reason="requires CUDA or TRITON_INTERPRET=1",
)


@requires_triton
@pytest.mark.parametrize("noncausal", [False, True])
@pytest.mark.parametrize("row_bytes", [528, 288])
def test_swa_rows_address_packed_pages(noncausal, row_bytes):
    """SWA indices built as rows of the whole cache are bitwise the slots'
    `block * rows_per_block + offset`, name the record of (block, slot) when
    blocks also hold other layers' pages, and keep -1 padding."""
    from vllm.v1.attention.backends.mla.compressor_utils import (
        get_dspark_swa_index_width,
    )
    from vllm.v1.attention.backends.mla.sparse_swa import (
        _COMPUTE_DSPARK_NONCAUSAL_SWA_INDICES_KERNEL,
        _COMPUTE_SWA_INDICES_AND_LENS_KERNEL,
    )

    device = torch.device("cuda" if current_platform.is_cuda() else "cpu")
    num_blocks = 32
    storage = torch.arange(num_blocks * BLOCK_STRIDE).view(num_blocks, BLOCK_STRIDE)
    page = storage[:, LEAD : LEAD + SWA_BLOCK * row_bytes]
    cache = page.view(num_blocks, SWA_BLOCK, 1, row_bytes)
    span = block_stride_rows(cache)
    assert span > SWA_BLOCK

    seq_lens, query_lens = [1, 40, 135, 300], [1, 1, 6, 6]
    gen = torch.Generator().manual_seed(row_bytes + noncausal)
    free = torch.randperm(num_blocks, generator=gen).tolist()
    table = _block_table(free, seq_lens, SWA_BLOCK)
    query_start = torch.tensor([0, *itertools.accumulate(query_lens)]).int()
    # A trailing padded token, as in a padded graph batch.
    num_tokens = int(query_start[-1]) + 1
    req = torch.repeat_interleave(torch.arange(4), torch.tensor(query_lens))
    req = torch.cat((req, req[:1])).int()
    valid = torch.arange(num_tokens) < num_tokens - 1
    width = get_dspark_swa_index_width(WINDOW, 6) if noncausal else WINDOW
    inputs = [
        t.to(device)
        for t in (query_start, torch.tensor(seq_lens).int(), req, valid, table)
    ]

    def indices(block_stride: int) -> tuple[torch.Tensor, torch.Tensor]:
        out = torch.full((num_tokens, 1, width), 7, dtype=torch.int32, device=device)
        lens = torch.zeros(num_tokens, dtype=torch.int32, device=device)
        launch = dict(num_tokens=num_tokens, token_offset=0)
        if noncausal:
            _COMPUTE_DSPARK_NONCAUSAL_SWA_INDICES_KERNEL(
                out, lens, WINDOW, width, *inputs, SWA_BLOCK, block_stride, **launch
            )
        else:
            # Bounded replay drops the window below position 200 of request 3.
            replay = torch.tensor([0, 0, 0, 200], dtype=torch.int32, device=device)
            _COMPUTE_SWA_INDICES_AND_LENS_KERNEL(
                *(out, lens, WINDOW, width, lens, lens, *inputs),
                *(SWA_BLOCK, block_stride, replay),
                **launch,
            )
        return out.cpu(), lens.cpu()

    slots, slot_lens = indices(SWA_BLOCK)
    rows, row_lens = indices(span)
    assert torch.equal(row_lens, slot_lens)
    assert torch.equal(
        rows,
        torch.where(slots >= 0, slots // SWA_BLOCK * span + slots % SWA_BLOCK, slots),
    )
    hit = slots >= 0
    assert (~hit).any() and (rows[~hit] == -1).all()
    records = cache.as_strided((int(rows.max()) + 1, row_bytes), (row_bytes, 1))
    pages = cache[slots[hit] // SWA_BLOCK, slots[hit] % SWA_BLOCK, 0]
    assert torch.equal(records[rows[hit]], pages)


def test_swa_index_stride_follows_reader():
    """The SWA builder counts slots unless its caches' reader addresses rows,
    then rows per block of the bound caches, which must agree."""
    from vllm.v1.attention.backends.mla.sparse_swa import (
        DeepseekSparseSWAMetadataBuilder,
        DeepseekV4SWACache,
    )

    storage = torch.empty(4, BLOCK_STRIDE, dtype=torch.uint8)
    packed = storage[:, LEAD : LEAD + SWA_BLOCK * 528].view(4, SWA_BLOCK, 528)
    alone = torch.empty(4, SWA_BLOCK, 528, dtype=torch.uint8)

    def stride(*layers: tuple[bool, torch.Tensor]) -> int:
        context = {}
        for i, (index_rows, kv_cache) in enumerate(layers):
            layer = DeepseekV4SWACache.__new__(DeepseekV4SWACache)
            torch.nn.Module.__init__(layer)
            layer.index_rows, layer.kv_cache = index_rows, kv_cache
            context[f"layers.{i}.swa_cache"] = layer
        builder = DeepseekSparseSWAMetadataBuilder.__new__(
            DeepseekSparseSWAMetadataBuilder
        )
        builder.vllm_config = SimpleNamespace(
            compilation_config=SimpleNamespace(static_forward_context=context)
        )
        builder.layer_names, builder.block_size = list(context), SWA_BLOCK
        builder._index_block_stride = None
        return builder.index_block_stride

    assert stride((False, packed), (False, packed)) == SWA_BLOCK
    assert stride((True, packed), (True, packed)) == BLOCK_STRIDE // 528
    with pytest.raises(ValueError, match="apart"):
        stride((True, packed), (True, alone))
    padded = torch.empty(4, SWA_BLOCK * 528 + 16, dtype=torch.uint8)
    with pytest.raises(ValueError, match="whole KV rows"):
        block_stride_rows(padded[:, : SWA_BLOCK * 528].view(4, SWA_BLOCK, 528))


def _decode_rows(rows: torch.Tensor) -> torch.Tensor:
    """Float64 values of V4.1 inline records: [n, 528] MXFP8 or [n, 288] NVFP4."""
    if rows.shape[-1] == 528:
        values = rows[:, :512].view(torch.float8_e4m3fn).double().view(-1, 16, 32)
        scales = torch.exp2(rows[:, 512:].double() - 127)
        return (values * scales[..., None]).view(-1, 512)
    e2m1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=rows.device).double()
    codes = torch.stack((rows[:, :256] & 15, rows[:, :256] >> 4), -1).view(-1, 512)
    values = e2m1[(codes & 7).long()] * (1 - 2 * (codes >> 3).double())
    scales = rows[:, 256:].view(torch.float8_e4m3fn).double()
    return (values.view(-1, 32, 16) * scales[..., None]).view(-1, 512)


def _attend(q: torch.Tensor, keys: torch.Tensor, sink: torch.Tensor) -> torch.Tensor:
    """Attention of one token's heads over its keys, which MLA also reads as
    values, with the per-head sink in the softmax denominator."""
    scores = q.double() @ keys.T * 512**-0.5
    peak = torch.maximum(scores.amax(-1), sink)
    weights = torch.exp(scores - peak[:, None])
    return weights @ keys / (weights.sum(-1) + torch.exp(sink - peak))[:, None]


def _rel_err(actual: torch.Tensor, expected: torch.Tensor) -> float:
    expected = expected.double()
    return ((actual.double() - expected).norm() / expected.norm()).item()


def _block_table(free: list[int], lengths: list[int], per_block: int) -> torch.Tensor:
    ids = [[free.pop() for _ in range(cdiv(n, per_block))] for n in lengths]
    width = max(1, *map(len, ids))
    return torch.tensor([i + [0] * (width - len(i)) for i in ids], dtype=torch.int32)


def _slots(
    table_row: torch.Tensor, index: torch.Tensor, per_block: int, stride: int = 0
):
    """Slots, or rows of a cache whose blocks are `stride` rows apart."""
    block = table_row[index // per_block].long()
    return block * (stride or per_block) + index % per_block


def _records(cache: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    slots = slots.to(cache.device)
    return cache[slots // cache.shape[1], slots % cache.shape[1]]


def _require_sm120() -> None:
    if not current_platform.is_device_capability_family(120):
        pytest.skip("SM120 sparse MLA")
    if not fi_utils.has_flashinfer_dsv41_inline_fp4_ca():
        pytest.skip("FlashInfer without fp8_dsv41_inline_fp4_ca")
    import vllm._custom_ops  # noqa: F401

    if not hasattr(torch.ops._C, "fused_deepseek_v4_kv_rope_insert"):
        pytest.skip("vLLM build without the DeepSeek-V4 KV insert op")


@pytest.mark.parametrize("compressed", ["fp8_ds_mla", "nvfp4_ds_mla"])
@pytest.mark.parametrize("compress_ratio", [0, 1, 2])
@pytest.mark.parametrize(
    "phase,seq_lens,query_lens",
    [
        ("decode", [1, 40, 129, 300, 601], [1, 1, 1, 1, 1]),
        # DSpark verify: every request checks a block of draft tokens.
        ("verify", [6, 133, 400], [4, 4, 4]),
        # Two PREFILL_CHUNK_SIZE chunks of prefix-hit prefills.
        ("prefill", [300, 97, 260, 45, 410], [70, 33, 1, 20, 90]),
    ],
)
@torch.inference_mode()
def test_attention_reads_written_kv(
    compressed, compress_ratio, phase, seq_lens, query_lens
):
    """The writers fill packed blocks at non-zero block ids; the SM120 layer's
    output over them, for sliding-window-only and compressed layers, matches
    attention over the decoded bytes."""
    _require_sm120()
    if compress_ratio == 0 and compressed == "fp8_ds_mla":
        pytest.skip("sliding-window-only layers read no compressed rows")
    from vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache import (
        rope_quant_insert,
    )
    from vllm.models.deepseek_v41.nvidia.flashinfer_sparse import (
        DeepseekV4FlashInferSM120Attention,
        _sm120_kv_format,
    )
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata

    device = torch.device("cuda")
    gen = torch.Generator().manual_seed(len(seq_lens) * 3 + compress_ratio)
    ratio, row = compress_ratio, ROW_BYTES[compressed]
    states = CA_BLOCK // max(ratio, 1)
    storage = torch.full((128, BLOCK_STRIDE), 0xFF, dtype=torch.uint8, device=device)
    ca_start = LEAD + SWA_BLOCK * 528
    swa = storage[:, LEAD:ca_start].view(-1, SWA_BLOCK, 528)
    ca = storage[:, ca_start : ca_start + states * row].view(-1, states, row)
    free = (torch.randperm(len(storage) - 1, generator=gen) + 1).tolist()
    swa_table = _block_table(free, seq_lens, SWA_BLOCK)
    ca_states = [n // ratio if ratio else 0 for n in seq_lens]
    ca_table = _block_table(free, ca_states, states)

    # Identity RoPE: the decoded rows are the written latents.
    cos_sin = torch.cat((torch.ones(1024, 32), torch.zeros(1024, 32)), -1).to(device)
    swa_slots = torch.cat(
        [
            _slots(swa_table[r], torch.arange(n), SWA_BLOCK)
            for r, n in enumerate(seq_lens)
        ]
    )
    kv = torch.randn(len(swa_slots), 512, generator=gen) * 0.5
    kv = kv.to(device, torch.bfloat16)
    positions = torch.cat([torch.arange(n) for n in seq_lens]).to(device)
    torch.ops._C.fused_deepseek_v4_kv_rope_insert(
        kv, swa, swa_slots.to(device), positions, cos_sin, SWA_BLOCK, None, True
    )
    assert _rel_err(_decode_rows(_records(swa, swa_slots)), kv) < 0.08
    if ratio:
        ca_slots = torch.cat(
            [
                _slots(ca_table[r], torch.arange(n), states)
                for r, n in enumerate(ca_states)
            ]
        )
        latent = torch.randn(len(ca_slots), 512, generator=gen) * 0.5
        latent = latent.to(device, torch.bfloat16)
        closing = torch.cat([torch.arange(1, n + 1) * ratio - 1 for n in ca_states])
        rope_quant_insert(
            latent, closing.to(device), cos_sin, ca, ca_slots.to(device), ratio
        )
        bound = 0.2 if row == 288 else 0.08
        assert _rel_err(_decode_rows(_records(ca, ca_slots)), latent) < bound
    # The writers stay inside their own pages of each block.
    assert (storage[:, :LEAD] == 0xFF).all()
    assert (storage[:, ca_start + (states * row if ratio else 0) :] == 0xFF).all()

    tokens = [
        (r, n - q + i)
        for r, (n, q) in enumerate(zip(seq_lens, query_lens))
        for i in range(q)
    ]
    num_tokens = len(tokens)
    req = torch.tensor([r for r, _ in tokens], dtype=torch.int32)
    swa_index = torch.full((num_tokens, 1, WINDOW), -1, dtype=torch.int32)
    # The builder hands the SM120 reader rows of the whole cache.
    swa_rows = swa_index.clone()
    swa_len = torch.zeros(num_tokens, dtype=torch.int32)
    topk = torch.full((num_tokens, TOPK), -1, dtype=torch.int32)
    for t, (r, p) in enumerate(tokens):
        window = torch.arange(max(0, p - WINDOW + 1), p + 1)
        swa_index[t, 0, : len(window)] = _slots(swa_table[r], window, SWA_BLOCK)
        swa_rows[t, 0, : len(window)] = _slots(
            swa_table[r], window, SWA_BLOCK, block_stride_rows(swa)
        )
        swa_len[t] = len(window)
        if ratio:
            chosen = torch.randperm((p + 1) // ratio, generator=gen)[:TOPK]
            topk[t, : len(chosen)] = chosen

    layer = DeepseekV4FlashInferSM120Attention.__new__(
        DeepseekV4FlashInferSM120Attention
    )
    torch.nn.Module.__init__(layer)
    layer.kv_mxfp8 = True
    layer.compress_ratio = ratio
    layer.index_source_layer_id = 0
    layer.topk_indices_buffer = topk.to(device)
    layer.swa_cache_layer = SimpleNamespace(kv_cache=swa)
    layer.kv_cache_torch_dtype = torch.uint8
    layer.scale = 512**-0.5
    layer.attn_sink = (torch.randn(HEADS, generator=gen) * 0.5).to(device)
    layer._kv_cache_format = _sm120_kv_format(True, compressed if ratio else None)

    decode = phase != "prefill"
    num_reqs = len(seq_lens)
    query_start = torch.tensor([0, *itertools.accumulate(query_lens)]).int()
    prefix = "decode" if decode else "prefill"
    swa_meta = DeepseekSparseSWAMetadata(
        block_table=swa_table.to(device),
        slot_mapping=torch.empty(0, dtype=torch.int64, device=device),
        block_size=SWA_BLOCK,
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device=device),
        query_start_loc=query_start.to(device),
        query_start_loc_cpu=query_start,
        is_valid_token=torch.ones(num_tokens, dtype=torch.bool, device=device),
        token_to_req_indices=req.to(device),
        num_decodes=num_reqs if decode else 0,
        num_prefills=0 if decode else num_reqs,
        num_decode_tokens=num_tokens if decode else 0,
        num_prefill_tokens=0 if decode else num_tokens,
        max_decode_query_len=max(query_lens) if decode else 1,
        **{
            f"{prefix}_swa_indices": swa_rows.to(device),
            f"{prefix}_swa_lens": swa_len.to(device),
        },
    )
    ca_meta = SimpleNamespace(
        block_table=ca_table.to(device),
        block_size=CA_BLOCK,
        decode_global_topk={},
        prefill_global_topk={},
    )
    q = torch.randn(num_tokens, HEADS, 512, generator=gen).to(device, torch.bfloat16)
    out = torch.zeros_like(q)
    ca_cache = ca if ratio else None
    if decode:
        layer._forward_decode(q, ca_cache, swa_meta, ca_meta, ratio == 0, out)
    else:
        layer._forward_prefill(q, ca_cache, swa, out, ca_meta, swa_meta)

    if ratio:
        # The compressed ids handed to FlashInfer are rows of the whole cache
        # at the byte offsets of the pages the writer filled.
        ((ca_rows, ca_lens),) = getattr(ca_meta, f"{prefix}_global_topk").values()
        ca_rows = ca_rows.view(num_tokens, TOPK).cpu().long()
        valid = topk >= 0
        local = topk.clamp(min=0).long()
        blocks = ca_table[req.long()[:, None], local // states].long()
        offsets = blocks * ca.stride(0) + local % states * ca.stride(1)
        assert torch.equal(ca_rows[valid] * row, offsets[valid])
        assert (ca_rows[~valid] == -1).all()
        assert torch.equal(ca_lens.cpu(), valid.sum(-1).int())

    expected = []
    for t, (r, _) in enumerate(tokens):
        keys = [_decode_rows(_records(swa, swa_index[t, 0, : swa_len[t]].long()))]
        chosen = topk[t][topk[t] >= 0].long()
        if chosen.numel():
            keys.append(_decode_rows(_records(ca, _slots(ca_table[r], chosen, states))))
        expected.append(_attend(q[t], torch.cat(keys), layer.attn_sink.double()))
    assert torch.isfinite(out).all()
    # FP8 Q and P; FlashInfer also requantizes NVFP4 rows to MXFP8 tiles.
    assert _rel_err(out, torch.stack(expected)) < (
        0.05 if ratio and row == 288 else 0.04
    )
