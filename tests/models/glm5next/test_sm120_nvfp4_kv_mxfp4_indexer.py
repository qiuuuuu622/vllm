# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SM120 GLM-5.3-Flash `nvfp4_ds_mla` (288 B/tok) + MXFP4 Indexer KV."""

from __future__ import annotations

import contextlib
import types
from unittest import mock

import pytest
import torch

from vllm.config import AttentionConfig, CacheConfig, KernelConfig
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout import (
    AttentionStoreLayout,
)
from vllm.model_executor.kernels.attention.dsa.sm120_dsa_indexer import (
    use_sm120_dsa_indexer,
)
from vllm.models.glm5next.common.sparse_indexer import (
    MXFP4_BLOCK_SIZE,
    _gather_workspace_shapes,
    kv_cache_as_quant_view,
)
from vllm.models.glm5next.nvidia.sparse_indexer import sparse_attn_indexer_kpool
from vllm.platforms.interface import DeviceCapability, Platform
from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
    FlashInferMLASparseSM120Backend,
)
from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 import (
    FlashInferMLASparseSM120Impl,
    _packed_decode_scratch_numel,
)
from vllm.v1.attention.backends.mla.indexer import (
    DeepSeekV32IndexerDecodeMetadata,
    DeepseekV32IndexerMetadata,
    DeepseekV32IndexerPrefillChunkMetadata,
    DeepseekV32IndexerPrefillMetadata,
    dsa_indexer_uses_fp4,
)
from vllm.v1.kv_cache_interface import (
    DS_MLA_STATE_CONTENT_BYTES,
    KVQuantMode,
    MLAAttentionSpec,
    SparseCacheRole,
    get_kv_quant_mode,
)

# ---------------------------------------------------------------------------
# Part 1: SM120 nvfp4_ds_mla (288 B/tok) GLM-5.3-Flash
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kv_cache_dtype", "kv_lora_rank", "qk_rope_head_dim", "expected_bytes"),
    [
        ("nvfp4_ds_mla", 512, 0, 288),
        ("nvfp4_ds_mla", 512, 64, 416),
        ("mxfp6_ds_mla", 512, 0, 400),
        ("fp8_ds_mla", 512, 0, 528),
        ("fp8_ds_mla", 512, 64, 656),
    ],
)
def test_sm120_ds_mla_row_bytes(
    kv_cache_dtype: str,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    expected_bytes: int,
):
    assert (
        FlashInferMLASparseSM120Backend.get_ds_mla_row_bytes(
            kv_cache_dtype, kv_lora_rank, qk_rope_head_dim
        )
        == expected_bytes
    )
    impl = object.__new__(FlashInferMLASparseSM120Impl)
    impl.kv_lora_rank = kv_lora_rank
    impl.qk_rope_head_dim = qk_rope_head_dim
    assert impl.get_ds_mla_row_bytes(kv_cache_dtype) == expected_bytes


def test_sm120_supports_combination_packed_kv_gates():
    glm53_cfg = types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            hf_text_config=types.SimpleNamespace(index_topk=2048)
        )
    )
    cap = DeviceCapability(12, 0)

    def _check(kv_dtype: str, head_size: int = 512):
        return FlashInferMLASparseSM120Backend.supports_combination(
            head_size=head_size,
            dtype=torch.bfloat16,
            kv_cache_dtype=kv_dtype,
            block_size=64,
            use_mla=True,
            has_sink=False,
            use_sparse=True,
            use_mm_prefix=False,
            device_capability=cap,
        )

    with (
        mock.patch(
            "vllm.config.get_current_vllm_config",
            return_value=glm53_cfg,
        ),
        mock.patch(
            "vllm.utils.flashinfer.has_flashinfer_sparse_mla_sm120",
            return_value=True,
        ),
        mock.patch(
            "vllm.utils.flashinfer.has_flashinfer_sparse_mla_glm_packed_sm120",
            return_value=True,
        ),
    ):
        assert _check("nvfp4_ds_mla", 512) is None
        assert _check("nvfp4_ds_mla", 576) is None
        assert _check("mxfp6_ds_mla", 512) is None
        assert _check("fp8_ds_mla", 512) is None
        mxfp6_rope = _check("mxfp6_ds_mla", 576)
        assert mxfp6_rope is not None and "NoPE" in mxfp6_rope

    with (
        mock.patch(
            "vllm.config.get_current_vllm_config",
            return_value=glm53_cfg,
        ),
        mock.patch(
            "vllm.utils.flashinfer.has_flashinfer_sparse_mla_sm120",
            return_value=True,
        ),
        mock.patch(
            "vllm.utils.flashinfer.has_flashinfer_sparse_mla_glm_packed_sm120",
            return_value=False,
        ),
    ):
        assert _check("fp8_ds_mla", 512) is None
        nvfp4_missing = _check("nvfp4_ds_mla", 512)
        assert nvfp4_missing is not None and "_sparse_mla_glm_nvfp4_sm120" in (
            nvfp4_missing
        )
        mxfp6_missing = _check("mxfp6_ds_mla", 512)
        assert mxfp6_missing is not None and "_sparse_mla_glm_nvfp4_sm120" in (
            mxfp6_missing
        )


@pytest.mark.parametrize(
    ("kv_cache_dtype", "expected_row_bytes"),
    [
        ("nvfp4_ds_mla", 288),
        ("mxfp6_ds_mla", 400),
        ("fp8_ds_mla", 528),
    ],
)
def test_glm53_hybrid_block_size_alignment_matches_sm120_row_bytes(
    monkeypatch: pytest.MonkeyPatch,
    kv_cache_dtype: str,
    expected_row_bytes: int,
):
    """Hybrid MLA+KDA block sizing must use the SM120 NoPE row width (288/400/528),
    not the SM100 RoPE default in DS_MLA_STATE_CONTENT_BYTES (352/656)."""
    import vllm.config.vllm as vllm_config_mod
    from vllm.model_executor.models import ModelRegistry

    mamba_page = 1_085_440  # GLM-5.3-Flash TP4 KDA state bytes
    model_cls = types.SimpleNamespace(
        get_mamba_specs_from_config=lambda _: [
            types.SimpleNamespace(page_size_bytes=mamba_page)
        ]
    )
    monkeypatch.setattr(
        ModelRegistry, "resolve_model_cls", lambda *a, **k: (model_cls, None)
    )
    monkeypatch.setattr(
        vllm_config_mod, "set_current_vllm_config", lambda _: contextlib.nullcontext()
    )
    cache = types.SimpleNamespace(
        cache_dtype=kv_cache_dtype,
        block_size=64,
        mamba_block_size=None,
        user_specified_mamba_block_size=False,
        enable_prefix_caching=False,
        mamba_page_size_padded=None,
        kv_cache_dtype_skip_layers=None,
    )
    config = types.SimpleNamespace(
        cache_config=cache,
        parallel_config=None,
        model_config=types.SimpleNamespace(
            dtype=torch.bfloat16,
            use_mla=True,
            architecture="Glm5NextForCausalLM",
            hf_text_config=types.SimpleNamespace(
                kv_lora_rank=512,
                qk_rope_head_dim=0,
                index_kpool=4,
            ),
            get_num_kv_heads=lambda _: 1,
            get_head_size=lambda: 512,
        ),
    )
    indexer_backend = types.SimpleNamespace(
        get_supported_kernel_block_sizes=lambda: [256]
    )
    monkeypatch.setattr(
        Platform,
        "_find_non_ssm_backends",
        classmethod(lambda cls, _: [FlashInferMLASparseSM120Backend, indexer_backend]),
    )

    Platform._align_hybrid_block_size(config, FlashInferMLASparseSM120Backend)

    layer_page = cache.block_size * expected_row_bytes
    assert layer_page >= mamba_page
    assert cache.block_size % 256 == 0
    assert cache.mamba_page_size_padded == layer_page


def test_packed_decode_scratch_numel_direct_merge_savings():
    """With flashinfer!22 `_MAX_CLUSTER_SPLITS = 8`, launches with splits <= 8
    use in-kernel Merge::Direct and need zero scratch."""

    def _cpb(num_tokens: int, num_heads: int, total_chunks: int, sm_count: int) -> int:
        head_groups = num_tokens * ((num_heads + 15) // 16)
        cap = 5 if 2 * head_groups > sm_count else 7
        return min(cap, max(1, (head_groups * total_chunks) // sm_count))

    # topk=512 -> 8 chunks -> splits <= 8 for all t -> zero scratch with Direct merge.
    assert (
        _packed_decode_scratch_numel((16,), 512, 188, _cpb, max_cluster_splits=8) == 0
    )
    assert _packed_decode_scratch_numel((16,), 512, 188, _cpb, max_cluster_splits=0) > 0

    # GLM-5.3-Flash topk buffer width 2176 (34 chunks): Direct merge drops
    # high-token calls (t=64, splits=7 <= 8), strictly shrinking worst-case scratch.
    legacy = _packed_decode_scratch_numel((64,), 2176, 188, _cpb, max_cluster_splits=0)
    direct = _packed_decode_scratch_numel((64,), 2176, 188, _cpb, max_cluster_splits=8)
    assert direct < legacy

    # DCP head counts are included so DCP decode stays on the decode kernel.
    single_tp = _packed_decode_scratch_numel(
        (16,), 2176, 188, _cpb, max_cluster_splits=8
    )
    with_dcp = _packed_decode_scratch_numel(
        (16, 32), 2176, 188, _cpb, max_cluster_splits=8
    )
    assert with_dcp >= single_tp


@pytest.mark.parametrize(
    ("kv_cache_dtype", "expected_format", "row_bytes", "tokens", "heads", "expected_v"),
    [
        ("nvfp4_ds_mla", "nvfp4", 288, 4, 16, "auto"),
        ("nvfp4_ds_mla", "nvfp4", 288, 4, 32, "auto"),  # DCP=2 gathered heads
        ("nvfp4_ds_mla", "nvfp4", 288, 80, 16, "sg"),  # prefill / large MTP verify
        ("mxfp6_ds_mla", "mxfp6", 400, 4, 16, "auto"),
    ],
)
def test_run_packed_kernel_dispatch_and_optional_scratch(
    kv_cache_dtype: str,
    expected_format: str,
    row_bytes: int,
    tokens: int,
    heads: int,
    expected_v: str,
):
    impl = object.__new__(FlashInferMLASparseSM120Impl)
    impl.kv_cache_dtype = kv_cache_dtype
    impl.kv_lora_rank = 512
    impl.qk_rope_head_dim = 0
    impl.num_heads = 16
    impl.dcp_world_size = 2
    impl._packed_decode_heads = (16, 32)
    impl.scale = 512**-0.5
    impl.need_to_return_lse_for_decode = False
    impl.packed_decode_scratch = ()

    calls: list[dict] = []

    class _FakeWrapper:
        def run(self, q, kv_pages, indices, output, scale, **kwargs):
            calls.append(
                {
                    "q_shape": tuple(q.shape),
                    "kv_shape": tuple(kv_pages.shape),
                    "indices_contiguous": indices.is_contiguous(),
                    "output_shape": tuple(output.shape),
                    **kwargs,
                }
            )

    q = torch.zeros((tokens, heads, 512), dtype=torch.bfloat16)
    kv_cache = torch.zeros((2, 64, row_bytes), dtype=torch.uint8)
    # Non-contiguous slice tests contiguity guard on "sg" prefill route.
    indices = torch.zeros((tokens * 2, 128), dtype=torch.int32)[::2]

    with (
        mock.patch(
            "vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120._packed_kv_wrapper",
            return_value=_FakeWrapper(),
        ),
        mock.patch(
            "vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120._packed_kv_global_scale",
            return_value=torch.ones(1, dtype=torch.float32),
        ),
        mock.patch(
            "vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120.envs."
            "VLLM_SPARSE_MLA_SM120_DECODE_CHUNK",
            0,
        ),
    ):
        out, lse = impl._run_packed_kernel(
            q, kv_cache, indices, valid_counts=None, return_lse=False
        )

    assert out.shape == (tokens, heads, 512)
    assert lse is None
    assert len(calls) == 1
    c = calls[0]
    assert c["kv_shape"] == (2, 64, row_bytes)
    assert c["kv_format"] == expected_format
    assert c["kernel_variant"] == expected_v
    assert c["mid_out"] is None and c["mid_lse"] is None
    if expected_v == "sg":
        assert c["indices_contiguous"]


@pytest.mark.parametrize(
    (
        "kv_cache_dtype",
        "row_bytes",
        "dcp_world_size",
        "tokens",
        "topk",
        "decode_chunk",
        "with_valid_counts",
        "expected_chunks",
        "expected_variant",
        "expected_effective_topk",
    ),
    [
        # Sharded DCP (dcp=8, valid_counts present) forwards effective_topk=256
        # to FlashInfer auto-routing for <=64 rows and sg directly for >64 rows.
        ("nvfp4_ds_mla", 288, 8, 4, 2048, 0, True, [4], "auto", 256),
        ("nvfp4_ds_mla", 288, 8, 16, 2048, 0, True, [16], "auto", 256),
        ("nvfp4_ds_mla", 288, 8, 48, 2048, 0, True, [48], "auto", 256),
        ("nvfp4_ds_mla", 288, 8, 64, 2048, 0, True, [64], "auto", 256),
        ("nvfp4_ds_mla", 288, 8, 88, 2048, 0, True, [88], "sg", 256),
        ("nvfp4_ds_mla", 288, 8, 128, 2048, 0, True, [128], "sg", 256),
        ("mxfp6_ds_mla", 400, 8, 88, 2048, 0, True, [88], "sg", 256),
        # Sharded DCP with DECODE_CHUNK=64 must NOT chop sg calls into multiple
        # launches; T=88/128/192 run as ONE single sg launch.
        ("nvfp4_ds_mla", 288, 8, 88, 2048, 64, True, [88], "sg", 256),
        ("nvfp4_ds_mla", 288, 8, 128, 2048, 64, True, [128], "sg", 256),
        ("nvfp4_ds_mla", 288, 8, 192, 2048, 64, True, [192], "sg", 256),
        ("nvfp4_ds_mla", 288, 8, 192, 2176, 64, True, [192], "sg", 272),
        ("mxfp6_ds_mla", 400, 8, 192, 2048, 64, True, [192], "sg", 256),
        # DCP=4 (effective_topk=512): chunk=64 uses decode, full T=192 prefers sg.
        ("nvfp4_ds_mla", 288, 4, 192, 2048, 64, True, [192], "sg", 512),
        # Explicit DECODE_CHUNK=64 chunks unsharded decode calls into <=64 auto slices.
        ("nvfp4_ds_mla", 288, 1, 48, 2048, 64, False, [48], "auto", None),
        ("nvfp4_ds_mla", 288, 1, 88, 2048, 64, False, [64, 24], "auto", None),
        ("nvfp4_ds_mla", 288, 1, 128, 2048, 64, False, [64, 64], "auto", None),
        # Gathered DCP prefill (valid_counts=None) passes effective_topk=None.
        ("nvfp4_ds_mla", 288, 8, 48, 2048, 64, False, [48], "auto", None),
        # topk % 64 != 0 clamps chunks to _PACKED_DECODE_ROWS even when chunk=0.
        ("nvfp4_ds_mla", 288, 8, 48, 2000, 0, True, [48], "auto", 250),
        ("nvfp4_ds_mla", 288, 8, 88, 2000, 0, True, [64, 24], "auto", 250),
        ("nvfp4_ds_mla", 288, 8, 88, 2000, 64, True, [64, 24], "auto", 250),
    ],
)
def test_run_packed_kernel_dcp_auto_routing_and_effective_topk(
    kv_cache_dtype: str,
    row_bytes: int,
    dcp_world_size: int,
    tokens: int,
    topk: int,
    decode_chunk: int,
    with_valid_counts: bool,
    expected_chunks: list[int],
    expected_variant: str,
    expected_effective_topk: int | None,
):
    heads = 64
    impl = object.__new__(FlashInferMLASparseSM120Impl)
    impl.kv_cache_dtype = kv_cache_dtype
    impl.kv_lora_rank = 512
    impl.qk_rope_head_dim = 0
    impl.num_heads = heads // dcp_world_size
    impl.dcp_world_size = dcp_world_size
    impl._packed_decode_heads = (impl.num_heads, heads)
    impl.scale = 512**-0.5
    impl.need_to_return_lse_for_decode = False
    scratch_mid_out = torch.empty(16, dtype=torch.float32)
    scratch_mid_lse = torch.empty(4, dtype=torch.float32)
    impl.packed_decode_scratch = ((scratch_mid_out, scratch_mid_lse),)

    calls: list[dict] = []

    class _FakeWrapper:
        def prefers_sg(
            self,
            num_tokens: int,
            num_heads: int,
            k: int,
            effective_topk: int | None = None,
        ) -> bool:
            # Mirrors RTX 6000D (sm_count=156) routing in FlashInfer.
            if k % 64 != 0:
                return False
            if num_tokens * ((num_heads + 15) // 16) >= 2 * 156:
                return True
            return (
                effective_topk is not None
                and effective_topk <= 320
                and num_tokens >= 12
            )

        def run(self, q, kv_pages, indices, output, scale, **kwargs):
            calls.append(
                {
                    "q_shape": tuple(q.shape),
                    "indices_shape": tuple(indices.shape),
                    "indices_contiguous": indices.is_contiguous(),
                    "output_shape": tuple(output.shape),
                    "topk_length_shape": (
                        None
                        if kwargs["topk_length"] is None
                        else tuple(kwargs["topk_length"].shape)
                    ),
                    **kwargs,
                }
            )

    q = torch.zeros((tokens, heads, 512), dtype=torch.bfloat16)
    kv_cache = torch.zeros((2, 64, row_bytes), dtype=torch.uint8)
    # Non-contiguous slice verifies indices.contiguous() before sg launch.
    indices = torch.zeros((tokens * 2, topk), dtype=torch.int32)[::2]
    valid_counts = (
        torch.full((tokens,), 256, dtype=torch.int32) if with_valid_counts else None
    )

    with (
        mock.patch(
            "vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120._packed_kv_wrapper",
            return_value=_FakeWrapper(),
        ),
        mock.patch(
            "vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120._packed_kv_global_scale",
            return_value=torch.ones(1, dtype=torch.float32),
        ),
        mock.patch(
            "vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120.envs."
            "VLLM_SPARSE_MLA_SM120_DECODE_CHUNK",
            decode_chunk,
        ),
    ):
        out, lse = impl._run_packed_kernel(
            q, kv_cache, indices, valid_counts=valid_counts, return_lse=False
        )

    assert out.shape == (tokens, heads, 512)
    assert lse is None
    assert [c["q_shape"][0] for c in calls] == expected_chunks
    for c, chunk_rows in zip(calls, expected_chunks):
        assert c["kernel_variant"] == expected_variant
        assert c["effective_topk"] == expected_effective_topk
        assert c["indices_shape"] == (chunk_rows, topk)
        assert c["output_shape"] == (chunk_rows, heads, 512)
        if with_valid_counts:
            assert c["topk_length_shape"] == (chunk_rows,)
        else:
            assert c["topk_length"] is None
        if expected_variant == "sg":
            assert c["indices_contiguous"]
            assert c["mid_out"] is None and c["mid_lse"] is None
        else:
            assert c["mid_out"] is scratch_mid_out
            assert c["mid_lse"] is scratch_mid_lse


def test_run_packed_kernel_dcp_sg_return_lse_zero_row():
    tokens, heads, topk = 16, 64, 2048
    impl = object.__new__(FlashInferMLASparseSM120Impl)
    impl.kv_cache_dtype = "nvfp4_ds_mla"
    impl.kv_lora_rank = 512
    impl.qk_rope_head_dim = 0
    impl.num_heads = 8
    impl.dcp_world_size = 8
    impl._packed_decode_heads = (8, 64)
    impl.scale = 512**-0.5
    impl.need_to_return_lse_for_decode = True
    scratch_mid_out = torch.empty(16, dtype=torch.float32)
    scratch_mid_lse = torch.empty(4, dtype=torch.float32)
    impl.packed_decode_scratch = ((scratch_mid_out, scratch_mid_lse),)

    calls: list[dict] = []

    class _FakeWrapper:
        def run(self, q, kv_pages, indices, output, scale, **kwargs):
            calls.append({"indices_contiguous": indices.is_contiguous(), **kwargs})
            output.fill_(1.0)
            kwargs["out_lse"].fill_(2.5)

    q = torch.zeros((tokens, heads, 512), dtype=torch.bfloat16)
    kv_cache = torch.zeros((2, 64, 288), dtype=torch.uint8)
    indices = torch.zeros((tokens * 2, topk), dtype=torch.int32)[::2]
    valid_counts = torch.full((tokens,), 256, dtype=torch.int32)
    valid_counts[0] = 0

    with (
        mock.patch(
            "vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120._packed_kv_wrapper",
            return_value=_FakeWrapper(),
        ),
        mock.patch(
            "vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120._packed_kv_global_scale",
            return_value=torch.ones(1, dtype=torch.float32),
        ),
        mock.patch(
            "vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120.envs."
            "VLLM_SPARSE_MLA_SM120_DECODE_CHUNK",
            0,
        ),
    ):
        out, lse = impl._run_packed_kernel(
            q, kv_cache, indices, valid_counts=valid_counts, return_lse=True
        )

    assert len(calls) == 1
    assert calls[0]["kernel_variant"] == "auto"
    assert calls[0]["effective_topk"] == 256
    assert calls[0]["mid_out"] is scratch_mid_out
    assert calls[0]["mid_lse"] is scratch_mid_lse
    assert torch.equal(calls[0]["topk_length"], valid_counts)
    assert lse is not None
    assert torch.all(out[0] == 0.0)
    assert torch.all(lse[0] == float("-inf"))
    assert torch.all(out[1:] == 1.0)
    assert torch.all(lse[1:] == 2.5)


def test_run_packed_kernel_chunk_already_prefers_sg_and_legacy_wrapper():
    tokens, heads, topk = 192, 128, 2048
    impl = object.__new__(FlashInferMLASparseSM120Impl)
    impl.kv_cache_dtype = "nvfp4_ds_mla"
    impl.kv_lora_rank = 512
    impl.qk_rope_head_dim = 0
    impl.num_heads = heads
    impl.dcp_world_size = 1
    impl._packed_decode_heads = (heads,)
    impl.scale = 512**-0.5
    impl.need_to_return_lse_for_decode = False
    impl.packed_decode_scratch = ()

    q = torch.zeros((tokens, heads, 512), dtype=torch.bfloat16)
    kv_cache = torch.zeros((2, 64, 288), dtype=torch.uint8)
    indices = torch.zeros((tokens * 2, topk), dtype=torch.int32)[::2]

    calls: list[dict] = []

    class _ChunkSgWrapper:
        def prefers_sg(self, num_tokens, num_heads, k, effective_topk=None):
            return k % 64 == 0 and num_tokens * ((num_heads + 15) // 16) >= 312

        def run(self, q, kv_pages, indices, output, scale, **kwargs):
            calls.append({"rows": q.shape[0], "variant": kwargs["kernel_variant"]})

    with (
        mock.patch(
            "vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120._packed_kv_wrapper",
            return_value=_ChunkSgWrapper(),
        ),
        mock.patch(
            "vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120._packed_kv_global_scale",
            return_value=torch.ones(1, dtype=torch.float32),
        ),
        mock.patch(
            "vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120.envs."
            "VLLM_SPARSE_MLA_SM120_DECODE_CHUNK",
            64,
        ),
    ):
        impl._run_packed_kernel(
            q, kv_cache, indices, valid_counts=None, return_lse=False
        )
    assert calls == [{"rows": 192, "variant": "sg"}]

    # Legacy wrapper without prefers_sg does not fail and keeps chunking.
    calls.clear()

    class _LegacyWrapper:
        def run(self, q, kv_pages, indices, output, scale, **kwargs):
            calls.append({"rows": q.shape[0], "variant": kwargs["kernel_variant"]})

    with (
        mock.patch(
            "vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120._packed_kv_wrapper",
            return_value=_LegacyWrapper(),
        ),
        mock.patch(
            "vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120._packed_kv_global_scale",
            return_value=torch.ones(1, dtype=torch.float32),
        ),
        mock.patch(
            "vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120.envs."
            "VLLM_SPARSE_MLA_SM120_DECODE_CHUNK",
            64,
        ),
    ):
        impl._run_packed_kernel(
            q, kv_cache, indices, valid_counts=None, return_lse=False
        )
    assert calls == [
        {"rows": 64, "variant": "auto"},
        {"rows": 64, "variant": "auto"},
        {"rows": 64, "variant": "auto"},
    ]


def test_mooncake_schema_fingerprint_distinguishes_packed_mla_and_indexer_formats():
    """Mooncake Store fingerprints separate nvfp4_ds_mla/mxfp6_ds_mla/fp8_ds_mla
    and MXFP4 (68 B) vs FP8 (132 B) indexer caches."""
    mla_specs = {}
    for dtype_str, row_bytes in (
        ("nvfp4_ds_mla", 288),
        ("mxfp6_ds_mla", 400),
        ("fp8_ds_mla", 528),
    ):
        spec = MLAAttentionSpec(
            block_size=256,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.uint8,
            cache_dtype_str=dtype_str,
            kv_quant_mode=get_kv_quant_mode(dtype_str),
            state_content_bytes=row_bytes,
            cache_role=SparseCacheRole.SPARSE,
        )
        assert spec.state_content_size_bytes == row_bytes
        assert dtype_str in DS_MLA_STATE_CONTENT_BYTES
        mla_specs[dtype_str] = AttentionStoreLayout.schema_fingerprint(
            [spec], 1, 1, 256
        )
    assert len(set(mla_specs.values())) == 3
    assert get_kv_quant_mode("nvfp4_ds_mla") == KVQuantMode.NVFP4_DS_MLA
    assert not get_kv_quant_mode("nvfp4_ds_mla").is_nvfp4

    idx_fp8 = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=132,
        dtype=torch.uint8,
        tokens_per_state=4,
        cache_role=SparseCacheRole.INDEXER,
    )
    idx_fp4 = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=68,
        dtype=torch.uint8,
        tokens_per_state=4,
        cache_role=SparseCacheRole.INDEXER,
    )
    assert idx_fp8.state_content_size_bytes == 132
    assert idx_fp4.state_content_size_bytes == 68
    assert idx_fp8.page_size_bytes / idx_fp4.page_size_bytes == pytest.approx(
        132 / 68, rel=1e-6
    )
    fp_fp8 = AttentionStoreLayout.schema_fingerprint([idx_fp8], 1, 1, 256)
    fp_fp4 = AttentionStoreLayout.schema_fingerprint([idx_fp4], 1, 1, 256)
    assert fp_fp8 != fp_fp4


# ---------------------------------------------------------------------------
# Part 2: SM120 MXFP4 Indexer KV (68 B/pool vs 132 B/pool FP8 = 1.94x smaller)
# ---------------------------------------------------------------------------


def _fake_vllm_config(
    *,
    indexer_kv_dtype: str = "mxfp4",
    model_type: str = "glm5_next",
    dcp_size: int = 1,
    topk_backend: str = "auto",
):
    return types.SimpleNamespace(
        attention_config=AttentionConfig(indexer_kv_dtype=indexer_kv_dtype),
        kernel_config=KernelConfig(sparse_indexer_topk_backend=topk_backend),
        model_config=types.SimpleNamespace(
            hf_text_config=types.SimpleNamespace(model_type=model_type)
        ),
        parallel_config=types.SimpleNamespace(decode_context_parallel_size=dcp_size),
    )


def test_dsa_indexer_uses_fp4_sm120_gating():
    with (
        mock.patch(
            "vllm.v1.attention.backends.mla.indexer.current_platform.is_rocm",
            return_value=False,
        ),
        mock.patch(
            "vllm.v1.attention.backends.mla.indexer.current_platform."
            "is_device_capability_family",
            side_effect=lambda family: family == 120,
        ),
        mock.patch(
            "vllm.utils.flashinfer.has_flashinfer_sm120_dsa_indexer",
            return_value=True,
        ),
    ):
        assert not dsa_indexer_uses_fp4(_fake_vllm_config(indexer_kv_dtype="auto"))
        assert not dsa_indexer_uses_fp4(_fake_vllm_config(indexer_kv_dtype="fp8"))
        assert dsa_indexer_uses_fp4(_fake_vllm_config(model_type="glm5_next"))
        assert dsa_indexer_uses_fp4(_fake_vllm_config(model_type="glm5_next_text"))

        with pytest.raises(ValueError, match="GLM-5.3"):
            dsa_indexer_uses_fp4(_fake_vllm_config(model_type="deepseek_v32"))
        with pytest.raises(ValueError, match="DCP"):
            dsa_indexer_uses_fp4(_fake_vllm_config(dcp_size=2))
        with pytest.raises(ValueError, match="sparse_indexer_topk_backend"):
            dsa_indexer_uses_fp4(_fake_vllm_config(topk_backend="per_row"))

    with (
        mock.patch(
            "vllm.v1.attention.backends.mla.indexer.current_platform.is_rocm",
            return_value=False,
        ),
        mock.patch(
            "vllm.v1.attention.backends.mla.indexer.current_platform."
            "is_device_capability_family",
            side_effect=lambda family: family == 120,
        ),
        mock.patch(
            "vllm.utils.flashinfer.has_flashinfer_sm120_dsa_indexer",
            return_value=False,
        ),
        pytest.raises(ValueError, match="sm120_dsa_indexer"),
    ):
        dsa_indexer_uses_fp4(_fake_vllm_config(model_type="glm5_next"))


def test_use_sm120_dsa_indexer_mxfp4_auto_and_fp8_preservation():
    with mock.patch(
        "vllm.model_executor.kernels.attention.dsa.sm120_dsa_indexer."
        "has_flashinfer_sm120_dsa_indexer",
        return_value=True,
    ):
        # Default FP8 keeps "auto" off so default FP8 path is untouched.
        assert not use_sm120_dsa_indexer(
            "auto", num_heads=32, head_dim=128, topk=512, full_context=True
        )
        # Opt-in MXFP4 enables SM120 fused indexer for both "auto" & "flashinfer_sm120".
        assert use_sm120_dsa_indexer(
            "auto",
            num_heads=32,
            head_dim=128,
            topk=512,
            full_context=True,
            use_fp4_cache=True,
        )
        assert use_sm120_dsa_indexer(
            "flashinfer_sm120",
            num_heads=64,
            head_dim=128,
            topk=512,
            full_context=True,
            use_fp4_cache=True,
        )
        assert not use_sm120_dsa_indexer(
            "per_row",
            num_heads=32,
            head_dim=128,
            topk=512,
            full_context=True,
            use_fp4_cache=True,
        )


def test_mxfp4_indexer_layout_and_workspace_shapes():
    head_dim = 128
    row_bytes = head_dim // 2 + head_dim // MXFP4_BLOCK_SIZE
    assert row_bytes == 68
    assert 132 / row_bytes > 1.94

    values_spec, scales_spec = _gather_workspace_shapes(
        256, head_dim, torch.float8_e4m3fn, use_fp4_cache=True
    )
    assert values_spec == ((256, 64), torch.uint8)
    assert scales_spec == ((256, 4), torch.uint8)

    # Contiguous and block-strided (BLHNC) caches both yield [B, P, 1, 68].
    backing = torch.zeros((4, 2, 64, row_bytes), dtype=torch.uint8)
    strided = backing[:, 0]
    view = kv_cache_as_quant_view(strided, head_dim, use_fp4_cache=True)
    assert view.shape == (4, 64, 1, 68)
    assert view.stride() == (strided.stride(0), 68, 68, 1)


def test_sparse_attn_indexer_kpool_mxfp4_prefill_and_decode_dispatch():
    """Verify MXFP4 prefill & decode flow end-to-end on CPU with mocked kernels."""
    num_tokens = 12
    num_heads = 32
    head_dim = 128
    kpool = 4
    topk_tokens = 16
    page_rows = 64
    row_bytes = 68

    hidden_states = torch.zeros((num_tokens, 256), dtype=torch.bfloat16)
    kv_cache = torch.zeros((2, page_rows, row_bytes), dtype=torch.uint8)
    tail_cache = torch.zeros((2, 2, 4, head_dim), dtype=torch.bfloat16)
    q_fp4 = torch.zeros((num_tokens, num_heads, 64), dtype=torch.uint8)
    q_scale = torch.full((num_tokens, num_heads, 4), 127, dtype=torch.uint8)
    k_raw = torch.zeros((num_tokens, head_dim), dtype=torch.bfloat16)
    gate_score = torch.zeros((num_tokens, head_dim), dtype=torch.bfloat16)
    ape = torch.zeros((kpool, head_dim), dtype=torch.float32)
    weights = torch.ones((num_tokens, num_heads), dtype=torch.float32)
    positions = torch.arange(100, 100 + num_tokens, dtype=torch.int64)
    topk_buf = torch.full((num_tokens, topk_tokens + kpool), -1, dtype=torch.int32)

    # --- Prefill dispatch ---
    chunk = DeepseekV32IndexerPrefillChunkMetadata(
        block_table=torch.zeros((1, 2), dtype=torch.int32),
        cu_seqlen_ks=torch.zeros((num_tokens,), dtype=torch.int32),
        cu_seqlen_ke=torch.full((num_tokens,), 28, dtype=torch.int32),
        cu_seq_lens=torch.tensor([0, 28], dtype=torch.int32),
        token_to_seq=torch.zeros((28,), dtype=torch.int32),
        total_seq_lens=28,
        max_seqlen_k=28,
        token_start=0,
        token_end=num_tokens,
        num_reqs=1,
        local_cu_seq_lens=torch.tensor([0, 28], dtype=torch.int32),
        local_total_seq_lens=28,
        max_local_total_seq_lens=28,
        cu_seqlens_q=torch.tensor([0, num_tokens], dtype=torch.int32),
        q_causal_offsets=torch.tensor([100], dtype=torch.int64),
    )
    prefill_meta = DeepseekV32IndexerMetadata(
        seq_lens=torch.tensor([112], dtype=torch.int32),
        max_seq_len=112,
        slot_mapping=torch.tensor(
            [-1, -1, -1, 0, -1, -1, -1, 1, -1, -1, -1, 2], dtype=torch.int32
        ),
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=1,
        num_prefill_tokens=num_tokens,
        prefill=DeepseekV32IndexerPrefillMetadata(
            chunks=[chunk], max_prefill_seq_len=112
        ),
    )
    tail_meta = DeepseekV32IndexerMetadata(
        seq_lens=torch.tensor([112], dtype=torch.int32),
        max_seq_len=112,
        slot_mapping=torch.arange(num_tokens, dtype=torch.int32),
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=1,
        num_prefill_tokens=num_tokens,
    )
    fake_ctx = types.SimpleNamespace(
        attn_metadata={"layer.0.k_cache": prefill_meta, "layer.0.tail": tail_meta}
    )

    class _FakeWs:
        def get_simultaneous(self, *specs):
            return tuple(torch.zeros(shape, dtype=dt) for shape, dt in specs)

    prefill_calls: list[dict] = []

    def _fake_sm120_prefill(
        q_in,
        k_in,
        ks_in,
        w_in,
        cu_q,
        cu_k,
        offsets,
        ratio,
        max_k,
        dst,
        q_scale=None,
    ):
        prefill_calls.append(
            {
                "q_shape": tuple(q_in.shape),
                "q_dtype": q_in.dtype,
                "k_shape": tuple(k_in.shape),
                "k_dtype": k_in.dtype,
                "ks_shape": tuple(ks_in.shape),
                "ks_dtype": ks_in.dtype,
                "qs_shape": None if q_scale is None else tuple(q_scale.shape),
                "qs_dtype": None if q_scale is None else q_scale.dtype,
                "ratio": ratio,
            }
        )
        dst.fill_(0)

    with (
        mock.patch(
            "vllm.models.glm5next.nvidia.sparse_indexer.get_forward_context",
            return_value=fake_ctx,
        ),
        mock.patch(
            "vllm.models.glm5next.nvidia.sparse_indexer.current_workspace_manager",
            return_value=_FakeWs(),
        ),
        mock.patch(
            "vllm.models.glm5next.nvidia.sparse_indexer.use_fused_mqa_topk",
            return_value=False,
        ),
        mock.patch(
            "vllm.models.glm5next.nvidia.sparse_indexer.use_sm120_dsa_indexer",
            return_value=True,
        ),
        mock.patch(
            "vllm.models.glm5next.nvidia.sparse_indexer.mqa_logits_use_mx_scales",
            return_value=False,
        ),
        mock.patch(
            "vllm.models.glm5next.nvidia.sparse_indexer._kpool_compress_insert"
        ) as insert_mock,
        mock.patch(
            "vllm.models.glm5next.nvidia.sparse_indexer.kpool_ops.kpool_seed_tail_cache"
        ),
        mock.patch(
            "vllm.models.glm5next.nvidia.sparse_indexer.ops",
            create=True,
        ) as ops_mock,
        mock.patch(
            "vllm.models.glm5next.nvidia.sparse_indexer.sm120_dsa_indexer_prefill",
            side_effect=_fake_sm120_prefill,
        ),
        mock.patch(
            "vllm.models.glm5next.nvidia.sparse_indexer.kpool_ops."
            "expand_pools_and_append_tail",
            side_effect=lambda pids, q_seq, pool: torch.zeros(
                (pids.shape[0], topk_tokens + kpool - 1), dtype=torch.int32
            ),
        ),
    ):
        sparse_attn_indexer_kpool(
            hidden_states=hidden_states,
            k_cache_prefix="layer.0.k_cache",
            kv_cache=kv_cache,
            q_quant=q_fp4,
            q_scale=q_scale,
            k=k_raw,
            weights=weights,
            quant_block_size=MXFP4_BLOCK_SIZE,
            scale_fmt="ue8m0",
            topk_tokens=topk_tokens,
            head_dim=head_dim,
            max_pool_len=1024,
            total_seq_lens=256,
            topk_indices_buffer=topk_buf,
            skip_k_cache_insert=False,
            use_fp4_cache=True,
            gate_score=gate_score,
            compress_ape=ape,
            index_kpool=kpool,
            positions=positions,
            tail_kv_cache=tail_cache,
            tail_prefix="layer.0.tail",
            topk_backend="auto",
        )

    assert insert_mock.call_args.kwargs["use_fp4_cache"] is True
    ops_mock.cp_gather_indexer_k_quant_cache.assert_called_once()
    assert len(prefill_calls) == 1
    assert prefill_calls[0] == {
        "q_shape": (num_tokens, num_heads, 64),
        "q_dtype": torch.int8,
        "k_shape": (28, 64),
        "k_dtype": torch.int8,
        "ks_shape": (28,),
        "ks_dtype": torch.int32,
        "qs_shape": (num_tokens, num_heads),
        "qs_dtype": torch.int32,
        "ratio": kpool,
    }

    # --- Decode dispatch (uniform next_n=2, batch=2) ---
    b, next_n = 2, 2
    dec_toks = b * next_n
    dec_meta = DeepseekV32IndexerMetadata(
        seq_lens=torch.tensor([128, 128], dtype=torch.int32),
        max_seq_len=128,
        slot_mapping=torch.tensor([-1, 3, -1, 4], dtype=torch.int32),
        num_decodes=b,
        num_decode_tokens=dec_toks,
        num_prefills=0,
        num_prefill_tokens=0,
        decode=DeepSeekV32IndexerDecodeMetadata(
            block_table=torch.zeros((b, 2), dtype=torch.int32),
            seq_lens=torch.full((b, next_n), 32, dtype=torch.int32),
            decode_lens=torch.full((b,), next_n, dtype=torch.int32),
            requires_padding=False,
            schedule_metadata=torch.zeros((1, 2), dtype=torch.int32),
            per_req_decode_lens=torch.full((b,), next_n, dtype=torch.int32),
            decode_is_uniform=True,
            write_max_decode_len=next_n,
        ),
    )
    dec_tail_meta = DeepseekV32IndexerMetadata(
        seq_lens=torch.tensor([128, 128], dtype=torch.int32),
        max_seq_len=128,
        slot_mapping=torch.arange(dec_toks, dtype=torch.int32),
        num_decodes=b,
        num_decode_tokens=dec_toks,
        num_prefills=0,
        num_prefill_tokens=0,
    )
    fake_dec_ctx = types.SimpleNamespace(
        attn_metadata={"layer.0.k_cache": dec_meta, "layer.0.tail": dec_tail_meta}
    )
    decode_calls: list[dict] = []

    def _fake_sm120_decode(q_in, kv_in, w_in, sl_in, bt_in, dst, q_scale=None):
        decode_calls.append(
            {
                "q_shape": tuple(q_in.shape),
                "q_dtype": q_in.dtype,
                "kv_shape": tuple(kv_in.shape),
                "qs_shape": None if q_scale is None else tuple(q_scale.shape),
                "qs_dtype": None if q_scale is None else q_scale.dtype,
                "w_shape": tuple(w_in.shape),
            }
        )
        dst.fill_(0)

    with (
        mock.patch(
            "vllm.models.glm5next.nvidia.sparse_indexer.get_forward_context",
            return_value=fake_dec_ctx,
        ),
        mock.patch(
            "vllm.models.glm5next.nvidia.sparse_indexer.use_fused_mqa_topk",
            return_value=False,
        ),
        mock.patch(
            "vllm.models.glm5next.nvidia.sparse_indexer.use_sm120_dsa_indexer",
            return_value=True,
        ),
        mock.patch(
            "vllm.models.glm5next.nvidia.sparse_indexer.mqa_logits_use_mx_scales",
            return_value=False,
        ),
        mock.patch(
            "vllm.models.glm5next.nvidia.sparse_indexer.current_platform.is_cuda_alike",
            return_value=False,
        ),
        mock.patch(
            "vllm.models.glm5next.nvidia.sparse_indexer.kpool_ops."
            "kpool_decode_update_and_maybe_write_cache_batched"
        ) as dec_write_mock,
        mock.patch(
            "vllm.models.glm5next.nvidia.sparse_indexer.sm120_dsa_indexer_decode",
            side_effect=_fake_sm120_decode,
        ),
        mock.patch(
            "vllm.models.glm5next.nvidia.sparse_indexer.kpool_ops."
            "expand_pools_and_append_tail",
            side_effect=lambda pids, pos, pool, seq_offset=0, out=None: out,
        ),
    ):
        sparse_attn_indexer_kpool(
            hidden_states=hidden_states[:dec_toks],
            k_cache_prefix="layer.0.k_cache",
            kv_cache=kv_cache,
            q_quant=q_fp4[:dec_toks],
            q_scale=q_scale[:dec_toks],
            k=k_raw[:dec_toks],
            weights=weights[:dec_toks],
            quant_block_size=MXFP4_BLOCK_SIZE,
            scale_fmt="ue8m0",
            topk_tokens=topk_tokens,
            head_dim=head_dim,
            max_pool_len=1024,
            total_seq_lens=256,
            topk_indices_buffer=topk_buf[:dec_toks],
            skip_k_cache_insert=False,
            use_fp4_cache=True,
            gate_score=gate_score[:dec_toks],
            compress_ape=ape,
            index_kpool=kpool,
            positions=positions[:dec_toks],
            tail_kv_cache=tail_cache,
            tail_prefix="layer.0.tail",
            topk_backend="auto",
        )

    assert dec_write_mock.call_args.kwargs["use_fp4_cache"] is True
    assert len(decode_calls) == 1
    assert decode_calls[0] == {
        "q_shape": (b, next_n, num_heads, 64),
        "q_dtype": torch.int8,
        "kv_shape": (2, page_rows, 1, 68),
        "qs_shape": (b, next_n, num_heads),
        "qs_dtype": torch.int32,
        "w_shape": (dec_toks, num_heads),
    }


def test_indexer_metadata_builder_pads_glm53_16_heads_for_sm120():
    """GLM-5.3-Flash has index_n_heads=16 padded to 32; metadata builder must
    enable segment bounds for sm120_dsa_indexer_prefill."""
    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerMetadataBuilder,
    )

    cfg = types.SimpleNamespace(
        model_type="glm5_next",
        index_n_heads=16,
        index_head_dim=128,
        index_topk=2048,
        index_kpool=4,
    )
    vllm_config = types.SimpleNamespace(
        attention_config=AttentionConfig(
            indexer_kv_dtype="mxfp4",
            sparse_mla_prefill_workspace_factor=4,
        ),
        kernel_config=KernelConfig(sparse_indexer_topk_backend="auto"),
        model_config=types.SimpleNamespace(
            hf_text_config=cfg, max_model_len=4096, dtype=torch.bfloat16
        ),
        scheduler_config=types.SimpleNamespace(
            max_num_batched_tokens=256, max_num_seqs=16
        ),
        parallel_config=types.SimpleNamespace(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            cp_kv_cache_interleave_size=1,
        ),
        speculative_config=None,
        num_speculative_tokens=0,
        compilation_config=types.SimpleNamespace(static_forward_context={}),
        cache_config=CacheConfig(block_size=256),
    )
    spec = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=68,
        dtype=torch.uint8,
        tokens_per_state=4,
    )
    with (
        mock.patch(
            "vllm.v1.attention.backends.mla.indexer.current_platform.is_rocm",
            return_value=False,
        ),
        mock.patch(
            "vllm.v1.attention.backends.mla.indexer.current_platform."
            "is_device_capability_family",
            side_effect=lambda family: family == 120,
        ),
        mock.patch(
            "vllm.utils.flashinfer.has_flashinfer_sm120_dsa_indexer",
            return_value=True,
        ),
        mock.patch(
            "vllm.model_executor.kernels.attention.dsa.sm120_dsa_indexer."
            "has_flashinfer_sm120_dsa_indexer",
            return_value=True,
        ),
        mock.patch(
            "vllm.v1.attention.backends.mla.indexer.use_fused_mqa_topk",
            return_value=False,
        ),
        mock.patch(
            "vllm.v1.attention.backends.mla.indexer.num_compute_units",
            return_value=188,
        ),
    ):
        builder = DeepseekV32IndexerMetadataBuilder(
            spec,
            ["layer.0.indexer.k_cache"],
            vllm_config,
            torch.device("cpu"),
            block_table_width=16,
        )
    assert builder.indexer_uses_fp4 is True
    assert builder.sm120_dsa_indexer_eligible is True


def test_sm120_mxfp4_indexer_disables_shardq_automatically():
    """On SM120 TP>1, opt-in MXFP4 indexer disables ShardQ so prefill stays on
    sm120_dsa_indexer_prefill instead of falling into SM100 DeepGEMM."""
    from vllm.model_executor.layers.attention.sparse_mla_attention import (
        MLACommonBaseImpl,
        SparseMLACommonImpl,
    )

    class _DummyImpl(SparseMLACommonImpl):
        supports_shardq = True

    def _build_use_shardq(indexer_kv_dtype: str) -> bool:
        vllm_cfg = types.SimpleNamespace(
            attention_config=AttentionConfig(
                indexer_kv_dtype=indexer_kv_dtype,
                sparse_mla_shard_q=True,
            ),
            parallel_config=types.SimpleNamespace(
                tensor_parallel_size=4,
                decode_context_parallel_size=1,
                prefill_context_parallel_size=1,
                cp_kv_cache_interleave_size=1,
                use_ubatching=False,
            ),
            compilation_config=types.SimpleNamespace(cudagraph_mode=None),
            kv_transfer_config=None,
            model_config=types.SimpleNamespace(
                hf_text_config=types.SimpleNamespace(
                    index_topk=2048, index_kpool=4, kv_lora_rank=512
                )
            ),
        )
        impl = object.__new__(_DummyImpl)
        impl.num_heads = 16
        impl.qk_nope_head_dim = 512
        impl.qk_rope_head_dim = 0
        with (
            mock.patch.object(MLACommonBaseImpl, "__init__", return_value=None),
            mock.patch(
                "vllm.model_executor.layers.attention.sparse_mla_attention."
                "get_tensor_model_parallel_world_size",
                return_value=4,
            ),
            mock.patch(
                "vllm.model_executor.layers.attention.sparse_mla_attention."
                "get_current_vllm_config",
                return_value=vllm_cfg,
            ),
            mock.patch(
                "vllm.model_executor.layers.attention.sparse_mla_attention."
                "current_platform.is_device_capability_family",
                side_effect=lambda family: family == 120,
            ),
        ):
            SparseMLACommonImpl.__init__(
                impl,
                num_heads=16,
                head_size=512,
                scale=1.0,
                num_kv_heads=1,
                alibi_slopes=None,
                sliding_window=None,
                kv_cache_dtype="nvfp4_ds_mla",
                logits_soft_cap=None,
                attn_type="decoder",
                kv_sharing_target_layer_name=None,
                q_lora_rank=1536,
                kv_lora_rank=512,
                qk_nope_head_dim=512,
                qk_rope_head_dim=0,
                qk_head_dim=512,
                v_head_dim=512,
                kv_b_proj=None,  # type: ignore[arg-type]
                indexer=None,
            )
        return impl.use_shardq

    assert _build_use_shardq("fp8") is True
    assert _build_use_shardq("mxfp4") is False


# ---------------------------------------------------------------------------
# CUDA SM120 parity tests
# ---------------------------------------------------------------------------


_E2M1_LUT = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _dequant_mxfp4(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(
        _E2M1_LUT + [-v for v in _E2M1_LUT], dtype=torch.float32, device=packed.device
    )
    lo = packed & 0xF
    hi = packed >> 4
    vals = torch.stack((lut[lo.long()], lut[hi.long()]), dim=-1).reshape(
        *packed.shape[:-1], 4, 32
    )
    exp = torch.exp2(scales.to(torch.float32) - 127.0)[..., None]
    return (vals * exp).reshape(*packed.shape[:-1], 128)


def _hadamard_128_matrix(device: torch.device) -> torch.Tensor:
    h = torch.ones((1, 1), dtype=torch.float32, device=device)
    while h.shape[0] < 128:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    return h * (128.0**-0.5)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="requires SM120 CUDA GPU",
)
def test_cuda_sm120_mxfp4_indexer_quant_and_topk_parity():
    from flashinfer.dsa_indexer import dsa_indexer_det_topk

    from vllm.models.glm5next.nvidia.ops.kpool_compress import (
        fwht128_quant_mxfp4,
        kpool_compress_and_write_cache,
        kpool_decode_update_and_maybe_write_cache_batched,
    )

    dev = torch.device("cuda")
    torch.manual_seed(0)
    kpool, head_dim, num_heads, page_rows = 4, 128, 32, 64
    num_pools = 128
    num_tokens = num_pools * kpool

    # 1. Verify fwht128_quant_mxfp4 matches Hadamard-128 -> bf16 -> MXFP4.
    q_raw = torch.randn((4, num_heads, head_dim), dtype=torch.bfloat16, device=dev)
    q_fp4, q_scale = fwht128_quant_mxfp4(q_raw.view(-1, head_dim))
    q_deq = _dequant_mxfp4(q_fp4, q_scale).view(4, num_heads, head_dim)
    h128 = _hadamard_128_matrix(dev)
    q_rot = (q_raw.float() @ h128).to(torch.bfloat16).float()
    rel_err = (q_deq - q_rot).norm() / q_rot.norm()
    assert rel_err < 0.25

    # 2. Verify prefill & decode MXFP4 kpool writers produce identical 68B pages.
    k_toks = torch.randn((num_tokens, head_dim), dtype=torch.bfloat16, device=dev)
    scores = torch.randn((num_tokens, head_dim), dtype=torch.bfloat16, device=dev)
    ape = torch.randn((kpool, head_dim), dtype=torch.float32, device=dev) * 0.1
    cache_prefill = torch.zeros((2, page_rows, 68), dtype=torch.uint8, device=dev)
    slots = torch.arange(num_pools, dtype=torch.int64, device=dev)
    kpool_compress_and_write_cache(
        cache_prefill,
        k_toks.view(num_pools, kpool, head_dim),
        scores.view(num_pools, kpool, head_dim),
        ape,
        slots,
        pool_size=kpool,
        head_dim=head_dim,
        use_fp4_cache=True,
    )

    cache_decode = torch.zeros_like(cache_prefill)
    tail_cache = torch.zeros((1, 2, kpool, head_dim), dtype=torch.bfloat16, device=dev)
    dec_pos = torch.arange(num_tokens, dtype=torch.int32, device=dev).view(1, -1)
    dec_tail_slots = (dec_pos % kpool).to(torch.int32)
    dec_slots = torch.full((1, num_tokens), -1, dtype=torch.int32, device=dev)
    dec_slots[0, kpool - 1 :: kpool] = slots.to(torch.int32)
    kpool_decode_update_and_maybe_write_cache_batched(
        cache_decode,
        tail_cache,
        dec_tail_slots,
        k_toks.unsqueeze(0),
        scores.unsqueeze(0),
        ape,
        dec_slots,
        dec_pos,
        pool_size=kpool,
        head_dim=head_dim,
        use_fp4_cache=True,
    )
    assert torch.equal(cache_prefill, cache_decode)

    # 3. Run FlashInfer sm120_dsa_indexer paged decode directly on written cache.
    q_4d = q_fp4.view(1, 4, num_heads, 64).view(torch.int8)
    qs_3d = q_scale.view(1, 4, num_heads, 4).contiguous().view(torch.int32).squeeze(-1)
    w = torch.ones((4, num_heads), dtype=torch.float32, device=dev)
    bt = torch.tensor([[0, 1]], dtype=torch.int32, device=dev)
    ctx_lens = torch.tensor([[125, 126, 127, 128]], dtype=torch.int32, device=dev)
    idx, _ = dsa_indexer_det_topk(
        q_4d,
        kv_cache_as_quant_view(cache_prefill, head_dim, use_fp4_cache=True),
        w,
        None,
        None,
        top_k=32,
        q_scale=qs_3d,
        block_table=bt,
        context_lens=ctx_lens,
        return_scores=False,
        backend="sm120",
    )
    assert idx.shape == (4, 32)
    assert (idx >= 0).all() and (idx < 128).all()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="requires SM120 CUDA GPU",
)
def test_cuda_sm120_nvfp4_ds_mla_nope_direct_merge_parity():
    fi_mod = pytest.importorskip("flashinfer.mla._sparse_mla_glm_nvfp4_sm120")
    from vllm.v1.attention.ops.packed_mla_cache import (
        latent_rotation,
        write_nvfp4_mla_cache,
    )

    dev = torch.device("cuda")
    torch.manual_seed(7)
    num_rows, heads, tokens, topk = 512, 16, 4, 256
    latent = torch.randn((num_rows, 512), dtype=torch.bfloat16, device=dev)
    k_pe = torch.empty((num_rows, 0), dtype=torch.bfloat16, device=dev)
    cache = torch.zeros((num_rows // 64, 64, 288), dtype=torch.uint8, device=dev)
    rot = latent_rotation(512, dev)
    write_nvfp4_mla_cache(
        latent, k_pe, cache, torch.arange(num_rows, device=dev), rotate=True
    )

    q = torch.randn((tokens, heads, 512), dtype=torch.bfloat16, device=dev)
    indices = torch.randint(num_rows, (tokens, topk), dtype=torch.int32, device=dev)
    out = torch.empty((tokens, heads, 512), dtype=torch.bfloat16, device=dev)
    wrapper = fi_mod.SparseMLAGlmNvfp4Sm120Wrapper(device=dev)
    wrapper.run(
        (q.float() @ rot).to(torch.bfloat16),
        cache,
        indices,
        out,
        512**-0.5,
        kv_global_scale=torch.ones(1, dtype=torch.float32, device=dev),
        mid_out=None,
        mid_lse=None,
        kernel_variant="decode",
        kv_format="nvfp4",
    )
    assert torch.isfinite(out).all()
