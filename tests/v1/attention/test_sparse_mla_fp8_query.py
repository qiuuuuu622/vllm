# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.attention import mla_attention as mla_mod
from vllm.model_executor.layers.attention import (
    sparse_mla_attention as sparse_mla_mod,
)
from vllm.model_executor.layers.attention.mla_attention import (
    MLACommonMetadataBuilder,
)
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    SparseMLACommonMetadata,
    SparseMLACommonMetadataBuilder,
)
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.mla.sparse_utils import SparseMLAPrefillRoute
from vllm.v1.attention.ops.dcp import MLADCPManager


class _DummyBackend:
    def __init__(self, name: str) -> None:
        self._name = name
        self.prepared: list[object] = []

    def get_name(self) -> str:
        return self._name

    def clone(self) -> "_DummyBackend":
        return _DummyBackend(self._name)

    def prepare_metadata(self, prefill_metadata: object) -> None:
        self.prepared.append(prefill_metadata)


class _DummyBuilder(SparseMLACommonMetadataBuilder[SparseMLACommonMetadata]):
    metadata_cls = SparseMLACommonMetadata


def _make_vllm_config(
    *,
    cache_dtype: str = "fp8",
    use_prefill_query_quantization: bool = True,
    trtllm_ragged_backend: str = "cute-dsl",
    dcp_world_size: int = 1,
    prefill_backend: _DummyBackend | None = None,
    layer_kv_cache_dtype: str | None = None,
    dcp_manager: MLADCPManager | None = None,
) -> SimpleNamespace:
    hf_text_config = SimpleNamespace(
        index_topk=512,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
    )
    model_config = SimpleNamespace(
        dtype=torch.bfloat16,
        max_model_len=2048,
        hf_text_config=hf_text_config,
        model_arch_config=SimpleNamespace(total_num_attention_heads=128),
        get_num_attention_heads=lambda parallel_config: 16,
    )
    attention_layer = SimpleNamespace(
        prefill_backend=prefill_backend,
        kv_cache_dtype=layer_kv_cache_dtype,
        impl=SimpleNamespace(
            masked_mha_available=False, supports_dcp_prefill_gather=False
        ),
        get_attn_backend=lambda: SimpleNamespace(
            get_name=lambda: "FLASHINFER_MLA_SPARSE"
        ),
        dcp_manager=dcp_manager,
    )
    return SimpleNamespace(
        model_config=model_config,
        cache_config=SimpleNamespace(block_size=64, cache_dtype=cache_dtype),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=1024, max_num_seqs=8),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=dcp_world_size,
            cp_kv_cache_interleave_size=1,
        ),
        attention_config=SimpleNamespace(
            use_prefill_query_quantization=use_prefill_query_quantization,
            trtllm_ragged_backend=trtllm_ragged_backend,
            hisparse_config=None,
            sparse_mla_force_mqa=False,
        ),
        compilation_config=SimpleNamespace(
            static_forward_context={"attn": attention_layer}
        ),
    )


def _patch_sm100(monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    for mod in (mla_mod, sparse_mla_mod):
        monkeypatch.setattr(
            mod.current_platform,
            "is_device_capability_family",
            lambda family, _enabled=enabled: _enabled and family == 100,
        )
        monkeypatch.setattr(
            mod.current_platform, "fp8_dtype", lambda: torch.float8_e4m3fn
        )


@pytest.mark.parametrize(
    ("is_sm100", "cache_dtype", "backend_name", "use_quant", "expected"),
    [
        (True, "fp8", "TRTLLM_RAGGED", True, torch.float8_e4m3fn),
        (True, "fp8", "FLASHINFER", True, torch.float8_e4m3fn),
        (True, "fp8", "TOKENSPEED_MLA", True, torch.float8_e4m3fn),
        (True, "fp8", "FLASH_ATTN", True, torch.bfloat16),
        (True, "auto", "TRTLLM_RAGGED", True, torch.bfloat16),
        (True, "fp8", "TRTLLM_RAGGED", False, torch.bfloat16),
        (False, "fp8", "TRTLLM_RAGGED", True, torch.bfloat16),
    ],
)
def test_determine_prefill_query_data_type_with_overrides(
    monkeypatch: pytest.MonkeyPatch,
    is_sm100: bool,
    cache_dtype: str,
    backend_name: str,
    use_quant: bool,
    expected: torch.dtype,
) -> None:
    _patch_sm100(monkeypatch, is_sm100)
    vllm_config = _make_vllm_config(
        cache_dtype="auto",
        use_prefill_query_quantization=use_quant,
    )
    got = MLACommonMetadataBuilder.determine_prefill_query_data_type(
        vllm_config,  # type: ignore[arg-type]
        torch.bfloat16,
        kv_cache_dtype=cache_dtype,
        prefill_backend_name=backend_name,
    )
    assert got == expected


@pytest.mark.parametrize(
    ("cache_dtype", "dcp_world_size", "expected_ws_dtype"),
    [
        ("fp8", 1, torch.float8_e4m3fn),
        ("fp8", 8, torch.bfloat16),
        ("fp8_ds_mla", 1, torch.bfloat16),
        ("nvfp4_ds_mla", 1, torch.bfloat16),
    ],
)
def test_sparse_builder_workspace_dtype_and_route_q_data_type(
    monkeypatch: pytest.MonkeyPatch,
    cache_dtype: str,
    dcp_world_size: int,
    expected_ws_dtype: torch.dtype,
) -> None:
    _patch_sm100(monkeypatch, True)
    monkeypatch.setattr(
        sparse_mla_mod,
        "get_dcp_group",
        lambda: SimpleNamespace(world_size=dcp_world_size),
    )
    dcp_manager: MLADCPManager | None = None
    if dcp_world_size > 1:
        dcp_manager = object.__new__(MLADCPManager)
        monkeypatch.setattr(dcp_manager, "init_kv_gather", lambda ws, sz: None)

    vllm_config = _make_vllm_config(
        cache_dtype=cache_dtype,
        use_prefill_query_quantization=True,
        trtllm_ragged_backend="cute-dsl",
        dcp_world_size=dcp_world_size,
        prefill_backend=_DummyBackend("TRTLLM_RAGGED"),
        dcp_manager=dcp_manager,
    )
    kv_cache_spec = SimpleNamespace(
        block_size=64,
        page_size_bytes=64 * 576,
        cache_dtype_str=cache_dtype,
    )
    builder = _DummyBuilder(
        kv_cache_spec,  # type: ignore[arg-type]
        ["attn"],
        vllm_config,  # type: ignore[arg-type]
        torch.device("cpu"),
    )
    assert builder.q_data_type == torch.float8_e4m3fn
    assert builder.chunked_prefill_workspace.dtype == expected_ws_dtype
    assert builder._align_chunked_context_indptr is True

    # Verify align_indptr propagation and DENSE_MHA vs SPARSE_MQA q_data_type.
    seen_align: list[bool] = []
    orig_build_ctx = sparse_mla_mod.build_mla_chunked_context_metadata

    def _spy_build_ctx(*args, **kwargs):
        seen_align.append(bool(kwargs.get("align_indptr", False)))
        return orig_build_ctx(*args, **kwargs)

    monkeypatch.setattr(
        sparse_mla_mod, "build_mla_chunked_context_metadata", _spy_build_ctx
    )
    monkeypatch.setattr(
        builder,
        "_build_req_id_per_token",
        lambda meta: torch.zeros(meta.num_actual_tokens, dtype=torch.int32),
    )
    builder.reorder_batch_threshold = 1
    if dcp_world_size > 1:
        # DCP chunked-context construction expects an initialized dcp_group rank.
        return

    # Short prompt (seq_len=128 <= index_topk=512) with cached context -> DENSE_MHA.
    dense_common = CommonAttentionMetadata(
        query_start_loc=torch.tensor([0, 64], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 64], dtype=torch.int32),
        seq_lens=torch.tensor([128], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([128], dtype=torch.int32),
        num_reqs=1,
        num_actual_tokens=64,
        max_query_len=64,
        max_seq_len=128,
        block_table_tensor=torch.tensor([[0, 1]], dtype=torch.int32),
        slot_mapping=torch.arange(64, 128, dtype=torch.int64),
    )
    dense_meta = builder.build(0, dense_common)
    assert dense_meta.prefill is not None
    assert dense_meta.prefill.route is SparseMLAPrefillRoute.DENSE_MHA
    assert dense_meta.prefill.q_data_type == torch.float8_e4m3fn
    assert seen_align == [True]

    # Long prompt (seq_len=1024 > index_topk=512) -> SPARSE_MQA keeps model dtype.
    sparse_common = CommonAttentionMetadata(
        query_start_loc=torch.tensor([0, 64], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 64], dtype=torch.int32),
        seq_lens=torch.tensor([1024], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([1024], dtype=torch.int32),
        num_reqs=1,
        num_actual_tokens=64,
        max_query_len=64,
        max_seq_len=1024,
        block_table_tensor=torch.arange(16, dtype=torch.int32).unsqueeze(0),
        slot_mapping=torch.arange(960, 1024, dtype=torch.int64),
    )
    sparse_meta = builder.build(0, sparse_common)
    assert sparse_meta.prefill is not None
    assert sparse_meta.prefill.route is SparseMLAPrefillRoute.SPARSE_MQA
    assert sparse_meta.prefill.q_data_type == torch.bfloat16
