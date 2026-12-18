# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Behavior checks for FlashInfer SM120 sparse MLA backend selection."""

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
import torch

from vllm.config import set_current_vllm_config
from vllm.models.deepseek_v4.nvidia.flashinfer_sparse import (
    required_sm120_sparse_topk,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.utils import flashinfer as fi_utils
from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
    FlashInferMLASparseSM120Backend,
)
from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 import (
    FlashInferMLASparseSM120Impl,
)
from vllm.v1.attention.backends.registry import AttentionBackendEnum

if TYPE_CHECKING:
    from vllm.model_executor.layers.linear import ColumnParallelLinear


def _fake_vllm_config(model_type: str) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type=model_type, index_topk=2048),
        ),
    )


def test_sm120_backend_uses_dedicated_backend_name() -> None:
    assert FlashInferMLASparseSM120Backend.get_name() == "FLASHINFER_MLA_SPARSE_SM120"
    assert (
        AttentionBackendEnum.FLASHINFER_MLA_SPARSE_SM120.get_class()
        is FlashInferMLASparseSM120Backend
    )


def test_sm120_dense_prefill_requires_rope_tail(monkeypatch) -> None:
    monkeypatch.setattr(fi_utils, "has_flashinfer_sparse_mla_sm120", lambda: True)
    vllm_config = _fake_vllm_config("deepseek_v32")
    vllm_config.parallel_config = SimpleNamespace(decode_context_parallel_size=1)

    def build_impl(qk_rope_head_dim: int):
        def fake_common_init(self, *args, **kwargs) -> None:
            self.qk_rope_head_dim = qk_rope_head_dim
            self.topk_indices_buffer = kwargs["topk_indices_buffer"]

        monkeypatch.setattr(
            "vllm.model_executor.layers.attention.sparse_mla_attention."
            "SparseMLACommonImpl.__init__",
            fake_common_init,
        )
        with set_current_vllm_config(vllm_config):
            return FlashInferMLASparseSM120Impl(
                num_heads=64,
                head_size=512 + qk_rope_head_dim,
                scale=1.0,
                num_kv_heads=1,
                alibi_slopes=None,
                sliding_window=None,
                kv_cache_dtype="fp8_ds_mla",
                logits_soft_cap=None,
                attn_type="decoder",
                kv_sharing_target_layer_name=None,
                q_lora_rank=None,
                kv_lora_rank=512,
                qk_nope_head_dim=128,
                qk_rope_head_dim=qk_rope_head_dim,
                qk_head_dim=128 + qk_rope_head_dim,
                v_head_dim=512,
                kv_b_proj=cast("ColumnParallelLinear", None),
                topk_indices_buffer=torch.empty(1, dtype=torch.int32),
            )

    assert build_impl(qk_rope_head_dim=64).supports_dense_mha_prefill
    assert not build_impl(qk_rope_head_dim=0).supports_dense_mha_prefill


def test_v32_glm_sm120_backend_accepts_glm_block_size(
    monkeypatch,
) -> None:
    monkeypatch.setattr(fi_utils, "has_flashinfer_sparse_mla_sm120", lambda: True)

    with set_current_vllm_config(_fake_vllm_config("glm4_moe")):
        invalid_reasons = FlashInferMLASparseSM120Backend.validate_configuration(
            head_size=576,
            dtype=torch.bfloat16,
            kv_cache_dtype="fp8",
            block_size=256,
            use_mla=True,
            has_sink=False,
            use_sparse=True,
            use_mm_prefix=False,
            use_per_head_quant_scales=False,
            device_capability=DeviceCapability(12, 0),
            attn_type="decoder",
        )

    assert invalid_reasons == []


def test_sm120_dsv4_capability_checks_exact_dispatch_shape(monkeypatch) -> None:
    fake_module = SimpleNamespace(
        _DECODE_DSV4_DISPATCH=frozenset({(32, 128), (32, 192)})
    )
    monkeypatch.setattr(fi_utils, "has_flashinfer_sparse_mla_sm120", lambda: True)
    monkeypatch.setattr(fi_utils, "_get_submodule", lambda _name: fake_module)
    fi_utils.has_flashinfer_sparse_mla_sm120_config.cache_clear()

    assert fi_utils.has_flashinfer_sparse_mla_sm120_config(32, 128)
    assert fi_utils.has_flashinfer_sparse_mla_sm120_config(32, 192)
    assert not fi_utils.has_flashinfer_sparse_mla_sm120_config(32, 256)
    assert not fi_utils.has_flashinfer_sparse_mla_sm120_config(16, 192)

    fi_utils.has_flashinfer_sparse_mla_sm120_config.cache_clear()


def test_sm120_dsv4_required_topk_tracks_dspark_width() -> None:
    causal = SimpleNamespace(
        attention_config=SimpleNamespace(use_non_causal=False),
        speculative_config=SimpleNamespace(num_speculative_tokens=5),
    )
    dspark = SimpleNamespace(
        attention_config=SimpleNamespace(use_non_causal=True),
        speculative_config=SimpleNamespace(num_speculative_tokens=5),
    )

    assert required_sm120_sparse_topk(causal, 128) == 128
    assert required_sm120_sparse_topk(dspark, 128) == 192


@pytest.mark.parametrize(
    "mxfp8_env,cache_dtype,v41_record",
    [
        ("0", "fp8_ds_mla", False),
        ("1", "fp8_ds_mla", True),
        ("0", "nvfp4_ds_mla", True),
    ],
)
def test_dsv41_record_follows_kv_cache_dtype(
    mxfp8_env, cache_dtype, v41_record, monkeypatch
):
    """`--kv-cache-dtype nvfp4_ds_mla` alone selects the 528 B window record;
    fp8_ds_mla keeps the V4 record unless VLLM_DSV41_MXFP8_KV is set."""
    from vllm.models.deepseek_v41.attention import _use_v41_mxfp8_kv_record
    from vllm.models.deepseek_v41.nvidia.flashinfer_sparse import _sm120_kv_format

    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        current_platform, "is_device_capability_family", lambda n: n == 120
    )
    monkeypatch.setenv("VLLM_DSV41_MXFP8_KV", mxfp8_env)
    assert _use_v41_mxfp8_kv_record(cache_dtype) is v41_record
    assert _sm120_kv_format(True, "nvfp4_ds_mla") == "fp8_dsv41_inline_fp4_ca"
    assert _sm120_kv_format(True, None) == "fp8_dsv41_inline"


@pytest.mark.parametrize(
    "cc,reader,accepted", [(12, True, True), (12, False, False), (10, True, False)]
)
def test_dsv41_mixed_cache_selection(cc, reader, accepted, monkeypatch):
    from vllm.models.deepseek_v41.nvidia.flashinfer_sparse import (
        DeepseekV4FlashInferMLASparseBackend,
    )

    monkeypatch.setenv("VLLM_DSV41_MXFP8_KV", "0")
    monkeypatch.setattr(fi_utils, "has_flashinfer_sparse_mla_sm120", lambda: True)
    monkeypatch.setattr(fi_utils, "has_flashinfer_dsv41_inline_fp4_ca", lambda: reader)
    error = DeepseekV4FlashInferMLASparseBackend.supports_combination(
        512,
        torch.bfloat16,
        "nvfp4_ds_mla",
        64,
        True,
        True,
        True,
        False,
        DeviceCapability(cc, 0),
    )
    assert (error is None) == accepted


@pytest.mark.parametrize("tokens", [64, 256])
def test_dsv41_mixed_compressed_cache_block_stride(tokens, monkeypatch):
    from vllm.models.deepseek_v41.nvidia.flashinfer_sparse import (
        DeepseekV4FlashInferMLASparseBackend as backend,
    )
    from vllm.utils.math_utils import round_up
    from vllm.v1.kv_cache_interface import MLAAttentionSpec
    from vllm.v1.worker.utils import AttentionGroup, customize_attention_spec

    monkeypatch.setattr(
        current_platform, "is_device_capability_family", lambda n: n == 120
    )
    spec = customize_attention_spec(
        backend,
        MLAAttentionSpec(
            block_size=tokens,
            tokens_per_state=2,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.uint8,
            state_content_bytes=288,
            cache_dtype_str="nvfp4_ds_mla",
            alignment=512,
        ),
        "attn",
    )
    stride = round_up(spec.page_size_bytes + 512, spec.get_block_stride_alignment())
    cache = torch.empty_strided(
        (2, 1, tokens // 2, 288), (stride, 288, 288, 1), dtype=torch.uint8
    )
    group = AttentionGroup(backend, ["attn"], spec, 0, kernel_block_size=64)
    pages = group.map_kv_cache_to_kernel_blocks(cache)
    page_id = group.kernel_block_stride or 1
    pages[page_id, 0, 0].fill_(3)
    assert pages.stride(0) % 288 == 0
    assert torch.all(cache[1, 0, 0] == 3)


@torch.inference_mode()
def _check_sm120_sparse_dcp(
    config, rope_dim: int, block_size: int, interleave: int, tokens: int = 4
):
    """Real backend + packed KV + collective; compare to unsharded BF16 output."""
    from dataclasses import replace

    from vllm.config import ParallelConfig
    from vllm.distributed import get_dcp_group, get_tensor_model_parallel_world_size
    from vllm.model_executor.layers.linear import ColumnParallelLinear
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
        FlashInferMLASparseMetadata,
    )
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 import (
        FlashInferMLASparseSM120Impl,
    )
    from vllm.v1.attention.ops.dcp import dcp_a2a_lse_reduce

    group = get_dcp_group()
    rank, world = group.rank_in_group, group.world_size
    heads, length, topk = 64, 4096, 2048
    device = torch.device("cuda", torch.accelerator.current_device_index())
    torch.manual_seed(17)
    rows = torch.zeros(length, 528 + 2 * rope_dim, dtype=torch.uint8, device=device)
    rows[:, :512] = (
        (torch.randn(length, 512, device=device) * 16)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    glm = config.model_config.hf_text_config.model_type.startswith("glm")
    scales = torch.full((length, 4), 0.035 if glm else 0.03125, device=device)
    rows[:, 512:528] = scales.view(torch.uint8)
    rows[:, 528:] = (
        (torch.randn(length, rope_dim, device=device) * 0.25)
        .to(torch.bfloat16)
        .view(torch.uint8)
    )
    q = (torch.randn(tokens, heads, 512 + rope_dim, device=device) * 0.25).to(
        torch.bfloat16
    )
    # Offset into a shared index buffer, with unequal local counts and a row
    # that is empty on all ranks. Row 0 belongs only to rank 0.
    logical = torch.full((tokens + 1, topk), -1, dtype=torch.int32, device=device)
    logical[1, 0] = 0
    ids = torch.arange(length, device=device)
    if world > 1:
        # A 1:7 split exposes an incorrect logarithm base in the LSE merge.
        logical[2, :8] = torch.cat(
            (
                ids[(ids // interleave) % world == 0][:1],
                ids[(ids // interleave) % world == 1][:7],
            )
        ).int()
    else:
        logical[2, :8] = ids[:8].int()
    logical[3:tokens] = torch.randperm(length, device=device)[:topk].int()
    # Exact 1:7 attention: one value is 1, the other seven are 0, and
    # zero queries make every score equal. The result is exactly 1/8;
    # shard-local FP8 probability rounding cannot obscure the LSE-base check.
    exact_ids = logical[2, :8].long()
    rows[exact_ids, :512] = 0
    rows[exact_ids[0], :512] = torch.ones(
        512, dtype=torch.float8_e4m3fn, device=device
    ).view(torch.uint8)
    rows[exact_ids, 512:528] = torch.ones(8, 4, device=device).view(torch.uint8)
    q[1].zero_()

    def make_impl(current_config, num_heads, indices):
        with set_current_vllm_config(current_config):
            proj = ColumnParallelLinear(
                512,
                num_heads * get_tensor_model_parallel_world_size() * 256,
                bias=False,
                params_dtype=torch.bfloat16,
            )
            return FlashInferMLASparseSM120Impl(
                num_heads=num_heads,
                head_size=512 + rope_dim,
                scale=128**-0.5,
                num_kv_heads=1,
                alibi_slopes=None,
                sliding_window=None,
                kv_cache_dtype="fp8_ds_mla",
                logits_soft_cap=None,
                attn_type="decoder",
                kv_sharing_target_layer_name=None,
                q_lora_rank=None,
                kv_lora_rank=512,
                qk_nope_head_dim=128,
                qk_rope_head_dim=rope_dim,
                qk_head_dim=128 + rope_dim,
                v_head_dim=128,
                kv_b_proj=proj,
                topk_indices_buffer=indices,
            )

    impl = make_impl(config, heads // world, logical)
    reference_config = replace(
        config,
        parallel_config=ParallelConfig(
            tensor_parallel_size=world,
            decode_context_parallel_size=1,
            disable_custom_all_reduce=True,
            distributed_executor_backend="external_launcher",
        ),
    )
    reference = make_impl(reference_config, heads, logical[1:])
    owned = ids[(ids // interleave) % world == rank]
    nblocks = owned.numel() // block_size
    # Two layers interleaved at block granularity (BLHNC layout).
    storage = torch.full(
        (nblocks, 2, block_size, rows.shape[-1]), 255, dtype=torch.uint8, device=device
    )
    cache = storage[:, 0]
    blocks = torch.randperm(nblocks, device=device).int()
    local = torch.arange(owned.numel(), device=device)
    cache[blocks[local // block_size].long(), local % block_size] = rows[owned]
    metadata = FlashInferMLASparseMetadata(
        num_reqs=1,
        max_query_len=tokens,
        max_seq_len=length,
        num_actual_tokens=tokens,
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32, device=device),
        slot_mapping=torch.full((tokens,), -1, dtype=torch.int64, device=device),
        num_decodes=int(tokens == 4),
        num_decode_tokens=tokens if tokens == 4 else 0,
        num_prefills=int(tokens != 4),
        block_table=blocks[None],
        req_id_per_token=torch.zeros(tokens, dtype=torch.int32, device=device),
        block_size=block_size,
        topk_tokens=topk,
        topk_start=1,
        cp_kv_cache_interleave_size=interleave,
    )
    ref_meta = replace(
        metadata,
        topk_start=0,
        block_size=64,
        block_table=torch.arange(length // 64, dtype=torch.int32, device=device)[None],
    )
    full_cache = rows.view(-1, 64, rows.shape[-1])

    def run():
        return impl.forward_mqa((q[..., :512], q[..., 512:]), cache, metadata, None)

    def check(output, lse):
        expected, _ = reference.forward_mqa(q, full_cache, ref_meta, None)
        if world > 1:
            assert lse is not None and lse.shape == (tokens, heads)
            # Empty rows must have an exact neutral value before communication.
            assert torch.count_nonzero(output[-1]) == 0
            assert torch.isneginf(lse[-1]).all()
            if rank:
                assert torch.count_nonzero(output[0]) == 0
                assert torch.isneginf(lse[0]).all()
            output = dcp_a2a_lse_reduce(
                output, lse, group, is_lse_base_on_e=impl.lse_base_on_e
            )
            expected = expected[
                :, rank * (heads // world) : (rank + 1) * (heads // world)
            ]
        else:
            assert lse is None
        assert torch.isfinite(output).all()
        torch.testing.assert_close(output, expected, atol=0.02, rtol=0.02)

    with set_current_vllm_config(config):
        output, lse = run()
        check(output, lse)
        saved_output, saved_lse = output.clone(), None if lse is None else lse.clone()
        # Another launch must not overwrite results retained for the DCP merge.
        q.mul_(0.5)
        run()
        torch.testing.assert_close(output, saved_output, atol=0, rtol=0)
        if lse is not None:
            torch.testing.assert_close(lse, saved_lse, atol=0, rtol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured, captured_lse = run()
        q.mul_(0.5)
        logical[3:tokens].add_(interleave).remainder_(length)
        graph.replay()
        eager, eager_lse = run()
        torch.testing.assert_close(captured, eager, atol=0, rtol=0)
        if captured_lse is not None:
            torch.testing.assert_close(captured_lse, eager_lse, atol=0, rtol=0)
        check(captured, captured_lse)


def _sm120_sparse_config(path, model_kind, world_size):
    from transformers import DeepseekV32Config, Glm5NextConfig, GlmMoeDsaConfig

    from vllm.config import KernelConfig, ModelConfig, ParallelConfig, VllmConfig

    config_cls, architecture, rope_dim = {
        "deepseek": (DeepseekV32Config, "DeepseekV32ForCausalLM", 64),
        "glm": (GlmMoeDsaConfig, "GlmMoeDsaForCausalLM", 64),
        "glm_nope": (Glm5NextConfig, "Glm5NextForCausalLM", 0),
    }[model_kind]
    config_cls(architectures=[architecture], qk_rope_head_dim=rope_dim).save_pretrained(
        path
    )
    return VllmConfig(
        model_config=ModelConfig(
            model=str(path),
            dtype="bfloat16",
            max_model_len=4096,
            skip_tokenizer_init=True,
        ),
        parallel_config=ParallelConfig(
            tensor_parallel_size=world_size,
            decode_context_parallel_size=world_size,
            disable_custom_all_reduce=True,
            distributed_executor_backend="external_launcher",
        ),
        kernel_config=KernelConfig(enable_jit_warmup=False),
    ), rope_dim


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(120), reason="SM120/SM121 kernel"
)
@pytest.mark.parametrize("model_kind", ["deepseek", "glm", "glm_nope"])
@pytest.mark.parametrize("block_size,interleave", [(64, 1), (256, 64)])
@pytest.mark.parametrize("tokens", [4, 128])
def test_sm120_sparse_packed_cache_and_graph(
    tmp_path, dist_init, workspace_init, model_kind, block_size, interleave, tokens
):
    config, rope_dim = _sm120_sparse_config(tmp_path, model_kind, 1)
    _check_sm120_sparse_dcp(config, rope_dim, block_size, interleave, tokens)


def _sm120_dcp_worker(rank, world_size, init_method, local_rank=None):
    from tempfile import TemporaryDirectory

    from vllm.config import ParallelConfig, VllmConfig
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    local_rank = rank if local_rank is None else local_rank
    torch.accelerator.set_device_index(local_rank)
    config = VllmConfig(
        parallel_config=ParallelConfig(
            tensor_parallel_size=world_size,
            decode_context_parallel_size=world_size,
            disable_custom_all_reduce=True,
            distributed_executor_backend="external_launcher",
        )
    )
    with set_current_vllm_config(config):
        init_distributed_environment(
            world_size=world_size,
            rank=rank,
            local_rank=local_rank,
            distributed_init_method=init_method,
        )
        initialize_model_parallel(
            tensor_model_parallel_size=world_size,
            decode_context_model_parallel_size=world_size,
        )
        init_workspace_manager(torch.device("cuda", local_rank))
    try:
        for kind in ("deepseek", "glm", "glm_nope"):
            with TemporaryDirectory() as path:
                config, rope_dim = _sm120_sparse_config(path, kind, world_size)
                for block_size, interleave in ((64, 1), (256, 64)):
                    for tokens in (4, 128):
                        _check_sm120_sparse_dcp(
                            config, rope_dim, block_size, interleave, tokens
                        )
    finally:
        cleanup_dist_env_and_memory()


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(120)
    or torch.accelerator.device_count() < 2,
    reason="Two SM120/SM121 GPUs required for the real DCP collective",
)
def test_sm120_sparse_dcp(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_sm120_dcp_worker, args=(2, f"file://{tmp_path / 'dist'}"), nprocs=2)


def test_sm120_dsv4_splitk_workspace_sizing_and_cg_guard(monkeypatch) -> None:
    """SM120 split-K workspace grows for 1M C128 extra_topk=8192 before first
    allocation and refuses reallocation once allocated (CUDA graph safety)."""
    from vllm.models.deepseek_v4.nvidia import flashinfer_sparse as v4_fi
    from vllm.models.deepseek_v41.nvidia import flashinfer_sparse as v41_fi

    default_bytes = v4_fi._FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE
    assert default_bytes == 128 * 1024 * 1024

    # 1M context C128: cdiv(1_048_576, 128) = 8192, rounded to 128 = 8192.
    # splits = cdiv(128, 64) + cdiv(8192, 64) = 2 + 128 = 130.
    c128_1m_64h = v4_fi.sm120_splitk_workspace_bytes(
        padded_heads=64, required_topk=128, extra_topk=8192
    )
    assert c128_1m_64h == 64 * 64 * (130 * (512 * 2 + 4) + 4)
    assert c128_1m_64h > default_bytes

    c128_1m_128h = v4_fi.sm120_splitk_workspace_bytes(
        padded_heads=128, required_topk=128, extra_topk=8192
    )
    assert c128_1m_128h == 2 * c128_1m_64h

    # Small decode stays below the 128 MiB floor.
    small_bytes = v4_fi.sm120_splitk_workspace_bytes(
        padded_heads=64, required_topk=128, extra_topk=512
    )
    assert small_bytes == 64 * 64 * (10 * (512 * 2 + 4) + 4)
    assert small_bytes < default_bytes

    # Isolate module globals and avoid allocating hundreds of MiB on CPU.
    monkeypatch.setattr(v4_fi, "_flashinfer_dsv4_workspace_bytes", default_bytes)
    monkeypatch.setattr(v4_fi, "_flashinfer_dsv4_workspace_by_device", {})
    allocated_sizes: list[int] = []

    def fake_zeros(size, *, dtype, device):
        allocated_sizes.append(int(size))
        return torch.empty(1, dtype=dtype, device=device)

    monkeypatch.setattr(v4_fi.torch, "zeros", fake_zeros)

    # Raising before first get updates size monotonically.
    v4_fi._require_flashinfer_dsv4_workspace_bytes(small_bytes)
    assert v4_fi._flashinfer_dsv4_workspace_bytes == default_bytes
    v4_fi._require_flashinfer_dsv4_workspace_bytes(c128_1m_64h)
    assert v4_fi._flashinfer_dsv4_workspace_bytes == c128_1m_64h
    v4_fi._require_flashinfer_dsv4_workspace_bytes(small_bytes)
    assert v4_fi._flashinfer_dsv4_workspace_bytes == c128_1m_64h

    # First get allocates using the raised size; subsequent calls reuse it.
    ws0 = v4_fi.get_flashinfer_dsv4_workspace(torch.device("cpu"))
    ws1 = v4_fi.get_flashinfer_dsv4_workspace(torch.device("cpu"))
    assert ws0 is ws1
    assert allocated_sizes == [c128_1m_64h]

    # Requests <= current size remain allowed after allocation; growth asserts.
    v4_fi._require_flashinfer_dsv4_workspace_bytes(c128_1m_64h)
    with pytest.raises(AssertionError):
        v4_fi._require_flashinfer_dsv4_workspace_bytes(c128_1m_128h)

    # Verify both DSv4 (C128 1M) and DSv4.1 (large index_topk) __init__ paths
    # request the exact split-K workspace bytes.
    monkeypatch.setattr(
        fi_utils, "has_flashinfer_sparse_mla_sm120_config", lambda *_: True
    )
    monkeypatch.setattr(
        v4_fi, "compute_fp8_einsum_recipe", lambda *_: ("recipe", False)
    )
    monkeypatch.setattr(
        v41_fi, "compute_fp8_einsum_recipe", lambda *_: ("recipe", False)
    )

    v4_recorded: list[int] = []
    monkeypatch.setattr(
        v4_fi, "_require_flashinfer_dsv4_workspace_bytes", v4_recorded.append
    )
    monkeypatch.setattr(
        v41_fi, "_require_flashinfer_dsv4_workspace_bytes", v4_recorded.append
    )

    def fake_v4_super_init(self, vllm_config, *args, **kwargs):
        self.window_size = 128
        self.padded_heads = 64
        self.compress_ratio = kwargs["compress_ratio"]
        self.kv_cache_torch_dtype = torch.bfloat16

    monkeypatch.setattr(v4_fi.DeepseekV4Attention, "__init__", fake_v4_super_init)
    v4_cfg = SimpleNamespace(
        attention_config=SimpleNamespace(use_non_causal=False),
        speculative_config=None,
        model_config=SimpleNamespace(
            max_model_len=1_048_576,
            hf_config=SimpleNamespace(index_topk=2048),
        ),
    )
    v4_fi.DeepseekV4FlashInferSM120Attention(v4_cfg, compress_ratio=128)
    v4_fi.DeepseekV4FlashInferSM120Attention(v4_cfg, compress_ratio=4)
    v4_fi.DeepseekV4FlashInferSM120Attention(v4_cfg, compress_ratio=1)
    assert v4_recorded == [
        v4_fi.sm120_splitk_workspace_bytes(64, 128, 8192),
        v4_fi.sm120_splitk_workspace_bytes(64, 128, 2048),
        v4_fi.sm120_splitk_workspace_bytes(64, 128, 0),
    ]

    v4_recorded.clear()

    def fake_v41_super_init(self, vllm_config, *args, **kwargs):
        self.window_size = 128
        self.padded_heads = 128
        self.compress_ratio = kwargs["compress_ratio"]
        self.kv_cache_torch_dtype = torch.bfloat16
        self.kv_footer_scales = False
        self.kv_mxfp8 = False
        self.kv_cache_dtype = "fp8_ds_mla"
        self.prefix = "layer.0.attn"
        self._o_proj_block_size = 64
        self.swa_cache_layer = SimpleNamespace(index_rows=False)

    monkeypatch.setattr(v41_fi.DeepseekV4Attention, "__init__", fake_v41_super_init)
    v41_cfg = SimpleNamespace(
        kernel_config=SimpleNamespace(flashinfer_sparse_mla_kernel="auto"),
        cache_config=SimpleNamespace(cache_dtype="fp8_ds_mla"),
        attention_config=SimpleNamespace(use_non_causal=False),
        speculative_config=None,
        model_config=SimpleNamespace(
            max_model_len=131_072,
            hf_config=SimpleNamespace(index_topk=4096),
        ),
    )
    v41_fi.DeepseekV4FlashInferSM120Attention(v41_cfg, compress_ratio=2)
    v41_fi.DeepseekV4FlashInferSM120Attention(v41_cfg, compress_ratio=0)
    assert v4_recorded == [
        v4_fi.sm120_splitk_workspace_bytes(128, 128, 4096),
        v4_fi.sm120_splitk_workspace_bytes(128, 128, 0),
    ]


def test_sm120_fp8_sparse_kernel_prefill_skips_decode_chunk_and_pads_heads(
    monkeypatch,
) -> None:
    """SM120 FP8 sparse MLA pads non-power-of-two heads (>64 tokens), skips
    0-token launches, and runs pure prefill (`is_decode=False`) in a single
    launch even when `VLLM_SPARSE_MLA_SM120_DECODE_CHUNK=180`."""
    import vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 as sm120_mod

    monkeypatch.setenv("VLLM_SPARSE_MLA_SM120_DECODE_CHUNK", "180")
    monkeypatch.setattr(
        sm120_mod,
        "_get_workspace_buffer",
        lambda device: torch.empty(16, dtype=torch.uint8, device=device),
    )

    calls: list[tuple[int, int]] = []

    def fake_trtllm_mla(**kwargs) -> None:
        query = kwargs["query"]
        calls.append((query.shape[0], query.shape[2]))
        kwargs["out"].fill_(1.0)

    monkeypatch.setattr(
        fi_utils,
        "flashinfer_trtllm_batch_decode_with_kv_cache_mla",
        fake_trtllm_mla,
    )

    impl = object.__new__(FlashInferMLASparseSM120Impl)
    impl.kv_cache_dtype = "fp8_ds_mla"
    impl.kv_lora_rank = 512
    impl.qk_nope_head_dim = 128
    impl.qk_rope_head_dim = 64
    impl.scale = 1.0
    impl.kv_scale_format = "ue8m0"
    impl.need_to_return_lse_for_decode = False

    kv_cache = torch.zeros((4, 64, 656), dtype=torch.uint8)
    topk = torch.zeros((400, 32), dtype=torch.int32)

    # 0-token guard skips kernel launch cleanly.
    out0, lse0 = impl._run_sparse_kernel(
        torch.empty((0, 12, 576), dtype=torch.bfloat16),
        kv_cache,
        topk[:0],
        return_lse=False,
        is_decode=False,
    )
    assert calls == []
    assert out0.shape == (0, 12, 512)
    assert lse0 is None

    # Pure prefill (`is_decode=False`): 1 launch, 12 heads padded to 16 and sliced back.
    q = torch.zeros((400, 12, 576), dtype=torch.bfloat16)
    out_p, _ = impl._run_sparse_kernel(
        q, kv_cache, topk, return_lse=False, is_decode=False
    )
    assert calls == [(400, 16)]
    assert out_p.shape == (400, 12, 512)

    # Decode (`is_decode=True`): continues honoring VLLM_SPARSE_MLA_SM120_DECODE_CHUNK.
    calls.clear()
    out_d, _ = impl._run_sparse_kernel(
        q, kv_cache, topk, return_lse=False, is_decode=True
    )
    assert calls == [(180, 16), (180, 16), (40, 16)]
    assert out_d.shape == (400, 12, 512)


def test_flashmla_sparse_quantized_supports_multiple_of_64_on_sm100(
    monkeypatch,
) -> None:
    """SM100 quantized FlashMLA accepts packed hybrid MultipleOf(64) blocks."""
    from vllm.v1.attention.backend import MultipleOf
    from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseBackend
    from vllm.v1.kv_cache_interface import MLAAttentionSpec, get_kv_quant_mode

    monkeypatch.setattr(
        current_platform, "is_device_capability_family", lambda n: n == 100
    )
    spec = MLAAttentionSpec(
        block_size=1152,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.uint8,
        cache_dtype_str="fp8_ds_mla",
        kv_quant_mode=get_kv_quant_mode("fp8_ds_mla"),
    )
    assert FlashMLASparseBackend.get_supported_kernel_block_sizes(spec) == [
        MultipleOf(64)
    ]
    customized = FlashMLASparseBackend.customize_spec(spec)
    assert customized.block_stride_alignment == MultipleOf(64)
