# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for unlocking amd_kernels KDA prefill (`akr_kda_prefill`)
on mixed spec-decode + prefill batches (0rz/vllm#366)."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from einops import rearrange

from vllm.config import (
    CacheConfig,
    CompilationConfig,
    DeviceConfig,
    ParallelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointMetadata
from vllm.models.kimi_k3.amd import akr_kda_prefill
from vllm.models.kimi_k3.amd.kda import KimiK3DeltaAttention
from vllm.models.kimi_k3.amd.kda_metadata import (
    KimiK3ROCmKDAMetadataBuilder,
    attach_contiguous_spec_slices,
)
from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.kv_cache_interface import MambaSpec


@pytest.fixture(autouse=True)
def _macos_cpu_torch_compat(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow importing ROCm modules on CPU-only macOS PyTorch builds."""
    if not hasattr(torch._C, "_cuda_getDeviceCount"):
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda *a, **kw: SimpleNamespace(gcnArchName=""),
        )


def _build_chunk_metadata_cpu(
    cu_seqlens: torch.Tensor, chunk_size: int = 64
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    lens = cu_seqlens.diff()
    counts = akr_kda_prefill.chunk_counts_of(lens, chunk=chunk_size)
    rows: list[list[int]] = []
    offsets = [0]
    for seq_idx, n_chunks in enumerate(counts):
        for chunk_idx in range(n_chunks):
            rows.append([seq_idx, chunk_idx])
        offsets.append(offsets[-1] + n_chunks)
    chunk_indices = (
        torch.tensor(rows, dtype=torch.int32)
        if rows
        else torch.empty((0, 2), dtype=torch.int32)
    )
    chunk_offsets = torch.tensor(offsets, dtype=torch.int64)
    return chunk_indices, chunk_offsets, counts


def _make_mixed_metadata(
    query_lens: list[int],
    spec_mask: list[bool],
    *,
    num_spec: int = 2,
    has_initial_state_flags: list[bool] | None = None,
    attach_slices: bool = True,
    checkpoint_offsets: list[int] | None = None,
    checkpoint_slots: list[int] | None = None,
) -> tuple[GDNAttentionMetadata, torch.Tensor]:
    """Build CPU GDNAttentionMetadata matching GDNAttentionMetadataBuilder +
    KimiK3ROCmKDAMetadataBuilder for mixed spec-decode + prefill batches."""
    q_lens = torch.tensor(query_lens, dtype=torch.int32)
    qsl_cpu = torch.zeros(len(query_lens) + 1, dtype=torch.int32)
    torch.cumsum(q_lens, dim=0, out=qsl_cpu[1:])
    total_query_tokens = int(qsl_cpu[-1].item())

    spec_mask_cpu = torch.tensor(spec_mask, dtype=torch.bool)
    num_spec_decodes = int(spec_mask_cpu.sum().item())
    assert num_spec_decodes > 0

    non_spec_mask_cpu = ~spec_mask_cpu
    non_spec_lens = q_lens[non_spec_mask_cpu]
    num_zero = int((non_spec_lens == 0).sum().item())
    # Mirrors GDNAttentionMetadataBuilder: length-1 non-spec decodes are folded
    # into num_prefills when spec decodes exist, so num_decodes == 0.
    num_prefills = int(non_spec_lens.numel()) - num_zero
    num_prefill_tokens = int(non_spec_lens.sum().item())
    num_spec_decode_tokens = total_query_tokens - num_prefill_tokens

    spec_lens = q_lens[spec_mask_cpu]
    uniform_spec_len: int | None = None
    if spec_lens.numel() > 0:
        first_len = int(spec_lens[0].item())
        if first_len > 0 and bool(torch.all(spec_lens == first_len)):
            uniform_spec_len = first_len

    spec_token_masks = torch.repeat_interleave(
        spec_mask_cpu, q_lens, output_size=total_query_tokens
    )
    index = torch.argsort(spec_token_masks, stable=True)
    non_spec_token_indx = index[:num_prefill_tokens]
    spec_token_indx = index[num_prefill_tokens:]

    num_reqs = len(query_lens)
    t_slots = num_spec + 1
    block_table = torch.zeros((num_reqs, t_slots), dtype=torch.int32)
    next_slot = 1
    for i, (is_spec, qlen) in enumerate(zip(spec_mask, query_lens)):
        if qlen == 0:
            continue
        if is_spec:
            block_table[i] = torch.arange(
                next_slot, next_slot + t_slots, dtype=torch.int32
            )
            next_slot += t_slots
        else:
            block_table[i, 0] = next_slot
            next_slot += 1

    spec_req_idx = spec_mask_cpu.nonzero(as_tuple=True)[0]
    non_spec_req_idx = non_spec_mask_cpu.nonzero(as_tuple=True)[0]
    spec_state_indices = block_table.index_select(0, spec_req_idx)
    non_spec_state_indices = block_table[:, 0].index_select(0, non_spec_req_idx)

    spec_qsl = torch.zeros(num_spec_decodes + 1, dtype=torch.int32)
    torch.cumsum(q_lens.index_select(0, spec_req_idx), dim=0, out=spec_qsl[1:])

    non_spec_qsl = torch.zeros(non_spec_req_idx.numel() + 1, dtype=torch.int32)
    torch.cumsum(q_lens.index_select(0, non_spec_req_idx), dim=0, out=non_spec_qsl[1:])

    num_accepted = torch.ones(num_spec_decodes, dtype=torch.int32)
    for i in range(num_spec_decodes):
        num_accepted[i] = min(i + 1, max(1, int(spec_lens[i].item())))

    if has_initial_state_flags is not None:
        assert len(has_initial_state_flags) == non_spec_req_idx.numel()
        has_initial_state = torch.tensor(has_initial_state_flags, dtype=torch.bool)
    else:
        has_initial_state = torch.tensor(
            [bool(i % 2) for i in range(non_spec_req_idx.numel())], dtype=torch.bool
        )

    chunk_indices, chunk_offsets, _ = _build_chunk_metadata_cpu(non_spec_qsl)

    checkpoint: MambaPrefillCheckpointMetadata | None = None
    if checkpoint_offsets is not None:
        slots = (
            checkpoint_slots
            if checkpoint_slots is not None
            else [
                next_slot + i if off > 0 else 0
                for i, off in enumerate(checkpoint_offsets)
            ]
        )
        checkpoint = MambaPrefillCheckpointMetadata(
            checkpoint_offsets=torch.tensor(checkpoint_offsets, dtype=torch.int32),
            state_indices=torch.tensor(slots, dtype=torch.int32),
            offsets=list(checkpoint_offsets),
            query_lens=non_spec_lens.tolist(),
        )

    m = GDNAttentionMetadata(
        num_prefills=num_prefills,
        num_prefill_tokens=num_prefill_tokens,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=num_spec_decodes,
        num_spec_decode_tokens=num_spec_decode_tokens,
        num_actual_tokens=total_query_tokens,
        checkpoint=checkpoint,
        has_initial_state=has_initial_state,
        spec_query_start_loc=spec_qsl,
        non_spec_query_start_loc=non_spec_qsl,
        spec_state_indices_tensor=spec_state_indices,
        non_spec_state_indices_tensor=non_spec_state_indices,
        spec_sequence_masks=spec_mask_cpu,
        spec_sequence_masks_cpu=spec_mask_cpu,
        spec_token_indx=spec_token_indx,
        non_spec_token_indx=non_spec_token_indx,
        num_accepted_tokens=num_accepted,
        uniform_spec_sequence_length=uniform_spec_len,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        prefill_query_start_loc=non_spec_qsl,
        prefill_query_start_loc_cpu=non_spec_qsl,
        prefill_state_indices=non_spec_state_indices,
        prefill_has_initial_state=has_initial_state,
    )
    akr_kda_prefill.attach_chunk_counts(m, qsl_cpu)
    if attach_slices:
        attach_contiguous_spec_slices(m, qsl_cpu, adaptive_verification=False)
    return m, qsl_cpu


def _make_non_spec_metadata(
    query_lens: list[int],
    *,
    num_decodes: int = 0,
    has_initial_state_flags: list[bool] | None = None,
) -> tuple[GDNAttentionMetadata, torch.Tensor]:
    """Build CPU GDNAttentionMetadata for non-spec pure-prefill or decode-first
    mixed batches."""
    q_lens = torch.tensor(query_lens, dtype=torch.int32)
    qsl_cpu = torch.zeros(len(query_lens) + 1, dtype=torch.int32)
    torch.cumsum(q_lens, dim=0, out=qsl_cpu[1:])
    total_tokens = int(qsl_cpu[-1].item())
    num_decode_tokens = int(q_lens[:num_decodes].sum().item())
    prefill_lens = q_lens[num_decodes:]
    num_prefills = int((prefill_lens > 0).sum().item())
    num_prefill_tokens = int(prefill_lens.sum().item())

    state_indices = torch.arange(1, len(query_lens) + 1, dtype=torch.int32)
    if has_initial_state_flags is not None:
        has_init = torch.tensor(has_initial_state_flags, dtype=torch.bool)
    else:
        has_init = torch.tensor(
            [i < num_decodes or bool(i % 2) for i in range(len(query_lens))],
            dtype=torch.bool,
        )

    if num_decodes > 0:
        prefill_qsl = qsl_cpu[num_decodes:] - num_decode_tokens
        prefill_sidx = state_indices[num_decodes:]
        prefill_has = has_init[num_decodes:]
    else:
        prefill_qsl = qsl_cpu
        prefill_sidx = state_indices
        prefill_has = has_init

    chunk_indices, chunk_offsets, _ = _build_chunk_metadata_cpu(prefill_qsl)
    m = GDNAttentionMetadata(
        num_prefills=num_prefills,
        num_prefill_tokens=num_prefill_tokens,
        num_decodes=num_decodes,
        num_decode_tokens=num_decode_tokens,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=total_tokens,
        has_initial_state=has_init,
        non_spec_query_start_loc=qsl_cpu,
        non_spec_state_indices_tensor=state_indices,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        prefill_query_start_loc=prefill_qsl,
        prefill_query_start_loc_cpu=prefill_qsl,
        prefill_state_indices=prefill_sidx,
        prefill_has_initial_state=prefill_has,
    )
    akr_kda_prefill.attach_chunk_counts(m, qsl_cpu)
    return m, qsl_cpu


# ---------------------------------------------------------------------------
# 1. Sub-switch, preconditions, and fallback guards
# ---------------------------------------------------------------------------


def test_mixed_prefill_env_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_ROCM_KDA_MIXED_PREFILL_AKR", raising=False)
    assert akr_kda_prefill.mixed_prefill_enabled() is True
    for val in ("1", "true", "TRUE", "on", "yes"):
        monkeypatch.setenv("VLLM_ROCM_KDA_MIXED_PREFILL_AKR", val)
        assert akr_kda_prefill.mixed_prefill_enabled() is True
    for val in ("0", "false", "FALSE", "off", "no", "none"):
        monkeypatch.setenv("VLLM_ROCM_KDA_MIXED_PREFILL_AKR", val)
        assert akr_kda_prefill.mixed_prefill_enabled() is False


def test_unsupported_and_is_supported_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("vllm.models.kimi_k3.amd.akr_config.on", lambda route: True)
    monkeypatch.delenv("VLLM_KIMI_AKR_KDA_PREFILL", raising=False)
    monkeypatch.delenv("VLLM_ROCM_KDA_MIXED_PREFILL_AKR", raising=False)

    # Small mixed spec + prefill batch is NOT gated by MIXED_MIN_PREFILL_TOKENS.
    m_mixed, _ = _make_mixed_metadata([3, 3, 12], [True, True, False])
    assert m_mixed.num_prefill_tokens < akr_kda_prefill.MIXED_MIN_PREFILL_TOKENS
    assert akr_kda_prefill._unsupported(m_mixed) is None
    assert akr_kda_prefill.is_supported(m_mixed) is True

    # VLLM_ROCM_KDA_MIXED_PREFILL_AKR=0 turns off mixed spec+prefill only.
    monkeypatch.setenv("VLLM_ROCM_KDA_MIXED_PREFILL_AKR", "0")
    assert akr_kda_prefill._unsupported(m_mixed) == "mixed spec off"
    assert akr_kda_prefill.is_supported(m_mixed) is False

    m_pure, _ = _make_non_spec_metadata([16, 32], num_decodes=0)
    assert akr_kda_prefill._unsupported(m_pure) is None
    monkeypatch.delenv("VLLM_ROCM_KDA_MIXED_PREFILL_AKR", raising=False)

    # Master VLLM_KIMI_AKR_KDA_PREFILL=0 turns off both pure and mixed.
    monkeypatch.setenv("VLLM_KIMI_AKR_KDA_PREFILL", "0")
    assert akr_kda_prefill._unsupported(m_mixed) == "off"
    assert akr_kda_prefill._unsupported(m_pure) == "off"
    monkeypatch.delenv("VLLM_KIMI_AKR_KDA_PREFILL", raising=False)

    # Non-spec decode+prefill batch still obeys MIXED_MIN_PREFILL_TOKENS.
    m_short_dec, _ = _make_non_spec_metadata([1, 1, 64], num_decodes=2)
    assert akr_kda_prefill._unsupported(m_short_dec) == "short mixed"

    # Contradictory metadata (spec_sequence_masks + num_decodes > 0) is rejected.
    m_bad_dec, _ = _make_mixed_metadata([3, 5], [True, False])
    m_bad_dec.num_decodes = 1
    assert akr_kda_prefill._unsupported(m_bad_dec) == "mixed spec with decodes"

    # Missing chunk_offsets / chunk_indices / akr_chunk_counts / empty chunks.
    m_no_off, _ = _make_mixed_metadata([3, 5], [True, False])
    m_no_off.chunk_offsets = None
    assert akr_kda_prefill._unsupported(m_no_off) == "no chunk counts"

    m_zero_chunks, _ = _make_mixed_metadata([3, 5], [True, False])
    m_zero_chunks.akr_chunk_counts = [0]  # type: ignore[attr-defined]
    assert akr_kda_prefill._unsupported(m_zero_chunks) == "no chunks"


def test_try_prefill_guards_before_touching_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every layout/metadata/checkpoint guard returns False before invoking
    kda_prefill or modifying output/state tensors."""
    launched = 0

    def _fake_prefill(*args: Any, **kwargs: Any) -> None:
        nonlocal launched
        launched += 1

    fake_kda_common = SimpleNamespace(
        kda_prefill=_fake_prefill,
        kda_prefill_unsupported_reason=lambda *a, **kw: None,
        kda_prefill_chunk_table=lambda *a, **kw: torch.zeros((1, 4), dtype=torch.int32),
    )
    monkeypatch.setattr("vllm.models.kimi_k3.amd.akr_config.on", lambda route: True)
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.akr_config.call_unsupported",
        lambda route, reason: bool(reason),
    )
    monkeypatch.setitem(
        sys.modules,
        "amd_kernels.attention.kda_common",
        fake_kda_common,
    )

    h, d, conv_size = 2, 4, 4
    proj_size = h * d
    layer = SimpleNamespace(
        local_num_heads=h,
        head_dim=d,
        local_projection_size=proj_size,
        conv_size=conv_size,
        conv1d=SimpleNamespace(
            weight=torch.zeros(3 * proj_size, 1, conv_size), bias=None
        ),
        A_log=torch.zeros(h),
        dt_bias=torch.zeros(proj_size),
        o_norm=SimpleNamespace(weight=torch.ones(d), eps=1e-6),
        gate_lower_bound=-5.0,
        _checkpoint_exporter=SimpleNamespace(export=lambda *a, **kw: None),
    )

    m, _ = _make_mixed_metadata([3, 5], [True, False])
    mixed_qkv_ns = torch.randn(5, 3 * proj_size)
    g1_ns = torch.randn(1, 5, h, d)
    beta_ns = torch.randn(1, 5, h)
    g2_ns = torch.randn(5, h, d)
    conv_state = torch.zeros(16, 3 * proj_size, conv_size - 1)
    rec_state = torch.zeros(16, h, d, d)
    out_ns = torch.full((1, 5, h, d), -7.0)

    # 1. gate_lower_bound is None -> reject.
    layer.gate_lower_bound = None
    assert (
        akr_kda_prefill.try_prefill(
            layer, m, mixed_qkv_ns, g1_ns, beta_ns, g2_ns, conv_state, rec_state, out_ns
        )
        is False
    )
    layer.gate_lower_bound = -5.0

    # 2. Wrong num_actual_tokens passed (full batch instead of non-spec) -> reject.
    assert (
        akr_kda_prefill.try_prefill(
            layer,
            m,
            mixed_qkv_ns,
            g1_ns,
            beta_ns,
            g2_ns,
            conv_state,
            rec_state,
            out_ns,
            num_actual_tokens=8,
        )
        is False
    )

    # 3. Non-contiguous output destination slice -> reject (gated_norm needs dense).
    non_contig_out = torch.full((1, 10, h, d), -7.0)[:, ::2]
    assert not non_contig_out[0].is_contiguous()
    assert (
        akr_kda_prefill.try_prefill(
            layer,
            m,
            mixed_qkv_ns,
            g1_ns,
            beta_ns,
            g2_ns,
            conv_state,
            rec_state,
            non_contig_out,
        )
        is False
    )

    # 4. Misaligned checkpoint offset (32 % 64 != 0) -> reject.
    m_ckpt_bad, _ = _make_mixed_metadata(
        [3, 5], [True, False], checkpoint_offsets=[32], checkpoint_slots=[10]
    )
    assert (
        akr_kda_prefill.try_prefill(
            layer,
            m_ckpt_bad,
            mixed_qkv_ns,
            g1_ns,
            beta_ns,
            g2_ns,
            conv_state,
            rec_state,
            out_ns,
        )
        is False
    )

    # 5. Short checkpoint metadata (< n_seqs) -> reject.
    m_ckpt_short, _ = _make_mixed_metadata([3, 5, 4], [True, False, False])
    m_ckpt_short.checkpoint = MambaPrefillCheckpointMetadata(
        checkpoint_offsets=torch.tensor([64], dtype=torch.int32),
        state_indices=torch.tensor([10], dtype=torch.int32),
        offsets=[64],
        query_lens=[5],
    )
    assert (
        akr_kda_prefill.try_prefill(
            layer,
            m_ckpt_short,
            torch.randn(9, 3 * proj_size),
            torch.randn(1, 9, h, d),
            torch.randn(1, 9, h),
            torch.randn(9, h, d),
            conv_state,
            rec_state,
            torch.full((1, 9, h, d), -7.0),
        )
        is False
    )

    # 6. amd_kernels kda_prefill_unsupported_reason rejects call -> False, untouched.
    fake_kda_common.kda_prefill_unsupported_reason = lambda *a, **kw: "bad shape"
    assert (
        akr_kda_prefill.try_prefill(
            layer, m, mixed_qkv_ns, g1_ns, beta_ns, g2_ns, conv_state, rec_state, out_ns
        )
        is False
    )

    assert launched == 0
    assert torch.all(out_ns == -7.0)


# ---------------------------------------------------------------------------
# 2. Real KimiK3ROCmKDAMetadataBuilder integration for mixed batches
# ---------------------------------------------------------------------------


def test_metadata_builder_mixed_spec_prefill_and_non_spec_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """KimiK3ROCmKDAMetadataBuilder produces valid chunk counts and prefill
    metadata for contiguous mixed spec+prefill, mixed spec+1-token-decode+prefill,
    and interleaved mixed batches."""
    block_size = 16
    device = torch.device("cpu")
    monkeypatch.setattr(
        "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn._resolve_gdn_prefill_backend",
        lambda cfg: (None, "triton"),
    )
    monkeypatch.setattr("vllm.utils.torch_utils.PIN_MEMORY", False)
    monkeypatch.setattr("vllm.v1.attention.backends.utils.PIN_MEMORY", False)
    monkeypatch.setattr("vllm.models.kimi_k3.amd.kda_metadata.PIN_MEMORY", False)
    monkeypatch.setattr("vllm.models.kimi_k3.amd.akr_config.on", lambda route: True)
    monkeypatch.delenv("VLLM_KIMI_AKR_KDA_PREFILL", raising=False)
    monkeypatch.delenv("VLLM_ROCM_KDA_MIXED_PREFILL_AKR", raising=False)

    def _build(query_lens: list[int], draft_tokens: list[int]) -> GDNAttentionMetadata:
        cfg = VllmConfig(
            device_config=DeviceConfig(device="cpu"),
            cache_config=CacheConfig(
                block_size=block_size, enable_prefix_caching=False
            ),
            parallel_config=ParallelConfig(),
            scheduler_config=SchedulerConfig(
                max_num_seqs=32,
                max_num_batched_tokens=512,
                max_model_len=512,
                is_encoder_decoder=False,
            ),
            compilation_config=CompilationConfig(
                cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE
            ),
        )
        cfg.speculative_config = SpeculativeConfig(
            method="ngram",
            num_speculative_tokens=4,
            enable_adaptive_verification=False,
        )
        spec = MambaSpec(
            block_size=block_size, shapes=((16, 64),), dtypes=(torch.float16,)
        )
        builder = KimiK3ROCmKDAMetadataBuilder(
            kv_cache_spec=spec, layer_names=["layer.0"], vllm_config=cfg, device=device
        )
        from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata

        batch = BatchSpec(
            seq_lens=[max(64, q + 16) for q in query_lens], query_lens=query_lens
        )
        common = create_common_attn_metadata(
            batch, block_size, device, arange_block_indices=True
        )
        accepted = torch.ones(len(query_lens), dtype=torch.int32, device=device)
        drafts_cpu = torch.tensor(draft_tokens, dtype=torch.int32)
        builder._build_chunk_metadata = (  # type: ignore[method-assign]
            lambda qsl, qsl_c, dev: _build_chunk_metadata_cpu(qsl_c)[:2]
        )
        return builder.build(0, common, accepted, drafts_cpu)

    # (a) Contiguous spec + multi-token prefills
    m_contig = _build([5, 5, 130, 64], [4, 4, -1, -1])
    assert m_contig.num_decodes == 0
    assert m_contig.num_prefills == 2
    assert m_contig.num_prefill_tokens == 194
    assert m_contig.akr_chunk_counts == [3, 1]  # type: ignore[attr-defined]
    assert m_contig.spec_token_start == 0  # type: ignore[attr-defined]
    assert m_contig.non_spec_token_start == 10  # type: ignore[attr-defined]
    assert akr_kda_prefill.is_supported(m_contig) is True

    # (b) Contiguous spec + 1-token non-spec decode + prefill
    m_with_dec = _build([5, 5, 1, 130], [4, 4, -1, -1])
    assert m_with_dec.num_decodes == 0
    assert m_with_dec.num_decode_tokens == 0
    assert m_with_dec.num_prefills == 2
    assert m_with_dec.num_prefill_tokens == 131
    assert m_with_dec.akr_chunk_counts == [1, 3]  # type: ignore[attr-defined]
    assert m_with_dec.prefill_query_start_loc is not None
    assert m_with_dec.prefill_query_start_loc.tolist() == [0, 1, 131]
    assert akr_kda_prefill.is_supported(m_with_dec) is True

    # (c) Interleaved [spec, prefill, spec]
    m_inter = _build([5, 128, 5], [4, -1, 4])
    assert m_inter.spec_token_start is None  # type: ignore[attr-defined]
    assert m_inter.non_spec_token_start is None  # type: ignore[attr-defined]
    assert m_inter.akr_chunk_counts == [2]  # type: ignore[attr-defined]
    assert akr_kda_prefill.is_supported(m_inter) is True


# ---------------------------------------------------------------------------
# 3. End-to-end KimiK3DeltaAttention._forward parity, scatter & checkpoint tests
# ---------------------------------------------------------------------------


def _ref_spec_conv_and_recurrence(
    mixed_qkv_spec: torch.Tensor,
    g1_spec: torch.Tensor,
    beta_spec: torch.Tensor,
    conv_state: torch.Tensor,
    recurrent_state: torch.Tensor,
    conv_weights: torch.Tensor,
    spec_cu: torch.Tensor,
    spec_state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    head_dim: int,
    local_projection_size: int,
) -> torch.Tensor:
    n_spec = mixed_qkv_spec.shape[0]
    n_heads = local_projection_size // head_dim
    out = torch.empty((1, n_spec, n_heads, head_dim), dtype=mixed_qkv_spec.dtype)
    qsl = spec_cu.tolist()
    for seq_idx in range(len(qsl) - 1):
        start, end = qsl[seq_idx], qsl[seq_idx + 1]
        base_slot = int(spec_state_indices[seq_idx, 0].item())
        acc = int(num_accepted_tokens[seq_idx].item())
        c_state = conv_state[base_slot, :, :3].clone()
        r_state = recurrent_state[
            int(spec_state_indices[seq_idx, acc - 1].item())
        ].clone()
        for local_t, tok in enumerate(range(start, end)):
            x_tok = mixed_qkv_spec[tok]
            conv_y = (
                x_tok * conv_weights[:, -1]
                + (c_state * conv_weights[:, :-1]).sum(dim=-1)
            ).to(mixed_qkv_spec.dtype)
            c_state = torch.cat([c_state[:, 1:], x_tok.unsqueeze(-1)], dim=-1)
            q_t, k_t, v_t = (
                t.view(n_heads, head_dim)
                for t in conv_y.split(local_projection_size, dim=-1)
            )
            g_t = g1_spec[0, tok]
            b_t = beta_spec[0, tok].unsqueeze(-1)
            r_state = r_state * 0.9 + torch.einsum(
                "hd,he->hde", k_t, v_t
            ) * b_t.unsqueeze(-1)
            out[0, tok] = torch.einsum("hd,hde->he", q_t + 0.1 * g_t, r_state).to(
                mixed_qkv_spec.dtype
            )
            dst_slot = int(spec_state_indices[seq_idx, local_t].item())
            recurrent_state[dst_slot].copy_(r_state)
        conv_state[base_slot, :, :3].copy_(c_state)
    return out


def _ref_prefill_conv_and_chunk(
    mixed_qkv_ns: torch.Tensor,
    g1_ns: torch.Tensor,
    beta_ns: torch.Tensor,
    conv_state: torch.Tensor,
    recurrent_state: torch.Tensor,
    conv_weights: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    head_dim: int,
    local_projection_size: int,
    out: torch.Tensor | None = None,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
    checkpoint_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    n_tok = mixed_qkv_ns.shape[0]
    n_heads = local_projection_size // head_dim
    dest = (
        out
        if out is not None
        else torch.empty((1, n_tok, n_heads, head_dim), dtype=mixed_qkv_ns.dtype)
    )
    qsl = cu_seqlens.tolist()
    for seq_idx in range(len(qsl) - 1):
        start, end = qsl[seq_idx], qsl[seq_idx + 1]
        if start == end:
            continue
        slot = int(state_indices[seq_idx].item())
        use_init = bool(has_initial_state[seq_idx].item())
        c_state = (
            conv_state[slot, :, :3].clone()
            if use_init
            else torch.zeros_like(conv_state[slot, :, :3])
        )
        r_state = (
            recurrent_state[slot].clone()
            if use_init
            else torch.zeros_like(recurrent_state[slot])
        )
        ck_off = (
            int(checkpoint_offsets[seq_idx].item())
            if checkpoint_offsets is not None
            else 0
        )
        ck_row = (
            int(checkpoint_rows[seq_idx].item())
            if checkpoint_rows is not None
            else seq_idx
        )
        for local_pos, tok in enumerate(range(start, end), start=1):
            x_tok = mixed_qkv_ns[tok]
            conv_y = (
                x_tok * conv_weights[:, -1]
                + (c_state * conv_weights[:, :-1]).sum(dim=-1)
            ).to(mixed_qkv_ns.dtype)
            c_state = torch.cat([c_state[:, 1:], x_tok.unsqueeze(-1)], dim=-1)
            q_t, k_t, v_t = (
                t.view(n_heads, head_dim)
                for t in conv_y.split(local_projection_size, dim=-1)
            )
            g_t = g1_ns[0, tok]
            b_t = beta_ns[0, tok].unsqueeze(-1)
            r_state = r_state * 0.8 + torch.einsum(
                "hd,he->hde", k_t, v_t
            ) * b_t.unsqueeze(-1)
            dest[0, tok] = torch.einsum("hd,hde->he", q_t + 0.1 * g_t, r_state).to(
                mixed_qkv_ns.dtype
            )
            if (
                checkpoint_state is not None
                and ck_off > 0
                and ck_row >= 0
                and local_pos == ck_off
            ):
                checkpoint_state[ck_row].copy_(r_state)
        conv_state[slot, :, :3].copy_(c_state)
        recurrent_state[slot].copy_(r_state)
    return dest


def _run_kda_forward_case(
    monkeypatch: pytest.MonkeyPatch,
    *,
    query_lens: list[int],
    spec_mask: list[bool] | None,
    pad_tokens: int,
    mixed_spec_fused_env: bool,
    akr_prefill_env: bool,
    mixed_prefill_akr_env: bool,
    akr_prefill_accepts: bool = True,
    akr_decode: bool = True,
    akr_decode_accepts: bool = True,
    use_aiter_decode: bool = True,
    conv_dim_first: bool = True,
    has_initial_state_flags: list[bool] | None = None,
    checkpoint_offsets: list[int] | None = None,
    checkpoint_slots: list[int] | None = None,
    num_non_spec_decodes: int = 0,
    num_layers: int = 1,
    seed: int = 366,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    torch.manual_seed(seed)
    h, d, conv_size, num_spec = 2, 4, 4, 2
    proj_size = h * d
    in_proj_pad = -(4 * proj_size + d + h) % 16
    row_width = 4 * proj_size + d + h + in_proj_pad
    assert row_width % 16 == 0

    if spec_mask is not None:
        m, _ = _make_mixed_metadata(
            query_lens,
            spec_mask,
            num_spec=num_spec,
            has_initial_state_flags=has_initial_state_flags,
            checkpoint_offsets=checkpoint_offsets,
            checkpoint_slots=checkpoint_slots,
        )
    else:
        m, _ = _make_non_spec_metadata(
            query_lens,
            num_decodes=num_non_spec_decodes,
            has_initial_state_flags=has_initial_state_flags,
        )

    num_actual = m.num_actual_tokens
    num_tokens = num_actual + pad_tokens

    proj = torch.randn(num_tokens, row_width, dtype=torch.float32) * 0.25
    split_sizes = [3 * proj_size, proj_size, d, h]
    if in_proj_pad:
        split_sizes.append(in_proj_pad)
    mixed_qkv, g_proj_states, f_a, beta_raw = proj.split(split_sizes, dim=-1)[:4]
    beta = beta_raw.unsqueeze(0)
    g2 = rearrange(g_proj_states, "... (h d) -> ... h d", d=d)

    w_fb = torch.randn(proj_size, d, dtype=torch.float32) * 0.25
    conv_w = torch.randn(3 * proj_size, 1, conv_size, dtype=torch.float32) * 0.2
    decode_conv_w = conv_w.view(3, proj_size, conv_size).transpose(1, 2).contiguous()
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        o_norm = FusedRMSNormGated(d, activation="sigmoid", dtype=torch.float32)
    with torch.no_grad():
        o_norm.weight.copy_(torch.linspace(0.8, 1.2, d))

    num_slots = 48
    conv_state_len = conv_size - 1 + num_spec
    conv_state_ds = torch.randn(num_slots, 3 * proj_size, conv_state_len) * 0.1
    conv_cache = (
        conv_state_ds.clone()
        if conv_dim_first
        else conv_state_ds.transpose(-1, -2).contiguous()
    )
    recurrent_state = torch.randn(num_slots, h, d, d, dtype=torch.float32) * 0.1

    trace: dict[str, Any] = {
        "akr_decode_calls": [],
        "aiter_spec_calls": [],
        "unfused_spec_calls": 0,
        "akr_prefill_calls": [],
        "akr_table_builds": 0,
        "stock_prefill_calls": 0,
        "checkpoint_exports": [],
        "fb_proj_shapes": [],
        "o_norm_shapes": [],
    }

    orig_o_norm_fwd = o_norm.forward_native

    def _recording_o_norm(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        trace["o_norm_shapes"].append((tuple(x.shape), tuple(g.shape)))
        return orig_o_norm_fwd(x, g)

    monkeypatch.setenv(
        "VLLM_ROCM_KDA_MIXED_SPEC_FUSED",
        "1" if mixed_spec_fused_env else "0",
    )
    monkeypatch.setenv("VLLM_KIMI_AKR_KDA_PREFILL", "1" if akr_prefill_env else "0")
    monkeypatch.setenv(
        "VLLM_ROCM_KDA_MIXED_PREFILL_AKR",
        "1" if mixed_prefill_akr_env else "0",
    )
    monkeypatch.setattr("vllm.models.kimi_k3.amd.akr_config.on", lambda route: True)
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.akr_config.call_unsupported",
        lambda route, reason: bool(reason),
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.kda.is_conv_state_dim_first",
        lambda: conv_dim_first,
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.kda.get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"kda.0": m}),
    )

    # Mock amd_kernels.attention.kda_common with exact numeric reference.
    def _fake_kda_prefill_chunk_table(
        cu_seqlens: torch.Tensor,
        chunk_indices: torch.Tensor,
        state_indices: torch.Tensor,
        has_initial_state: torch.Tensor,
        *,
        state_cache: torch.Tensor,
    ) -> torch.Tensor:
        trace["akr_table_builds"] += 1
        return torch.zeros((chunk_indices.shape[0], 4), dtype=torch.int32)

    def _fake_kda_prefill_unsupported_reason(*args: Any, **kwargs: Any) -> str | None:
        if not akr_prefill_accepts:
            return "mock rejected"
        mixed, raw_g, beta_logit, gate = args[:4]
        out = args[16]
        assert mixed.dim() == 2 and mixed.stride(1) == 1 and mixed.stride(0) % 8 == 0
        assert raw_g.shape == (mixed.shape[0], h, d) and raw_g.stride(1) == d
        assert beta_logit.shape == (mixed.shape[0], h) and beta_logit.stride(1) == 1
        assert (
            gate.shape == (mixed.shape[0], h, d)
            and gate.stride(1) == d
            and gate.stride(2) == 1
        )
        assert out.shape == (mixed.shape[0], h, d) and out.is_contiguous()
        return None

    def _fake_kda_prefill(*args: Any, **kwargs: Any) -> torch.Tensor:
        (
            mixed,
            raw_g,
            beta_logit,
            gate,
            _a_log,
            _dt_bias,
            _conv_w,
            cs,
            sc,
            sidx,
            has_init,
            cu,
            _ci,
            _co,
            _nw,
            _neps,
            out,
            _lb,
        ) = args
        trace["akr_prefill_calls"].append(
            {
                "mixed_shape": tuple(mixed.shape),
                "mixed_stride": mixed.stride(),
                "gate_shape": tuple(gate.shape),
                "gate_stride": gate.stride(),
                "out_shape": tuple(out.shape),
                "out_ptr": out.data_ptr(),
                "cu": cu.tolist(),
                "sidx": sidx.tolist(),
                "has_init": has_init.tolist(),
                "chunk_counts": kwargs.get("chunk_counts"),
                "has_checkpoint": kwargs.get("checkpoint_state") is not None,
            }
        )
        raw_out = _ref_prefill_conv_and_chunk(
            mixed,
            raw_g.unsqueeze(0),
            beta_logit.unsqueeze(0),
            cs,
            sc,
            conv_w.squeeze(1),
            cu,
            sidx,
            has_init,
            d,
            proj_size,
            checkpoint_state=kwargs.get("checkpoint_state"),
            checkpoint_offsets=kwargs.get("checkpoint_offsets"),
            checkpoint_rows=kwargs.get("checkpoint_rows"),
        )
        out.copy_(orig_o_norm_fwd(raw_out, gate)[0])
        return out

    fake_kda_common = SimpleNamespace(
        kda_prefill=_fake_kda_prefill,
        kda_prefill_unsupported_reason=_fake_kda_prefill_unsupported_reason,
        kda_prefill_chunk_table=_fake_kda_prefill_chunk_table,
    )
    monkeypatch.setitem(
        sys.modules,
        "amd_kernels.attention.kda_common",
        fake_kda_common,
    )

    def _fake_akr_run(
        layer_arg: Any,
        proj_arg: torch.Tensor,
        conv_arg: torch.Tensor,
        rec_arg: torch.Tensor,
        meta_arg: GDNAttentionMetadata,
        acc_arg: torch.Tensor | None,
        out_arg: torch.Tensor,
        spec_slice: slice | None = None,
    ) -> bool:
        trace["akr_decode_calls"].append({"spec_slice": spec_slice})
        if not akr_decode_accepts:
            return False
        assert spec_slice is not None
        assert acc_arg is not None
        assert meta_arg.spec_query_start_loc is not None
        assert meta_arg.spec_state_indices_tensor is not None
        p_slice = proj_arg[spec_slice]
        qkv_s, g_s, fa_s, b_s = p_slice.split(split_sizes, dim=-1)[:4]
        g1_s = rearrange(fa_s @ w_fb.T, "n (h d) -> 1 n h d", d=d)
        g2_s = rearrange(g_s, "... (h d) -> ... h d", d=d)
        raw_out = _ref_spec_conv_and_recurrence(
            qkv_s,
            g1_s,
            b_s.unsqueeze(0),
            conv_arg,
            rec_arg,
            conv_w.squeeze(1),
            meta_arg.spec_query_start_loc[: meta_arg.num_spec_decodes + 1],
            meta_arg.spec_state_indices_tensor[: meta_arg.num_spec_decodes],
            acc_arg[: meta_arg.num_spec_decodes],
            d,
            proj_size,
        )
        out_arg[:, spec_slice].copy_(orig_o_norm_fwd(raw_out, g2_s))
        return True

    monkeypatch.setattr("vllm.models.kimi_k3.amd.kda.akr_kda.run", _fake_akr_run)

    def _fake_aiter_spec(
        *,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor,
        cu_seqlens: torch.Tensor,
        ssm_state_indices: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        conv_state: torch.Tensor,
        out_gate: torch.Tensor,
        out: torch.Tensor,
        **kwargs: Any,
    ) -> None:
        trace["aiter_spec_calls"].append({"n_spec": q.shape[1]})
        qkv_flat = torch.cat(
            [rearrange(t, "1 n h d -> n (h d)") for t in (q, k, v)], dim=-1
        )
        raw_out = _ref_spec_conv_and_recurrence(
            qkv_flat,
            g,
            beta,
            conv_state,
            initial_state,
            conv_w.squeeze(1),
            cu_seqlens,
            ssm_state_indices,
            num_accepted_tokens,
            d,
            proj_size,
        )
        out.copy_(orig_o_norm_fwd(raw_out, out_gate.squeeze(0)))

    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.kda.rocm_aiter_ops.kda_fused_recurrent_spec_decode",
        _fake_aiter_spec,
    )

    def _fake_conv_update(
        x: torch.Tensor,
        conv_state_arg: torch.Tensor,
        weight_arg: torch.Tensor,
        bias_arg: Any,
        *,
        out: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        out.copy_(x)
        return out

    def _fake_unfused_spec(
        *,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        raw_g: torch.Tensor,
        raw_beta: torch.Tensor,
        initial_state: torch.Tensor,
        cu_seqlens: torch.Tensor,
        ssm_state_indices: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        out: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        trace["unfused_spec_calls"] += 1
        qkv_flat = torch.cat(
            [rearrange(t, "1 n h d -> n (h d)") for t in (q, k, v)], dim=-1
        )
        conv_cur = conv_cache if conv_dim_first else conv_cache.transpose(-1, -2)
        res = _ref_spec_conv_and_recurrence(
            qkv_flat,
            raw_g,
            raw_beta,
            conv_cur,
            initial_state,
            conv_w.squeeze(1),
            cu_seqlens,
            ssm_state_indices[: cu_seqlens.numel() - 1],
            num_accepted_tokens[: cu_seqlens.numel() - 1],
            d,
            proj_size,
        )
        if out is not None:
            out.copy_(res)
            return out, initial_state
        return res, initial_state

    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.kda.causal_conv1d_update", _fake_conv_update
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.kda.fused_recurrent_kda", _fake_unfused_spec
    )

    def _fake_fused_qkv_conv(
        x_t: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = x_t.transpose(0, 1)
        q_c, k_c, v_c = x.split(proj_size, dim=-1)
        return q_c.contiguous(), k_c.contiguous(), v_c.contiguous()

    def _fake_chunk_prefill(
        *,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        raw_g: torch.Tensor,
        raw_beta: torch.Tensor,
        state_cache: torch.Tensor,
        state_indices: torch.Tensor,
        has_initial_state: torch.Tensor,
        cu_seqlens: torch.Tensor,
        out: torch.Tensor | None = None,
        checkpoint_state: torch.Tensor | None = None,
        checkpoint_offsets: torch.Tensor | None = None,
        checkpoint_state_indices: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, None]:
        trace["stock_prefill_calls"] += 1
        qkv_flat = torch.cat(
            [rearrange(t, "1 n h d -> n (h d)") for t in (q, k, v)], dim=-1
        )
        conv_cur = conv_cache if conv_dim_first else conv_cache.transpose(-1, -2)
        res = _ref_prefill_conv_and_chunk(
            qkv_flat,
            raw_g,
            raw_beta,
            conv_cur,
            state_cache,
            conv_w.squeeze(1),
            cu_seqlens,
            state_indices,
            has_initial_state,
            d,
            proj_size,
            out=out,
            checkpoint_state=checkpoint_state,
            checkpoint_offsets=checkpoint_offsets,
            checkpoint_rows=checkpoint_state_indices,
        )
        return res, None

    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.kda.chunk_kda_prefill", _fake_chunk_prefill
    )

    def _fake_checkpoint_export(
        checkpoint: MambaPrefillCheckpointMetadata,
        *,
        raw_qkv: torch.Tensor,
        conv_state: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> None:
        trace["checkpoint_exports"].append(
            {
                "raw_qkv_shape": tuple(raw_qkv.shape),
                "cu": cu_seqlens.tolist(),
                "offsets": checkpoint.checkpoint_offsets.tolist(),
                "slots": checkpoint.state_indices.tolist(),
            }
        )
        qsl = cu_seqlens.tolist()
        for seq_idx in range(checkpoint.checkpoint_offsets.numel()):
            off = int(checkpoint.checkpoint_offsets[seq_idx].item())
            slot = int(checkpoint.state_indices[seq_idx].item())
            if off > 0 and slot > 0:
                end = qsl[seq_idx] + off
                # Store the 3 raw tokens ending at checkpoint offset.
                window = raw_qkv[end - 3 : end].transpose(0, 1)
                conv_state[slot, :, :3].copy_(window)

    def _fb_proj(fa_in: torch.Tensor) -> torch.Tensor:
        trace["fb_proj_shapes"].append(tuple(fa_in.shape))
        return rearrange(fa_in @ w_fb.T, "n (h d) -> 1 n h d", d=d)

    layer = SimpleNamespace(
        prefix="kda.0",
        head_dim=d,
        local_num_heads=h,
        local_projection_size=proj_size,
        conv_size=conv_size,
        kv_cache=(conv_cache, recurrent_state),
        use_aiter_decode=use_aiter_decode,
        aiter_supports_strided_state=True,
        decode_conv1d_weight=decode_conv_w if use_aiter_decode or akr_decode else None,
        decode_norm_weight=None,
        conv1d=SimpleNamespace(weight=conv_w, bias=None),
        A_log=torch.zeros(h),
        dt_bias=torch.zeros(proj_size),
        gate_lower_bound=-5.0,
        o_norm=_recording_o_norm,
        _fused_qkv_conv_fn=_fake_fused_qkv_conv,
        kda_prefill_backend="fused",
        _fb_proj=_fb_proj,
        _checkpoint_exporter=SimpleNamespace(export=_fake_checkpoint_export),
        _resolve_contiguous_spec_slices=KimiK3DeltaAttention._resolve_contiguous_spec_slices,
    )
    _recording_o_norm.weight = o_norm.weight  # type: ignore[attr-defined]
    _recording_o_norm.eps = o_norm.eps  # type: ignore[attr-defined]

    raw_forward = getattr(KimiK3DeltaAttention._forward, "__wrapped__", None)
    assert raw_forward is not None

    core_attn_out = torch.full((1, num_tokens, h, d), -99.0, dtype=torch.float32)
    with torch.no_grad():
        for _ in range(num_layers):
            core_attn_out.fill_(-99.0)
            g1_in = None if akr_decode else _fb_proj(f_a)
            raw_forward(
                layer,
                mixed_qkv=mixed_qkv,
                g1=g1_in,
                g2=g2,
                beta=beta,
                core_attn_out=core_attn_out,
                proj=proj if akr_decode else None,
                f_a=f_a if akr_decode else None,
            )

    conv_final = conv_cache if conv_dim_first else conv_cache.transpose(-1, -2)
    trace["core_out_slice_ptr"] = lambda s: core_attn_out[0, s].data_ptr()
    trace["pad_out"] = core_attn_out[:, num_actual:].clone()
    return (
        core_attn_out[:, :num_actual].clone(),
        conv_final.clone(),
        recurrent_state.clone(),
        trace,
    )


@pytest.mark.parametrize("conv_dim_first", [True, False])
@pytest.mark.parametrize(
    "query_lens,spec_mask,has_init,expected_spec_slice,expected_ns_slice",
    [
        # Spec-first contiguous: 2 spec + 2 prefill with mixed has_initial_state
        (
            [3, 3, 5, 4],
            [True, True, False, False],
            [False, True],
            slice(0, 6),
            slice(6, 15),
        ),
        # Non-spec-first contiguous: 2 prefill + 2 ragged spec
        (
            [5, 4, 3, 2],
            [False, False, True, True],
            [True, False],
            slice(9, 14),
            slice(0, 9),
        ),
        # Mixed spec + 1-token non-spec decodes + multi-token prefill
        (
            [3, 3, 1, 6, 1],
            [True, True, False, False, False],
            [True, False, True],
            slice(0, 6),
            slice(6, 14),
        ),
        # Contiguous mixed batch with trailing 0-length padded sequence
        (
            [3, 2, 6, 0],
            [True, True, False, False],
            [True, False],
            slice(0, 5),
            slice(5, 11),
        ),
    ],
)
def test_mixed_contiguous_akr_spec_and_akr_prefill_matches_stock_baseline(
    monkeypatch: pytest.MonkeyPatch,
    conv_dim_first: bool,
    query_lens: list[int],
    spec_mask: list[bool],
    has_init: list[bool],
    expected_spec_slice: slice,
    expected_ns_slice: slice,
) -> None:
    """MI350X hot path: contiguous mixed batch executes akr_kda on spec_slice
    and akr_kda_prefill directly on non_spec_slice with zero extra o_norm or
    copy kernels, matching the unfused stock baseline bit-for-bit."""
    base_out, base_conv, base_rec, base_trace = _run_kda_forward_case(
        monkeypatch,
        query_lens=query_lens,
        spec_mask=spec_mask,
        pad_tokens=3,
        mixed_spec_fused_env=False,
        akr_prefill_env=False,
        mixed_prefill_akr_env=False,
        conv_dim_first=conv_dim_first,
        has_initial_state_flags=has_init,
    )
    assert base_trace["akr_prefill_calls"] == []
    assert base_trace["stock_prefill_calls"] == 1

    cand_out, cand_conv, cand_rec, cand_trace = _run_kda_forward_case(
        monkeypatch,
        query_lens=query_lens,
        spec_mask=spec_mask,
        pad_tokens=3,
        mixed_spec_fused_env=True,
        akr_prefill_env=True,
        mixed_prefill_akr_env=True,
        conv_dim_first=conv_dim_first,
        has_initial_state_flags=has_init,
    )
    n_ns = expected_ns_slice.stop - expected_ns_slice.start
    assert len(cand_trace["akr_decode_calls"]) == 1
    assert cand_trace["akr_decode_calls"][0]["spec_slice"] == expected_spec_slice
    assert cand_trace["fb_proj_shapes"] == [(n_ns, 4)]
    assert len(cand_trace["akr_prefill_calls"]) == 1
    assert cand_trace["akr_prefill_calls"][0]["mixed_shape"] == (n_ns, 24)
    assert cand_trace["akr_prefill_calls"][0]["out_ptr"] == cand_trace[
        "core_out_slice_ptr"
    ](expected_ns_slice)
    assert cand_trace["akr_prefill_calls"][0]["has_init"] == has_init
    assert cand_trace["stock_prefill_calls"] == 0
    # Both spec and prefill wrote already-normed outputs directly -> zero o_norm!
    assert cand_trace["o_norm_shapes"] == []
    # Padding tokens past num_actual_tokens were not overwritten.
    assert torch.all(cand_trace["pad_out"] == -99.0)

    torch.testing.assert_close(cand_out, base_out, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(cand_conv, base_conv, atol=0.0, rtol=0.0)
    torch.testing.assert_close(cand_rec, base_rec, atol=1e-6, rtol=1e-6)


def test_mixed_contiguous_aiter_spec_and_akr_prefill_matches_baseline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When AITER handles spec_slice and akr_kda_prefill handles non_spec_slice,
    neither slice is double-normed and outputs/states match baseline."""
    query_lens = [3, 2, 1, 7]
    spec_mask = [True, True, False, False]
    base_out, base_conv, base_rec, _ = _run_kda_forward_case(
        monkeypatch,
        query_lens=query_lens,
        spec_mask=spec_mask,
        pad_tokens=2,
        mixed_spec_fused_env=False,
        akr_prefill_env=False,
        mixed_prefill_akr_env=False,
        akr_decode=False,
        use_aiter_decode=True,
    )
    cand_out, cand_conv, cand_rec, trace = _run_kda_forward_case(
        monkeypatch,
        query_lens=query_lens,
        spec_mask=spec_mask,
        pad_tokens=2,
        mixed_spec_fused_env=True,
        akr_prefill_env=True,
        mixed_prefill_akr_env=True,
        akr_decode=False,
        use_aiter_decode=True,
    )
    assert len(trace["aiter_spec_calls"]) == 1
    assert len(trace["akr_prefill_calls"]) == 1
    assert trace["stock_prefill_calls"] == 0
    assert trace["o_norm_shapes"] == []

    torch.testing.assert_close(cand_out, base_out, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(cand_conv, base_conv, atol=0.0, rtol=0.0)
    torch.testing.assert_close(cand_rec, base_rec, atol=1e-6, rtol=1e-6)


def test_mixed_contiguous_unfused_spec_and_akr_prefill_norms_spec_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When spec runs unfused on a contiguous mixed batch while akr_kda_prefill
    handles the prefill slice, o_norm runs ONLY on spec_slice (no double-norm)."""
    query_lens = [3, 3, 5, 2]
    spec_mask = [True, True, False, False]
    base_out, base_conv, base_rec, _ = _run_kda_forward_case(
        monkeypatch,
        query_lens=query_lens,
        spec_mask=spec_mask,
        pad_tokens=2,
        mixed_spec_fused_env=True,
        akr_prefill_env=False,
        mixed_prefill_akr_env=False,
        akr_decode=False,
        use_aiter_decode=False,
    )
    cand_out, cand_conv, cand_rec, trace = _run_kda_forward_case(
        monkeypatch,
        query_lens=query_lens,
        spec_mask=spec_mask,
        pad_tokens=2,
        mixed_spec_fused_env=True,
        akr_prefill_env=True,
        mixed_prefill_akr_env=True,
        akr_decode=False,
        use_aiter_decode=False,
    )
    assert trace["unfused_spec_calls"] == 1
    assert len(trace["akr_prefill_calls"]) == 1
    assert trace["stock_prefill_calls"] == 0
    # o_norm ran ONLY on the 6 spec tokens (not the 7 prefill tokens!).
    assert trace["o_norm_shapes"] == [((1, 6, 2, 4), (6, 2, 4))]

    torch.testing.assert_close(cand_out, base_out, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(cand_conv, base_conv, atol=0.0, rtol=0.0)
    torch.testing.assert_close(cand_rec, base_rec, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    "query_lens,spec_mask,mixed_spec_fused_env",
    [
        # Interleaved [spec, prefill, spec, 1-tok non-spec decode]
        ([3, 5, 2, 1], [True, False, True, False], True),
        # Contiguous layout with VLLM_ROCM_KDA_MIXED_SPEC_FUSED=0 (index_select path)
        ([3, 3, 5, 4], [True, True, False, False], False),
    ],
)
def test_mixed_non_contiguous_akr_prefill_scatters_and_matches_baseline(
    monkeypatch: pytest.MonkeyPatch,
    query_lens: list[int],
    spec_mask: list[bool],
    mixed_spec_fused_env: bool,
) -> None:
    """When non_spec_slice is None (interleaved or MIXED_SPEC_FUSED=0),
    akr_kda_prefill still accelerates the non-spec tokens and scatters both
    normed spec and prefill outputs into exact token positions."""
    base_out, base_conv, base_rec, _ = _run_kda_forward_case(
        monkeypatch,
        query_lens=query_lens,
        spec_mask=spec_mask,
        pad_tokens=2,
        mixed_spec_fused_env=mixed_spec_fused_env,
        akr_prefill_env=False,
        mixed_prefill_akr_env=False,
        akr_decode=True,
        use_aiter_decode=True,
    )
    cand_out, cand_conv, cand_rec, trace = _run_kda_forward_case(
        monkeypatch,
        query_lens=query_lens,
        spec_mask=spec_mask,
        pad_tokens=2,
        mixed_spec_fused_env=mixed_spec_fused_env,
        akr_prefill_env=True,
        mixed_prefill_akr_env=True,
        akr_decode=True,
        use_aiter_decode=True,
    )
    n_spec = sum(q for q, s in zip(query_lens, spec_mask) if s)
    assert trace["unfused_spec_calls"] == 1
    assert len(trace["akr_prefill_calls"]) == 1
    assert trace["stock_prefill_calls"] == 0
    # o_norm ran ONLY on spec tokens before scattering.
    assert trace["o_norm_shapes"] == [((1, n_spec, 2, 4), (n_spec, 2, 4))]
    assert torch.all(trace["pad_out"] == -99.0)

    torch.testing.assert_close(cand_out, base_out, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(cand_conv, base_conv, atol=0.0, rtol=0.0)
    torch.testing.assert_close(cand_rec, base_rec, atol=1e-6, rtol=1e-6)


def test_mixed_batch_akr_prefill_checkpoint_and_table_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checkpoint state snapshots and conv checkpoint export in mixed spec+prefill
    batches match stock exactly, and kda_prefill_chunk_table is cached once per
    step across multiple layers."""
    # 2 spec reqs (len 3 each) + 2 prefill reqs (len 128 with ckpt@64, len 64 no ckpt)
    query_lens = [3, 3, 128, 64]
    spec_mask = [True, True, False, False]
    ckpt_offsets = [64, 0]
    ckpt_slots = [40, 0]

    base_out, base_conv, base_rec, base_trace = _run_kda_forward_case(
        monkeypatch,
        query_lens=query_lens,
        spec_mask=spec_mask,
        pad_tokens=4,
        mixed_spec_fused_env=True,
        akr_prefill_env=False,
        mixed_prefill_akr_env=False,
        has_initial_state_flags=[False, True],
        checkpoint_offsets=ckpt_offsets,
        checkpoint_slots=ckpt_slots,
    )
    assert len(base_trace["checkpoint_exports"]) == 1

    cand_out, cand_conv, cand_rec, cand_trace = _run_kda_forward_case(
        monkeypatch,
        query_lens=query_lens,
        spec_mask=spec_mask,
        pad_tokens=4,
        mixed_spec_fused_env=True,
        akr_prefill_env=True,
        mixed_prefill_akr_env=True,
        has_initial_state_flags=[False, True],
        checkpoint_offsets=ckpt_offsets,
        checkpoint_slots=ckpt_slots,
    )
    assert len(cand_trace["akr_prefill_calls"]) == 1
    assert cand_trace["akr_prefill_calls"][0]["has_checkpoint"] is True
    assert cand_trace["stock_prefill_calls"] == 0
    assert len(cand_trace["checkpoint_exports"]) == 1
    assert cand_trace["checkpoint_exports"][0]["raw_qkv_shape"] == (192, 24)
    assert cand_trace["checkpoint_exports"][0]["cu"] == [0, 128, 192]

    torch.testing.assert_close(cand_out, base_out, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(cand_conv, base_conv, atol=0.0, rtol=0.0)
    torch.testing.assert_close(cand_rec, base_rec, atol=1e-6, rtol=1e-6)
    # Verify checkpoint slot 40 actually received non-zero recurrent & conv snapshots.
    assert cand_rec[40].abs().sum() > 0
    assert cand_conv[40, :, :3].abs().sum() > 0

    # Multi-layer reuse: 3 layers sharing metadata build the chunk table only once.
    _, _, _, multi_trace = _run_kda_forward_case(
        monkeypatch,
        query_lens=[3, 3, 64],
        spec_mask=[True, True, False],
        pad_tokens=0,
        mixed_spec_fused_env=True,
        akr_prefill_env=True,
        mixed_prefill_akr_env=True,
        num_layers=3,
    )
    assert len(multi_trace["akr_prefill_calls"]) == 3
    assert multi_trace["akr_table_builds"] == 1


@pytest.mark.parametrize(
    "mixed_prefill_akr_env,akr_prefill_accepts",
    [
        (False, True),  # Sub-switch off -> clean fallback
        (True, False),  # Kernel rejects call -> clean fallback
    ],
)
def test_mixed_batch_akr_prefill_fallback_matches_baseline(
    monkeypatch: pytest.MonkeyPatch,
    mixed_prefill_akr_env: bool,
    akr_prefill_accepts: bool,
) -> None:
    """Disabling VLLM_ROCM_KDA_MIXED_PREFILL_AKR or rejecting inside
    kda_prefill_unsupported_reason falls back cleanly to stock prefill."""
    query_lens = [3, 3, 7, 1]
    spec_mask = [True, True, False, False]
    base_out, base_conv, base_rec, _ = _run_kda_forward_case(
        monkeypatch,
        query_lens=query_lens,
        spec_mask=spec_mask,
        pad_tokens=2,
        mixed_spec_fused_env=True,
        akr_prefill_env=False,
        mixed_prefill_akr_env=False,
    )
    fb_out, fb_conv, fb_rec, trace = _run_kda_forward_case(
        monkeypatch,
        query_lens=query_lens,
        spec_mask=spec_mask,
        pad_tokens=2,
        mixed_spec_fused_env=True,
        akr_prefill_env=True,
        mixed_prefill_akr_env=mixed_prefill_akr_env,
        akr_prefill_accepts=akr_prefill_accepts,
    )
    assert trace["akr_prefill_calls"] == []
    assert trace["stock_prefill_calls"] == 1
    assert trace["o_norm_shapes"] == [((1, 8, 2, 4), (8, 2, 4))]
    torch.testing.assert_close(fb_out, base_out, atol=0.0, rtol=0.0)
    torch.testing.assert_close(fb_conv, base_conv, atol=0.0, rtol=0.0)
    torch.testing.assert_close(fb_rec, base_rec, atol=0.0, rtol=0.0)


def test_pure_prefill_still_runs_akr_prefill_after_signature_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pure non-spec prefill continues to dispatch to akr_kda_prefill with
    exact parity against stock."""
    base_out, base_conv, base_rec, base_trace = _run_kda_forward_case(
        monkeypatch,
        query_lens=[12, 7],
        spec_mask=None,
        pad_tokens=2,
        mixed_spec_fused_env=True,
        akr_prefill_env=False,
        mixed_prefill_akr_env=True,
        akr_decode=False,
    )
    assert base_trace["stock_prefill_calls"] == 1

    cand_out, cand_conv, cand_rec, cand_trace = _run_kda_forward_case(
        monkeypatch,
        query_lens=[12, 7],
        spec_mask=None,
        pad_tokens=2,
        mixed_spec_fused_env=True,
        akr_prefill_env=True,
        mixed_prefill_akr_env=False,  # Mixed toggle does not affect pure prefill
        akr_decode=False,
    )
    assert len(cand_trace["akr_prefill_calls"]) == 1
    assert cand_trace["stock_prefill_calls"] == 0
    assert cand_trace["o_norm_shapes"] == []
    torch.testing.assert_close(cand_out, base_out, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(cand_conv, base_conv, atol=0.0, rtol=0.0)
    torch.testing.assert_close(cand_rec, base_rec, atol=1e-6, rtol=1e-6)


def test_non_spec_decode_first_mixed_batch_preserves_decode_peel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-spec decode-first mixed batch (spec_sequence_masks is None,
    num_decodes > 0) still peels length-1 decodes into out_ns[:, :nd_tok]
    and runs kda_prefill on out_ns[:, nd_tok:] when >= MIXED_MIN_PREFILL_TOKENS."""
    monkeypatch.setattr(akr_kda_prefill, "MIXED_MIN_PREFILL_TOKENS", 4)
    monkeypatch.setattr(
        "vllm.model_executor.layers.mamba.ops.causal_conv1d.causal_conv1d_update",
        lambda x, *a, out=None, **kw: out.copy_(x) if out is not None else x,
    )

    def _fake_packed_decode(
        *,
        mixed_qkv: torch.Tensor,
        raw_g: torch.Tensor,
        raw_beta: torch.Tensor,
        initial_state: torch.Tensor,
        state_indices: torch.Tensor,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_dec = mixed_qkv.shape[0]
        h, d = raw_g.shape[2], raw_g.shape[3]
        dec_out = torch.ones((1, n_dec, h, d), dtype=mixed_qkv.dtype) * 0.5
        return dec_out, initial_state

    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.ops.third_party.kda.fused_recurrent_kda_packed_decode",
        _fake_packed_decode,
    )

    cand_out, _, _, trace = _run_kda_forward_case(
        monkeypatch,
        query_lens=[1, 1, 8],
        spec_mask=None,
        pad_tokens=2,
        mixed_spec_fused_env=True,
        akr_prefill_env=True,
        mixed_prefill_akr_env=False,
        akr_decode=False,
        num_non_spec_decodes=2,
    )
    assert len(trace["akr_prefill_calls"]) == 1
    assert trace["akr_prefill_calls"][0]["mixed_shape"] == (8, 24)
    assert trace["stock_prefill_calls"] == 0
    # o_norm ran only on the 2 peeled decode tokens.
    assert trace["o_norm_shapes"] == [((1, 2, 2, 4), (2, 2, 4))]
    assert torch.all(trace["pad_out"] == -99.0)
    assert not torch.any(cand_out == -99.0)
