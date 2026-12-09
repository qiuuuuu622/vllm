# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for ROCm Kimi-K3 mixed-batch fused KDA spec-decode
and NVIDIA Kimi-K3 dcp_q_replicate / latency_specialized invariants
(0rz/vllm#361)."""

from __future__ import annotations

import ast
from pathlib import Path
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
from vllm.models.kimi_k3.amd import akr_kda
from vllm.models.kimi_k3.amd.kda import KimiK3DeltaAttention
from vllm.models.kimi_k3.amd.kda_metadata import (
    KimiK3ROCmKDAMetadataBuilder,
    attach_contiguous_spec_slices,
    mixed_spec_fused_enabled,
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


def _make_mixed_metadata(
    query_lens: list[int],
    spec_mask: list[bool],
    *,
    num_spec: int = 2,
    num_actual_tokens: int | None = None,
    adaptive_verification: bool = False,
    attach_slices: bool = True,
) -> tuple[GDNAttentionMetadata, torch.Tensor]:
    """Build a CPU GDNAttentionMetadata mirroring GDNAttentionMetadataBuilder."""
    q_lens = torch.tensor(query_lens, dtype=torch.int32)
    qsl_cpu = torch.zeros(len(query_lens) + 1, dtype=torch.int32)
    torch.cumsum(q_lens, dim=0, out=qsl_cpu[1:])
    total_query_tokens = int(qsl_cpu[-1].item())
    actual_tokens = (
        total_query_tokens if num_actual_tokens is None else num_actual_tokens
    )

    spec_mask_cpu = torch.tensor(spec_mask, dtype=torch.bool)
    num_spec_decodes = int(spec_mask_cpu.sum().item())
    assert num_spec_decodes > 0

    non_spec_mask_cpu = ~spec_mask_cpu
    non_spec_lens = q_lens[non_spec_mask_cpu]
    num_zero = int((non_spec_lens == 0).sum().item())
    num_prefills = int(non_spec_lens.numel()) - num_zero
    num_prefill_tokens = int(non_spec_lens.sum().item())
    num_spec_decode_tokens = total_query_tokens - num_prefill_tokens

    spec_lens = q_lens[spec_mask_cpu]
    uniform_spec_len: int | None = None
    if not adaptive_verification and spec_lens.numel() > 0:
        first_len = int(spec_lens[0].item())
        if first_len > 0 and bool(torch.all(spec_lens == first_len)):
            uniform_spec_len = first_len

    spec_token_masks = torch.repeat_interleave(
        spec_mask_cpu, q_lens, output_size=total_query_tokens
    )
    index = torch.argsort(spec_token_masks, stable=True)
    non_spec_token_indx = index[:num_prefill_tokens]
    spec_token_indx = index[num_prefill_tokens:]

    # Assign disjoint non-zero state slots per request (slot 0 is NULL_BLOCK_ID).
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

    has_initial_state = torch.tensor(
        [bool(i % 2) for i in range(non_spec_req_idx.numel())], dtype=torch.bool
    )

    m = GDNAttentionMetadata(
        num_prefills=num_prefills,
        num_prefill_tokens=num_prefill_tokens,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=num_spec_decodes,
        num_spec_decode_tokens=num_spec_decode_tokens,
        num_actual_tokens=actual_tokens,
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
        prefill_query_start_loc=non_spec_qsl,
        prefill_query_start_loc_cpu=non_spec_qsl,
        prefill_state_indices=non_spec_state_indices,
        prefill_has_initial_state=has_initial_state,
    )
    if attach_slices:
        attach_contiguous_spec_slices(
            m, qsl_cpu, adaptive_verification=adaptive_verification
        )
    return m, qsl_cpu


# ---------------------------------------------------------------------------
# 1. Contiguous slice detection & precondition tests
# ---------------------------------------------------------------------------


def test_attach_contiguous_spec_slices_spec_first_and_non_spec_first() -> None:
    m_first, _ = _make_mixed_metadata([3, 3, 5, 7], [True, True, False, False])
    assert m_first.spec_token_start == 0  # type: ignore[attr-defined]
    assert m_first.non_spec_token_start == 6  # type: ignore[attr-defined]
    assert m_first.uniform_spec_sequence_length == 3

    m_second, _ = _make_mixed_metadata([5, 7, 3, 2], [False, False, True, True])
    assert m_second.spec_token_start == 12  # type: ignore[attr-defined]
    assert m_second.non_spec_token_start == 0  # type: ignore[attr-defined]
    assert m_second.uniform_spec_sequence_length is None


def test_attach_contiguous_spec_slices_with_trailing_zero_len_padding() -> None:
    m, _ = _make_mixed_metadata([3, 3, 8, 0, 0], [True, True, False, False, False])
    assert m.spec_token_start == 0  # type: ignore[attr-defined]
    assert m.non_spec_token_start == 6  # type: ignore[attr-defined]


def test_attach_contiguous_spec_slices_rejects_interleaved_adaptive_and_mismatch() -> (
    None
):
    # Interleaved [spec, prefill, spec] -> must fall back to index_select.
    m_interleaved, _ = _make_mixed_metadata([3, 6, 3], [True, False, True])
    assert m_interleaved.spec_token_start is None  # type: ignore[attr-defined]
    assert m_interleaved.non_spec_token_start is None  # type: ignore[attr-defined]

    # Adaptive verification -> device offsets may differ from CPU offsets.
    m_adaptive, _ = _make_mixed_metadata(
        [3, 3, 6], [True, True, False], adaptive_verification=True
    )
    assert m_adaptive.spec_token_start is None  # type: ignore[attr-defined]
    assert m_adaptive.non_spec_token_start is None  # type: ignore[attr-defined]

    # num_actual_tokens mismatch -> must fall back.
    m_mismatch, _ = _make_mixed_metadata(
        [3, 3, 6], [True, True, False], num_actual_tokens=16
    )
    assert m_mismatch.spec_token_start is None  # type: ignore[attr-defined]
    assert m_mismatch.non_spec_token_start is None  # type: ignore[attr-defined]

    # Zero-length spec request -> must fall back.
    m_zero_spec, _ = _make_mixed_metadata([3, 0, 6], [True, True, False])
    assert m_zero_spec.spec_token_start is None  # type: ignore[attr-defined]
    assert m_zero_spec.non_spec_token_start is None  # type: ignore[attr-defined]


def test_resolve_contiguous_spec_slices_guards() -> None:
    m, _ = _make_mixed_metadata([3, 3, 5], [True, True, False])
    assert KimiK3DeltaAttention._resolve_contiguous_spec_slices(m, 11) == (
        slice(0, 6),
        slice(6, 11),
    )

    # Overlapping / gapped / mismatched metadata is rejected.
    m.spec_token_start = 1  # type: ignore[attr-defined]
    assert KimiK3DeltaAttention._resolve_contiguous_spec_slices(m, 11) is None

    m.spec_token_start = 0  # type: ignore[attr-defined]
    assert KimiK3DeltaAttention._resolve_contiguous_spec_slices(m, 12) is None

    # Metadata without attached attributes returns None cleanly.
    m_plain, _ = _make_mixed_metadata([3, 5], [True, False], attach_slices=False)
    assert KimiK3DeltaAttention._resolve_contiguous_spec_slices(m_plain, 8) is None


def test_rocm_metadata_builder_attaches_contiguous_slices_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """KimiK3ROCmKDAMetadataBuilder.build attaches contiguous slice offsets
    for real mixed batches and leaves them None under adaptive verification."""
    block_size = 16
    device = torch.device("cpu")
    monkeypatch.setattr(
        "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn._resolve_gdn_prefill_backend",
        lambda cfg: (None, "triton"),
    )

    def _build(
        query_lens: list[int],
        draft_tokens: list[int],
        *,
        adaptive: bool = False,
        num_spec: int = 3,
    ) -> GDNAttentionMetadata:
        cfg = VllmConfig(
            device_config=DeviceConfig(device="cpu"),
            cache_config=CacheConfig(
                block_size=block_size, enable_prefix_caching=False
            ),
            parallel_config=ParallelConfig(),
            scheduler_config=SchedulerConfig(
                max_num_seqs=32,
                max_num_batched_tokens=256,
                max_model_len=256,
                is_encoder_decoder=False,
            ),
            compilation_config=CompilationConfig(
                cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE
            ),
        )
        cfg.speculative_config = SpeculativeConfig(
            method="ngram",
            num_speculative_tokens=num_spec,
            enable_adaptive_verification=adaptive,
        )
        spec = MambaSpec(
            block_size=block_size, shapes=((16, 64),), dtypes=(torch.float16,)
        )
        builder = KimiK3ROCmKDAMetadataBuilder(
            kv_cache_spec=spec, layer_names=["layer.0"], vllm_config=cfg, device=device
        )
        from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata

        batch = BatchSpec(seq_lens=[64] * len(query_lens), query_lens=query_lens)
        common = create_common_attn_metadata(
            batch, block_size, device, arange_block_indices=True
        )
        accepted = torch.ones(len(query_lens), dtype=torch.int32, device=device)
        drafts_cpu = torch.tensor(draft_tokens, dtype=torch.int32)
        # Avoid launching Triton _chunk_metadata_kernel on CPU by mocking it.
        builder._build_chunk_metadata = (  # type: ignore[method-assign]
            lambda qsl, qsl_c, dev: (
                torch.zeros((1, 2), dtype=torch.int32, device=dev),
                torch.zeros((qsl_c.numel(),), dtype=torch.int64, device=dev),
            )
        )
        return builder.build(0, common, accepted, drafts_cpu)

    m_mixed = _build([4, 4, 12], [3, 3, -1], adaptive=False)
    assert m_mixed.spec_token_start == 0  # type: ignore[attr-defined]
    assert m_mixed.non_spec_token_start == 8  # type: ignore[attr-defined]

    m_interleaved = _build([4, 12, 4], [3, -1, 3], adaptive=False)
    assert m_interleaved.spec_token_start is None  # type: ignore[attr-defined]
    assert m_interleaved.non_spec_token_start is None  # type: ignore[attr-defined]

    m_adaptive = _build([4, 4, 12], [3, 3, -1], adaptive=True)
    assert m_adaptive.spec_token_start is None  # type: ignore[attr-defined]
    assert m_adaptive.non_spec_token_start is None  # type: ignore[attr-defined]

    m_k3 = _build([5, 5, 12], [4, 4, -1], adaptive=False, num_spec=4)
    assert m_k3.spec_state_indices_tensor is not None
    idx = m_k3.spec_state_indices_tensor
    assert idx.shape == (2, 5)
    need_bytes = (idx.storage_offset() + (2 - 1) * idx.stride(0) + 8) * 4
    assert idx.untyped_storage().nbytes() >= need_bytes


# ---------------------------------------------------------------------------
# 2. akr_kda.run(spec_slice=...) tests
# ---------------------------------------------------------------------------


def test_akr_kda_run_handles_spec_slice_and_uniform_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    class _FakeLib:
        def kda_decode_fb_gate_spec_unsupported_reason(
            self, *args: Any, uniform: bool = False
        ) -> str | None:
            return None

        def kda_decode_fb_gate_spec(self, *args: Any, uniform: bool = False) -> None:
            proj_in, _, _, _, _, _, _, _, cu, sidx, acc, _, _, out_in = args
            calls.append(
                {
                    "proj_shape": tuple(proj_in.shape),
                    "proj_ptr": proj_in.data_ptr(),
                    "out_shape": tuple(out_in.shape),
                    "out_ptr": out_in.data_ptr(),
                    "cu": cu.tolist(),
                    "sidx_shape": tuple(sidx.shape),
                    "acc": acc.tolist(),
                    "uniform": uniform,
                }
            )
            out_in.fill_(7.0)

    monkeypatch.setattr(akr_kda, "_lib", lambda: _FakeLib())
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.akr_config.call_unsupported",
        lambda route, reason: bool(reason),
    )

    h, d = 2, 4
    layer = SimpleNamespace(
        f_b_proj=SimpleNamespace(weight=torch.zeros(h * d, d)),
        A_log=torch.zeros(h),
        dt_bias=torch.zeros(h * d),
        gate_lower_bound=-5.0,
        decode_conv1d_weight=torch.zeros(3, 4, h * d),
        o_norm=SimpleNamespace(weight=torch.ones(d), eps=1e-6),
    )
    conv_state = torch.zeros(16, 3 * h * d, 3)
    rec_state = torch.zeros(16, h, d, d)

    # Spec-first uniform mixed batch: 2 spec reqs of len 3 + 1 prefill of len 5.
    m, _ = _make_mixed_metadata([3, 3, 5], [True, True, False], num_spec=2)
    proj = torch.arange(16 * 42, dtype=torch.float32).view(16, 42)
    out = torch.zeros(1, 16, h, d)
    ok = akr_kda.run(
        layer,
        proj,
        conv_state,
        rec_state,
        m,
        m.num_accepted_tokens,
        out,
        spec_slice=slice(0, 6),
    )
    assert ok is True
    assert len(calls) == 1
    assert calls[0]["proj_shape"] == (6, 42)
    assert calls[0]["proj_ptr"] == proj[0:6].data_ptr()
    assert calls[0]["out_shape"] == (6, h, d)
    assert calls[0]["out_ptr"] == out[0, 0:6].data_ptr()
    assert calls[0]["cu"] == [0, 3, 6]
    assert calls[0]["sidx_shape"] == (2, 3)
    assert calls[0]["uniform"] is True
    assert torch.all(out[0, :6] == 7.0)
    assert torch.all(out[0, 6:] == 0.0)

    # Non-spec-first ragged mixed batch: prefill 5 + spec [3, 2].
    m_ns, _ = _make_mixed_metadata([5, 3, 2], [False, True, True], num_spec=2)
    out2 = torch.zeros(1, 16, h, d)
    ok2 = akr_kda.run(
        layer,
        proj,
        conv_state,
        rec_state,
        m_ns,
        m_ns.num_accepted_tokens,
        out2,
        spec_slice=slice(5, 10),
    )
    assert ok2 is True
    assert len(calls) == 2
    assert calls[1]["proj_shape"] == (5, 42)
    assert calls[1]["proj_ptr"] == proj[5:10].data_ptr()
    assert calls[1]["out_ptr"] == out2[0, 5:10].data_ptr()
    assert calls[1]["cu"] == [0, 3, 5]
    assert calls[1]["uniform"] is False
    assert torch.all(out2[0, :5] == 0.0)
    assert torch.all(out2[0, 5:10] == 7.0)
    assert torch.all(out2[0, 10:] == 0.0)

    # Invalid spec_slice (wrong length) returns False without launching.
    assert (
        akr_kda.run(
            layer,
            proj,
            conv_state,
            rec_state,
            m,
            m.num_accepted_tokens,
            out,
            spec_slice=slice(0, 5),
        )
        is False
    )
    assert len(calls) == 2


# ---------------------------------------------------------------------------
# 3. End-to-end KimiK3DeltaAttention._forward mixed-batch routing & numerics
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
    """Deterministic toy conv + recurrence updating conv_state and
    recurrent_state in place per spec sequence (shared by fused & unfused mocks)."""
    n_spec = mixed_qkv_spec.shape[0]
    n_heads = local_projection_size // head_dim
    out = torch.empty((1, n_spec, n_heads, head_dim), dtype=mixed_qkv_spec.dtype)
    qsl = spec_cu.tolist()
    for seq_idx in range(len(qsl) - 1):
        start, end = qsl[seq_idx], qsl[seq_idx + 1]
        base_slot = int(spec_state_indices[seq_idx, 0].item())
        acc = int(num_accepted_tokens[seq_idx].item())
        # Base conv state row is indexed by base_slot; mutate deterministically.
        c_state = conv_state[base_slot].clone()  # [3P, W-1]
        r_state = recurrent_state[
            int(spec_state_indices[seq_idx, acc - 1].item())
        ].clone()  # [H, D, D]
        for local_t, tok in enumerate(range(start, end)):
            x_tok = mixed_qkv_spec[tok]  # [3P]
            conv_y = (
                x_tok * conv_weights[:, -1]
                + (c_state * conv_weights[:, :-1]).sum(dim=-1)
            ).to(mixed_qkv_spec.dtype)
            c_state = torch.cat([c_state[:, 1:], x_tok.unsqueeze(-1)], dim=-1)
            q_t, k_t, v_t = (
                t.view(n_heads, head_dim)
                for t in conv_y.split(local_projection_size, dim=-1)
            )
            g_t = g1_spec[0, tok]  # [H, D]
            b_t = beta_spec[0, tok].unsqueeze(-1)  # [H, 1]
            r_state = r_state * 0.9 + torch.einsum(
                "hd,he->hde", k_t, v_t
            ) * b_t.unsqueeze(-1)
            step_out = torch.einsum("hd,hde->he", q_t + 0.1 * g_t, r_state)
            out[0, tok] = step_out.to(mixed_qkv_spec.dtype)
            dst_slot = int(spec_state_indices[seq_idx, local_t].item())
            recurrent_state[dst_slot].copy_(r_state)
        conv_state[base_slot].copy_(c_state)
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
) -> torch.Tensor:
    """Deterministic toy prefill conv + chunk recurrence updating states in place."""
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
            conv_state[slot].clone() if use_init else torch.zeros_like(conv_state[slot])
        )
        r_state = (
            recurrent_state[slot].clone()
            if use_init
            else torch.zeros_like(recurrent_state[slot])
        )
        for tok in range(start, end):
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
        conv_state[slot].copy_(c_state)
        recurrent_state[slot].copy_(r_state)
    return dest


def _run_kda_forward_case(
    monkeypatch: pytest.MonkeyPatch,
    *,
    query_lens: list[int],
    spec_mask: list[bool],
    pad_tokens: int,
    mixed_spec_fused_env: bool,
    akr_decode: bool,
    akr_accepts: bool,
    use_aiter_decode: bool,
    conv_dim_first: bool = True,
    seed: int = 123,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Run KimiK3DeltaAttention._forward with deterministic mocked kernels and
    return (core_attn_out[:, :num_actual], conv_state, recurrent_state, trace)."""
    torch.manual_seed(seed)
    h, d, conv_size, num_spec = 2, 4, 4, 2
    proj_size = h * d
    in_proj_pad = 4
    row_width = 4 * proj_size + d + h + in_proj_pad

    m, _ = _make_mixed_metadata(query_lens, spec_mask, num_spec=num_spec)
    num_actual = m.num_actual_tokens
    num_tokens = num_actual + pad_tokens

    proj = torch.randn(num_tokens, row_width, dtype=torch.float32) * 0.25
    mixed_qkv, g_proj_states, f_a, beta_raw = proj.split(
        [3 * proj_size, proj_size, d, h, in_proj_pad], dim=-1
    )[:4]
    beta = beta_raw.unsqueeze(0)
    g2 = rearrange(g_proj_states, "... (h d) -> ... h d", d=d)

    w_fb = torch.randn(proj_size, d, dtype=torch.float32) * 0.25
    conv_w = torch.randn(3 * proj_size, 1, conv_size, dtype=torch.float32) * 0.2
    decode_conv_w = conv_w.view(3, proj_size, conv_size).transpose(1, 2).contiguous()
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        o_norm = FusedRMSNormGated(d, activation="sigmoid", dtype=torch.float32)
    with torch.no_grad():
        o_norm.weight.copy_(torch.linspace(0.8, 1.2, d))

    num_slots = 32
    conv_state_ds = torch.randn(num_slots, 3 * proj_size, conv_size - 1) * 0.1
    conv_cache = (
        conv_state_ds.clone()
        if conv_dim_first
        else conv_state_ds.transpose(-1, -2).contiguous()
    )
    recurrent_state = torch.randn(num_slots, h, d, d, dtype=torch.float32) * 0.1

    trace: dict[str, Any] = {
        "akr_calls": [],
        "aiter_spec_calls": [],
        "unfused_spec_calls": 0,
        "fb_proj_shapes": [],
        "o_norm_shapes": [],
        "prefill_out_ptrs": [],
    }

    # Wrap o_norm to record what token counts it normalizes.
    orig_o_norm_fwd = o_norm.forward_native

    def _recording_o_norm(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        trace["o_norm_shapes"].append((tuple(x.shape), tuple(g.shape)))
        return orig_o_norm_fwd(x, g)

    # Patch module-level hooks used by KimiK3DeltaAttention._forward.
    monkeypatch.setenv(
        "VLLM_ROCM_KDA_MIXED_SPEC_FUSED",
        "1" if mixed_spec_fused_env else "0",
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.kda.is_conv_state_dim_first",
        lambda: conv_dim_first,
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.kda.get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"kda.0": m}),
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
        trace["akr_calls"].append(
            {
                "spec_slice": spec_slice,
                "proj_shape": tuple(proj_arg.shape),
            }
        )
        if not akr_accepts:
            return False
        assert spec_slice is not None
        assert acc_arg is not None
        assert meta_arg.spec_query_start_loc is not None
        assert meta_arg.spec_state_indices_tensor is not None
        p_slice = proj_arg[spec_slice]
        qkv_s, g_s, fa_s, b_s = p_slice.split(
            [3 * proj_size, proj_size, d, h, in_proj_pad], dim=-1
        )[:4]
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
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        lower_bound: float | None,
        initial_state: torch.Tensor,
        cu_seqlens: torch.Tensor,
        ssm_state_indices: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        conv_state: torch.Tensor,
        conv_weight: torch.Tensor,
        out_gate: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
        out: torch.Tensor,
    ) -> None:
        trace["aiter_spec_calls"].append(
            {
                "n_spec": q.shape[1],
                "out_ptr": out.data_ptr(),
                "cu": cu_seqlens.tolist(),
                "sidx_shape": tuple(ssm_state_indices.shape),
                "acc": num_accepted_tokens.tolist(),
            }
        )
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

    # Unfused spec fallback mocks: conv returns raw tokens unchanged into out
    # (so _ref_spec_conv_and_recurrence executes in fused_recurrent_kda below,
    # keeping exact parity with the fused mocks).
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
        # Note: conv_state in _forward is captured via layer.kv_cache[0].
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
        **kwargs: Any,
    ) -> tuple[torch.Tensor, None]:
        trace["prefill_out_ptrs"].append(None if out is None else out.data_ptr())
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
        )
        return res, None

    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.kda.chunk_kda_prefill", _fake_chunk_prefill
    )

    def _fb_proj(fa_in: torch.Tensor) -> torch.Tensor:
        trace["fb_proj_shapes"].append(tuple(fa_in.shape))
        return rearrange(fa_in @ w_fb.T, "n (h d) -> 1 n h d", d=d)

    layer = SimpleNamespace(
        prefix="kda.0",
        head_dim=d,
        local_num_heads=h,
        local_projection_size=proj_size,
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
        kda_prefill_backend="gluon",
        _fb_proj=_fb_proj,
        _resolve_contiguous_spec_slices=KimiK3DeltaAttention._resolve_contiguous_spec_slices,
    )
    # Expose weight/eps on o_norm callable for AITER path.
    _recording_o_norm.weight = o_norm.weight  # type: ignore[attr-defined]
    _recording_o_norm.eps = o_norm.eps  # type: ignore[attr-defined]

    core_attn_out = torch.full((1, num_tokens, h, d), -99.0, dtype=torch.float32)
    g1_in = None if akr_decode else _fb_proj(f_a)

    raw_forward = getattr(KimiK3DeltaAttention._forward, "__wrapped__", None)
    assert raw_forward is not None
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
    trace["core_out_slice_ptr"] = lambda s: core_attn_out[:, s].data_ptr()
    return (
        core_attn_out[:, :num_actual].clone(),
        conv_final.clone(),
        recurrent_state.clone(),
        trace,
    )


@pytest.mark.parametrize("conv_dim_first", [True, False])
@pytest.mark.parametrize(
    "query_lens,spec_mask,expected_spec_slice,expected_ns_slice",
    [
        ([3, 3, 5, 4], [True, True, False, False], slice(0, 6), slice(6, 15)),
        ([5, 4, 3, 2], [False, False, True, True], slice(9, 14), slice(0, 9)),
        ([3, 2, 6, 0], [True, True, False, False], slice(0, 5), slice(5, 11)),
    ],
)
def test_mixed_batch_akr_fused_matches_unfused_baseline(
    monkeypatch: pytest.MonkeyPatch,
    conv_dim_first: bool,
    query_lens: list[int],
    spec_mask: list[bool],
    expected_spec_slice: slice,
    expected_ns_slice: slice,
) -> None:
    base_out, base_conv, base_rec, base_trace = _run_kda_forward_case(
        monkeypatch,
        query_lens=query_lens,
        spec_mask=spec_mask,
        pad_tokens=3,
        mixed_spec_fused_env=False,
        akr_decode=True,
        akr_accepts=True,
        use_aiter_decode=True,
        conv_dim_first=conv_dim_first,
    )
    assert base_trace["akr_calls"] == []
    assert base_trace["aiter_spec_calls"] == []
    assert base_trace["unfused_spec_calls"] == 1

    fused_out, fused_conv, fused_rec, fused_trace = _run_kda_forward_case(
        monkeypatch,
        query_lens=query_lens,
        spec_mask=spec_mask,
        pad_tokens=3,
        mixed_spec_fused_env=True,
        akr_decode=True,
        akr_accepts=True,
        use_aiter_decode=True,
        conv_dim_first=conv_dim_first,
    )
    n_ns = expected_ns_slice.stop - expected_ns_slice.start
    # akr_kda took the contiguous spec slice; _fb_proj ran ONLY on non-spec!
    assert len(fused_trace["akr_calls"]) == 1
    assert fused_trace["akr_calls"][0]["spec_slice"] == expected_spec_slice
    assert fused_trace["aiter_spec_calls"] == []
    assert fused_trace["unfused_spec_calls"] == 0
    assert fused_trace["fb_proj_shapes"] == [(n_ns, 4)]
    # Prefill wrote straight into core_attn_out[:, non_spec_slice].
    assert fused_trace["prefill_out_ptrs"] == [
        fused_trace["core_out_slice_ptr"](expected_ns_slice)
    ]
    # o_norm ran ONLY on the non-spec slice (never double-norming spec_slice!).
    assert fused_trace["o_norm_shapes"] == [((1, n_ns, 2, 4), (n_ns, 2, 4))]

    torch.testing.assert_close(fused_out, base_out, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(fused_conv, base_conv, atol=0.0, rtol=0.0)
    torch.testing.assert_close(fused_rec, base_rec, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("akr_decode", [False, True])
def test_mixed_batch_aiter_fused_matches_unfused_baseline(
    monkeypatch: pytest.MonkeyPatch,
    akr_decode: bool,
) -> None:
    """When akr_kda is off or declines, mixed batches dispatch the contiguous
    spec slice to AITER kda_fused_recurrent_spec_decode without double-norming."""
    query_lens = [3, 2, 7]
    spec_mask = [True, True, False]
    base_out, base_conv, base_rec, _ = _run_kda_forward_case(
        monkeypatch,
        query_lens=query_lens,
        spec_mask=spec_mask,
        pad_tokens=2,
        mixed_spec_fused_env=False,
        akr_decode=akr_decode,
        akr_accepts=False,
        use_aiter_decode=True,
    )
    fused_out, fused_conv, fused_rec, trace = _run_kda_forward_case(
        monkeypatch,
        query_lens=query_lens,
        spec_mask=spec_mask,
        pad_tokens=2,
        mixed_spec_fused_env=True,
        akr_decode=akr_decode,
        akr_accepts=False,
        use_aiter_decode=True,
    )
    if akr_decode:
        assert len(trace["akr_calls"]) == 1
    else:
        assert trace["akr_calls"] == []
    assert len(trace["aiter_spec_calls"]) == 1
    assert trace["aiter_spec_calls"][0]["n_spec"] == 5
    assert trace["aiter_spec_calls"][0]["cu"] == [0, 3, 5]
    assert trace["aiter_spec_calls"][0]["out_ptr"] == trace["core_out_slice_ptr"](
        slice(0, 5)
    )
    assert trace["unfused_spec_calls"] == 0
    assert trace["prefill_out_ptrs"] == [trace["core_out_slice_ptr"](slice(5, 12))]
    # o_norm ran ONLY on the 7 prefill tokens.
    assert trace["o_norm_shapes"] == [((1, 7, 2, 4), (7, 2, 4))]

    torch.testing.assert_close(fused_out, base_out, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(fused_conv, base_conv, atol=0.0, rtol=0.0)
    torch.testing.assert_close(fused_rec, base_rec, atol=1e-6, rtol=1e-6)


def test_mixed_batch_contiguous_unfused_fallback_matches_baseline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When neither akr_kda nor AITER is active, a contiguous mixed batch still
    skips index_select/index_copy_ and normalizes the full buffer once."""
    query_lens = [3, 3, 5]
    spec_mask = [True, True, False]
    base_out, base_conv, base_rec, _ = _run_kda_forward_case(
        monkeypatch,
        query_lens=query_lens,
        spec_mask=spec_mask,
        pad_tokens=2,
        mixed_spec_fused_env=False,
        akr_decode=False,
        akr_accepts=False,
        use_aiter_decode=False,
    )
    cont_out, cont_conv, cont_rec, trace = _run_kda_forward_case(
        monkeypatch,
        query_lens=query_lens,
        spec_mask=spec_mask,
        pad_tokens=2,
        mixed_spec_fused_env=True,
        akr_decode=False,
        akr_accepts=False,
        use_aiter_decode=False,
    )
    assert trace["akr_calls"] == []
    assert trace["aiter_spec_calls"] == []
    assert trace["unfused_spec_calls"] == 1
    assert trace["prefill_out_ptrs"] == [trace["core_out_slice_ptr"](slice(6, 11))]
    assert trace["o_norm_shapes"] == [((1, 13, 2, 4), (13, 2, 4))]

    torch.testing.assert_close(cont_out, base_out, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(cont_conv, base_conv, atol=0.0, rtol=0.0)
    torch.testing.assert_close(cont_rec, base_rec, atol=1e-6, rtol=1e-6)


def test_mixed_batch_interleaved_falls_back_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Interleaved [spec, prefill, spec] bypasses fused spec and uses index_select."""
    query_lens = [3, 5, 2]
    spec_mask = [True, False, True]
    base_out, base_conv, base_rec, _ = _run_kda_forward_case(
        monkeypatch,
        query_lens=query_lens,
        spec_mask=spec_mask,
        pad_tokens=2,
        mixed_spec_fused_env=False,
        akr_decode=True,
        akr_accepts=True,
        use_aiter_decode=True,
    )
    out, conv, rec, trace = _run_kda_forward_case(
        monkeypatch,
        query_lens=query_lens,
        spec_mask=spec_mask,
        pad_tokens=2,
        mixed_spec_fused_env=True,
        akr_decode=True,
        akr_accepts=True,
        use_aiter_decode=True,
    )
    assert trace["akr_calls"] == []
    assert trace["aiter_spec_calls"] == []
    assert trace["unfused_spec_calls"] == 1
    assert trace["prefill_out_ptrs"] == [None]
    torch.testing.assert_close(out, base_out, atol=0.0, rtol=0.0)
    torch.testing.assert_close(conv, base_conv, atol=0.0, rtol=0.0)
    torch.testing.assert_close(rec, base_rec, atol=0.0, rtol=0.0)


def test_mixed_spec_fused_env_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_ROCM_KDA_MIXED_SPEC_FUSED", raising=False)
    assert mixed_spec_fused_enabled() is True
    monkeypatch.setenv("VLLM_ROCM_KDA_MIXED_SPEC_FUSED", "0")
    assert mixed_spec_fused_enabled() is False
    monkeypatch.setenv("VLLM_ROCM_KDA_MIXED_SPEC_FUSED", "false")
    assert mixed_spec_fused_enabled() is False
    monkeypatch.setenv("VLLM_ROCM_KDA_MIXED_SPEC_FUSED", "1")
    assert mixed_spec_fused_enabled() is True
    monkeypatch.setenv("VLLM_ROCM_KDA_MIXED_SPEC_FUSED", "TRUE")
    assert mixed_spec_fused_enabled() is True


# ---------------------------------------------------------------------------
# 4. NVIDIA dcp_q_replicate / latency_specialized weight-sharding invariant
# ---------------------------------------------------------------------------


def test_nvidia_kimi_k3_mla_and_dsa_preserve_tp_sharded_q_b_proj() -> None:
    """Veto guard for 0rz/vllm#361: NVIDIA specialized_decode (PreparedMla,
    QueryStage, drafter/attention.py, PrefetchController) requires TP-sharded
    ColumnParallelLinear q_b_proj weights ([num_local_heads * 192, 1536])."""
    repo_root = Path(__file__).resolve().parents[3]
    for rel in (
        "vllm/models/kimi_k3/nvidia/mla.py",
        "vllm/models/kimi_k3/nvidia/dsa.py",
    ):
        src = (repo_root / rel).read_text()
        assert "DCPGroupColumnParallelLinear" not in src, (
            f"{rel} must not use DCPGroupColumnParallelLinear without "
            "updating latency_specialized q_b_proj slicing & prefetch."
        )
        tree = ast.parse(src)
        q_b_calls = [
            node.value.func.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Attribute) and t.attr == "q_b_proj"
                for t in node.targets
            )
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
        ]
        assert q_b_calls == ["ColumnParallelLinear"], (
            f"Expected TP-sharded ColumnParallelLinear q_b_proj in {rel}, "
            f"got {q_b_calls}"
        )


# ---------------------------------------------------------------------------
# 5. amd_kernels kda_decode_fb_gate_spec 16-byte scalar-load tail padding
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cols", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("n_seq", [1, 25, 51, 64])
def test_pad_spec_state_indices_covers_vec4_tail(cols: int, n_seq: int) -> None:
    """Every (n_seq, cols) must have enough backing storage for vec_width=4
    scalar loads on the final sequence, and already-padded buffers are zero-copy."""
    raw = torch.arange(n_seq * cols, dtype=torch.int32).reshape(n_seq, cols)
    padded = akr_kda.pad_spec_state_indices(raw)
    assert padded.shape == (n_seq, cols)
    assert padded.stride() == (cols, 1)
    torch.testing.assert_close(padded, raw)

    need_bytes = (
        padded.storage_offset()
        + (n_seq - 1) * padded.stride(0)
        + ((cols + 3) // 4) * 4
    ) * padded.element_size()
    assert padded.untyped_storage().nbytes() >= need_bytes

    if cols % 4 == 0:
        assert padded.data_ptr() == raw.data_ptr()
    else:
        assert padded.data_ptr() != raw.data_ptr()
        # Second call (e.g. akr_kda.run after KimiK3ROCmKDAMetadataBuilder.build)
        # must be an O(1) zero-copy no-op.
        again = akr_kda.pad_spec_state_indices(padded, n_seq)
        assert again.data_ptr() == padded.data_ptr()


def test_pad_spec_state_indices_preserves_strided_slice_when_headroom_exists() -> None:
    """Pure spec-decode slices from a wider block table need no copy."""
    block_table = torch.arange(64 * 16, dtype=torch.int32).reshape(64, 16)
    sliced = block_table[:51, :5]
    out = akr_kda.pad_spec_state_indices(sliced, 51)
    assert out.data_ptr() == sliced.data_ptr()
    assert out.shape == (51, 5)

