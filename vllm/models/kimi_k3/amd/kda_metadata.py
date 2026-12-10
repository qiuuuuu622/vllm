# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm Kimi-K3 specialization of GDN attention metadata.

The request classification and cudagraph staging intentionally mirror
`GDNAttentionMetadataBuilder`. Only the FLA chunk metadata is built
differently on device rather than on the host.
"""

import os
from dataclasses import dataclass, field, fields, replace
from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.model_executor.layers.mamba.checkpoint import (
    MambaPrefillCheckpointMetadata,
)
from vllm.models.kimi_k3.amd import akr_kda, akr_kda_prefill
from vllm.models.kimi_k3.amd.kda_recoverssm import (
    ROCmDeferredStepCommit,
    ROCmKDADeferredCommitContext,
    ROCmKDARecoverSSMDeferred,
    compute_eager_boundary_mask,
)
from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import next_power_of_2
from vllm.utils.torch_utils import PIN_MEMORY, async_tensor_h2d
from vllm.v1.attention.backend import max_decode_query_len
from vllm.v1.attention.backends.gdn_attn import (
    GDNAttentionBackend,
    GDNAttentionMetadata,
    GDNAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.recoverssm_metadata import (
    RecoverSSMMetadata,
    RecoverSSMPostprocessMetadata,
)
from vllm.v1.attention.backends.utils import CommonAttentionMetadata
from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec

_BLOCK_T = 256
_MIN_BLOCK_N = 128

# block_m of the fused prefill conv1d in kda.py; shared GDN builder prebuilds only 8
PREFILL_CONV_BLOCK_M = 128


@triton.jit(do_not_specialize=["N"])
def _chunk_metadata_kernel(
    cu_seqlens,
    chunk_indices,
    chunk_offsets,
    N,
    BT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    i_n = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    is_seq = offs_n < N
    bos = tl.load(cu_seqlens + offs_n, mask=is_seq, other=0).to(tl.int32)
    eos = tl.load(cu_seqlens + offs_n + 1, mask=is_seq, other=0).to(tl.int32)
    nt = tl.where(is_seq, tl.cdiv(eos - bos, BT), 0)

    base = tl.sum(tl.where(offs_n < i_n, nt, 0))
    num_chunks = tl.sum(tl.where(offs_n == i_n, nt, 0))

    tl.store(chunk_offsets + i_n, base)
    if i_n == 0:
        tl.store(chunk_offsets + N, tl.sum(nt))

    for t0 in range(0, num_chunks, BLOCK_T):
        offs_t = t0 + tl.arange(0, BLOCK_T)
        mask_t = offs_t < num_chunks
        row = (base + offs_t) * 2
        tl.store(chunk_indices + row, tl.full([BLOCK_T], i_n, tl.int32), mask=mask_t)
        tl.store(chunk_indices + row + 1, offs_t.to(tl.int32), mask=mask_t)


def prepare_chunk_metadata_device(
    cu_seqlens: torch.Tensor,
    cu_seqlens_cpu: torch.Tensor,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build FLA chunk metadata on device, with no host<->device transfer."""
    num_seqs = cu_seqlens_cpu.numel() - 1
    seq_lens = cu_seqlens_cpu[1:] - cu_seqlens_cpu[:-1]
    num_chunks = int(((seq_lens + chunk_size - 1) // chunk_size).sum())

    chunk_indices = torch.empty(
        num_chunks, 2, dtype=cu_seqlens.dtype, device=cu_seqlens.device
    )
    chunk_offsets = torch.empty(
        num_seqs + 1, dtype=torch.int64, device=cu_seqlens.device
    )
    _chunk_metadata_kernel[(num_seqs,)](
        cu_seqlens,
        chunk_indices,
        chunk_offsets,
        num_seqs,
        BT=chunk_size,
        BLOCK_N=max(_MIN_BLOCK_N, next_power_of_2(num_seqs + 1)),
        BLOCK_T=_BLOCK_T,
        num_warps=4,
    )
    return chunk_indices, chunk_offsets


def _to_device(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    if PIN_MEMORY:
        t = t.pin_memory()
    return t.to(device, non_blocking=True)


def build_conv1d_chunk_schedule(
    query_start_loc_cpu: torch.Tensor, block_m: int, device: torch.device
) -> dict[str, int | torch.Tensor]:
    """Host-built AITER conv1d chunk schedule: no D2H sync, own buffers."""
    assert query_start_loc_cpu.device.type == "cpu"
    nums = (-(-query_start_loc_cpu.diff() // block_m)).to(torch.int64)
    tot = int(nums.sum())
    batch_ptr = torch.repeat_interleave(
        torch.arange(nums.numel(), dtype=torch.int32), nums
    )
    starts = torch.repeat_interleave(nums.cumsum(0) - nums, nums)
    token_chunk_offset_ptr = (torch.arange(tot, dtype=torch.int64) - starts).to(
        torch.int32
    )
    return {
        "tot": tot,
        "batch_ptr": _to_device(batch_ptr, device),
        "token_chunk_offset_ptr": _to_device(token_chunk_offset_ptr, device),
    }


def _adaptive_verification_enabled(vllm_config: VllmConfig) -> bool:
    speculative_config = vllm_config.speculative_config
    return speculative_config is not None and bool(
        getattr(speculative_config, "enable_adaptive_verification", False)
    )


def mixed_spec_fused_enabled() -> bool:
    """Whether fused spec-decode is enabled on contiguous mixed batches.

    Controlled by ``VLLM_ROCM_KDA_MIXED_SPEC_FUSED`` (default ``1``); set to
    ``0`` for silicon A/B against the stock ``index_select`` unfused path.
    """
    return os.environ.get("VLLM_ROCM_KDA_MIXED_SPEC_FUSED", "1").strip().lower() in (
        "1",
        "true",
    )


def attach_contiguous_spec_slices(
    attn_metadata: GDNAttentionMetadata,
    query_start_loc_cpu: torch.Tensor,
    *,
    adaptive_verification: bool = False,
) -> None:
    """Detect contiguous spec / non-spec token partitions on CPU (no GPU sync).

    Sets ``spec_token_start`` and ``non_spec_token_start`` on ``attn_metadata``
    when a mixed batch places all active spec-decode tokens in one contiguous
    slice and all active non-spec tokens in the complementary contiguous slice
    of ``[0, num_actual_tokens)``. Otherwise both stay ``None`` so the layer
    falls back to ``index_select`` / ``index_copy_``.
    """
    attn_metadata.spec_token_start = None  # type: ignore[attr-defined]
    attn_metadata.non_spec_token_start = None  # type: ignore[attr-defined]

    if (
        adaptive_verification
        or attn_metadata.spec_sequence_masks_cpu is None
        or attn_metadata.num_spec_decodes <= 0
        or (attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0)
    ):
        return

    num_spec_tokens = attn_metadata.num_spec_decode_tokens
    num_non_spec_tokens = (
        attn_metadata.num_prefill_tokens + attn_metadata.num_decode_tokens
    )
    total_query_tokens = int(query_start_loc_cpu[-1].item())
    if (
        num_spec_tokens <= 0
        or num_non_spec_tokens <= 0
        or num_spec_tokens + num_non_spec_tokens != total_query_tokens
        or total_query_tokens != attn_metadata.num_actual_tokens
    ):
        return

    query_lens_cpu = query_start_loc_cpu.diff()
    spec_mask_cpu = attn_metadata.spec_sequence_masks_cpu
    if spec_mask_cpu.numel() != query_lens_cpu.numel():
        return
    # Require every speculative request to carry at least one token so
    # spec_query_start_loc has no zero-length entries in fused spec kernels.
    if bool(torch.any(query_lens_cpu[spec_mask_cpu] <= 0)):
        return

    active_spec_mask = spec_mask_cpu[query_lens_cpu > 0]
    if active_spec_mask.numel() < 2:
        return
    if int((active_spec_mask[1:] != active_spec_mask[:-1]).sum().item()) != 1:
        return

    spec_first = bool(active_spec_mask[0].item())
    attn_metadata.spec_token_start = 0 if spec_first else num_non_spec_tokens  # type: ignore[attr-defined]
    attn_metadata.non_spec_token_start = num_spec_tokens if spec_first else 0  # type: ignore[attr-defined]


@dataclass(slots=True)
class ROCmKDARecoverSSMAlignMetadata:
    block_table: torch.Tensor
    num_computed_tokens: torch.Tensor
    block_size: int


@dataclass(slots=True)
class ROCmKDARecoverSSMCommitMetadata:
    state_indices: torch.Tensor
    query_start_loc: torch.Tensor
    request_indices: torch.Tensor | None
    align: ROCmKDARecoverSSMAlignMetadata | None


@dataclass
class KimiK3ROCmKDAMetadata(GDNAttentionMetadata, RecoverSSMMetadata):
    spec_token_start: int | None = None
    non_spec_token_start: int | None = None
    recoverssm_commit: ROCmKDARecoverSSMCommitMetadata | None = None
    recoverssm_context: Any = field(default=None, repr=False, compare=False)
    recoverssm_deferred: ROCmKDARecoverSSMDeferred | None = field(
        default=None, repr=False, compare=False
    )
    recoverssm_non_spec_deferred: ROCmKDARecoverSSMDeferred | None = field(
        default=None, repr=False, compare=False
    )

    def commit_recoverssm_state(
        self, num_accepted_tokens: torch.Tensor
    ) -> RecoverSSMPostprocessMetadata | None:
        commit = self.recoverssm_commit
        if commit is None:
            return None
        context = self.recoverssm_context
        assert context is not None
        align = commit.align
        context.commit(
            num_accepted_tokens,
            commit.state_indices[: self.num_spec_decodes, 0],
            commit.query_start_loc[: self.num_spec_decodes + 1],
            request_indices=commit.request_indices,
            block_table=align.block_table if align is not None else None,
            num_computed_tokens=(
                align.num_computed_tokens if align is not None else None
            ),
            mamba_block_size=align.block_size if align is not None else None,
        )
        if align is None:
            return None
        return RecoverSSMPostprocessMetadata(
            num_spec_decodes=self.num_spec_decodes,
            request_indices=commit.request_indices,
            block_table=align.block_table,
            num_computed_tokens=align.num_computed_tokens,
            block_size=align.block_size,
        )


def _upgrade_to_rocm_metadata(
    base: GDNAttentionMetadata,
    *,
    recoverssm_commit: ROCmKDARecoverSSMCommitMetadata | None,
    recoverssm_context: Any,
    recoverssm_deferred: ROCmKDARecoverSSMDeferred | None,
    recoverssm_non_spec_deferred: ROCmKDARecoverSSMDeferred | None,
) -> KimiK3ROCmKDAMetadata:
    kwargs = {f.name: getattr(base, f.name) for f in fields(GDNAttentionMetadata)}
    return KimiK3ROCmKDAMetadata(
        **kwargs,
        recoverssm_commit=recoverssm_commit,
        recoverssm_context=recoverssm_context,
        recoverssm_deferred=recoverssm_deferred,
        recoverssm_non_spec_deferred=recoverssm_non_spec_deferred,
    )


class KimiK3ROCmKDAMetadataBuilder(GDNAttentionMetadataBuilder):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.use_recoverssm: bool = self.vllm_config.cache_config.use_kda_recoverssm
        self.spec_state_slots: int = 1 if self.use_recoverssm else self.num_spec + 1
        self.recoverssm_context: ROCmKDADeferredCommitContext | None = None
        self.recoverssm_pending: torch.Tensor | None = None
        self.recoverssm_request_slots: torch.Tensor | None = None
        self.recoverssm_num_accepted_tokens: torch.Tensor | None = None
        self.recoverssm_record_rows: torch.Tensor | None = None
        self.recoverssm_non_spec_record_rows: torch.Tensor | None = None
        cols = self.spec_state_slots
        if cols > 0:
            extra_rows = (3 + cols - 1) // cols
            self.spec_state_indices_tensor = torch.empty(
                (self.decode_cudagraph_max_bs + extra_rows, cols),
                dtype=self.spec_state_indices_tensor.dtype,
                device=self.spec_state_indices_tensor.device,
            )[: self.decode_cudagraph_max_bs]
        if self.use_recoverssm:
            cap = max(
                self.decode_cudagraph_max_bs,
                self.vllm_config.scheduler_config.max_num_seqs,
            )
            dev = self.spec_state_indices_tensor.device
            self.recoverssm_num_accepted_tokens = torch.ones(
                cap, dtype=torch.int32, device=dev
            )
            self.recoverssm_record_rows = torch.full(
                (cap,), -1, dtype=torch.int32, device=dev
            )
            self.recoverssm_non_spec_record_rows = torch.full(
                (cap,), -1, dtype=torch.int32, device=dev
            )

    def _get_recoverssm_context(self) -> ROCmKDADeferredCommitContext:
        forward_context = self.vllm_config.compilation_config.static_forward_context
        layers = [forward_context[layer_name] for layer_name in self.layer_names]
        context = self.recoverssm_context
        if (
            context is not None
            and layers
            and context.checkpoints[0].data_ptr() == layers[0].kv_cache[1].data_ptr()
        ):
            return context
        context = ROCmKDADeferredCommitContext.create(
            layers,
            spec_query_len=1 + self.vllm_config.num_speculative_tokens,
            max_num_reqs=self.vllm_config.scheduler_config.max_num_seqs,
        )
        self.recoverssm_context = context
        return context

    def _effective_recoverssm_draft_tokens(
        self,
        m: CommonAttentionMetadata,
        num_decode_draft_tokens_cpu: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if not self.use_spec_decode or num_decode_draft_tokens_cpu is None:
            return num_decode_draft_tokens_cpu
        query_lens_cpu = m.query_start_loc_cpu.diff()
        spec_masks = num_decode_draft_tokens_cpu >= 0
        if m.is_prefilling is not None:
            assert m.is_prefilling.device.type == "cpu"
            spec_masks |= (~m.is_prefilling) & (query_lens_cpu > 0)
        spec_masks &= query_lens_cpu <= self.num_spec + 1
        if bool(torch.any(query_lens_cpu[spec_masks] > self.num_spec + 1).item()):
            raise ValueError(
                "KDA RecoverSSM speculative decode query length exceeds "
                f"its activation capacity ({self.num_spec + 1})"
            )
        promoted = spec_masks & (num_decode_draft_tokens_cpu < 0)
        demoted = (~spec_masks) & (num_decode_draft_tokens_cpu >= 0)
        if not (bool(promoted.any()) or bool(demoted.any())):
            return num_decode_draft_tokens_cpu
        out = num_decode_draft_tokens_cpu.clone()
        out[promoted] = 0
        out[demoted] = -1
        return out

    def _build_deferred(
        self,
        m: CommonAttentionMetadata,
        context: ROCmKDADeferredCommitContext,
        num_spec_decodes: int,
        spec_request_indices: torch.Tensor | None,
        spec_sequence_masks_cpu: torch.Tensor | None,
        state_indices: torch.Tensor,
    ) -> ROCmKDARecoverSSMDeferred:
        pending = self.recoverssm_pending
        rows = self.recoverssm_record_rows
        assert pending is not None and rows is not None
        slots = self.recoverssm_request_slots
        live = 0
        if slots is not None:
            if spec_request_indices is not None:
                slots = slots[spec_request_indices.to(torch.int64)]
            live = min(num_spec_decodes, slots.shape[0])
            rows[:live].copy_(slots[:live], non_blocking=True)
        rows[live : max(m.num_reqs, num_spec_decodes)].fill_(-1)
        eager: torch.Tensor | None = None
        eager_rows: torch.Tensor | None = None
        if self.vllm_config.cache_config.enable_prefix_caching:
            assert isinstance(self.kv_cache_spec, MambaSpec)
            query_lens_cpu = m.query_start_loc_cpu.diff()
            if spec_sequence_masks_cpu is not None:
                spec_rows = spec_sequence_masks_cpu.nonzero(as_tuple=True)[0]
            else:
                spec_rows = torch.arange(num_spec_decodes, dtype=torch.int64)
            max_in_flight_steps = max(
                getattr(self.vllm_config, "max_concurrent_batches", 2) - 1, 0
            )
            near = compute_eager_boundary_mask(
                m.seq_lens_cpu_upper_bound,
                query_lens_cpu,
                spec_rows,
                self.kv_cache_spec.block_size,
                self.num_spec,
                max_in_flight_steps=max_in_flight_steps,
                adaptive_verification=_adaptive_verification_enabled(self.vllm_config),
            )
            if bool(near.any()):
                eager = async_tensor_h2d(
                    near.to(torch.int32), device=state_indices.device
                )
                if not bool(near.all()):
                    eager_rows = async_tensor_h2d(
                        near.nonzero(as_tuple=True)[0].to(torch.int32),
                        device=state_indices.device,
                    )
        return ROCmKDARecoverSSMDeferred(
            record_rows=rows,
            pending=pending,
            eager=eager,
            eager_rows=eager_rows,
            context=context,
            state_indices=state_indices[:num_spec_decodes],
        )

    def _build_non_spec_deferred(
        self,
        m: CommonAttentionMetadata,
        spec_sequence_masks_cpu: torch.Tensor | None,
        non_spec_state_indices: torch.Tensor,
    ) -> ROCmKDARecoverSSMDeferred | None:
        pending = self.recoverssm_pending
        slots = self.recoverssm_request_slots
        rows = self.recoverssm_non_spec_record_rows
        # Before any speculative step has constructed a commit context (including
        # memory-profiling dummy runs before real KV cache binding), no request
        # can have pending deferred replay records.
        if (
            pending is None
            or slots is None
            or rows is None
            or self.recoverssm_context is None
        ):
            return None
        total = non_spec_state_indices.shape[0]
        if total == 0:
            return None
        if spec_sequence_masks_cpu is not None:
            ns_rows = (~spec_sequence_masks_cpu).nonzero(as_tuple=True)[0]
            rows[:total].fill_(-1)
            valid = ns_rows < slots.shape[0]
            if bool(valid.any()):
                valid_pos = async_tensor_h2d(
                    valid.nonzero(as_tuple=True)[0],
                    dtype=torch.int64,
                    device=rows.device,
                )
                valid_ns = async_tensor_h2d(
                    ns_rows[valid], dtype=torch.int64, device=rows.device
                )
                rows.index_copy_(
                    0, valid_pos, slots.index_select(0, valid_ns).to(rows.dtype)
                )
        else:
            live = min(total, slots.shape[0])
            rows[:live].copy_(slots[:live], non_blocking=True)
            if live < total:
                rows[live:total].fill_(-1)
        return ROCmKDARecoverSSMDeferred(
            record_rows=rows,
            pending=pending,
            eager=None,
            context=self._get_recoverssm_context(),
            state_indices=non_spec_state_indices,
        )

    @classmethod
    def get_varlen_cudagraph_max_query_len(
        cls: type["KimiK3ROCmKDAMetadataBuilder"],
        vllm_config: VllmConfig,
        kv_cache_spec: KVCacheSpec,
    ) -> int | None:
        if not _adaptive_verification_enabled(vllm_config):
            return None
        return max_decode_query_len(vllm_config)

    def build(  # type: ignore[override]
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        fast_build: bool = False,
    ) -> GDNAttentionMetadata:
        super_common = common_attn_metadata
        super_accepted = num_accepted_tokens
        effective_draft_tokens_cpu = num_decode_draft_tokens_cpu
        if self.use_recoverssm:
            effective_draft_tokens_cpu = self._effective_recoverssm_draft_tokens(
                common_attn_metadata, num_decode_draft_tokens_cpu
            )
            if (
                not self.vllm_config.cache_config.enable_prefix_caching
                and common_attn_metadata.block_table_tensor.shape[1] > 1
            ):
                super_common = common_attn_metadata.replace(
                    block_table_tensor=common_attn_metadata.block_table_tensor[:, :1]
                )
            elif (
                self.vllm_config.cache_config.enable_prefix_caching
                and getattr(self, "mamba_aligned_state_indices", None) is None
                and effective_draft_tokens_cpu is not None
            ):
                # Under RecoverSSM + prefix caching, verify rows run in their
                # pre-step block ``num_computed // block_size`` (matching
                # KimiK3ModelState.preprocess_state) instead of pre-copying
                # speculatively into ``(seq_len - 1) // block_size`` before a
                # boundary is actually accepted. Passing ``num_computed + 1``
                # yields ``((num_computed + 1) - 1) // B == num_computed // B``
                # in ``mamba_get_block_table_tensor`` while preserving the
                # cached true ``num_computed_tokens`` for prefill / commit.
                spec_masks_cpu = effective_draft_tokens_cpu >= 0
                if bool(spec_masks_cpu.any()):
                    num_computed_tokens = (
                        common_attn_metadata.compute_num_computed_tokens()
                    )
                    pre_step_seq_lens = num_computed_tokens.clamp(min=0) + 1
                    query_lens_cpu = common_attn_metadata.query_start_loc_cpu.diff()
                    has_active_non_spec = bool(
                        ((~spec_masks_cpu) & (query_lens_cpu > 0)).any()
                    )
                    if has_active_non_spec:
                        spec_mask_gpu = async_tensor_h2d(
                            spec_masks_cpu,
                            device=common_attn_metadata.seq_lens.device,
                        )
                        slot_seq_lens = torch.where(
                            spec_mask_gpu,
                            pre_step_seq_lens,
                            common_attn_metadata.seq_lens,
                        )
                    else:
                        slot_seq_lens = pre_step_seq_lens
                    super_common = super_common.replace(
                        seq_lens=slot_seq_lens,
                        _num_computed_tokens_cache=num_computed_tokens,
                    )
            if num_accepted_tokens is not None:
                assert self.recoverssm_num_accepted_tokens is not None
                super_accepted = self.recoverssm_num_accepted_tokens[
                    : common_attn_metadata.num_reqs
                ]
        attn_metadata = super().build(
            common_prefix_len,
            super_common,
            super_accepted,
            effective_draft_tokens_cpu,
            fast_build,
        )
        if attn_metadata.nums_dict is not None:
            # Same non-spec query_start_loc the base builder schedules over.
            query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu
            if attn_metadata.spec_sequence_masks_cpu is not None:
                query_lens_cpu = query_start_loc_cpu.diff()[
                    ~attn_metadata.spec_sequence_masks_cpu
                ]
                query_start_loc_cpu = torch.zeros(
                    query_lens_cpu.numel() + 1, dtype=torch.int32
                )
                torch.cumsum(query_lens_cpu, dim=0, out=query_start_loc_cpu[1:])
            attn_metadata.nums_dict[PREFILL_CONV_BLOCK_M] = build_conv1d_chunk_schedule(
                query_start_loc_cpu,
                PREFILL_CONV_BLOCK_M,
                common_attn_metadata.query_start_loc.device,
            )
        if (
            attn_metadata.uniform_spec_sequence_length is not None
            and _adaptive_verification_enabled(self.vllm_config)
        ):
            attn_metadata = replace(attn_metadata, uniform_spec_sequence_length=None)
        if attn_metadata.checkpoint is not None:
            # The shared builder keys checkpoint rows on every request; the ROCm
            # prefill path indexes them by prefill_query_start_loc, so rebuild with
            # those rows.
            attn_metadata = replace(
                attn_metadata,
                checkpoint=self._build_checkpoint_metadata(
                    common_attn_metadata, attn_metadata, effective_draft_tokens_cpu
                ),
            )
        if self.use_recoverssm:
            recoverssm_commit: ROCmKDARecoverSSMCommitMetadata | None = None
            recoverssm_context: Any = None
            recoverssm_deferred: ROCmKDARecoverSSMDeferred | None = None
            recoverssm_non_spec_deferred: ROCmKDARecoverSSMDeferred | None = None
            if attn_metadata.num_spec_decodes > 0:
                assert attn_metadata.spec_state_indices_tensor is not None
                assert attn_metadata.spec_query_start_loc is not None
                spec_request_indices: torch.Tensor | None = None
                if attn_metadata.num_prefills > 0 or attn_metadata.num_decodes > 0:
                    assert attn_metadata.spec_sequence_masks_cpu is not None
                    spec_request_indices = async_tensor_h2d(
                        attn_metadata.spec_sequence_masks_cpu.nonzero(as_tuple=True)[0],
                        dtype=torch.int32,
                        device=common_attn_metadata.query_start_loc.device,
                    )
                align: ROCmKDARecoverSSMAlignMetadata | None = None
                if self.vllm_config.cache_config.enable_prefix_caching:
                    assert isinstance(self.kv_cache_spec, MambaSpec)
                    align = ROCmKDARecoverSSMAlignMetadata(
                        block_table=common_attn_metadata.block_table_tensor,
                        num_computed_tokens=(
                            common_attn_metadata.compute_num_computed_tokens()
                        ),
                        block_size=self.kv_cache_spec.block_size,
                    )
                recoverssm_commit = ROCmKDARecoverSSMCommitMetadata(
                    state_indices=attn_metadata.spec_state_indices_tensor,
                    query_start_loc=attn_metadata.spec_query_start_loc,
                    request_indices=spec_request_indices,
                    align=align,
                )
                context = self._get_recoverssm_context()
                if self.recoverssm_pending is not None:
                    recoverssm_deferred = self._build_deferred(
                        common_attn_metadata,
                        context,
                        attn_metadata.num_spec_decodes,
                        spec_request_indices,
                        attn_metadata.spec_sequence_masks_cpu,
                        attn_metadata.spec_state_indices_tensor[:, 0],
                    )
                    recoverssm_context = ROCmDeferredStepCommit(
                        context, recoverssm_deferred
                    )
                else:
                    recoverssm_context = context
            if (
                attn_metadata.num_prefills > 0 or attn_metadata.num_decodes > 0
            ) and attn_metadata.non_spec_state_indices_tensor is not None:
                recoverssm_non_spec_deferred = self._build_non_spec_deferred(
                    common_attn_metadata,
                    attn_metadata.spec_sequence_masks_cpu,
                    attn_metadata.non_spec_state_indices_tensor,
                )
            attn_metadata = _upgrade_to_rocm_metadata(
                attn_metadata,
                recoverssm_commit=recoverssm_commit,
                recoverssm_context=recoverssm_context,
                recoverssm_deferred=recoverssm_deferred,
                recoverssm_non_spec_deferred=recoverssm_non_spec_deferred,
            )
        akr_kda_prefill.attach_chunk_counts(
            attn_metadata, common_attn_metadata.query_start_loc_cpu
        )
        attach_contiguous_spec_slices(
            attn_metadata,
            common_attn_metadata.query_start_loc_cpu,
            adaptive_verification=_adaptive_verification_enabled(self.vllm_config),
        )
        if (
            not self.use_recoverssm
            and attn_metadata.spec_state_indices_tensor is not None
            and attn_metadata.num_spec_decodes > 0
        ):
            attn_metadata.spec_state_indices_tensor = akr_kda.pad_spec_state_indices(
                attn_metadata.spec_state_indices_tensor
            )
        return attn_metadata

    def _build_checkpoint_metadata(
        self,
        m: CommonAttentionMetadata,
        attn_metadata: GDNAttentionMetadata,
        num_decode_draft_tokens_cpu: torch.Tensor | None,
    ) -> MambaPrefillCheckpointMetadata | None:
        if attn_metadata.num_prefills == 0:
            return None
        # request_rows must line up with prefill_query_start_loc, either the
        # prefill tail of a decode-first batch, or every non-spec row
        # including padding
        num_decodes = attn_metadata.num_decodes
        request_rows = list(
            range(num_decodes, num_decodes + attn_metadata.num_prefills)
        )
        if attn_metadata.spec_sequence_masks is not None:
            assert num_decode_draft_tokens_cpu is not None
            request_rows = (
                (num_decode_draft_tokens_cpu < 0).nonzero().flatten().tolist()
            )
        return self.checkpoint_builder.build(m, request_rows)

    def _build_chunk_metadata(
        self,
        prefill_query_start_loc: torch.Tensor,
        prefill_query_start_loc_cpu: torch.Tensor,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return prepare_chunk_metadata_device(
            prefill_query_start_loc,
            prefill_query_start_loc_cpu,
            FLA_CHUNK_SIZE,
        )


class KimiK3ROCmKDABackend(GDNAttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "KIMI_K3_KDA_ROCM"

    @staticmethod
    def get_builder_cls() -> type[KimiK3ROCmKDAMetadataBuilder]:
        return KimiK3ROCmKDAMetadataBuilder

    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        return True
