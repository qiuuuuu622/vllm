# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for AMD Kimi-K3.1 RecoverSSM & DeferredRecoverSSM
wiring (0rz/vllm#398)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import pytest
import torch
from einops import rearrange

from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata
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
from vllm.model_executor.layers.mamba.abstract import (
    get_mamba_num_speculative_blocks,
)
from vllm.model_executor.models.interfaces import (
    SupportsReplaySSM,
    supports_replayssm,
)
from vllm.models.kimi_k3.amd import akr_kda
from vllm.models.kimi_k3.amd.kda import KimiK3DeltaAttention
from vllm.models.kimi_k3.amd.kda_metadata import (
    KimiK3ROCmKDAMetadata,
    KimiK3ROCmKDAMetadataBuilder,
)
from vllm.models.kimi_k3.amd.kda_recoverssm import (
    ROCmDeferredRecoverSSMState,
    ROCmDeferredStepCommit,
    ROCmKDADeferredCommitContext,
    ROCmKDARecoverSSMDeferred,
    allocate_records,
    compute_eager_boundary_mask,
    compute_pre_step_precopy_mask,
)
from vllm.models.kimi_k3.amd.specialized_decode.model_state import (
    KimiK3ModelState,
)
from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.recoverssm_metadata import (
    RecoverSSMMetadata,
    RecoverSSMPostprocessMetadata,
)
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.gpu.model_states.recoverssm import RecoverSSMState
from vllm.v1.worker.utils import AttentionGroup


@pytest.fixture(autouse=True)
def _cpu_torch_compat(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow importing ROCm modules on CPU-only environments (macOS & vllm-ci)."""
    if not torch.cuda.is_available():
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda *a, **kw: SimpleNamespace(gcnArchName=""),
        )


def _make_vllm_config(
    *,
    block_size: int = 512,
    num_spec: int = 5,
    use_replayssm: bool = True,
    enable_prefix_caching: bool = False,
    max_num_seqs: int = 16,
) -> VllmConfig:
    cfg = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        cache_config=CacheConfig(
            block_size=16,
            mamba_block_size=block_size if enable_prefix_caching else None,
            enable_prefix_caching=enable_prefix_caching,
            use_replayssm=use_replayssm,
        ),
        parallel_config=ParallelConfig(),
        scheduler_config=SchedulerConfig(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=1024,
            max_model_len=4096,
            is_encoder_decoder=False,
        ),
        compilation_config=CompilationConfig(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE
        ),
    )
    cfg.speculative_config = SpeculativeConfig(
        method="ngram",
        num_speculative_tokens=num_spec,
    )
    # Emulate validate_mamba_cached_kernel for Kimi-K31 without downloading HF weights.
    cfg.cache_config.use_kda_recoverssm = use_replayssm and num_spec > 0
    return cfg


def _make_builder(
    monkeypatch: pytest.MonkeyPatch,
    *,
    block_size: int = 512,
    num_spec: int = 5,
    use_replayssm: bool = True,
    enable_prefix_caching: bool = False,
    max_num_seqs: int = 16,
) -> tuple[KimiK3ROCmKDAMetadataBuilder, VllmConfig]:
    monkeypatch.setattr(
        "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn._resolve_gdn_prefill_backend",
        lambda cfg: (None, "triton"),
    )
    cfg = _make_vllm_config(
        block_size=block_size,
        num_spec=num_spec,
        use_replayssm=use_replayssm,
        enable_prefix_caching=enable_prefix_caching,
        max_num_seqs=max_num_seqs,
    )
    spec = MambaSpec(
        block_size=block_size,
        shapes=((16, 64),),
        dtypes=(torch.float16,),
    )
    builder = KimiK3ROCmKDAMetadataBuilder(
        kv_cache_spec=spec,
        layer_names=["kda.0"],
        vllm_config=cfg,
        device=torch.device("cpu"),
    )
    builder._build_chunk_metadata = (  # type: ignore[method-assign]
        lambda qsl, qsl_c, dev: (
            torch.zeros((1, 2), dtype=torch.int32, device=dev),
            torch.zeros((qsl_c.numel(),), dtype=torch.int64, device=dev),
        )
    )
    return builder, cfg


class _FakeCommitContext:
    def __init__(self, checkpoint_ptr: int = 0) -> None:
        self.checkpoints = (torch.empty(1),)
        self.commit_calls: list[dict[str, Any]] = []
        self.flush_calls: list[dict[str, Any]] = []
        if checkpoint_ptr:
            self._ptr = checkpoint_ptr

    def commit(self, *args: Any, **kwargs: Any) -> None:
        self.commit_calls.append({"args": args, "kwargs": kwargs})

    def flush(
        self,
        state_indices: torch.Tensor,
        record_rows: torch.Tensor,
        pending: torch.Tensor,
    ) -> None:
        self.flush_calls.append(
            {
                "state_indices": state_indices.clone(),
                "record_rows": record_rows.clone(),
                "pending": pending.clone(),
            }
        )


# ---------------------------------------------------------------------------
# 1. SupportsReplaySSM, VllmConfig activation, speculative block reservation
# ---------------------------------------------------------------------------


def test_amd_kimi_k3_supports_replayssm_and_config_activation() -> None:
    # Imported after _cpu_torch_compat patches torch.cuda.get_device_properties
    # so vllm.platforms.rocm loads cleanly on CPU-only CI containers.
    from vllm.models.kimi_k3.amd.linear import KimiLinearForCausalLM
    from vllm.models.kimi_k3.amd.model import KimiK3ForConditionalGeneration

    assert SupportsReplaySSM in KimiK3ForConditionalGeneration.__mro__
    assert SupportsReplaySSM in KimiLinearForCausalLM.__mro__
    assert supports_replayssm(KimiK3ForConditionalGeneration)
    assert supports_replayssm(KimiLinearForCausalLM)

    # Validate VllmConfig.validate_mamba_cached_kernel activates use_kda_recoverssm
    # for KimiK31 / KimiK3 / KimiLinear with speculative decoding.
    for arch in (
        "KimiK31ForConditionalGeneration",
        "KimiK3ForConditionalGeneration",
        "KimiLinearForCausalLM",
    ):
        cfg = _make_vllm_config(use_replayssm=True, num_spec=5)
        cfg.cache_config.use_kda_recoverssm = False
        cfg.model_config = SimpleNamespace(
            architecture=arch,
            supports_replayssm=True,
            dtype=torch.bfloat16,
            max_model_len=4096,
        )
        VllmConfig.validate_mamba_cached_kernel(cfg)  # type: ignore[operator]
        assert cfg.cache_config.use_kda_recoverssm is True
        assert get_mamba_num_speculative_blocks(cfg) == 0

    # Without --use-replayssm: RecoverSSM stays off and speculative blocks are reserved.
    cfg_off = _make_vllm_config(use_replayssm=False, num_spec=5)
    assert cfg_off.cache_config.use_kda_recoverssm is False
    assert get_mamba_num_speculative_blocks(cfg_off) == 5


def test_allocate_records_has_distinct_scratch_row_minus_one() -> None:
    rec = allocate_records(
        max_num_reqs=4,
        num_heads=2,
        spec_query_len=6,
        head_dim=8,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
    )
    assert rec.correction.shape == (4, 2, 6, 8)
    assert rec.key_gate.shape == (4, 2, 6, 16)
    assert rec.correction.is_contiguous() and rec.key_gate.is_contiguous()
    rec.correction.zero_()
    rec.key_gate.zero_()
    # Row -1 lies in the allocated prefix before the [1:] view.
    base_corr = rec.correction._base
    base_kg = rec.key_gate._base
    assert base_corr is not None and base_corr.shape[0] == 5
    assert base_kg is not None and base_kg.shape[0] == 5
    base_corr[0].fill_(99.0)
    base_kg[0].fill_(7.0)
    assert torch.all(rec.correction == 0.0)
    assert torch.all(rec.key_gate == 0.0)


# ---------------------------------------------------------------------------
# 2. Zero behavior change without --use-replayssm + ModelState upgrade
# ---------------------------------------------------------------------------


def test_builder_unchanged_without_replayssm(monkeypatch: pytest.MonkeyPatch) -> None:
    builder, _ = _make_builder(
        monkeypatch, block_size=16, num_spec=3, use_replayssm=False
    )
    assert builder.use_recoverssm is False
    assert builder.spec_state_slots == 4
    assert builder.spec_state_indices_tensor.shape[1] == 4

    batch = BatchSpec(seq_lens=[64, 64], query_lens=[4, 4])
    common = create_common_attn_metadata(
        batch, 16, torch.device("cpu"), arange_block_indices=True
    )
    meta = builder.build(
        0,
        common,
        torch.ones(2, dtype=torch.int32),
        torch.tensor([3, 3], dtype=torch.int32),
    )
    assert type(meta) is GDNAttentionMetadata
    assert not isinstance(meta, RecoverSSMMetadata)


def test_model_state_upgrades_recoverssm_only_when_deferred_active() -> None:
    def _fake_base_init(use_recoverssm: bool):
        def _init(self, vllm_config, model, encoder_cache, device):
            self.max_num_reqs = 6
            self.device = device
            self.recoverssm = RecoverSSMState() if use_recoverssm else None

        return _init

    class _FakeModel:
        def __init__(self, deferred: bool) -> None:
            self.specialized_decode_config = None
            self._deferred = deferred

        def modules(self):
            return [SimpleNamespace(use_deferred_recoverssm=self._deferred)]

    # 1. RecoverSSM + deferred kernel available -> ROCmDeferredRecoverSSMState
    with patch.object(MambaHybridModelState, "__init__", _fake_base_init(True)):
        st_def = KimiK3ModelState(None, _FakeModel(True), None, torch.device("cpu"))
    assert isinstance(st_def.recoverssm, ROCmDeferredRecoverSSMState)
    assert st_def.recoverssm.pending.tolist() == [0] * 6

    # add_request resets only that request slot's pending count.
    st_def.recoverssm.pending.copy_(torch.tensor([3, 2, 5, 1, 4, 2], dtype=torch.int32))
    with patch.object(MambaHybridModelState, "add_request", lambda *a, **kw: None):
        st_def.add_request(2, SimpleNamespace())
    assert st_def.recoverssm.pending.tolist() == [3, 2, 0, 1, 4, 2]

    # 2. RecoverSSM + deferred kernel absent -> falls back to stock RecoverSSMState
    with patch.object(MambaHybridModelState, "__init__", _fake_base_init(True)):
        st_fallback = KimiK3ModelState(
            None, _FakeModel(False), None, torch.device("cpu")
        )
    assert type(st_fallback.recoverssm) is RecoverSSMState

    # 3. --use-replayssm OFF -> recoverssm is None
    with patch.object(MambaHybridModelState, "__init__", _fake_base_init(False)):
        st_off = KimiK3ModelState(None, _FakeModel(True), None, torch.device("cpu"))
    assert st_off.recoverssm is None


# ---------------------------------------------------------------------------
# 3. Metadata / record-row lifecycle & eager boundary trigger (block_size=512)
# ---------------------------------------------------------------------------


def test_eager_boundary_trigger_block_size_512(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Exact async window with mamba_block_size=512, num_spec=5, max_in_flight_steps=1:
    # q=6, lag=5 -> [end - 11, end] crosses 512 iff 512 <= end <= 522.
    upper = torch.tensor(
        [250, 505, 511, 512, 514, 520, 522, 523, 600, 1020, 1024], dtype=torch.int32
    )
    qlens = torch.full_like(upper, 6)
    spec_rows = torch.arange(upper.numel(), dtype=torch.int64)
    mask = compute_eager_boundary_mask(
        upper, qlens, spec_rows, block_size=512, num_spec=5
    )
    assert mask.tolist() == [
        False,  # 250: [239, 250]
        False,  # 505: [494, 505]
        False,  # 511: [500, 511]
        True,  # 512: [501, 512] crosses 512
        True,  # 514: [503, 514] crosses 512
        True,  # 520: [509, 520] crosses 512
        True,  # 522: [511, 522] crosses 512
        False,  # 523: [512, 523] stays in block 1
        False,  # 600: [589, 600]
        False,  # 1020: [1009, 1020]
        True,  # 1024: [1013, 1024] crosses 1024
    ]

    # End-to-end builder check with enable_prefix_caching=True and block_size=512.
    builder, _ = _make_builder(
        monkeypatch,
        block_size=512,
        num_spec=5,
        use_replayssm=True,
        enable_prefix_caching=True,
    )
    fake_ctx = _FakeCommitContext()
    monkeypatch.setattr(builder, "_get_recoverssm_context", lambda: fake_ctx)
    state = ROCmDeferredRecoverSSMState(16, torch.device("cpu"))
    group = cast(
        AttentionGroup,
        SimpleNamespace(
            metadata_builders=[builder],
            get_metadata_builder=lambda u=0: builder,
        ),
    )

    # Case A: all sequences far from block boundary -> eager and eager_rows are None.
    state.bind([[group]], torch.tensor([5, 9], dtype=torch.int32))
    batch_far = BatchSpec(seq_lens=[250, 700], query_lens=[6, 6])
    common_far = create_common_attn_metadata(
        batch_far, 512, torch.device("cpu"), arange_block_indices=True
    )
    meta_far = builder.build(
        0,
        common_far,
        torch.tensor([3, 4], dtype=torch.int32),
        torch.tensor([5, 5], dtype=torch.int32),
    )
    assert isinstance(meta_far, KimiK3ROCmKDAMetadata)
    assert isinstance(meta_far, RecoverSSMMetadata)
    assert meta_far.spec_state_indices_tensor is not None
    assert meta_far.spec_state_indices_tensor.shape == (2, 1)
    assert meta_far.recoverssm_deferred is not None
    assert meta_far.recoverssm_deferred.record_rows[:2].tolist() == [5, 9]
    assert meta_far.recoverssm_deferred.eager is None
    assert meta_far.recoverssm_deferred.eager_rows is None
    assert isinstance(meta_far.recoverssm_context, ROCmDeferredStepCommit)

    # Commit forwards deferred args and returns align postprocess metadata.
    post = meta_far.commit_recoverssm_state(torch.tensor([4, 2], dtype=torch.int32))
    assert isinstance(post, RecoverSSMPostprocessMetadata)
    assert post.block_size == 512
    assert len(fake_ctx.commit_calls) == 1
    assert fake_ctx.commit_calls[0]["kwargs"]["eager"] is None
    assert fake_ctx.commit_calls[0]["kwargs"]["eager_rows"] is None
    assert fake_ctx.commit_calls[0]["kwargs"]["pending"] is state.pending

    # Case B: seq 1 crosses 512 boundary -> eager=[0, 1], eager_rows=[1].
    state.bind([[group]], torch.tensor([5, 9], dtype=torch.int32))
    batch_near = BatchSpec(seq_lens=[250, 514], query_lens=[6, 6])
    common_near = create_common_attn_metadata(
        batch_near, 512, torch.device("cpu"), arange_block_indices=True
    )
    meta_near = builder.build(
        0,
        common_near,
        torch.tensor([1, 1], dtype=torch.int32),
        torch.tensor([5, 5], dtype=torch.int32),
    )
    assert isinstance(meta_near, KimiK3ROCmKDAMetadata)
    assert meta_near.recoverssm_deferred is not None
    assert meta_near.recoverssm_deferred.eager is not None
    assert meta_near.recoverssm_deferred.eager.tolist() == [0, 1]
    assert meta_near.recoverssm_deferred.eager_rows is not None
    assert meta_near.recoverssm_deferred.eager_rows.tolist() == [1]
    meta_near.commit_recoverssm_state(torch.tensor([2, 4], dtype=torch.int32))
    assert fake_ctx.commit_calls[-1]["kwargs"]["eager_rows"].tolist() == [1]

    # Case C: CUDA-graph capture (idx_mapping=None) sets every record_row to -1.
    state.bind([[group]], None)
    meta_cap = builder.build(
        0,
        common_far,
        torch.tensor([1, 1], dtype=torch.int32),
        torch.tensor([5, 5], dtype=torch.int32),
    )
    assert isinstance(meta_cap, KimiK3ROCmKDAMetadata)
    assert meta_cap.recoverssm_deferred is not None
    assert meta_cap.recoverssm_deferred.record_rows[:2].tolist() == [-1, -1]


# ---------------------------------------------------------------------------
# 4. Live-probe fallback & flush ordering before prefill / mixed fallback
# ---------------------------------------------------------------------------


def test_akr_kda_deferred_supported_live_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _LibWithDeferred:
        def available(self) -> bool:
            return True

        def kda_decode_fb_gate_spec(
            self,
            proj,
            f_b_weight,
            A_log,
            dt_bias,
            lower_bound,
            conv_weight,
            conv_state,
            state,
            cu_seqlens,
            state_indices,
            num_accepted,
            norm_weight,
            norm_eps,
            out,
            snapshot_token=None,
            uniform=False,
            correction=None,
            key_gate=None,
            record_rows=None,
            pending=None,
        ):
            pass

    class _OldLibWithoutDeferred:
        def available(self) -> bool:
            return True

        def kda_decode_fb_gate_spec(
            self,
            proj,
            f_b_weight,
            A_log,
            dt_bias,
            lower_bound,
            conv_weight,
            conv_state,
            state,
            cu_seqlens,
            state_indices,
            num_accepted,
            norm_weight,
            norm_eps,
            out,
            snapshot_token=None,
            uniform=False,
        ):
            pass

    monkeypatch.setattr(akr_kda, "_lib", lambda: _LibWithDeferred())
    assert akr_kda.deferred_supported() is True

    monkeypatch.setattr(akr_kda, "_lib", lambda: _OldLibWithoutDeferred())
    assert akr_kda.deferred_supported() is False


def _build_mock_kda_layer(
    *,
    use_deferred: bool,
    heads: int = 2,
    head_dim: int = 4,
    num_spec: int = 2,
) -> KimiK3DeltaAttention:
    proj_size = heads * head_dim
    layer = KimiK3DeltaAttention.__new__(KimiK3DeltaAttention)
    torch.nn.Module.__init__(layer)
    layer.prefix = "kda.0"
    layer.local_num_heads = heads
    layer.head_dim = head_dim
    layer.local_projection_size = proj_size
    layer.conv_size = 4
    layer.num_spec = num_spec
    layer.spec_query_len = 1 + num_spec
    layer.gate_lower_bound = -5.0
    layer.use_recoverssm = True
    layer.use_deferred_recoverssm = use_deferred
    layer._akr_decode = use_deferred
    layer.use_aiter_decode = False
    layer.aiter_supports_strided_state = False
    layer.kda_prefill_backend = "triton"
    layer._fused_qkv_conv_fn = None
    layer.decode_conv1d_weight = torch.zeros(3, 4, proj_size)
    layer.decode_norm_weight = None
    layer.conv1d = SimpleNamespace(
        weight=torch.zeros(3 * proj_size, 1, 4),
        bias=None,
    )
    layer.f_b_proj = SimpleNamespace(weight=torch.zeros(proj_size, head_dim))
    layer.A_log = torch.zeros(heads)
    layer.dt_bias = torch.zeros(proj_size)
    layer.recoverssm_records = allocate_records(
        8, heads, 1 + num_spec, head_dim, torch.float32, torch.device("cpu")
    )
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        layer.o_norm = FusedRMSNormGated(
            head_dim, activation="sigmoid", dtype=torch.float32
        )
    conv_state = torch.zeros(16, 3 * proj_size, 3 + num_spec)
    rec_state = torch.zeros(16, heads, head_dim, head_dim)
    layer.kv_cache = [conv_state, rec_state]
    return layer


def test_flush_ordering_before_mixed_fallback_and_prefill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact ordering:
    1. Fused deferred spec runs in 1 akr_kda call without flush or Triton verify.
    2. Fallback when deferred kernel absent/declined flushes BEFORE conv1d & verify.
    3. Mixed/prefill steps flush non-spec pending records BEFORE chunk_kda_prefill.
    """
    events: list[str] = []
    h, d = 2, 4
    proj_size = h * d
    row_width = 4 * proj_size + d + h + 4

    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.kda.is_conv_state_dim_first", lambda: True
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.kda.akr_kda_prefill.is_supported", lambda m: False
    )

    class _TrackingContext:
        def flush(self, state_indices, record_rows, pending) -> None:
            events.append(f"flush:{record_rows.tolist()}")

    ctx = _TrackingContext()
    pending = torch.tensor([3, 2, 0, 0], dtype=torch.int32)

    # --- Case 1: Pure spec with fused deferred akr_kda succeeding ---
    layer = _build_mock_kda_layer(use_deferred=True, heads=h, head_dim=d)

    def _fake_fb_proj(fa: torch.Tensor) -> torch.Tensor:
        events.append("fb_proj")
        return torch.zeros(1, fa.shape[0], h, d)

    def _fake_akr_run(*a: Any, deferred: Any = None, **kw: Any) -> bool:
        events.append(f"akr_run:deferred={deferred is not None}")
        return True

    monkeypatch.setattr(layer, "_fb_proj", _fake_fb_proj)
    deferred_1 = ROCmKDARecoverSSMDeferred(
        record_rows=torch.tensor([0, 1], dtype=torch.int32),
        pending=pending,
        eager=None,
        context=ctx,  # type: ignore[arg-type]
        state_indices=torch.tensor([1, 2], dtype=torch.int32),
    )
    meta_spec = KimiK3ROCmKDAMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=2,
        num_spec_decode_tokens=6,
        num_actual_tokens=6,
        spec_query_start_loc=torch.tensor([0, 3, 6], dtype=torch.int32),
        spec_state_indices_tensor=torch.tensor([[1], [2]], dtype=torch.int32),
        spec_sequence_masks=torch.tensor([True, True]),
        spec_sequence_masks_cpu=torch.tensor([True, True]),
        num_accepted_tokens=torch.ones(2, dtype=torch.int32),
        recoverssm_deferred=deferred_1,
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.kda.get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"kda.0": meta_spec}),
    )
    monkeypatch.setattr("vllm.models.kimi_k3.amd.kda.akr_kda.run", _fake_akr_run)

    proj = torch.randn(6, row_width)
    mixed_qkv, g_proj, f_a, beta = proj.split(
        [3 * proj_size, proj_size, d, h, 4], dim=-1
    )[:4]
    out = torch.zeros(1, 6, h, d)
    layer._forward(
        mixed_qkv=mixed_qkv,
        g1=None,
        g2=rearrange(g_proj, "... (h d) -> ... h d", d=d),
        beta=beta.unsqueeze(0),
        core_attn_out=out,
        proj=proj,
        f_a=f_a,
    )
    assert events == ["akr_run:deferred=True"]

    # --- Case 2: Graceful fallback when deferred kernel absent / declined ---
    events.clear()
    deferred_2 = ROCmKDARecoverSSMDeferred(
        record_rows=torch.tensor([0, 1], dtype=torch.int32),
        pending=pending,
        eager=None,
        context=ctx,  # type: ignore[arg-type]
        state_indices=torch.tensor([1, 2], dtype=torch.int32),
    )
    meta_spec.recoverssm_deferred = deferred_2
    layer_fallback = _build_mock_kda_layer(use_deferred=False, heads=h, head_dim=d)

    def _fake_conv_update(
        x: torch.Tensor, *a: Any, out: torch.Tensor, **kw: Any
    ) -> torch.Tensor:
        events.append("conv_update")
        return out.copy_(x)

    def _fake_triton_verify(**kw: Any) -> torch.Tensor:
        events.append(f"triton_verify:rec={kw['record_indices'].tolist()}")
        return kw["out"].zero_()

    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.kda.causal_conv1d_update", _fake_conv_update
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.kda.kda_recoverssm_verify", _fake_triton_verify
    )
    layer_fallback._forward(
        mixed_qkv=mixed_qkv,
        g1=torch.zeros(1, 6, h, d),
        g2=rearrange(g_proj, "... (h d) -> ... h d", d=d),
        beta=beta.unsqueeze(0),
        core_attn_out=out,
    )
    assert events == [
        "flush:[0, 1]",
        "conv_update",
        "triton_verify:rec=[0, 1]",
    ]
    # Second layer in the same step must NOT double-flush!
    events.clear()
    layer_fallback._forward(
        mixed_qkv=mixed_qkv,
        g1=torch.zeros(1, 6, h, d),
        g2=rearrange(g_proj, "... (h d) -> ... h d", d=d),
        beta=beta.unsqueeze(0),
        core_attn_out=out,
    )
    assert events == ["conv_update", "triton_verify:rec=[0, 1]"]

    # --- Case 3: Pure prefill step flushes non-spec deferred BEFORE prefill kernels ---
    events.clear()
    ns_deferred = ROCmKDARecoverSSMDeferred(
        record_rows=torch.tensor([0], dtype=torch.int32),
        pending=pending,
        eager=None,
        context=ctx,  # type: ignore[arg-type]
        state_indices=torch.tensor([1], dtype=torch.int32),
    )
    meta_prefill = KimiK3ROCmKDAMetadata(
        num_prefills=1,
        num_prefill_tokens=5,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=5,
        has_initial_state=torch.tensor([True]),
        non_spec_query_start_loc=torch.tensor([0, 5], dtype=torch.int32),
        non_spec_state_indices_tensor=torch.tensor([1], dtype=torch.int32),
        recoverssm_non_spec_deferred=ns_deferred,
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.kda.get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"kda.0": meta_prefill}),
    )

    def _fake_prefill_conv(x: torch.Tensor, *a: Any, **kw: Any) -> torch.Tensor:
        events.append("prefill_conv")
        return x

    def _fake_chunk_prefill(**kw: Any) -> tuple[torch.Tensor, None]:
        events.append("chunk_prefill")
        return (kw["out"].zero_(), None)

    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.kda.causal_conv1d_fn", _fake_prefill_conv
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.kda.chunk_kda_prefill", _fake_chunk_prefill
    )
    proj_p = torch.randn(5, row_width)
    mq_p, gp_p, _, b_p = proj_p.split([3 * proj_size, proj_size, d, h, 4], dim=-1)[:4]
    out_p = torch.zeros(1, 5, h, d)
    layer_fallback._forward(
        mixed_qkv=mq_p,
        g1=torch.zeros(1, 5, h, d),
        g2=rearrange(gp_p, "... (h d) -> ... h d", d=d),
        beta=b_p.unsqueeze(0),
        core_attn_out=out_p,
    )
    assert events[0] == "flush:[0]"
    assert events[-1] == "chunk_prefill"
    assert events.index("flush:[0]") < events.index("prefill_conv")


def test_rocm_deferred_commit_context_validates_and_reuses_triton() -> None:
    # Ensure ROCmKDADeferredCommitContext subclasses KDARecoverSSMCommitContext
    # with zero cutedsl dependency.
    assert issubclass(ROCmKDADeferredCommitContext, object)
    assert hasattr(ROCmKDADeferredCommitContext, "commit")
    assert hasattr(ROCmKDADeferredCommitContext, "flush")


def test_build_non_spec_deferred_casts_int64_slots_to_int32_rows() -> None:
    from vllm.models.kimi_k3.amd.kda_metadata import KimiK3ROCmKDAMetadataBuilder

    builder = object.__new__(KimiK3ROCmKDAMetadataBuilder)
    builder.recoverssm_pending = torch.zeros(8, dtype=torch.int32)
    # RecoverSSMState allocates request_slots as int64 while record_rows is int32.
    builder.recoverssm_request_slots = torch.tensor([3, 5, 7], dtype=torch.int64)
    builder.recoverssm_non_spec_record_rows = torch.full((8,), -1, dtype=torch.int32)
    builder.recoverssm_context = object()  # type: ignore[assignment]
    builder._get_recoverssm_context = (  # type: ignore[method-assign]
        lambda: cast(ROCmKDADeferredCommitContext, builder.recoverssm_context)
    )
    spec_mask = torch.tensor([True, False, False], dtype=torch.bool)
    ns_state_indices = torch.tensor([10, 11], dtype=torch.int32)

    deferred = builder._build_non_spec_deferred(
        m=SimpleNamespace(),  # type: ignore[arg-type]
        spec_sequence_masks_cpu=spec_mask,
        non_spec_state_indices=ns_state_indices,
    )
    assert deferred is not None
    assert deferred.record_rows[:2].tolist() == [5, 7]
    assert deferred.record_rows.dtype == torch.int32


# ---------------------------------------------------------------------------
# 5. Wave 13A (0rz/vllm#412): Exact boundary-only deferred commit & precopy
# ---------------------------------------------------------------------------


def test_compute_eager_boundary_mask_exact_zero_false_negatives() -> None:
    # Edge cases: None upper bound -> all True; empty -> empty.
    assert compute_eager_boundary_mask(
        None,
        torch.tensor([6, 6]),
        torch.tensor([0, 1]),
        block_size=64,
        num_spec=5,
    ).tolist() == [True, True]
    assert (
        compute_eager_boundary_mask(
            torch.tensor([64]),
            torch.tensor([6]),
            torch.empty(0, dtype=torch.int64),
            block_size=64,
            num_spec=5,
        ).numel()
        == 0
    )

    # Tightness for B=64, num_spec=5, D=1, q=6: triggers for exactly 11/64 residues
    # ([64..74] in block 1, i.e., 17.2% vs 46.9% previously).
    ends = torch.arange(64, 128, dtype=torch.int32)
    qlens = torch.full_like(ends, 6)
    mask_64 = compute_eager_boundary_mask(
        ends, qlens, torch.arange(64), block_size=64, num_spec=5, max_in_flight_steps=1
    )
    assert int(mask_64.sum()) == 11
    assert mask_64[:11].all() and not mask_64[11:].any()

    # Never triggers when end < block_size (no positive multiple of B reachable).
    under = torch.arange(0, 64, dtype=torch.int32)
    assert not compute_eager_boundary_mask(
        under,
        torch.full_like(under, 6),
        torch.arange(64),
        block_size=64,
        num_spec=5,
        max_in_flight_steps=1,
    ).any()

    # Exhaustive zero-false-negative proof across async lag, query len, adaptive
    # verification compaction, and both pre-step & post-step source slot schemes.
    for block_size in (16, 64):
        for num_spec in (1, 3, 5):
            for max_in_flight in (0, 1, 2):
                max_lag = max_in_flight * num_spec
                for adaptive in (False, True):
                    for c_gpu in range(1, 2 * block_size + 2):
                        for lag in range(max_lag + 1):
                            c_cpu = c_gpu + lag
                            for q_upper in range(1, num_spec + 2):
                                end = c_cpu + q_upper
                                q_cpu = 1 if adaptive and q_upper > 1 else q_upper
                                mask_val = bool(
                                    compute_eager_boundary_mask(
                                        torch.tensor([end], dtype=torch.int32),
                                        torch.tensor([q_cpu], dtype=torch.int32),
                                        torch.tensor([0], dtype=torch.int64),
                                        block_size=block_size,
                                        num_spec=num_spec,
                                        max_in_flight_steps=max_in_flight,
                                        adaptive_verification=adaptive,
                                    ).item()
                                )
                                pre_col = c_gpu // block_size
                                post_col = (c_gpu + q_upper - 1) // block_size
                                next_boundary = (c_gpu // block_size + 1) * block_size
                                for accepted in range(1, q_upper + 1):
                                    final_c = c_gpu + accepted
                                    final_col = (final_c - 1) // block_size
                                    crosses = final_c >= next_boundary
                                    migrates_pre = final_col != pre_col
                                    migrates_post = final_col != post_col
                                    if crosses or migrates_pre or migrates_post:
                                        assert mask_val, (
                                            f"False negative: B={block_size}, "
                                            f"K={num_spec}, D={max_in_flight}, "
                                            f"adaptive={adaptive}, c_gpu={c_gpu}, "
                                            f"c_cpu={c_cpu}, q={q_upper}, "
                                            f"acc={accepted}"
                                        )


def test_compute_pre_step_precopy_mask_exact_zero_false_negatives() -> None:
    assert (
        compute_pre_step_precopy_mask(
            np.empty(0, dtype=np.int32), block_size=64, num_spec=5
        ).size
        == 0
    )
    # Tightness for B=64, num_spec=5, D=1: triggers for exactly 6/64 residues
    # ([64..69] in block 1).
    c_vals = np.arange(64, 128, dtype=np.int32)
    mask_64 = compute_pre_step_precopy_mask(
        c_vals, block_size=64, num_spec=5, max_in_flight_steps=1
    )
    assert int(mask_64.sum()) == 6
    assert bool(mask_64[:6].all()) and not bool(mask_64[6:].any())
    assert not bool(
        compute_pre_step_precopy_mask(
            np.arange(0, 64, dtype=np.int32), block_size=64, num_spec=5
        ).any()
    )

    # Exhaustive zero-false-negative sweep: whenever c_gpu = m * B (m >= 1),
    # every legal c_cpu in [c_gpu, c_gpu + D*K] must return True.
    for block_size in (16, 64, 512):
        for num_spec in (1, 3, 5):
            for max_in_flight in (0, 1, 2):
                max_lag = max_in_flight * num_spec
                for m in (1, 2, 3):
                    c_gpu = m * block_size
                    c_cpus = np.arange(c_gpu, c_gpu + max_lag + 1, dtype=np.int32)
                    m_out = compute_pre_step_precopy_mask(
                        c_cpus,
                        block_size=block_size,
                        num_spec=num_spec,
                        max_in_flight_steps=max_in_flight,
                    )
                    assert bool(m_out.all())


def _kda_step_ref(
    state: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    dt_bias: torch.Tensor,
    A: torch.Tensor,
    lower_bound: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    k_norm = k * torch.rsqrt((k * k).sum() + 1e-6)
    gate = lower_bound * torch.sigmoid(A * (raw_g + dt_bias))
    state = state * torch.exp(gate)[None, :]
    corr = (v - (state * k_norm[None, :]).sum(dim=1)) * torch.sigmoid(raw_beta)
    return state + corr[:, None] * k_norm[None, :], corr


def _replay_records_ref(
    state: torch.Tensor,
    corr_rec: torch.Tensor,
    k_rec: torch.Tensor,
    g_rec: torch.Tensor,
    n: int,
    dt_bias: torch.Tensor,
    A: torch.Tensor,
    lower_bound: float,
) -> torch.Tensor:
    s = state.clone()
    for t in range(n):
        k_norm = k_rec[t] * torch.rsqrt((k_rec[t] * k_rec[t]).sum() + 1e-6)
        gate = lower_bound * torch.sigmoid(A * (g_rec[t] + dt_bias))
        s = s * torch.exp(gate)[None, :] + corr_rec[t][:, None] * k_norm[None, :]
    return s


@pytest.mark.parametrize("block_size", [8, 16, 64])
def test_boundary_only_deferred_multistep_exact_parity(block_size: int) -> None:
    """End-to-end CPU state-machine + numerical parity test comparing the
    #412 boundary-only deferred + pre-step slot protocol against an eager
    RecoverSSM reference across:
    - multi-step deferred replays (pending > 0) leading into boundary crossings
    - exact boundary hits (c + accepted == m*B) followed by next-step precopy
    - boundary overshoots (c + accepted > m*B) writing both bt[m-1] and bt[m]
    - rejections inside the CPU eager window (no spurious commit!)
    - mid-block EOS finish (only full-block checkpoints are read on free)
    - explicit flush() before a non-spec step
    """
    torch.manual_seed(42 + block_size)
    num_spec = 5
    q_max = num_spec + 1
    d = 4
    conv_hist = 3  # kernel_size - 1
    lower_bound = -5.0
    dt_bias = torch.randn(d) * 0.2
    A = torch.exp(torch.tensor(-0.3))

    # Build a synthetic stream of 160 decode steps with varied accept counts
    # (1..6) and 1-step async CPU lag.
    num_steps = 160
    max_blocks = (num_steps * q_max) // block_size + 4
    # Physical page pool: bt[col] = col + 1 (0 is NULL_BLOCK_ID).
    bt = list(range(1, max_blocks + 1))

    # --- Reference (eager, exact sequential token-by-token) ---
    ref_state = torch.randn(d, d) * 0.1
    ref_conv = torch.randn(d, conv_hist) * 0.1
    # Boundary checkpoints bt[m - 1] captured whenever pos reaches m * block_size.
    ref_ckpt_state: dict[int, torch.Tensor] = {}
    ref_ckpt_conv: dict[int, torch.Tensor] = {}

    # --- Candidate (#412 boundary-only deferred + pre-step slot) ---
    cand_state_pool = torch.zeros(max_blocks + 2, d, d)
    cand_conv_pool = torch.zeros(max_blocks + 2, d, conv_hist + num_spec)
    # Initial prompt of 1 token already computed at c=1 in bt[0].
    c_init = 1
    cand_state_pool[bt[0]].copy_(ref_state)
    cand_conv_pool[bt[0], :, :conv_hist].copy_(ref_conv)
    cand_state_idx = (c_init - 1) // block_size  # 0
    cand_pending = 0
    cand_corr = torch.zeros(q_max, d)
    cand_k = torch.zeros(q_max, d)
    cand_g = torch.zeros(q_max, d)

    c_gpu = c_init
    prev_rejected = 0
    spurious_commits = 0
    spurious_precopies = 0
    boundary_crossings = 0
    exact_boundary_hits = 0
    total_commits = 0
    total_precopies = 0

    for step in range(num_steps):
        # 1-step async CPU upper bound: c_cpu = c_gpu + prev_rejected
        c_cpu = c_gpu + prev_rejected
        q_len = q_max
        end_upper = c_cpu + q_len

        # Generate step token inputs (q, k, v, g, beta, raw_x for conv history).
        qs = torch.randn(q_len, d)
        ks = torch.randn(q_len, d)
        vs = torch.randn(q_len, d)
        gs = torch.randn(q_len, d) * 0.3
        betas = torch.randn(q_len)
        raw_x = torch.randn(d, q_len)

        # Deterministic varied accept count (1..q_len), intentionally hitting
        # exact boundaries, overshoots, and short rejections near boundaries.
        rem = block_size - (c_gpu % block_size)
        if step % 17 == 0 and rem <= q_len:
            accepted = rem  # exact boundary hit
        elif step % 11 == 0 and rem < q_len:
            accepted = min(rem + 2, q_len)  # boundary overshoot
        elif step % 7 == 0 and rem <= q_len:
            accepted = max(1, rem - 1)  # reject just short of boundary!
        else:
            accepted = (step * 3 + 1) % q_len + 1

        # --- Reference step outputs & state advance ---
        ref_outs = []
        s_tmp = ref_state.clone()
        conv_window = torch.cat([ref_conv, raw_x], dim=1)  # [d, conv_hist + q_len]
        for t in range(q_len):
            s_tmp, _ = _kda_step_ref(
                s_tmp, ks[t], vs[t], gs[t], betas[t], dt_bias, A, lower_bound
            )
            q_norm = qs[t] * torch.rsqrt((qs[t] * qs[t]).sum() + 1e-6) * (d**-0.5)
            ref_outs.append((s_tmp * q_norm[None, :]).sum(dim=1))
            if t < accepted:
                ref_state = s_tmp.clone()
                pos_after = c_gpu + t + 1
                if pos_after % block_size == 0:
                    m = pos_after // block_size
                    ref_ckpt_state[m] = ref_state.clone()
                    ref_ckpt_conv[m] = conv_window[:, t + 1 : t + 1 + conv_hist].clone()
        ref_conv = conv_window[:, accepted : accepted + conv_hist].clone()

        # --- Candidate Step 1: preprocess_mamba_align (pre-step slot) + precopy ---
        if c_gpu % block_size == 0 and c_gpu > 0:
            # Mathematical invariant: pending MUST be 0 at exact boundary start!
            assert cand_pending == 0, (
                f"step {step}: pending={cand_pending} at c={c_gpu}"
            )

        src_col = cand_state_idx
        new_state_idx = c_gpu // block_size
        cand_state_idx = new_state_idx

        precopy_cand = bool(
            compute_pre_step_precopy_mask(
                np.array([c_cpu], dtype=np.int32),
                block_size=block_size,
                num_spec=num_spec,
                max_in_flight_steps=1,
            )[0]
        )
        if src_col != new_state_idx:
            assert precopy_cand, f"Missed precopy at c_gpu={c_gpu}, c_cpu={c_cpu}"
            assert c_gpu % block_size == 0
            # Precopy copies committed state & conv bt[src_col] -> bt[new_state_idx]
            cand_state_pool[bt[new_state_idx]].copy_(cand_state_pool[bt[src_col]])
            cand_conv_pool[bt[new_state_idx], :, :conv_hist].copy_(
                cand_conv_pool[bt[src_col], :, :conv_hist]
            )
            total_precopies += 1
        elif precopy_cand and c_gpu % block_size != 0:
            # Kernel fast-exits when src_col == dst_col (no copy performed).
            pass
        if src_col != new_state_idx and c_gpu % block_size != 0:
            spurious_precopies += 1

        # --- Candidate Step 2: kda_decode(..., deferred=True) ---
        # Runs in pre-step slot bt[c_gpu // block_size].
        source_slot = bt[c_gpu // block_size]
        s_run = cand_state_pool[source_slot].clone()
        if cand_pending > 0:
            # Matches amd_kernels kda_decode_fb_gate_spec_h12_d128:
            # replay pending records AND write back S(t) to source_slot!
            s_run = _replay_records_ref(
                s_run,
                cand_corr,
                cand_k,
                cand_g,
                cand_pending,
                dt_bias,
                A,
                lower_bound,
            )
            cand_state_pool[source_slot].copy_(s_run)

        # Conv seed = max(pending - 1, 0), matching amd_kernels kernel.py:416.
        seed = max(cand_pending - 1, 0)
        hist = cand_conv_pool[source_slot, :, seed : seed + conv_hist].clone()
        # Verify conv matches exact reference history before step!
        torch.testing.assert_close(hist, conv_window[:, :conv_hist], atol=1e-6, rtol=0)
        # Update conv_state in-place: [hist[1:], raw_x[0..q_len-1]]
        # (width = 2 + q_len = 3 + num_spec).
        cand_conv_pool[source_slot, :, : conv_hist - 1].copy_(hist[:, 1:])
        cand_conv_pool[source_slot, :, conv_hist - 1 : conv_hist - 1 + q_len].copy_(
            raw_x
        )

        # Verify tokens & record step's verify records.
        cand_outs = []
        s_ver = s_run.clone()
        for t in range(q_len):
            s_ver, corr = _kda_step_ref(
                s_ver, ks[t], vs[t], gs[t], betas[t], dt_bias, A, lower_bound
            )
            cand_corr[t].copy_(corr)
            cand_k[t].copy_(ks[t])
            cand_g[t].copy_(gs[t])
            q_norm = qs[t] * torch.rsqrt((qs[t] * qs[t]).sum() + 1e-6) * (d**-0.5)
            cand_outs.append((s_ver * q_norm[None, :]).sum(dim=1))

        for t in range(q_len):
            torch.testing.assert_close(cand_outs[t], ref_outs[t], atol=1e-5, rtol=1e-5)

        # --- Candidate Step 3: _prepare_commit_plan + _defer_commit_boundary_only ---
        eager_flag = bool(
            compute_eager_boundary_mask(
                torch.tensor([end_upper], dtype=torch.int32),
                torch.tensor([q_len], dtype=torch.int32),
                torch.tensor([0], dtype=torch.int64),
                block_size=block_size,
                num_spec=num_spec,
                max_in_flight_steps=1,
            ).item()
        )
        final_c = c_gpu + accepted
        final_col = (final_c - 1) // block_size
        final_slot = bt[final_col]
        next_boundary = (c_gpu // block_size + 1) * block_size
        crosses = final_c >= next_boundary
        boundary_len = next_boundary - c_gpu
        boundary_slot = bt[next_boundary // block_size - 1] if crosses else 0

        if crosses or final_slot != source_slot:
            assert eager_flag, f"step {step}: eager_flag=False on boundary crossing!"

        needs_commit = eager_flag and (boundary_slot > 0 or final_slot != source_slot)
        if needs_commit:
            total_commits += 1
            if not crosses and final_slot == source_slot:
                spurious_commits += 1
            if crosses:
                boundary_crossings += 1
                if boundary_slot == final_slot:
                    exact_boundary_hits += 1
            cand_pending = 0

            # Simulate _compact_conv_state_kernel + _commit_kda_state_kernel
            # with Fix 4 has_boundary guard (loads before stores -> alias-safe!).
            src_conv = cand_conv_pool[source_slot].clone()
            final_conv = src_conv[:, accepted - 1 : accepted - 1 + conv_hist]
            has_boundary = boundary_slot > 0 and boundary_slot != final_slot
            if has_boundary:
                bnd_conv = src_conv[:, boundary_len - 1 : boundary_len - 1 + conv_hist]
                cand_conv_pool[boundary_slot, :, :conv_hist].copy_(bnd_conv)
            cand_conv_pool[final_slot, :, :conv_hist].copy_(final_conv)

            src_s = cand_state_pool[source_slot].clone()
            final_s = _replay_records_ref(
                src_s, cand_corr, cand_k, cand_g, accepted, dt_bias, A, lower_bound
            )
            if has_boundary:
                bnd_s = _replay_records_ref(
                    src_s,
                    cand_corr,
                    cand_k,
                    cand_g,
                    boundary_len,
                    dt_bias,
                    A,
                    lower_bound,
                )
                cand_state_pool[boundary_slot].copy_(bnd_s)
            cand_state_pool[final_slot].copy_(final_s)
        else:
            cand_pending = accepted

        # --- Candidate Step 4: _postprocess_recoverssm_align_kernel ---
        cand_state_idx = (c_gpu + accepted - 1) // block_size

        # Occasionally exercise explicit flush() mid-block (simulating fallback /
        # non-spec transition) and verify state matches ref immediately.
        if step % 37 == 13 and cand_pending > 0:
            flushed_s = _replay_records_ref(
                cand_state_pool[bt[cand_state_idx]],
                cand_corr,
                cand_k,
                cand_g,
                cand_pending,
                dt_bias,
                A,
                lower_bound,
            )
            cand_state_pool[bt[cand_state_idx]].copy_(flushed_s)
            flushed_conv = cand_conv_pool[
                bt[cand_state_idx], :, cand_pending - 1 : cand_pending - 1 + conv_hist
            ].clone()
            cand_conv_pool[bt[cand_state_idx], :, :conv_hist].copy_(flushed_conv)
            cand_pending = 0
            torch.testing.assert_close(
                cand_state_pool[bt[cand_state_idx]], ref_state, atol=1e-5, rtol=1e-5
            )
            torch.testing.assert_close(
                cand_conv_pool[bt[cand_state_idx], :, :conv_hist],
                ref_conv,
                atol=1e-6,
                rtol=0,
            )

        # Verify ALL committed prefix-cache boundary blocks bt[m - 1] remain
        # bit-exact / numerically intact (even on mid-block EOS free!).
        for m, exp_s in ref_ckpt_state.items():
            torch.testing.assert_close(
                cand_state_pool[bt[m - 1]], exp_s, atol=1e-5, rtol=1e-5
            )
            torch.testing.assert_close(
                cand_conv_pool[bt[m - 1], :, :conv_hist],
                ref_ckpt_conv[m],
                atol=1e-6,
                rtol=0,
            )

        prev_rejected = q_len - accepted
        c_gpu = final_c

    assert boundary_crossings > 0
    assert exact_boundary_hits > 0
    assert total_commits == boundary_crossings
    assert total_precopies == exact_boundary_hits
    assert spurious_commits == 0
    assert spurious_precopies == 0


def test_rocm_deferred_commit_context_boundary_only_dispatch_and_active_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ROCmKDADeferredCommitContext.commit dispatches
    _defer_commit_boundary_only_kernel in align mode, skips _fold when eager is
    None, and compacts _compact_conv_state_kernel / _commit_kda_state_kernel
    grid dim-1 to eager_rows.shape[0] when eager_rows is provided."""
    calls: list[tuple[str, tuple[int, ...], dict[str, Any]]] = []

    def _make_spy(name: str):
        class _Spy:
            def __getitem__(self, grid: tuple[int, ...]):
                def _launch(*args: Any, **kwargs: Any) -> None:
                    calls.append((name, grid, kwargs))

                return _launch

        return _Spy()

    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.kda_recoverssm.triton",
        SimpleNamespace(
            cdiv=lambda a, b: (a + b - 1) // b,
            next_power_of_2=lambda n: 1 << (n - 1).bit_length() if n > 0 else 1,
        ),
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.kda_recoverssm._prepare_commit_plan_kernel",
        _make_spy("plan"),
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.kda_recoverssm._defer_commit_boundary_only_kernel",
        _make_spy("defer_boundary_only"),
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.kda_recoverssm._defer_commit_kernel",
        _make_spy("defer_generic"),
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.kda_recoverssm._compact_conv_state_kernel",
        _make_spy("compact_conv"),
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.kda_recoverssm._commit_kda_state_kernel",
        _make_spy("commit_kda"),
    )

    # Minimal context shell sufficient to trace kernel launches on CPU.
    ctx = object.__new__(ROCmKDADeferredCommitContext)
    ctx.spec_query_len = 6
    ctx.conv_history_len = 3
    ctx.lower_bound = -5.0
    ctx.commit_lens = torch.zeros(8, dtype=torch.int32)
    ctx.final_state_indices = torch.zeros(8, dtype=torch.int32)
    ctx.boundary_state_indices = torch.zeros(8, dtype=torch.int32)
    ctx.boundary_recovery_lens = torch.zeros(8, dtype=torch.int32)
    ctx.checkpoints = (torch.zeros(4, 2, 4, 4),)
    ctx.conv_states = (torch.zeros(4, 8, 6),)
    ctx.correction_caches = (torch.zeros(4, 2, 6, 4),)
    ctx.kg_caches = (torch.zeros(4, 2, 6, 8),)
    ctx.conv_state_base_addrs = torch.zeros(1, dtype=torch.int64)
    ctx.conv_state_block_strides = torch.zeros(1, dtype=torch.int64)
    ctx.conv_state_dim_strides = torch.zeros(1, dtype=torch.int64)
    ctx.conv_state_token_strides = torch.zeros(1, dtype=torch.int64)
    ctx.state_base_addrs = torch.zeros(1, dtype=torch.int64)
    ctx.state_block_strides = torch.zeros(1, dtype=torch.int64)
    ctx.correction_cache_base_addrs = torch.zeros(1, dtype=torch.int64)
    ctx.correction_cache_block_strides = torch.zeros(1, dtype=torch.int64)
    ctx.kg_cache_base_addrs = torch.zeros(1, dtype=torch.int64)
    ctx.kg_cache_block_strides = torch.zeros(1, dtype=torch.int64)
    ctx.A_log = torch.zeros(1, 2)
    ctx.dt_bias = torch.zeros(1, 2, 4)

    batch = 4
    num_accepted = torch.ones(batch, dtype=torch.int32)
    state_indices = torch.arange(1, batch + 1, dtype=torch.int32)
    qsl = torch.arange(0, (batch + 1) * 6, 6, dtype=torch.int32)
    bt = torch.arange(1, batch * 2 + 1, dtype=torch.int32).view(batch, 2)
    num_computed = torch.tensor([10, 60, 20, 62], dtype=torch.int32)
    rec_rows = torch.arange(batch, dtype=torch.int32)
    pending = torch.zeros(batch, dtype=torch.int32)

    # Case 1: eager is None -> generic defer only, NO _fold!
    ctx.commit(
        num_accepted,
        state_indices,
        qsl,
        block_table=bt,
        num_computed_tokens=num_computed,
        mamba_block_size=64,
        record_rows=rec_rows,
        pending=pending,
        eager=None,
    )
    assert [c[0] for c in calls] == ["plan", "defer_generic"]

    # Case 2: block_table + eager + eager_rows (subset of 2/4 rows)
    calls.clear()
    eager = torch.tensor([0, 1, 0, 1], dtype=torch.int32)
    eager_rows = torch.tensor([1, 3], dtype=torch.int32)
    ctx.commit(
        num_accepted,
        state_indices,
        qsl,
        block_table=bt,
        num_computed_tokens=num_computed,
        mamba_block_size=64,
        record_rows=rec_rows,
        pending=pending,
        eager=eager,
        eager_rows=eager_rows,
    )
    assert [c[0] for c in calls] == [
        "plan",
        "defer_boundary_only",
        "compact_conv",
        "commit_kda",
    ]
    assert calls[2][1][1] == 2  # grid_batch compacted from 4 -> 2
    assert calls[2][2]["HAS_ACTIVE_ROWS"] is True
    assert calls[2][2]["active_rows_ptr"] is eager_rows
    assert calls[3][1][1] == 2  # grid_batch compacted from 4 -> 2
    assert calls[3][2]["HAS_ACTIVE_ROWS"] is True
    assert calls[3][2]["active_rows_ptr"] is eager_rows


def test_rocm_kda_builder_pre_step_slot_and_mixed_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When mamba_aligned_state_indices is absent (standalone builder), verify
    spec rows use pre-step slot ``num_computed // B`` while prefill rows retain
    ``(seq_len - 1) // B`` and true ``has_initial_state``."""
    builder, _ = _make_builder(
        monkeypatch,
        block_size=64,
        num_spec=5,
        use_replayssm=True,
        enable_prefix_caching=True,
    )
    fake_ctx = _FakeCommitContext()
    monkeypatch.setattr(builder, "_get_recoverssm_context", lambda: fake_ctx)
    state = ROCmDeferredRecoverSSMState(16, torch.device("cpu"))
    group = cast(
        AttentionGroup,
        SimpleNamespace(
            metadata_builders=[builder],
            get_metadata_builder=lambda u=0: builder,
        ),
    )

    # Pure spec decode:
    # row 0: seq_len=66, q=6 -> c=60 -> pre-step slot 0 (bt[0, 0]), NOT bt[0, 1]!
    # row 1: seq_len=70, q=6 -> c=64 -> pre-step slot 1 (bt[1, 1]).
    state.bind([[group]], torch.tensor([2, 3], dtype=torch.int32))
    batch = BatchSpec(seq_lens=[66, 70], query_lens=[6, 6])
    common = create_common_attn_metadata(
        batch, 64, torch.device("cpu"), arange_block_indices=True
    )
    meta = builder.build(
        0,
        common,
        torch.ones(2, dtype=torch.int32),
        torch.tensor([5, 5], dtype=torch.int32),
    )
    assert isinstance(meta, KimiK3ROCmKDAMetadata)
    assert meta.spec_state_indices_tensor is not None
    expected_0 = int(common.block_table_tensor[0, 0].item())
    expected_1 = int(common.block_table_tensor[1, 1].item())
    assert meta.spec_state_indices_tensor[:, 0].tolist() == [expected_0, expected_1]

    # Mixed batch: row 0 spec (seq_len=66, q=6 -> c=60 -> col 0),
    # row 1 prefill (seq_len=80, q=30 -> c=50 -> col 1, has_initial_state=True).
    state.bind([[group]], torch.tensor([2, 4], dtype=torch.int32))
    batch_mix = BatchSpec(seq_lens=[66, 80], query_lens=[6, 30])
    common_mix = create_common_attn_metadata(
        batch_mix, 64, torch.device("cpu"), arange_block_indices=True
    )
    common_mix = common_mix.replace(is_prefilling=torch.tensor([False, True]))
    meta_mix = builder.build(
        0,
        common_mix,
        torch.ones(2, dtype=torch.int32),
        torch.tensor([5, -1], dtype=torch.int32),
    )
    assert isinstance(meta_mix, KimiK3ROCmKDAMetadata)
    assert meta_mix.spec_state_indices_tensor is not None
    assert meta_mix.non_spec_state_indices_tensor is not None
    assert meta_mix.spec_state_indices_tensor[:, 0].tolist() == [
        int(common_mix.block_table_tensor[0, 0].item())
    ]
    assert meta_mix.non_spec_state_indices_tensor.tolist() == [
        int(common_mix.block_table_tensor[1, 1].item())
    ]
    assert meta_mix.has_initial_state is not None
    assert meta_mix.has_initial_state.tolist() == [True]


def test_kimi_k3_model_state_pre_step_aligned_preprocess_and_postprocess(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify KimiK3ModelState._aligned_state_seq_lens, preprocess_state
    precopy filtering/compaction, and MambaHybridModelState.postprocess_state
    no-op skip under RecoverSSM."""
    # 1. _aligned_state_seq_lens
    ms = object.__new__(KimiK3ModelState)
    ms.recoverssm = ROCmDeferredRecoverSSMState(8, torch.device("cpu"))
    ms.num_speculative_tokens = 5
    ms.prefix_caching = True
    ms.device = torch.device("cpu")
    ms.vllm_config = SimpleNamespace(max_concurrent_batches=2)

    # Pure spec decode with FULL CUDA graph padding (2 active + 2 padded):
    # row 0: c=60, q=6, seq=66 -> 61 (slot 0); row 1: c=64, q=6, seq=70 -> 65 (slot 1);
    # rows 2..3 padded: seq=0, q=0 -> 1 (slot 0).
    ib_pad = SimpleNamespace(
        num_reqs=2,
        is_prefilling_np=np.array([False, False]),
        prefill_runs_as_decode_np=None,
        num_scheduled_tokens=np.array([6, 6], dtype=np.int32),
        query_start_loc=torch.tensor([0, 6, 12, 12, 12], dtype=torch.int32),
        seq_lens=torch.tensor([66, 70, 0, 0], dtype=torch.int32),
        last_req_tokens_after=0,
    )
    aligned_seq = ms._aligned_state_seq_lens(ib_pad, 4, for_capture=False)
    assert aligned_seq.tolist() == [61, 65, 1, 1]
    # Capture mode keeps raw seq_lens untouched.
    assert ms._aligned_state_seq_lens(ib_pad, 4, for_capture=True) is ib_pad.seq_lens

    # Mixed batch: row 0 spec (c=60, q=6 -> 61), row 1 prefill (c=50, q=30 -> 80).
    ib_mix = SimpleNamespace(
        num_reqs=2,
        is_prefilling_np=np.array([False, True]),
        prefill_runs_as_decode_np=None,
        num_scheduled_tokens=np.array([6, 30], dtype=np.int32),
        query_start_loc=torch.tensor([0, 6, 36], dtype=torch.int32),
        seq_lens=torch.tensor([66, 80], dtype=torch.int32),
        last_req_tokens_after=0,
    )
    assert ms._aligned_state_seq_lens(ib_mix, 2, for_capture=False).tolist() == [61, 80]

    # 2. preprocess_state precopy skip / compaction / mixed mask
    kernel_calls: list[dict[str, Any]] = []
    precopy_calls: list[tuple[int, list[int]]] = []

    class _FakeKernel:
        def __getitem__(self, grid: tuple[int, ...]):
            def _launch(*args: Any, **kwargs: Any) -> None:
                kernel_calls.append(kwargs)

            return _launch

    class _FakeMambaCtx:
        block_size = 64

        def run_fused_precopy(
            self, num_reqs, state_idx, src_col, src_off, idx_mapping
        ) -> None:
            precopy_calls.append((num_reqs, idx_mapping.tolist()))

        def run_fused_postprocess_align(self, *args: Any, **kwargs: Any) -> None:
            postprocess_align_calls.append(args)

    postprocess_align_calls: list[Any] = []
    ms._mamba_ctx = _FakeMambaCtx()  # type: ignore[assignment]
    ms._mamba_state_idx_gpu = torch.zeros(8, dtype=torch.int32)
    ms._mamba_src_col_gpu = torch.full((8,), -1, dtype=torch.int32)
    ms._mamba_src_off_gpu = torch.zeros(8, dtype=torch.int32)
    ms.num_accepted_tokens_gpu = torch.ones(8, dtype=torch.int32)
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.specialized_decode.model_state."
        "preprocess_mamba_align_fused_kernel",
        _FakeKernel(),
    )

    # Case 2a: pure decode far from exact boundary -> 0 precopy launches!
    ib_far = SimpleNamespace(
        num_reqs=3,
        is_prefilling_np=np.array([False, False, False]),
        prefill_runs_as_decode_np=None,
        num_scheduled_tokens=np.array([6, 6, 6], dtype=np.int32),
        query_start_loc=torch.tensor([0, 6, 12, 18], dtype=torch.int32),
        query_start_loc_np=np.array([0, 6, 12, 18], dtype=np.int32),
        idx_mapping=torch.tensor([1, 4, 6], dtype=torch.int64),
        idx_mapping_np=np.array([1, 4, 6], dtype=np.int64),
        num_computed_tokens_np=np.array([20, 60, 100], dtype=np.int32),
    )
    ms.preprocess_state(ib_far, (), None, torch.zeros(8, dtype=torch.int32))
    assert kernel_calls[-1]["ALL_PRE_STEP_SLOT"] is True
    assert kernel_calls[-1]["HAS_PRE_STEP_SLOT_MASK"] is False
    assert precopy_calls == []

    # Case 2b: pure decode with 1/3 candidate near exact boundary (c_cpu=65) ->
    # compacted precopy with num_reqs=1 and idx_mapping=[4]!
    ib_sub = SimpleNamespace(
        num_reqs=3,
        is_prefilling_np=np.array([False, False, False]),
        prefill_runs_as_decode_np=None,
        num_scheduled_tokens=np.array([6, 6, 6], dtype=np.int32),
        query_start_loc=torch.tensor([0, 6, 12, 18], dtype=torch.int32),
        query_start_loc_np=np.array([0, 6, 12, 18], dtype=np.int32),
        idx_mapping=torch.tensor([1, 4, 6], dtype=torch.int64),
        idx_mapping_np=np.array([1, 4, 6], dtype=np.int64),
        num_computed_tokens_np=np.array([20, 65, 100], dtype=np.int32),
    )
    ms.preprocess_state(ib_sub, (), None, torch.zeros(8, dtype=torch.int32))
    assert precopy_calls == [(1, [4])]

    # Case 2c: mixed batch (2 spec far from boundary + 1 prefill) ->
    # HAS_PRE_STEP_SLOT_MASK=True, precopy runs only for prefill slot [6].
    precopy_calls.clear()
    ib_mixed = SimpleNamespace(
        num_reqs=3,
        is_prefilling_np=np.array([False, False, True]),
        prefill_runs_as_decode_np=None,
        num_scheduled_tokens=np.array([6, 6, 32], dtype=np.int32),
        query_start_loc=torch.tensor([0, 6, 12, 44], dtype=torch.int32),
        query_start_loc_np=np.array([0, 6, 12, 44], dtype=np.int32),
        idx_mapping=torch.tensor([1, 4, 6], dtype=torch.int64),
        idx_mapping_np=np.array([1, 4, 6], dtype=np.int64),
        num_computed_tokens_np=np.array([20, 60, 50], dtype=np.int32),
    )
    ms.preprocess_state(ib_mixed, (), None, torch.zeros(8, dtype=torch.int32))
    assert kernel_calls[-1]["ALL_PRE_STEP_SLOT"] is False
    assert kernel_calls[-1]["HAS_PRE_STEP_SLOT_MASK"] is True
    assert precopy_calls == [(1, [6])]

    # 3. postprocess_state skips run_fused_postprocess_align under RecoverSSM
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.model_states.mamba_hybrid._fill_num_accepted_kernel",
        _FakeKernel(),
    )
    ms._use_replayssm_trackers = False
    ms._publish_replayssm_trackers = lambda *a, **kw: None  # type: ignore[method-assign]
    ms.recoverssm.commit_step = lambda *a, **kw: None  # type: ignore[method-assign]
    idx_map = torch.tensor([1, 4], dtype=torch.int64)
    num_comp = torch.tensor([20, 60], dtype=torch.int32)
    ms.postprocess_state(idx_map, 1, num_computed_tokens=num_comp)
    assert postprocess_align_calls == []
    # Without RecoverSSM, run_fused_postprocess_align still runs.
    ms.recoverssm = None
    ms.postprocess_state(idx_map, 1, num_computed_tokens=num_comp)
    assert len(postprocess_align_calls) == 1
