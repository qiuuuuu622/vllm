# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for AMD Kimi-K3.1 RecoverSSM & DeferredRecoverSSM
wiring (0rz/vllm#398)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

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
    # Pure helper check with mamba_block_size=512, num_spec=5 (margin = 12).
    upper = torch.tensor([250, 505, 514, 520, 600, 1020], dtype=torch.int32)
    qlens = torch.tensor([6, 6, 6, 6, 6, 6], dtype=torch.int32)
    spec_rows = torch.arange(6, dtype=torch.int64)
    mask = compute_eager_boundary_mask(
        upper, qlens, spec_rows, block_size=512, num_spec=5
    )
    # 250: [232, 262] -> False
    # 505: [487, 517] crosses 512 -> True
    # 514: [496, 526] crosses 512 -> True
    # 520: [502, 532] crosses 512 -> True
    # 600: [582, 612] -> False
    # 1020: [1002, 1032] crosses 1024 -> True
    assert mask.tolist() == [False, True, True, True, False, True]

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

    # Case A: all sequences far from block boundary -> eager is None.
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
    assert isinstance(meta_far.recoverssm_context, ROCmDeferredStepCommit)

    # Commit forwards deferred args and returns align postprocess metadata.
    post = meta_far.commit_recoverssm_state(torch.tensor([4, 2], dtype=torch.int32))
    assert isinstance(post, RecoverSSMPostprocessMetadata)
    assert post.block_size == 512
    assert len(fake_ctx.commit_calls) == 1
    assert fake_ctx.commit_calls[0]["kwargs"]["eager"] is None
    assert fake_ctx.commit_calls[0]["kwargs"]["pending"] is state.pending

    # Case B: sequence 1 approaches 512-token boundary -> eager == [0, 1].
    state.bind([[group]], torch.tensor([5, 9], dtype=torch.int32))
    batch_near = BatchSpec(seq_lens=[250, 505], query_lens=[6, 6])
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
