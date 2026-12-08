# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SM120 GlmMoeDsa DCP defaults and DCP prefill gather workspace."""

from types import SimpleNamespace

import pytest
import torch

from vllm.config import CacheConfig, KVTransferConfig, ParallelConfig
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    DCP_GATHER_PAGE_ROWS,
    DCPPrefillGather,
    dcp_prefill_gather_shard_rows,
)
from vllm.model_executor.models.config import GlmMoeDsaForCausalLM
from vllm.platforms import current_platform
from vllm.v1.attention.backends.mla import (
    flashinfer_mla_sparse_sm120 as sm120_mod,
)
from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 import (
    FlashInferMLASparseSM120Impl,
    _dcp_gather_workspace,
    _DCPGatherWorkspace,
)


def _make_glm_vllm_config(
    *,
    dcp_comm_backend: str | None = None,
    dcp_q_replicate: bool | None = None,
    cache_dtype: str = "auto",
) -> SimpleNamespace:
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        parallel_config=ParallelConfig(
            tensor_parallel_size=8,
            decode_context_parallel_size=8,
            dcp_comm_backend=dcp_comm_backend,
            dcp_q_replicate=dcp_q_replicate,
            distributed_executor_backend="external_launcher",
        ),
    )


def _make_gather_rows_config(
    *,
    max_model_len: int = 2_097_152,
    dcp_size: int = 8,
    cp_interleave: int = 1,
    dcp_interleave: int = 1,
    allow_auto_resolve: bool = True,
    block_size: int = 256,
    nixl_pd: bool = False,
) -> SimpleNamespace:
    kv_transfer_config = (
        KVTransferConfig(kv_connector="NixlPullConnector", kv_role="kv_producer")
        if nixl_pd
        else None
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=max_model_len),
        cache_config=CacheConfig(block_size=block_size),
        kv_transfer_config=kv_transfer_config,
        parallel_config=ParallelConfig(
            tensor_parallel_size=dcp_size,
            decode_context_parallel_size=dcp_size,
            cp_kv_cache_interleave_size=cp_interleave,
            dcp_kv_cache_interleave_size=dcp_interleave,
            _allow_auto_resolve_cp_interleave_size=allow_auto_resolve,
            distributed_executor_backend="external_launcher",
        ),
    )


@pytest.mark.parametrize(
    ("is_cuda", "family", "expected_backend", "expected_qrep", "expected_cache"),
    [
        (True, 120, "ag_rs", False, "auto"),
        (True, 100, "a2a", True, "fp8_e4m3"),
        (True, 90, "a2a", True, "auto"),
        (False, 120, "a2a", True, "auto"),
    ],
)
def test_glm_moe_dsa_dcp_defaults_by_platform(
    monkeypatch: pytest.MonkeyPatch,
    is_cuda: bool,
    family: int,
    expected_backend: str,
    expected_qrep: bool,
    expected_cache: str,
) -> None:
    monkeypatch.setattr(current_platform, "is_cuda", lambda: is_cuda)
    monkeypatch.setattr(
        current_platform,
        "is_device_capability_family",
        lambda cap, device_id=0: cap == family,
    )
    cfg = _make_glm_vllm_config()
    GlmMoeDsaForCausalLM.verify_and_update_config(cfg)  # type: ignore[arg-type]
    assert cfg.parallel_config.dcp_comm_backend == expected_backend
    assert cfg.parallel_config.dcp_q_replicate is expected_qrep
    assert cfg.cache_config.cache_dtype == expected_cache


@pytest.mark.parametrize(
    ("family", "user_backend", "user_qrep", "expected_backend", "expected_qrep"),
    [
        (120, "a2a", None, "a2a", False),
        (120, None, True, "ag_rs", True),
        (120, "a2a", True, "a2a", True),
        (100, "ag_rs", None, "ag_rs", True),
        (100, None, False, "a2a", False),
        (100, "ag_rs", False, "ag_rs", False),
    ],
)
def test_glm_moe_dsa_dcp_defaults_preserve_user_overrides(
    monkeypatch: pytest.MonkeyPatch,
    family: int,
    user_backend: str | None,
    user_qrep: bool | None,
    expected_backend: str,
    expected_qrep: bool,
) -> None:
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        current_platform,
        "is_device_capability_family",
        lambda cap, device_id=0: cap == family,
    )
    cfg = _make_glm_vllm_config(
        dcp_comm_backend=user_backend,
        dcp_q_replicate=user_qrep,
    )
    GlmMoeDsaForCausalLM.verify_and_update_config(cfg)  # type: ignore[arg-type]
    assert cfg.parallel_config.dcp_comm_backend == expected_backend
    assert cfg.parallel_config.dcp_q_replicate is expected_qrep


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(120),
    reason="SM120 hardware default check",
)
def test_glm_moe_dsa_dcp_defaults_on_sm120_hardware() -> None:
    cfg = _make_glm_vllm_config()
    GlmMoeDsaForCausalLM.verify_and_update_config(cfg)  # type: ignore[arg-type]
    assert cfg.parallel_config.dcp_comm_backend == "ag_rs"
    assert cfg.parallel_config.dcp_q_replicate is False


def test_dcp_prefill_gather_shard_rows_accounts_for_auto_interleave() -> None:
    rows_1 = dcp_prefill_gather_shard_rows(
        _make_gather_rows_config(cp_interleave=1, nixl_pd=False)  # type: ignore[arg-type]
    )
    rows_256 = dcp_prefill_gather_shard_rows(
        _make_gather_rows_config(cp_interleave=256, nixl_pd=False)  # type: ignore[arg-type]
    )
    assert rows_1 == 262_208
    assert rows_256 == 266_240
    assert (
        dcp_prefill_gather_shard_rows(
            _make_gather_rows_config(  # type: ignore[arg-type]
                cp_interleave=1, block_size=256, allow_auto_resolve=True, nixl_pd=True
            )
        )
        == rows_256
    )
    assert (
        dcp_prefill_gather_shard_rows(
            _make_gather_rows_config(  # type: ignore[arg-type]
                cp_interleave=1, block_size=256, allow_auto_resolve=False, nixl_pd=True
            )
        )
        == rows_1
    )
    assert dcp_prefill_gather_shard_rows(
        _make_gather_rows_config(  # type: ignore[arg-type]
            cp_interleave=1,
            dcp_interleave=64,
            block_size=64,
            allow_auto_resolve=False,
            nixl_pd=True,
        )
    ) == dcp_prefill_gather_shard_rows(
        _make_gather_rows_config(cp_interleave=64, nixl_pd=False)  # type: ignore[arg-type]
    )


def test_dcp_gather_workspace_steady_state_and_dbo_slot_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sm120_mod, "_DCP_GATHER_WORKSPACES", {})
    device = torch.device("cpu")

    ws_layer0 = _dcp_gather_workspace(128, 4, 32, 2, device)
    ws_layer1 = _dcp_gather_workspace(128, 4, 32, 2, device)
    assert ws_layer0 is ws_layer1
    assert len(ws_layer0) == 2

    s0_a, g0_a = ws_layer0.get_slot(0, 64)
    s0_b, g0_b = ws_layer0.get_slot(0, 128)
    assert (s0_a.shape, g0_a.shape) == ((64, 32), (256, 32))
    assert (s0_b.shape, g0_b.shape) == ((128, 32), (512, 32))
    assert (s0_a.data_ptr(), g0_a.data_ptr()) == (s0_b.data_ptr(), g0_b.data_ptr())

    s1_orig, g1_orig = ws_layer0[1]
    s1_orig.fill_(7)
    g1_orig.fill_(11)
    s1_ptrs = (s1_orig.data_ptr(), g1_orig.data_ptr())

    s0_grown, g0_grown = ws_layer0.get_slot(0, 256)
    assert (s0_grown.shape, g0_grown.shape) == ((256, 32), (1024, 32))
    assert ws_layer1[0][0].shape == (256, 32)

    s0_reuse, g0_reuse = ws_layer1.get_slot(0, 192)
    assert (s0_reuse.data_ptr(), g0_reuse.data_ptr()) == (
        s0_grown.data_ptr(),
        g0_grown.data_ptr(),
    )

    assert (ws_layer0[1][0].data_ptr(), ws_layer0[1][1].data_ptr()) == s1_ptrs
    assert ws_layer0[1][0].shape == (128, 32)
    assert torch.all(ws_layer0[1][0] == 7)
    assert torch.all(ws_layer0[1][1] == 11)

    ws_layer0.ensure_capacity(256)
    assert ws_layer0[0][0].data_ptr() == s0_grown.data_ptr()
    assert (ws_layer0[1][0].shape, ws_layer0[1][1].shape) == ((256, 32), (1024, 32))


@pytest.mark.parametrize(
    "device_type",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not current_platform.is_device_capability_family(120),
                reason="SM120 GPU required",
            ),
        ),
    ],
)
def test_forward_mqa_dcp_gathered_grows_workspace_and_isolates_dbo_slots(
    monkeypatch: pytest.MonkeyPatch,
    device_type: str,
) -> None:
    device = torch.device(device_type)
    row_bytes, world_size, block_size, num_blocks = 16, 2, 64, 8
    initial_rows, grown_rows, num_rows = 64, 192, 130

    workspace = _DCPGatherWorkspace(
        initial_rows, world_size, row_bytes, slots=2, device=device
    )
    slot1_ptrs = (workspace[1][0].data_ptr(), workspace[1][1].data_ptr())
    workspace[1][0].fill_(42)

    impl = FlashInferMLASparseSM120Impl.__new__(FlashInferMLASparseSM120Impl)
    impl.dcp_world_size = world_size
    impl.dcp_rank = 0
    impl.dcp_gather_workspace = workspace
    impl.init_topk_indices_buffer(
        None, torch.zeros((4, 8), dtype=torch.int32, device=device)
    )

    recorded: dict[str, object] = {}

    class _FakeDCPGroup:
        def all_gather_into(
            self, output: torch.Tensor, input_: torch.Tensor
        ) -> torch.Tensor:
            recorded["all_gather_shapes"] = (tuple(input_.shape), tuple(output.shape))
            output[: input_.shape[0]].copy_(input_)
            output[input_.shape[0] :].copy_(input_)
            return output

    def _fake_run_sparse_kernel(
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        topk_indices_physical: torch.Tensor,
        valid_counts: torch.Tensor | None = None,
        return_lse: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        recorded["kernel_kv_shape"] = tuple(kv_cache.shape)
        recorded["return_lse"] = return_lse
        return torch.zeros(
            (q.shape[0], q.shape[1], 8), dtype=q.dtype, device=device
        ), None

    monkeypatch.setattr(sm120_mod, "dbo_current_ubatch_id", lambda: 0)
    monkeypatch.setattr(
        sm120_mod, "dbo_comm_handoff", lambda fn, *args, **kwargs: fn(*args, **kwargs)
    )
    monkeypatch.setattr(sm120_mod, "get_dcp_group", lambda: _FakeDCPGroup())
    monkeypatch.setattr(
        sm120_mod,
        "triton_convert_req_index_to_global_index",
        lambda req_ids, block_table, topk, **kwargs: topk,
    )
    monkeypatch.setattr(impl, "_run_sparse_kernel", _fake_run_sparse_kernel)

    kv_cache = torch.arange(
        num_blocks * block_size * row_bytes, dtype=torch.uint8, device=device
    ).view(num_blocks, block_size, row_bytes)
    rows_idx = torch.arange(num_rows, dtype=torch.int32, device=device)
    gather = DCPPrefillGather(
        workspace_starts=torch.tensor([0], dtype=torch.int32, device=device),
        local_blocks=(rows_idx // block_size) % num_blocks,
        local_offsets=rows_idx % block_size,
        num_rows=num_rows,
        shard_rows=grown_rows,
    )
    attn_metadata = SimpleNamespace(
        block_size=block_size,
        topk_start=0,
        req_id_per_token=torch.zeros(4, dtype=torch.int32, device=device),
        block_table=torch.arange(num_blocks, dtype=torch.int32, device=device)[None],
        cp_kv_cache_interleave_size=256,
    )
    q = torch.zeros((4, 2, 16), dtype=torch.bfloat16, device=device)

    out = impl.forward_mqa_dcp_gathered(
        q,
        kv_cache,
        attn_metadata,
        gather,
        None,  # type: ignore[arg-type]
    )

    assert out.shape == (4, 2, 8)
    assert recorded["all_gather_shapes"] == (
        (grown_rows, row_bytes),
        (world_size * grown_rows, row_bytes),
    )
    assert recorded["kernel_kv_shape"] == (
        world_size * grown_rows // DCP_GATHER_PAGE_ROWS,
        DCP_GATHER_PAGE_ROWS,
        row_bytes,
    )
    assert recorded["return_lse"] is False
    assert workspace[0][0].shape == (grown_rows, row_bytes)
    assert torch.equal(
        workspace[0][0][:num_rows], kv_cache.view(-1, row_bytes)[:num_rows]
    )
    assert (workspace[1][0].data_ptr(), workspace[1][1].data_ptr()) == slot1_ptrs
    assert torch.all(workspace[1][0] == 42)
