# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for Engram lookup throttling/dequant and replay shard all_gatherv."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import vllm.models.deepseek_v41.common.engram as engram_mod
import vllm.models.deepseek_v41.nvidia.model as dsv41_model
from vllm.models.deepseek_v41.common.engram import (
    _engram_lookup_launch_config,
    _engram_lookup_thresholds,
)
from vllm.models.deepseek_v41.decoder_replay_layers import ReplayBatch
from vllm.models.deepseek_v41.nvidia.model import DeepseekV4Model, _per_dtype
from vllm.models.deepseek_v41.nvidia.model_state import replay_shard_row_sizes


@pytest.mark.parametrize(
    ("rows", "num_sms", "cpu_offload", "background", "cap", "expected"),
    [
        # SM120 (188 SMs) prefill M=8192 (24576 rows): background host-offload caps
        # concurrency to 16 CTAs x 16 rows (256 in-flight rows, 4 warps).
        (24576, 188, True, True, 16, (16, 16, 4)),
        # Decode M=16 (48 rows): 3 CTAs x 16 rows, unchanged.
        (48, 188, True, True, 16, (3, 16, 4)),
        # Cap=0 restores legacy uncapped half-SM 128-row geometry for A/B testing.
        (24576, 188, True, True, 0, (94, 128, 8)),
        # Inline host lookup keeps full SM width.
        (24576, 188, True, False, 16, (188, 128, 8)),
        (6096, 188, True, False, 16, (188, 16, 4)),
        # HBM tables are unaffected by host-offload prefetch cap.
        (24576, 188, False, True, 16, (94, 128, 8)),
        (24576, 188, False, False, 16, (188, 128, 8)),
    ],
)
def test_engram_lookup_launch_config(
    rows: int,
    num_sms: int,
    cpu_offload: bool,
    background: bool,
    cap: int,
    expected: tuple[int, int, int],
) -> None:
    assert (
        _engram_lookup_launch_config(
            rows=rows,
            num_sms=num_sms,
            cpu_offload=cpu_offload,
            background=background,
            prefetch_max_ctas=cap,
        )
        == expected
    )


@pytest.mark.parametrize("dim", [32, 64, 256])
def test_engram_vectorized_scale_broadcast_and_fp4_interleave_bit_exact(
    dim: int,
) -> None:
    """Block-scale reshape broadcast and FP4 interleave match reference bit-exactly."""
    torch.manual_seed(0)
    rows, quant_block = 37, 32
    num_scales = dim // quant_block

    fp8_vals = (torch.randn(rows, dim) * 4).to(torch.float8_e4m3fn)
    scale_bytes = torch.randint(120, 134, (rows, num_scales), dtype=torch.uint8)
    scale_f32 = (scale_bytes.to(torch.int32) << 23).view(torch.float32)

    # Legacy scalar-expanded scale load vs new [rows, num_scales] broadcast.
    scale_cols = torch.arange(dim) // quant_block
    legacy = (fp8_vals.float() * scale_f32[:, scale_cols]).to(torch.bfloat16)
    vectorized = (
        (
            fp8_vals.float().reshape(rows, num_scales, quant_block)
            * scale_f32[:, :, None]
        )
        .reshape(rows, dim)
        .to(torch.bfloat16)
    )
    assert torch.equal(vectorized, legacy)

    # FP4 packed byte single-load + interleave vs legacy cols // 2 dual load.
    packed = torch.randint(0, 256, (rows, dim // 2), dtype=torch.uint8).to(torch.int32)
    cols = torch.arange(dim)
    legacy_nib = torch.where(
        cols[None, :] % 2 == 0,
        packed[:, cols // 2] & 0xF,
        (packed[:, cols // 2] >> 4) & 0xF,
    )
    interleaved_nib = torch.stack((packed & 0xF, (packed >> 4) & 0xF), dim=-1).reshape(
        rows, dim
    )
    assert torch.equal(interleaved_nib, legacy_nib)


def test_per_dtype_handles_zero_row_shards() -> None:
    zero_a = torch.empty(0, 4, dtype=torch.bfloat16)
    zero_b = torch.empty(0, 2, 4, dtype=torch.bfloat16)
    zero_c = torch.empty(0, 3, dtype=torch.float32)

    def _gather(t: torch.Tensor) -> torch.Tensor:
        return torch.ones((5, t.shape[1]), dtype=t.dtype)

    out_a, out_b, out_c = _per_dtype((zero_a, zero_b, zero_c), _gather)
    assert out_a.shape == (5, 4) and out_a.dtype == torch.bfloat16
    assert out_b.shape == (5, 2, 4) and out_b.dtype == torch.bfloat16
    assert out_c.shape == (5, 3) and out_c.dtype == torch.float32


@pytest.mark.parametrize(
    ("query_start_loc", "kept_lens", "num_padded", "tp_size", "expected_sizes"),
    [
        # Single 4096-token prompt keeping last 128 rows: only rank 3 owns rows.
        ([0, 4096], [128], 8192, 8, (0, 0, 0, 128, 0, 0, 0, 0)),
        # Request straddling shard boundary (shard=1024): [960, 1088) splits 64/64.
        ([0, 1088], [128], 8192, 8, (64, 64, 0, 0, 0, 0, 0, 0)),
        # Multi-request batch spread across ranks.
        (
            [0, 2000, 5000, 8192],
            [128, 128, 128],
            8192,
            8,
            (0, 128, 0, 0, 128, 0, 0, 128),
        ),
    ],
)
def test_replay_shard_row_sizes_matches_gpu_rows(
    query_start_loc: list[int],
    kept_lens: list[int],
    num_padded: int,
    tp_size: int,
    expected_sizes: tuple[int, ...],
) -> None:
    qsl = np.asarray(query_start_loc, dtype=np.int32)
    kept = np.asarray(kept_lens, dtype=np.int32)
    sizes, shard = replay_shard_row_sizes(qsl, kept, num_padded, tp_size)
    assert sizes == expected_sizes
    assert shard == num_padded // tp_size

    # Verify against explicit sorted row list produced by _gather_replay_batch_kernel.
    rows = np.concatenate(
        [np.arange(qsl[i + 1] - kept[i], qsl[i + 1]) for i in range(len(kept))]
    )
    for r in range(tp_size):
        assert int(((rows >= r * shard) & (rows < (r + 1) * shard)).sum()) == sizes[r]


@pytest.mark.parametrize("use_gatherv", [True, False])
def test_replay_from_shards_all_gatherv_matches_all_reduce_bit_exact(
    monkeypatch: pytest.MonkeyPatch, use_gatherv: bool
) -> None:
    """Owned-row all_gatherv matches zero-padded all_reduce bit-exactly on 8 ranks."""
    torch.manual_seed(42)
    tp_size, shard, dim, hc = 8, 16, 32, 4
    total_tokens = tp_size * shard

    full_hidden = torch.randn(total_tokens, dim, dtype=torch.bfloat16)
    full_resid = torch.randn(total_tokens, hc, dim, dtype=torch.bfloat16)
    full_post = torch.randn(total_tokens, hc, dtype=torch.float32)
    full_res_m = torch.randn(total_tokens, hc, hc, dtype=torch.float32)
    full_pre = torch.randn(total_tokens, hc, dtype=torch.float32)
    full_pos = torch.arange(total_tokens, dtype=torch.int64)

    # Two requests: [28..36) straddles ranks 1 & 2; [120..128) on rank 7;
    # ranks 0, 3, 4, 5, 6 own 0 rows.
    qsl = np.asarray([0, 36, 128], dtype=np.int32)
    kept = np.asarray([8, 8], dtype=np.int32)
    sizes, expected_shard = replay_shard_row_sizes(qsl, kept, total_tokens, tp_size)
    assert sizes == (0, 4, 4, 0, 0, 0, 0, 8)
    rows = torch.tensor(list(range(28, 36)) + list(range(120, 128)), dtype=torch.int64)

    # Simulate 8-rank collective execution by capturing each rank's inputs first.
    sent_by_call: list[list[torch.Tensor]] = []
    call_kinds: list[str] = []

    def _run_phase(collect_only: bool) -> list[list[torch.Tensor]]:
        outputs: list[list[torch.Tensor]] = []
        for rank in range(tp_size):

            class FakePyNccl:
                def __init__(self, r: int) -> None:
                    self._r = r
                    self._idx = 0

                def all_gatherv(self, out, inp, split_sizes):
                    assert list(split_sizes) == list(sizes)
                    idx = self._idx
                    self._idx += 1
                    if collect_only:
                        if idx == len(sent_by_call):
                            sent_by_call.append([None] * tp_size)  # type: ignore[list-item]
                            call_kinds.append("all_gatherv")
                        sent_by_call[idx][self._r] = inp.clone()
                    else:
                        out.copy_(torch.cat(sent_by_call[idx], dim=0))

                def all_reduce(self, tensor):
                    idx = self._idx
                    self._idx += 1
                    if collect_only:
                        if idx == len(sent_by_call):
                            sent_by_call.append([None] * tp_size)  # type: ignore[list-item]
                            call_kinds.append("all_reduce")
                        sent_by_call[idx][self._r] = tensor.clone()
                        return tensor
                    return torch.stack(sent_by_call[idx], dim=0).sum(dim=0)

            group = SimpleNamespace(
                rank_in_group=rank,
                world_size=tp_size,
                ranks=list(range(tp_size)),
                device_communicator=SimpleNamespace(pynccl_comm=FakePyNccl(rank)),
            )
            monkeypatch.setattr(
                dsv41_model, "get_token_parallel_group", lambda g=group: g
            )
            monkeypatch.setattr(dsv41_model, "get_tp_group", lambda g=group: g)
            monkeypatch.setattr(
                dsv41_model,
                "sp_shard",
                lambda t, r=rank: t[r * shard : (r + 1) * shard],
            )
            monkeypatch.setattr(dsv41_model, "dbo_comm_handoff", lambda fn, t: fn(t))

            model = DeepseekV4Model.__new__(DeepseekV4Model)
            model.decoder_replay_start = 0
            model.layers = [SimpleNamespace(write_kv=Mock())]
            replay_batch = ReplayBatch(
                rows=rows,
                forward_context=None,  # type: ignore[arg-type]
                shard_write=True,
                shard_row_sizes=sizes if use_gatherv else None,
                shard_size=expected_shard if use_gatherv else 0,
            )
            model.decoder_replay_layers = SimpleNamespace(
                replay_batch=replay_batch,
                run_rows=lambda args, _n: args,
            )
            sl = slice(rank * shard, (rank + 1) * shard)
            res = model._replay_from_shards(
                full_hidden[sl],
                full_pos,
                None,
                full_pre[sl],
                full_post[sl],
                full_res_m[sl],
                full_resid[sl],
            )
            outputs.append(res)
        return outputs

    _run_phase(collect_only=True)
    results = _run_phase(collect_only=False)
    assert call_kinds == (
        ["all_gatherv", "all_gatherv"] if use_gatherv else ["all_reduce", "all_reduce"]
    )
    for res in results:
        hidden, pos, inp_ids, pre, post, res_m, resid = res
        assert inp_ids is None
        assert torch.equal(hidden, full_hidden.index_select(0, rows))
        assert torch.equal(resid, full_resid.index_select(0, rows))
        assert torch.equal(post, full_post.index_select(0, rows))
        assert torch.equal(res_m, full_res_m.index_select(0, rows))
        assert torch.equal(pre, full_pre.index_select(0, rows))
        assert torch.equal(pos, full_pos.index_select(0, rows))


def test_engram_sm120_thresholds_and_default_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engram_mod.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(engram_mod.current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(
        engram_mod.current_platform,
        "is_device_capability_family",
        lambda fam, *_args: fam == 120,
    )
    assert _engram_lookup_thresholds(torch.device("cpu")) == (32768, None)

    monkeypatch.delenv("VLLM_ENGRAM_PREFETCH_MAX_CTAS", raising=False)
    assert _engram_lookup_launch_config(
        rows=264960, num_sms=188, cpu_offload=True, background=True
    ) == (8, 16, 4)

    # Explicit environment override still takes precedence.
    monkeypatch.setenv("VLLM_ENGRAM_PREFETCH_MAX_CTAS", "16")
    monkeypatch.setattr(engram_mod.envs, "VLLM_ENGRAM_PREFETCH_MAX_CTAS", 16)
    assert _engram_lookup_launch_config(
        rows=264960, num_sms=188, cpu_offload=True, background=True
    ) == (16, 16, 4)


def test_run_layers_fires_deferred_engram_prep_before_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    class _FakeEngram:
        def __init__(self, idx: int) -> None:
            self.layer_hash_index = idx

        def prepare_embeddings(self, hashes: torch.Tensor) -> None:
            events.append(f"prep_{self.layer_hash_index}_{hashes.shape[0]}")

    def _make_layer(lid: int):
        def _call(
            hidden,
            positions,
            input_ids,
            pre_mix,
            post_mix,
            res_mix,
            residual,
            *_args,
            **_kwargs,
        ):
            events.append(f"layer_{lid}")
            return hidden, residual, post_mix, res_mix, pre_mix, None

        return _call

    model = DeepseekV4Model.__new__(DeepseekV4Model)
    model.layers = [_make_layer(i) for i in range(4)]  # type: ignore[assignment]
    model.aux_hidden_state_layers = ()
    model.use_sequence_parallel = False
    model.token_parallel_step = False
    model.token_parallel_end = 0
    monkeypatch.setattr(model, "_mega_gate_metadata", lambda _ids: None)

    t = torch.zeros((2, 4))
    gathered = torch.zeros((2, 2, 3), dtype=torch.int64)
    model._run_layers(
        range(0, 4),
        t,
        torch.arange(2),
        None,
        t,
        t,
        t,
        t,
        {},
        deferred_engram_prep={2: [_FakeEngram(1)]},
        gathered_engram_hashes=gathered,
    )
    assert events == ["layer_0", "layer_1", "prep_1_2", "layer_2", "layer_3"]
