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
    monkeypatch.delenv("VLLM_ENGRAM_SORT_MIN_ROWS", raising=False)
    assert _engram_lookup_thresholds(torch.device("cpu")) == (8192, None)

    monkeypatch.setenv("VLLM_ENGRAM_SORT_MIN_ROWS", "32768")
    assert _engram_lookup_thresholds(torch.device("cpu")) == (32768, None)

    monkeypatch.setenv("VLLM_ENGRAM_SORT_MIN_ROWS", "-1")
    assert _engram_lookup_thresholds(torch.device("cpu")) == (None, None)
    monkeypatch.delenv("VLLM_ENGRAM_SORT_MIN_ROWS", raising=False)

    monkeypatch.delenv("VLLM_ENGRAM_PREFETCH_MAX_CTAS", raising=False)
    monkeypatch.delenv("VLLM_ENGRAM_PREFETCH_BLOCK_R", raising=False)
    assert _engram_lookup_launch_config(
        rows=264960, num_sms=188, cpu_offload=True, background=True
    ) == (8, 32, 8)

    # Explicit environment overrides still take precedence.
    monkeypatch.setenv("VLLM_ENGRAM_PREFETCH_MAX_CTAS", "16")
    monkeypatch.setattr(engram_mod.envs, "VLLM_ENGRAM_PREFETCH_MAX_CTAS", 16)
    assert _engram_lookup_launch_config(
        rows=264960, num_sms=188, cpu_offload=True, background=True
    ) == (16, 32, 8)

    monkeypatch.delenv("VLLM_ENGRAM_PREFETCH_MAX_CTAS", raising=False)
    monkeypatch.setenv("VLLM_ENGRAM_PREFETCH_BLOCK_R", "16")
    assert _engram_lookup_launch_config(
        rows=264960, num_sms=188, cpu_offload=True, background=True
    ) == (8, 16, 4)


def test_run_layers_fires_deferred_engram_prep_before_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    class _FakeEngram:
        def __init__(self, idx: int, layer_id: int | None = None) -> None:
            self.layer_hash_index = idx
            self.layer_id = layer_id
            self._prefetch_stream = object() if layer_id is not None else None

        def prepare_embeddings(self, hashes: torch.Tensor) -> None:
            events.append(f"prep_{self.layer_hash_index}_{hashes.shape[0]}")

    attn_in_flight: list[tuple[int, bool]] = []

    def _make_layer(lid: int):
        attn = SimpleNamespace(_engram_in_flight=False)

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
            attn_in_flight.append((lid, bool(attn._engram_in_flight)))
            events.append(f"layer_{lid}")
            return hidden, residual, post_mix, res_mix, pre_mix, None

        _call.attn = attn  # type: ignore[attr-defined]
        return _call

    model = DeepseekV4Model.__new__(DeepseekV4Model)
    torch.nn.Module.__init__(model)
    model.layers = [_make_layer(i) for i in range(5)]  # type: ignore[assignment]
    model.aux_hidden_state_layers = ()
    model.use_sequence_parallel = False
    model.token_parallel_step = False
    model.token_parallel_end = 0
    monkeypatch.setattr(model, "_mega_gate_metadata", lambda _ids: None)

    t = torch.zeros((2, 4))
    gathered = torch.zeros((2, 2, 3), dtype=torch.int64)
    # Schedule layer_id=4 two layers early at idx=2: layers 2 & 3 see
    # _engram_in_flight=True, and layer 4 clears it upon consumption.
    model._run_layers(
        range(0, 5),
        t,
        torch.arange(2),
        None,
        t,
        t,
        t,
        t,
        {},
        deferred_engram_prep={2: [_FakeEngram(1, layer_id=4)]},
        gathered_engram_hashes=gathered,
    )
    assert events == ["layer_0", "layer_1", "prep_1_2", "layer_2", "layer_3", "layer_4"]
    assert attn_in_flight == [
        (0, False),
        (1, False),
        (2, True),
        (3, True),
        (4, False),
    ]


def test_engram_try_precompute_wkv_cublas_and_finish_from_precomputed_wkv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `Engram.try_precompute_wkv_cublas` guard checks and
    `finish_from_precomputed_wkv` aligned/tail precomputed paths."""
    from vllm.model_executor.kernels.linear.mxfp8 import b12x as b12x_mod

    class _FakeCudaTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, base: torch.Tensor) -> _FakeCudaTensor:
            return torch.Tensor._make_subclass(cls, base)

        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    dim, hc_mult = 16, 4
    out_width = (hc_mult + 1) * dim

    def _make_engram(*, cls=engram_mod.Engram):
        eng = object.__new__(cls)
        torch.nn.Module.__init__(eng)
        eng.dim = dim
        eng.hc_mult = hc_mult
        eng._batch = None
        eng.kv_shards = 1
        eng._gather_columns = None
        eng.use_sequence_parallel = False
        eng.wkv_row = None
        eng.embed_tokens = SimpleNamespace(tp_size=1, dp_size=1)

        wkv = object.__new__(engram_mod.ColumnParallelLinear)
        torch.nn.Module.__init__(wkv)
        wkv.requires_unquantized_input = False
        wkv.bias = None
        wkv.gather_output = False
        wkv.return_bias = False
        wkv.output_size_per_partition = out_width
        wkv.quant_method = SimpleNamespace(
            kernel=object.__new__(b12x_mod.B12xMxfp8LinearKernel)
        )
        wkv.b12x_mxfp8_packed_weight = object()
        eng.wkv = wkv
        return eng

    eng = _make_engram()
    cublas_calls: list[tuple[int, int]] = []
    cublas_result = [True]

    def _fake_cublas_out(
        layer, x: torch.Tensor, out: torch.Tensor, *, allow_capture: bool = False
    ) -> bool:
        del allow_capture
        assert layer is eng.wkv
        cublas_calls.append((int(x.shape[0]), int(out.shape[1])))
        if not cublas_result[0]:
            return False
        out.copy_(x[:, :1].expand_as(out) * 2.0)
        return True

    monkeypatch.setattr(
        b12x_mod, "apply_cublas_mxfp8_packed_linear_out", _fake_cublas_out
    )
    monkeypatch.setattr(engram_mod.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def _fake_embed(hash_ids: torch.Tensor) -> torch.Tensor:
        rows = int(hash_ids.shape[0])
        vals = torch.arange(1, rows + 1, dtype=torch.bfloat16).view(rows, 1, 1)
        return vals.expand(rows, 2, 8).contiguous()

    monkeypatch.setattr(eng, "embed", _fake_embed)

    # 1. Guard rejections.
    hash_cpu = torch.zeros((32, 2), dtype=torch.int64)
    assert eng.try_precompute_wkv_cublas(hash_cpu) is None

    hash_small = _FakeCudaTensor(torch.zeros((15, 2), dtype=torch.int64))
    assert eng.try_precompute_wkv_cublas(hash_small) is None

    hash_32 = _FakeCudaTensor(torch.zeros((32, 2), dtype=torch.int64))

    class _EngramSub(engram_mod.Engram):
        pass

    assert _make_engram(cls=_EngramSub).try_precompute_wkv_cublas(hash_32) is None

    eng._batch = object()
    assert eng.try_precompute_wkv_cublas(hash_32) is None
    eng._batch = None

    eng.kv_shards = 2
    assert eng.try_precompute_wkv_cublas(hash_32) is None
    eng.kv_shards = 1

    eng.use_sequence_parallel = True
    assert eng.try_precompute_wkv_cublas(hash_32) is None
    eng.use_sequence_parallel = False

    eng.embed_tokens = SimpleNamespace(tp_size=2, dp_size=1)
    assert eng.try_precompute_wkv_cublas(hash_32) is None
    eng.embed_tokens = SimpleNamespace(tp_size=1, dp_size=1)

    eng.wkv_row = object()
    monkeypatch.setattr(engram_mod, "ROW_PARALLEL_WKV_MAX_ROWS", 32)
    assert eng.try_precompute_wkv_cublas(hash_32) is None
    eng.wkv_row = None

    monkeypatch.setattr(engram_mod.envs, "VLLM_BATCH_INVARIANT", True)
    assert eng.try_precompute_wkv_cublas(hash_32) is None
    monkeypatch.setattr(engram_mod.envs, "VLLM_BATCH_INVARIANT", False)

    eng.wkv.b12x_mxfp8_packed_weight = None
    assert eng.try_precompute_wkv_cublas(hash_32) is None
    eng.wkv.b12x_mxfp8_packed_weight = object()

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert eng.try_precompute_wkv_cublas(hash_32) is None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    cublas_result[0] = False
    assert eng.try_precompute_wkv_cublas(hash_32) is None
    cublas_result[0] = True
    assert len(cublas_calls) == 1

    # 2. Aligned path (32 rows -> emb_tail is None, wkv forward never called).
    cublas_calls.clear()
    post_calls: list[dict[str, object]] = []

    def _fake_post_wkv(hidden_states, kv, token_mask, num_kv_tokens, *, sharded):
        post_calls.append(
            {
                "kv": kv.clone(),
                "num_kv_tokens": num_kv_tokens,
                "sharded": sharded,
                "token_mask": token_mask,
            }
        )
        return hidden_states

    wkv_tail_calls: list[int] = []

    def _fake_wkv_forward(x: torch.Tensor) -> torch.Tensor:
        wkv_tail_calls.append(int(x.shape[0]))
        return x[:, :1].expand(x.shape[0], out_width) * 2.0

    monkeypatch.setattr(eng, "_post_wkv", _fake_post_wkv)
    monkeypatch.setattr(eng.wkv, "forward", _fake_wkv_forward)

    pre = eng.try_precompute_wkv_cublas(hash_32)
    assert pre is not None
    kv_32, tail_32 = pre
    assert tail_32 is None
    assert kv_32.shape == (32, out_width)
    assert cublas_calls == [(32, out_width)]

    hidden_32 = torch.zeros((32, hc_mult, dim), dtype=torch.bfloat16)
    out_32 = eng.finish_from_precomputed_wkv(hidden_32, kv_32, tail_32, None)
    assert out_32 is hidden_32
    assert wkv_tail_calls == []
    assert post_calls[-1]["num_kv_tokens"] == 32
    assert post_calls[-1]["sharded"] is False
    expected_32 = (
        torch.arange(1, 33, dtype=torch.bfloat16).view(32, 1).expand(32, out_width)
        * 2.0
    )
    assert torch.equal(post_calls[-1]["kv"], expected_32)

    # 3. Unaligned path (37 rows -> head=32 via cuBLASLt, tail=5 via self.wkv).
    #    Opt13B splits `_post_wkv_into` across head then tail, freeing kv_head
    #    before running `self.wkv(emb_tail)`.
    cublas_calls.clear()
    split_events: list[tuple[str, int]] = []
    split_kvs: list[torch.Tensor] = []
    split_masks: list[torch.Tensor | None] = []

    def _fake_post_wkv_into(
        hidden_states: torch.Tensor,
        kv: torch.Tensor,
        token_mask: torch.Tensor | None,
        num_kv_tokens: int,
        output: torch.Tensor,
    ) -> None:
        split_events.append(("post_wkv_into", num_kv_tokens))
        split_kvs.append(kv.clone())
        split_masks.append(token_mask)
        output.copy_(hidden_states + kv[:, :dim].unsqueeze(1))

    def _fake_wkv_forward_tracked(x: torch.Tensor) -> torch.Tensor:
        split_events.append(("wkv_tail", int(x.shape[0])))
        return _fake_wkv_forward(x)

    monkeypatch.setattr(eng, "_post_wkv_into", _fake_post_wkv_into)
    monkeypatch.setattr(eng.wkv, "forward", _fake_wkv_forward_tracked)

    hash_37 = _FakeCudaTensor(torch.zeros((37, 2), dtype=torch.int64))
    pre_37 = eng.try_precompute_wkv_cublas(hash_37)
    assert pre_37 is not None
    kv_37, tail_37 = pre_37
    assert cublas_calls == [(32, out_width)]
    assert kv_37.shape == (32, out_width)
    assert tail_37 is not None and tail_37.shape == (5, 16)

    hidden_37 = torch.zeros((37, hc_mult, dim), dtype=torch.bfloat16)
    mask_37 = torch.arange(37) % 2 == 0
    out_37 = eng.finish_from_precomputed_wkv(hidden_37, kv_37, tail_37, mask_37)
    assert wkv_tail_calls == [5]
    assert split_events == [
        ("post_wkv_into", 32),
        ("wkv_tail", 5),
        ("post_wkv_into", 5),
    ]
    assert split_masks[0] is not None and torch.equal(split_masks[0], mask_37[:32])
    assert split_masks[1] is not None and torch.equal(split_masks[1], mask_37[32:])
    expected_37 = (
        torch.arange(1, 38, dtype=torch.bfloat16).view(37, 1).expand(37, out_width)
        * 2.0
    )
    assert torch.equal(torch.cat(split_kvs, dim=0), expected_37)
    assert torch.equal(out_37, expected_37[:, :dim].unsqueeze(1).expand_as(hidden_37))


def test_nvidia_model_engram_defer_last_combine_and_overlap_ordering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `defer_last_chunk_combine` enables deferral before Engram layers
    only when `VLLM_DSV41_OVERLAP_QKV_COMBINE >= 2`, and `DeepseekV4DecoderLayer`
    overlaps `try_precompute_wkv_cublas` before `flush_pending_chunk_combine`."""
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    def _make_layer(*, engram=None, token_parallel: bool = False):
        layer = object.__new__(dsv41_model.DeepseekV4DecoderLayer)
        torch.nn.Module.__init__(layer)
        runner = object.__new__(MoERunner)
        runner._defer_last_combine_to_next_mhc = False
        layer.ffn = SimpleNamespace(experts=runner)
        layer.token_parallel = token_parallel
        layer.token_parallel_step = token_parallel
        layer.engram = engram
        return layer

    overlap_engram = SimpleNamespace(try_precompute_wkv_cublas=lambda _h: None)
    plain_engram = SimpleNamespace()

    # 1. Under VLLM_DSV41_OVERLAP_QKV_COMBINE=1, layer before Engram stays False.
    l0 = _make_layer()
    l1_engram = _make_layer(engram=overlap_engram)
    l2_plain = _make_layer()
    l3_no_overlap_engram = _make_layer(engram=plain_engram)
    l4_boundary = _make_layer()
    layers = [l0, l1_engram, l2_plain, l3_no_overlap_engram, l4_boundary]

    monkeypatch.setattr(dsv41_model.envs, "VLLM_DSV41_OVERLAP_QKV_COMBINE", 1)
    dsv41_model.defer_last_chunk_combine(layers, l4_boundary)
    assert l0.ffn.experts._defer_last_combine_to_next_mhc is False
    assert l1_engram.ffn.experts._defer_last_combine_to_next_mhc is True
    assert l2_plain.ffn.experts._defer_last_combine_to_next_mhc is False
    assert l3_no_overlap_engram.ffn.experts._defer_last_combine_to_next_mhc is False
    assert l4_boundary.ffn.experts._defer_last_combine_to_next_mhc is False

    # 2. Under VLLM_DSV41_OVERLAP_QKV_COMBINE=2, layer before overlap-capable
    #    Engram enables deferral, while plain Engram & boundary stay False.
    for lyr in layers:
        lyr.ffn.experts._defer_last_combine_to_next_mhc = False
    monkeypatch.setattr(dsv41_model.envs, "VLLM_DSV41_OVERLAP_QKV_COMBINE", 2)
    dsv41_model.defer_last_chunk_combine(layers, l4_boundary)
    assert l0.ffn.experts._defer_last_combine_to_next_mhc is True
    assert l1_engram.ffn.experts._defer_last_combine_to_next_mhc is True
    assert l2_plain.ffn.experts._defer_last_combine_to_next_mhc is False
    assert l3_no_overlap_engram.ffn.experts._defer_last_combine_to_next_mhc is False
    assert l4_boundary.ffn.experts._defer_last_combine_to_next_mhc is False

    # 3. Verify DeepseekV4DecoderLayer.forward executes try_precompute_wkv_cublas
    #    before flush_pending_chunk_combine, and flushes even on exception.
    class _StopAfterEngram(Exception):
        pass

    events: list[str] = []
    raise_in_precompute = [False]

    class _MockEngram:
        layer_hash_index = 0

        def try_precompute_wkv_cublas(
            self, hash_ids: torch.Tensor, *, allow_capture: bool = False
        ):
            del allow_capture
            events.append(f"precompute:{hash_ids.shape[0]}")
            if raise_in_precompute[0]:
                raise RuntimeError("boom")
            return (torch.ones((hash_ids.shape[0], 8)), None)

        def finish_from_precomputed_wkv(
            self, hidden_states, kv_pre, emb_tail, token_mask
        ):
            del kv_pre, emb_tail, token_mask
            events.append("finish_precomputed")
            return hidden_states

        def __call__(self, hidden_states, hash_ids, token_mask):
            del hash_ids, token_mask
            events.append("engram_forward")
            return hidden_states

    layer = _make_layer(engram=_MockEngram())
    layer.weight_prefetch = None
    layer.ampere_mhc = False
    layer.mhc_overlap_max_tokens = 0
    layer._mhc_fuse_attn_mxfp8 = False
    layer.mhc_stream = None
    layer.fuse_mhc_all_reduce = False
    layer.use_sequence_parallel = False
    layer.hc_attn_fn = None
    layer.hc_attn_scale = None
    layer.hc_attn_base = None
    layer.rms_norm_eps = 1e-6
    layer.hc_eps = 1e-6
    layer.hc_post_alpha = 2.0
    layer.hc_sinkhorn_iters = 1
    layer.attn_norm = SimpleNamespace(weight=torch.ones(4), variance_epsilon=1e-6)

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(dsv41_model, "has_pending_chunk_combine", lambda: True)
    monkeypatch.setattr(
        dsv41_model,
        "flush_pending_chunk_combine",
        lambda: events.append("flush"),
    )
    monkeypatch.setattr(
        dsv41_model,
        "mhc_post_tilelang",
        lambda x, residual, post_mix, res_mix: (
            events.append("mhc_post"),
            residual,
        )[1],
    )

    def _stop_mhc_pre(*args, **kwargs):
        del args, kwargs
        raise _StopAfterEngram()

    monkeypatch.setattr(dsv41_model, "mhc_pre_delayed_tilelang", _stop_mhc_pre)

    x = torch.zeros((4, 4))
    res = torch.zeros((4, 2, 4))
    pm = torch.zeros((4, 2))
    rm = torch.zeros((4, 2, 2))
    hashes = torch.zeros((4, 1, 2), dtype=torch.int64)

    # Overlap enabled (OVERLAP_QKV_COMBINE=2).
    monkeypatch.setattr(dsv41_model.envs, "VLLM_DSV41_OVERLAP_QKV_COMBINE", 2)
    with pytest.raises(_StopAfterEngram):
        layer.forward(torch.arange(4), x, None, pm, pm, rm, res, engram_hashes=hashes)
    assert events == ["precompute:4", "flush", "mhc_post", "finish_precomputed"]

    # Overlap disabled (OVERLAP_QKV_COMBINE=1) falls back to regular engram().
    events.clear()
    monkeypatch.setattr(dsv41_model.envs, "VLLM_DSV41_OVERLAP_QKV_COMBINE", 1)
    with pytest.raises(_StopAfterEngram):
        layer.forward(torch.arange(4), x, None, pm, pm, rm, res, engram_hashes=hashes)
    assert events == ["flush", "mhc_post", "engram_forward"]

    # Exception in try_precompute_wkv_cublas still flushes pending RDMA combine.
    events.clear()
    raise_in_precompute[0] = True
    monkeypatch.setattr(dsv41_model.envs, "VLLM_DSV41_OVERLAP_QKV_COMBINE", 2)
    with pytest.raises(RuntimeError, match="boom"):
        layer.forward(torch.arange(4), x, None, pm, pm, rm, res, engram_hashes=hashes)
    assert events == ["precompute:4", "flush"]
