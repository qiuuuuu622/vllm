# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for Wave 9/10 Kimi-K3.1 prefill optimizations:
1. DSpark TP row-split + SM120 online MXFP8 (`VLLM_KIMI_K3_DSPARK_TP_MXFP8`),
   DMA-chunked `sp_all_gather`, SP-sharded aux passthrough, and prefix-cache
   safety in `DFlashSpeculator._store_context_kv`.
2. MoE `shared_experts` tail-combine overlap
   (`VLLM_MOE_SHARED_EXPERT_OVERLAP_TAIL_COMBINE`) in
   `FlashInferRdmaPrepareAndFinalize.run_chunk_pipeline`.
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

_VLLM_ROOT = Path(__file__).resolve().parents[3]


def _load_envs_and_compile_factors():
    envs_path = _VLLM_ROOT / "vllm/envs.py"
    spec_e = importlib.util.spec_from_file_location("vllm_envs_wave9_dspark", envs_path)
    assert spec_e is not None and spec_e.loader is not None
    envs_mod = importlib.util.module_from_spec(spec_e)
    spec_e.loader.exec_module(envs_mod)

    cf_path = _VLLM_ROOT / "vllm/envs_compile_factors.py"
    spec_c = importlib.util.spec_from_file_location("vllm_cf_wave9_dspark", cf_path)
    assert spec_c is not None and spec_c.loader is not None
    cf_mod = importlib.util.module_from_spec(spec_c)

    saved: dict[str, types.ModuleType | None] = {}
    if "vllm.envs" not in sys.modules:
        for key in ("vllm", "vllm.envs"):
            saved[key] = sys.modules.get(key)
        pkg = types.ModuleType("vllm")
        pkg.__path__ = [str(_VLLM_ROOT / "vllm")]
        pkg.envs = envs_mod  # type: ignore[attr-defined]
        sys.modules["vllm"] = pkg
        sys.modules["vllm.envs"] = envs_mod
    try:
        spec_c.loader.exec_module(cf_mod)
    finally:
        for key, prev in saved.items():
            if prev is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = prev
    return envs_mod, cf_mod


def _extract_function(rel_path: str, fn_name: str, ns: dict[str, Any]):
    src_path = _VLLM_ROOT / rel_path
    src = src_path.read_text()
    tree = ast.parse(src, filename=str(src_path))
    fn_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == fn_name
    )
    snippet = ast.get_source_segment(src, fn_node)
    assert snippet is not None
    exec(compile(snippet, str(src_path), "exec"), ns)
    return ns[fn_name]


def _extract_method(
    rel_path: str, class_name: str, method_name: str, ns: dict[str, Any]
):
    src_path = _VLLM_ROOT / rel_path
    src = src_path.read_text()
    tree = ast.parse(src, filename=str(src_path))
    fn_node = next(
        n
        for cls in tree.body
        if isinstance(cls, ast.ClassDef) and cls.name == class_name
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == method_name
    )
    snippet = ast.get_source_segment(src, fn_node)
    assert snippet is not None
    lines = snippet.splitlines()
    indent = len(lines[0]) - len(lines[0].lstrip())
    dedented = "\n".join(line[indent:] for line in lines)
    exec(compile(dedented, str(src_path), "exec"), ns)
    return ns[method_name]


# ---------------------------------------------------------------------------
# 1. Env var registration & compile factors
# ---------------------------------------------------------------------------


def test_wave9_dspark_and_moe_overlap_env_registration(monkeypatch):
    envs_mod, cf_mod = _load_envs_and_compile_factors()
    new_vars = (
        "VLLM_KIMI_K3_DSPARK_TP_MXFP8",
        "VLLM_MOE_SHARED_EXPERT_OVERLAP_TAIL_COMBINE",
    )
    for var in new_vars:
        monkeypatch.delenv(var, raising=False)
        assert var in envs_mod.environment_variables
        assert var in cf_mod.COMPILE_FACTORS
        assert var not in cf_mod.NOT_COMPILE_FACTORS
        assert getattr(envs_mod, var) is False

        monkeypatch.setenv(var, "1")
        assert getattr(envs_mod, var) is True
        monkeypatch.setenv(var, "true")
        assert getattr(envs_mod, var) is True
        monkeypatch.setenv(var, "0")
        assert getattr(envs_mod, var) is False

    declared = cf_mod.COMPILE_FACTORS.keys() | cf_mod.NOT_COMPILE_FACTORS.keys()
    upstream = frozenset(
        line.strip()
        for line in (_VLLM_ROOT / "tests/upstream_env_names.txt")
        .read_text()
        .splitlines()
        if line.strip() and not line.startswith("#")
    )
    allowed_env_vars = declared | upstream
    touched = (
        "vllm/model_executor/models/qwen3_dflash.py",
        "vllm/v1/worker/gpu/spec_decode/dflash/speculator.py",
        "vllm/models/kimi_k3/nvidia/model.py",
        "vllm/model_executor/layers/fused_moe/prepare_finalize/flashinfer_rdma.py",
        "vllm/distributed/device_communicators/pcie_dma_ring.py",
    )
    for rel in touched:
        tree = ast.parse((_VLLM_ROOT / rel).read_text())
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and node.attr.isupper()
                and isinstance(node.value, ast.Name)
                and node.value.id in ("envs", "_envs", "vllm_envs")
            ):
                assert node.attr in envs_mod.environment_variables, (
                    f"{rel}: {node.attr} missing from vllm/envs.py"
                )
                assert node.attr in allowed_env_vars, (
                    f"{rel}: {node.attr} missing from vllm/envs_compile_factors.py"
                )


# ---------------------------------------------------------------------------
# 2. DSpark TP row-split + chunked sp_all_gather + online MXFP8 helper
# ---------------------------------------------------------------------------


def test_sp_all_gather_context_states_single_and_chunked_bit_exact():
    tp_size = 4
    full_num_tokens = 37  # non-multiple of tp_size
    hidden = 16
    local_rows = (full_num_tokens + tp_size - 1) // tp_size  # 10

    full = torch.arange(full_num_tokens * hidden, dtype=torch.bfloat16).reshape(
        full_num_tokens, hidden
    )
    padded = torch.nn.functional.pad(
        full, (0, 0, 0, tp_size * local_rows - full_num_tokens)
    )
    shards = [
        padded[r * local_rows : (r + 1) * local_rows].contiguous()
        for r in range(tp_size)
    ]

    for max_dma_bytes, expect_calls in [(1 << 20, 1), (4 * 3 * hidden * 2, 4)]:
        calls: list[int] = []

        def _make_fake_ag(
            all_shards: list[torch.Tensor],
            offset_tracker: list[int],
            call_log: list[int],
        ):
            def _ag(local_chunk: torch.Tensor) -> torch.Tensor:
                n_rows = local_chunk.shape[0]
                start = offset_tracker[0]
                offset_tracker[0] += n_rows
                call_log.append(n_rows)
                return torch.cat(
                    [s[start : start + n_rows] for s in all_shards], dim=0
                )

            return _ag

        ring = SimpleNamespace(max_numel=max_dma_bytes // 2, disabled=False)
        tp_group = SimpleNamespace(
            world_size=tp_size,
            device_communicator=SimpleNamespace(pcie_dma_ring=ring),
        )
        ns: dict[str, Any] = {
            "torch": torch,
            "get_tp_group": lambda grp=tp_group: grp,
            "sp_all_gather": _make_fake_ag(shards, [0], calls),
        }
        fn = _extract_function(
            "vllm/model_executor/models/qwen3_dflash.py",
            "_sp_all_gather_context_states",
            ns,
        )
        gathered = fn(shards[0], full_num_tokens)
        assert gathered.shape == (full_num_tokens, hidden)
        assert torch.equal(gathered, full)
        assert len(calls) == expect_calls


def test_qwen3_dflash_store_context_kv_row_split_matches_full():
    """Verify DFlashQwen3Model.store_context_kv matches full-row projection
    for: unsharded list >=2048, SP-sharded list (including DP/SP padding),
    and small batch (<2048) fallback."""
    torch.manual_seed(0)
    tp_size = 4
    num_aux = 3
    h_dim = 8
    out_dim = 8
    fc_w = torch.randn(out_dim, num_aux * h_dim, dtype=torch.float32) * 0.1
    norm_w = torch.randn(out_dim, dtype=torch.float32) + 1.0

    def _rms_norm(x: torch.Tensor) -> torch.Tensor:
        var = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(var + 1e-6) * norm_w

    class _FakeFC:
        params_dtype = torch.float32
        input_size = num_aux * h_dim

        def __init__(self):
            self.seen_rows: list[int] = []

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            self.seen_rows.append(int(x.shape[0]))
            return x @ fc_w.t()

    class _DummyModel:
        use_aux_hidden_state = True
        split_context_rows: bool = False

        def __init__(self, split_context_rows: bool):
            self.split_context_rows = split_context_rows
            self.fc = _FakeFC()
            self.captured: list[tuple[torch.Tensor, torch.Tensor, Any, bool]] = []

        def _normalize_context_states(self, x: torch.Tensor) -> torch.Tensor:
            return _rms_norm(x)

        def _project_context_kv(self, cs, n, l_cnt, nkv, hd):
            return cs, cs

        def _project_context_kv_token_major(self, cs, n, l_cnt, nkv, hd):
            return cs

        def precompute_and_store_context_kv(
            self,
            context_states: torch.Tensor,
            context_positions: torch.Tensor,
            context_slot_mapping: Any = None,
            *,
            pre_normed: bool = False,
        ) -> None:
            normed = context_states if pre_normed else _rms_norm(context_states)
            self.captured.append(
                (normed, context_positions, context_slot_mapping, pre_normed)
            )

    def _run_multi_rank(
        full_aux: list[torch.Tensor],
        num_tokens: int,
        *,
        split_context_rows: bool,
        pass_sp_sharded: bool,
        padded_rows: int | None = None,
    ):
        positions = torch.arange(num_tokens, dtype=torch.int64)
        slots = torch.arange(num_tokens, dtype=torch.int64) + 100
        total_rows = padded_rows if padded_rows is not None else num_tokens
        local_rows = (total_rows + tp_size - 1) // tp_size

        # Build per-rank outputs by simulating all TP ranks, then gathering.
        rank_local_normed: list[torch.Tensor] = []
        rank_models = [_DummyModel(split_context_rows) for _ in range(tp_size)]

        def _sp_shard_rank(rank: int):
            def _shard(t: torch.Tensor) -> torch.Tensor:
                pad = (-t.shape[0]) % tp_size
                if pad:
                    t = torch.nn.functional.pad(t, (0, 0, 0, pad))
                chunk = t.shape[0] // tp_size
                return t[rank * chunk : (rank + 1) * chunk]

            return _shard

        # First pass to collect all ranks' local_normed when row-split is used.
        use_split = pass_sp_sharded or (split_context_rows and num_tokens >= 2048)
        if use_split:
            for r in range(tp_size):
                sharded_inputs = []
                for h in full_aux:
                    if padded_rows is not None and padded_rows > h.shape[0]:
                        h_pad = torch.nn.functional.pad(
                            h, (0, 0, 0, padded_rows - h.shape[0])
                        )
                    else:
                        h_pad = h
                    sharded_inputs.append(_sp_shard_rank(r)(h_pad))
                local_cat = torch.cat(sharded_inputs, dim=-1)
                rank_local_normed.append(_rms_norm(local_cat @ fc_w.t()))

        gathered_all = (
            torch.cat(rank_local_normed, dim=0)[:num_tokens] if use_split else None
        )

        # Execute the real extracted store_context_kv on rank 0.
        ns: dict[str, Any] = {
            "torch": torch,
            "Sequence": (list, tuple),
            "DFlashQwen3Model": _DummyModel,
            "_SPLIT_CONTEXT_ROWS_MIN_TOKENS": 2048,
            "sp_shard": _sp_shard_rank(0),
            "_sp_all_gather_context_states": lambda local_n, n_tok: (
                assert_equal_and_return(local_n, rank_local_normed[0], gathered_all)
            ),
        }

        def assert_equal_and_return(a, b, ret):
            assert torch.allclose(a, b, atol=1e-6)
            assert ret is not None
            return ret

        method = _extract_method(
            "vllm/model_executor/models/qwen3_dflash.py",
            "DFlashQwen3Model",
            "store_context_kv",
            ns,
        )
        m = rank_models[0]
        if pass_sp_sharded:
            aux_in = [
                _sp_shard_rank(0)(
                    torch.nn.functional.pad(h, (0, 0, 0, total_rows - h.shape[0]))
                    if total_rows > h.shape[0]
                    else h
                )
                for h in full_aux
            ]
            method(m, aux_in, positions, slots, aux_is_sp_sharded=True)
        else:
            method(m, full_aux, positions, slots)
        return m, local_rows

    # Case 1: large batch (non-divisible 2051 tokens)
    aux_large = [torch.randn(2051, h_dim) for _ in range(num_aux)]
    m_base, _ = _run_multi_rank(
        aux_large, 2051, split_context_rows=False, pass_sp_sharded=False
    )
    m_split, local_rows = _run_multi_rank(
        aux_large, 2051, split_context_rows=True, pass_sp_sharded=False
    )
    m_sharded, _ = _run_multi_rank(
        aux_large,
        2051,
        split_context_rows=True,
        pass_sp_sharded=True,
        padded_rows=2080,  # simulates DP/SP padding larger than num_tokens
    )
    assert m_base.fc.seen_rows == [2051]
    assert m_split.fc.seen_rows == [local_rows]
    assert m_sharded.fc.seen_rows == [2080 // tp_size]
    assert m_base.captured[0][3] is False
    assert m_split.captured[0][3] is True
    assert m_sharded.captured[0][3] is True
    assert torch.allclose(m_base.captured[0][0], m_split.captured[0][0], atol=1e-5)
    assert torch.allclose(m_base.captured[0][0], m_sharded.captured[0][0], atol=1e-5)

    # Case 2: small batch (<2048) skips row-split when unsharded
    aux_small = [torch.randn(128, h_dim) for _ in range(num_aux)]
    m_small, _ = _run_multi_rank(
        aux_small, 128, split_context_rows=True, pass_sp_sharded=False
    )
    assert m_small.fc.seen_rows == [128]
    assert m_small.captured[0][3] is False


def test_maybe_dspark_fc_online_mxfp8_config_guards():
    calls: list[Any] = []

    class _FakeOnlineConfig:
        def __init__(self, args):
            self.args = args
            calls.append(args)

    fake_quant_mod = types.ModuleType("vllm.config.quantization")
    fake_quant_mod.QuantizationConfigArgs = lambda **kw: SimpleNamespace(**kw)  # type: ignore[attr-defined]
    fake_online_mod = types.ModuleType(
        "vllm.model_executor.layers.quantization.online.base"
    )
    fake_online_mod.OnlineQuantizationConfig = _FakeOnlineConfig  # type: ignore[attr-defined]

    saved = {
        k: sys.modules.get(k)
        for k in (
            "vllm.config.quantization",
            "vllm.model_executor.layers.quantization.online.base",
        )
    }
    sys.modules["vllm.config.quantization"] = fake_quant_mod
    sys.modules["vllm.model_executor.layers.quantization.online.base"] = fake_online_mod
    try:
        state = {"env": False, "cuda": True, "sm120": True}
        ns: dict[str, Any] = {
            "QuantizationConfig": object,
            "envs": SimpleNamespace(
                VLLM_KIMI_K3_DSPARK_TP_MXFP8=False,
            ),
            "current_platform": SimpleNamespace(
                is_cuda=lambda: state["cuda"],
                is_device_capability_family=lambda fam: fam == 120 and state["sm120"],
            ),
        }
        fn = _extract_function(
            "vllm/model_executor/models/qwen3_dflash.py",
            "_maybe_dspark_fc_online_mxfp8_config",
            ns,
        )
        # Env off -> None
        assert fn(None, 35840, 7168) is None
        # Env on + SM120 + 128-aligned -> OnlineQuantizationConfig(linear="mxfp8")
        ns["envs"].VLLM_KIMI_K3_DSPARK_TP_MXFP8 = True
        cfg = fn(None, 35840, 7168)
        assert isinstance(cfg, _FakeOnlineConfig)
        assert cfg.args.linear == "mxfp8"
        # Existing quant_config is preserved untouched
        sentinel = object()
        assert fn(sentinel, 35840, 7168) is sentinel
        # Non-128-aligned -> stays None
        assert fn(None, 35840, 7100) is None
        # Non-SM120 (e.g. SM103 B300) -> stays None
        state["sm120"] = False
        assert fn(None, 35840, 7168) is None
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


# ---------------------------------------------------------------------------
# 3. DFlashSpeculator._store_context_kv prefix-cache safety & SP-sharded aux
# ---------------------------------------------------------------------------


def test_dflash_speculator_store_context_kv_prefix_cache_and_sp_shard():
    tail_rows_fn = _extract_function(
        "vllm/v1/worker/gpu/spec_decode/dflash/speculator.py",
        "_sliding_window_tail_rows",
        {
            "np": np,
            "tail_window_mask": lambda qsl, total, win: np.concatenate(
                [
                    np.arange(qsl[i + 1] - qsl[i])
                    >= max(0, (qsl[i + 1] - qsl[i]) - win)
                    for i in range(len(qsl) - 1)
                ]
            ),
        },
    )
    ns: dict[str, Any] = {
        "torch": torch,
        "np": np,
        "InputBatch": object,
        "_sliding_window_tail_rows": tail_rows_fn,
    }
    store_fn = _extract_method(
        "vllm/v1/worker/gpu/spec_decode/dflash/speculator.py",
        "DFlashSpeculator",
        "_store_context_kv",
        ns,
    )

    class _FakeModel:
        def __init__(self, accepts_list: bool):
            self.accepts_aux_list_in_store_context_kv = accepts_list
            self.calls: list[tuple[Any, torch.Tensor, Any, bool]] = []

        def store_context_kv(
            self, aux, positions, slots, *, aux_is_sp_sharded: bool = False
        ):
            self.calls.append((aux, positions, slots, aux_is_sp_sharded))

    def _make_spec(prefix_cacheable: bool, tp_size: int, accepts_list: bool):
        m = _FakeModel(accepts_list)
        spec = SimpleNamespace(
            context_kv_only=True,
            model=m,
            vllm_config=SimpleNamespace(
                parallel_config=SimpleNamespace(tensor_parallel_size=tp_size)
            ),
            context_positions=torch.arange(4096, dtype=torch.int64),
            _context_kv_sliding_window=2048,
            _context_kv_prefix_cacheable=prefix_cacheable,
            _context_slots=lambda lo, hi, dummy: (
                None if dummy else torch.arange(lo, hi, dtype=torch.int64)
            ),
        )
        return spec, m

    batch = SimpleNamespace(
        query_start_loc_np=np.array([0, 4096], dtype=np.int32), num_reqs=1
    )
    last_h = torch.zeros(4096, 8)
    full_aux = [torch.zeros(4096, 8) for _ in range(5)]

    # (a) Prefix-cacheable SWA MUST NOT trim to 2048 tail rows!
    spec, m = _make_spec(prefix_cacheable=True, tp_size=8, accepts_list=True)
    store_fn(spec, 4096, last_h, full_aux, False, input_batch=batch)
    aux_arg, pos_arg, slot_arg, sharded = m.calls[0]
    assert isinstance(aux_arg, list) and len(aux_arg) == 5
    assert pos_arg.shape[0] == 4096
    assert slot_arg.shape[0] == 4096
    assert sharded is False

    # (b) Non-prefix-cacheable SWA DOES trim unsharded aux to 2048 tail rows.
    spec, m = _make_spec(prefix_cacheable=False, tp_size=8, accepts_list=True)
    store_fn(spec, 4096, last_h, full_aux, False, input_batch=batch)
    aux_arg, pos_arg, slot_arg, sharded = m.calls[0]
    assert isinstance(aux_arg, list) and aux_arg[0].shape[0] == 2048
    assert pos_arg.shape[0] == 2048
    assert sharded is False

    # (c) SP-sharded aux with DP/SP padding (last_h=4096, num_tokens=4000, shard=512).
    sharded_aux = [torch.zeros(512, 8) for _ in range(5)]
    spec, m = _make_spec(prefix_cacheable=True, tp_size=8, accepts_list=True)
    store_fn(spec, 4000, last_h, sharded_aux, False, input_batch=batch)
    aux_arg, pos_arg, slot_arg, sharded = m.calls[0]
    assert isinstance(aux_arg, list) and aux_arg[0].shape[0] == 512
    assert pos_arg.shape[0] == 4000
    assert sharded is True

    # (d) Models without accepts_aux_list (e.g. DSparkDeepseekV4) get Tensor.
    spec, m = _make_spec(prefix_cacheable=True, tp_size=8, accepts_list=False)
    store_fn(spec, 4096, last_h, full_aux, False, input_batch=batch)
    aux_arg, pos_arg, slot_arg, sharded = m.calls[0]
    assert isinstance(aux_arg, torch.Tensor) and aux_arg.shape == (4096, 40)
    assert sharded is False


# ---------------------------------------------------------------------------
# 4. FlashInferRdmaPrepareAndFinalize.run_chunk_pipeline tail-combine overlap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "defer_env,use_green,allow_split_w2,uses_mk_overlap",
    [
        (False, False, False, True),
        (True, False, False, True),
        (True, True, False, True),
        (True, True, True, True),
        (True, False, False, False),
    ],
)
def test_run_chunk_pipeline_shared_expert_tail_combine_overlap(
    defer_env: bool,
    use_green: bool,
    allow_split_w2: bool,
    uses_mk_overlap: bool,
):
    timeline: list[str] = []
    recorded_streams: list[tuple[int, str]] = []
    active_stream = ["compute"]

    class _FakeEvent:
        _next_id = 0

        def __init__(self, enable_timing: bool = False):
            self.name = f"ev{_FakeEvent._next_id}"
            _FakeEvent._next_id += 1

        def record(self, stream):
            timeline.append(f"record({self.name}@{stream.name})")

    class _FakeStream:
        def __init__(self, name: str):
            self.name = name

        def wait_event(self, ev: _FakeEvent):
            timeline.append(f"wait({self.name}<-{ev.name})")

    @contextlib.contextmanager
    def _stream_ctx(s: _FakeStream):
        prev = active_stream[0]
        active_stream[0] = s.name
        try:
            yield
        finally:
            active_stream[0] = prev

    compute_s = _FakeStream("compute")
    disp_s = _FakeStream("disp")
    comb_s = _FakeStream("comb")
    moe_s = _FakeStream("moe_green") if use_green else None
    last_comb_s = _FakeStream("last_comb")

    class _FakeSharedExpertsOrder:
        MK_INTERNAL_OVERLAPPED = "MK_INTERNAL_OVERLAPPED"

    class _FakeSharedExperts:
        def __init__(self):
            self._out: torch.Tensor | None = None
            self._layer = SimpleNamespace(gate_up_proj=None)

        def uses_mk_internal_overlap(self, _inp):
            return uses_mk_overlap

        def __call__(self, inp, order):
            timeline.append(f"shared_experts@{active_stream[0]}({order})")
            self._out = torch.ones((inp.shape[0], 16), dtype=torch.bfloat16)

        def pop_ready_output(self):
            out = self._out
            self._out = None
            return out

        def restore_output(self, out):
            self._out = out

    class _FakeDelegate:
        pass

    class _FakeFusedExperts:
        quant_config = SimpleNamespace()
        expects_unquantized_inputs = True
        a2_scale = None

        def finalize_weight_and_reduce_impl(self):
            return _FakeDelegate()

        def apply(self, *, output, **kw):
            timeline.append(f"moe_apply@{active_stream[0]}")
            return output

        def apply_w13_and_prepare_w2(self, **kw):
            timeline.append(f"moe_w13@{active_stream[0]}")
            return torch.empty(1), None, None, 1, 1

        def apply_w2(self, *, output, **kw):
            timeline.append(f"moe_w2@{active_stream[0]}")
            return output

    if not allow_split_w2:
        delattr(_FakeFusedExperts, "apply_w13_and_prepare_w2")
        delattr(_FakeFusedExperts, "apply_w2")

    fake_cuda = SimpleNamespace(
        Event=_FakeEvent,
        stream=_stream_ctx,
        is_current_stream_capturing=lambda: False,
    )
    fake_torch = SimpleNamespace(
        Tensor=torch.Tensor,
        float8_e4m3fn=torch.float8_e4m3fn,
        bfloat16=torch.bfloat16,
        int32=torch.int32,
        float32=torch.float32,
        uint8=torch.uint8,
        empty=torch.empty,
        empty_like=torch.empty_like,
        cuda=fake_cuda,
        compiler=SimpleNamespace(is_compiling=lambda: False),
    )

    fake_envs = SimpleNamespace(
        VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SINGLE_CHUNK=False,
        VLLM_EPLB_GEMM_DIAG_INTERVAL=0,
        VLLM_MOE_SHARED_EXPERT_OVERLAP_TAIL_COMBINE=defer_env,
        VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SPLIT_W2_MIN_TOKENS=1
        if allow_split_w2
        else 0,
        VLLM_FLASHINFER_RDMA_DEFER_LAST_COMBINE=True,
    )

    ns: dict[str, Any] = {
        "Any": Any,
        "torch": fake_torch,
        "envs": fake_envs,
        "mk": SimpleNamespace(
            ExpertTokensMetadata=lambda **kw: SimpleNamespace(**kw),
            UnfinalizedMoEOutput=type("UnfinalizedMoEOutput", (), {}),
        ),
        "MoEActivation": object,
        "SharedExperts": object,
        "SharedExpertsInput": object,
        "SharedExpertsOrder": _FakeSharedExpertsOrder,
        "QuantizedActivation": type("QuantizedActivation", (), {}),
        "TopKWeightAndReduceDelegate": _FakeDelegate,
        "flush_pending_chunk_combine": lambda: None,
        "dbo_enabled": lambda: False,
        "_resolve_chunk_pipeline_ranges": lambda n, nc, cap, mcap, chunk_sizes=None: [
            (0, n // 2),
            (n // 2, n),
        ],
        "current_stream": lambda: compute_s,
        "_dispatch_before_shared_mode": lambda: "always",
        "_SHARED_EXPERT_PREQUANT_MIN_ROWS": 10**9,
        "kMxfp8Dynamic": object(),
        "RDMA_MXFP8_GROUP_SIZE": 32,
        "PendingChunkCombine": object,
        "register_pending_chunk_combine": lambda x: timeline.append("defer_last"),
    }
    run_chunk_pipeline = _extract_method(
        "vllm/model_executor/layers/fused_moe/prepare_finalize/flashinfer_rdma.py",
        "FlashInferRdmaPrepareAndFinalize",
        "run_chunk_pipeline",
        ns,
    )

    buf0 = SimpleNamespace(dispatch_dtype="bf16")
    buf1 = SimpleNamespace(dispatch_dtype="bf16")
    pf = SimpleNamespace(
        _chunk_pipeline=True,
        _hybrid_chunk_pipeline=False,
        SUPPORTED_HIDDEN_SIZES=(3584,),
        max_tokens_per_rank=512,
        _chunk_pipeline_accumulate_shared_output=True,
        _chunk_pipeline_defer_last_combine=True,
        _chunk_buffers=(buf0, buf1),
        _compact_dispatch=False,
        _pipeline_comm_stream=disp_s,
        _pipeline_combine_stream=comb_s,
        _pipeline_moe_stream=moe_s,
        _pipeline_moe_green_sms=160 if use_green else None,
        _pipeline_last_combine_stream=last_comb_s,
        _pipeline_comm_disjoint=False,
        _ev_prep_done=None,
        _ev_rest_quant_done=None,
        _ev_moe_entry=None,
        _ev_shared_w2_done=None,
        _ev_w13_first=None,
        _ev_w13_last=None,
        _ev_chunk_d=[],
        _ev_chunk_moe=[],
        _ev_chunk_c=[],
        runtime_max_rdma_top_k=lambda: 16,
        _map_global_to_physical_ids=lambda ids: ids,
        _wire_modes=lambda b, qc, df: (False, False),
        _is_planned_reduction=lambda b: False,
        _get_wave_dispatch_out=lambda *a, **kw: torch.empty(1),
        _needs_combine_global_scale=lambda b: False,
        _use_pipeline_cuda_streams=lambda a1: True,
        _ensure_chunk_events=lambda n: (
            pf._ev_chunk_d.extend(_FakeEvent() for _ in range(n - len(pf._ev_chunk_d))),
            pf._ev_chunk_moe.extend(
                _FakeEvent() for _ in range(n - len(pf._ev_chunk_moe))
            ),
            pf._ev_chunk_c.extend(_FakeEvent() for _ in range(n - len(pf._ev_chunk_c))),
        ),
        _record_stream=lambda t, s: recorded_streams.append((id(t), s.name)),
        _buffer_supports_combine_accumulate=lambda b: True,
        supports_chunk_pipeline_combine_accumulate=lambda: True,
        _dispatch=lambda buf, x, ids, out, scales, weights: (
            timeline.append(f"dispatch@{active_stream[0]}({x.shape[0]})")
            or SimpleNamespace(
                data=x, scales=None, counts=torch.zeros(1), handle=SimpleNamespace()
            )
        ),
        _combine=lambda buf, expert_out, handle, dest, routing, accumulate: (
            timeline.append(
                f"combine@{active_stream[0]}(accum={accumulate},rows={dest.shape[0]})"
            )
        ),
        _postprocess_recv=lambda data, *a: (data, None),
        _allocate_chunk_pipeline_buffers=lambda *a, **kw: (
            (torch.empty(1), torch.empty(1)),
            torch.empty(1),
            (torch.empty((2, 3584)), torch.empty((2, 3584))),
        ),
        _resolve_chunk_w13_w2_sms=lambda *a: (None, None),
    )

    se = _FakeSharedExperts()
    out = torch.zeros((4, 3584), dtype=torch.bfloat16)
    a1 = torch.zeros((4, 3584), dtype=torch.bfloat16)
    se_in = torch.zeros((4, 16), dtype=torch.bfloat16)
    w1 = torch.zeros((2, 8, 3584), dtype=torch.bfloat16)
    w2 = torch.zeros((2, 3584, 4), dtype=torch.bfloat16)
    topk_ids = torch.zeros((4, 2), dtype=torch.int32)
    topk_w = torch.ones((4, 2), dtype=torch.float32)

    ret = run_chunk_pipeline(
        pf,
        output=out,
        a1=a1,
        w1=w1,
        w2=w2,
        topk_weights=topk_w,
        topk_ids=topk_ids,
        activation=None,
        global_num_experts=4,
        local_num_experts=2,
        expert_map=None,
        fused_experts=_FakeFusedExperts(),
        chunk_cap=2,
        num_chunks=2,
        shared_experts=se,
        shared_experts_input=se_in,
    )
    assert ret is out
    # Shared experts output must be populated and ready for MoERunner to pop.
    se_out = se.pop_ready_output()
    assert se_out is not None and se_out.shape == (4, 16)
    # Never defers last combine when shared_experts is separate.
    assert "defer_last" not in timeline

    se_idx = next(i for i, e in enumerate(timeline) if e.startswith("shared_experts@"))
    c_last_idx = max(i for i, e in enumerate(timeline) if e.startswith("combine@"))
    c_last_ev = pf._ev_chunk_c[1].name
    wait_c_last_idx = timeline.index(f"wait(compute<-{c_last_ev})")

    if defer_env and uses_mk_overlap:
        # Tail-combine overlap: shared_experts MUST launch AFTER C(last) is
        # enqueued and BEFORE compute_stream blocks on C(last) completion!
        assert c_last_idx < se_idx < wait_c_last_idx, (
            f"Expected C(last) < shared_experts < wait(C(last)), got {timeline}"
        )
        if use_green:
            assert "shared_experts@moe_green(MK_INTERNAL_OVERLAPPED)" in timeline
            # moe_stream waited _ev_moe_entry at c==0 (run_shared_on_moe_stream=False)
            assert f"wait(moe_green<-{pf._ev_moe_entry.name})" in timeline
            # compute_stream waited _ev_shared_w2_done
            assert f"wait(compute<-{pf._ev_shared_w2_done.name})" in timeline
            # Output tensor recorded on compute_stream to prevent allocator reuse race
            assert (id(se_out), "compute") in recorded_streams
            if allow_split_w2:
                # Must wait for W2(last) before starting shared_experts
                w2_last_ev = pf._ev_chunk_moe[1].name
                wait_w2_idx = timeline.index(f"wait(moe_green<-{w2_last_ev})")
                assert wait_w2_idx < se_idx
        else:
            assert "shared_experts@compute(MK_INTERNAL_OVERLAPPED)" in timeline
    else:
        # Baseline or non-MK-overlap: shared_experts runs before first MoE/combine
        assert se_idx < c_last_idx, f"Expected head shared_experts, got {timeline}"


# ---------------------------------------------------------------------------
# 5. Subclass 5-arg signature compat (B300 SpecializedDecode / Gemma4 / Laguna)
# ---------------------------------------------------------------------------


def test_qwen3_dflash_subclass_5arg_compat_and_missing_init_attr():
    """Subclasses overriding `_project_context_kv_token_major` with 5 positional
    args (e.g. SpecializedQwen3DSparkModel) or skipping `DFlashQwen3Model.__init__`
    (e.g. Gemma4DSparkModel) must never hit TypeError or AttributeError."""

    class _Base:
        split_context_rows: bool = False
        use_aux_hidden_state: bool = True

        def _normalize_context_states(self, x: torch.Tensor) -> torch.Tensor:
            return x * 2.0

        def _project_normalized_context_kv_token_major(
            self, x, num_ctx, L, nkv, hd
        ) -> torch.Tensor:
            return x.view(num_ctx, L, 2, nkv, hd)

        def _project_context_kv_token_major(
            self, x, num_ctx, L, nkv, hd
        ) -> torch.Tensor:
            return self._project_normalized_context_kv_token_major(
                self._normalize_context_states(x), num_ctx, L, nkv, hd
            )

        def _project_context_kv(self, x, num_ctx, L, nkv, hd):
            kv = self._project_context_kv_token_major(x, num_ctx, L, nkv, hd)
            kv = kv.permute(2, 1, 0, 3, 4).contiguous()
            return kv[0], kv[1]

    class _Specialized5ArgSubclass(_Base):
        """Mimics SpecializedQwen3DSparkModel (5-arg override, skips pre_normed)
        and Gemma4DSparkModel (does not set self.split_context_rows in __init__)."""

        def __init__(self):
            self._num_attn_layers = 1
            self._head_dim = 2
            self._num_kv_heads = 1
            self.layers = [SimpleNamespace(self_attn=SimpleNamespace(v_scale=None))]
            self.fc = SimpleNamespace(
                params_dtype=torch.float32,
                __call__=lambda x: x,
            )
            self.custom_proj_calls = 0

        def _project_context_kv_token_major(
            self, context_states, num_ctx, num_layers, num_kv_heads, head_dim
        ) -> torch.Tensor:
            self.custom_proj_calls += 1
            return (
                self._normalize_context_states(context_states)
                .view(num_ctx, num_layers, 2, num_kv_heads, head_dim)
            )

        def _normalize_context_k(self, k: torch.Tensor) -> torch.Tensor:
            return k

        def _apply_context_rope(self, k: torch.Tensor, pos: torch.Tensor) -> None:
            return None

    ns_pre: dict[str, Any] = {"torch": torch}
    precompute_fn = _extract_method(
        "vllm/model_executor/models/qwen3_dflash.py",
        "DFlashQwen3Model",
        "precompute_and_store_context_kv",
        ns_pre,
    )
    _Base.precompute_and_store_context_kv = precompute_fn  # type: ignore[attr-defined]

    ns_store: dict[str, Any] = {
        "torch": torch,
        "Sequence": (list, tuple),
        "DFlashQwen3Model": _Base,
        "_SPLIT_CONTEXT_ROWS_MIN_TOKENS": 4,
        "sp_shard": lambda t: t,
        "_sp_all_gather_context_states": lambda t, n: t.repeat(2, 1)[:n],
    }
    store_fn = _extract_method(
        "vllm/model_executor/models/qwen3_dflash.py",
        "DFlashQwen3Model",
        "store_context_kv",
        ns_store,
    )

    sub = _Specialized5ArgSubclass()
    sub.fc = lambda x: x  # type: ignore[assignment]
    sub.fc.params_dtype = torch.float32  # type: ignore[attr-defined]
    assert "split_context_rows" not in sub.__dict__
    pos = torch.arange(8, dtype=torch.int64)
    # 1. Direct precompute_and_store_context_kv(pre_normed=False) calls 5-arg subclass
    precompute_fn(sub, torch.ones(8, 4), pos, None)
    assert sub.custom_proj_calls == 1
    # 2. store_context_kv on unsharded >= min_tokens stays on 5-arg subclass path
    store_fn(sub, [torch.ones(8, 2), torch.ones(8, 2)], pos, None)
    assert sub.custom_proj_calls == 2
    # 3. store_context_kv with aux_is_sp_sharded=True gathers raw ctx -> 5-arg subclass
    store_fn(
        sub,
        [torch.ones(4, 2), torch.ones(4, 2)],
        pos,
        None,
        aux_is_sp_sharded=True,
    )
    assert sub.custom_proj_calls == 3


# ---------------------------------------------------------------------------
# 6. FlashInfer RDMA tail-combine storage_disjoint guard
# ---------------------------------------------------------------------------


def test_run_chunk_pipeline_tail_combine_disables_when_output_aliases_se_input():
    """If `output` shares backing storage with `shared_experts_input`, tail
    combine overlap MUST be disabled so C(0..last-1) cannot clobber se_input."""
    timeline: list[str] = []

    class _FakeEvent:
        def __init__(self, enable_timing: bool = False):
            pass

        def record(self, stream):
            pass

    class _FakeStream:
        def wait_event(self, ev):
            pass

    @contextlib.contextmanager
    def _stream_ctx(_s):
        yield

    class _Order:
        MK_INTERNAL_OVERLAPPED = "MK_INTERNAL_OVERLAPPED"

    class _SE:
        def __init__(self):
            self._layer = SimpleNamespace(gate_up_proj=None)
            self._out = None

        def uses_mk_internal_overlap(self, _inp):
            return True

        def __call__(self, inp, order):
            timeline.append("shared_experts")
            self._out = torch.ones_like(inp)

        def pop_ready_output(self):
            out = self._out
            self._out = None
            return out

        def restore_output(self, out):
            self._out = out

    class _Del:
        pass

    class _FE:
        quant_config = SimpleNamespace()
        expects_unquantized_inputs = True
        a2_scale = None

        def finalize_weight_and_reduce_impl(self):
            return _Del()

        def apply(self, *, output, **kw):
            return output

    fake_torch = SimpleNamespace(
        Tensor=torch.Tensor,
        float8_e4m3fn=torch.float8_e4m3fn,
        bfloat16=torch.bfloat16,
        int32=torch.int32,
        float32=torch.float32,
        uint8=torch.uint8,
        empty=torch.empty,
        empty_like=torch.empty_like,
        cuda=SimpleNamespace(
            Event=_FakeEvent,
            stream=_stream_ctx,
            is_current_stream_capturing=lambda: False,
        ),
        compiler=SimpleNamespace(is_compiling=lambda: False),
    )
    ns: dict[str, Any] = {
        "Any": Any,
        "torch": fake_torch,
        "envs": SimpleNamespace(
            VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SINGLE_CHUNK=False,
            VLLM_EPLB_GEMM_DIAG_INTERVAL=0,
            VLLM_MOE_SHARED_EXPERT_OVERLAP_TAIL_COMBINE=True,
            VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SPLIT_W2_MIN_TOKENS=0,
            VLLM_FLASHINFER_RDMA_DEFER_LAST_COMBINE=False,
        ),
        "mk": SimpleNamespace(
            ExpertTokensMetadata=lambda **kw: SimpleNamespace(**kw),
            UnfinalizedMoEOutput=type("UnfinalizedMoEOutput", (), {}),
        ),
        "MoEActivation": object,
        "SharedExperts": object,
        "SharedExpertsInput": object,
        "SharedExpertsOrder": _Order,
        "QuantizedActivation": type("QuantizedActivation", (), {}),
        "TopKWeightAndReduceDelegate": _Del,
        "flush_pending_chunk_combine": lambda: None,
        "dbo_enabled": lambda: False,
        "_resolve_chunk_pipeline_ranges": lambda n, nc, cap, mcap, chunk_sizes=None: [
            (0, n // 2),
            (n // 2, n),
        ],
        "current_stream": lambda: _FakeStream(),
        "_dispatch_before_shared_mode": lambda: "off",
        "_SHARED_EXPERT_PREQUANT_MIN_ROWS": 10**9,
        "kMxfp8Dynamic": object(),
        "RDMA_MXFP8_GROUP_SIZE": 32,
        "PendingChunkCombine": object,
        "register_pending_chunk_combine": lambda x: None,
    }
    run_chunk_pipeline = _extract_method(
        "vllm/model_executor/layers/fused_moe/prepare_finalize/flashinfer_rdma.py",
        "FlashInferRdmaPrepareAndFinalize",
        "run_chunk_pipeline",
        ns,
    )
    buf = SimpleNamespace(dispatch_dtype="bf16")
    pf = SimpleNamespace(
        _chunk_pipeline=True,
        _hybrid_chunk_pipeline=False,
        SUPPORTED_HIDDEN_SIZES=(3584,),
        max_tokens_per_rank=512,
        _chunk_pipeline_accumulate_shared_output=False,
        _chunk_pipeline_defer_last_combine=False,
        _chunk_buffers=(buf, buf),
        _compact_dispatch=False,
        _pipeline_comm_stream=_FakeStream(),
        _pipeline_combine_stream=_FakeStream(),
        _pipeline_moe_stream=None,
        _pipeline_moe_green_sms=None,
        _pipeline_last_combine_stream=_FakeStream(),
        _pipeline_comm_disjoint=False,
        _ev_prep_done=None,
        _ev_rest_quant_done=None,
        _ev_moe_entry=None,
        _ev_shared_w2_done=None,
        _ev_w13_first=None,
        _ev_w13_last=None,
        _ev_chunk_d=[],
        _ev_chunk_moe=[],
        _ev_chunk_c=[],
        runtime_max_rdma_top_k=lambda: 16,
        _map_global_to_physical_ids=lambda ids: ids,
        _wire_modes=lambda b, qc, df: (False, False),
        _is_planned_reduction=lambda b: False,
        _get_wave_dispatch_out=lambda *a, **kw: torch.empty(1),
        _needs_combine_global_scale=lambda b: False,
        _use_pipeline_cuda_streams=lambda a1: True,
        _ensure_chunk_events=lambda n: (
            pf._ev_chunk_d.extend(_FakeEvent() for _ in range(n)),
            pf._ev_chunk_moe.extend(_FakeEvent() for _ in range(n)),
            pf._ev_chunk_c.extend(_FakeEvent() for _ in range(n)),
        ),
        _record_stream=lambda t, s: None,
        _buffer_supports_combine_accumulate=lambda b: True,
        supports_chunk_pipeline_combine_accumulate=lambda: True,
        _dispatch=lambda *a: SimpleNamespace(
            data=a[1], scales=None, counts=torch.zeros(1), handle=SimpleNamespace()
        ),
        _combine=lambda *a, **kw: timeline.append("combine"),
        _postprocess_recv=lambda data, *a: (data, None),
        _allocate_chunk_pipeline_buffers=lambda *a, **kw: (
            (torch.empty(1), torch.empty(1)),
            torch.empty(1),
            (torch.empty((2, 3584)), torch.empty((2, 3584))),
        ),
        _resolve_chunk_w13_w2_sms=lambda *a: (None, None),
    )
    shared_buf = torch.zeros((4, 3584), dtype=torch.bfloat16)
    out_alias = shared_buf.view(4, 3584)  # aliases shared_buf storage!
    run_chunk_pipeline(
        pf,
        output=out_alias,
        a1=torch.zeros((4, 3584), dtype=torch.bfloat16),
        w1=torch.zeros((2, 8, 3584), dtype=torch.bfloat16),
        w2=torch.zeros((2, 3584, 4), dtype=torch.bfloat16),
        topk_weights=torch.ones((4, 2), dtype=torch.float32),
        topk_ids=torch.zeros((4, 2), dtype=torch.int32),
        activation=None,
        global_num_experts=4,
        local_num_experts=2,
        expert_map=None,
        fused_experts=_FE(),
        chunk_cap=2,
        num_chunks=2,
        shared_experts=_SE(),
        shared_experts_input=shared_buf,
    )
    # Must fall back to running shared_experts BEFORE combines!
    assert timeline.index("shared_experts") < timeline.index("combine")


# ---------------------------------------------------------------------------
# 7. PcieDmaRing eager_epoch / eager_skip_piece_event signature & fallback guard
# ---------------------------------------------------------------------------


def test_pcie_dma_ring_eager_epoch_signature_and_no_single_rank_fallback(monkeypatch):
    import os

    ns: dict[str, Any] = {
        "Any": Any,
        "os": os,
        "torch": torch,
        "_parse_b12x_int_env": lambda k, d: int(os.getenv(k, str(d))),
        "_normalize_b12x_stream_memops": lambda v: "full" if v == "full" else "off",
        "_is_dma_pointer_aligned": lambda t: True,
        "_is_stream_capturing": lambda t: False,
        "_is_retargeted_replay_error": lambda exc: (
            "cudaGraphExecMemcpyNodeSetParams1D" in str(exc)
        ),
        "logger": SimpleNamespace(
            warning_once=lambda *a, **kw: None,
            error=lambda *a, **kw: None,
        ),
    }
    tf_fn = _extract_method(
        "vllm/distributed/device_communicators/pcie_dma_ring.py",
        "PcieDmaRing",
        "_transport_key_fields",
        ns,
    )
    sig_fn = _extract_method(
        "vllm/distributed/device_communicators/pcie_dma_ring.py",
        "PcieDmaRing",
        "dispatch_signature",
        ns,
    )
    run_fn = _extract_method(
        "vllm/distributed/device_communicators/pcie_dma_ring.py",
        "PcieDmaRing",
        "_run_sharded",
        ns,
    )

    monkeypatch.delenv("B12X_PCIE_DMA_EAGER_EPOCH", raising=False)
    monkeypatch.delenv("B12X_PCIE_DMA_EAGER_SKIP_PIECE_EVENT", raising=False)

    def _make_ring(ep: bool, spe: bool):
        r = SimpleNamespace(
            runtime=SimpleNamespace(
                topology_mode="hier",
                _hier_auto_max_wire_bytes=6 << 20,
                stream_memops_mode="full",
                _stream_memops_flush=False,
                _pieces_override=2,
                eager_epoch_enabled=ep,
                eager_skip_piece_event=spe,
            ),
            curves={},
            sharded_min_bytes=1 << 20,
            rs_codec="fp4_ring",
            ag_codec="fp4_ring",
            all_reduce_min_bytes=0,
            max_numel=128 << 20,
            plan=object(),
            _disable_sharded_eager_replay=False,
        )
        r._transport_key_fields = lambda: tf_fn(r)
        return r

    r_off = _make_ring(False, False)
    sig_off = sig_fn(r_off)
    assert ":ep1" not in sig_off and ":spe1" not in sig_off

    r_ep = _make_ring(True, False)
    sig_ep = sig_fn(r_ep)
    assert sig_ep == f"{sig_off}:ep1"

    r_both = _make_ring(True, True)
    assert sig_fn(r_both) == f"{sig_off}:ep1:spe1"

    # _run_sharded: when eager_epoch_enabled=True, MUST raise (no single-rank fallback)
    def _failing_op(inp, *, plan, out, use_eager_replay=True, **kw):
        if use_eager_replay:
            raise RuntimeError("cudaGraphExecMemcpyNodeSetParams1D failed")

    inp = torch.zeros(16, dtype=torch.bfloat16)
    out = torch.zeros(16, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="cudaGraphExecMemcpyNodeSetParams1D"):
        run_fn(r_ep, _failing_op, inp, out)
    assert r_ep._disable_sharded_eager_replay is False

    # _run_sharded: when eager_epoch_enabled=False, legacy fallback remains intact
    run_fn(r_off, _failing_op, inp, out)
    assert r_off._disable_sharded_eager_replay is True


def test_pcie_dma_ring_host_only_retarget_probe_never_launches_graph():
    """Host-only startup probe must invoke cudaGraphExecMemcpyNodeSetParams1D
    without launching any GPU graph (avoiding asymmetric rank deadlocks)."""
    set_params_calls: list[tuple[Any, ...]] = []
    replay_launches: list[int] = []
    return_code = [0]

    fake_cudart = types.ModuleType("cuda.bindings.runtime")
    fake_cudart.cudaMemcpyKind = SimpleNamespace(cudaMemcpyDefault=4)  # type: ignore[attr-defined]

    def _fake_set_params(exec_h, node, dst, src, nbytes, kind):
        set_params_calls.append((exec_h, node, dst, src, nbytes, kind))
        return (return_code[0],)

    fake_cudart.cudaGraphExecMemcpyNodeSetParams1D = _fake_set_params  # type: ignore[attr-defined]
    fake_bindings = types.ModuleType("cuda.bindings")
    fake_bindings.runtime = fake_cudart  # type: ignore[attr-defined]
    fake_cuda_pkg = types.ModuleType("cuda")
    fake_cuda_pkg.bindings = fake_bindings  # type: ignore[attr-defined]

    saved = {
        k: sys.modules.get(k)
        for k in ("cuda", "cuda.bindings", "cuda.bindings.runtime")
    }
    sys.modules["cuda"] = fake_cuda_pkg
    sys.modules["cuda.bindings"] = fake_bindings
    sys.modules["cuda.bindings.runtime"] = fake_cudart
    try:
        ns: dict[str, Any] = {
            "Any": Any,
            "torch": torch,
            "_is_retargeted_replay_error": lambda exc: (
                "cudaGraphExecMemcpyNodeSetParams1D" in str(exc)
            ),
            "logger": SimpleNamespace(warning_once=lambda *a, **kw: None),
        }
        probe_fn = _extract_function(
            "vllm/distributed/device_communicators/pcie_dma_ring.py",
            "_probe_sharded_retarget_host_only",
            ns,
        )

        def _make_ring(label: str):
            return SimpleNamespace(
                SEND=0,
                COMPRESSED=1,
                FIXED=2,
                _exec=f"exec_{label}",
                _nodes=[(f"node_{label}", 0, 0, 0, 128, 0xBEEF, 0)],
                graph=SimpleNamespace(replay=lambda: replay_launches.append(1)),
            )

        rt = SimpleNamespace(
            _sharded_replays={
                torch.bfloat16: [(64, _make_ring("rs"), _make_ring("ag"))]
            }
        )
        # Success path: probes both ag_ring and rs_ring on host, 0 graph launches
        assert probe_fn(rt, torch.bfloat16, torch.device("cpu"), 8) is False
        assert len(set_params_calls) == 2
        assert replay_launches == []

        # Failure path: returns True cleanly without launching GPU work
        return_code[0] = 1  # cudaErrorInvalidValue
        assert probe_fn(rt, torch.bfloat16, torch.device("cpu"), 8) is True
        assert replay_launches == []
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


