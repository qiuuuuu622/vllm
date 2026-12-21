# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for zero-residual-JIT startup & VRAM snapshot stability."""

from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import pytest
import torch

from tests.v1.core.utils import new_kv_cache_group
from vllm.model_executor.model_loader import weight_snapshot_key as wsk
from vllm.model_executor.model_loader import weight_snapshot_vram as wsv
from vllm.model_executor.warmup.jit_warmup import (
    JitWarmupRegistry,
    is_pure_decode_kv_consumer,
)
from vllm.v1.attention.backends.mla.prefill import flash_attn as fa4_mla_mod
from vllm.v1.attention.backends.mla.prefill.flash_attn import (
    FA4MLALayerConfig,
    FA4MLAPrefillKernel,
)
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, MambaSpec
from vllm.v1.worker.gpu import warmup

_PATCH_PATH = (
    Path(__file__).resolve().parents[3]
    / "vllm"
    / "vllm_flash_attn"
    / "_cute_aux_patch.py"
)
_SPEC = importlib.util.spec_from_file_location("_cute_aux_patch_mod", _PATCH_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_PATCH_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_PATCH_MOD)
patch_aux_data_class = _PATCH_MOD.patch_aux_data_class


def _mi350x_hybrid_runner(
    steps: list, *, num_blocks: int, ssm_num_blocks: int
) -> SimpleNamespace:
    attn_spec = AttentionSpec(
        block_size=64, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    mamba_spec = MambaSpec(
        shapes=((1536, 3), (32, 64)),
        dtypes=(torch.bfloat16, torch.float32),
        block_size=64,
    )
    groups = [
        new_kv_cache_group(["mla"], attn_spec),
        new_kv_cache_group(
            ["kda"],
            MambaManager.layer_config(
                mamba_spec, enable_prefix_caching=True, num_speculative_blocks=2
            ),
        ),
    ]
    groups[1] = replace(groups[1], ssm_state_pool=True)
    zeroed: list[list[int]] = []
    conn: list[bool] = []
    return SimpleNamespace(
        steps=steps,
        connector_states=conn,
        zeroed_blocks=zeroed,
        is_pooling_model=False,
        is_encoder_decoder=False,
        speculative_config=SimpleNamespace(max_num_new_slots_for_drafting=2),
        decode_query_len=3,
        max_num_tokens=8192,
        max_num_reqs=64,
        max_model_len=131072,
        model_config=SimpleNamespace(get_vocab_size=lambda: 128, max_model_len=131072),
        model_state=SimpleNamespace(max_encoder_len=0),
        kv_cache_config=KVCacheConfig(
            num_blocks=num_blocks,
            ssm_num_blocks=ssm_num_blocks,
            kv_cache_tensors=[],
            kv_cache_groups=groups,
        ),
        vllm_config=SimpleNamespace(
            is_mm_encoder_only=False,
            num_scheduled_spec_tokens=2,
            num_lookahead_tokens=2,
            cache_config=SimpleNamespace(enable_prefix_caching=True),
            kernel_config=SimpleNamespace(enable_jit_warmup=True),
            compilation_config=SimpleNamespace(max_cudagraph_capture_size=256),
            parallel_config=SimpleNamespace(
                decode_context_parallel_size=1,
                pipeline_parallel_size=1,
                use_ubatching=False,
                dbo_prefill_token_threshold=0,
            ),
            model_config=SimpleNamespace(max_model_len=131072),
        ),
        kv_connector=SimpleNamespace(set_disabled=conn.append),
        speculator=None, adaptive_verification=None, rejection_sampler=None,
        kv_block_zeroer=SimpleNamespace(zero_block_ids=zeroed.append),
        extensible_kv_cache=SimpleNamespace(
            warmup_committable_blocks=num_blocks, commit=lambda n: None
        ),
        ssm_extensible_kv_cache=SimpleNamespace(
            warmup_committable_blocks=ssm_num_blocks, commit=lambda n: None
        ),
    )


def test_extensible_kv_defers_serving_warmup_then_fits_331_ssm_slots_before_jit_monitor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(warmup, "HAS_TRITON", False)
    monkeypatch.setattr(warmup, "_warmup_kernels", lambda *a, **kw: None)

    events: list[str] = []
    steps: list = []
    runner = _mi350x_hybrid_runner(steps, num_blocks=16, ssm_num_blocks=8)
    assert warmup.warmup_kernels(runner, steps.append, lambda g: None) is True
    assert getattr(runner, "_serving_warmup_skipped_for_kv_blocks", False) is True
    assert steps == []

    runner.kv_cache_config.num_blocks = 24189
    runner.kv_cache_config.ssm_num_blocks = 331
    runner.extensible_kv_cache.warmup_committable_blocks = 24189
    runner.ssm_extensible_kv_cache.warmup_committable_blocks = 331

    def _exec(out):
        if not events:
            events.append("deferred_serving_warmup_step")
        steps.append(out)

    assert warmup.run_deferred_serving_warmup(runner, _exec, lambda g: None) is True
    events.append("activate_jit_monitor")
    assert events == ["deferred_serving_warmup_step", "activate_jit_monitor"]
    *batches, cleanup = steps
    assert len(batches) == 6 and cleanup.total_num_scheduled_tokens == 0
    temps = [
        (r.sampling_params.temperature, r.sampling_params.top_p)
        for r in batches[0].scheduled_new_reqs
    ]
    assert (0.0, 1.0) in temps and (0.6, 0.9) in temps
    assert "_serving_warmup_chunked_" in (batches[2].mamba_prefill_checkpoints or {})[1]
    assert runner.zeroed_blocks and len(runner.zeroed_blocks[0]) > 1


def test_pure_decode_kv_consumer_skips_fa4_mla_prefill_warmup_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _mk(c: bool, p: bool) -> SimpleNamespace:
        return SimpleNamespace(
            model_config=SimpleNamespace(dtype=torch.bfloat16),
            kv_transfer_config=SimpleNamespace(is_kv_consumer=c, is_kv_producer=p),
        )

    consumer_cfg, both_cfg, producer_cfg = (
        _mk(True, False),
        _mk(True, True),
        _mk(False, True),
    )
    unified_cfg = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16), kv_transfer_config=None
    )
    assert is_pure_decode_kv_consumer(consumer_cfg) is True
    assert not any(
        is_pure_decode_kv_consumer(cfg) for cfg in (both_cfg, producer_cfg, unified_cfg)
    )

    monkeypatch.setattr(fa4_mla_mod, "get_flash_attn_version", lambda **kw: 4)
    monkeypatch.setattr(
        fa4_mla_mod.current_platform, "is_device_capability", lambda cap: False
    )
    monkeypatch.setattr(
        fa4_mla_mod.current_platform,
        "is_device_capability_family",
        lambda cap: cap == 100,
    )
    import vllm.model_executor.layers.attention.mla_attention as mla_attn_mod

    fake_dims = SimpleNamespace(
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
    )
    monkeypatch.setattr(mla_attn_mod, "get_mla_dims", lambda _mc: fake_dims)
    layer_cfgs = (
        FA4MLALayerConfig(num_heads=128, mla_dims=fake_dims, window_size=None),
    )
    kernel = FA4MLAPrefillKernel()
    assert kernel.get_warmup_keys(consumer_cfg, layer_cfgs) == []
    assert len(kernel.get_warmup_keys(both_cfg, layer_cfgs)) == 40
    compiled: list[object] = []
    monkeypatch.setattr(kernel, "compile_many", lambda keys: compiled.extend(keys))
    reg = JitWarmupRegistry(consumer_cfg)
    reg.register(kernel, consumer_cfg, layer_cfgs)
    reg.warmup()
    assert compiled == []


def test_aux_data_cute_jit_argument_protocol_empty_and_populated() -> None:
    class FakeTensorArg:
        def __init__(self, ptr: int, tag: str) -> None:
            self.ptr, self.tag = ptr, tag

        def __c_pointers__(self):
            return [self.ptr]

        def __get_mlir_types__(self):
            return [f"ty:{self.tag}"]

        def __extract_mlir_values__(self):
            return [f"val:{self.tag}"]

        def __new_from_mlir_values__(self, values):
            return FakeTensorArg(self.ptr, f"rebuilt:{values[0]}")

    class FakeAuxData(NamedTuple):
        block_sparse_tensors: object = None
        aux_tensors: object = None

    assert patch_aux_data_class(FakeAuxData) is FakeAuxData
    assert patch_aux_data_class(FakeAuxData) is FakeAuxData
    empty = FakeAuxData()
    assert (empty.__c_pointers__(), empty.__get_mlir_types__()) == ([], [])
    assert empty.__extract_mlir_values__() == []
    assert empty.__new_from_mlir_values__([]) == FakeAuxData(None, None)

    t0, t1, t2 = (
        FakeTensorArg(0x1000, "cnt"),
        FakeTensorArg(0x2000, "idx"),
        FakeTensorArg(0x3000, "sinks"),
    )
    populated = FakeAuxData(block_sparse_tensors=(t0, None, t1), aux_tensors=[t2])
    assert populated.__c_pointers__() == [0x1000, 0x2000, 0x3000]
    assert populated.__get_mlir_types__() == ["ty:cnt", "ty:idx", "ty:sinks"]
    vals = populated.__extract_mlir_values__()
    assert vals == ["val:cnt", "val:idx", "val:sinks"]
    rebuilt = populated.__new_from_mlir_values__(vals)
    assert isinstance(rebuilt, FakeAuxData) and rebuilt.block_sparse_tensors[1] is None
    assert rebuilt.block_sparse_tensors[0].tag == "rebuilt:val:cnt"
    assert rebuilt.aux_tensors[0].tag == "rebuilt:val:sinks"


def test_vram_snapshot_fingerprint_ignores_unrelated_code_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "vllm"
    rels = (
        "model_executor/layer.py",
        "model_executor/warmup/jit_warmup.py",
        "model_executor/model_loader/weight_snapshot_vram.py",
        "models/kimi_k3/nvidia/model.py",
        "models/kimi_k3/nvidia/ops/attn_res.py",
        "v1/attention/backends/mla/prefill/flash_attn.py",
        "v1/worker/gpu/serving_warmup.py",
        "utils/mem_utils.py",
        "envs.py",
    )
    for rel in rels:
        (package / rel).parent.mkdir(parents=True, exist_ok=True)
        (package / rel).write_text("X = 1\n")

    def _digest() -> str:
        wsk.code_identity.cache_clear()
        return wsk.code_identity(package)[0]

    base = _digest()
    for non_weight_rel in rels[1:3] + rels[4:]:
        (package / non_weight_rel).write_text("X = 999\n")
        assert _digest() == base, f"{non_weight_rel} unexpectedly changed code_identity"

    # Editing actual model/layer weight construction changes `code_identity`,
    # while `orthogonal_env_normalized_identity` normalizes `code` for VRAM hits.
    (package / "models/kimi_k3/nvidia/model.py").write_text("X = 2\n")
    new_digest = _digest()
    assert new_digest != base
    id_old = {"version": wsk.VERSION, "config": {"tp": 8}, "env": {}, "code": base}
    id_new = {
        "version": wsk.VERSION,
        "config": {"tp": 8},
        "env": {},
        "code": new_digest,
    }
    assert wsk.orthogonal_env_normalized_identity(id_old) == (
        wsk.orthogonal_env_normalized_identity(id_new)
    )

    monkeypatch.delenv("VLLM_WEIGHT_SNAPSHOT_IGNORE_CODE_HASH", raising=False)
    assert wsv._vram_ignore_code_hash() is True
    monkeypatch.setenv("VLLM_WEIGHT_SNAPSHOT_IGNORE_CODE_HASH", "0")
    assert wsv._vram_ignore_code_hash() is False
