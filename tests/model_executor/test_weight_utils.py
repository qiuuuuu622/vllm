# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import tempfile
from pathlib import Path
from unittest.mock import Mock

import huggingface_hub.constants
import pytest
import torch
from huggingface_hub.utils import LocalEntryNotFoundError

import vllm.model_executor.model_loader.weight_utils as weight_utils
from vllm.model_executor.model_loader.weight_utils import (
    download_weights_from_hf,
    drop_checkpoint_cache,
    drop_checkpoint_cache_if_needed,
    initialize_single_dummy_weight,
    load_attention_sink,
    maybe_remap_kv_scale_name,
    should_drop_checkpoint_cache_before_init,
)
from vllm.platforms import current_platform


@pytest.mark.parametrize(
    "checkpoint_heads,runtime_heads,tp_size",
    [(8, 4, 2), (8, 8, 1), (8, 6, 2), (16, 12, 4)],
)
def test_attention_sink_loader_shapes(
    monkeypatch, checkpoint_heads, runtime_heads, tp_size
):
    """Each rank loads its checkpoint heads and disables only padded heads."""
    monkeypatch.setattr(
        weight_utils, "get_tensor_model_parallel_world_size", lambda: tp_size
    )
    checkpoint = torch.arange(checkpoint_heads, dtype=torch.float32)
    for tp_rank in range(tp_size):
        monkeypatch.setattr(
            weight_utils, "get_tensor_model_parallel_rank", lambda rank=tp_rank: rank
        )
        param = torch.nn.Parameter(torch.zeros(runtime_heads), requires_grad=False)
        load_attention_sink(param, checkpoint)
        local_heads = checkpoint.chunk(tp_size)[tp_rank]
        expected = torch.cat(
            (
                local_heads,
                torch.full((runtime_heads - local_heads.numel(),), -torch.inf),
            )
        )
        assert torch.equal(param, expected)


@pytest.mark.parametrize(
    "checkpoint_shape,runtime_shape,error",
    [
        ((2, 4), (4,), RuntimeError),
        ((8,), (2, 2), AssertionError),
        ((7,), (4,), ValueError),
        ((8,), (3,), AssertionError),
    ],
)
def test_attention_sink_loader_rejects_invalid_shapes(
    monkeypatch, checkpoint_shape, runtime_shape, error
):
    """Invalid sink shapes fail before changing the runtime parameter."""
    monkeypatch.setattr(weight_utils, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(weight_utils, "get_tensor_model_parallel_rank", lambda: 0)
    param = torch.nn.Parameter(torch.ones(runtime_shape), requires_grad=False)
    with pytest.raises(error):
        load_attention_sink(param, torch.zeros(checkpoint_shape))
    assert torch.equal(param, torch.ones(runtime_shape))


@pytest.mark.parametrize("param_dtype", [torch.bfloat16, torch.float32])
def test_attention_sink_loader_keeps_param_dtype(monkeypatch, param_dtype):
    """A checkpoint dtype different from the runtime parameter is cast, not copied."""
    monkeypatch.setattr(weight_utils, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(weight_utils, "get_tensor_model_parallel_rank", lambda: 0)
    param = torch.nn.Parameter(torch.zeros(4, dtype=param_dtype), requires_grad=False)
    load_attention_sink(param, torch.arange(4, dtype=torch.float32))
    assert param.dtype == param_dtype
    assert torch.equal(param.float(), torch.arange(4, dtype=torch.float32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_attention_sink_loader_accepts_cpu_checkpoint(monkeypatch):
    """Sinks are normally loaded from CPU checkpoints into device parameters."""
    monkeypatch.setattr(weight_utils, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(weight_utils, "get_tensor_model_parallel_rank", lambda: 1)
    param = torch.nn.Parameter(
        torch.full((6,), 123.0, device="cuda"), requires_grad=False
    )
    # The test suite sets the default device, so pin the checkpoint to CPU.
    checkpoint = torch.arange(8, dtype=torch.float32, device="cpu")
    load_attention_sink(param, checkpoint)
    assert param.device.type == "cuda"
    expected = torch.arange(4, 8, dtype=torch.float32, device="cpu")
    assert torch.equal(param[:4].cpu(), expected)
    assert torch.isinf(param[4:]).all() and (param[4:] < 0).all()


@pytest.mark.parametrize(
    "num_heads,dtype", [(4, torch.float32), (8, torch.bfloat16), (6, None)]
)
def test_make_attention_sink_registers_loader_and_padding(num_heads, dtype):
    """The factory is the single place that creates and registers a sink."""
    sink = weight_utils.make_attention_sink(num_heads, dtype)
    assert sink.shape == (num_heads,)
    assert sink.dtype == (dtype or torch.get_default_dtype())
    assert sink.requires_grad is False
    assert torch.isinf(sink).all() and (sink < 0).all()
    assert sink.weight_loader.func is load_attention_sink


def test_attention_sink_without_tp_loads_every_head(monkeypatch):
    """A layer that runs every head on each TP rank loads the whole sink."""
    monkeypatch.setattr(weight_utils, "get_tensor_model_parallel_world_size", lambda: 8)
    monkeypatch.setattr(weight_utils, "get_tensor_model_parallel_rank", lambda: 3)
    sink = weight_utils.make_attention_sink(16, torch.float32, disable_tp=True)
    sink.weight_loader(sink, torch.arange(16, dtype=torch.float32))
    assert torch.equal(sink.data, torch.arange(16, dtype=torch.float32))


def test_download_weights_from_hf():
    with tempfile.TemporaryDirectory() as tmpdir:
        # assert LocalEntryNotFoundError error is thrown
        # if offline is set and model is not cached
        huggingface_hub.constants.HF_HUB_OFFLINE = True
        with pytest.raises(LocalEntryNotFoundError):
            download_weights_from_hf(
                "facebook/opt-125m",
                allow_patterns=["*.safetensors", "*.bin"],
                cache_dir=tmpdir,
            )

        # download the model
        huggingface_hub.constants.HF_HUB_OFFLINE = False
        download_weights_from_hf(
            "facebook/opt-125m",
            allow_patterns=["*.safetensors", "*.bin"],
            cache_dir=tmpdir,
        )

        # now it should work offline
        huggingface_hub.constants.HF_HUB_OFFLINE = True
        assert (
            download_weights_from_hf(
                "facebook/opt-125m",
                allow_patterns=["*.safetensors", "*.bin"],
                cache_dir=tmpdir,
            )
            is not None
        )


class TestMaybeRemapKvScaleName:
    """Tests for maybe_remap_kv_scale_name covering all checkpoint formats."""

    PARAMS_DICT = {
        "model.layers.0.self_attn.attn.k_scale": None,
        "model.layers.0.self_attn.attn.v_scale": None,
        "model.layers.0.self_attn.attn.q_scale": None,
        "model.layers.0.self_attn.qkv_proj.weight": None,
    }

    def test_qkv_proj_k_scale(self):
        """Qwen3-MoE / llm-compressor format: qkv_proj.k_scale -> attn.k_scale
        Regression test for https://github.com/vllm-project/vllm/issues/25047"""
        result = maybe_remap_kv_scale_name(
            "model.layers.0.self_attn.qkv_proj.k_scale", self.PARAMS_DICT
        )
        assert result == "model.layers.0.self_attn.attn.k_scale"

    def test_qkv_proj_v_scale(self):
        """Qwen3-MoE / llm-compressor format: qkv_proj.v_scale -> attn.v_scale
        Regression test for https://github.com/vllm-project/vllm/issues/25047"""
        result = maybe_remap_kv_scale_name(
            "model.layers.0.self_attn.qkv_proj.v_scale", self.PARAMS_DICT
        )
        assert result == "model.layers.0.self_attn.attn.v_scale"

    def test_modelopt_k_proj_k_scale(self):
        """ModelOpt format: k_proj.k_scale -> attn.k_scale."""
        result = maybe_remap_kv_scale_name(
            "model.layers.0.self_attn.k_proj.k_scale", self.PARAMS_DICT
        )
        assert result == "model.layers.0.self_attn.attn.k_scale"

    def test_modelopt_v_proj_v_scale(self):
        """ModelOpt format: v_proj.v_scale -> attn.v_scale."""
        result = maybe_remap_kv_scale_name(
            "model.layers.0.self_attn.v_proj.v_scale", self.PARAMS_DICT
        )
        assert result == "model.layers.0.self_attn.attn.v_scale"

    def test_deprecated_kv_scale(self):
        """Old format: kv_scale -> attn.k_scale (deprecated)."""
        result = maybe_remap_kv_scale_name(
            "model.layers.0.self_attn.kv_scale", self.PARAMS_DICT
        )
        assert result == "model.layers.0.self_attn.attn.k_scale"

    def test_default_bare_k_scale(self):
        """Default format: .k_scale -> .attn.k_scale."""
        result = maybe_remap_kv_scale_name(
            "model.layers.0.self_attn.k_scale", self.PARAMS_DICT
        )
        assert result == "model.layers.0.self_attn.attn.k_scale"

    def test_non_scale_name_unchanged(self):
        """Non-scale names should be returned unchanged."""
        name = "model.layers.0.self_attn.qkv_proj.weight"
        result = maybe_remap_kv_scale_name(name, self.PARAMS_DICT)
        assert result == name

    def test_nvfp4_modelopt_k_proj_k_scale(self):
        """ModelOpt NVFP4 format (e.g. nvidia/Qwen3-30B-A3B-NVFP4):
        k_proj.k_scale -> attn.k_scale.
        Validates that NVFP4 checkpoints are not broken by this change."""
        result = maybe_remap_kv_scale_name(
            "model.layers.0.self_attn.k_proj.k_scale", self.PARAMS_DICT
        )
        assert result == "model.layers.0.self_attn.attn.k_scale"

    def test_nvfp4_modelopt_v_proj_v_scale(self):
        """ModelOpt NVFP4 format (e.g. nvidia/Qwen3-30B-A3B-NVFP4):
        v_proj.v_scale -> attn.v_scale.
        Validates that NVFP4 checkpoints are not broken by this change."""
        result = maybe_remap_kv_scale_name(
            "model.layers.0.self_attn.v_proj.v_scale", self.PARAMS_DICT
        )
        assert result == "model.layers.0.self_attn.attn.v_scale"

    def test_qwen3_vl_moe_qkv_proj_k_scale(self):
        """Qwen3-VL-MoE uses the same fused qkv_proj naming as Qwen3-MoE.
        Regression test for qwen3_vl_moe.py fix (same bug as #25047)."""
        result = maybe_remap_kv_scale_name(
            "model.layers.0.self_attn.qkv_proj.k_scale", self.PARAMS_DICT
        )
        assert result == "model.layers.0.self_attn.attn.k_scale"

    def test_qwen3_vl_moe_qkv_proj_v_scale(self):
        """Qwen3-VL-MoE uses the same fused qkv_proj naming as Qwen3-MoE.
        Regression test for qwen3_vl_moe.py fix (same bug as #25047)."""
        result = maybe_remap_kv_scale_name(
            "model.layers.0.self_attn.qkv_proj.v_scale", self.PARAMS_DICT
        )
        assert result == "model.layers.0.self_attn.attn.v_scale"

    def test_nvfp4_weight_scale_not_remapped(self):
        """NVFP4 weight_scale should not be touched by remap (not a kv scale)."""
        name = "model.layers.0.self_attn.k_proj.weight_scale"
        result = maybe_remap_kv_scale_name(name, self.PARAMS_DICT)
        assert result == name

    def test_nvfp4_input_scale_not_remapped(self):
        """NVFP4 input_scale should not be touched by remap (not a kv scale)."""
        name = "model.layers.0.self_attn.k_proj.input_scale"
        result = maybe_remap_kv_scale_name(name, self.PARAMS_DICT)
        assert result == name

    def test_missing_target_returns_none(self):
        """If remapped name not in params_dict, return None."""
        empty_params: dict[str, None] = {}
        result = maybe_remap_kv_scale_name(
            "model.layers.0.self_attn.qkv_proj.k_scale", empty_params
        )
        assert result is None


def test_checkpoint_weight_mapper_discards_serialized_g_idx():
    from vllm.model_executor.layers.quantization.base_config import (
        QuantizationConfig,
    )

    mapper = QuantizationConfig.get_checkpoint_weight_mapper()

    assert mapper._map_name("model.layers.0.g_idx") is None
    assert mapper._map_name("model.layers.0.qweight") == "model.layers.0.qweight"


class TestKvCacheScaleMapper:
    """The `WeightsMapper` returned by `get_cache_scale_mapper` replaces the
    per-model `maybe_remap_kv_scale_name` calls. It must remap the same set of
    checkpoint formats (the non-`params_dict`-dependent ones) and be idempotent
    so it composes safely with a model's own qkv/gate_up `hf_to_vllm_mapper`."""

    def _mapper(self):
        # `get_cache_scale_mapper` does not use `self`; call it on the base
        # class to get the default (non-config-specific) mapper.
        from vllm.model_executor.layers.quantization.base_config import (
            QuantizationConfig,
        )

        return QuantizationConfig.get_cache_scale_mapper()

    def _map(self, name: str) -> str | None:
        return self._mapper()._map_name(name)

    @pytest.mark.parametrize(
        "name,expected",
        [
            # Qwen3-MoE / llm-compressor fused qkv_proj
            (
                "model.layers.0.self_attn.qkv_proj.k_scale",
                "model.layers.0.self_attn.attn.k_scale",
            ),
            (
                "model.layers.0.self_attn.qkv_proj.v_scale",
                "model.layers.0.self_attn.attn.v_scale",
            ),
            # ModelOpt / NVFP4 k_proj/v_proj
            (
                "model.layers.0.self_attn.k_proj.k_scale",
                "model.layers.0.self_attn.attn.k_scale",
            ),
            (
                "model.layers.0.self_attn.v_proj.v_scale",
                "model.layers.0.self_attn.attn.v_scale",
            ),
            # deprecated fused kv_scale and bare scales
            (
                "model.layers.0.self_attn.kv_scale",
                "model.layers.0.self_attn.attn.k_scale",
            ),
            (
                "model.layers.0.self_attn.k_scale",
                "model.layers.0.self_attn.attn.k_scale",
            ),
            # NemotronH mixer
            (
                "model.layers.0.mixer.k_proj.k_scale",
                "model.layers.0.mixer.attn.k_scale",
            ),
            # already in vLLM form -> unchanged (idempotent)
            (
                "model.layers.0.self_attn.attn.k_scale",
                "model.layers.0.self_attn.attn.k_scale",
            ),
            # non-kv scales must not be touched
            (
                "model.layers.0.self_attn.k_proj.weight_scale",
                "model.layers.0.self_attn.k_proj.weight_scale",
            ),
            (
                "model.layers.0.self_attn.k_proj.input_scale",
                "model.layers.0.self_attn.k_proj.input_scale",
            ),
            # regular weights untouched
            (
                "model.layers.0.self_attn.q_proj.weight",
                "model.layers.0.self_attn.q_proj.weight",
            ),
        ],
    )
    def test_remap(self, name, expected):
        assert self._map(name) == expected

    @pytest.mark.parametrize(
        "name",
        [
            "model.layers.0.self_attn.k_scale",
            "model.layers.0.self_attn.k_proj.k_scale",
            "model.layers.0.self_attn.qkv_proj.v_scale",
            "model.layers.0.mixer.k_proj.k_scale",
        ],
    )
    def test_idempotent(self, name):
        once = self._map(name)
        assert once is not None
        assert self._map(once) == once

    def test_composes_with_qkv_mapper(self):
        """Applied together with a model's qkv/gate_up mapper, the regex scale
        rules run before the substr rename, so scales are normalized to `.attn.`
        and regular projections are still fused correctly."""
        from vllm.model_executor.models.utils import WeightsMapper

        model_mapper = WeightsMapper(
            orig_to_new_substr={
                ".q_proj": ".qkv_proj.q",
                ".k_proj": ".qkv_proj.k",
                ".v_proj": ".qkv_proj.v",
            }
        )
        # AutoWeightsLoader does `mapper |= cache_scale_mapper`
        combined = model_mapper | self._mapper()

        assert (
            combined._map_name("model.layers.0.self_attn.q_proj.weight")
            == "model.layers.0.self_attn.qkv_proj.q.weight"
        )
        assert (
            combined._map_name("model.layers.0.self_attn.k_proj.k_scale")
            == "model.layers.0.self_attn.attn.k_scale"
        )
        assert (
            combined._map_name("model.layers.0.self_attn.k_scale")
            == "model.layers.0.self_attn.attn.k_scale"
        )

    @pytest.mark.parametrize(
        "name,expected",
        [
            ("transformer.h.0.attn.k_scale", "transformer.h.0.attn.attn.k_scale"),
            # deprecated fused kv_scale
            ("transformer.h.0.attn.kv_scale", "transformer.h.0.attn.attn.k_scale"),
            # already in vLLM form -> unchanged
            (
                "transformer.h.0.attn.attn.k_scale",
                "transformer.h.0.attn.attn.k_scale",
            ),
            # other weights untouched
            (
                "transformer.h.0.attn.k_proj.weight",
                "transformer.h.0.attn.k_proj.weight",
            ),
        ],
    )
    def test_attention_named_attn(self, name, expected):
        """Scales on an HF attention module named `attn` (e.g. GPT-J) must
        reach the nested vLLM `Attention`, which the default rule skips because
        the names already end in `.attn.k_scale`."""
        from vllm.model_executor.models.transformers.base import (
            NESTED_ATTN_SCALE_MAPPER,
        )

        # AutoWeightsLoader does `mapper |= cache_scale_mapper`
        combined = NESTED_ATTN_SCALE_MAPPER | self._mapper()
        assert combined._map_name(name) == expected


@pytest.mark.parametrize(
    ("index", "calls"),
    [
        (
            (
                '{"weight_map": {"a": "tensors/nested.safetensors", '
                '"b": "tensors/missing.safetensors"}}'
            ),
            2,
        ),
        ("{", 1),
    ],
)
@pytest.mark.parametrize("fails", [False, True])
def test_drop_checkpoint_cache_releases_local_weight_files(
    tmp_path, monkeypatch, fails, index, calls
):
    """Evict only weights, also the ones the index lists under tensors/; cache
    eviction errors and a broken index must not prevent loading."""
    (tmp_path / "tensors").mkdir()
    for name in ("weights.safetensors", "tensors/nested.safetensors", "config.json"):
        (tmp_path / name).touch()
    (tmp_path / "model.safetensors.index.json").write_text(index)
    fadvise = Mock(side_effect=OSError("cache eviction failed") if fails else None)
    monkeypatch.setenv("VLLM_KEEP_CHECKPOINT_PAGE_CACHE", "0")
    monkeypatch.setattr("os.posix_fadvise", fadvise)
    drop_checkpoint_cache(str(tmp_path))
    assert fadvise.call_count == calls


def test_drop_checkpoint_cache_keeps_shards_with_wanted_weights(tmp_path, monkeypatch):
    """A shard holding a weight `keep_weights` accepts stays cached."""
    from safetensors.torch import save_file

    save_file({"model.layers.0.w": torch.zeros(2)}, tmp_path / "target.safetensors")
    save_file(
        {"model.layers.1.w": torch.zeros(2), "mtp.0.w": torch.zeros(2)},
        tmp_path / "shared.safetensors",
    )
    released = []
    monkeypatch.setenv("VLLM_KEEP_CHECKPOINT_PAGE_CACHE", "0")
    monkeypatch.setattr(
        "os.posix_fadvise",
        lambda fd, *_: released.append(Path(os.readlink(f"/proc/self/fd/{fd}")).name),
    )
    drop_checkpoint_cache(str(tmp_path), keep_weights=lambda n: n.startswith("mtp."))
    assert released == ["target.safetensors"]


@pytest.mark.parametrize("node_rank", [0, 1])
def test_drop_checkpoint_cache_evicts_once_per_node(tmp_path, monkeypatch, node_rank):
    """Under torch.distributed, one rank per node evicts between two world
    barriers: no rank evicts shards another rank is still reading."""
    (tmp_path / "weights.safetensors").touch()
    events = []
    world = Mock(barrier=lambda: events.append("barrier"))
    monkeypatch.setenv("VLLM_KEEP_CHECKPOINT_PAGE_CACHE", "0")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(weight_utils, "get_world_group", lambda: world)
    monkeypatch.setattr(weight_utils, "_node_rank", lambda: (node_rank, 8))
    monkeypatch.setattr("os.posix_fadvise", lambda *_: events.append("evict"))
    drop_checkpoint_cache(str(tmp_path))
    evictions = ["evict"] if node_rank == 0 else []
    assert events == ["barrier", *evictions, "barrier"]


def test_drop_checkpoint_cache_only_weights_indexed(tmp_path, monkeypatch):
    """`only_weights` uses the safetensors index without opening indexed shards
    and composes with `keep_weights`."""
    import json

    for name in ("target.safetensors", "shared.safetensors", "draft.safetensors"):
        (tmp_path / name).write_bytes(b"x" * 16)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.layers.0.w": "target.safetensors",
                    "model.layers.1.w": "shared.safetensors",
                    "mtp.0.w": "shared.safetensors",
                    "mtp.1.w": "draft.safetensors",
                }
            }
        )
    )
    monkeypatch.setattr(
        weight_utils,
        "_holds_weight",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("_holds_weight must not open indexed shards")
        ),
    )

    released: list[str] = []
    monkeypatch.setenv("VLLM_KEEP_CHECKPOINT_PAGE_CACHE", "0")
    monkeypatch.setattr(
        "os.posix_fadvise",
        lambda fd, *_: released.append(Path(os.readlink(f"/proc/self/fd/{fd}")).name),
    )
    drop_checkpoint_cache(str(tmp_path), only_weights=lambda n: n.startswith("mtp."))
    assert sorted(released) == ["draft.safetensors", "shared.safetensors"]

    released.clear()
    drop_checkpoint_cache(
        str(tmp_path),
        only_weights=lambda n: n.startswith("mtp."),
        keep_weights=lambda n: n == "model.layers.1.w",
    )
    assert released == ["draft.safetensors"]


def test_drop_checkpoint_cache_only_weights_unindexed(tmp_path, monkeypatch):
    """Without an index, `only_weights` falls back to `_holds_weight`."""
    from safetensors.torch import save_file

    save_file({"model.layers.0.w": torch.zeros(2)}, tmp_path / "target.safetensors")
    save_file(
        {"model.layers.1.w": torch.zeros(2), "mtp.0.w": torch.zeros(2)},
        tmp_path / "shared.safetensors",
    )
    save_file({"mtp.1.w": torch.zeros(2)}, tmp_path / "draft.safetensors")

    released: list[str] = []
    monkeypatch.setenv("VLLM_KEEP_CHECKPOINT_PAGE_CACHE", "0")
    monkeypatch.setattr(
        "os.posix_fadvise",
        lambda fd, *_: released.append(Path(os.readlink(f"/proc/self/fd/{fd}")).name),
    )
    drop_checkpoint_cache(str(tmp_path), only_weights=lambda n: n.startswith("mtp."))
    assert sorted(released) == ["draft.safetensors", "shared.safetensors"]

    released.clear()
    drop_checkpoint_cache(
        str(tmp_path),
        only_weights=lambda n: n.startswith("mtp."),
        keep_weights=lambda n: n == "model.layers.1.w",
    )
    assert released == ["draft.safetensors"]


def test_drop_checkpoint_cache_parallel_fadvise(tmp_path, monkeypatch):
    """Multi-shard eviction runs `posix_fadvise` concurrently across threads."""
    import threading

    shard_names = [f"shard-{i:02d}.safetensors" for i in range(8)]
    for name in shard_names:
        (tmp_path / name).write_bytes(b"z" * 32)

    barrier = threading.Barrier(4, timeout=5.0)
    lock = threading.Lock()
    entered_barrier = 0
    released: list[str] = []
    thread_ids: set[int] = set()

    def fake_fadvise(fd, offset, length, advice):
        nonlocal entered_barrier
        assert offset == 0 and length == 0 and advice == os.POSIX_FADV_DONTNEED
        name = Path(os.readlink(f"/proc/self/fd/{fd}")).name
        with lock:
            thread_ids.add(threading.get_ident())
            wait_on_barrier = entered_barrier < 4
            if wait_on_barrier:
                entered_barrier += 1
        if wait_on_barrier:
            barrier.wait()
        with lock:
            released.append(name)

    monkeypatch.setenv("VLLM_KEEP_CHECKPOINT_PAGE_CACHE", "0")
    monkeypatch.setattr("os.posix_fadvise", fake_fadvise)
    drop_checkpoint_cache(str(tmp_path))
    assert sorted(released) == shard_names
    assert len(thread_ids) >= 4


@pytest.mark.parametrize(
    ("mode", "avail_gib", "min_gib", "expected_evict"),
    [
        ("auto", 600.0, "512", False),
        ("auto", 256.0, "512", True),
        ("auto", 300.0, "256", False),
        ("1", 64.0, "512", False),
        ("force", 64.0, "512", False),
        ("0", 1024.0, "512", True),
        ("false", 1024.0, "512", True),
    ],
)
def test_drop_checkpoint_cache_smart_page_cache_retention(
    tmp_path, monkeypatch, mode, avail_gib, min_gib, expected_evict
):
    """`VLLM_KEEP_CHECKPOINT_PAGE_CACHE` auto mode skips eviction when host
    `MemAvailable >= VLLM_KEEP_CHECKPOINT_PAGE_CACHE_MIN_AVAIL_GIB`, and under
    torch.distributed still synchronizes both world barriers across nodes."""
    from vllm.envs_compile_factors import NOT_COMPILE_FACTORS

    assert "VLLM_KEEP_CHECKPOINT_PAGE_CACHE" in NOT_COMPILE_FACTORS
    assert "VLLM_KEEP_CHECKPOINT_PAGE_CACHE_MIN_AVAIL_GIB" in NOT_COMPILE_FACTORS

    (tmp_path / "weights.safetensors").touch()
    monkeypatch.setenv("VLLM_KEEP_CHECKPOINT_PAGE_CACHE", mode)
    monkeypatch.setenv("VLLM_KEEP_CHECKPOINT_PAGE_CACHE_MIN_AVAIL_GIB", min_gib)
    monkeypatch.setattr(weight_utils.sys, "platform", "linux")
    monkeypatch.setattr(weight_utils, "_read_mem_available_gib", lambda: avail_gib)
    monkeypatch.setattr("os.POSIX_FADV_DONTNEED", 4, raising=False)
    fadvise = Mock()
    monkeypatch.setattr("os.posix_fadvise", fadvise, raising=False)

    drop_checkpoint_cache(str(tmp_path))
    assert fadvise.call_count == (1 if expected_evict else 0)

    # Distributed auto mode keeps world barriers balanced even when skipping
    # eviction on high-RAM nodes.
    if mode == "auto":
        events: list[str] = []
        world = Mock(barrier=lambda: events.append("barrier"))
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(weight_utils, "get_world_group", lambda: world)
        monkeypatch.setattr(weight_utils, "_node_rank", lambda: (0, 8))
        monkeypatch.setattr(
            "os.posix_fadvise", lambda *_: events.append("evict"), raising=False
        )
        drop_checkpoint_cache(str(tmp_path))
        expected_events = (
            ["barrier", "evict", "barrier"]
            if expected_evict
            else ["barrier", "barrier"]
        )
        assert events == expected_events


def test_drop_checkpoint_cache_if_needed_generic_and_snapshot_subdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Generic pre-load eviction skips meta device, non-disk formats, and
    custom snapshot_subdir hits, and forwards checkpoint options on miss."""
    from types import SimpleNamespace
    from typing import Any

    import vllm.envs as envs
    from vllm.model_executor.model_loader import weight_snapshot, weight_snapshot_key

    cfg: Any = SimpleNamespace(
        model_config=SimpleNamespace(
            model="/ckpt/base",
            model_weights="/ckpt/weights",
            revision="rev-42",
        ),
        load_config=SimpleNamespace(
            load_format="auto",
            download_dir="/tmp/dl",
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            enable_elastic_ep=False,
        ),
        lora_config=None,
    )

    monkeypatch.setattr(envs, "VLLM_WEIGHT_SNAPSHOT_DIR", None)
    evict_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    monkeypatch.setattr(
        weight_utils,
        "drop_checkpoint_cache",
        lambda *args, **kwargs: evict_calls.append((args, kwargs)),
    )

    # Skips on meta device.
    with torch.device("meta"):
        assert drop_checkpoint_cache_if_needed(cfg, "model") is False
    assert evict_calls == []

    # Runs and forwards model_weights/revision/download_dir when needed.
    def keep_fn(name: str) -> bool:
        return name.startswith("draft.")

    assert drop_checkpoint_cache_if_needed(cfg, "model", keep_weights=keep_fn) is True
    assert len(evict_calls) == 1
    args, kwargs = evict_calls[0]
    assert args == ("/ckpt/weights",)
    assert kwargs == {
        "revision": "rev-42",
        "cache_dir": "/tmp/dl",
        "keep_weights": keep_fn,
        "only_weights": None,
    }

    # Custom snapshot_subdir skips eviction on matching usable snapshot.
    draft_dir = tmp_path / "dspark"
    draft_dir.mkdir()
    manifest = draft_dir / "draftkey-layout0-rank0.json"
    manifest.write_text("{}")
    monkeypatch.setattr(envs, "VLLM_WEIGHT_SNAPSHOT_DIR", str(tmp_path))
    monkeypatch.setattr(weight_utils.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    seen_roles: list[str] = []

    def fake_identity(v_cfg, m_cfg, source, role, prefix, tp_size):
        seen_roles.append(role)
        return {"role": role}

    monkeypatch.setattr(weight_snapshot_key, "snapshot_identity", fake_identity)
    monkeypatch.setattr(weight_snapshot_key, "identity_key", lambda _: "draftkey")
    monkeypatch.setattr(
        weight_snapshot,
        "_usable_manifest",
        lambda path: object() if path == manifest else None,
    )

    evict_calls.clear()
    assert (
        should_drop_checkpoint_cache_before_init(cfg, "model", snapshot_subdir="dspark")
        is False
    )
    assert (
        drop_checkpoint_cache_if_needed(cfg, "model", snapshot_subdir="dspark") is False
    )
    assert seen_roles == ["dspark", "dspark"]
    assert evict_calls == []


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.float8_e4m3fnuz,
        torch.float8_e5m2fnuz,
    ],
)
def test_dummy_fp8_weight_uses_full_range(dtype):
    """FP8 weights get random finite codes across the range, as real checkpoints
    use it: a narrow range lets power-capped GPUs run GEMMs faster than real
    weights do, which skews dummy-weight benchmarks."""
    params = [torch.empty(1 << 16, dtype=dtype) for _ in range(2)]
    for param in params:
        initialize_single_dummy_weight(param, name="weight")
    values = params[0].float()
    assert values.isfinite().all()
    assert values.abs().max() >= torch.finfo(dtype).max / 2
    assert params[0].view(torch.uint8).unique().numel() > 240
    assert torch.equal(params[0].view(torch.uint8), params[1].view(torch.uint8))


def test_dummy_fp8_weight_keeps_explicit_range():
    """An explicit range still samples uniformly within it."""
    param = torch.empty(4096, dtype=torch.float8_e4m3fn)
    initialize_single_dummy_weight(param, low=-0.5, high=0.5)
    assert param.float().abs().max() <= 0.5


@pytest.mark.parametrize(
    ("dtype", "name"),
    [(torch.float8_e8m0fnu, "weight_scale_inv"), (torch.uint8, "w13_weight_scale")],
)
def test_dummy_e8m0_scale_is_fixed_exponent(dtype, name):
    """E8M0 scales, including uint8-stored ones, get a finite 2**-7."""
    param = torch.empty(64, dtype=dtype)
    initialize_single_dummy_weight(param, name=name)
    assert (param.view(torch.uint8) == 120).all()


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8, torch.float4_e2m1fn_x2])
def test_dummy_packed_weight_gets_random_bytes(dtype):
    """Packed weights are filled deterministically instead of left uninitialized."""
    # Some backends can't fill packed FP4 directly, so view zeroed bytes.
    params = [torch.zeros(4096, dtype=torch.uint8).view(dtype) for _ in range(2)]
    for param in params:
        initialize_single_dummy_weight(param, name="w13_weight")
    raw = params[0].view(torch.uint8)
    assert raw.unique().numel() > 250
    assert torch.equal(raw, params[1].view(torch.uint8))


@pytest.mark.skipif(current_platform.is_rocm(), reason="ROCm zeroes integer params")
def test_dummy_wide_integer_param_is_untouched():
    """Wider integer params may be indices, so random values are unsafe."""
    param = torch.arange(16, dtype=torch.int32)
    initialize_single_dummy_weight(param, name="g_idx")
    assert torch.equal(param, torch.arange(16, dtype=torch.int32))


def test_dummy_norm_weights_are_neutral(default_vllm_config):
    """Dummy norms stay identity-like, keeping activations at a realistic scale."""
    from vllm.model_executor.layers.layernorm import (
        GemmaRMSNorm,
        LayerNorm,
        RMSNorm,
        RMSNormGated,
    )

    expected = {
        RMSNorm(16): {"weight": 1.0},
        GemmaRMSNorm(16): {"weight": 0.0},
        LayerNorm(16): {"weight": 1.0, "bias": 0.0},
        RMSNormGated(16): {"weight": 1.0},
    }
    for norm, values in expected.items():
        for name, param in norm.named_parameters():
            param.data.uniform_(-5, 5)
            initialize_single_dummy_weight(param, name=name)
            assert torch.all(param == values[name]), (type(norm).__name__, name)


if __name__ == "__main__":
    test_download_weights_from_hf()
