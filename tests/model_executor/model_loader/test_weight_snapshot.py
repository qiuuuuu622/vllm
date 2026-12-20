# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import errno
import os
import shutil
import threading
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import msgspec
import pytest
import torch
from torch import nn

from vllm.config import AttentionConfig, KernelConfig, ParallelConfig
from vllm.model_executor.model_loader import weight_snapshot_save
from vllm.model_executor.model_loader.weight_snapshot import explain_miss
from vllm.model_executor.model_loader.weight_snapshot_key import (
    checkpoint_identity,
    code_identity,
    config_identity,
    env_identity,
    identity_key,
)
from vllm.model_executor.model_loader.weight_snapshot_save import save_snapshot
from vllm.model_executor.model_loader.weight_snapshot_state import (
    SnapshotState,
    _walk,
    collect_state,
)
from vllm.model_executor.model_loader.weight_snapshot_store import (
    blob_path,
    load_blobs,
    read_manifest,
)
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor


class OneRank:
    """This rank, with peers that vote `peer_ok` and plan `peer_needs`."""

    def __init__(self, peer_ok=(), peer_needs=()) -> None:
        self.peer_ok = list(peer_ok)
        self.peer_needs = peer_needs

    def all(self, ok: bool) -> bool:
        peer = self.peer_ok.pop(0) if self.peer_ok else True
        return ok and peer

    def gather(self, item):
        file_system, _ = item
        return [item] + [
            (file_system if same else ("other-host", 1), need)
            for same, need in self.peer_needs
        ]


def _state(**tensors: torch.Tensor) -> SnapshotState:
    return SnapshotState(dict(sorted(tensors.items())), {})


def _save(root, name, state, ranks=None):
    path = root / "target" / f"{name}-rank0.json"
    return path, save_snapshot(path, state, {}, {"name": name}, ranks or OneRank())


def _files(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


def _serving(model_factors: dict, **overrides) -> tuple[Any, Any]:
    """A config whose weight settings are DeepSeek V4.1 production's."""
    model = SimpleNamespace(convert="none", compile_factors=lambda: model_factors)
    config = SimpleNamespace(
        speculative_config=None,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16384, max_num_seqs=16),
        parallel_config=ParallelConfig(tensor_parallel_size=8),
        kernel_config=KernelConfig(moe_backend="humming", linear_backend="b12x"),
        attention_config=AttentionConfig(indexer_kv_dtype="fp8"),
        engram_config=None,
        offload_config=None,
        cache_config=SimpleNamespace(cache_dtype="fp8"),
    )
    for name, value in overrides.items():
        setattr(config, name, value)
    return config, model


PRODUCTION_MODEL = {
    "hf_config": '{"architectures": ["DeepseekV41ForCausalLM"]}',
    "dtype": "torch.bfloat16",
    "quantization": "deepseek_v4_fp8",
    "max_model_len": 1048576,
    "model": "/model",
    "max_logprobs": 20,
    "generation_config": "vllm",
    # A KV consumer (Mooncake kv_both) accepts pre-computed embeddings.
    "mm_enable_mm_embeds": True,
}


def test_identity_leaves_serving_settings_out():
    """The production prefill (NIXL + Mooncake) and its test copy (NIXL only)
    load the same weights; the KV connector only flips frontend input options."""
    production = config_identity(*_serving(PRODUCTION_MODEL), "target", "")
    test_model = {**PRODUCTION_MODEL, "mm_enable_mm_embeds": False, "model": "/m"}
    serving = _serving(
        test_model,
        parallel_config=ParallelConfig(
            tensor_parallel_size=8, enable_dbo=True, dbo_prefill_token_threshold=4096
        ),
        attention_config=AttentionConfig(
            indexer_kv_dtype="fp8", flash_attn_max_num_splits_for_cuda_graph=8
        ),
    )
    assert config_identity(*serving, "target", "") == production


@pytest.mark.parametrize(
    "model_factors,overrides",
    [
        ({**PRODUCTION_MODEL, "quantization": "fp8"}, {}),
        ({**PRODUCTION_MODEL, "dtype": "torch.float16"}, {}),
        ({**PRODUCTION_MODEL, "max_model_len": 262144}, {}),
        (PRODUCTION_MODEL, {"parallel_config": ParallelConfig(tensor_parallel_size=4)}),
        (PRODUCTION_MODEL, {"kernel_config": KernelConfig(moe_backend="triton")}),
        (
            PRODUCTION_MODEL,
            {
                "scheduler_config": SimpleNamespace(
                    max_num_batched_tokens=8192, max_num_seqs=16
                )
            },
        ),
        (PRODUCTION_MODEL, {"cache_config": SimpleNamespace(cache_dtype="auto")}),
    ],
)
def test_identity_follows_weight_settings(model_factors, overrides):
    production = config_identity(*_serving(PRODUCTION_MODEL), "target", "")
    changed = config_identity(*_serving(model_factors, **overrides), "target", "")
    assert changed != production


def test_code_identity_covers_weight_code_only(tmp_path):
    package = tmp_path / "vllm"
    (package / "model_executor").mkdir(parents=True)
    (package / "entrypoints").mkdir()
    layer = package / "model_executor" / "layer.py"
    layer.write_text(
        "import os\n"
        "from vllm import envs\n"
        "PAD = envs.VLLM_PAD\n"
        'FLAG = os.environ.get("FOO_FLAG")\n'
    )
    server = package / "entrypoints" / "server.py"
    server.write_text("import vllm.envs as envs\nPORT = envs.VLLM_SERVER_PORT\n")
    (package / "_C.abi3.so").write_bytes(b"\0" * 8)

    def identity():
        code_identity.cache_clear()
        return code_identity(package)

    digest, names = identity()
    assert names == {"VLLM_PAD", "FOO_FLAG"}
    server.write_text("PORT = 8000\n")
    assert identity()[0] == digest
    layer.write_text(layer.read_text() + "SCALE = 2\n")
    assert identity()[0] != digest
    digest = identity()[0]
    (package / "_C.abi3.so").write_bytes(b"\0" * 9)
    assert identity()[0] != digest


def test_env_identity_keeps_weight_switches(monkeypatch):
    monkeypatch.delenv("VLLM_WEIGHT_SNAPSHOT_EXTRA_ENV_KEYS", raising=False)
    monkeypatch.setenv("VLLM_DSV41_MXFP8_KV", "1")
    monkeypatch.setenv("VLLM_K3_SHARDED_MARKOV", "0")
    monkeypatch.setenv("VLLM_WEIGHT_SNAPSHOT_DIR", "/snapshots")
    monkeypatch.setenv("VLLM_TEST_RAW_SWITCH", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", "/root/.cache/triton")
    monkeypatch.setenv("FOO_FLAG", "x")
    names = frozenset(
        {
            "VLLM_DSV41_MXFP8_KV",
            "VLLM_K3_SHARDED_MARKOV",
            "VLLM_WEIGHT_SNAPSHOT_DIR",
            "VLLM_TEST_RAW_SWITCH",
            "TRITON_CACHE_DIR",
            "FOO_FLAG",
        }
    )
    # Strict allowlist keeps only documented weight-shaping switches by default.
    assert env_identity(names) == {
        "VLLM_DSV41_MXFP8_KV": True,
        "VLLM_K3_SHARDED_MARKOV": "0",
    }

    # Explicit opt-in via VLLM_WEIGHT_SNAPSHOT_EXTRA_ENV_KEYS hashes extra keys.
    monkeypatch.setenv(
        "VLLM_WEIGHT_SNAPSHOT_EXTRA_ENV_KEYS", "VLLM_TEST_RAW_SWITCH, FOO_FLAG"
    )
    assert env_identity(names) == {
        "FOO_FLAG": "x",
        "VLLM_DSV41_MXFP8_KV": True,
        "VLLM_K3_SHARDED_MARKOV": "0",
        "VLLM_TEST_RAW_SWITCH": "1",
    }


def test_env_identity_excludes_orthogonal_transport_and_probe_envs(monkeypatch):
    """Toggling orthogonal runtime transport/NIC/platform-probe env vars
    (e.g. UCX_NET_DEVICES, VLLM_CONFIDENTIAL_COMPUTE) must preserve the exact
    weight snapshot key, while weight-shaping switches still invalidate it."""
    monkeypatch.delenv("VLLM_WEIGHT_SNAPSHOT_EXTRA_ENV_KEYS", raising=False)
    orthogonal = {
        "UCX_NET_DEVICES": ("mlx5_0:1", "all"),
        "UCX_MEMTYPE_CACHE": ("n", "y"),
        "NCCL_IB_HCA": ("mlx5_0", "mlx5_0,mlx5_1"),
        "NCCL_NO_CACHE": ("1", "0"),
        "VLLM_USE_NCCL_SYMM_MEM": ("0", "1"),
        "VLLM_CONFIDENTIAL_COMPUTE": ("0", "1"),
        "VLLM_NIXL_SIDE_CHANNEL_HOST": ("10.0.0.1", "10.0.0.2"),
        "GLOO_SOCKET_IFNAME": ("eth0", "ib0"),
        "VLLM_LOOPBACK_IP": ("127.0.0.1", "127.0.0.2"),
        "VLLM_NCCL_SO_PATH": ("/lib/a.so", "/lib/b.so"),
        "CUDA_HOME": ("/usr/local/cuda-12", "/usr/local/cuda-13"),
        "RUNAI_STREAMER_S3_ENDPOINT": ("http://s3-a", "http://s3-b"),
        "VLLM_LOG_MODEL_INSPECTION": ("0", "1"),
    }
    weight_switches = (
        "VLLM_DSV41_MXFP8_KV",
        "VLLM_HUMMING_MOE_PAD_N",
        "VLLM_HUMMING_FUSED_W13_SILU_MXFP8",
        "VLLM_BATCH_INVARIANT",
    )
    names = frozenset({*orthogonal, *weight_switches})

    for var in orthogonal:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("VLLM_DSV41_MXFP8_KV", "1")
    monkeypatch.setenv("VLLM_HUMMING_MOE_PAD_N", "64")
    monkeypatch.setenv("VLLM_HUMMING_FUSED_W13_SILU_MXFP8", "0")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")

    baseline_env = env_identity(names)
    baseline_key = identity_key({"env": baseline_env})
    assert orthogonal.keys().isdisjoint(baseline_env)
    for var in weight_switches:
        assert var in baseline_env

    for idx in (0, 1):
        for var, pair in orthogonal.items():
            monkeypatch.setenv(var, pair[idx])
        toggled_env = env_identity(names)
        assert toggled_env == baseline_env
        assert identity_key({"env": toggled_env}) == baseline_key

    # Weight-shaping switches still change the snapshot key.
    monkeypatch.setenv("VLLM_HUMMING_MOE_PAD_N", "128")
    assert identity_key({"env": env_identity(names)}) != baseline_key


def test_snapshot_roundtrip_writes_each_tensor_content_once(tmp_path):
    weight = torch.arange(1000, dtype=torch.float32)
    state = _state(a=weight, b=torch.ones(7, dtype=torch.bfloat16), c=weight.clone())
    path, saved = _save(tmp_path, "one", state)
    assert saved == (4000 + 14 + 4000, 4014)
    assert len(list((tmp_path / "blobs").iterdir())) == 2

    manifest = read_manifest(path)
    restored = [torch.zeros_like(t) for t in state.tensors.values()]
    load_blobs(tmp_path, manifest, restored)
    for got, want in zip(restored, state.tensors.values()):
        assert torch.equal(got, want)

    # A rebuild that changes one tensor writes that tensor alone and shares
    # the other blobs, inode and all.
    changed = _state(a=weight, b=torch.full((7,), 2, dtype=torch.bfloat16), c=weight)
    other, saved = _save(tmp_path, "two", changed)
    assert saved.written == 14
    first, second = read_manifest(path), read_manifest(other)
    assert first.tensors[0].digest == second.tensors[0].digest
    inode = blob_path(tmp_path, first.tensors[0].digest).stat().st_ino
    assert blob_path(tmp_path, second.tensors[2].digest).stat().st_ino == inode


def test_snapshot_rejects_a_truncated_blob(tmp_path):
    path, _ = _save(tmp_path, "one", _state(a=torch.ones(19, dtype=torch.uint8)))
    blob = blob_path(tmp_path, read_manifest(path).tensors[0].digest)
    with blob.open("r+b") as file:
        file.truncate(18)
    with pytest.raises(ValueError, match="Missing or truncated"):
        read_manifest(path)


def test_full_disk_leaves_no_snapshot_and_keeps_serving(tmp_path, monkeypatch):
    _, saved = _save(tmp_path, "old", _state(a=torch.ones(64, dtype=torch.uint8)))
    before = {p: p.stat().st_ino for p in (tmp_path / "blobs").iterdir()}
    real = weight_snapshot_save.NamedTemporaryFile

    class FullDisk:
        def __init__(self, **kwargs):
            self.file = real(**kwargs)
            self.name = self.file.name
            self.written = 0

        def write(self, data):
            self.written += len(data)
            if self.written > 4096:
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
            return self.file.write(data)

        def __getattr__(self, name):
            return getattr(self.file, name)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return self.file.__exit__(*exc)

    monkeypatch.setattr(weight_snapshot_save, "NamedTemporaryFile", FullDisk)
    state = _state(
        a=torch.ones(64, dtype=torch.uint8),
        b=torch.arange(1024, dtype=torch.int32),
        c=torch.zeros(8192, dtype=torch.uint8),
    )
    path, saved = _save(tmp_path, "new", state)
    assert saved is None
    assert not path.exists()
    assert {p: p.stat().st_ino for p in (tmp_path / "blobs").iterdir()} == before
    assert _files(tmp_path) == ["blobs/" + p.name for p in before] + [
        "target/old-rank0.json"
    ]


def test_ranks_publish_together(tmp_path):
    state = _state(a=torch.arange(16, dtype=torch.int64))
    # Every rank locks and plans, another rank fails to write: nothing is published.
    ranks = OneRank(peer_ok=(True, True, False, True, False))
    path, saved = _save(tmp_path, "one", state, ranks)
    assert saved is None and not path.exists()
    assert not ranks.peer_ok
    assert _files(tmp_path) == []


def test_save_snapshot_concurrent_callers_single_writer(tmp_path, monkeypatch):
    weight = torch.arange(128, dtype=torch.float32)
    state = _state(a=weight, b=torch.ones(16, dtype=torch.bfloat16))
    path = tmp_path / "target" / "shared-rank0.json"

    writer_in_blob = threading.Event()
    release_writer = threading.Event()
    real_write_blob = weight_snapshot_save._write_blob
    real_digests = weight_snapshot_save._digests
    write_calls = 0
    digest_calls = 0

    def tracked_digests(tensors):
        nonlocal digest_calls
        digest_calls += 1
        return real_digests(tensors)

    def blocking_write_blob(root, digest, tensor, staging, created):
        nonlocal write_calls
        write_calls += 1
        if write_calls == 1:
            writer_in_blob.set()
            assert release_writer.wait(timeout=5.0)
        return real_write_blob(root, digest, tensor, staging, created)

    monkeypatch.setattr(weight_snapshot_save, "_digests", tracked_digests)
    monkeypatch.setattr(weight_snapshot_save, "_write_blob", blocking_write_blob)

    results: list[weight_snapshot_save.SavedSnapshot | None] = [None, None]
    errors: list[BaseException] = []

    def run_caller(idx: int) -> None:
        try:
            results[idx] = save_snapshot(path, state, {}, {"name": "shared"}, OneRank())
        except BaseException as exc:
            errors.append(exc)

    t0 = threading.Thread(target=run_caller, args=(0,))
    t0.start()
    assert writer_in_blob.wait(timeout=5.0)

    # Second caller arrives while the first holds the per-rank lock: skips immediately.
    t1 = threading.Thread(target=run_caller, args=(1,))
    t1.start()
    t1.join(timeout=5.0)
    assert not t1.is_alive()
    assert results[1] is None

    release_writer.set()
    t0.join(timeout=5.0)
    assert not t0.is_alive()
    assert not errors

    assert results[0] is not None
    assert results[0].written == sum(t.nbytes for t in state.tensors.values())
    assert digest_calls == 1
    assert write_calls == len(state.tensors)

    manifest = read_manifest(path)
    restored = [torch.zeros_like(t) for t in state.tensors.values()]
    load_blobs(tmp_path, manifest, restored)
    for got, want in zip(restored, state.tensors.values()):
        assert torch.equal(got, want)
    assert not any(p.name.startswith(".save-") for p in (tmp_path / "target").iterdir())


def test_save_snapshot_concurrent_multi_rank_replicas_no_split_brain(tmp_path):
    """Two concurrent 2-rank replicas targeting the same snapshot directory
    elect exactly one writer via rank 0 without splitting per-rank locks."""

    class LocalGroup:
        def __init__(self, size: int) -> None:
            self._barrier = threading.Barrier(size)
            self._lock = threading.Lock()
            self._votes: list[bool] = []
            self._items: list[Any] = []

        def all(self, ok: bool) -> bool:
            with self._lock:
                self._votes.append(ok)
            self._barrier.wait()
            result = all(self._votes)
            self._barrier.wait()
            with self._lock:
                self._votes.clear()
            self._barrier.wait()
            return result

        def gather(self, item: Any) -> list[Any]:
            with self._lock:
                self._items.append(item)
            self._barrier.wait()
            result = list(self._items)
            self._barrier.wait()
            with self._lock:
                self._items.clear()
            self._barrier.wait()
            return result

    start_barrier = threading.Barrier(4)
    groups = [LocalGroup(2), LocalGroup(2)]
    states = [
        _state(w=torch.arange(64, dtype=torch.int32)),
        _state(w=torch.arange(64, 128, dtype=torch.int32)),
    ]
    paths = [
        tmp_path / "target" / "replica-rank0.json",
        tmp_path / "target" / "replica-rank1.json",
    ]
    results: list[list[weight_snapshot_save.SavedSnapshot | None]] = [
        [None, None],
        [None, None],
    ]
    errors: list[BaseException] = []

    def worker(replica: int, rank: int) -> None:
        try:
            start_barrier.wait()
            results[replica][rank] = save_snapshot(
                paths[rank],
                states[rank],
                {},
                {"name": "replica"},
                groups[replica],
            )
        except BaseException as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=worker, args=(rep, rank))
        for rep in range(2)
        for rank in range(2)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive()
    assert not errors

    saved_replicas = [all(r is not None for r in rep_res) for rep_res in results]
    skipped_replicas = [all(r is None for r in rep_res) for rep_res in results]
    assert sum(saved_replicas) == 1
    assert sum(skipped_replicas) == 1
    for path in paths:
        assert read_manifest(path).name == path.stem


def test_save_snapshot_skips_when_manifest_already_exists(tmp_path, monkeypatch):
    state = _state(a=torch.arange(32, dtype=torch.float32))
    path, first = _save(tmp_path, "existing", state)
    assert first is not None

    monkeypatch.setattr(
        weight_snapshot_save,
        "_digests",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("_digests must not run when manifest is already usable")
        ),
    )
    monkeypatch.setattr(
        weight_snapshot_save,
        "_write_blob",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("_write_blob must not run when manifest is already usable")
        ),
    )

    second = save_snapshot(path, state, {}, {"name": "existing"}, OneRank())
    assert second is None
    assert read_manifest(path).name == "existing-rank0"

    # Partial recovery: if another rank lacks a usable manifest, this rank still
    # participates rather than skipping.
    monkeypatch.undo()
    repaired = save_snapshot(
        path,
        state,
        {},
        {"name": "existing"},
        OneRank(peer_ok=(True, True, False, True, True)),
    )
    assert repaired is not None
    assert repaired.written == 0


def test_space_check_skips_without_writing(tmp_path, monkeypatch, caplog_vllm):
    usage = shutil._ntuple_diskusage(total=1000, used=850, free=150)
    monkeypatch.setattr(weight_snapshot_save.shutil, "disk_usage", lambda _: usage)
    # 64 bytes would leave 86, below the 100-byte reserve.
    path, saved = _save(tmp_path, "one", _state(a=torch.ones(64, dtype=torch.uint8)))
    assert saved is None and not path.exists()
    assert _files(tmp_path) == []
    assert "the ranks need 0.0 GiB" in caplog_vllm.text


def test_space_check_counts_the_ranks_on_this_file_system(tmp_path, monkeypatch):
    usage = shutil._ntuple_diskusage(total=1000, used=500, free=500)
    monkeypatch.setattr(weight_snapshot_save.shutil, "disk_usage", lambda _: usage)
    state = _state(a=torch.ones(64, dtype=torch.uint8))
    # Ranks on another host write to their own disk.
    _, saved = _save(tmp_path, "one", state, OneRank(peer_needs=[(False, 10**6)]))
    assert saved is not None
    # Ranks on this host share it: 64 + 400 leaves 36 of 500, below 100.
    _, saved = _save(
        tmp_path,
        "two",
        _state(a=torch.zeros(64, dtype=torch.uint8)),
        OneRank(peer_needs=[(True, 400)]),
    )
    assert saved is None


def test_explain_miss_names_the_changed_setting(tmp_path, caplog_vllm):
    directory = tmp_path / "target"
    directory.mkdir()
    saved = {"code": "a", "env": {"VLLM_X": True}, "config": {"limits": {"m": 1}}}
    (directory / "old-rank0.json").write_bytes(msgspec.json.encode({"identity": saved}))
    explain_miss(directory, "new-rank0", {**saved, "env": {"VLLM_X": False}})
    assert "old-rank0, differs in env.VLLM_X" in caplog_vllm.text


def test_explain_miss_normalizes_orthogonal_envs_when_ignoring_code_hash(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.setenv("VLLM_WEIGHT_SNAPSHOT_IGNORE_CODE_HASH", "1")
    monkeypatch.delenv("VLLM_WEIGHT_SNAPSHOT_EXTRA_ENV_KEYS", raising=False)
    directory = tmp_path / "target"
    directory.mkdir()
    saved = {
        "code": "ignored",
        "env": {
            "VERBOSE": False,
            "VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN": 0,
            "VLLM_SM120_DCP_V_FIRST_AGRS": True,
        },
        "config": {"limits": None},
    }
    current = {
        "code": "ignored",
        "env": {
            "VLLM_RELOAD_MODE": "auto",
            "VLLM_ZENTORCH_WEIGHT_PREPACK": True,
            "VLLM_SM120_DCP_V_FIRST_AGRS": False,
        },
        "config": {"limits": None},
    }
    (directory / "legacy-rank0.json").write_bytes(
        msgspec.json.encode({"identity": saved})
    )
    with caplog.at_level(
        "INFO", logger="vllm.model_executor.model_loader.weight_snapshot"
    ):
        explain_miss(directory, "new-rank0", current)
    assert "legacy-rank0, differs in env.VLLM_SM120_DCP_V_FIRST_AGRS" in caplog.text
    assert "env.VERBOSE" not in caplog.text
    assert "VLLM_RELOAD_MODE" not in caplog.text


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA memory")
def test_snapshot_keeps_each_byte_once():
    """A packed table and the views a module exposes over it (and the device
    alias of pinned host memory) are one span: only the containing tensor is
    saved and restored."""
    table = nn.Module()
    table._packed = torch.zeros(96, dtype=torch.uint8, device="cuda")
    table.weight = nn.Parameter(table._packed[:64].view(8, 8), requires_grad=False)
    table.scale = nn.Parameter(table._packed[64:].view(8, 4), requires_grad=False)
    table.other = torch.zeros(16, device="cuda")
    table.host = torch.zeros(32, dtype=torch.uint8, pin_memory=True)
    table.host_on_device = get_accelerator_view_from_cpu_tensor(table.host)
    model = nn.Module()
    model.table = table

    assert sorted(collect_state(model).tensors) == [
        "table/_packed",
        "table/host",
        "table/other",
    ]


def test_checkpoint_identity_survives_copies_that_keep_mtimes(tmp_path):
    src, dst, tar = tmp_path / "src", tmp_path / "dst", tmp_path / "tar"
    src.mkdir()
    (src / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    (src / "config.json").write_text("{}")
    for path in src.iterdir():
        os.utime(path, ns=(0, 1_792_241_011_908_221_187))
    shutil.copytree(src, dst)  # copy2 keeps mtimes; the copies get new ctimes
    shutil.copytree(src, tar)
    for path in tar.iterdir():  # tar and scp -p keep whole seconds
        os.utime(path, (0, 1_792_241_011))

    assert checkpoint_identity(str(dst)) == checkpoint_identity(str(src))
    assert checkpoint_identity(str(tar)) == checkpoint_identity(str(src))

    # A rewrite is caught by its size or by its modification time in seconds.
    (tar / "config.json").write_text("{ }")
    os.utime(tar / "config.json", (0, 1_792_241_011))
    assert checkpoint_identity(str(tar)) != checkpoint_identity(str(src))
    os.utime(dst / "config.json", (0, 1_792_241_012))
    assert checkpoint_identity(str(dst)) != checkpoint_identity(str(src))


def test_walk_traverses_slots_inherited_slots_unset_and_cycles():
    @dataclass(slots=True)
    class SlottedBmmWeight:
        values: torch.Tensor
        scales: torch.Tensor
        prepared: object

    class BaseSlot:
        __slots__ = ("base_t", "unset_t", "__secret")

        def __init__(self, base_t: torch.Tensor, secret: torch.Tensor) -> None:
            self.base_t = base_t
            self.__secret = secret

        def __getattr__(self, name: str):
            raise AssertionError(f"__getattr__ must not run for unset slot {name!r}")

    class ChildSlot(BaseSlot):
        __slots__ = ("child_t", "peer")

        def __init__(
            self, base_t: torch.Tensor, secret: torch.Tensor, child_t: torch.Tensor
        ) -> None:
            super().__init__(base_t, secret)
            self.child_t = child_t
            self.peer = None

    class SingleStringSlot:
        __slots__ = "only"

        def __init__(self, only: torch.Tensor) -> None:
            self.only = only

    class MixedDictAndSlots(BaseSlot):
        def __init__(
            self, base_t: torch.Tensor, secret: torch.Tensor, dict_t: torch.Tensor
        ) -> None:
            super().__init__(base_t, secret)
            self.dict_t = dict_t

    t_vals = torch.zeros(4)
    t_scales = torch.zeros(2)
    bmm = SlottedBmmWeight(t_vals, t_scales, prepared="opaque")
    assert not hasattr(bmm, "__dict__")
    assert dict(_walk(bmm, "attn/W_UK_T_mxfp8", 6, set())) == {
        "attn/W_UK_T_mxfp8.values": t_vals,
        "attn/W_UK_T_mxfp8.scales": t_scales,
    }

    t_base = torch.zeros(3)
    t_secret = torch.zeros(5)
    t_child = torch.zeros(7)
    node_a = ChildSlot(t_base, t_secret, t_child)
    node_b = ChildSlot(t_base, t_secret, t_child)
    node_a.peer = node_b
    node_b.peer = node_a
    walked_cycle = dict(_walk(node_a, "m/node", 6, set()))
    assert walked_cycle["m/node.child_t"] is t_child
    assert walked_cycle["m/node.base_t"] is t_base
    assert walked_cycle["m/node._BaseSlot__secret"] is t_secret
    assert walked_cycle["m/node.peer.child_t"] is t_child

    t_only = torch.zeros(6)
    assert dict(_walk(SingleStringSlot(t_only), "m/s", 6, set())) == {
        "m/s.only": t_only
    }

    t_dict = torch.zeros(8)
    mixed = MixedDictAndSlots(t_base, t_secret, t_dict)
    assert dict(_walk(mixed, "m/mixed", 6, set())) == {
        "m/mixed.dict_t": t_dict,
        "m/mixed.base_t": t_base,
        "m/mixed._BaseSlot__secret": t_secret,
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA memory")
def test_snapshot_collects_slotted_dataclass_and_inherited_slots():
    @dataclass(slots=True)
    class SlottedBmmWeight:
        values: torch.Tensor
        scales: torch.Tensor
        prepared: object

    class BaseSlot:
        __slots__ = ("base_t", "unset_t")

        def __init__(self, base_t: torch.Tensor) -> None:
            self.base_t = base_t

    class ChildSlot(BaseSlot):
        __slots__ = ("child_t",)

        def __init__(self, base_t: torch.Tensor, child_t: torch.Tensor) -> None:
            super().__init__(base_t)
            self.child_t = child_t

    attn = nn.Module()
    attn.W_UK_T_mxfp8 = SlottedBmmWeight(
        torch.zeros(16, dtype=torch.uint8, device="cuda"),
        torch.zeros(8, dtype=torch.uint8, device="cuda"),
        prepared=object(),
    )
    attn.extra = ChildSlot(
        torch.zeros(4, device="cuda"),
        torch.zeros(4, device="cuda"),
    )
    model = nn.Module()
    model.attn = attn

    assert sorted(collect_state(model).tensors) == [
        "attn/W_UK_T_mxfp8.scales",
        "attn/W_UK_T_mxfp8.values",
        "attn/extra.base_t",
        "attn/extra.child_t",
    ]


def test_restore_context_and_dspark_role():
    from vllm.model_executor.model_loader import weight_snapshot as ws

    assert "dspark" in ws._SNAPSHOT_DRAFT_ROLES
    assert not ws.is_restoring_weight_snapshot()
    with ws.weight_snapshot_restore_context():
        assert ws.is_restoring_weight_snapshot()
        with ws.weight_snapshot_restore_context():
            assert ws.is_restoring_weight_snapshot()
        assert ws.is_restoring_weight_snapshot()
    assert not ws.is_restoring_weight_snapshot()


def test_dummy_loader_skip_fill_weights_zeros_online_quant_only(monkeypatch):
    from vllm.config.load import LoadConfig
    from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader
    from vllm.model_executor.model_loader.reload.types import LayerReloadingInfo

    class FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.full((4, 4), 7.0))
            self.quant_sub = nn.Module()
            self.quant_sub.weight = nn.Parameter(torch.full((4, 4), float("nan")))

    model = FakeModel()
    filled: list[torch.Tensor] = []
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.dummy_loader.initialize_single_dummy_weight",
        lambda param, **kw: filled.append(param),
    )

    class FakeInfo(LayerReloadingInfo):
        def __init__(self, can: bool):
            self._can = can

        def can_load(self) -> bool:
            return self._can

        def reset(self) -> None:
            self._can = False

    monkeypatch.setattr(
        "vllm.model_executor.model_loader.dummy_loader.get_layerwise_info",
        lambda layer: FakeInfo(layer is model.quant_sub),
    )
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.dummy_loader.materialize_layer",
        lambda layer, info: None,
    )

    loader = DummyModelLoader(LoadConfig(), fill_weights=False)
    loader.load_weights(model, model_config=SimpleNamespace())

    assert filled == []
    assert torch.equal(model.weight, torch.full((4, 4), 7.0))
    assert torch.equal(model.quant_sub.weight, torch.zeros((4, 4)))

    # Structural dummy fill sets explicit dummy_weight_value and non-CPU E8M0 scales.
    from vllm.model_executor.model_loader.weight_utils import _DUMMY_E8M0_SCALE_BYTE

    val_param = nn.Parameter(torch.zeros((2, 2)))
    val_param.dummy_weight_value = 3.5  # type: ignore[attr-defined]
    DummyModelLoader._fill_structural_dummy_tensor(val_param, name="val")
    assert torch.equal(val_param, torch.full((2, 2), 3.5))

    cpu_scale = torch.full((4, 4), 9, dtype=torch.uint8)
    DummyModelLoader._fill_structural_dummy_tensor(cpu_scale, name="weight_scale_inv")
    assert torch.equal(cpu_scale, torch.full((4, 4), 9, dtype=torch.uint8))

    class _FakeCudaScale(torch.Tensor):
        @property
        def device(self):
            return torch.device("cuda", 0)

    gpu_scale = torch.full((4, 4), 255, dtype=torch.uint8).as_subclass(_FakeCudaScale)
    DummyModelLoader._fill_structural_dummy_tensor(gpu_scale, name="weight_scale")
    assert torch.equal(
        gpu_scale.as_subclass(torch.Tensor),
        torch.full((4, 4), _DUMMY_E8M0_SCALE_BYTE, dtype=torch.uint8),
    )


def test_evict_checkpoint_uses_safetensors_index_without_safe_open(
    tmp_path, monkeypatch
):
    import json

    from vllm.model_executor.model_loader import weight_utils

    shard_a = tmp_path / "model-00001-of-00002.safetensors"
    shard_b = tmp_path / "model-00002-of-00002.safetensors"
    shard_a.write_bytes(b"a" * 16)
    shard_b.write_bytes(b"b" * 32)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.layers.0.weight": shard_a.name,
                    "engram.table.weight": shard_b.name,
                }
            }
        )
    )

    evicted_inodes: list[int] = []

    def fake_fadvise(fd, offset, length, advice):
        evicted_inodes.append(os.fstat(fd).st_ino)

    monkeypatch.setattr(os, "posix_fadvise", fake_fadvise)
    monkeypatch.setattr(
        weight_utils,
        "_holds_weight",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("_holds_weight should not open indexed shards")
        ),
    )

    weight_utils._evict_checkpoint(
        str(tmp_path),
        None,
        None,
        keep_weights=lambda name: name == "engram.table.weight",
    )
    assert evicted_inodes == [shard_a.stat().st_ino]


def test_load_blobs_concurrent_cpu_and_non_contiguous(tmp_path, monkeypatch):
    import hashlib

    from vllm.model_executor.model_loader import weight_snapshot_store as store

    # Force multi-chunk concurrent CPU reads.
    monkeypatch.setattr(store, "_CPU_READ_CHUNK", 1024)
    (tmp_path / "blobs").mkdir(parents=True, exist_ok=True)

    t_contig = torch.arange(2048, dtype=torch.float32).reshape(32, 64)
    t_strided = torch.arange(512, dtype=torch.int64).reshape(16, 32).t()
    assert not t_strided.is_contiguous()

    entries = []
    for key, src in (("contig", t_contig), ("strided", t_strided)):
        raw = bytes(store.byte_view(src).numpy())
        digest = hashlib.sha256(raw).hexdigest()
        store.blob_path(tmp_path, digest).write_bytes(raw)
        entries.append(
            store.SnapshotTensor(
                key=key,
                device="cpu",
                shape=list(src.shape),
                stride=list(src.stride()),
                dtype=str(src.dtype),
                nbytes=len(raw),
                digest=digest,
            )
        )
    manifest = store.SnapshotManifest(
        schema=store.SCHEMA,
        name="test",
        tensors=entries,
        scales={},
        model_attrs={},
        identity={},
    )

    dst_contig = torch.empty_like(t_contig)
    dst_strided = torch.empty_like(t_strided)
    store.load_blobs(tmp_path, manifest, [dst_contig, dst_strided])
    assert torch.equal(dst_contig, t_contig)
    assert torch.equal(dst_strided, t_strided)


def test_collapse_huge_pages_chunked_bisection_and_einval_short_circuit(monkeypatch):
    import ctypes
    import errno

    from vllm.utils import host_memory

    huge_page = 2 << 20
    calls: list[tuple[int, int]] = []

    class FakeLibc:
        def __init__(self, fail_offset: int | None = None, err: int = errno.ENOMEM):
            class _Madvise:
                def __call__(self, addr, length, advice):
                    calls.append((addr, length))
                    if fail_offset is not None and addr <= fail_offset < addr + length:
                        ctypes.set_errno(err)
                        return -1
                    return 0

            self.madvise = _Madvise()

    monkeypatch.setattr(host_memory, "huge_page_bytes", lambda: huge_page)

    base = huge_page * 16
    total = huge_page * 10  # 20 MiB

    # Happy path: entire region in one madvise call.
    calls.clear()
    monkeypatch.setattr(host_memory.ctypes, "CDLL", lambda *a, **kw: FakeLibc())
    collapsed, total_bytes = host_memory.collapse_huge_pages(base, total)
    assert (collapsed, total_bytes) == (total, total)
    assert len(calls) == 1

    # Single bad huge page: bisects down without scanning every page individually.
    calls.clear()
    bad_addr = base + huge_page * 3
    monkeypatch.setattr(
        host_memory.ctypes,
        "CDLL",
        lambda *a, **kw: FakeLibc(bad_addr, errno.ENOMEM),
    )
    collapsed, total_bytes = host_memory.collapse_huge_pages(base, total)
    assert (collapsed, total_bytes) == (huge_page * 9, total)
    assert len(calls) < 10

    # EINVAL (unsupported kernel): exits immediately after first call.
    calls.clear()
    monkeypatch.setattr(
        host_memory.ctypes,
        "CDLL",
        lambda *a, **kw: FakeLibc(base, errno.EINVAL),
    )
    collapsed, total_bytes = host_memory.collapse_huge_pages(base, total)
    assert (collapsed, total_bytes) == (0, total)
    assert len(calls) == 1


def test_weight_snapshot_multi_accelerator_support_and_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.model_executor.model_loader import (
        weight_snapshot as ws,
    )
    from vllm.model_executor.model_loader import (
        weight_snapshot_key as wsk,
    )

    def _fake_platform(
        *,
        device_type: str,
        device_name: str,
        rocm: bool = False,
        cuda: bool = False,
        cpu: bool = False,
        tpu: bool = False,
        pin: bool = True,
        cap: tuple[int, int] | None = (9, 5),
        hw_name: str = "AMD Instinct MI350X",
    ) -> SimpleNamespace:
        return SimpleNamespace(
            device_type=device_type,
            device_name=device_name,
            is_rocm=lambda: rocm,
            is_cuda=lambda: cuda,
            is_cpu=lambda: cpu,
            is_tpu=lambda: tpu,
            is_pin_memory_available=lambda: pin,
            get_device_capability=lambda: cap,
            get_device_name=lambda: hw_name,
        )

    # ROCm MI350X supported and carries hip runtime + gfx950 arch
    rocm_plat = _fake_platform(
        device_type="cuda", device_name="rocm", rocm=True, cap=(9, 5)
    )
    monkeypatch.setattr(ws, "current_platform", rocm_plat)
    monkeypatch.setattr(wsk, "current_platform", rocm_plat)
    monkeypatch.setattr(torch.version, "hip", "7.16.26385", raising=False)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx=0: SimpleNamespace(gcnArchName="gfx950:sramecc+:xnack-"),
    )
    assert ws._supports_weight_snapshot() is True
    rocm_id = wsk.platform_identity()
    assert rocm_id["backend"] == "rocm"
    assert rocm_id["runtime"] == "7.16.26385"
    assert rocm_id["arch"] == "gfx950:sramecc+:xnack-"
    assert rocm_id["capability"] == [9, 5]

    # Out-of-tree accelerator (e.g. Ascend NPU) supported with distinct identity
    npu_plat = _fake_platform(
        device_type="npu",
        device_name="npu",
        cap=None,
        hw_name="Ascend910B",
    )
    monkeypatch.setattr(ws, "current_platform", npu_plat)
    monkeypatch.setattr(wsk, "current_platform", npu_plat)
    assert ws._supports_weight_snapshot() is True
    npu_id = wsk.platform_identity()
    assert npu_id["backend"] == "npu"
    assert npu_id["device"] == "Ascend910B"
    assert npu_id != rocm_id

    # CPU and TPU rejected cleanly
    cpu_plat = _fake_platform(device_type="cpu", device_name="cpu", cpu=True, pin=False)
    monkeypatch.setattr(ws, "current_platform", cpu_plat)
    assert ws._supports_weight_snapshot() is False

    # Multi-accelerator transport/location env vars stay orthogonal to snapshot key
    for var in (
        "RCCL_MSCCL_ENABLE",
        "HCCL_BUFFSIZE",
        "HIP_DEVICE_ORDER",
        "ZE_AFFINITY_MASK",
    ):
        monkeypatch.setenv(var, "1")
    assert (
        wsk.env_identity(
            frozenset(
                {
                    "RCCL_MSCCL_ENABLE",
                    "HCCL_BUFFSIZE",
                    "HIP_DEVICE_ORDER",
                    "ZE_AFFINITY_MASK",
                }
            )
        )
        == {}
    )


def test_snapshot_identity_ignore_code_hash_skips_walk_and_keeps_weight_envs(
    tmp_path, monkeypatch
):
    import json

    from vllm.model_executor.model_loader import weight_snapshot_key as wsk

    (tmp_path / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    (tmp_path / "config.json").write_text("{}")

    monkeypatch.setenv("VLLM_WEIGHT_SNAPSHOT_IGNORE_CODE_HASH", "1")
    monkeypatch.setattr(
        wsk,
        "code_identity",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("code_identity must be skipped when IGNORE_CODE_HASH=1")
        ),
    )

    cfg, model = _serving(PRODUCTION_MODEL)
    base = wsk.snapshot_identity(cfg, model, str(tmp_path), "target", "", 8)
    assert base["code"] == "ignored"
    assert base["version"] == wsk.VERSION
    assert base["tp_world_size"] == 8
    assert base["checkpoint"]
    assert base["platform"]
    assert base["config"] == json.loads(
        json.dumps(config_identity(cfg, model, "target", ""), sort_keys=True)
    )

    # Snapshot tuning knobs, warmup skip, rust headless tokenizer skip, and
    # distributed split-group transport are orthogonal and must not bust keys.
    for var, val in (
        ("VLLM_WEIGHT_SNAPSHOT_DIR", "/dev/shm/snap-a"),
        ("VLLM_WEIGHT_SNAPSHOT_READ_CHUNK_MB", "64"),
        ("VLLM_WEIGHT_SNAPSHOT_PINNED_SLOTS", "16"),
        ("VLLM_WEIGHT_SNAPSHOT_READ_THREADS", "12"),
        ("VLLM_SKIP_TRITON_SPECIALIZATION_WARMUP", "1"),
        ("VLLM_FAST_TUNE_WARMUP", "1"),
        ("VLLM_RUST_HEADLESS_SKIP_TOKENIZER", "1"),
        ("VLLM_DISTRIBUTED_USE_SPLIT_GROUP", "1"),
    ):
        assert var not in base["env"]
        monkeypatch.setenv(var, val)
    toggled = wsk.snapshot_identity(cfg, model, str(tmp_path), "target", "", 8)
    assert toggled == base
    assert identity_key(toggled) == identity_key(base)
    assert (
        wsk.env_identity(
            frozenset(
                {
                    "VLLM_FAST_TUNE_WARMUP",
                    "VLLM_RUST_HEADLESS_SKIP_TOKENIZER",
                    "VLLM_DISTRIBUTED_USE_SPLIT_GROUP",
                }
            )
        )
        == {}
    )

    # Weight-shaping switches (both compile_factors and fallback raw env) still
    # invalidate the snapshot key.
    for var in (
        "VLLM_HUMMING_W2_EXACT_PAD_K",
        "VLLM_HUMMING_INDEXED_FUSED_W13_SILU_MXFP8",
        "VLLM_HUMMING_FUSED_W13_SILU_MXFP8",
        "VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT",
        "VLLM_KIMI_K3_DSPARK_TP_MXFP8",
        "VLLM_KIMI_K3_MLA_BMM_MXFP8",
        "VLLM_K3_SHARDED_MARKOV",
    ):
        assert var in base["env"]

    monkeypatch.setenv("VLLM_HUMMING_W2_EXACT_PAD_K", "1")
    changed_registered = wsk.snapshot_identity(
        cfg, model, str(tmp_path), "target", "", 8
    )
    assert identity_key(changed_registered) != identity_key(base)

    monkeypatch.delenv("VLLM_HUMMING_W2_EXACT_PAD_K", raising=False)
    monkeypatch.setenv("VLLM_K3_SHARDED_MARKOV", "0")
    changed_fallback = wsk.snapshot_identity(cfg, model, str(tmp_path), "target", "", 8)
    assert identity_key(changed_fallback) != identity_key(base)


def test_weight_snapshot_key_excludes_runtime_schedule_flags(tmp_path, monkeypatch):
    """Changing pure runtime/scheduling/overlap flags (e.g.
    VLLM_KIMI_K3_DEFER_LAST_COMBINE 3->2) must keep the weight-snapshot key
    identical while weight-shaping K3/FlashInfer switches still invalidate it."""
    from vllm.model_executor.model_loader import weight_snapshot_key as wsk

    (tmp_path / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    (tmp_path / "config.json").write_text("{}")

    runtime_toggles = {
        "VLLM_KIMI_K3_DEFER_LAST_COMBINE": ("3", "2"),
        "VLLM_KIMI_K3_ATTN_RES_FUSE_MOE_ADD": ("0", "1"),
        "VLLM_KIMI_K3_B300_WIDE_MOE_MAX": ("0", "128"),
        "VLLM_FLASHINFER_RDMA_MAX_CHUNK_TOKENS": ("1024", "2048"),
        "VLLM_FLASHINFER_RDMA_GIN": ("0", "1"),
        "VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE": ("536870912", "1073741824"),
        "VLLM_MOE_SHARED_EXPERT_OVERLAP_TAIL_COMBINE": ("0", "1"),
        "VLLM_ASYNC_OUTPUT_NONBLOCKING_EVENT": ("0", "1"),
        "VLLM_UNIPROC_ASYNC_OUTPUT_POLL": ("0", "1"),
        "FLASHINFER_SM120_DSA_SAMPLE_TILES": ("32", "64"),
        "FLASHINFER_RDMA_GIN": ("0", "1"),
    }
    weight_switches = (
        "VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT",
        "VLLM_KIMI_K3_DSPARK_TP_MXFP8",
        "VLLM_KIMI_K3_MLA_BMM_MXFP8",
        "VLLM_FLASHINFER_CUTEDSL_MOE_LOCALIZE_FREE_FULL_WEIGHTS",
    )
    names = frozenset({*runtime_toggles, *weight_switches})

    for var, (v0, _) in runtime_toggles.items():
        monkeypatch.setenv(var, v0)
    for var in weight_switches:
        monkeypatch.setenv(var, "0")

    # 1. Explicit code-scanned env_identity(names)
    env_a = wsk.env_identity(names)
    assert runtime_toggles.keys().isdisjoint(env_a)
    for var in weight_switches:
        assert var in env_a

    for var, (_, v1) in runtime_toggles.items():
        monkeypatch.setenv(var, v1)
    env_b = wsk.env_identity(names)
    assert env_b == env_a
    assert identity_key({"env": env_b}) == identity_key({"env": env_a})

    # 2. IGNORE_CODE_HASH=1 full snapshot_identity keeps identical key on 3->2 toggle
    monkeypatch.setenv("VLLM_WEIGHT_SNAPSHOT_IGNORE_CODE_HASH", "1")
    cfg, model = _serving(PRODUCTION_MODEL)
    monkeypatch.setenv("VLLM_KIMI_K3_DEFER_LAST_COMBINE", "3")
    snap_3 = wsk.snapshot_identity(cfg, model, str(tmp_path), "target", "", 8)
    monkeypatch.setenv("VLLM_KIMI_K3_DEFER_LAST_COMBINE", "2")
    snap_2 = wsk.snapshot_identity(cfg, model, str(tmp_path), "target", "", 8)
    assert "VLLM_KIMI_K3_DEFER_LAST_COMBINE" not in snap_3["env"]
    assert snap_2 == snap_3
    assert identity_key(snap_2) == identity_key(snap_3)

    # 3. Pre-existing saved manifest carrying VLLM_KIMI_K3_DEFER_LAST_COMBINE
    # normalizes to match cleanly under orthogonal_env_normalized_identity.
    legacy_saved = {
        **snap_2,
        "env": {**snap_2["env"], "VLLM_KIMI_K3_DEFER_LAST_COMBINE": 3},
    }
    assert wsk.orthogonal_env_normalized_identity(
        legacy_saved
    ) == wsk.orthogonal_env_normalized_identity(snap_2)

    # 4. Weight-shaping switches still invalidate the snapshot key.
    monkeypatch.setenv("VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT", "1")
    snap_sharded = wsk.snapshot_identity(cfg, model, str(tmp_path), "target", "", 8)
    assert identity_key(snap_sharded) != identity_key(snap_2)

    monkeypatch.setenv("VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT", "0")
    monkeypatch.setenv("VLLM_FLASHINFER_CUTEDSL_MOE_LOCALIZE_FREE_FULL_WEIGHTS", "1")
    snap_free = wsk.snapshot_identity(cfg, model, str(tmp_path), "target", "", 8)
    assert identity_key(snap_free) != identity_key(snap_2)


def test_weight_snapshot_strict_allowlist_and_legacy_manifest_matching(
    tmp_path, monkeypatch
):
    """Strict allowlist architecture:
    1. Toggling any runtime/comm/DMA/IPC/overlap/unknown flag preserves the exact
       snapshot key (both with explicit scanned names and IGNORE_CODE_HASH=1).
    2. Legacy pre-allowlist manifests carrying old non-allowlisted runtime env
       keys match cleanly via `orthogonal_env_normalized_identity` and
       `find_compatible_snapshot`.
    3. Toggling any genuine weight-shaping flag invalidates the snapshot key and
       refuses to match mismatched manifests.
    4. `VLLM_WEIGHT_SNAPSHOT_EXTRA_ENV_KEYS` provides an explicit opt-in escape
       hatch for experimental weight-shaping flags.
    """
    from vllm.model_executor.model_loader import (
        weight_snapshot as ws,
    )
    from vllm.model_executor.model_loader import (
        weight_snapshot_key as wsk,
    )

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    (ckpt / "config.json").write_text("{}")

    monkeypatch.delenv("VLLM_WEIGHT_SNAPSHOT_EXTRA_ENV_KEYS", raising=False)
    monkeypatch.setenv("VLLM_WEIGHT_SNAPSHOT_IGNORE_CODE_HASH", "1")

    runtime_toggles = {
        "VLLM_AG_PCIE_DMA_CODEC": ("bf16", "fp8"),
        "VLLM_AG_RS_PCIE_DMA_MIN_KB": ("0", "256"),
        "VLLM_KIMI_K3_DEFER_LAST_COMBINE": ("3", "2"),
        "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE": ("0", "1"),
        "VLLM_FLASHINFER_CUTEDSL_MOE_LOCALIZE_MEMSET_OVERLAP": ("0", "1"),
        "VLLM_PCIE_IPC_EAGER_MAX_ROWS": ("0", "64"),
        "VLLM_HUMMING_FUSED_W13_AUTO_GATE": ("0", "1"),
        "VLLM_SOME_FUTURE_SCHEDULER_FLAG": ("0", "1"),
    }
    weight_shaping_toggles = {
        "VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT": ("0", "1"),
        "VLLM_HUMMING_FUSED_W13_SILU_MXFP8": ("0", "1"),
        "VLLM_HUMMING_INDEXED_FUSED_W13_SILU_MXFP8": ("0", "1"),
        "VLLM_HUMMING_W2_EXACT_PAD_K": ("0", "1"),
        "VLLM_KIMI_K3_DSPARK_TP_MXFP8": ("0", "1"),
        "VLLM_KIMI_K3_MLA_BMM_MXFP8": ("0", "1"),
        "VLLM_SM120_DCP_V_FIRST_AGRS": ("0", "1"),
        "VLLM_SM120_BF16_LMHEAD": ("0", "1"),
        "VLLM_SM120_BF16_LMHEAD_REPLACE_WEIGHT": ("0", "1"),
        "VLLM_FLASHINFER_CUTEDSL_MOE_LOCALIZE_FREE_FULL_WEIGHTS": ("0", "1"),
        "VLLM_FLASHINFER_MOE_EP_NOSYNC_UNIFIED": ("0", "1"),
        "VLLM_DSV41_ENGRAM_SHARD_WKV": ("0", "1"),
        "VLLM_DSPARK_MARKOV_W2_QUANT": ("bf16", "fp8"),
        "VLLM_DSPARK_VOCAB_SHARDED_VERIFY": ("0", "1"),
        "VLLM_REPLICATE_EMBED": ("0", "1"),
    }

    for var, (v0, _) in runtime_toggles.items():
        monkeypatch.setenv(var, v0)
    for var, (v0, _) in weight_shaping_toggles.items():
        monkeypatch.setenv(var, v0)

    cfg, model = _serving(PRODUCTION_MODEL)
    base_id = wsk.snapshot_identity(cfg, model, str(ckpt), "target", "", 8)
    base_key = identity_key(base_id)

    # 1. None of the runtime/comm/DMA/IPC/overlap/unknown flags appear in env.
    assert set(base_id["env"]) == set(wsk.WEIGHT_SHAPING_ENV_ALLOWLIST)
    assert runtime_toggles.keys().isdisjoint(base_id["env"])
    for var in runtime_toggles:
        assert wsk._is_orthogonal_runtime_env(var) is True
    for var in weight_shaping_toggles:
        assert wsk._is_orthogonal_runtime_env(var) is False

    # Toggling all runtime/DMA/IPC/overlap/future flags keeps the key identical.
    for var, (_, v1) in runtime_toggles.items():
        monkeypatch.setenv(var, v1)
    toggled_id = wsk.snapshot_identity(cfg, model, str(ckpt), "target", "", 8)
    assert toggled_id == base_id
    assert identity_key(toggled_id) == base_key

    # Also holds for code-scanned `env_identity(names)`.
    scanned = frozenset({*runtime_toggles, *weight_shaping_toggles})
    env_v1 = wsk.env_identity(scanned)
    assert set(env_v1) == set(weight_shaping_toggles)
    for var, (v0, _) in runtime_toggles.items():
        monkeypatch.setenv(var, v0)
    assert wsk.env_identity(scanned) == env_v1

    # 2. Realistic legacy pre-allowlist manifest built directly from
    # `envs.compile_factors()` (so it carries all legacy runtime keys like
    # VERBOSE / VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN, includes
    # VLLM_SM120_DCP_V_FIRST_AGRS, and naturally omits VLLM_RELOAD_MODE,
    # VLLM_ZENTORCH_WEIGHT_PREPACK, and VLLM_FLASHINFER_MOE_EP_NOSYNC_UNIFIED)
    # matches cleanly via `find_compatible_snapshot`.
    import json

    import vllm.envs as vllm_envs

    legacy_env = {
        **vllm_envs.compile_factors(),
        "VLLM_K3_SHARDED_MARKOV": None,
        "VLLM_AG_PCIE_DMA_CODEC": "bf16",
        "VLLM_AG_RS_PCIE_DMA_MIN_KB": 0,
        "VLLM_FLASHINFER_CUTEDSL_MOE_LOCALIZE_MEMSET_OVERLAP": False,
        "VLLM_KIMI_K3_DEFER_LAST_COMBINE": 3,
        "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE": True,
        "VLLM_PCIE_IPC_EAGER_MAX_ROWS": 32,
        "VLLM_SOME_FUTURE_SCHEDULER_FLAG": "1",
    }
    legacy_env.pop("VLLM_FLASHINFER_MOE_EP_NOSYNC_UNIFIED", None)
    assert "VLLM_RELOAD_MODE" not in legacy_env
    assert "VLLM_ZENTORCH_WEIGHT_PREPACK" not in legacy_env
    assert "VLLM_SM120_DCP_V_FIRST_AGRS" in legacy_env
    legacy_identity = json.loads(
        json.dumps({**base_id, "env": legacy_env}, sort_keys=True)
    )
    assert wsk.orthogonal_env_normalized_identity(
        legacy_identity
    ) == wsk.orthogonal_env_normalized_identity(toggled_id)

    snap_root = tmp_path / "snapshots"
    layout = "deadbeef01234567"
    legacy_key = identity_key(legacy_identity)
    assert legacy_key != base_key
    legacy_path = snap_root / "target" / f"{legacy_key}-{layout}-rank0.json"
    saved = save_snapshot(
        legacy_path,
        _state(w=torch.arange(16, dtype=torch.float32)),
        {},
        legacy_identity,
        OneRank(),
    )
    assert saved is not None

    found = ws.find_compatible_snapshot(
        snap_root / "target", toggled_id, rank=0, layout=layout
    )
    assert found is not None
    assert found[0] == legacy_path

    # Intermediate vllm!87-era manifest that omitted VLLM_SM120_DCP_V_FIRST_AGRS
    # must NOT falsely match (its W_UV_dcp tensor inventory is ambiguous).
    ambiguous_env = dict(base_id["env"])
    ambiguous_env.pop("VLLM_SM120_DCP_V_FIRST_AGRS")
    ambiguous_id = {**base_id, "env": ambiguous_env}
    ambiguous_dir = tmp_path / "ambiguous_snap" / "target"
    ambiguous_path = ambiguous_dir / f"{identity_key(ambiguous_id)}-{layout}-rank0.json"
    assert (
        save_snapshot(
            ambiguous_path,
            _state(w=torch.arange(16, dtype=torch.float32)),
            {},
            ambiguous_id,
            OneRank(),
        )
        is not None
    )
    assert (
        ws.find_compatible_snapshot(ambiguous_dir, toggled_id, rank=0, layout=layout)
        is None
    )

    # Non-default VLLM_RELOAD_MODE / VLLM_ZENTORCH_WEIGHT_PREPACK still bust
    # legacy manifests that omitted them.
    monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")
    reload_direct_id = wsk.snapshot_identity(cfg, model, str(ckpt), "target", "", 8)
    assert (
        ws.find_compatible_snapshot(
            snap_root / "target", reload_direct_id, rank=0, layout=layout
        )
        is None
    )
    monkeypatch.delenv("VLLM_RELOAD_MODE", raising=False)

    monkeypatch.setenv("VLLM_ZENTORCH_WEIGHT_PREPACK", "0")
    no_prepack_id = wsk.snapshot_identity(cfg, model, str(ckpt), "target", "", 8)
    assert (
        ws.find_compatible_snapshot(
            snap_root / "target", no_prepack_id, rank=0, layout=layout
        )
        is None
    )
    monkeypatch.delenv("VLLM_ZENTORCH_WEIGHT_PREPACK", raising=False)

    # 3. Toggling every genuine weight-shaping flag invalidates the key AND
    # refuses to match the legacy manifest.
    for var, (v0, v1) in weight_shaping_toggles.items():
        monkeypatch.setenv(var, v1)
        changed_id = wsk.snapshot_identity(cfg, model, str(ckpt), "target", "", 8)
        assert identity_key(changed_id) != base_key, f"{var} must change key"
        assert (
            ws.find_compatible_snapshot(
                snap_root / "target", changed_id, rank=0, layout=layout
            )
            is None
        ), f"{var} must not match legacy manifest"
        monkeypatch.setenv(var, v0)

    # 4. Escape hatch: `VLLM_WEIGHT_SNAPSHOT_EXTRA_ENV_KEYS` opts in a brand-new
    # experimental flag without code changes.
    monkeypatch.setenv(
        "VLLM_WEIGHT_SNAPSHOT_EXTRA_ENV_KEYS", "VLLM_EXPERIMENTAL_WEIGHT_PACK"
    )
    monkeypatch.setenv("VLLM_EXPERIMENTAL_WEIGHT_PACK", "0")
    extra_0 = wsk.snapshot_identity(cfg, model, str(ckpt), "target", "", 8)
    assert extra_0["env"]["VLLM_EXPERIMENTAL_WEIGHT_PACK"] == "0"
    assert wsk._is_orthogonal_runtime_env("VLLM_EXPERIMENTAL_WEIGHT_PACK") is False
    # Opting into an extra weight key must not silently reuse legacy manifests
    # that did not record it.
    assert (
        ws.find_compatible_snapshot(
            snap_root / "target", extra_0, rank=0, layout=layout
        )
        is None
    )
    monkeypatch.setenv("VLLM_EXPERIMENTAL_WEIGHT_PACK", "1")
    extra_1 = wsk.snapshot_identity(cfg, model, str(ckpt), "target", "", 8)
    assert extra_1["env"]["VLLM_EXPERIMENTAL_WEIGHT_PACK"] == "1"
    assert identity_key(extra_1) != identity_key(extra_0)


def test_weight_snapshot_rdma_expert_pipeline_switch_no_prepare_finalize_collision(
    tmp_path, monkeypatch
):
    """Regression test for c33 run 8aa97ef1:
    Switching `VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE=1` -> `0` with
    `VLLM_FLASHINFER_RDMA_COMBINE_DTYPE=nvfp4` allocates runtime
    `prepare_finalize._combine_global_scale` buffers in 1-Wave mode while
    2-Wave mode leaves `_combine_global_scale=None`.

    Because `FusedMoEPrepareAndFinalize` sets `_exclude_from_weight_snapshot = True`,
    both modes keep the exact same snapshot key AND tensor inventory (reusing the
    67GB/226GB weight snapshot without collision), and legacy manifests that already
    recorded `*.prepare_finalize._combine_global_scale` restore cleanly too.
    """
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        FusedMoEPrepareAndFinalize,
    )
    from vllm.model_executor.model_loader import (
        weight_snapshot as ws,
    )
    from vllm.model_executor.model_loader import (
        weight_snapshot_key as wsk,
    )
    from vllm.model_executor.model_loader import (
        weight_snapshot_state as wss,
    )
    from vllm.model_executor.model_loader import (
        weight_snapshot_store as store,
    )

    class FakeRdmaPrepareAndFinalize(FusedMoEPrepareAndFinalize):
        def __init__(self, with_combine_global_scale: bool) -> None:
            self._combine_global_scale = (
                torch.full((4, 8, 1), 1.0, dtype=torch.float32)
                if with_combine_global_scale
                else None
            )

        @property
        def activation_format(self):
            return None

        def topk_indices_dtype(self):
            return None

        def max_num_tokens_per_rank(self):
            return None

        def num_dispatchers(self):
            return 1

        def output_is_reduced(self):
            return True

    def _build_moe_model(
        *, with_combine_global_scale: bool, weight_val: float
    ) -> nn.Module:
        model = nn.Module()
        routed = nn.Module()
        routed.w13_weight = nn.Parameter(
            torch.full((4, 8), weight_val, dtype=torch.float32),
            requires_grad=False,
        )
        pf = FakeRdmaPrepareAndFinalize(with_combine_global_scale)
        routed.quant_method = SimpleNamespace(
            moe_kernel=SimpleNamespace(impl=SimpleNamespace(prepare_finalize=pf))
        )
        model.routed_experts = routed
        return model

    # Make CPU tensors pass collect_state's pinned/accelerator filter for unit test.
    orig_collect = wss.collect_state

    def _collect_all_tensors(model: nn.Module) -> SnapshotState:
        tensors: dict[str, torch.Tensor] = {}
        seen: set[int] = set()
        for name, module in model.named_modules():
            for attr, value in wss._iter_attrs(module):
                if attr == "_modules" or attr.startswith("__"):
                    continue
                for key, tensor in wss._walk(value, f"{name}/{attr}", 6, seen):
                    if tensor.numel():
                        tensors[key] = tensor
        return SnapshotState(dict(sorted(tensors.items())), {})

    assert orig_collect is not None
    monkeypatch.setattr(ws, "collect_state", _collect_all_tensors)

    # 1. Snapshot identity stays identical across 2-Wave (EP=1, bf16) vs
    # 1-Wave (EP=0, nvfp4).
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    (ckpt / "config.json").write_text("{}")
    monkeypatch.setenv("VLLM_WEIGHT_SNAPSHOT_IGNORE_CODE_HASH", "1")
    monkeypatch.delenv("VLLM_WEIGHT_SNAPSHOT_EXTRA_ENV_KEYS", raising=False)

    cfg, model_cfg = _serving(PRODUCTION_MODEL)
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_COMBINE_DTYPE", "bf16")
    id_2wave = wsk.snapshot_identity(cfg, model_cfg, str(ckpt), "target", "", 8)

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE", "0")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_COMBINE_DTYPE", "nvfp4")
    id_1wave = wsk.snapshot_identity(cfg, model_cfg, str(ckpt), "target", "", 8)
    assert id_1wave == id_2wave
    assert identity_key(id_1wave) == identity_key(id_2wave)

    # 2. Save 2-Wave model (no _combine_global_scale), restore into 1-Wave model
    # (has _combine_global_scale=1.0): zero collision, weight restored, runtime
    # _combine_global_scale stays untouched.
    model_2wave = _build_moe_model(with_combine_global_scale=False, weight_val=3.25)
    state_2wave = _collect_all_tensors(model_2wave)
    assert list(state_2wave.tensors) == ["routed_experts/_parameters['w13_weight']"]

    snap_root = tmp_path / "snap"
    path_2wave = snap_root / "target" / "k-rank0.json"
    saved = save_snapshot(path_2wave, state_2wave, {}, id_2wave, OneRank())
    assert saved is not None

    model_1wave = _build_moe_model(with_combine_global_scale=True, weight_val=0.0)
    assert list(_collect_all_tensors(model_1wave).tensors) == list(state_2wave.tensors)
    ws._restore(model_1wave, path_2wave, read_manifest(path_2wave))
    assert torch.equal(
        model_1wave.routed_experts.w13_weight,
        torch.full((4, 8), 3.25, dtype=torch.float32),
    )
    pf_scale = (
        model_1wave.routed_experts.quant_method.moe_kernel.impl.prepare_finalize._combine_global_scale
    )
    assert pf_scale is not None and torch.equal(
        pf_scale, torch.full((4, 8, 1), 1.0, dtype=torch.float32)
    )

    # 3. Legacy 1-Wave manifest already on disk containing a stale
    # `*.prepare_finalize._combine_global_scale` entry restores cleanly into both
    # 1-Wave and 2-Wave models without false collision.
    legacy_scale = torch.full((4, 8, 1), 2.0, dtype=torch.float32)
    legacy_state = SnapshotState(
        dict(
            sorted(
                {
                    **state_2wave.tensors,
                    "routed_experts/quant_method.moe_kernel.impl."
                    "prepare_finalize._combine_global_scale": legacy_scale,
                }.items()
            )
        ),
        {},
    )
    legacy_path = snap_root / "target" / "legacy1wave-rank0.json"
    assert save_snapshot(legacy_path, legacy_state, {}, id_1wave, OneRank()) is not None
    legacy_manifest = read_manifest(legacy_path)
    assert any(".prepare_finalize." in t.key for t in legacy_manifest.tensors)

    target_2wave = _build_moe_model(with_combine_global_scale=False, weight_val=0.0)
    ws._restore(target_2wave, legacy_path, legacy_manifest)
    assert torch.equal(
        target_2wave.routed_experts.w13_weight,
        torch.full((4, 8), 3.25, dtype=torch.float32),
    )

    # 4. Real weight shape mismatch is still strictly rejected.
    bad_manifest = msgspec.structs.replace(
        legacy_manifest,
        tensors=[
            *legacy_manifest.tensors,
            store.SnapshotTensor(
                key="routed_experts/_parameters['w2_weight']",
                device="cpu",
                shape=[4, 8],
                stride=[8, 1],
                dtype="torch.float32",
                nbytes=128,
                digest="0" * 64,
            ),
        ],
    )
    with pytest.raises(ValueError, match="differs from the processed model"):
        ws._restore(target_2wave, legacy_path, bad_manifest)


def test_config_identity_ignore_limits(monkeypatch):
    cfg_a, model_a = _serving(
        PRODUCTION_MODEL,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8192, max_num_seqs=16),
    )
    cfg_b, model_b = _serving(
        PRODUCTION_MODEL,
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=32768, max_num_seqs=128
        ),
    )

    monkeypatch.delenv("VLLM_WEIGHT_SNAPSHOT_IGNORE_LIMITS", raising=False)
    assert config_identity(cfg_a, model_a, "target", "") != config_identity(
        cfg_b, model_b, "target", ""
    )

    monkeypatch.setenv("VLLM_WEIGHT_SNAPSHOT_IGNORE_LIMITS", "1")
    id_a = config_identity(cfg_a, model_a, "target", "")
    id_b = config_identity(cfg_b, model_b, "target", "")
    assert id_a["limits"] is None
    assert id_a == id_b
    assert identity_key(id_a) == identity_key(id_b)

    # Non-limit weight-shaping config changes still invalidate the identity.
    cfg_c, model_c = _serving(
        PRODUCTION_MODEL,
        parallel_config=ParallelConfig(tensor_parallel_size=4),
    )
    assert config_identity(cfg_c, model_c, "target", "") != id_a


def test_read_manifest_scandir_validates_missing_truncated_and_fallback(
    tmp_path, monkeypatch
):
    from vllm.model_executor.model_loader import weight_snapshot_store as store

    weight = torch.arange(64, dtype=torch.float32)
    path, _ = _save(
        tmp_path,
        "scan",
        _state(a=weight, b=weight.clone(), c=torch.ones(11, dtype=torch.uint8)),
    )

    # Fast scandir path succeeds without calling per-blob has_blob().
    monkeypatch.setattr(
        store,
        "has_blob",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("scandir path must not fall back to has_blob")
        ),
    )
    manifest = read_manifest(path)
    assert len(manifest.tensors) == 3

    # Truncated blob is caught by scandir validation.
    blob_c = blob_path(tmp_path, manifest.tensors[2].digest)
    with blob_c.open("r+b") as file:
        file.truncate(10)
    with pytest.raises(ValueError, match="Missing or truncated"):
        read_manifest(path)

    # Missing blob is caught by scandir validation.
    blob_c.unlink()
    with pytest.raises(ValueError, match="Missing or truncated"):
        read_manifest(path)

    # Restore blob and verify OSError during scandir falls back to has_blob.
    monkeypatch.undo()
    blob_c.write_bytes(bytes([1] * 11))
    monkeypatch.setattr(
        os,
        "scandir",
        lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError("no list")),
    )
    assert read_manifest(path).name == "scan-rank0"
    with blob_c.open("r+b") as file:
        file.truncate(5)
    with pytest.raises(ValueError, match="Missing or truncated"):
        read_manifest(path)


def test_load_blobs_shared_fd_reuse_no_leak_and_tunables(tmp_path, monkeypatch):
    import hashlib
    from pathlib import Path

    from vllm.model_executor.model_loader import weight_snapshot_store as store

    # Verify default GPU read tunables and env overrides (with 64 MiB clamp).
    for var in (
        "VLLM_WEIGHT_SNAPSHOT_READ_CHUNK_MB",
        "VLLM_WEIGHT_SNAPSHOT_PINNED_SLOTS",
        "VLLM_WEIGHT_SNAPSHOT_READ_THREADS",
    ):
        monkeypatch.delenv(var, raising=False)
    assert store._gpu_read_chunk_bytes() == 32 << 20
    assert store._gpu_pinned_slots() == 12
    assert store._gpu_read_threads() == 8

    monkeypatch.setenv("VLLM_WEIGHT_SNAPSHOT_READ_CHUNK_MB", "64")
    monkeypatch.setenv("VLLM_WEIGHT_SNAPSHOT_PINNED_SLOTS", "16")
    monkeypatch.setenv("VLLM_WEIGHT_SNAPSHOT_READ_THREADS", "10")
    assert store._gpu_read_chunk_bytes() == 64 << 20
    assert store._gpu_pinned_slots() == 16
    assert store._gpu_read_threads() == 10

    monkeypatch.setenv("VLLM_WEIGHT_SNAPSHOT_READ_CHUNK_MB", "128")
    assert store._gpu_read_chunk_bytes() == 64 << 20

    # Multi-chunk blob reuses a single fd across chunks and closes it cleanly.
    monkeypatch.setattr(store, "_CPU_READ_CHUNK", 1024)
    (tmp_path / "blobs").mkdir(parents=True, exist_ok=True)
    src = torch.arange(1024, dtype=torch.float32)  # 4096 bytes -> 4 chunks
    raw = bytes(store.byte_view(src).numpy())
    digest = hashlib.sha256(raw).hexdigest()
    blob_file = store.blob_path(tmp_path, digest)
    blob_file.write_bytes(raw)
    manifest = store.SnapshotManifest(
        schema=store.SCHEMA,
        name="fd-test",
        tensors=[
            store.SnapshotTensor(
                key="big",
                device="cpu",
                shape=list(src.shape),
                stride=list(src.stride()),
                dtype=str(src.dtype),
                nbytes=len(raw),
                digest=digest,
            )
        ],
        scales={},
        model_attrs={},
        identity={},
    )

    real_open = os.open
    real_close = os.close
    fd_lock = threading.Lock()
    opened_fds: set[int] = set()
    open_count = 0

    def tracked_open(path, flags, *args, **kwargs):
        nonlocal open_count
        fd = real_open(path, flags, *args, **kwargs)
        if Path(path) == blob_file:
            with fd_lock:
                open_count += 1
                opened_fds.add(fd)
        return fd

    def tracked_close(fd):
        with fd_lock:
            opened_fds.discard(fd)
        return real_close(fd)

    monkeypatch.setattr(os, "open", tracked_open)
    monkeypatch.setattr(os, "close", tracked_close)

    dst = torch.empty_like(src)
    store.load_blobs(tmp_path, manifest, [dst])
    assert torch.equal(dst, src)
    assert open_count == 1
    assert not opened_fds

    # Error during chunk read must still close every opened fd (zero leaks).
    open_count = 0
    real_pread = store._pread_exact
    calls = 0

    def failing_pread(fd, view, offset, key):
        nonlocal calls
        with fd_lock:
            calls += 1
            should_fail = calls == 2
        if should_fail:
            raise OSError("simulated chunk read failure")
        return real_pread(fd, view, offset, key)

    monkeypatch.setattr(store, "_pread_exact", failing_pread)
    with pytest.raises(OSError, match="simulated chunk read failure"):
        store.load_blobs(tmp_path, manifest, [torch.empty_like(src)])
    assert open_count == 1
    assert not opened_fds


def test_walk_excludes_distributed_symm_mem_and_marked_runtime_objects(
    monkeypatch: pytest.MonkeyPatch,
):
    """Weight snapshot traversal must skip process-local distributed
    communicators, symmetric-memory peer-pointer workspaces, and explicitly
    excluded runtime ops while preserving weight-holding helper objects."""
    from vllm.model_executor.model_loader import weight_snapshot_state as wss

    class FakeSymmMem:
        pass

    monkeypatch.setattr(wss, "_SYMM_MEM_TYPES", (FakeSymmMem,))

    class FakeGroupCoordinator:
        __module__ = "vllm.distributed.parallel_state"

        def __init__(self) -> None:
            self.mnnvl_peer_buffers = [torch.zeros(16, dtype=torch.uint8)]
            self.rank_data = torch.zeros(8, dtype=torch.uint8)

    class FakeSymmMemWorkspace:
        def __init__(self) -> None:
            self.symm_mem_handle = FakeSymmMem()
            self.slab = torch.zeros(32, dtype=torch.uint8)
            self.shared_peer_ptrs = torch.tensor([0x73AB_8FF0_2000], dtype=torch.int64)

    class FakeNestedSymmMemWorkspace:
        def __init__(self) -> None:
            self._allocations = [(torch.zeros(8), FakeSymmMem(), [torch.zeros(8)])]
            self.peer_output_ptrs = torch.tensor([0x73AC_6C30_3000], dtype=torch.int64)

    class FakeMarkedTailOp:
        _exclude_from_weight_snapshot = True

        def __init__(self) -> None:
            self._shared_peer_ptrs = torch.tensor([0x7F00_1000], dtype=torch.int64)
            self._routed_flags = torch.zeros(9, dtype=torch.int32)

    class FakeQuantMethod:
        """Legitimate weight-holding helper that also references a TP group."""

        def __init__(self) -> None:
            self.tp_group = FakeGroupCoordinator()
            self.packed_scales = torch.ones(4, dtype=torch.float32)

    # Distributed communicator is skipped completely.
    assert dict(wss._walk(FakeGroupCoordinator(), "m/_tp", 6, set())) == {}

    # Direct & nested symmetric-memory workspaces (with peer VAs) are skipped.
    assert dict(wss._walk(FakeSymmMemWorkspace(), "m/ws", 6, set())) == {}
    assert dict(wss._walk(FakeNestedSymmMemWorkspace(), "m/dcp_ws", 6, set())) == {}

    # Explicitly marked collective ops are skipped.
    assert dict(wss._walk(FakeMarkedTailOp(), "m/_k3_tail", 6, set())) == {}

    # Weight-holding helper keeps its weight tensor while skipping its tp_group.
    qm = FakeQuantMethod()
    assert dict(wss._walk(qm, "layer/quant_method", 6, set())) == {
        "layer/quant_method.packed_scales": qm.packed_scales
    }

    # Verify the real K3 / DCP runtime classes declare the exclusion marker
    # (checked via AST so this test stays fast and GPU/cutlass-free).
    import ast
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[3]
    for rel_path, cls_name in (
        (
            "vllm/model_executor/layers/fused_moe/modular_kernel.py",
            "FusedMoEPrepareAndFinalize",
        ),
        ("vllm/models/kimi_k3/nvidia/ops/latent_moe_tail.py", "KimiK3LatentMoETailOp"),
        ("vllm/v1/attention/ops/dcp.py", "MLADCPManager"),
        ("vllm/v1/attention/ops/cp_common.py", "DirectCPWorkspace"),
        (
            "vllm/models/kimi_k3/nvidia/specialized_decode/drafter/comm.py",
            "DrafterComm",
        ),
        (
            "vllm/models/kimi_k3/nvidia/specialized_decode/drafter/comm.py",
            "LamportRows",
        ),
        ("vllm/v1/attention/backends/mla/index_group.py", "SparseMLAIndexGroup"),
        ("vllm/v1/attention/backends/mla/index_group.py", "SparseMLAIndexGroupBuilder"),
        (
            "vllm/model_executor/layers/attention/sparse_mla_attention.py",
            "DCPGatherWorkspace",
        ),
        (
            "vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py",
            "_DCPGatherWorkspace",
        ),
        (
            "vllm/model_executor/kernels/attention/dsa/dcp_indexer_kv_gather.py",
            "IndexerDCPGatherWorkspace",
        ),
        (
            "vllm/models/deepseek_v41/nvidia/ops/fused_markov.py",
            "FusedMarkovSampler",
        ),
    ):
        tree = ast.parse((repo_root / rel_path).read_text())
        cls_node = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name
        )
        found = False
        for stmt in cls_node.body:
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if (
                        isinstance(target, ast.Name)
                        and target.id == "_exclude_from_weight_snapshot"
                        and isinstance(stmt.value, ast.Constant)
                        and stmt.value.value is True
                    ):
                        found = True
            elif (
                isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and stmt.target.id == "_exclude_from_weight_snapshot"
                and isinstance(stmt.value, ast.Constant)
                and stmt.value.value is True
            ):
                found = True
        assert found, (
            f"{rel_path}:{cls_name} must set _exclude_from_weight_snapshot = True"
        )


def test_load_blobs_async_h2d_pipeline_small_batching_and_prefetch(
    tmp_path, monkeypatch
):
    """Verify the GPU restore path:
    1. Decouples read-in-flight from H2D-in-flight slots so `events[slot].record()`
       is never immediately followed by `events[slot].synchronize()` on the same
       slot (true async H2D overlap).
    2. Packs small contiguous GPU tensors into shared pinned-buffer batches.
    3. Restores large, multi-chunk, small, and non-contiguous tensors bit-exactly.
    4. Runs bounded `POSIX_FADV_WILLNEED` lookahead on disk-backed filesystems
       and skips `posix_fadvise` on memory-backed filesystems (`tmpfs`).
    """
    import hashlib

    from vllm.model_executor.model_loader import weight_snapshot_store as store

    class _FakeGpuTensor(torch.Tensor):
        @property
        def device(self):
            return torch.device("cuda", 0)

    event_log: list[tuple[str, int]] = []
    next_event_id = 0

    class _FakeEvent:
        def __init__(self, device=None) -> None:
            nonlocal next_event_id
            self.slot_id = next_event_id
            next_event_id += 1

        def record(self) -> None:
            event_log.append(("record", self.slot_id))

        def synchronize(self) -> None:
            event_log.append(("sync", self.slot_id))

    real_empty = torch.empty

    def _fake_empty(*size, **kwargs):
        kwargs.pop("pin_memory", None)
        dev = kwargs.get("device")
        is_fake_gpu = dev is not None and torch.device(dev).type == "cuda"
        if is_fake_gpu:
            kwargs["device"] = "cpu"
        t = real_empty(*size, **kwargs)
        return t.as_subclass(_FakeGpuTensor) if is_fake_gpu else t

    monkeypatch.setattr(store.torch, "Event", _FakeEvent)
    monkeypatch.setattr(store.torch, "empty", _fake_empty)
    monkeypatch.setattr(store.torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(store, "_GPU_READ_CHUNK", 1024)
    monkeypatch.setattr(store, "_GPU_PINNED_SLOTS", 6)
    monkeypatch.setattr(store, "_GPU_H2D_RESERVE_SLOTS", 2)
    monkeypatch.setattr(store, "_GPU_READ_THREADS", 4)
    monkeypatch.setattr(store, "_SMALL_GPU_TENSOR_BYTES", 256)
    monkeypatch.setattr(store, "_SMALL_BATCH_BYTES", 1024)
    monkeypatch.setattr(store, "_SMALL_BATCH_MAX_ITEMS", 8)
    monkeypatch.setattr(store, "_FADVISE_MIN_BYTES", 512)
    monkeypatch.setattr(store, "_PREFETCH_LOOKAHEAD_BYTES", 2048)

    fadvise_calls: list[tuple[int, int]] = []
    monkeypatch.setattr(
        os,
        "posix_fadvise",
        lambda fd, off, length, advice: fadvise_calls.append((length, advice)),
        raising=False,
    )
    monkeypatch.setattr(os, "POSIX_FADV_SEQUENTIAL", 2, raising=False)
    monkeypatch.setattr(os, "POSIX_FADV_WILLNEED", 3, raising=False)
    monkeypatch.setattr(store, "_is_memory_backed_fs", lambda _p: False)

    (tmp_path / "blobs").mkdir(parents=True, exist_ok=True)
    # Build: 2 multi-chunk large tensors (4 KiB, 3 KiB), 1 non-contiguous tensor
    # (2 KiB transposed), and 12 small contiguous tensors (64 B each).
    sources: list[tuple[str, torch.Tensor]] = [
        ("large_a", torch.arange(1024, dtype=torch.float32)),
        ("large_b", torch.arange(768, dtype=torch.float32) + 10.0),
        ("strided", torch.arange(512, dtype=torch.float32).reshape(16, 32).t()),
        *[
            (f"small_{i}", torch.full((16,), float(i + 1), dtype=torch.float32))
            for i in range(12)
        ],
    ]
    assert not sources[2][1].is_contiguous()

    entries = []
    dsts: list[torch.Tensor] = []
    for key, src in sources:
        raw = bytes(store.byte_view(src).numpy())
        digest = hashlib.sha256(raw).hexdigest()
        store.blob_path(tmp_path, digest).write_bytes(raw)
        entries.append(
            store.SnapshotTensor(
                key=key,
                device="cuda",
                shape=list(src.shape),
                stride=list(src.stride()),
                dtype=str(src.dtype),
                nbytes=len(raw),
                digest=digest,
            )
        )
        dst = torch.zeros_like(src).as_subclass(_FakeGpuTensor)
        dsts.append(dst)

    manifest = store.SnapshotManifest(
        schema=store.SCHEMA,
        name="pipe-test",
        tensors=entries,
        scales={},
        model_attrs={},
        identity={},
    )
    store.load_blobs(tmp_path, manifest, dsts)

    for dst, (_key, want) in zip(dsts, sources):
        assert torch.equal(dst.as_subclass(torch.Tensor), want)

    # 1. Verify NO immediate record(slot) -> sync(same slot) stall occurred.
    for (op0, s0), (op1, s1) in zip(event_log, event_log[1:]):
        assert not (op0 == "record" and op1 == "sync" and s0 == s1), (
            f"Synchronous H2D stall on slot {s0}: {event_log}"
        )

    # 2. Verify small tensors were batched: 4 + 3 + 2 = 9 large chunks + 2 small
    # batches (8 + 4 items) = 11 total records instead of 9 + 12 = 21.
    record_count = sum(1 for op, _ in event_log if op == "record")
    assert record_count == 11

    # 3. Verify WILLNEED lookahead ran for >= 512 B blobs on disk-backed fs.
    willneed_sizes = [sz for sz, adv in fadvise_calls if adv == os.POSIX_FADV_WILLNEED]
    assert sorted(willneed_sizes) == [2048, 3072, 4096]

    # 4. On tmpfs/ramfs, posix_fadvise is skipped completely.
    fadvise_calls.clear()
    monkeypatch.setattr(store, "_is_memory_backed_fs", lambda _p: True)
    store.load_blobs(tmp_path, manifest, dsts)
    assert fadvise_calls == []


def test_weight_snapshot_excludes_spec_tokens_and_runtime_scratch_buffers(
    tmp_path, monkeypatch
):
    """Regression test for c33 run 6f931ff9 (spec_tokens 4 -> 2 cold-load miss):
    `SparseMLAIndexGroup` (`physical_topk_indices`, `valid_topk_counts`),
    `DCPGatherWorkspace`, `FusedMarkovSampler`, and `topk_indices_buffer` are
    runtime scratch buffers sized by `num_speculative_tokens` / `max_num_seqs` /
    `max_num_batched_tokens`. Excluding them keeps layout digests identical
    across `spec_tokens` changes and lets pre-fix legacy manifests restore
    cleanly without a cold reload."""
    from vllm.model_executor.model_loader import (
        weight_snapshot as ws,
    )
    from vllm.model_executor.model_loader import (
        weight_snapshot_state as wss,
    )

    class FakeIndexGroup:
        _exclude_from_weight_snapshot = True

        def __init__(self, max_rows: int) -> None:
            self.physical_topk_indices = torch.empty((max_rows, 16), dtype=torch.int32)
            self.valid_topk_counts = torch.empty((max_rows,), dtype=torch.int32)

    class FakeDCPGatherWorkspace:
        _exclude_from_weight_snapshot = True

        def __init__(self, shard_rows: int) -> None:
            self.slots = [
                (
                    torch.empty((shard_rows, 8), dtype=torch.uint8),
                    torch.empty((shard_rows * 2, 8), dtype=torch.uint8),
                )
            ]

    class FakeFusedMarkovSampler:
        _exclude_from_weight_snapshot = True

        def __init__(self, num_steps: int) -> None:
            self.step_embeds = torch.empty((8, num_steps, 4), dtype=torch.float32)

    def _build_sparse_model(
        *, num_spec: int, max_batched: int, weight_val: float
    ) -> nn.Module:
        model = nn.Module()
        layer = nn.Module()
        layer.weight = nn.Parameter(
            torch.full((4, 4), weight_val, dtype=torch.float32),
            requires_grad=False,
        )
        layer.topk_indices_buffer = torch.empty((max_batched, 16), dtype=torch.int32)
        layer.impl = SimpleNamespace(
            index_group=FakeIndexGroup(32 * (1 + num_spec) + 1),
            dcp_gather_workspace=FakeDCPGatherWorkspace(64),
            packed_decode_scratch=((torch.empty(16), torch.empty(4)),),
            _topk_indices_buffer=layer.topk_indices_buffer,
        )
        model.mla_attn = layer
        model.sample_sequential = FakeFusedMarkovSampler(num_spec)
        return model

    def _collect_all(model: nn.Module) -> SnapshotState:
        tensors: dict[str, torch.Tensor] = {}
        seen: set[int] = set()
        for name, module in model.named_modules():
            for attr, value in wss._iter_attrs(module):
                if (
                    attr == "_modules"
                    or attr.startswith("__")
                    or attr in wss._EXCLUDED_RUNTIME_TENSOR_ATTRS
                ):
                    continue
                for key, tensor in wss._walk(value, f"{name}/{attr}", 6, seen):
                    if tensor.numel():
                        tensors[key] = tensor
        return SnapshotState(dict(sorted(tensors.items())), {})

    monkeypatch.setattr(ws, "collect_state", _collect_all)

    model_spec4 = _build_sparse_model(num_spec=4, max_batched=16384, weight_val=5.5)
    model_spec2 = _build_sparse_model(num_spec=2, max_batched=4096, weight_val=0.0)

    state4 = _collect_all(model_spec4)
    state2 = _collect_all(model_spec2)
    assert list(state4.tensors) == ["mla_attn/_parameters['weight']"]
    assert list(state2.tensors) == ["mla_attn/_parameters['weight']"]
    assert ws.layout_digest(model_spec4) == ws.layout_digest(model_spec2)

    # Pre-fix legacy manifest containing index_group, dcp_gather_workspace, and
    # topk_indices_buffer (like existing /data/weight-snapshot and /dev/shm
    # snapshots) matches via allow_legacy_layout=True and restores cleanly.
    snap_root = tmp_path / "snap"
    identity = {
        "version": 9,
        "config": {"role": "target"},
        "env": {},
        "code": "ignored",
    }
    key = identity_key(identity)
    legacy_layout = "13441af029c5eaba"
    legacy_path = snap_root / "target" / f"{key}-{legacy_layout}-rank0.json"
    legacy_state = SnapshotState(
        dict(
            sorted(
                {
                    **state4.tensors,
                    "mla_attn/impl.index_group.physical_topk_indices": torch.zeros(
                        (161, 16), dtype=torch.int32
                    ),
                    "mla_attn/impl.index_group.valid_topk_counts": torch.zeros(
                        (161,), dtype=torch.int32
                    ),
                    "mla_attn/impl.dcp_gather_workspace.slots[0][0]": torch.zeros(
                        (64, 8), dtype=torch.uint8
                    ),
                    "mla_attn/topk_indices_buffer": torch.zeros(
                        (16384, 16), dtype=torch.int32
                    ),
                }.items()
            )
        ),
        {},
    )
    assert save_snapshot(legacy_path, legacy_state, {}, identity, OneRank()) is not None

    new_layout = ws.layout_digest(model_spec2)
    assert new_layout != legacy_layout
    assert (
        ws.find_compatible_snapshot(
            snap_root / "target",
            identity,
            rank=0,
            layout=new_layout,
            allow_legacy_layout=False,
        )
        is None
    )
    found = ws.find_compatible_snapshot(
        snap_root / "target",
        identity,
        rank=0,
        layout=new_layout,
        allow_legacy_layout=True,
    )
    assert found is not None
    assert found[0] == legacy_path

    ws._restore(model_spec2, found[0], found[1])
    assert torch.equal(
        model_spec2.mla_attn.weight, torch.full((4, 4), 5.5, dtype=torch.float32)
    )

    # A non-legacy manifest with a different layout (no excluded runtime keys)
    # must NOT be matched by allow_legacy_layout=True.
    other_dir = tmp_path / "other_snap" / "target"
    other_path = other_dir / f"{key}-deadbeefdeadbeef-rank0.json"
    assert save_snapshot(other_path, state4, {}, identity, OneRank()) is not None
    assert (
        ws.find_compatible_snapshot(
            other_dir,
            identity,
            rank=0,
            layout=new_layout,
            allow_legacy_layout=True,
        )
        is None
    )


def test_save_snapshot_evicts_stale_snapshots_on_low_space(tmp_path, monkeypatch):
    """When `/dev/shm/weight-snapshot` holds a stale snapshot leaving too little
    free space for a new snapshot, `save_snapshot` evicts the oldest stale
    same-role snapshot (and its unshared blobs) while preserving other roles
    and shared blobs; if eviction still cannot fit, it leaves existing snapshots
    untouched."""
    capacity = 10_000  # 10% reserve = 1000 bytes; usable = 9000 bytes

    def _dynamic_usage(root):
        used = sum(p.stat().st_size for p in tmp_path.rglob("*") if p.is_file())
        return shutil._ntuple_diskusage(
            total=capacity, used=used, free=max(0, capacity - used)
        )

    monkeypatch.setattr(weight_snapshot_save.shutil, "disk_usage", _dynamic_usage)

    shared_w = torch.arange(512, dtype=torch.uint8)  # 512 B shared across old & new
    old_only = torch.full((5000,), 1, dtype=torch.uint8)  # 5000 B old-only
    draft_w = torch.full((400,), 7, dtype=torch.uint8)  # 400 B dspark draft

    old_target, saved_old = _save(
        tmp_path, "oldtarget", _state(shared=shared_w, unique=old_only)
    )
    assert saved_old is not None

    draft_path = tmp_path / "dspark" / "draft-rank0.json"
    saved_draft = save_snapshot(
        draft_path, _state(d=draft_w), {}, {"name": "draft"}, OneRank()
    )
    assert saved_draft is not None

    # Save a new 5000 B target snapshot (plus shared 512 B): free space is ~3.5 KB
    # (< 5000 + 1000 reserve), so GC must evict `oldtarget` + `old_only` blob
    # while keeping `dspark/draft-rank0.json` and `shared_w` intact!
    new_only = torch.full((5000,), 2, dtype=torch.uint8)
    new_target, saved_new = _save(
        tmp_path, "newtarget", _state(shared=shared_w, unique=new_only)
    )
    assert saved_new is not None
    assert saved_new.written == 5000  # shared_w was NOT evicted and NOT rewritten!
    assert not old_target.exists()
    assert new_target.exists()
    assert draft_path.exists()
    assert read_manifest(new_target).name == "newtarget-rank0"
    assert read_manifest(draft_path).name == "draft-rank0"

    # Dry-run safety: an impossibly large snapshot (9500 B > 9000 B usable)
    # must fail cleanly WITHOUT deleting `newtarget` or `draft`.
    huge_only = torch.full((9500,), 3, dtype=torch.uint8)
    huge_target, saved_huge = _save(tmp_path, "hugetarget", _state(big=huge_only))
    assert saved_huge is None
    assert not huge_target.exists()
    assert new_target.exists()
    assert draft_path.exists()
    assert read_manifest(new_target).name == "newtarget-rank0"


def test_save_snapshot_evicts_stale_multi_rank_preserves_peer_shared_blobs(
    tmp_path, monkeypatch
):
    """Two local ranks saving concurrently on a full filesystem must protect
    each other's existing shared blobs via `.save-*.lock` digests while evicting
    the stale snapshot's unshared blobs."""

    class LocalGroup:
        def __init__(self, size: int) -> None:
            self._barrier = threading.Barrier(size)
            self._lock = threading.Lock()
            self._votes: list[bool] = []
            self._items: list[Any] = []

        def all(self, ok: bool) -> bool:
            with self._lock:
                self._votes.append(ok)
            self._barrier.wait()
            result = all(self._votes)
            self._barrier.wait()
            with self._lock:
                self._votes.clear()
            self._barrier.wait()
            return result

        def gather(self, item: Any) -> list[Any]:
            with self._lock:
                self._items.append(item)
            self._barrier.wait()
            result = list(self._items)
            self._barrier.wait()
            with self._lock:
                self._items.clear()
            self._barrier.wait()
            return result

    capacity = 14_000  # 10% reserve = 1400 B; usable = 12600 B

    def _dynamic_usage(root):
        used = sum(p.stat().st_size for p in tmp_path.rglob("*") if p.is_file())
        return shutil._ntuple_diskusage(
            total=capacity, used=used, free=max(0, capacity - used)
        )

    monkeypatch.setattr(weight_snapshot_save.shutil, "disk_usage", _dynamic_usage)

    # Seed an old 2-rank snapshot: rank0 has old0 (4000 B), rank1 has
    # rank1_shared (1000 B, shared ONLY by rank1 in the next snapshot!) + old1 (4000 B).
    old0 = torch.full((4000,), 1, dtype=torch.uint8)
    old1 = torch.full((4000,), 2, dtype=torch.uint8)
    rank1_shared = torch.full((1000,), 9, dtype=torch.uint8)
    old_paths = [
        tmp_path / "target" / "stale-rank0.json",
        tmp_path / "target" / "stale-rank1.json",
    ]
    assert save_snapshot(old_paths[0], _state(w=old0), {}, {"name": "s"}, OneRank())
    assert save_snapshot(
        old_paths[1],
        _state(w=old1, shared=rank1_shared),
        {},
        {"name": "s"},
        OneRank(),
    )

    # Now save a new 2-rank snapshot needing 8000 B new (4000 B per rank),
    # where rank1 still references `rank1_shared` (not referenced by rank0!).
    new0 = torch.full((4000,), 3, dtype=torch.uint8)
    new1 = torch.full((4000,), 4, dtype=torch.uint8)
    new_paths = [
        tmp_path / "target" / "fresh-rank0.json",
        tmp_path / "target" / "fresh-rank1.json",
    ]
    new_states = [_state(w=new0), _state(w=new1, shared=rank1_shared)]
    group = LocalGroup(2)
    results: list[weight_snapshot_save.SavedSnapshot | None] = [None, None]
    errors: list[BaseException] = []

    def worker(rank: int) -> None:
        try:
            results[rank] = save_snapshot(
                new_paths[rank], new_states[rank], {}, {"name": "fresh"}, group
            )
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive()
    assert not errors
    assert results[0] is not None and results[1] is not None
    assert results[1].written == 4000  # rank1_shared survived rank0's GC!
    assert not old_paths[0].exists() and not old_paths[1].exists()
    for rank, path in enumerate(new_paths):
        manifest = read_manifest(path)
        restored = [torch.zeros_like(t) for t in new_states[rank].tensors.values()]
        load_blobs(tmp_path, manifest, restored)
        for got, want in zip(restored, new_states[rank].tensors.values()):
            assert torch.equal(got, want)


def test_weight_snapshot_excludes_recoverssm_and_replayssm_scratch(
    tmp_path, monkeypatch
):
    """Regression test for sg308-b300-75 run 7ddb5cab (toggling --use-replayssm):
    `recoverssm_records` (`KDARecoverSSMRecords`: `correction`, `key_gate`),
    `recoverssm_verify` (`CuteRecoverSSMVerify`: `counter`), and
    `_replayssm_rand_seed(s)` are runtime scratch state, not trained weights.
    Excluding them keeps layout digests identical across `--use-replayssm`
    toggles and restores cleanly against both pre-fix legacy manifests (with or
    without `recoverssm_*` tensors)."""
    from vllm.model_executor.model_loader import (
        weight_snapshot as ws,
    )
    from vllm.model_executor.model_loader import (
        weight_snapshot_state as wss,
    )

    class KDARecoverSSMRecords:
        __slots__ = ("correction", "key_gate")

        def __init__(self, max_reqs: int, window: int) -> None:
            self.correction = torch.empty((max_reqs, 4, window, 8), dtype=torch.float32)
            self.key_gate = torch.empty((max_reqs, 4, window, 16), dtype=torch.bfloat16)

    class CuteRecoverSSMVerify:
        def __init__(self) -> None:
            self.counter = torch.zeros(1, dtype=torch.int32)

    def _build_kda_model(*, use_replayssm: bool, weight_val: float) -> nn.Module:
        model = nn.Module()
        layer = nn.Module()
        layer.weight = nn.Parameter(
            torch.full((4, 4), weight_val, dtype=torch.float32),
            requires_grad=False,
        )
        if use_replayssm:
            layer.recoverssm_records = KDARecoverSSMRecords(max_reqs=64, window=5)
            layer.recoverssm_verify = CuteRecoverSSMVerify()
            # Also verify class-name exclusion when held under a custom attr.
            layer.extra_runtime_holder = SimpleNamespace(
                records=KDARecoverSSMRecords(max_reqs=8, window=3),
                verify=CuteRecoverSSMVerify(),
            )
            layer._replayssm_rand_seed = torch.zeros(1, dtype=torch.int64)
            layer._replayssm_rand_seeds = torch.zeros(64, dtype=torch.int64)
        else:
            layer.recoverssm_records = None
            layer.recoverssm_verify = None
            layer._replayssm_rand_seed = None
            layer._replayssm_rand_seeds = None
        model.self_attn = layer
        return model

    def _collect_all(model: nn.Module) -> SnapshotState:
        tensors: dict[str, torch.Tensor] = {}
        seen: set[int] = set()
        for name, module in model.named_modules():
            for attr, value in wss._iter_attrs(module):
                if (
                    attr == "_modules"
                    or attr.startswith("__")
                    or attr in wss._EXCLUDED_RUNTIME_TENSOR_ATTRS
                ):
                    continue
                for key, tensor in wss._walk(value, f"{name}/{attr}", 6, seen):
                    if tensor.numel():
                        tensors[key] = tensor
        return SnapshotState(dict(sorted(tensors.items())), {})

    monkeypatch.setattr(ws, "collect_state", _collect_all)

    model_off = _build_kda_model(use_replayssm=False, weight_val=3.25)
    model_on = _build_kda_model(use_replayssm=True, weight_val=0.0)

    state_off = _collect_all(model_off)
    state_on = _collect_all(model_on)
    assert list(state_off.tensors) == ["self_attn/_parameters['weight']"]
    assert list(state_on.tensors) == ["self_attn/_parameters['weight']"]
    assert ws.layout_digest(model_off) == ws.layout_digest(model_on)

    # Direction 1 (exact sg308-b300-75 failure): pre-fix manifest saved WITHOUT
    # --use-replayssm (and carrying legacy index_group entries) restores cleanly
    # into a model booted WITH --use-replayssm.
    snap_dir = tmp_path / "snap_off" / "target"
    identity = {
        "version": 9,
        "config": {"role": "target"},
        "env": {},
        "code": "ignored",
    }
    key = identity_key(identity)
    legacy_off_path = snap_dir / f"{key}-1111222233334444-rank0.json"
    legacy_off_state = SnapshotState(
        dict(
            sorted(
                {
                    **state_off.tensors,
                    "mla/impl.index_group.physical_topk_indices": torch.zeros(
                        (65, 16), dtype=torch.int32
                    ),
                }.items()
            )
        ),
        {},
    )
    assert save_snapshot(legacy_off_path, legacy_off_state, {}, identity, OneRank())
    found_off = ws.find_compatible_snapshot(
        snap_dir,
        identity,
        rank=0,
        layout=ws.layout_digest(model_on),
        allow_legacy_layout=True,
    )
    assert found_off is not None and found_off[0] == legacy_off_path
    ws._restore(model_on, found_off[0], found_off[1])
    assert torch.equal(
        model_on.self_attn.weight, torch.full((4, 4), 3.25, dtype=torch.float32)
    )

    # Direction 2: pre-fix manifest saved WITH --use-replayssm (carrying
    # recoverssm_records.* and recoverssm_verify.counter) matches via
    # allow_legacy_layout=True and restores cleanly into a model booted WITHOUT
    # --use-replayssm.
    snap_on_dir = tmp_path / "snap_on" / "target"
    legacy_on_path = snap_on_dir / f"{key}-5555666677778888-rank0.json"
    legacy_on_state = SnapshotState(
        dict(
            sorted(
                {
                    "self_attn/_parameters['weight']": torch.full(
                        (4, 4), 7.75, dtype=torch.float32
                    ),
                    "self_attn/recoverssm_records.correction": torch.zeros(
                        (64, 4, 5, 8), dtype=torch.float32
                    ),
                    "self_attn/recoverssm_records.key_gate": torch.zeros(
                        (64, 4, 5, 16), dtype=torch.bfloat16
                    ),
                    "self_attn/recoverssm_verify.counter": torch.zeros(
                        (1,), dtype=torch.int32
                    ),
                }.items()
            )
        ),
        {},
    )
    assert save_snapshot(legacy_on_path, legacy_on_state, {}, identity, OneRank())
    model_off_target = _build_kda_model(use_replayssm=False, weight_val=0.0)
    found_on = ws.find_compatible_snapshot(
        snap_on_dir,
        identity,
        rank=0,
        layout=ws.layout_digest(model_off_target),
        allow_legacy_layout=True,
    )
    assert found_on is not None and found_on[0] == legacy_on_path
    ws._restore(model_off_target, found_on[0], found_on[1])
    assert torch.equal(
        model_off_target.self_attn.weight,
        torch.full((4, 4), 7.75, dtype=torch.float32),
    )


def test_weight_snapshot_key_excludes_runtime_kernel_fields(tmp_path, monkeypatch):
    """Regression test for c33 snapshot miss on `config.kernel.pcie_ipc_rs_codec`:
    pure-runtime comm/codec fields in `KernelConfig` (`pcie_ipc_rs_codec`,
    `token_parallel_row_codec`, `deepep_v2_do_expand`, `deepep_v2_do_cpu_sync`)
    do not alter weights, must be excluded from `config_identity`, and must be
    stripped by `orthogonal_env_normalized_identity` so pre-fix snapshots match
    on the first boot without a cold reload."""
    from vllm.config.kernel import KernelConfig
    from vllm.model_executor.model_loader import (
        weight_snapshot as ws,
    )
    from vllm.model_executor.model_loader import (
        weight_snapshot_key as wsk,
    )

    def _make_cfg(kernel_cfg: KernelConfig):
        model_cfg = SimpleNamespace(
            compile_factors=lambda: {"dtype": "bfloat16", "max_model_len": 4096},
            convert=None,
        )
        parallel_cfg = SimpleNamespace(
            enable_eplb=False,
            eplb_config=None,
            compile_factors=lambda: {"tensor_parallel_size": 8},
        )
        return (
            SimpleNamespace(
                speculative_config=None,
                scheduler_config=SimpleNamespace(
                    max_num_batched_tokens=4096, max_num_seqs=64
                ),
                parallel_config=parallel_cfg,
                kernel_config=kernel_cfg,
                attention_config=None,
                engram_config=None,
                offload_config=None,
                cache_config=SimpleNamespace(cache_dtype="auto"),
            ),
            model_cfg,
        )

    cfg_bf16, m_bf16 = _make_cfg(KernelConfig(pcie_ipc_rs_codec="bf16"))
    cfg_int8, m_int8 = _make_cfg(
        KernelConfig(
            pcie_ipc_rs_codec="int8",
            token_parallel_row_codec="bf16",
            deepep_v2_do_expand=True,
            deepep_v2_do_cpu_sync=True,
        )
    )
    cfg_weight_change, m_wc = _make_cfg(KernelConfig(mla_kv_b_proj_mxfp8=True))

    id_bf16 = wsk.config_identity(cfg_bf16, m_bf16, "target", "")
    id_int8 = wsk.config_identity(cfg_int8, m_int8, "target", "")
    id_wc = wsk.config_identity(cfg_weight_change, m_wc, "target", "")

    assert id_bf16 == id_int8
    for field_name in (
        "pcie_ipc_rs_codec",
        "token_parallel_row_codec",
        "deepep_v2_do_expand",
        "deepep_v2_do_cpu_sync",
    ):
        assert field_name not in id_bf16["kernel"]
    assert id_wc != id_bf16

    # A pre-fix manifest on disk that recorded `config.kernel.pcie_ipc_rs_codec`
    # ("bf16") must match immediately when booting with the new code under
    # VLLM_WEIGHT_SNAPSHOT_IGNORE_CODE_HASH=1 (zero cold reload).
    monkeypatch.setattr(ws.envs, "VLLM_WEIGHT_SNAPSHOT_IGNORE_CODE_HASH", True)
    layout = "abcdef0123456789"
    current_identity = {
        "version": wsk.VERSION,
        "config": id_int8,
        "env": {},
        "code": "ignored",
    }
    legacy_config = {
        **id_bf16,
        "kernel": {
            **id_bf16["kernel"],
            "pcie_ipc_rs_codec": "bf16",
            "token_parallel_row_codec": "nvfp4",
            "deepep_v2_do_expand": False,
            "deepep_v2_do_cpu_sync": False,
        },
    }
    legacy_identity = {
        "version": wsk.VERSION,
        "config": legacy_config,
        "env": {},
        "code": "ignored",
    }
    assert wsk.identity_key(legacy_identity) != wsk.identity_key(current_identity)
    assert wsk.orthogonal_env_normalized_identity(
        legacy_identity
    ) == wsk.orthogonal_env_normalized_identity(current_identity)

    snap_dir = tmp_path / "kernel_snap" / "target"
    legacy_path = snap_dir / f"{wsk.identity_key(legacy_identity)}-{layout}-rank0.json"
    assert save_snapshot(
        legacy_path,
        _state(w=torch.ones(4, dtype=torch.float32)),
        {},
        legacy_identity,
        OneRank(),
    )
    found = ws.find_compatible_snapshot(
        snap_dir, current_identity, rank=0, layout=layout, allow_legacy_layout=True
    )
    assert found is not None and found[0] == legacy_path
