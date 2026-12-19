# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for D27-C vLLM RDMA combine micro & LSA P2P thin env selector."""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path

import pytest

_VLLM_ROOT = Path(__file__).resolve().parents[3]


def _load_envs_module():
    path = _VLLM_ROOT / "vllm/envs.py"
    spec = importlib.util.spec_from_file_location("vllm_envs_d27c_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_compile_factors_module(envs_mod=None):
    path = _VLLM_ROOT / "vllm/envs_compile_factors.py"
    spec = importlib.util.spec_from_file_location("vllm_cf_d27c_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    # On CPU-only hosts without torch, avoid executing vllm/__init__.py when
    # envs_compile_factors imports symbols from vllm.envs.
    saved: dict[str, types.ModuleType | None] = {}
    if envs_mod is not None and "vllm.envs" not in sys.modules:
        for key in ("vllm", "vllm.envs"):
            saved[key] = sys.modules.get(key)
        pkg = types.ModuleType("vllm")
        pkg.__path__ = [str(_VLLM_ROOT / "vllm")]
        pkg.envs = envs_mod  # type: ignore[attr-defined]
        sys.modules["vllm"] = pkg
        sys.modules["vllm.envs"] = envs_mod
    try:
        spec.loader.exec_module(mod)
    finally:
        for key, prev in saved.items():
            if prev is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = prev
    return mod


def _extract_selector_fn(envs_mod):
    """Load `apply_rdma_combine_micro_and_lsa_env` from flashinfer_rdma.py
    without requiring Torch/Triton on CPU-only macOS/CI hosts."""
    src_path = (
        _VLLM_ROOT
        / "vllm/model_executor/layers/fused_moe/prepare_finalize/flashinfer_rdma.py"
    )
    src = src_path.read_text()
    tree = ast.parse(src, filename=str(src_path))
    fn_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "apply_rdma_combine_micro_and_lsa_env"
    )
    snippet = ast.get_source_segment(src, fn_node)
    assert snippet is not None
    ns = {"os": __import__("os"), "envs": envs_mod, "Any": object}
    exec(compile(snippet, str(src_path), "exec"), ns)
    return ns["apply_rdma_combine_micro_and_lsa_env"], src


def test_vllm_envs_and_compile_factors_registration(monkeypatch):
    envs_mod = _load_envs_module()
    cf_mod = _load_compile_factors_module(envs_mod)
    new_vars = (
        "VLLM_FLASHINFER_RDMA_COMBINE_MICRO",
        "VLLM_FLASHINFER_RDMA_LSA_P2P",
        "VLLM_FLASHINFER_RDMA_LSA_FAST_COPY",
        "VLLM_FLASHINFER_RDMA_LSA_MAX_LOCAL_PEERS",
        "VLLM_FLASHINFER_RDMA_GIN",
    )
    for name in new_vars:
        monkeypatch.delenv(name, raising=False)
        assert name in envs_mod.environment_variables
        assert name in cf_mod.COMPILE_FACTORS
        assert name not in cf_mod.NOT_COMPILE_FACTORS

    assert envs_mod.VLLM_FLASHINFER_RDMA_COMBINE_MICRO == "0"
    assert envs_mod.VLLM_FLASHINFER_RDMA_LSA_P2P == "0"
    assert envs_mod.VLLM_FLASHINFER_RDMA_LSA_FAST_COPY is False
    assert envs_mod.VLLM_FLASHINFER_RDMA_LSA_MAX_LOCAL_PEERS == 0
    assert envs_mod.VLLM_FLASHINFER_RDMA_GIN == 0

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_COMBINE_MICRO", "ALL")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_LSA_P2P", "SAME_SWITCH")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_LSA_FAST_COPY", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_LSA_MAX_LOCAL_PEERS", "2")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_GIN", "3")
    assert envs_mod.VLLM_FLASHINFER_RDMA_COMBINE_MICRO == "all"
    assert envs_mod.VLLM_FLASHINFER_RDMA_LSA_P2P == "same_switch"
    assert envs_mod.VLLM_FLASHINFER_RDMA_LSA_FAST_COPY is True
    assert envs_mod.VLLM_FLASHINFER_RDMA_LSA_MAX_LOCAL_PEERS == 2
    assert envs_mod.VLLM_FLASHINFER_RDMA_GIN == 3


def test_selector_defaults_perform_zero_env_mutations(monkeypatch):
    envs_mod = _load_envs_module()
    for name in (
        "VLLM_FLASHINFER_RDMA_COMBINE_MICRO",
        "VLLM_FLASHINFER_RDMA_LSA_P2P",
        "VLLM_FLASHINFER_RDMA_LSA_FAST_COPY",
        "VLLM_FLASHINFER_RDMA_LSA_MAX_LOCAL_PEERS",
        "VLLM_FLASHINFER_RDMA_GIN",
    ):
        monkeypatch.delenv(name, raising=False)
    selector, src = _extract_selector_fn(envs_mod)
    target: dict[str, str] = {}
    applied = selector(target)
    assert applied == {}
    assert target == {}
    # Verify resolve_dispatch_dtype and __init__ both invoke the selector
    assert "apply_rdma_combine_micro_and_lsa_env()" in src
    assert src.count("apply_rdma_combine_micro_and_lsa_env()") >= 2


@pytest.mark.parametrize(
    "micro,lsa,fast,max_peers,gin_level,expected",
    [
        ("0", "0", False, 0, 0, {}),
        (
            "auto",
            "0",
            False,
            0,
            0,
            {"FLASHINFER_RDMA_COMBINE_MICRO": "auto"},
        ),
        (
            "all",
            "0",
            False,
            0,
            0,
            {
                "FLASHINFER_RDMA_COMBINE_MICRO": "all",
                "FLASHINFER_RDMA_COMBINE_MICRO_W01": "1",
            },
        ),
        (
            "w01_chunk8",
            "0",
            False,
            0,
            0,
            {
                "FLASHINFER_RDMA_COMBINE_MICRO": "auto",
                "FLASHINFER_RDMA_COMBINE_MICRO_W01": "w01_chunk8",
            },
        ),
        (
            "chunk4",
            "same_switch",
            True,
            2,
            0,
            {
                "FLASHINFER_RDMA_COMBINE_MICRO": "chunk4",
                "FLASHINFER_RDMA_COMBINE_MICRO_W01": "chunk4",
                "FLASHINFER_RDMA_LSA_P2P": "same_switch",
                "FLASHINFER_RDMA_LSA_FAST_COPY": "1",
                "FLASHINFER_RDMA_LSA_MAX_LOCAL_PEERS": "2",
            },
        ),
        (
            "all",
            "hybrid",
            True,
            2,
            3,
            {
                "FLASHINFER_RDMA_COMBINE_MICRO": "all",
                "FLASHINFER_RDMA_COMBINE_MICRO_W01": "1",
                "FLASHINFER_RDMA_LSA_P2P": "all",
                "FLASHINFER_RDMA_LSA_FAST_COPY": "1",
                "FLASHINFER_RDMA_LSA_MAX_LOCAL_PEERS": "2",
                "FLASHINFER_RDMA_GIN": "3",
            },
        ),
        (
            "0",
            "0",
            False,
            0,
            2,
            {"FLASHINFER_RDMA_GIN": "2"},
        ),
        (
            "off",
            "0",
            False,
            0,
            2,
            {
                "FLASHINFER_RDMA_COMBINE_MICRO": "off",
                "FLASHINFER_RDMA_COMBINE_MICRO_W01": "off",
                "FLASHINFER_RDMA_GIN": "2",
            },
        ),
        (
            "false",
            "0",
            False,
            0,
            0,
            {
                "FLASHINFER_RDMA_COMBINE_MICRO": "off",
                "FLASHINFER_RDMA_COMBINE_MICRO_W01": "off",
            },
        ),
        (
            "chunk32",
            "0",
            False,
            0,
            2,
            {
                "FLASHINFER_RDMA_COMBINE_MICRO": "chunk32",
                "FLASHINFER_RDMA_COMBINE_MICRO_W01": "chunk32",
                "FLASHINFER_RDMA_GIN": "2",
            },
        ),
        (
            "force_chunk32",
            "0",
            False,
            0,
            0,
            {
                "FLASHINFER_RDMA_COMBINE_MICRO": "chunk32",
                "FLASHINFER_RDMA_COMBINE_MICRO_W01": "chunk32",
            },
        ),
    ],
)
def test_selector_mapping_and_explicit_flashinfer_precedence(
    micro, lsa, fast, max_peers, gin_level, expected
):
    envs_mod = _load_envs_module()
    selector, _ = _extract_selector_fn(envs_mod)
    target: dict[str, str] = {}
    applied = selector(
        target,
        combine_micro_opt=micro,
        lsa_p2p=lsa,
        lsa_fast_copy=fast,
        lsa_max_local_peers=max_peers,
        rdma_gin=gin_level,
    )
    assert applied == expected
    assert target == expected

    # Explicit FLASHINFER_* env vars already present must NEVER be overwritten
    target_pre = {
        "FLASHINFER_RDMA_COMBINE_MICRO": "off",
        "FLASHINFER_RDMA_LSA_P2P": "same_numa",
        "FLASHINFER_RDMA_GIN": "7",
    }
    selector(
        target_pre,
        combine_micro_opt="all",
        lsa_p2p="all",
        lsa_fast_copy=True,
        lsa_max_local_peers=2,
        rdma_gin=3,
    )
    assert target_pre["FLASHINFER_RDMA_COMBINE_MICRO"] == "off"
    assert target_pre["FLASHINFER_RDMA_LSA_P2P"] == "same_numa"
    assert target_pre["FLASHINFER_RDMA_GIN"] == "7"
    assert target_pre["FLASHINFER_RDMA_COMBINE_MICRO_W01"] == "1"
    assert target_pre["FLASHINFER_RDMA_LSA_FAST_COPY"] == "1"
    assert target_pre["FLASHINFER_RDMA_LSA_MAX_LOCAL_PEERS"] == "2"


def test_vllm_compile_factors_ast_completeness_for_touched_files():
    """Mirror tests/test_envs_compile_factors.py AST audit on our touched vLLM files."""
    envs_mod = _load_envs_module()
    cf_mod = _load_compile_factors_module(envs_mod)
    declared = cf_mod.COMPILE_FACTORS.keys() | cf_mod.NOT_COMPILE_FACTORS.keys()
    assert not (cf_mod.COMPILE_FACTORS.keys() & cf_mod.NOT_COMPILE_FACTORS.keys())

    upstream = frozenset(
        line.strip()
        for line in (_VLLM_ROOT / "tests/upstream_env_names.txt")
        .read_text()
        .splitlines()
        if line.strip() and not line.startswith("#")
    )
    rdma_path = (
        _VLLM_ROOT
        / "vllm/model_executor/layers/fused_moe/prepare_finalize/flashinfer_rdma.py"
    )
    tree = ast.parse(rdma_path.read_text())
    read_calls = (
        "environ.get",
        "environ.setdefault",
        "environ.pop",
        "getenv",
        "is_set",
    )
    reads: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr.isupper():
            base = node.value
            if isinstance(base, ast.Name) and base.id in ("envs", "_envs", "vllm_envs"):
                reads.add(node.attr)
        elif (
            isinstance(node, ast.Call)
            and ast.unparse(node.func).endswith(read_calls)
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            reads.add(node.args[0].value)
        elif (
            isinstance(node, ast.Subscript)
            and ast.unparse(node.value).endswith("environ")
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            reads.add(node.slice.value)

    # Ensure every newly added D26/D27 env var is read via AST, registered in
    # envs.py, declared in COMPILE_FACTORS, and no undeclared FLASHINFER_*
    # literal env read was introduced.
    new_vars = {
        "VLLM_FLASHINFER_RDMA_COMBINE_MICRO",
        "VLLM_FLASHINFER_RDMA_LSA_P2P",
        "VLLM_FLASHINFER_RDMA_LSA_FAST_COPY",
        "VLLM_FLASHINFER_RDMA_LSA_MAX_LOCAL_PEERS",
        "VLLM_FLASHINFER_RDMA_GIN",
    }
    assert new_vars <= reads
    assert new_vars <= set(envs_mod.environment_variables)
    assert new_vars <= set(cf_mod.COMPILE_FACTORS)
    assert not (new_vars & upstream)
    undeclared_flashinfer = {n for n in reads if n.startswith("FLASHINFER_")} - declared
    assert not undeclared_flashinfer
