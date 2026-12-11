# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Every env var the fork reads is declared a compile factor or not, and
`envs.compile_factors()` follows the declarations.

Reads are found statically: `envs.NAME`, `os.environ[...]`,
`os.environ.get/setdefault/pop(...)`, `os.getenv(...)` and `envs.is_set(...)`
with a literal name, anywhere in `vllm/`.
"""

import ast
from pathlib import Path

import vllm
from vllm import envs
from vllm.envs_compile_factors import COMPILE_FACTORS, NOT_COMPILE_FACTORS

PACKAGE = Path(vllm.__file__).resolve().parent
UPSTREAM_ENV_NAMES = frozenset(
    line.strip()
    for line in (Path(__file__).parent / "upstream_env_names.txt")
    .read_text()
    .splitlines()
    if line.strip() and not line.startswith("#")
)
_ENVS_MODULES = ("envs", "_envs", "vllm_envs")
_READ_CALLS = ("environ.get", "environ.setdefault", "environ.pop", "getenv", "is_set")


def _read_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Attribute) and node.attr.isupper():
        base = node.value
        if (isinstance(base, ast.Name) and base.id in _ENVS_MODULES) or (
            isinstance(base, ast.Attribute) and ast.unparse(base) == "vllm.envs"
        ):
            return node.attr
    if (
        isinstance(node, ast.Call)
        and ast.unparse(node.func).endswith(_READ_CALLS)
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    ):
        return node.args[0].value
    if (
        isinstance(node, ast.Subscript)
        and ast.unparse(node.value).endswith("environ")
        and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, str)
    ):
        return node.slice.value
    return None


def _env_reads() -> dict[str, set[str]]:
    reads: dict[str, set[str]] = {}
    for path in PACKAGE.rglob("*.py"):
        rel = path.relative_to(PACKAGE.parent).as_posix()
        if rel == "vllm/envs.py":
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if (name := _read_name(node)) is not None:
                reads.setdefault(name, set()).add(rel)
    return reads


def _fork_env_names() -> dict[str, set[str]]:
    reads = _env_reads()
    names = (set(envs.environment_variables) | reads.keys()) - UPSTREAM_ENV_NAMES
    return {name: reads.get(name, {"vllm/envs.py"}) for name in names}


def test_fork_env_reads_are_declared():
    declared = COMPILE_FACTORS.keys() | NOT_COMPILE_FACTORS.keys()
    missing = {
        name: sorted(files)
        for name, files in _fork_env_names().items()
        if name not in declared
    }
    assert not missing, (
        "Declare each env var in vllm/envs_compile_factors.py as a compile "
        "factor (it can change a compiled graph, a kernel or processed weights) "
        "or not, with the reason; if an upstream sync brought it in, add it to "
        f"tests/upstream_env_names.txt instead: {missing}"
    )


def test_declarations_name_read_env_vars():
    declared = COMPILE_FACTORS.keys() | NOT_COMPILE_FACTORS.keys()
    stale = sorted(declared - _fork_env_names().keys())
    assert not stale, f"Declared but no longer read in vllm/: {stale}"


def test_declarations_are_disjoint():
    assert not COMPILE_FACTORS.keys() & NOT_COMPILE_FACTORS.keys()


def test_compile_factors_follow_declarations(monkeypatch):
    for name in COMPILE_FACTORS.keys() - envs.environment_variables.keys():
        monkeypatch.setenv(name, "1")
    factors = envs.compile_factors()
    assert COMPILE_FACTORS.keys() <= factors.keys()
    assert not NOT_COMPILE_FACTORS.keys() & factors.keys()
    for name in COMPILE_FACTORS.keys() - envs.environment_variables.keys():
        assert factors[name] == "1"
