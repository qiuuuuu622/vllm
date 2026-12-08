# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pin the engine's prompt block hashes that the Rust frontend reproduces.

The Rust frontend computes prompt block hashes itself (see
`rust/src/engine-core-client/src/prompt_block_hasher.rs`), and they must be
byte-identical to the engine's. Its unit tests check them against the vectors
in `VECTORS`; this test checks that the engine still produces those same
vectors, so a change to the engine's hashing fails here instead of silently
splitting the two apart.

If the change is intended, update the Rust hasher to match, then regenerate
the vectors by running this file directly:

    .venv/bin/python tests/v1/core/test_prompt_block_hash_vectors.py
"""

import json
import os
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import pytest
import regex as re

import vllm.v1.core.kv_cache_utils as kv_cache_utils
from vllm.lora.request import LoRARequest
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256, sha256_cbor, xxhash, xxhash_cbor
from vllm.v1.core.kv_cache_utils import (
    DEFAULT_NONE_HASH_SEED,
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test

REPO_ROOT = Path(__file__).resolve().parents[3]
VECTORS = (
    REPO_ROOT
    / "rust"
    / "src"
    / "engine-core-client"
    / "src"
    / "tests"
    / "prompt_block_hash_vectors.json"
)

HASH_FNS: dict[str, Callable[[Any], bytes]] = {
    "sha256": sha256,
    "sha256_cbor": sha256_cbor,
    "xxhash": xxhash,
    "xxhash_cbor": xxhash_cbor,
}

_XXHASH_ALGOS = frozenset({"xxhash", "xxhash_cbor"})


def _xxhash_available() -> bool:
    try:
        import xxhash as xxhash_mod
    except ImportError:
        return False
    return hasattr(xxhash_mod, "xxh3_128_digest")


# Token ids at every encoding-width boundary of both the pickle and CBOR
# encodings.
EDGE_TOKENS = [0, 1, 23, 24, 255, 256, 65535, 65536, 151_645, 0x7FFF_FFFF]


def _case_inputs() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    plain_prompts = [
        (16, EDGE_TOKENS * 3 + [7, 8]),
        (1, [0, 300, 70000]),
        (3, EDGE_TOKENS),
        (24, list(range(100, 150))),
        (300, [i * 7919 % 200_003 for i in range(650)]),
    ]
    extra_keys = [
        ("plain", None, None),
        ("lora", ("adapter-a", "/models/adapter-a"), None),
        ("salt", None, "tenant-1"),
        # Non-ASCII LoRA strings, and a salt long enough for pickle's 4-byte
        # string length.
        ("lora_salt", ("adapter-é", "/m/é"), "s" * 300),
    ]
    for hash_algo in HASH_FNS:
        for block_size, prompt in plain_prompts:
            cases.append(
                {
                    "name": f"plain_block_size_{block_size}",
                    "hash_algo": hash_algo,
                    "block_size": block_size,
                    "num_lookahead_tokens": 0,
                    "lora": None,
                    "cache_salt": None,
                    "prompt_token_ids": prompt,
                }
            )
        for num_lookahead_tokens in (0, 1, 3):
            for name, lora, cache_salt in extra_keys:
                cases.append(
                    {
                        "name": f"{name}_lookahead_{num_lookahead_tokens}",
                        "hash_algo": hash_algo,
                        "block_size": 5,
                        "num_lookahead_tokens": num_lookahead_tokens,
                        "lora": (
                            None if lora is None else {"name": lora[0], "path": lora[1]}
                        ),
                        "cache_salt": cache_salt,
                        "prompt_token_ids": EDGE_TOKENS * 3 + [7, 8],
                    }
                )
    return cases


def _engine_block_hashes(case: dict[str, Any]) -> list[str]:
    """The prompt block hashes of the engine's `Request` for this case."""
    lora = case["lora"]
    sampling_params = SamplingParams(max_tokens=17)
    sampling_params.update_from_generation_config({}, eos_token_id=100)
    request = Request(
        request_id="0",
        prompt_token_ids=case["prompt_token_ids"],
        sampling_params=sampling_params,
        pooling_params=None,
        lora_request=(
            None
            if lora is None
            else LoRARequest(
                lora_name=lora["name"], lora_int_id=1, lora_path=lora["path"]
            )
        ),
        cache_salt=case["cache_salt"],
        block_hasher=get_request_block_hasher(
            case["block_size"],
            HASH_FNS[case["hash_algo"]],
            case["num_lookahead_tokens"],
        ),
    )
    return [block_hash.hex() for block_hash in request.block_hashes]


def _engine_vectors(algos: Iterable[str] | None = None) -> dict[str, Any]:
    """Compute vectors for `algos` (or all `HASH_FNS`) using the fixed default
    NONE_HASH seed.

    For cryptographic hashes this matches an engine without PYTHONHASHSEED;
    for non-cryptographic hashes (`xxhash`, `xxhash_cbor`) setting
    PYTHONHASHSEED keeps NONE_HASH deterministic across runs.
    """
    selected = list(HASH_FNS if algos is None else algos)
    saved_seed = os.environ.get("PYTHONHASHSEED")
    os.environ["PYTHONHASHSEED"] = DEFAULT_NONE_HASH_SEED
    try:
        none_hashes: dict[str, str] = {}
        cases = []
        for hash_algo in selected:
            hash_fn = HASH_FNS[hash_algo]
            init_none_hash(hash_fn)
            none_hashes[hash_algo] = kv_cache_utils.NONE_HASH.hex()
            for case in _case_inputs():
                if case["hash_algo"] == hash_algo:
                    case["block_hashes"] = _engine_block_hashes(case)
                    cases.append(case)
    finally:
        if saved_seed is None:
            os.environ.pop("PYTHONHASHSEED", None)
        else:
            os.environ["PYTHONHASHSEED"] = saved_seed
    return {"none_hashes": none_hashes, "cases": cases}


def _format(vectors: dict[str, Any]) -> str:
    text = json.dumps(vectors, indent=2, ensure_ascii=False)
    # Keep each token id list on one line.
    text = re.sub(r"\[[\d,\s]+\]", lambda m: json.dumps(json.loads(m[0])), text)
    return text + "\n"


@pytest.mark.parametrize("hash_algo", list(HASH_FNS))
def test_engine_matches_frontend_prompt_block_hash_vectors(hash_algo: str):
    if hash_algo in _XXHASH_ALGOS and not _xxhash_available():
        pytest.skip(f"optional dependency 'xxhash' is not installed for {hash_algo}")
    assert VECTORS.is_file(), f"missing {VECTORS}"
    stored = json.loads(VECTORS.read_text())
    assert set(stored["none_hashes"]) == set(HASH_FNS)
    stored_for_algo = {
        "none_hashes": {hash_algo: stored["none_hashes"][hash_algo]},
        "cases": [case for case in stored["cases"] if case["hash_algo"] == hash_algo],
    }
    assert stored_for_algo == _engine_vectors([hash_algo]), (
        "The engine's prompt block hashes no longer match the vectors that the "
        "Rust frontend's hasher is tested against. Update "
        "rust/src/engine-core-client/src/prompt_block_hasher.rs to match, then "
        "regenerate the vectors with "
        "`.venv/bin/python tests/v1/core/test_prompt_block_hash_vectors.py`."
    )


if __name__ == "__main__":
    VECTORS.write_text(_format(_engine_vectors()))
    print(f"wrote {VECTORS}")
