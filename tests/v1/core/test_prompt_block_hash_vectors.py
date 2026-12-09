# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pin the engine's prompt block hashes that the Rust frontend reproduces.

The Rust frontend computes prompt block hashes itself (see
`rust/src/engine-core-client/src/prompt_block_hasher.rs`), and they must be
byte-identical to the engine's. Its unit tests check them against the vectors
in `VECTORS`; this test checks that the engine still produces those same
vectors, so a change to the engine's hashing fails here instead of silently
splitting the two apart.

Each vector is what the engine computes for a frontend's request: the request
takes the msgpack round trip to the engine, whose decoding decides which
strings pickle may memoize, and `get_request_block_hasher` chains its blocks
from the NONE_HASH that `init_none_hash` derives from the case's
PYTHONHASHSEED.

If the change is intended, update the Rust hasher to match, then regenerate
the vectors by running this file directly:

    .venv/bin/python tests/v1/core/test_prompt_block_hash_vectors.py
"""

import json
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import regex as re

import vllm.v1.core.kv_cache_utils as kv_cache_utils
from vllm.lora.request import LoRARequest
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256, sha256_cbor, xxhash, xxhash_cbor
from vllm.v1.core.kv_cache_utils import (
    DEFAULT_NONE_HASH_SEED,
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.request import Request
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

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
MM_TOKENS = list(range(100, 125))

# A PYTHONHASHSEED like the ones deployments set to share prefix caches across
# instances, which gives a NONE_HASH other than the default.
DEPLOYMENT_HASH_SEED = "0"


@dataclass(frozen=True)
class CaseInputs:
    """A request and the engine's prefix hash config, except the algorithm."""

    name: str
    block_size: int
    prompt_token_ids: list[int]
    num_lookahead_tokens: int = 0
    lora: tuple[str, str] | None = None
    cache_salt: str | None = None
    # `(identifier, offset, length)` per item, sorted by offset.
    mm_features: tuple[tuple[str, int, int], ...] = ()
    hash_seed: str = DEFAULT_NONE_HASH_SEED


def _mm_case_inputs() -> list[CaseInputs]:
    """Multimodal requests, mostly with blocks of 4 over `MM_TOKENS`."""

    def mm_case(
        name: str, *mm_features: tuple[str, int, int], **kwargs: Any
    ) -> CaseInputs:
        kwargs.setdefault("block_size", 4)
        kwargs.setdefault("prompt_token_ids", MM_TOKENS)
        return CaseInputs(name, mm_features=mm_features, **kwargs)

    lora_salt_images = (("uuid:img-1", 2, 10), ("content:img-2", 16, 4))
    return [
        mm_case("mm_single_image", ("uuid:img-a", 5, 2)),
        # Offsets 2, -2 and -6 in blocks 0-2.
        mm_case("mm_image_spans_blocks", ("uuid:img-a", 2, 10)),
        mm_case(
            "mm_images_on_block_boundaries",
            ("uuid:img-a", 4, 4),
            ("uuid:img-b", 12, 8),
        ),
        # The same prompt with another image in the same place.
        mm_case("mm_same_prefix_image_a", ("uuid:cat", 6, 8)),
        mm_case("mm_same_prefix_image_b", ("uuid:dog", 6, 8)),
        # Equal strings in one key, which the engine decodes into separate
        # objects that pickle writes out in full.
        mm_case(
            "mm_equal_strings",
            ("tenant-a", 1, 2),
            lora=("tenant-a", "/adapters/tenant-a"),
            cache_salt="tenant-a",
        ),
        # Over 255 UTF-8 bytes, for pickle's 4-byte string length.
        mm_case("mm_long_identifier", ("uuid:" + "图" * 100, 3, 2)),
        # Two items in block 0, where pickle memoizes the repeated "mm" tag.
        mm_case(
            "mm_two_images_one_block",
            ("uuid:first", 1, 2),
            ("uuid:second", 4, 3),
            block_size=8,
            prompt_token_ids=MM_TOKENS[:16],
        ),
        # Offsets down to -383, negative CBOR integers with 1- and 2-byte
        # arguments.
        mm_case(
            "mm_deep_negative_offsets",
            ("uuid:long-img", 1, 400),
            block_size=64,
            prompt_token_ids=list(range(448)),
        ),
        # Offset 280, over a 1-byte argument in either encoding.
        mm_case(
            "mm_large_offset",
            ("uuid:late-img", 280, 40),
            block_size=300,
            prompt_token_ids=list(range(600)),
        ),
        # Block 3's lookahead window covers all of image b, which continues
        # into block 4, so block 4 keys it again.
        mm_case(
            "mm_lookahead_rewind",
            ("uuid:img-a", 5, 6),
            ("uuid:img-b", 15, 3),
            num_lookahead_tokens=2,
        ),
        # Block 2's lookahead window overlaps both items.
        mm_case(
            "mm_lookahead_window_spans_two_images",
            ("uuid:img-a", 5, 6),
            ("uuid:img-b", 13, 3),
            num_lookahead_tokens=2,
        ),
        *(
            mm_case(
                f"mm_lora_salt_lookahead_{num_lookahead_tokens}",
                *lora_salt_images,
                num_lookahead_tokens=num_lookahead_tokens,
                lora=("adapter-1", "/models/a"),
                cache_salt="salt-1",
            )
            for num_lookahead_tokens in (0, 1, 3)
        ),
    ]


def _case_inputs() -> list[CaseInputs]:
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
    return [
        *(
            CaseInputs(f"plain_block_size_{block_size}", block_size, prompt)
            for block_size, prompt in plain_prompts
        ),
        *(
            CaseInputs(
                f"{name}_lookahead_{num_lookahead_tokens}",
                block_size=5,
                prompt_token_ids=EDGE_TOKENS * 3 + [7, 8],
                num_lookahead_tokens=num_lookahead_tokens,
                lora=lora,
                cache_salt=cache_salt,
            )
            for num_lookahead_tokens in (0, 1, 3)
            for name, lora, cache_salt in extra_keys
        ),
        *_mm_case_inputs(),
        CaseInputs(
            "seeded_none_hash",
            block_size=16,
            prompt_token_ids=EDGE_TOKENS * 3 + [7, 8],
            lora=("lora-r", "/p/r"),
            cache_salt="rand-salt",
            mm_features=(("uuid:seeded-img", 10, 12),),
            hash_seed=DEPLOYMENT_HASH_SEED,
        ),
    ]


def _init_none_hash(hash_fn: Callable[[Any], bytes], hash_seed: str) -> None:
    """Initialize NONE_HASH as an engine with PYTHONHASHSEED=`hash_seed`."""
    saved_seed = os.environ.get("PYTHONHASHSEED")
    os.environ["PYTHONHASHSEED"] = hash_seed
    try:
        init_none_hash(hash_fn)
    finally:
        if saved_seed is None:
            os.environ.pop("PYTHONHASHSEED", None)
        else:
            os.environ["PYTHONHASHSEED"] = saved_seed


def _engine_request(inputs: CaseInputs, hash_fn: Callable[[Any], bytes]) -> Request:
    """The engine's `Request` for `inputs`, decoded from msgpack as the engine
    decodes a frontend's request, so that equal strings are separate objects
    unless CPython shares them."""
    sampling_params = SamplingParams(max_tokens=17)
    sampling_params.update_from_generation_config({}, eos_token_id=100)
    request = EngineCoreRequest(
        request_id="0",
        prompt_token_ids=np.array(inputs.prompt_token_ids, dtype=np.int32),
        mm_features=[
            MultiModalFeatureSpec(
                data=None,
                modality="image",
                identifier=identifier,
                mm_position=PlaceholderRange(offset=offset, length=length),
            )
            for identifier, offset, length in inputs.mm_features
        ]
        or None,
        sampling_params=sampling_params,
        pooling_params=None,
        arrival_time=0.0,
        lora_request=(
            None
            if inputs.lora is None
            else LoRARequest(
                lora_name=inputs.lora[0], lora_int_id=1, lora_path=inputs.lora[1]
            )
        ),
        cache_salt=inputs.cache_salt,
        data_parallel_rank=None,
    )
    request = MsgpackDecoder(EngineCoreRequest).decode(MsgpackEncoder().encode(request))
    return Request.from_engine_core_request(
        request,
        get_request_block_hasher(
            inputs.block_size, hash_fn, inputs.num_lookahead_tokens
        ),
    )


def _engine_vector(hash_algo: str, inputs: CaseInputs) -> dict[str, Any]:
    """The prefix hash config the engine sends the frontend, the request and
    the engine's prompt block hashes for it."""
    hash_fn = HASH_FNS[hash_algo]
    _init_none_hash(hash_fn, inputs.hash_seed)
    request = _engine_request(inputs, hash_fn)
    return {
        "name": inputs.name,
        "hash_algo": hash_algo,
        "block_size": inputs.block_size,
        "num_lookahead_tokens": inputs.num_lookahead_tokens,
        "none_hash": kv_cache_utils.NONE_HASH.hex(),
        "lora": (
            None
            if inputs.lora is None
            else {"name": inputs.lora[0], "path": inputs.lora[1]}
        ),
        "cache_salt": inputs.cache_salt,
        "mm_features": [
            {"identifier": identifier, "offset": offset, "length": length}
            for identifier, offset, length in inputs.mm_features
        ],
        "prompt_token_ids": inputs.prompt_token_ids,
        "block_hashes": [block_hash.hex() for block_hash in request.block_hashes],
    }


def _engine_vectors(algos: Iterable[str]) -> dict[str, Any]:
    return {
        "cases": [
            _engine_vector(hash_algo, inputs)
            for hash_algo in algos
            for inputs in _case_inputs()
        ]
    }


def _format(vectors: dict[str, Any]) -> str:
    text = json.dumps(vectors, indent=2, ensure_ascii=False)
    # Keep each token id list, LoRA and multimodal item on one line.
    text = re.sub(
        r"\[[\d,\s]+\]|\{[^{}\[\]]*\}",
        lambda m: json.dumps(json.loads(m[0]), ensure_ascii=False),
        text,
    )
    return text + "\n"


@pytest.mark.parametrize("hash_algo", list(HASH_FNS))
def test_engine_matches_frontend_prompt_block_hash_vectors(hash_algo: str):
    if hash_algo in _XXHASH_ALGOS and not _xxhash_available():
        pytest.skip(f"optional dependency 'xxhash' is not installed for {hash_algo}")
    assert VECTORS.is_file(), f"missing {VECTORS}"
    stored = [
        case
        for case in json.loads(VECTORS.read_text())["cases"]
        if case["hash_algo"] == hash_algo
    ]
    assert stored == _engine_vectors([hash_algo])["cases"], (
        "The engine's prompt block hashes no longer match the vectors that the "
        "Rust frontend's hasher is tested against. Update "
        "rust/src/engine-core-client/src/prompt_block_hasher.rs to match, then "
        "regenerate the vectors with "
        "`.venv/bin/python tests/v1/core/test_prompt_block_hash_vectors.py`."
    )


if __name__ == "__main__":
    VECTORS.write_text(_format(_engine_vectors(HASH_FNS)))
    print(f"wrote {VECTORS}")
