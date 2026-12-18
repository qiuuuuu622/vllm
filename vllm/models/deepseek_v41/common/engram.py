# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engram: n-gram hash lookups gated into the hyper-connection stream.

Port of the reference `inference/engram.py` + `Engram` /
`ParallelEngramEmbedding` from `inference/model.py` (DeepSeek V4.1
checkpoint layout). Engram modules live on the backbone layers listed in
`engram_layer_ids` only.

An n-gram at position `p` needs the token ids at `p-1..p-3` while vLLM
streams tokens chunk-by-chunk:

- `token_map`: token id -> compressed vocab id, built once from the
  model's tokenizer at init (deterministic; asserted against
  `engram_compressed_vocab_size`).
- `lookback_token_ids`: the ids just before each request's chunk start,
  which the runner reads from its device-resident token history.
"""

import ctypes
import hashlib
import json
import mmap
import os
import platform
import struct
import sys
import tempfile
import time
import weakref
import zlib
from collections.abc import Callable
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import BinaryIO, NamedTuple

import numpy as np
import torch
from torch import nn

import vllm.envs as envs
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import (
    VllmConfig,
    get_current_vllm_config,
    get_current_vllm_config_or_none,
)
from vllm.distributed import (
    get_dp_group,
    get_engram_dp_group,
    get_engram_dp_size,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    get_world_group,
    in_single_pp_stage,
    tensor_model_parallel_all_gather,
)
from vllm.distributed.device_communicators.shm_broadcast import (
    SHM_PATH,
    check_shm_free_space,
)
from vllm.distributed.parallel_state import (
    GroupCoordinator,
    get_node_count,
    in_the_same_node_as,
)
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.model_executor.utils import is_weights_pre_processed, set_weight_attrs
from vllm.models.deepseek_v41.common.ops.query_quant import (
    can_fuse_query_quant,
    mxfp8_scale_bytes,
    mxfp8_scale_offset,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.artifact_cache import DistributedArtifactCache
from vllm.utils.cpu_resource_utils import get_available_memory
from vllm.utils.host_memory import (
    collapse_huge_pages,
    huge_page_bytes,
    pin_tensor,
    unpin_tensor,
)
from vllm.utils.huge_page_mapping import (
    buffer_address,
    collapse_slice,
    huge_page_mapped_bytes,
    map_huge_page_aligned,
)
from vllm.utils.platform_utils import is_uva_available
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
from vllm.v1.worker.ubatch_utils import get_num_ubatches
from vllm.v1.worker.ubatching import (
    dbo_current_ubatch_id,
    dbo_current_ubatch_token_offset,
)

logger = init_logger(__name__)

# Per-rank token slot from which the Engram DP exchange switches from peer
# reads to all-to-all.
ENGRAM_A2A_MIN_SLOT = 128

# Cache value for tokens that take no part in an n-gram (image spans).
DEAD_ID = -1

# Most rows of a step that runs `Engram.wkv_row`; larger steps gather the heads
# into the replicated `wkv`. RTX PRO 6000 TP8 decode: the all-reduce of the
# 25600-wide output takes 26 us at 6 rows but 144-646 us at 24 rows (inside a
# C4 step, beside the host-table lookups), against 125 us for the replicated
# weight read plus a 27 us head gather.
ROW_PARALLEL_WKV_MAX_ROWS = 12


def _is_multinode_distributed() -> bool:
    """Return True when the active distributed world spans multiple physical nodes."""
    try:
        return get_node_count() > 1
    except AssertionError:
        return False


def _engram_lookup_thresholds(device: torch.device) -> tuple[int | None, int | None]:
    """Host lookup thresholds on `device`: the rows from which to sort, and the
    tokens (max over DP ranks) from which to run inline. None disables that path."""
    sort_min: int | None = None
    inline_min: int | None = None
    if current_platform.is_cuda() and current_platform.is_device_capability_family(
        100, device.index or 0
    ):
        # Measured on GB200.
        sort_min, inline_min = 36864, 4096
    elif current_platform.is_cuda() and current_platform.is_device_capability_family(
        120, device.index or 0
    ):
        # Measured on single-node RTX PRO 6000 SM120 with a 94 GiB /dev/shm
        # THP table: sorting from 8192 rows cuts lookup 11.6 -> 6.7 ms (-42%)
        # and reduces concurrent b12x persistent GEMM drag. On multi-node
        # SM120 (e.g. 3D EP24/EP28 sharing Root Complexes with 8x400G CX8
        # RDMA), keep the 32768 floor so mid-size boundary batches avoid extra
        # sort/DMA bursts alongside active RoCE combine traffic.
        sort_min = 32768 if _is_multinode_distributed() else 8192
        inline_min = None
    elif current_platform.is_rocm():
        # Measured on MI355X with a 94 GiB table: unsorted lookups from 49K rows
        # take 4x longer than sorted ones; never inline.
        sort_min, inline_min = 32768, None

    if (override := envs.VLLM_ENGRAM_SORT_MIN_ROWS) is not None:
        sort_min = override if override >= 0 else None
    return sort_min, inline_min


def _engram_lookup_launch_config(
    *,
    rows: int,
    num_sms: int,
    cpu_offload: bool,
    background: bool,
    prefetch_max_ctas: int | None = None,
) -> tuple[int, int, int]:
    """Return `(grid, block_r, num_warps)` for `_engram_lookup_kernel`.

    Background lookups from host-offloaded UVA tables saturate GPU L2 MSHRs
    and stall concurrent main-stream kernels when launched across half the SMs
    with 128-row tiles. Capping background host-table concurrency to a small
    persistent grid keeps PCIe reads near the Little's Law knee while leaving
    >90% of SMs and L2 MSHRs free for concurrent compute. On SM120, using
    `block_r=32, num_warps=8` at `cap=8` doubles in-flight PCIe MLP (128 ->
    256 rows) with zero extra SMs reserved.
    """
    half_sms = max(1, num_sms // 2)
    if background and cpu_offload:
        is_sm120 = (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
        )
        if prefetch_max_ctas is not None:
            cap = prefetch_max_ctas
        elif "VLLM_ENGRAM_PREFETCH_MAX_CTAS" not in os.environ and is_sm120:
            # Measured on RTX PRO 6000 SM120 with sorted 94 GiB /dev/shm lookup:
            # cap=8 cuts 4x b12x persistent GEMM drag +4.08 -> +1.69 ms (vs
            # +11.33 ms unsorted cap=16) and Cake Attention drag to +0.53 ms.
            cap = 8
        else:
            cap = envs.VLLM_ENGRAM_PREFETCH_MAX_CTAS
        if cap > 0:
            block_r_override = envs.VLLM_ENGRAM_PREFETCH_BLOCK_R
            has_explicit_block_r = block_r_override is not None and block_r_override > 0
            low_m_mlp = (
                not has_explicit_block_r and is_sm120 and envs.VLLM_ENGRAM_LOW_M_MLP_OPT
            )
            if has_explicit_block_r:
                block_r = block_r_override
            elif low_m_mlp and rows <= 256:
                # Ultra-low-M decode (e.g. C=1 rows=6..24): use block_r=1 for
                # rows<=16 (6 CTAs at rows=6 -> 6x PCIe UVA read MLP, 1 RTT)
                # and block_r=2 for 17<=rows<=32 (9..16 CTAs -> 1 RTT within
                # cap=16), keeping CTA occupancy <=16 to avoid L2 MSHR storms.
                if rows <= 16:
                    block_r = 1
                elif rows <= 32:
                    block_r = 2
                else:
                    block_r = 8
                if (
                    prefetch_max_ctas is None
                    and "VLLM_ENGRAM_PREFETCH_MAX_CTAS" not in os.environ
                ):
                    cap = max(cap, 16)
            elif low_m_mlp and rows <= 512:
                block_r = 16
            elif is_sm120 and not _is_multinode_distributed():
                # Single-node SM120 (TP8/EP8/5P-EP4): block_r=32, warps=8
                # doubles PCIe MLP without competing with inter-node RoCE DMA.
                block_r = 32
            else:
                block_r = 16
            max_grid = min(half_sms, cap)
            num_warps = 8 if block_r >= 32 else 4
            grid = min(max(0, triton.cdiv(rows, block_r)), max_grid)
            return grid, block_r, num_warps
    max_grid = half_sms if background else max(1, num_sms)
    block_r = 128 if rows >= 128 * max_grid else 16
    grid = min(triton.cdiv(rows, block_r), max_grid)
    num_warps = 8 if block_r == 128 else 4
    return grid, block_r, num_warps


def _is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin for n < 2**32 (avoids a sympy import)."""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d = n - 1
    r = 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in (2, 7, 61):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def find_next_prime(start: int, seen_primes: set[int]) -> int:
    """The smallest prime above `start` that has not been handed out yet."""
    candidate = start + 1
    while not _is_prime(candidate) or candidate in seen_primes:
        candidate += 1
    return candidate


def build_compressed_token_map(tokenizer) -> tuple[list[int], int]:
    """Map every token id onto a smaller id space where tokens that normalize
    alike collapse together.

    N-grams are hashed over these compressed ids, so " The", "the" and "THE"
    all hash the same way. The compressed size matters beyond bounds checking:
    every hash multiplier is derived from it.
    """
    from tokenizers import Regex, normalizers

    # A private-use char, so a token that is exactly one space survives
    # Strip() instead of collapsing to the empty string and merging with
    # unrelated tokens.
    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )

    # The raw Rust tokenizer, matching what training decodes with
    # (no clean_up_tokenization_spaces).
    backend = tokenizer.backend_tokenizer
    key_to_new: dict[str, int] = {}
    lookup = [0] * len(tokenizer)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            # A partial UTF-8 byte token: nothing to normalize, so key it
            # by its raw form.
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text

        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id

    return lookup, len(key_to_new)


def compute_hash_multipliers(
    layer_ids: tuple[int, ...], max_ngram_size: int, compressed_vocab_size: int
) -> torch.Tensor:
    """One multiplier per (layer, lookback), from a per-layer RNG so layers
    hash differently. Kept odd and bounded so `token_id * multiplier` cannot
    overflow int64.
    """
    max_long = np.iinfo(np.int64).max
    multiplier_bound = max(1, (max_long // compressed_vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * layer_id)
        values = generator.integers(
            low=0,
            high=multiplier_bound,
            size=(max_ngram_size,),
            dtype=np.int64,
        )
        rows.append(torch.tensor(values * 2 + 1))
    return torch.stack(rows)


class EngramLayout:
    """Bucket layout of the n-gram hash tables.

    A position is hashed as `max_ngram_size - 1` n-grams (2-gram .. max), each
    split over `n_heads` heads. Every (n-gram size, head) pair owns its own
    prime-sized bucket range in the layer's table; the primes are drawn in
    order and never reused, which keeps the ranges disjoint.
    """

    def __init__(self, config) -> None:
        self.layer_ids: tuple[int, ...] = tuple(config.engram_layer_ids)
        self.num_embeddings: tuple[int, ...] = tuple(config.engram_num_embeddings)
        self.max_ngram_size: int = config.engram_max_ngram_size
        self.n_heads: int = config.engram_n_heads
        self.head_dim: int = config.engram_head_dim
        self.compressed_vocab_size: int = config.engram_compressed_vocab_size
        self.pad_token_id: int = config.engram_pad_token_id
        assert len(self.layer_ids) == len(self.num_embeddings)

        quant = getattr(config, "quantization_config", None) or {}
        embed_quant = quant.get("engram_embed_quant", "fp8")
        if embed_quant not in ("fp8", "mxfp4"):
            raise ValueError(f"Unsupported engram_embed_quant {embed_quant!r}")
        for key, expected in (
            ("engram_embed_block_size", 32),
            ("engram_embed_scale_dtype", "ue8m0"),
        ):
            if quant.get(key, expected) != expected:
                raise ValueError(f"{key} must be {expected!r}")
        embed_layers = quant.get("engram_embed_layers", self.layer_ids)
        if set(embed_layers) != set(self.layer_ids):
            raise ValueError("engram_embed_layers must match engram_layer_ids")
        self.packed_fp4 = embed_quant == "mxfp4"
        self.row_bytes = self.head_dim // 2 if self.packed_fp4 else self.head_dim

        primes = []
        seen: set[int] = set()
        for _ in self.layer_ids:
            per_ngram = []
            for _ in range(self.max_ngram_size - 1):
                sizes, current = [], config.engram_vocab_size - 1
                for _ in range(self.n_heads):
                    current = find_next_prime(current, seen)
                    seen.add(current)
                    sizes.append(current)
                per_ngram.append(tuple(sizes))
            primes.append(tuple(per_ngram))
        self.primes: tuple[tuple[tuple[int, ...], ...], ...] = tuple(primes)
        self.n_hash_cols = (self.max_ngram_size - 1) * self.n_heads
        flat = [[p for per_ngram in layer for p in per_ngram] for layer in primes]
        offsets = [np.cumsum([0, *sizes[:-1]]) for sizes in flat]
        self.offsets = torch.tensor(np.array(offsets))  # [n_layers, n_hash_cols]

    @classmethod
    def from_config(cls, config) -> "EngramLayout | None":
        if not getattr(config, "engram_layer_ids", None):
            return None
        return cls(config)


# Keep request shapes out of the cache key so one warmed variant covers runtime batches.
@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "num_query_rows",
    ]
)
def _hash_ids_kernel(
    input_ids,
    token_map,
    dead_mask,
    positions,
    query_start_loc,
    multipliers,
    primes,
    offsets,
    lookback_token_ids,
    lookback_dead_mask,
    output,
    num_tokens,
    pad_id,
    input_stride,
    mask_stride,
    position_stride,
    query_stride,
    num_query_rows,
    MAX_NGRAM: tl.constexpr,
    num_heads,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
    dead_id,
    lookback_depth,
    lookback_row_stride,
    lookback_col_stride,
    lookback_mask_row_stride,
    lookback_mask_col_stride,
):
    token = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    layer = tl.program_id(1)
    num_layers = tl.num_programs(1)
    valid = token < num_tokens
    # Upper bound in query_start_loc[1:], including repeated padding boundaries.
    lo = tl.full((BLOCK_T,), 0, tl.int32)
    hi = tl.full((BLOCK_T,), num_query_rows, tl.int32)
    while tl.sum((lo < hi).to(tl.int32), 0) > 0:
        mid = (lo + hi) // 2
        end = tl.load(
            query_start_loc + (mid + 1) * query_stride,
            lo < hi,
            other=0,
        )
        right = token >= end
        active = lo < hi
        lo = tl.where(active & right, mid + 1, lo)
        hi = tl.where(active & ~right, mid, hi)
    req = tl.minimum(lo, num_query_rows - 1).to(tl.int64)
    chunk_idx = tl.load(query_start_loc + req * query_stride)
    chunk_idx = tl.minimum(chunk_idx, num_tokens - 1).to(tl.int64)
    chunk_start = tl.load(positions + chunk_idx * position_stride)
    position = tl.load(positions + token * position_stride, valid, other=0).to(tl.int64)
    head = tl.arange(0, BLOCK_H)
    blocked = tl.full((BLOCK_T,), False, tl.int1)
    rolling = tl.full((BLOCK_T,), 0, tl.int64)
    for shift in tl.static_range(MAX_NGRAM):
        lookback = position - shift
        in_batch = lookback >= chunk_start
        batch_idx = tl.maximum(token - shift, 0)
        batch_token = tl.load(
            input_ids + batch_idx * input_stride, valid & in_batch, other=0
        )
        batch_source = tl.load(token_map + batch_token, valid & in_batch, other=0)
        batch_dead = tl.load(
            dead_mask + batch_idx * mask_stride, valid & in_batch, other=False
        )
        batch_source = tl.where(batch_dead, dead_id, batch_source)

        col = chunk_start - 1 - lookback
        in_window = valid & ~in_batch & (col >= 0) & (col < lookback_depth)
        col = tl.minimum(tl.maximum(col, 0), lookback_depth - 1)
        window_token = tl.load(
            lookback_token_ids + req * lookback_row_stride + col * lookback_col_stride,
            in_window,
            other=-1,
        )
        known = in_window & (window_token >= 0)
        window_source = tl.load(token_map + window_token, known, other=0)
        window_dead = tl.load(
            lookback_dead_mask
            + req * lookback_mask_row_stride
            + col * lookback_mask_col_stride,
            known,
            other=False,
        )
        window_source = tl.where(window_dead, dead_id, window_source)

        source = tl.where(
            in_batch, batch_source, tl.where(known, window_source, pad_id)
        ).to(tl.int64)
        blocked |= (lookback < 0) | (source == dead_id)
        value = tl.where(blocked, pad_id, source)
        multiplier = tl.load(multipliers + layer * MAX_NGRAM + shift)
        rolling ^= value * multiplier
        if shift > 0:
            col = (shift - 1) * num_heads + head
            param_offset = layer * (MAX_NGRAM - 1) * num_heads + col
            prime = tl.load(primes + param_offset, head < num_heads, other=1)
            offset = tl.load(offsets + param_offset, head < num_heads, other=0)
            hashed = rolling[:, None] % prime[None, :] + offset[None, :]
            out_offset = (token.to(tl.int64) * num_layers + layer)[:, None] * (
                (MAX_NGRAM - 1) * num_heads
            ) + col[None, :]
            tl.store(output + out_offset, hashed, valid[:, None] & (head < num_heads))


_ENGRAM_TOKEN_MAP_MAGIC = b"ENGRMAP1"
_ENGRAM_TOKEN_MAP_CACHE_VERSION = 1
_ENGRAM_TOKEN_MAP_HEADER_FMT = "<8sIIII"
_ENGRAM_TOKEN_MAP_HEADER_SIZE = struct.calcsize(_ENGRAM_TOKEN_MAP_HEADER_FMT)
_TOKENIZER_CACHE_FILENAMES = frozenset(
    {
        "added_tokens.json",
        "chat_template.json",
        "config.json",
        "merges.txt",
        "sentencepiece.bpe.model",
        "special_tokens_map.json",
        "spiece.model",
        "tiktoken.model",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "vocab.json",
        "vocab.txt",
    }
)
_TOKENIZER_CACHE_IGNORE_SUFFIXES = (
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".ckpt",
)


def _engram_token_map_cache_path(model_config) -> Path | None:
    """Stat-validated cache path for a local tokenizer directory, or None."""
    tokenizer_path = getattr(model_config, "tokenizer", None)
    if not isinstance(tokenizer_path, (str, os.PathLike)):
        return None
    tokenizer_dir = os.fspath(tokenizer_path)
    if not os.path.isdir(tokenizer_dir):
        return None

    trust_remote_code = bool(getattr(model_config, "trust_remote_code", False))
    file_stats: list[tuple[str, int, int]] = []
    try:
        with os.scandir(tokenizer_dir) as entries:
            for entry in entries:
                name = entry.name
                lower = name.lower()
                if lower.endswith(_TOKENIZER_CACHE_IGNORE_SUFFIXES):
                    continue
                is_tokenizer_file = (
                    name in _TOKENIZER_CACHE_FILENAMES
                    or any(k in lower for k in ("tokenizer", "vocab", "merges"))
                    or (trust_remote_code and lower.endswith(".py"))
                )
                if not is_tokenizer_file:
                    continue
                if not entry.is_file(follow_symlinks=True):
                    continue
                st = entry.stat(follow_symlinks=True)
                file_stats.append((name, st.st_size, st.st_mtime_ns))
    except OSError:
        return None

    if not file_stats:
        return None
    file_stats.sort()
    payload = {
        "schema_version": _ENGRAM_TOKEN_MAP_CACHE_VERSION,
        "tokenizer_dir": os.path.realpath(tokenizer_dir),
        "revision": getattr(model_config, "revision", None),
        "trust_remote_code": trust_remote_code,
        "files": file_stats,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:32]
    return Path(envs.VLLM_CACHE_ROOT) / "engram_token_map" / f"{digest}.bin"


def _encode_engram_token_map(
    token_map: list[int] | np.ndarray, vocab_size: int
) -> bytes:
    arr = np.asarray(token_map, dtype="<i4")
    if arr.ndim != 1:
        raise ValueError(f"Expected 1-D engram token map, got shape {arr.shape}")
    body = arr.tobytes()
    header = struct.pack(
        _ENGRAM_TOKEN_MAP_HEADER_FMT,
        _ENGRAM_TOKEN_MAP_MAGIC,
        _ENGRAM_TOKEN_MAP_CACHE_VERSION,
        vocab_size,
        arr.size,
        zlib.crc32(body) & 0xFFFFFFFF,
    )
    return header + body


def _decode_engram_token_map(raw: bytes) -> tuple[np.ndarray, int] | None:
    if len(raw) < _ENGRAM_TOKEN_MAP_HEADER_SIZE:
        return None
    magic, version, vocab_size, num_tokens, expected_crc = struct.unpack(
        _ENGRAM_TOKEN_MAP_HEADER_FMT, raw[:_ENGRAM_TOKEN_MAP_HEADER_SIZE]
    )
    if magic != _ENGRAM_TOKEN_MAP_MAGIC or version != _ENGRAM_TOKEN_MAP_CACHE_VERSION:
        return None
    body = raw[_ENGRAM_TOKEN_MAP_HEADER_SIZE:]
    if len(body) != num_tokens * 4:
        return None
    if (zlib.crc32(body) & 0xFFFFFFFF) != expected_crc:
        return None
    arr = np.frombuffer(body, dtype="<i4").astype(np.int32, copy=True)
    return arr, int(vocab_size)


def _build_engram_token_map(model_config) -> tuple[np.ndarray, int]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_config.tokenizer,
        trust_remote_code=model_config.trust_remote_code,
        revision=model_config.revision,
    )
    token_map, vocab_size = build_compressed_token_map(tokenizer)
    return np.asarray(token_map, dtype=np.int32), vocab_size


def _get_engram_token_map_broadcast_group() -> GroupCoordinator | None:
    """Return a distributed group whose members all enter `NgramHashState.__init__`.

    Under PP=1 every rank in the world group owns the engram layers; under PP>1
    only stages owning an engram layer instantiate `NgramHashState`, so narrow
    the collective to the TP group (confined to one pipeline stage).
    """
    if not torch.distributed.is_initialized():
        return None
    use_tp = False
    with suppress(AssertionError):
        pp = get_pp_group()
        use_tp = pp.world_size > 1 or in_single_pp_stage()
    group: GroupCoordinator | None = None
    if use_tp:
        with suppress(AssertionError):
            group = get_tp_group()
    else:
        with suppress(AssertionError):
            group = get_world_group()
        if group is None:
            with suppress(AssertionError):
                group = get_tp_group()
    if group is None or group.world_size <= 1:
        return None
    return group


def _load_or_build_engram_token_map(
    model_config,
) -> tuple[np.ndarray, int, bool]:
    cache_path = _engram_token_map_cache_path(model_config)
    cache = DistributedArtifactCache(
        cache_path.parent if cache_path is not None else None,
        suffix=cache_path.suffix if cache_path is not None else ".bin",
    )
    (token_map, vocab_size), from_cache = cache.get_or_build(
        cache_path.stem if cache_path is not None else None,
        build_fn=lambda: _build_engram_token_map(model_config),
        decode_fn=_decode_engram_token_map,
        encode_fn=lambda item: _encode_engram_token_map(item[0], item[1]),
        dist_group=_get_engram_token_map_broadcast_group(),
    )
    return token_map, vocab_size, from_cache


class NgramHashState(nn.Module):
    """Maps each position to the hash ids of the n-grams ending there.

    Stateless: the runner supplies every lookback token id.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        layout: EngramLayout,
        swa_cache_module: nn.Module,
    ) -> None:
        super().__init__()
        self.layout = layout
        self.swa_cache_module = swa_cache_module
        self.lookback_depth: int = layout.max_ngram_size - 1

        model_config = vllm_config.model_config
        token_map, vocab_size, from_cache = _load_or_build_engram_token_map(
            model_config
        )
        if vocab_size != layout.compressed_vocab_size:
            raise ValueError(
                f"Compressed vocab size mismatch: built {vocab_size} from the "
                f"tokenizer, config expects {layout.compressed_vocab_size}; "
                "every hash multiplier derives from it, so the engram tables "
                "would be silently rehashed."
            )
        self.pad_id = int(token_map[layout.pad_token_id])
        multipliers = compute_hash_multipliers(
            layout.layer_ids, layout.max_ngram_size, vocab_size
        )
        self.register_buffer(
            "token_map", torch.tensor(token_map, dtype=torch.int32), persistent=False
        )
        self.register_buffer("primes", torch.tensor(layout.primes), persistent=False)
        self.register_buffer("offsets", layout.offsets, persistent=False)
        self.register_buffer("multipliers", multipliers, persistent=False)
        logger.info(
            "%s engram token map (%d -> %d ids) for layers %s",
            "Loaded cached" if from_cache else "Built",
            len(token_map),
            vocab_size,
            layout.layer_ids,
        )

    def ensure_cache(self) -> bool:
        """Return False while the KV cache is unbound (profile run); the caller
        skips engram hashing then."""
        return self.swa_cache_module.kv_cache.numel() > 0

    def dummy_hashes(
        self, input_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Participate in DP lookups without valid rows."""
        num_tokens = input_ids.shape[0]
        num_layers, max_ngram = self.multipliers.shape
        num_heads = self.primes.shape[-1]
        hashes = input_ids.new_full(
            (num_tokens, num_layers, (max_ngram - 1) * num_heads),
            DEAD_ID,
            dtype=torch.int32,
        )
        keep = torch.zeros(num_tokens, dtype=torch.bool, device=input_ids.device)
        return hashes, keep

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        query_start_loc: torch.Tensor,
        dead_mask: torch.Tensor,
        lookback_token_ids: torch.Tensor,
        lookback_dead_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute [tokens, layers, hash columns] int32 n-gram hashes.

        History comes from the current chunk, then the runner's lookback
        window.
        """
        num_tokens = input_ids.shape[0]
        num_layers, max_ngram = self.multipliers.shape
        num_heads = self.primes.shape[-1]
        output = input_ids.new_empty(
            (num_tokens, num_layers, (max_ngram - 1) * num_heads), dtype=torch.int32
        )
        if num_tokens == 0:
            return output
        _hash_ids_kernel[(triton.cdiv(num_tokens, 32), num_layers)](
            input_ids,
            self.token_map,
            dead_mask,
            positions,
            query_start_loc,
            self.multipliers,
            self.primes,
            self.offsets,
            lookback_token_ids,
            lookback_dead_mask,
            output,
            num_tokens,
            self.pad_id,
            input_stride=input_ids.stride(0),
            mask_stride=dead_mask.stride(0),
            position_stride=positions.stride(0),
            query_stride=query_start_loc.stride(0),
            num_query_rows=query_start_loc.numel() - 1,
            MAX_NGRAM=max_ngram,
            num_heads=num_heads,
            BLOCK_T=32,
            BLOCK_H=triton.next_power_of_2(num_heads),
            dead_id=DEAD_ID,
            lookback_depth=lookback_token_ids.shape[1],
            lookback_row_stride=lookback_token_ids.stride(0),
            lookback_col_stride=lookback_token_ids.stride(1),
            lookback_mask_row_stride=lookback_dead_mask.stride(0),
            lookback_mask_col_stride=lookback_dead_mask.stride(1),
            num_warps=4,
        )
        return output


def _engram_head_shard_weight_loader(
    param: torch.nn.Parameter,
    loaded_weight: torch.Tensor,
    *,
    max_copy_bytes: int | None = None,
) -> None:
    """Load this rank's complete head buckets. ue8m0 scales arrive as
    float8_e8m0fnu; keep the raw bytes (the param stores uint8)."""
    part_rows = param.shape[0]
    if loaded_weight.dtype == torch.float8_e8m0fnu:
        loaded_weight = loaded_weight.view(torch.uint8)
    shard = loaded_weight.narrow(0, param.engram_vocab_start, part_rows)
    assert shard.shape == param.shape, (
        f"engram shard {tuple(shard.shape)} does not fit param {tuple(param.shape)}"
    )
    if (
        max_copy_bytes is not None
        and param.is_cuda
        and not param.is_contiguous()
        and shard.device.type == "cpu"
    ):
        # PyTorch may stage CPU-to-strided-CUDA copies in device memory.
        rows = max(1, max_copy_bytes // (param.shape[1] * param.element_size()))
        for first in range(0, part_rows, rows):
            part = slice(first, first + rows)
            param.data[part].copy_(shard[part])
    else:
        param.data.copy_(shard)


# Branching on SORTED at runtime intermittently crashes Triton 3.8's
# RemoveLayoutConversions.
# TODO: Remove the 3.8 check once Triton ships
# https://github.com/triton-lang/triton/pull/10706.
_SORTED_IS_CONSTEXPR = tl.constexpr(
    triton.__version__.startswith("3.8") and current_platform.is_rocm()
)


@triton.jit
def _triton_load_table_rows(ptr, mask, other, EVICT_FIRST: tl.constexpr):
    if EVICT_FIRST:
        return tl.load(ptr, mask=mask, other=other, eviction_policy="evict_first")
    return tl.load(ptr, mask=mask, other=other)


@triton.jit(
    do_not_specialize=[
        "vocab_start",
        "vocab_end",
        "num_rows",
        "ids_stride_t",
        "ids_stride_h",
        "GRID",
        *(() if _SORTED_IS_CONSTEXPR else ("SORTED",)),
    ]
)
def _engram_lookup_kernel(
    weight,
    scales,
    ids,
    sorted_dst,
    out,
    vocab_start,
    vocab_end,
    num_rows,
    ids_stride_t,
    ids_stride_h,
    HEAD_START: tl.constexpr,
    LOCAL_HEADS: tl.constexpr,
    TOTAL_HEADS: tl.constexpr,
    DIM: tl.constexpr,
    QUANT_BLOCK: tl.constexpr,
    BLOCK_R: tl.constexpr,
    GRID,
    SORTED: tl.constexpr if _SORTED_IS_CONSTEXPR else None,  # type: ignore[valid-type]
    PACKED: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    PEER_ROWS: tl.constexpr = 0,
    WORD: tl.constexpr = tl.uint8,
    PACKED_FP4: tl.constexpr = False,
    SOFTWARE_FP8: tl.constexpr = False,
    EVICT_FIRST: tl.constexpr = False,
    HOIST_SCALES: tl.constexpr = True,
):
    """Gather FP8 or MXFP4 rows as dequantized BF16, or FP8 rows as packed
    values/scales (copied WORD at a time).

    Only this rank's heads are read; padded heads write zeros for all-gather.
    `weight`/`scales` may address pinned host memory through UVA. If SORTED,
    `ids` holds rows relative to vocab_start in table order and `sorted_dst`
    their output rows. SOFTWARE_FP8 (GPUs below SM89, which Triton gives no
    FP8 type): `weight` holds the E4M3 bytes as uint8 and they are decoded
    with integer operations, which is exact. EVICT_FIRST marks streaming table
    reads from host memory so random lookup rows avoid thrashing GPU L2.
    """
    cols = tl.arange(0, DIM)
    NUM_SCALES: tl.constexpr = DIM // QUANT_BLOCK
    scale_idx = tl.arange(0, NUM_SCALES)
    for base in tl.range(tl.program_id(0) * BLOCK_R, num_rows, GRID * BLOCK_R):
        rows = base + tl.arange(0, BLOCK_R)
        valid = rows < num_rows
        if SORTED:
            local = tl.load(ids + rows, mask=valid, other=-1).to(tl.int64)
            dst = tl.load(sorted_dst + rows, mask=valid, other=0).to(tl.int32)
            owned = (local >= 0) & (local < vocab_end - vocab_start)
        else:
            head = HEAD_START + rows % LOCAL_HEADS
            token = (rows // LOCAL_HEADS).to(tl.int64)
            index = tl.load(
                ids + token * ids_stride_t + head * ids_stride_h,
                mask=valid & (head < TOTAL_HEADS),
                other=-1,
            ).to(tl.int64)
            dst = rows
            owned = valid & (head < TOTAL_HEADS)
            owned &= (index >= vocab_start) & (index < vocab_end)
            local = index - vocab_start
        local = tl.where(owned, local, 0)
        ROW_BYTES: tl.constexpr = DIM // 2 if PACKED_FP4 else DIM
        if PEER_ROWS:
            # `weight` holds each rank's buffer: PEER_ROWS rows, then scales.
            owner = local // PEER_ROWS
            peer = tl.load(weight + owner, mask=owned, other=0)
            local -= owner * PEER_ROWS
            if PACKED_FP4 or SOFTWARE_FP8:
                row_weight = peer.to(tl.pointer_type(tl.uint8))
            else:
                row_weight = peer.to(tl.pointer_type(tl.float8e4nv))
            row_scales = (peer + PEER_ROWS * ROW_BYTES).to(tl.pointer_type(tl.uint8))
        else:
            row_weight, row_scales = weight, scales
        row_weight += local * ROW_BYTES
        row_scales += local * NUM_SCALES
        if PACKED:
            # Copy values and scales WORD at a time: one memory request a word.
            word_bytes: tl.constexpr = WORD.primitive_bitwidth // 8
            value_words = tl.arange(0, DIM // word_bytes)
            scale_words = tl.arange(0, NUM_SCALES // word_bytes)
            width: tl.constexpr = DIM + NUM_SCALES
            dst = dst.to(tl.int64)
            dst = dst // LOCAL_HEADS * OUT_STRIDE + dst % LOCAL_HEADS * width
            out_row = (out + dst).to(tl.pointer_type(WORD))
            # Load both first: a load after a store waits out its round trip.
            values = _triton_load_table_rows(
                row_weight.to(tl.pointer_type(WORD))[:, None] + value_words[None, :],
                owned[:, None],
                0,
                EVICT_FIRST,
            )
            scale = _triton_load_table_rows(
                row_scales.to(tl.pointer_type(WORD))[:, None] + scale_words[None, :],
                owned[:, None],
                0,
                EVICT_FIRST,
            )
            tl.store(
                out_row[:, None] + value_words[None, :], values, mask=valid[:, None]
            )
            out_row += DIM // word_bytes
            tl.store(
                out_row[:, None] + scale_words[None, :], scale, mask=valid[:, None]
            )
        else:
            if HOIST_SCALES:
                # Single-node UVA path: issue BOTH row_weight and row_scales
                # loads BEFORE decoding `values` so both host reads overlap in
                # one round-trip. Disabled on multi-node RDMA hosts where the
                # doubled PCIe burst collides with concurrent RoCE combine DMA.
                scale = _triton_load_table_rows(
                    row_scales[:, None] + scale_idx[None, :],
                    owned[:, None],
                    0,
                    EVICT_FIRST,
                )
            if PACKED_FP4:
                # Even column in the low nibble. Load each packed byte once
                # with coalesced vector reads, then interleave nibbles.
                packed_cols = tl.arange(0, DIM // 2)
                packed_byte = _triton_load_table_rows(
                    row_weight[:, None] + packed_cols[None, :],
                    owned[:, None],
                    0,
                    EVICT_FIRST,
                ).to(tl.int32)
                nib = tl.interleave(packed_byte & 0xF, (packed_byte >> 4) & 0xF)
                e = (nib & 0x7) >> 1
                m = (nib & 0x1).to(tl.float32)
                pow2 = ((e - 2 + 127) << 23).to(tl.float32, bitcast=True)
                mag = tl.where(e == 0, m * 0.5, (2.0 + m) * pow2)
                decoded = tl.where((nib & 0x8) != 0, -mag, mag)
            else:
                values = _triton_load_table_rows(
                    row_weight[:, None] + cols[None, :],
                    owned[:, None],
                    0.0,
                    EVICT_FIRST,
                )
                if SOFTWARE_FP8:
                    # E4M3: a normal code's exponent and mantissa shift into the
                    # fp32 fields (bias 7 -> 127); a subnormal code is m * 2^-9.
                    code = values.to(tl.int32)
                    magnitude = code & 0x7F
                    normal = ((magnitude << 20) + (120 << 23)).to(
                        tl.float32, bitcast=True
                    )
                    subnormal = (magnitude & 7).to(tl.float32) * 0.001953125
                    decoded = tl.where(magnitude < 8, subnormal, normal)
                    decoded = tl.where((code & 0x80) != 0, -decoded, decoded)
                else:
                    decoded = values.to(tl.float32)
            if not HOIST_SCALES:
                # Load each block scale once (contiguous vector load) and
                # broadcast in registers instead of repeating scalar loads.
                scale = _triton_load_table_rows(
                    row_scales[:, None] + scale_idx[None, :],
                    owned[:, None],
                    0,
                    EVICT_FIRST,
                )
            # ue8m0 is a power of two, so its byte *is* the fp32 exponent field.
            scale = (scale.to(tl.int32) << 23).to(tl.float32, bitcast=True)
            scaled = tl.reshape(
                tl.reshape(decoded, (BLOCK_R, NUM_SCALES, QUANT_BLOCK))
                * scale[:, :, None],
                (BLOCK_R, DIM),
            )
            tl.store(
                out + dst[:, None] * DIM + cols[None, :],
                scaled.to(tl.bfloat16),
                mask=valid[:, None],
            )


def engram_head_shard_rank() -> int:
    """This rank's slot among the hash-head shards of one engram table.

    TP-major, so the shards a DP gather brings in are contiguous heads and
    the following TP gather completes the head order.
    """
    dp_group = get_engram_dp_group()
    dp_size = dp_group.world_size if dp_group is not None else 1
    dp_rank = dp_group.rank_in_group if dp_group is not None else 0
    return get_tensor_model_parallel_rank() * dp_size + dp_rank


def engram_gathered_num_tokens() -> int:
    """Per-replica token slot for the node-local Engram DP group."""
    dp_metadata = get_forward_context().dp_metadata
    if dp_metadata is None:
        raise RuntimeError("a DP-shared engram table needs DP token metadata")
    group = get_engram_dp_group()
    assert group is not None
    # Engram groups are contiguous slices of the full DP group.
    start = get_dp_group().rank_in_group - group.rank_in_group
    return int(
        dp_metadata.num_tokens_across_dp_cpu[start : start + group.world_size].max()
    )


def gather_engram_hashes(
    hash_ids: torch.Tensor, *, dp_shared_memory: bool = False
) -> torch.Tensor:
    """Collect the n-gram ids of every DP replica sharing one table.

    Replicas are padded to a common token slot, so the gathered shape is
    static under CUDA graph capture (where DP already pads alike).
    """
    dp_group = get_engram_dp_group()
    if dp_group is None or dp_shared_memory:
        return hash_ids
    slot = engram_gathered_num_tokens()
    if hash_ids.shape[0] > slot:
        raise ValueError("Engram token count exceeds the DP token slot")
    if hash_ids.shape[0] < slot:
        pad = hash_ids.new_full(
            (slot - hash_ids.shape[0], *hash_ids.shape[1:]), DEAD_ID
        )
        hash_ids = torch.cat((hash_ids, pad))
    return dp_group.all_gather(hash_ids, dim=0)


def describe_error(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


def gather_errors(group: GroupCoordinator, error: str | None) -> str:
    """Each rank's error, joined; empty if every rank succeeded."""
    errors: list[str | None] = [None] * group.world_size
    torch.distributed.all_gather_object(errors, error, group=group.cpu_group)
    return "; ".join(
        f"EDP rank {rank}: {error}" for rank, error in enumerate(errors) if error
    )


def _shm_shortfall(num_bytes: int) -> str | None:
    """Why /dev/shm cannot hold a table of this size, or None if it can."""
    if not os.path.isdir(SHM_PATH):
        return f"{SHM_PATH} is not mounted"
    try:
        check_shm_free_space(num_bytes, allocation_name="Engram tables")
    except Exception as exc:
        return describe_error(exc)
    # tmpfs pages beyond available host memory are faulted in by the OOM killer.
    available = get_available_memory()
    if num_bytes > available:
        return (
            f"{num_bytes / 2**30:.1f} GiB exceeds the "
            f"{available / 2**30:.1f} GiB of available host memory"
        )
    return None


def _allow_any_numa_node(address: int, num_bytes: int) -> None:
    """Let a mapping's pages spill to any NUMA node despite --numa-bind.

    mbind(MPOL_LOCAL) overrides the task's membind for this range: pages still
    go to the faulting CPU's node first, then to any other node.
    """
    sys_mbind = {"aarch64": 235, "x86_64": 237}.get(platform.machine())
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    if sys_mbind is None or libc.syscall(
        ctypes.c_long(sys_mbind),
        ctypes.c_void_p(address),
        ctypes.c_ulong(num_bytes),
        ctypes.c_int(4),  # MPOL_LOCAL
        None,
        ctypes.c_ulong(0),
        ctypes.c_uint(0),
    ):
        logger.warning_once(
            "Engram mbind(MPOL_LOCAL) failed; /dev/shm tables follow the "
            "process memory policy: %s",
            os.strerror(ctypes.get_errno()),
        )


def _parse_numa_maps_nodes(
    address: int, numa_maps_path: str = "/proc/self/numa_maps"
) -> dict[int, int]:
    """Parse per-NUMA page counts for the VMA at `address` from numa_maps."""
    if sys.platform != "linux" and numa_maps_path == "/proc/self/numa_maps":
        return {}
    target = f"{address:x}".lstrip("0") or "0"
    try:
        with open(numa_maps_path) as f:
            for line in f:
                parts = line.split()
                if parts and (parts[0].lstrip("0") or "0") == target:
                    nodes: dict[int, int] = {}
                    for token in parts[2:]:
                        if token.startswith("N") and "=" in token:
                            node_str, count_str = token[1:].split("=", 1)
                            if node_str.isdigit() and count_str.isdigit():
                                nodes[int(node_str)] = int(count_str)
                    return nodes
    except OSError:
        return {}
    return {}


def _current_device_numa_node() -> int | None:
    """Return the current GPU's host NUMA node, or None if unavailable."""
    try:
        nodes = current_platform.get_all_device_numa_nodes()
        if nodes is not None:
            idx = torch.accelerator.current_device_index()
            if 0 <= idx < len(nodes) and nodes[idx] >= 0:
                return int(nodes[idx])
    except Exception:
        pass
    return None


def _format_numa_distribution(
    nodes: dict[int, int], local_numa: int | None = None
) -> str:
    """Format per-NUMA page percentages and cross-NUMA ratio."""
    total = sum(nodes.values())
    if total <= 0:
        return ""
    dist = " ".join(
        f"N{nid}={100.0 * count / total:.1f}%" for nid, count in sorted(nodes.items())
    )
    if local_numa is not None:
        cross = total - nodes.get(local_numa, 0)
        return f"{dist}, local=N{local_numa}, cross-NUMA={100.0 * cross / total:.1f}%"
    return dist


def _bind_numa_node(address: int, num_bytes: int, numa_node: int) -> None:
    """Prefer `numa_node` for pages faulted into a shared mapping.

    Uses `mbind(MPOL_PREFERRED, nodemask={numa_node})` so pages faulted during
    THP collapse or CUDA registration land on the GPU's local NUMA socket even
    without `--numa-bind`, while avoiding hard OOM-kills if that socket runs
    tight on memory.
    """
    if numa_node < 0:
        return
    sys_mbind = {"aarch64": 235, "x86_64": 237}.get(platform.machine())
    if sys_mbind is None:
        return
    bits_per_ulong = ctypes.sizeof(ctypes.c_ulong) * 8
    num_words = (numa_node // bits_per_ulong) + 1
    nodemask = (ctypes.c_ulong * num_words)()
    nodemask[numa_node // bits_per_ulong] = 1 << (numa_node % bits_per_ulong)
    # Linux mbind evaluates (maxnode - 1) bits from nodemask.
    maxnode = numa_node + 2
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    if libc.syscall(
        ctypes.c_long(sys_mbind),
        ctypes.c_void_p(address),
        ctypes.c_ulong(num_bytes),
        ctypes.c_int(1),  # MPOL_PREFERRED
        nodemask,
        ctypes.c_ulong(maxnode),
        ctypes.c_uint(0),
    ):
        logger.warning_once(
            "Engram mbind(MPOL_PREFERRED, node=%d) failed; /dev/shm tables "
            "follow the process memory policy: %s",
            numa_node,
            os.strerror(ctypes.get_errno()),
        )


def _read_sysfs_pci_numa_node(pci_bus_id: str) -> int | None:
    """Read `/sys/bus/pci/devices/<bdf>/numa_node`, returning None if invalid."""
    bdf = pci_bus_id.strip().lower()
    if not bdf:
        return None
    parts = bdf.split(":")
    if len(parts) == 3 and len(parts[0]) > 4:
        bdf = f"{parts[0][-4:]}:{parts[1]}:{parts[2]}"
    try:
        node = int(Path(f"/sys/bus/pci/devices/{bdf}/numa_node").read_text().strip())
        return node if node >= 0 else None
    except (OSError, ValueError):
        return None


def _local_gpu_numa_node() -> int:
    """Determine this rank's local host NUMA node id, falling back to 0."""
    device_idx = 0
    try:
        if torch.accelerator.is_available():
            device_idx = int(torch.accelerator.current_device_index())
    except Exception:
        device_idx = 0

    get_node = getattr(current_platform, "get_device_numa_node", None)
    if callable(get_node):
        try:
            node = get_node(device_idx)
            if isinstance(node, int) and node >= 0:
                return node
        except Exception:
            pass

    get_all_nodes = getattr(current_platform, "get_all_device_numa_nodes", None)
    if callable(get_all_nodes):
        try:
            nodes = get_all_nodes()
            if (
                nodes is not None
                and 0 <= device_idx < len(nodes)
                and isinstance(nodes[device_idx], int)
                and nodes[device_idx] >= 0
            ):
                return nodes[device_idx]
        except Exception:
            pass

    if current_platform.is_cuda():
        try:
            props = torch.cuda.get_device_properties(device_idx)
            domain = getattr(props, "pci_domain_id", None)
            bus = getattr(props, "pci_bus_id", None)
            dev = getattr(props, "pci_device_id", None)
            if (
                isinstance(domain, int)
                and isinstance(bus, int)
                and isinstance(dev, int)
            ):
                bdf = f"{domain:04x}:{bus:02x}:{dev:02x}.0"
                node = _read_sysfs_pci_numa_node(bdf)
                if node is not None:
                    return node
        except Exception:
            pass

    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is not None:
        numa_bind_nodes = getattr(vllm_config.parallel_config, "numa_bind_nodes", None)
        if (
            numa_bind_nodes
            and 0 <= device_idx < len(numa_bind_nodes)
            and isinstance(numa_bind_nodes[device_idx], int)
            and numa_bind_nodes[device_idx] >= 0
        ):
            return numa_bind_nodes[device_idx]

    return 0


class _NumaGroupInfo(NamedTuple):
    """Per-rank membership within its host-NUMA slice of an Engram DP group."""

    numa_node: int
    rank_in_numa: int
    world_size_in_numa: int
    leader_rank: int
    num_numa_nodes: int


def _gather_group_numa_nodes(group: GroupCoordinator) -> list[int]:
    """Gather each rank's local NUMA node across `group`."""
    local_numa = _local_gpu_numa_node()
    gathered: list[int] = [0] * group.world_size
    torch.distributed.all_gather_object(gathered, local_numa, group=group.cpu_group)
    return [int(n) for n in gathered]


def _resolve_numa_group(group: GroupCoordinator) -> _NumaGroupInfo:
    """Resolve this rank's NUMA-local group membership deterministically."""
    numa_nodes = _gather_group_numa_nodes(group)
    local_numa = numa_nodes[group.rank_in_group]
    members = [r for r, node in enumerate(numa_nodes) if node == local_numa]
    return _NumaGroupInfo(
        numa_node=local_numa,
        rank_in_numa=members.index(group.rank_in_group),
        world_size_in_numa=len(members),
        leader_rank=members[0],
        num_numa_nodes=len(set(numa_nodes)),
    )


def _use_per_numa_dp_shm(per_numa: bool | None = None) -> bool:
    """Whether DP-shared Engram tables should use one /dev/shm file per NUMA node."""
    if per_numa is not None:
        return bool(per_numa)
    vllm_config = get_current_vllm_config_or_none()
    engram_config = vllm_config.engram_config if vllm_config is not None else None
    if engram_config is not None and engram_config.dp_shared_memory_per_numa:
        return True
    return bool(envs.VLLM_ENGRAM_DP_SHARED_MEMORY_PER_NUMA)


def _log_shared_huge_pages(
    mapping: memoryview, num_bytes: int, *, numa_node: int | None = None
) -> None:
    """Report the share of a pinned /dev/shm table that huge pages back."""
    coverage = huge_page_mapped_bytes(mapping) / num_bytes
    numa_info = ""
    try:
        addr = buffer_address(mapping)
        nodes = _parse_numa_maps_nodes(addr)
        if nodes:
            local_node = (
                numa_node if numa_node is not None else _current_device_numa_node()
            )
            numa_info = _format_numa_distribution(nodes, local_node)
    except (TypeError, ValueError):
        pass
    scope = f" (NUMA {numa_node})" if numa_node is not None else ""
    numa_suffix = f" ({numa_info})" if numa_info else ""
    if coverage >= 0.99:
        logger.info(
            "Engram /dev/shm table%s: huge pages back %.0f%% of %.1f GiB%s",
            scope,
            100 * coverage,
            num_bytes / 2**30,
            numa_suffix,
        )
    else:
        logger.warning(
            "Engram /dev/shm table%s: huge pages back %.0f%% of %.1f GiB%s; "
            "the rest uses base pages (MADV_COLLAPSE needs Linux 6.1+ and "
            "unfragmented per-NUMA headroom)",
            scope,
            100 * coverage,
            num_bytes / 2**30,
            numa_suffix,
        )


class DPSharedEngramStorage:
    """Host weights shared by a node-local DP group with one writer per backing
    table: host-NUMA cuMem (FABRIC or POSIX_FD) where supported, opt-in HIP VMM
    host memory on ROCm, else a registered /dev/shm mapping (node-wide or per
    host NUMA)."""

    def __init__(
        self,
        num_rows: int,
        dim: int,
        block_size: int,
        group: GroupCoordinator,
        packed_fp4: bool = False,
        use_thp: bool = False,
        per_numa: bool = False,
    ) -> None:
        self.group = group
        self.numa_node: int | None = None
        row_bytes = dim // 2 if packed_fp4 else dim
        weight_dtype = torch.uint8 if packed_fp4 else torch.float8_e4m3fn
        weight_bytes = num_rows * row_bytes
        num_bytes = weight_bytes + num_rows * (dim // block_size)

        def split_table(table: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            weight = table[:weight_bytes].view(weight_dtype).view(-1, row_bytes)
            return weight, table[weight_bytes:].view(-1, dim // block_size)

        numa_info = _resolve_numa_group(group) if per_numa else None
        if numa_info is not None:
            self.numa_node = numa_info.numa_node
            self._is_writer = numa_info.rank_in_numa == 0
        else:
            self._is_writer = group.rank_in_group == 0

        views = None
        if current_platform.is_cuda():
            from vllm.models.deepseek_v41.nvidia.ops import engram_fabric_table

            if per_numa:
                views = engram_fabric_table.share_host_table(
                    num_bytes,
                    group,
                    per_numa=True,
                    local_numa=numa_info.numa_node if numa_info is not None else None,
                )
            else:
                views = engram_fabric_table.share_host_table(num_bytes, group)
        elif not per_numa and current_platform.is_rocm():
            from vllm.models.deepseek_v41.amd.ops import engram_host_table

            views = engram_host_table.share_host_table(num_bytes, group)
        # The GPU maps cuMem host memory with 2M pages, /dev/shm with smaller ones.
        self.huge_pages = views is not None
        # Weight cache daemons serve a /dev/shm table to engines by this file.
        self.backing_file: BinaryIO | None = None
        if views is None:
            host, gpu, self.backing_file = self.share_shm_file(
                num_bytes,
                group,
                use_thp=use_thp,
                per_numa=per_numa,
                _numa_info=numa_info,
            )
        else:
            host, gpu = views
        self.weight, self.weight_scale_inv = split_table(host)
        self._views = split_table(gpu)

    @staticmethod
    def share_shm_file(
        num_bytes: int,
        group: GroupCoordinator,
        *,
        use_thp: bool = False,
        per_numa: bool = False,
        _numa_info: _NumaGroupInfo | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, BinaryIO]:
        """Map and register one /dev/shm file across a node-local DP group
        (or one backing file per host NUMA node when `per_numa=True`).

        Returns CPU and GPU views plus the open backing file handle (whose
        inode survives unlink). Raises on every rank, leaving nothing mapped
        or open, if any rank fails.
        """
        numa_info = (
            (_numa_info if _numa_info is not None else _resolve_numa_group(group))
            if per_numa
            else None
        )
        is_leader = (
            numa_info.rank_in_numa == 0
            if numa_info is not None
            else group.rank_in_group == 0
        )
        slice_rank = (
            numa_info.rank_in_numa if numa_info is not None else group.rank_in_group
        )
        slice_world_size = (
            numa_info.world_size_in_numa if numa_info is not None else group.world_size
        )

        with ExitStack() as stack:
            path: str | None = None
            error: str | None = None
            backing_file = None
            if numa_info is not None:
                capacity_error = (
                    _shm_shortfall(num_bytes * numa_info.num_numa_nodes)
                    if group.rank_in_group == 0
                    else None
                )
                capacity_error = group.broadcast_object(capacity_error)
                if capacity_error is not None:
                    raise RuntimeError(
                        "Engram per-NUMA shared-memory creation failed on EDP rank 0: "
                        + capacity_error
                    )
                if is_leader:
                    try:
                        backing_file = stack.enter_context(
                            tempfile.NamedTemporaryFile(
                                prefix="vllm_engram_",
                                suffix=f"_numa{numa_info.numa_node}",
                                dir=SHM_PATH,
                            )
                        )
                        backing_file.truncate(num_bytes)
                        path = backing_file.name
                    except Exception as exc:
                        error = describe_error(exc)
                created: list[tuple[int, str | None, str | None]] = [
                    (0, None, None)
                ] * group.world_size
                torch.distributed.all_gather_object(
                    created,
                    (numa_info.numa_node, path, error),
                    group=group.cpu_group,
                )
                create_failures = "; ".join(
                    f"EDP rank {rank} (NUMA {node}): {err}"
                    for rank, (node, _, err) in enumerate(created)
                    if err
                )
                if create_failures:
                    raise RuntimeError(
                        "Engram per-NUMA shared-memory creation failed: "
                        + create_failures
                    )
                path = created[numa_info.leader_rank][1]
                if path is None:
                    raise RuntimeError(
                        f"Engram per-NUMA shared-memory path missing for NUMA "
                        f"{numa_info.numa_node} leader rank {numa_info.leader_rank}"
                    )
            else:
                if group.rank_in_group == 0 and not (
                    error := _shm_shortfall(num_bytes)
                ):
                    try:
                        backing_file = stack.enter_context(
                            tempfile.NamedTemporaryFile(
                                prefix="vllm_engram_", dir=SHM_PATH
                            )
                        )
                        backing_file.truncate(num_bytes)
                        path = backing_file.name
                    except Exception as exc:
                        error = describe_error(exc)
                path, error = group.broadcast_object((path, error))
                if error is not None:
                    raise RuntimeError(
                        "Engram shared-memory creation failed on EDP rank 0: " + error
                    )
                assert path is not None

            mapping = None
            file: BinaryIO | None = None
            error = None
            try:
                file = stack.enter_context(open(path, "r+b"))
                # Aligned, so huge pages back the table even with shmem THP off.
                mapping = map_huge_page_aligned(file.fileno(), num_bytes)
                if numa_info is not None:
                    # Bind the shmem range to this rank's local NUMA node before
                    # faulting or collapsing pages so every page stays socket-local.
                    _bind_numa_node(
                        buffer_address(mapping), num_bytes, numa_info.numa_node
                    )
                if use_thp:
                    # The collapse ends before any rank pins pages below.
                    collapse_slice(mapping, slice_rank, slice_world_size)
            except Exception as exc:
                error = describe_error(exc)
            if failures := gather_errors(group, error):
                del mapping
                raise RuntimeError(
                    "Engram shared-memory initialization failed: " + failures
                )
            # Unlink while the file is still sparse, so a crash during the slow
            # registration below cannot orphan the table.
            if backing_file is not None:
                backing_file.close()
            assert mapping is not None and file is not None

            owner = tensor = None
            try:
                owner = np.frombuffer(mapping, dtype=np.uint8)
                pointer = owner.ctypes.data
                if numa_info is None:
                    _allow_any_numa_node(pointer, num_bytes)
                tensor = torch.from_numpy(owner)
                result = torch.cuda.cudart().cudaHostRegister(pointer, num_bytes, 0)
                if result.value != 0:
                    raise RuntimeError(f"cudaHostRegister failed: {result}")
                finalizer = weakref.finalize(
                    owner, DPSharedEngramStorage._unregister, mapping, pointer
                )
                finalizer.atexit = False  # type: ignore[misc]
                # The UVA helper otherwise allocates a private pinned copy.
                if not tensor.is_pinned():
                    raise RuntimeError(
                        "cudaHostRegister did not pin the shared Engram mapping"
                    )
            except Exception as exc:
                error = describe_error(exc)

            if failures := gather_errors(group, error):
                # Dropping the owner runs the finalizer; the mapping then unmaps.
                del tensor, owner, mapping
                raise RuntimeError(
                    "Engram shared-memory initialization failed: " + failures
                )
            assert tensor is not None
            if use_thp and is_leader:
                _log_shared_huge_pages(
                    mapping,
                    num_bytes,
                    numa_node=numa_info.numa_node if numa_info is not None else None,
                )
            gpu_view = get_accelerator_view_from_cpu_tensor(tensor)
            stack.pop_all()
            return tensor, gpu_view, file

    @staticmethod
    def share_shm_table(  # unref: ignore[unused-method]
        num_bytes: int,
        group: GroupCoordinator,
        *,
        use_thp: bool = False,
        per_numa: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map and register one /dev/shm file across a node-local DP group
        (or one per host NUMA node when `per_numa=True`).

        Returns CPU and GPU views of the file. Raises on every rank, leaving
        nothing mapped, if any rank fails.
        """
        host, gpu, backing = DPSharedEngramStorage.share_shm_file(
            num_bytes, group, use_thp=use_thp, per_numa=per_numa
        )
        backing.close()
        return host, gpu

    @staticmethod
    def _unregister(mapping: object, pointer: int) -> None:
        # Torch storage retains the numpy owner, including through cached UVA views.
        # Keep its mmap alive until CUDA has released the registration.
        result = torch.cuda.cudart().cudaHostUnregister(pointer)
        if result.value != 0:
            logger.warning("Engram cudaHostUnregister failed: %s", result)

    def load_weight(
        self, param: torch.nn.Parameter, loaded_weight: torch.Tensor
    ) -> None:
        if self._is_writer:
            _engram_head_shard_weight_loader(param, loaded_weight)
        # Read order may differ across ranks. Equal load counts ensure all shared
        # weights are ready after the last weight-loader call returns.
        torch.distributed.barrier(group=self.group.cpu_group)

    def get_views(
        self, weight: torch.Tensor, scales: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (weight.data_ptr(), scales.data_ptr()) != (
            self.weight.data_ptr(),
            self.weight_scale_inv.data_ptr(),
        ):
            raise RuntimeError("Shared Engram parameter storage must not be replaced")
        return self._views


def can_share_engram_tables(
    layout: EngramLayout, block_size: int = 32, *, per_numa: bool | None = None
) -> bool:
    """Whether co-located DP replicas exist and can hold the full tables."""
    if get_engram_dp_size() == 1:
        logger.warning_once(
            "Engram DP replicas are not co-located on one node; "
            "storing the offloaded tables per rank instead of sharing them."
        )
        return False
    num_bytes = sum(layout.num_embeddings) * (
        layout.row_bytes + layout.head_dim // block_size
    )
    group = get_engram_dp_group()
    assert group is not None
    num_copies = (
        len(set(_gather_group_numa_nodes(group)))
        if _use_per_numa_dp_shm(per_numa)
        else 1
    )
    # Only the leader allocates, so every replica follows its check. /dev/shm
    # must fit even where cuMem will, since it is the fallback.
    error = _shm_shortfall(num_bytes * num_copies) if group.rank_in_group == 0 else None
    error = group.broadcast_object(error)
    if error is not None:
        logger.warning_once(
            "Sharding the offloaded Engram tables across DP replicas: %s", error
        )
    return error is None


def _allocate_huge_page_storage(
    num_bytes: int,
) -> tuple[torch.Tensor, int, int] | None:
    """Register prefaulted huge pages, or return None for pinned-memory fallback."""
    if sys.platform != "linux":
        return None
    try:
        mapping = mmap.mmap(-1, num_bytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        mapping.madvise(mmap.MADV_HUGEPAGE)
    except OSError as exc:
        logger.warning(
            "Engram huge-page allocation failed (%s); using pinned memory.", exc
        )
        return None

    owner = np.frombuffer(mapping, dtype=np.uint8)
    # Fault the pages in before CUDA pins them, then collapse any small pages
    # while they are still unpinned so process_weights_after_loading does not
    # have to unregister and re-register the table.
    t0 = time.perf_counter()
    owner[:: mmap.PAGESIZE] = 0
    t_fault = time.perf_counter()
    tensor = torch.from_numpy(owner)
    pointer = tensor.data_ptr()
    huge, span = collapse_huge_pages(pointer, num_bytes)
    t_collapse = time.perf_counter()
    result = torch.cuda.cudart().cudaHostRegister(pointer, num_bytes, 0)
    t_pin = time.perf_counter()
    if result.value != 0:
        logger.warning(
            "Engram cudaHostRegister failed (%s); using pinned memory.", result
        )
        return None
    # Tensor views retain owner; its finalizer retains mapping until unregister.
    finalizer = weakref.finalize(
        owner, DPSharedEngramStorage._unregister, mapping, pointer
    )
    finalizer.atexit = False  # type: ignore[misc]
    if not tensor.is_pinned():
        logger.warning(
            "CUDA did not recognize Engram registration; using pinned memory."
        )
        return None
    if span > 0:
        logger.info(
            "Engram huge-page storage (%.2f GiB): prefault=%.2fs, "
            "MADV_COLLAPSE=%.2fs (%.0f%% huge), pin=%.2fs",
            num_bytes / (1 << 30),
            t_fault - t0,
            t_collapse - t_fault,
            100 * huge / span,
            t_pin - t_collapse,
        )
    return tensor, huge, span


class ParallelEngramEmbedding(nn.Module):
    """Hash heads with FP8 or packed MXFP4 rows and per-block E8M0 scales.

    Heads are TP-sharded, and additionally DP-sharded across a node-local
    group unless the table lives in (DP-shared) pinned host memory or its rows
    are split over the DP group's HBM. MXFP4 rows are E2M1 values, two per
    byte (even column in the low nibble), stored as uint8 since torch has no
    4-bit dtype.
    """

    _weight_loader: Callable[[nn.Parameter, torch.Tensor], None] = staticmethod(
        _engram_head_shard_weight_loader
    )
    _shared_memory: DPSharedEngramStorage | None = None
    _packed: torch.Tensor | None = None
    _huge_page_coverage: tuple[int, int] | None = None
    # Whether huge pages back under 90% of `_packed` after collapse_huge_pages.
    _small_host_pages: bool = False
    packed_fp4: bool = False

    def __init__(
        self,
        num_embeddings: int,
        dim: int,
        head_sizes: tuple[int, ...],
        block_size: int = 32,
        cpu_offload: bool = False,
        dp_shared_memory: bool = False,
        dp_shared_memory_per_numa: bool = False,
        use_thp: bool = False,
        packed_fp4: bool = False,
    ) -> None:
        super().__init__()
        assert head_sizes and all(size > 0 for size in head_sizes)
        assert sum(head_sizes) <= num_embeddings
        assert not packed_fp4 or dim % 2 == 0
        self.packed_fp4 = packed_fp4
        self.row_bytes = dim // 2 if packed_fp4 else dim
        self.cpu_offload = cpu_offload
        self.dp_shared_memory = dp_shared_memory
        self.dp_shared_memory_per_numa = dp_shared_memory and dp_shared_memory_per_numa
        self.use_thp = use_thp
        self.dp_size = get_engram_dp_size()
        if dp_shared_memory:
            if not cpu_offload:
                raise ValueError("dp_shared_memory requires cpu_offload=True")
            if self.dp_size <= 1:
                raise ValueError(
                    "dp_shared_memory requires a node-local Engram DP "
                    f"group with size > 1; effective Engram DP size is {self.dp_size}. "
                    "Check that the node layout and rank placement allow complete "
                    "DP replicas to be co-located."
                )
            self.dp_size = 1
        # GPU tables split rows over the DP group and every rank reads its own
        # tokens' rows from the owning peer's HBM, so lookups need no collective.
        self._peer_group: GroupCoordinator | None = None
        if (
            not cpu_offload
            and self.dp_size > 1
            and get_tensor_model_parallel_world_size() == 1
        ):
            group = get_engram_dp_group()
            assert group is not None
            # Cross-node groups require embedding_across_dp's single NVLink domain;
            # node-local groups without NVLink P2P keep the DP collectives.
            peer = not all(in_the_same_node_as(group.cpu_group, source_rank=0))
            if not peer:
                physical_id = current_platform.visible_device_id_to_physical_device_id(
                    torch.accelerator.current_device_index()
                )
                physical_ids = [None] * group.world_size
                torch.distributed.all_gather_object(
                    physical_ids, physical_id, group=group.cpu_group
                )
                peer = current_platform.is_fully_connected(physical_ids)
            if peer:
                self._peer_group, self.dp_size = group, 1
        if cpu_offload and not is_uva_available():
            raise RuntimeError("Engram CPU offload requires UVA support")
        self._views: tuple[torch.Tensor, torch.Tensor] | None = None
        self._view_src: tuple[int, int] | None = None
        self.num_embeddings = num_embeddings
        self.dim = dim
        self.block_size = block_size
        self.n_hash_cols = len(head_sizes)
        self.tp_size = get_tensor_model_parallel_world_size()
        num_shards, head_rank = self._get_shard_info()
        self.part_n_hash_cols = triton.cdiv(self.n_hash_cols, num_shards)
        # The shard rows the forward all-gathers over TP (`all_gather_widths`).
        self.tp_all_gather_width = (
            self.dp_size * self.part_n_hash_cols * dim if self.tp_size > 1 else None
        )
        # TODO: Support row-wise sharding when there are too few hash heads.
        assert (num_shards - 1) * self.part_n_hash_cols < self.n_hash_cols, (
            f"Engram sharding leaves ranks without hash heads: "
            f"{self.n_hash_cols} heads over {num_shards} shards"
        )
        self.head_start = head_rank * self.part_n_hash_cols
        head_end = self.head_start + self.part_n_hash_cols
        self.vocab_start_idx = sum(head_sizes[: self.head_start])
        self.vocab_end_idx = sum(head_sizes[:head_end])
        self.part_num_embeddings = self.vocab_end_idx - self.vocab_start_idx
        # Peer tables keep the full lookup range but store one row slice.
        self.peer_rows, row_start = 0, self.vocab_start_idx
        if (peers := self._peer_group) is not None:
            self.peer_rows = triton.cdiv(self.vocab_end_idx, peers.world_size)
            row_start = min(peers.rank_in_group * self.peer_rows, self.vocab_end_idx)
            self.part_num_embeddings = min(
                self.peer_rows, self.vocab_end_idx - row_start
            )
        self._skip_layerwise_reload = self.cpu_offload and self.peer_rows == 0
        self._num_sms = torch.cuda.get_device_properties(
            torch.accelerator.current_device_index()
        ).multi_processor_count
        weight, scales = self._allocate_weights()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.weight_scale_inv = nn.Parameter(scales, requires_grad=False)
        for param in (self.weight, self.weight_scale_inv):
            set_weight_attrs(
                param,
                {
                    "weight_loader": self._weight_loader,
                    "engram_vocab_start": row_start,
                },
            )
        shared = self._shared_memory
        if shared is not None and shared.backing_file is not None:
            # The weight's storage is the whole table, which weight cache
            # daemons then serve by file instead of copying it per rank.
            set_weight_attrs(self.weight, {"shared_host_file": shared.backing_file})
        if cpu_offload and not self.weight.is_meta:
            # Constant dummy values avoid randomizing huge CPU lookup tables.
            set_weight_attrs(self.weight, {"dummy_weight_value": 1.0})
            # The ue8m0 encoding of scale 1.0 is exponent byte 127.
            set_weight_attrs(self.weight_scale_inv, {"dummy_weight_value": 127})
            logger.info(
                "Engram table offloaded to pinned host memory: %d rows x %d, "
                "%.2f GiB %s",
                self.part_num_embeddings,
                dim,
                self.part_num_embeddings
                * (self.row_bytes + dim // block_size)
                / 1024**3,
                "per rank"
                if self._shared_memory is None
                else "shared across DP replicas via "
                + (
                    ("HIP VMM" if current_platform.is_rocm() else "cuMem")
                    if self._shared_memory.huge_pages
                    else (
                        f"/dev/shm (per-NUMA node {self._shared_memory.numa_node})"
                        if self._shared_memory.numa_node is not None
                        else "/dev/shm"
                    )
                ),
            )

    def _get_shard_info(self) -> tuple[int, int]:
        if self.dp_size == 1:
            return self.tp_size, get_tensor_model_parallel_rank()
        return self.tp_size * self.dp_size, engram_head_shard_rank()

    def _allocate_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        scale_dim = self.dim // self.block_size
        weight_dtype = torch.uint8 if self.packed_fp4 else torch.float8_e4m3fn
        if torch.get_default_device().type == "meta" or not (
            self.cpu_offload or self.peer_rows
        ):
            return (
                torch.empty(
                    self.part_num_embeddings, self.row_bytes, dtype=weight_dtype
                ),
                torch.empty(self.part_num_embeddings, scale_dim, dtype=torch.uint8),
            )
        if self.peer_rows:
            peers = self._peer_group
            values = self.peer_rows * self.row_bytes
            num_bytes = values + self.peer_rows * scale_dim
            device = torch.device("cuda", torch.accelerator.current_device_index())
            import torch.distributed._symmetric_memory as symm_mem

            assert peers is not None
            buffer = symm_mem.empty(num_bytes, dtype=torch.uint8, device=device)
            self._symm_handle = symm_mem.rendezvous(buffer, peers.device_group)
            pointers = self._symm_handle.buffer_ptrs
            self.register_buffer(
                "peer_ptrs",
                torch.tensor(pointers, dtype=torch.int64, device=device),
                persistent=False,
            )
            rows = self.part_num_embeddings
            return (
                buffer[: rows * self.row_bytes]
                .view(weight_dtype)
                .view(rows, self.row_bytes),
                buffer[values : values + rows * scale_dim].view(rows, scale_dim),
            )
        if self.dp_shared_memory:
            group = get_engram_dp_group()
            assert group is not None
            storage = DPSharedEngramStorage(
                self.part_num_embeddings,
                self.dim,
                self.block_size,
                group,
                self.packed_fp4,
                use_thp=self.use_thp,
                per_numa=self.dp_shared_memory_per_numa,
            )
            self._shared_memory = storage
            self._weight_loader = storage.load_weight
            return storage.weight, storage.weight_scale_inv
        # pin_memory rounds up to a power of two. ROCm pins huge pages either way.
        if self.use_thp or current_platform.is_rocm():
            weight_bytes = self.part_num_embeddings * self.row_bytes
            scale_bytes = self.part_num_embeddings * scale_dim
            allocated = _allocate_huge_page_storage(weight_bytes + scale_bytes)
            if allocated is not None:
                packed, huge, span = allocated
                self._packed = packed
                self._huge_page_coverage = (huge, span)
                self._small_host_pages = huge < 0.9 * packed.nbytes
                return (
                    packed[:weight_bytes].view(weight_dtype).view(-1, self.row_bytes),
                    packed[weight_bytes:].view(-1, scale_dim),
                )
        # Model initialization may be inside a CUDA device context.
        return (
            torch.empty(
                self.part_num_embeddings,
                self.row_bytes,
                dtype=weight_dtype,
                device="cpu",
                pin_memory=True,
            ),
            torch.empty(
                self.part_num_embeddings,
                scale_dim,
                dtype=torch.uint8,
                device="cpu",
                pin_memory=True,
            ),
        )

    def process_weights_after_loading(self) -> None:
        """Peers read this table's rows directly, so serve only once every GPU
        of the group has finished loading its own. Under pre-processed loading,
        validate pinned host storage and probe huge-page backing."""
        if is_weights_pre_processed() and self.cpu_offload and not self.peer_rows:
            if self.weight.numel() and not self.weight.is_pinned():
                raise ValueError(
                    "A cached CPU-offloaded Engram table must be pinned for UVA lookup."
                )
            if self.weight_scale_inv.numel() and not self.weight_scale_inv.is_pinned():
                raise ValueError(
                    "Cached CPU-offloaded Engram scales must be pinned for UVA lookup."
                )
            storage = self.weight.untyped_storage()
            if self.use_thp and not self.dp_shared_memory and storage.nbytes() > 0:
                packed = torch.empty(0, dtype=torch.uint8, device="cpu").set_(storage)
                self._packed = packed
                if sys.platform == "linux" and huge_page_bytes() > mmap.PAGESIZE:
                    # The memfd mapping is already pinned by MemfdStorageEntry;
                    # MADV_COLLAPSE only counts pages that are already huge.
                    huge, _ = collapse_huge_pages(packed.data_ptr(), packed.nbytes)
                    self._small_host_pages = huge < 0.9 * packed.nbytes
                else:
                    self._small_host_pages = True
            return
        if not self.peer_rows:
            return
        assert self._peer_group is not None
        torch.accelerator.synchronize()
        self._peer_group.barrier()

    def collapse_huge_pages(self, *, retry: bool = True) -> None:
        """Collapse table pages that faulted small into huge pages (Linux >= 6.1).

        CUDA registration pins the pages and pinned pages do not collapse, so
        the table is unregistered for the collapse and registered again when
        `retry` is True and pre-pin coverage is below the huge-page threshold.
        """
        if self._packed is None:
            return
        address, num_bytes = self._packed.data_ptr(), self._packed.nbytes
        start = time.perf_counter()
        retried = False
        if self._huge_page_coverage is not None:
            huge, span = self._huge_page_coverage
        else:
            # Pinned, only pages that are already huge succeed: this counts them.
            huge, span = collapse_huge_pages(address, num_bytes)
        if retry and huge < 0.9 * num_bytes and huge < span:
            retried = True
            unpin_tensor(self._packed)
            try:
                huge, span = collapse_huge_pages(address, num_bytes)
            finally:
                pin_tensor(self._packed)
        self._huge_page_coverage = (huge, span)
        self._small_host_pages = huge < 0.9 * num_bytes
        coverage_pct = 100 * huge / num_bytes if num_bytes else 0.0
        elapsed_suffix = (
            f" (retry took {time.perf_counter() - start:.2f}s)" if retried else ""
        )
        if self._small_host_pages:
            logger.warning(
                "Engram table: huge pages back %.0f%% of %.1f GiB after "
                "MADV_COLLAPSE%s; host memory is too fragmented",
                coverage_pct,
                num_bytes / (1 << 30),
                elapsed_suffix,
            )
        elif span > 0:
            logger.info(
                "Engram table: huge pages back %.0f%% of %.1f GiB%s",
                coverage_pct,
                num_bytes / (1 << 30),
                elapsed_suffix,
            )

    @property
    def _uses_small_host_pages(self) -> bool:
        """Whether the GPU maps this host table with pages too small for its TLB."""
        if self._shared_memory is not None:
            return not self._shared_memory.huge_pages
        return self.cpu_offload and (self._packed is None or self._small_host_pages)

    def _storage(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._shared_memory is not None:
            return self._shared_memory.get_views(self.weight, self.weight_scale_inv)
        if not self.cpu_offload:
            return self.weight.data, self.weight_scale_inv.data
        src = (self.weight.data_ptr(), self.weight_scale_inv.data_ptr())
        if self._view_src != src:
            self._views = (
                get_accelerator_view_from_cpu_tensor(self.weight.data),
                get_accelerator_view_from_cpu_tensor(self.weight_scale_inv.data),
            )
            self._view_src = src
        assert self._views is not None
        return self._views

    def lookup(
        self, indices: torch.Tensor, out: torch.Tensor, background: bool = False
    ) -> None:
        """Look up local heads into BF16, or packed FP8 bytes followed by scales.

        `background` limits the grid to leave SMs for concurrent work.
        """
        if self.packed_fp4 and out.dtype == torch.uint8:
            raise ValueError("MXFP4 Engram tables do not support packed FP8 output")
        rows = indices.shape[0] * self.part_n_hash_cols
        if not rows:
            return
        weight, scales = self._storage()
        ids_stride_t, ids_stride_h = indices.stride()
        sort_min_rows, _ = _engram_lookup_thresholds(indices.device)
        # --- VLLM_DSV41_ENGRAM_ALWAYS_SORT ---
        # SM120 ncu on 24.3 GiB 100% 2 MiB THP proved 12K-24K huge pages still
        # overflow GPU TLB: unsorted overlap stretches 11.79 -> 17.55 ms vs
        # sorted 6.35 ms (2.76x faster, -57% GEMM drag, 0.10 ms sort cost).
        _always_sort = envs.VLLM_DSV41_ENGRAM_ALWAYS_SORT
        sort = (
            (self._uses_small_host_pages or _always_sort)
            and sort_min_rows is not None
            and rows >= sort_min_rows
        )
        dst = indices
        if sort:
            # Small-page host tables miss the TLB per row; in table order, rows on
            # one page share it.
            head_end = self.head_start + self.part_n_hash_cols
            local = indices[:, self.head_start : head_end]
            if self.vocab_start_idx != 0:
                local = local - self.vocab_start_idx
            if (pad := self.part_n_hash_cols - local.shape[1]) > 0:
                local = nn.functional.pad(local, (0, pad), value=-1)
            indices, dst = local.reshape(-1).sort()
            dst = dst.int()
        grid, block_r, num_warps = _engram_lookup_launch_config(
            rows=rows,
            num_sms=self._num_sms,
            cpu_offload=self.cpu_offload,
            background=background,
        )
        packed = out.dtype == torch.uint8
        # Copy packed rows 8 bytes per load where their values, scales and
        # output rows are 8-byte aligned.
        wide = (
            packed
            and self.dim // self.block_size % 8 == 0
            and (out.stride(0) | out.data_ptr()) % 8 == 0
        )
        software_fp8 = (
            not self.packed_fp4 and not current_platform.has_device_capability(89)
        )
        if software_fp8 and not self.peer_rows:
            weight = weight.view(torch.uint8)
        _engram_lookup_kernel[(grid,)](
            self.peer_ptrs if self.peer_rows else weight,
            scales,
            indices,
            dst,
            out,
            self.vocab_start_idx,
            self.vocab_end_idx,
            rows,
            ids_stride_t,
            ids_stride_h,
            HEAD_START=self.head_start,
            LOCAL_HEADS=self.part_n_hash_cols,
            TOTAL_HEADS=self.n_hash_cols,
            DIM=self.dim,
            QUANT_BLOCK=self.block_size,
            BLOCK_R=block_r,
            GRID=grid,
            SORTED=sort,
            PACKED=packed,
            OUT_STRIDE=out.stride(0),
            PEER_ROWS=self.peer_rows,
            PACKED_FP4=self.packed_fp4,
            SOFTWARE_FP8=software_fp8,
            WORD=tl.uint64 if wide else tl.uint8,
            EVICT_FIRST=self.cpu_offload,
            HOIST_SCALES=not (self.cpu_offload and _is_multinode_distributed()),
            num_warps=num_warps,
        )

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        """indices: [num_tokens, n_hash_cols] -> [num_tokens, n_hash_cols, dim]
        bf16, gathered from all shards for this replica's tokens."""
        num_tokens = indices.shape[0]
        if self.dp_size > 1:
            indices = gather_engram_hashes(indices)
        out = torch.empty(
            (indices.shape[0], self.part_n_hash_cols, self.dim),
            dtype=torch.bfloat16,
            device=indices.device,
        )
        self.lookup(indices, out)
        if self.dp_size > 1:
            out = _gather_engram_rows(out, num_tokens)
        if self.tp_size > 1:
            out = tensor_model_parallel_all_gather(out, dim=1)
        return out[:, : self.n_hash_cols]


def _hybrid_wkv_enabled() -> bool:
    return envs.VLLM_DSV41_ENGRAM_HYBRID_WKV


def _wkv_head_rows() -> int:
    raw = envs.VLLM_DSV41_ENGRAM_WKV_HEAD_ROWS
    try:
        val = int(raw)
    except ValueError:
        val = 3328
    # Keep MXFP8 128-row scale-tile alignment and cuBLASLt 16-row alignment.
    return max(128, (val // 128) * 128)


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "mxfp8_row_offset",
        "mxfp8_total_rows",
        "mxfp8_pad_rows",
    ]
)
def _fused_mhc_post_engram_collapse_norm_kernel(
    # VLLM_PREFILL_QUANT_FUSION
    x_ptr,
    res_in_ptr,
    post_mix_ptr,
    comb_mix_ptr,
    pre_mix_ptr,
    kv_ptr,
    q_w_ptr,
    k_w_ptr,
    norm_w_ptr,
    token_mask_ptr,
    res_out_ptr,
    layer_out_ptr,
    aux_out_ptr,
    mxfp8_codes_ptr,
    mxfp8_scales_ptr,
    num_tokens,
    mxfp8_row_offset,
    mxfp8_total_rows,
    mxfp8_pad_rows,
    x_stride_t,
    res_in_stride_t,
    res_in_stride_h,
    post_stride_t,
    comb_stride_t,
    comb_stride_k,
    pre_stride_t,
    kv_stride_t,
    q_stride_h,
    k_stride_h,
    mask_stride,
    res_out_stride_t,
    res_out_stride_h,
    layer_out_stride_t,
    aux_out_stride_t,
    engram_eps,
    clamp_value,
    norm_eps,
    DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EVEN_D: tl.constexpr,
    HAS_MASK: tl.constexpr,
    WRITE_AUX: tl.constexpr,
    EMIT_MXFP8: tl.constexpr,
):
    """Opt13A: fuse mHC post-mix (`hc_mult=4`) + Engram gated value injection +
    mHC pre-collapse + RMSNorm in 1 CTA per token with L2-friendly eviction
    hints so `res_out` stays L2-resident for subsequent `tf32_hc_prenorm_gemm`.
    """
    tok = tl.program_id(0).to(tl.int64)
    if tok >= num_tokens:
        return

    post_base = post_mix_ptr + tok * post_stride_t
    pm0 = tl.load(post_base + 0).to(tl.float32)
    pm1 = tl.load(post_base + 1).to(tl.float32)
    pm2 = tl.load(post_base + 2).to(tl.float32)
    pm3 = tl.load(post_base + 3).to(tl.float32)

    comb_base = comb_mix_ptr + tok * comb_stride_t
    c00 = tl.load(comb_base + 0 * comb_stride_k + 0).to(tl.float32)
    c01 = tl.load(comb_base + 0 * comb_stride_k + 1).to(tl.float32)
    c02 = tl.load(comb_base + 0 * comb_stride_k + 2).to(tl.float32)
    c03 = tl.load(comb_base + 0 * comb_stride_k + 3).to(tl.float32)
    c10 = tl.load(comb_base + 1 * comb_stride_k + 0).to(tl.float32)
    c11 = tl.load(comb_base + 1 * comb_stride_k + 1).to(tl.float32)
    c12 = tl.load(comb_base + 1 * comb_stride_k + 2).to(tl.float32)
    c13 = tl.load(comb_base + 1 * comb_stride_k + 3).to(tl.float32)
    c20 = tl.load(comb_base + 2 * comb_stride_k + 0).to(tl.float32)
    c21 = tl.load(comb_base + 2 * comb_stride_k + 1).to(tl.float32)
    c22 = tl.load(comb_base + 2 * comb_stride_k + 2).to(tl.float32)
    c23 = tl.load(comb_base + 2 * comb_stride_k + 3).to(tl.float32)
    c30 = tl.load(comb_base + 3 * comb_stride_k + 0).to(tl.float32)
    c31 = tl.load(comb_base + 3 * comb_stride_k + 1).to(tl.float32)
    c32 = tl.load(comb_base + 3 * comb_stride_k + 2).to(tl.float32)
    c33 = tl.load(comb_base + 3 * comb_stride_k + 3).to(tl.float32)

    pre_base = pre_mix_ptr + tok * pre_stride_t
    pre0 = tl.load(pre_base + 0).to(tl.float32)
    pre1 = tl.load(pre_base + 1).to(tl.float32)
    pre2 = tl.load(pre_base + 2).to(tl.float32)
    pre3 = tl.load(pre_base + 3).to(tl.float32)

    x_base = x_ptr + tok * x_stride_t
    r_in_base = res_in_ptr + tok * res_in_stride_t
    kv_base = kv_ptr + tok * kv_stride_t
    r_out_base = res_out_ptr + tok * res_out_stride_t
    layer_base = layer_out_ptr + tok * layer_out_stride_t
    aux_base = aux_out_ptr + tok * aux_out_stride_t

    p_sq_0 = tl.full((), 0.0, dtype=tl.float32)
    p_sq_1 = tl.full((), 0.0, dtype=tl.float32)
    p_sq_2 = tl.full((), 0.0, dtype=tl.float32)
    p_sq_3 = tl.full((), 0.0, dtype=tl.float32)
    k_sq_0 = tl.full((), 0.0, dtype=tl.float32)
    k_sq_1 = tl.full((), 0.0, dtype=tl.float32)
    k_sq_2 = tl.full((), 0.0, dtype=tl.float32)
    k_sq_3 = tl.full((), 0.0, dtype=tl.float32)
    dot_0 = tl.full((), 0.0, dtype=tl.float32)
    dot_1 = tl.full((), 0.0, dtype=tl.float32)
    dot_2 = tl.full((), 0.0, dtype=tl.float32)
    dot_3 = tl.full((), 0.0, dtype=tl.float32)

    # Pass 1: compute BF16-rounded post-mix streams `p0..p3`, optional pre-Engram
    # aux mean, and Engram gate dot/RMS statistics. Keep `x` & `res_in` warm in
    # L1/L2 for Pass 2 while streaming `kv` keys with `evict_first`.
    for d_start in tl.range(0, DIM, BLOCK_D):
        offs = d_start + tl.arange(0, BLOCK_D)
        if EVEN_D:
            xv = tl.load(x_base + offs).to(tl.float32)
            r0 = tl.load(r_in_base + 0 * res_in_stride_h + offs).to(tl.float32)
            r1 = tl.load(r_in_base + 1 * res_in_stride_h + offs).to(tl.float32)
            r2 = tl.load(r_in_base + 2 * res_in_stride_h + offs).to(tl.float32)
            r3 = tl.load(r_in_base + 3 * res_in_stride_h + offs).to(tl.float32)
        else:
            valid = offs < DIM
            xv = tl.load(x_base + offs, mask=valid, other=0.0).to(tl.float32)
            r0 = tl.load(
                r_in_base + 0 * res_in_stride_h + offs, mask=valid, other=0.0
            ).to(tl.float32)
            r1 = tl.load(
                r_in_base + 1 * res_in_stride_h + offs, mask=valid, other=0.0
            ).to(tl.float32)
            r2 = tl.load(
                r_in_base + 2 * res_in_stride_h + offs, mask=valid, other=0.0
            ).to(tl.float32)
            r3 = tl.load(
                r_in_base + 3 * res_in_stride_h + offs, mask=valid, other=0.0
            ).to(tl.float32)

        p0 = (
            (pm0 * xv + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        p1 = (
            (pm1 * xv + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        p2 = (
            (pm2 * xv + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        p3 = (
            (pm3 * xv + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3)
            .to(tl.bfloat16)
            .to(tl.float32)
        )

        if WRITE_AUX:
            aux_v = ((p0 + p1 + p2 + p3) * 0.25).to(tl.bfloat16)
            if EVEN_D:
                tl.store(aux_base + offs, aux_v, eviction_policy="evict_first")
            else:
                tl.store(
                    aux_base + offs,
                    aux_v,
                    mask=offs < DIM,
                    eviction_policy="evict_first",
                )

        p_sq_0 += tl.sum(p0 * p0, axis=0)
        p_sq_1 += tl.sum(p1 * p1, axis=0)
        p_sq_2 += tl.sum(p2 * p2, axis=0)
        p_sq_3 += tl.sum(p3 * p3, axis=0)

        if EVEN_D:
            key0 = tl.load(kv_base + 0 * DIM + offs, eviction_policy="evict_first").to(
                tl.float32
            )
            qw0 = tl.load(q_w_ptr + 0 * q_stride_h + offs).to(tl.float32)
            kw0 = tl.load(k_w_ptr + 0 * k_stride_h + offs).to(tl.float32)
            k_sq_0 += tl.sum(key0 * key0, axis=0)
            dot_0 += tl.sum(p0 * qw0 * kw0 * key0, axis=0)

            key1 = tl.load(kv_base + 1 * DIM + offs, eviction_policy="evict_first").to(
                tl.float32
            )
            qw1 = tl.load(q_w_ptr + 1 * q_stride_h + offs).to(tl.float32)
            kw1 = tl.load(k_w_ptr + 1 * k_stride_h + offs).to(tl.float32)
            k_sq_1 += tl.sum(key1 * key1, axis=0)
            dot_1 += tl.sum(p1 * qw1 * kw1 * key1, axis=0)

            key2 = tl.load(kv_base + 2 * DIM + offs, eviction_policy="evict_first").to(
                tl.float32
            )
            qw2 = tl.load(q_w_ptr + 2 * q_stride_h + offs).to(tl.float32)
            kw2 = tl.load(k_w_ptr + 2 * k_stride_h + offs).to(tl.float32)
            k_sq_2 += tl.sum(key2 * key2, axis=0)
            dot_2 += tl.sum(p2 * qw2 * kw2 * key2, axis=0)

            key3 = tl.load(kv_base + 3 * DIM + offs, eviction_policy="evict_first").to(
                tl.float32
            )
            qw3 = tl.load(q_w_ptr + 3 * q_stride_h + offs).to(tl.float32)
            kw3 = tl.load(k_w_ptr + 3 * k_stride_h + offs).to(tl.float32)
            k_sq_3 += tl.sum(key3 * key3, axis=0)
            dot_3 += tl.sum(p3 * qw3 * kw3 * key3, axis=0)
        else:
            valid = offs < DIM
            key0 = tl.load(
                kv_base + 0 * DIM + offs,
                mask=valid,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            qw0 = tl.load(q_w_ptr + 0 * q_stride_h + offs, mask=valid, other=0.0).to(
                tl.float32
            )
            kw0 = tl.load(k_w_ptr + 0 * k_stride_h + offs, mask=valid, other=0.0).to(
                tl.float32
            )
            k_sq_0 += tl.sum(key0 * key0, axis=0)
            dot_0 += tl.sum(p0 * qw0 * kw0 * key0, axis=0)

            key1 = tl.load(
                kv_base + 1 * DIM + offs,
                mask=valid,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            qw1 = tl.load(q_w_ptr + 1 * q_stride_h + offs, mask=valid, other=0.0).to(
                tl.float32
            )
            kw1 = tl.load(k_w_ptr + 1 * k_stride_h + offs, mask=valid, other=0.0).to(
                tl.float32
            )
            k_sq_1 += tl.sum(key1 * key1, axis=0)
            dot_1 += tl.sum(p1 * qw1 * kw1 * key1, axis=0)

            key2 = tl.load(
                kv_base + 2 * DIM + offs,
                mask=valid,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            qw2 = tl.load(q_w_ptr + 2 * q_stride_h + offs, mask=valid, other=0.0).to(
                tl.float32
            )
            kw2 = tl.load(k_w_ptr + 2 * k_stride_h + offs, mask=valid, other=0.0).to(
                tl.float32
            )
            k_sq_2 += tl.sum(key2 * key2, axis=0)
            dot_2 += tl.sum(p2 * qw2 * kw2 * key2, axis=0)

            key3 = tl.load(
                kv_base + 3 * DIM + offs,
                mask=valid,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            qw3 = tl.load(q_w_ptr + 3 * q_stride_h + offs, mask=valid, other=0.0).to(
                tl.float32
            )
            kw3 = tl.load(k_w_ptr + 3 * k_stride_h + offs, mask=valid, other=0.0).to(
                tl.float32
            )
            k_sq_3 += tl.sum(key3 * key3, axis=0)
            dot_3 += tl.sum(p3 * qw3 * kw3 * key3, axis=0)

    inv_sqrt_dim = tl.rsqrt(DIM * 1.0)
    d0 = (
        dot_0
        * tl.rsqrt(p_sq_0 / DIM + engram_eps)
        * tl.rsqrt(k_sq_0 / DIM + engram_eps)
        * inv_sqrt_dim
    )
    d1 = (
        dot_1
        * tl.rsqrt(p_sq_1 / DIM + engram_eps)
        * tl.rsqrt(k_sq_1 / DIM + engram_eps)
        * inv_sqrt_dim
    )
    d2 = (
        dot_2
        * tl.rsqrt(p_sq_2 / DIM + engram_eps)
        * tl.rsqrt(k_sq_2 / DIM + engram_eps)
        * inv_sqrt_dim
    )
    d3 = (
        dot_3
        * tl.rsqrt(p_sq_3 / DIM + engram_eps)
        * tl.rsqrt(k_sq_3 / DIM + engram_eps)
        * inv_sqrt_dim
    )

    gi0 = tl.sqrt(tl.maximum(tl.abs(d0), clamp_value))
    gi1 = tl.sqrt(tl.maximum(tl.abs(d1), clamp_value))
    gi2 = tl.sqrt(tl.maximum(tl.abs(d2), clamp_value))
    gi3 = tl.sqrt(tl.maximum(tl.abs(d3), clamp_value))
    g0 = tl.sigmoid(tl.where(d0 < 0.0, -gi0, gi0))
    g1 = tl.sigmoid(tl.where(d1 < 0.0, -gi1, gi1))
    g2 = tl.sigmoid(tl.where(d2 < 0.0, -gi2, gi2))
    g3 = tl.sigmoid(tl.where(d3 < 0.0, -gi3, gi3))
    if HAS_MASK:
        active = tl.load(token_mask_ptr + tok * mask_stride)
        g0 = tl.where(active, g0, 0.0)
        g1 = tl.where(active, g1, 0.0)
        g2 = tl.where(active, g2, 0.0)
        g3 = tl.where(active, g3, 0.0)

    # Pass 2: recompute `p0..p3` from L1/L2-hot `x` & `res_in` (evicting them
    # after final read), add `gate * value`, store BF16 `res_out` (kept warm in
    # L2 for Pass 3 and `tf32_hc_prenorm_gemm`), and accumulate collapsed sqsum.
    c_sq = tl.full((), 0.0, dtype=tl.float32)
    for d_start in tl.range(0, DIM, BLOCK_D):
        offs = d_start + tl.arange(0, BLOCK_D)
        if EVEN_D:
            xv = tl.load(x_base + offs, eviction_policy="evict_first").to(tl.float32)
            r0 = tl.load(
                r_in_base + 0 * res_in_stride_h + offs, eviction_policy="evict_first"
            ).to(tl.float32)
            r1 = tl.load(
                r_in_base + 1 * res_in_stride_h + offs, eviction_policy="evict_first"
            ).to(tl.float32)
            r2 = tl.load(
                r_in_base + 2 * res_in_stride_h + offs, eviction_policy="evict_first"
            ).to(tl.float32)
            r3 = tl.load(
                r_in_base + 3 * res_in_stride_h + offs, eviction_policy="evict_first"
            ).to(tl.float32)
            val = tl.load(kv_base + 4 * DIM + offs, eviction_policy="evict_first").to(
                tl.float32
            )
        else:
            valid = offs < DIM
            xv = tl.load(
                x_base + offs, mask=valid, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            r0 = tl.load(
                r_in_base + 0 * res_in_stride_h + offs,
                mask=valid,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            r1 = tl.load(
                r_in_base + 1 * res_in_stride_h + offs,
                mask=valid,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            r2 = tl.load(
                r_in_base + 2 * res_in_stride_h + offs,
                mask=valid,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            r3 = tl.load(
                r_in_base + 3 * res_in_stride_h + offs,
                mask=valid,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            val = tl.load(
                kv_base + 4 * DIM + offs,
                mask=valid,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)

        p0 = (
            (pm0 * xv + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        p1 = (
            (pm1 * xv + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        p2 = (
            (pm2 * xv + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        p3 = (
            (pm3 * xv + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3)
            .to(tl.bfloat16)
            .to(tl.float32)
        )

        o0 = (p0 + g0 * val).to(tl.bfloat16)
        o1 = (p1 + g1 * val).to(tl.bfloat16)
        o2 = (p2 + g2 * val).to(tl.bfloat16)
        o3 = (p3 + g3 * val).to(tl.bfloat16)

        if EVEN_D:
            tl.store(r_out_base + 0 * res_out_stride_h + offs, o0)
            tl.store(r_out_base + 1 * res_out_stride_h + offs, o1)
            tl.store(r_out_base + 2 * res_out_stride_h + offs, o2)
            tl.store(r_out_base + 3 * res_out_stride_h + offs, o3)
        else:
            valid = offs < DIM
            tl.store(r_out_base + 0 * res_out_stride_h + offs, o0, mask=valid)
            tl.store(r_out_base + 1 * res_out_stride_h + offs, o1, mask=valid)
            tl.store(r_out_base + 2 * res_out_stride_h + offs, o2, mask=valid)
            tl.store(r_out_base + 3 * res_out_stride_h + offs, o3, mask=valid)

        col = (
            (
                pre0 * o0.to(tl.float32)
                + pre1 * o1.to(tl.float32)
                + pre2 * o2.to(tl.float32)
                + pre3 * o3.to(tl.float32)
            )
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        if not EVEN_D:
            col = tl.where(offs < DIM, col, 0.0)
        c_sq += tl.sum(col * col, axis=0)

    # Order CTA-wide L1 visibility of `res_out` writes before Pass 3 reads them.
    tl.debug_barrier()
    inv_rms = tl.rsqrt(c_sq / DIM + norm_eps)

    # Pass 3: read L1/L2-hot `res_out`, apply collapse + RMSNorm, evict output.
    for d_start in tl.range(0, DIM, BLOCK_D):
        offs = d_start + tl.arange(0, BLOCK_D)
        if EVEN_D:
            o0 = tl.load(r_out_base + 0 * res_out_stride_h + offs).to(tl.float32)
            o1 = tl.load(r_out_base + 1 * res_out_stride_h + offs).to(tl.float32)
            o2 = tl.load(r_out_base + 2 * res_out_stride_h + offs).to(tl.float32)
            o3 = tl.load(r_out_base + 3 * res_out_stride_h + offs).to(tl.float32)
            nw = tl.load(norm_w_ptr + offs).to(tl.float32)
            col = (
                (pre0 * o0 + pre1 * o1 + pre2 * o2 + pre3 * o3)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            norm_bf16 = (col * inv_rms * nw).to(tl.bfloat16)
            tl.store(
                layer_base + offs,
                norm_bf16,
                eviction_policy="evict_first",
            )
            if EMIT_MXFP8:
                global_row = tok + mxfp8_row_offset
                y_g = tl.reshape(norm_bf16.to(tl.float32), [BLOCK_D // 32, 32])
                amax = tl.max(tl.abs(y_g), axis=1)
                scaled = amax * (1.0 / 448.0)
                bits = scaled.to(tl.uint32, bitcast=True)
                mant = bits & 0x7FFFFF
                bits = tl.where(mant != 0, (bits + 0x800000) & 0x7F800000, bits)
                sf = (bits >> 23) & 0xFF
                sf = tl.where(amax == 0.0, 127, sf)
                inv_bits = tl.where((sf == 0) | (sf >= 255), 0, (254 - sf) << 23)
                inv_scale = inv_bits.to(tl.float32, bitcast=True)
                q_codes = tl.reshape(
                    (y_g * inv_scale[:, None])
                    .to(tl.float8e4nv)
                    .to(tl.uint8, bitcast=True),
                    [BLOCK_D],
                )
                tl.store(
                    mxfp8_codes_ptr + global_row * DIM + offs,
                    q_codes,
                    eviction_policy="evict_first",
                )
                groups = (d_start // 32) + tl.arange(0, BLOCK_D // 32)
                k_tiles: tl.constexpr = (DIM // 32 + 3) // 4
                sf_off = (
                    ((global_row // 128) * k_tiles + (groups // 4)) * 512
                    + (global_row % 32) * 16
                    + ((global_row // 32) % 4) * 4
                    + (groups % 4)
                )
                tl.store(mxfp8_scales_ptr + sf_off, sf.to(tl.uint8))
        else:
            valid = offs < DIM
            o0 = tl.load(
                r_out_base + 0 * res_out_stride_h + offs, mask=valid, other=0.0
            ).to(tl.float32)
            o1 = tl.load(
                r_out_base + 1 * res_out_stride_h + offs, mask=valid, other=0.0
            ).to(tl.float32)
            o2 = tl.load(
                r_out_base + 2 * res_out_stride_h + offs, mask=valid, other=0.0
            ).to(tl.float32)
            o3 = tl.load(
                r_out_base + 3 * res_out_stride_h + offs, mask=valid, other=0.0
            ).to(tl.float32)
            nw = tl.load(norm_w_ptr + offs, mask=valid, other=0.0).to(tl.float32)
            col = (
                (pre0 * o0 + pre1 * o1 + pre2 * o2 + pre3 * o3)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            tl.store(
                layer_base + offs,
                (col * inv_rms * nw).to(tl.bfloat16),
                mask=valid,
                eviction_policy="evict_first",
            )
    if EMIT_MXFP8:
        if mxfp8_pad_rows > 0:
            if tok == 0:
                padded_rows = ((mxfp8_total_rows + 127) // 128) * 128
                pad_k_tiles: tl.constexpr = (DIM // 32 + 3) // 4
                zero_i64 = tl.full((), 0, dtype=tl.int64)
                sf_127 = tl.full([BLOCK_D // 32], 127, dtype=tl.uint8)
                sf_0 = tl.zeros([BLOCK_D // 32], dtype=tl.uint8)
                for pr in tl.range(mxfp8_total_rows, padded_rows):
                    pr64 = zero_i64 + pr
                    is_m16_pad = pr < mxfp8_pad_rows
                    fill_sf = tl.where(is_m16_pad, sf_127, sf_0)
                    for d_start in tl.range(0, DIM, BLOCK_D):
                        if is_m16_pad:
                            offs = d_start + tl.arange(0, BLOCK_D)
                            tl.store(
                                mxfp8_codes_ptr + pr64 * DIM + offs,
                                tl.zeros([BLOCK_D], dtype=tl.uint8),
                                eviction_policy="evict_first",
                            )
                        g_blk = (d_start // 32) + tl.arange(0, BLOCK_D // 32)
                        sf_off = (
                            ((pr64 // 128) * pad_k_tiles + (g_blk // 4)) * 512
                            + (pr64 % 32) * 16
                            + ((pr64 // 32) % 4) * 4
                            + (g_blk % 4)
                        )
                        tl.store(mxfp8_scales_ptr + sf_off, fill_sf)


def fused_mhc_post_engram_collapse_norm(
    x: torch.Tensor,
    residual_in: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    pre_mix: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    token_mask: torch.Tensor | None,
    residual_out: torch.Tensor,
    layer_out: torch.Tensor,
    *,
    engram_eps: float,
    clamp_value: float,
    norm_eps: float,
    aux_out: torch.Tensor | None = None,
    mxfp8_codes_out: torch.Tensor | None = None,
    mxfp8_scales_out: torch.Tensor | None = None,
    mxfp8_row_offset: int = 0,
    mxfp8_total_rows: int = 0,
    mxfp8_pad_rows: int = 0,
) -> None:
    """Run `_fused_mhc_post_engram_collapse_norm_kernel` for `hc_mult=4`."""
    num_tokens, hc_mult, dim = residual_in.shape
    assert hc_mult == 4
    assert x.shape == (num_tokens, dim) and x.stride(1) == 1
    assert residual_in.stride(2) == 1 and residual_out.stride(2) == 1
    assert post_mix.shape == (num_tokens, 4) and post_mix.stride(1) == 1
    assert comb_mix.shape == (num_tokens, 4, 4) and comb_mix.stride(2) == 1
    assert pre_mix.shape == (num_tokens, 4) and pre_mix.stride(1) == 1
    assert kv.shape == (num_tokens, 5 * dim) and kv.stride(1) == 1
    assert q_weight.shape == (4, dim) and q_weight.stride(1) == 1
    assert k_weight.shape == (4, dim) and k_weight.stride(1) == 1
    assert norm_weight.shape == (dim,) and norm_weight.stride(0) == 1
    assert residual_out.shape == (num_tokens, 4, dim)
    assert layer_out.shape == (num_tokens, dim) and layer_out.stride(1) == 1
    if num_tokens == 0:
        return
    write_aux = aux_out is not None
    if write_aux:
        assert aux_out is not None
        assert aux_out.shape == (num_tokens, dim) and aux_out.stride(1) == 1
    block_d = min(1024, triton.next_power_of_2(dim))
    emit_mxfp8 = (
        mxfp8_codes_out is not None
        and mxfp8_scales_out is not None
        and (dim % block_d) == 0
        and (dim % 128) == 0
    )
    mask_tensor = token_mask if token_mask is not None else x
    aux_tensor = aux_out if write_aux and aux_out is not None else layer_out
    codes_tensor = (
        mxfp8_codes_out.view(torch.uint8)
        if emit_mxfp8 and mxfp8_codes_out is not None
        else layer_out.view(torch.uint8)
    )
    scales_tensor = (
        mxfp8_scales_out
        if emit_mxfp8 and mxfp8_scales_out is not None
        else layer_out.view(torch.uint8)
    )
    total_rows_arg = mxfp8_total_rows if mxfp8_total_rows > 0 else num_tokens
    _fused_mhc_post_engram_collapse_norm_kernel[(num_tokens,)](
        x,
        residual_in,
        post_mix,
        comb_mix,
        pre_mix,
        kv,
        q_weight,
        k_weight,
        norm_weight,
        mask_tensor,
        residual_out,
        layer_out,
        aux_tensor,
        codes_tensor,
        scales_tensor,
        num_tokens,
        mxfp8_row_offset,
        total_rows_arg,
        mxfp8_pad_rows if emit_mxfp8 else 0,
        x.stride(0),
        residual_in.stride(0),
        residual_in.stride(1),
        post_mix.stride(0),
        comb_mix.stride(0),
        comb_mix.stride(1),
        pre_mix.stride(0),
        kv.stride(0),
        q_weight.stride(0),
        k_weight.stride(0),
        token_mask.stride(0) if token_mask is not None else 0,
        residual_out.stride(0),
        residual_out.stride(1),
        layer_out.stride(0),
        aux_tensor.stride(0),
        engram_eps,
        clamp_value,
        norm_eps,
        DIM=dim,
        BLOCK_D=block_d,
        EVEN_D=(dim % block_d) == 0,
        HAS_MASK=token_mask is not None,
        WRITE_AUX=write_aux,
        EMIT_MXFP8=emit_mxfp8,
        num_warps=4,
    )


@triton.jit(do_not_specialize=["num_kv_tokens"])
def _fused_engram_post_wkv_kernel(
    hidden_states,
    kv,
    q_weight,
    k_weight,
    token_mask,
    output,
    num_kv_tokens,
    hidden_stride_t,
    hidden_stride_h,
    hidden_stride_d,
    kv_stride_t,
    kv_stride_d,
    q_stride_h,
    q_stride_d,
    k_stride_h,
    k_stride_d,
    mask_stride,
    output_stride_t,
    output_stride_h,
    output_stride_d,
    eps,
    clamp_value,
    DIM: tl.constexpr,
    HC_MULT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_MASK: tl.constexpr,
):
    program_idx = tl.program_id(0)
    token_idx = program_idx // HC_MULT
    hc_idx = program_idx % HC_MULT
    token_idx = token_idx.to(tl.int64)
    source_idx = token_idx
    source_valid = source_idx < num_kv_tokens

    dim_offsets = tl.arange(0, BLOCK_SIZE)
    dim_valid = dim_offsets < DIM
    hidden = tl.load(
        hidden_states
        + token_idx * hidden_stride_t
        + hc_idx * hidden_stride_h
        + dim_offsets * hidden_stride_d,
        mask=dim_valid,
        other=0.0,
    ).to(tl.float32)
    key = tl.load(
        kv + source_idx * kv_stride_t + (hc_idx * DIM + dim_offsets) * kv_stride_d,
        mask=source_valid & dim_valid,
        other=0.0,
    ).to(tl.float32)
    q = tl.load(
        q_weight + hc_idx * q_stride_h + dim_offsets * q_stride_d,
        mask=dim_valid,
        other=0.0,
    ).to(tl.float32)
    k = tl.load(
        k_weight + hc_idx * k_stride_h + dim_offsets * k_stride_d,
        mask=dim_valid,
        other=0.0,
    ).to(tl.float32)

    hidden_rms = tl.rsqrt(tl.sum(hidden * hidden, axis=0) / DIM + eps)
    key_rms = tl.rsqrt(tl.sum(key * key, axis=0) / DIM + eps)
    dot = tl.sum(hidden * q * k * key, axis=0)
    dot *= hidden_rms * key_rms * tl.rsqrt(DIM * 1.0)
    gate_input = tl.sqrt(tl.maximum(tl.abs(dot), clamp_value))
    gate_input = tl.where(dot < 0.0, -gate_input, gate_input)
    gate = tl.sigmoid(gate_input)
    if HAS_MASK:
        active = tl.load(
            token_mask + source_idx * mask_stride,
            mask=source_valid,
            other=0,
        )
        gate = tl.where(active, gate, 0.0)

    value = tl.load(
        kv + source_idx * kv_stride_t + (HC_MULT * DIM + dim_offsets) * kv_stride_d,
        mask=source_valid & dim_valid,
        other=0.0,
    ).to(tl.float32)
    tl.store(
        output
        + token_idx * output_stride_t
        + hc_idx * output_stride_h
        + dim_offsets * output_stride_d,
        hidden + gate * value,
        mask=dim_valid,
    )


@triton.jit
def _engram_gate_partials_kernel(
    hidden_states,
    kv,
    q_weight,
    k_weight,
    send,
    send_f32,
    hidden_stride_t,
    hidden_stride_h,
    hidden_stride_d,
    kv_stride_t,
    kv_stride_d,
    q_stride_h,
    q_stride_d,
    k_stride_h,
    k_stride_d,
    send_stride_t,
    send_f32_stride_t,
    dim_start,
    WIDTH: tl.constexpr,
    HC_MULT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Pack one token's value slice and per-hc gate partial sums into `send`.

    `kv` holds this rank's `WIDTH` columns of every key and of the value. The
    row of `send` is the value slice followed by (sum key^2, sum hidden*q*k*key)
    as FP32 pairs, one per hc copy. Each program handles one hc copy, or the
    value slice, of one token.
    """
    program_idx = tl.program_id(0)
    token_idx = (program_idx // (HC_MULT + 1)).to(tl.int64)
    hc_idx = program_idx % (HC_MULT + 1)
    offsets = tl.arange(0, BLOCK_SIZE)
    valid = offsets < WIDTH
    if hc_idx == HC_MULT:
        value = tl.load(
            kv + token_idx * kv_stride_t + (HC_MULT * WIDTH + offsets) * kv_stride_d,
            mask=valid,
        )
        tl.store(send + token_idx * send_stride_t + offsets, value, mask=valid)
    else:
        hidden = tl.load(
            hidden_states
            + token_idx * hidden_stride_t
            + hc_idx * hidden_stride_h
            + (dim_start + offsets) * hidden_stride_d,
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        key = tl.load(
            kv + token_idx * kv_stride_t + (hc_idx * WIDTH + offsets) * kv_stride_d,
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        q = tl.load(
            q_weight + hc_idx * q_stride_h + (dim_start + offsets) * q_stride_d,
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        k = tl.load(
            k_weight + hc_idx * k_stride_h + (dim_start + offsets) * k_stride_d,
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        partials = send_f32 + token_idx * send_f32_stride_t + WIDTH // 2 + 2 * hc_idx
        tl.store(partials, tl.sum(key * key, axis=0))
        tl.store(partials + 1, tl.sum(hidden * q * k * key, axis=0))


@triton.jit(do_not_specialize=["num_tokens"])
def _engram_gate_finish_kernel(
    hidden_states,
    gathered,
    gathered_f32,
    token_mask,
    output,
    num_tokens,
    hidden_stride_t,
    hidden_stride_h,
    hidden_stride_d,
    gathered_stride_t,
    gathered_f32_stride_t,
    mask_stride,
    output_stride_t,
    output_stride_h,
    output_stride_d,
    eps,
    clamp_value,
    DIM: tl.constexpr,
    WIDTH: tl.constexpr,
    TP_SIZE: tl.constexpr,
    HC_MULT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_MASK: tl.constexpr,
):
    """`_fused_engram_post_wkv_kernel` on the rank-major rows the partials
    kernel packed, all-gathered along tokens."""
    program_idx = tl.program_id(0)
    token_idx = (program_idx // HC_MULT).to(tl.int64)
    hc_idx = program_idx % HC_MULT
    dim_offsets = tl.arange(0, BLOCK_SIZE)
    dim_valid = dim_offsets < DIM
    hidden = tl.load(
        hidden_states
        + token_idx * hidden_stride_t
        + hc_idx * hidden_stride_h
        + dim_offsets * hidden_stride_d,
        mask=dim_valid,
        other=0.0,
    ).to(tl.float32)

    key_sq = 0.0
    dot = 0.0
    for rank in tl.static_range(TP_SIZE):
        partials = (
            gathered_f32
            + (rank * num_tokens + token_idx) * gathered_f32_stride_t
            + WIDTH // 2
            + 2 * hc_idx
        )
        key_sq += tl.load(partials)
        dot += tl.load(partials + 1)

    hidden_rms = tl.rsqrt(tl.sum(hidden * hidden, axis=0) / DIM + eps)
    key_rms = tl.rsqrt(key_sq / DIM + eps)
    dot *= hidden_rms * key_rms * tl.rsqrt(DIM * 1.0)
    gate_input = tl.sqrt(tl.maximum(tl.abs(dot), clamp_value))
    gate_input = tl.where(dot < 0.0, -gate_input, gate_input)
    gate = tl.sigmoid(gate_input)
    if HAS_MASK:
        active = tl.load(token_mask + token_idx * mask_stride)
        gate = tl.where(active, gate, 0.0)

    value_rank = dim_offsets // WIDTH
    value = tl.load(
        gathered
        + (value_rank * num_tokens + token_idx) * gathered_stride_t
        + dim_offsets % WIDTH,
        mask=dim_valid,
        other=0.0,
    ).to(tl.float32)
    tl.store(
        output
        + token_idx * output_stride_t
        + hc_idx * output_stride_h
        + dim_offsets * output_stride_d,
        hidden + gate * value,
        mask=dim_valid,
    )


@triton.jit(do_not_specialize=["num_tokens", "token_start", "num_elements"])
def _engram_select_rows_kernel(
    gathered,
    output,
    num_tokens,
    token_start,
    num_elements,
    LOCAL_WIDTH: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tokens = token_start + offsets // WIDTH
    cols = offsets % WIDTH
    source = (cols // LOCAL_WIDTH * num_tokens + tokens) * LOCAL_WIDTH
    source += cols % LOCAL_WIDTH
    values = tl.load(
        gathered + source, (offsets < num_elements) & (tokens < num_tokens), other=0
    )
    tl.store(output + offsets, values, offsets < num_elements)


def _engram_select_rows(
    gathered: torch.Tensor,
    output: torch.Tensor,
    source_tokens: int,
    token_start: int,
    local_width: int,
) -> None:
    """Copy one token window out of a rank-major gathered buffer.

    Both gathers land rank-major (`[rank][token][local width]`); this walks the
    window the rank keeps and lays its ranks out side by side as width.
    """
    if output.numel() == 0:
        return
    _engram_select_rows_kernel[(triton.cdiv(output.numel(), 1024),)](
        gathered,
        output,
        source_tokens,
        token_start,
        output.numel(),
        local_width,
        output.shape[1] * output.shape[2],
        BLOCK_SIZE=1024,
    )


def _gather_engram_rows(staged: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """Exchange DP tokens for heads, retaining only this replica's tokens."""
    dp_group = get_engram_dp_group()
    assert dp_group is not None
    slot, remainder = divmod(staged.shape[0], dp_group.world_size)
    assert remainder == 0 and 0 <= num_tokens <= slot
    gathered = dp_group.all_gather(staged, dim=0)
    local_heads, dim = staged.shape[1:]
    rows = staged.new_empty((num_tokens, dp_group.world_size * local_heads, dim))
    _engram_select_rows(
        gathered,
        rows,
        staged.shape[0],
        dp_group.rank_in_group * slot,
        local_heads * dim,
    )
    return rows


@triton.jit(do_not_specialize=["num_tokens"])
def _engram_unpack_fp8_kernel(
    packed,
    values,
    scales,
    num_tokens,
    values_stride,
    scales_stride,
    HEADS: tl.constexpr,
    LOCAL_HEADS: tl.constexpr,
    LAYERS: tl.constexpr,
    RANK: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    PEER: tl.constexpr,
):
    """Split `[rank][token][layer][local head]` packed rows into MXFP8 values and
    F8_128x4 scales, one layer per grid column; `packed` holds per-rank
    pointers if PEER. Scales past `num_tokens` zero-pad the 128-row tile.
    """
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    layer = tl.program_id(1).to(tl.int64)
    token, head = row // HEADS, row % HEADS
    if PEER:
        src = tl.load(packed + head // LOCAL_HEADS)
        src = tl.multiple_of(src, DIM // 32).to(tl.pointer_type(tl.uint8))
        source = RANK * num_tokens + token
    else:
        src = packed
        source = head // LOCAL_HEADS * num_tokens + token
    source = (source * LAYERS + layer) * LOCAL_HEADS + head % LOCAL_HEADS
    # Packed rows are only scale-width aligned.
    src += tl.multiple_of(source * (DIM + DIM // 32), DIM // 32)
    valid = token < num_tokens
    cols = tl.arange(0, DIM)
    data = tl.load(src[:, None] + cols[None, :], mask=valid[:, None], other=0)
    values += layer * values_stride + row * DIM
    tl.store(values[:, None] + cols[None, :], data, mask=valid[:, None])
    scale_cols = tl.arange(0, DIM // 32)
    scale = tl.load(
        src[:, None] + DIM + scale_cols[None, :], mask=valid[:, None], other=0
    )
    group = head[:, None] * (DIM // 32) + scale_cols[None, :]
    offset = mxfp8_scale_offset(token[:, None], group, HEADS * DIM // 32)
    tl.store(scales + layer * scales_stride + offset, scale)


class EngramBatch:
    """Stage every Engram layer's WKV input as MXFP8 with one exchange."""

    def __init__(self, layers: list["Engram"], max_tokens: int) -> None:
        first = layers[0].layer_hash_index
        hash_indices = [layer.layer_hash_index for layer in layers]
        assert hash_indices == list(range(first, first + len(layers)))
        self.layers = layers
        table = layers[0].embed_tokens
        device = layers[0].staged_rows.device
        vllm_config = get_current_vllm_config_or_none()
        num_ubatches = (
            get_num_ubatches(vllm_config.parallel_config)
            if vllm_config is not None
            else 1
        )
        self.num_ubatches = max(1, int(num_ubatches))
        self.packed_rows = torch.empty(
            max_tokens * table.dp_size,
            len(layers),
            table.part_n_hash_cols,
            table.dim + table.dim // 32,
            dtype=torch.uint8,
            device=device,
        )
        # Same allocator as the send buffer: NCCL hangs this all-to-all when its
        # buffers mix the cumem pool and the caching allocator.
        self.exchanged_rows = torch.empty_like(self.packed_rows)
        width = table.n_hash_cols * table.dim
        self.fp8_values = torch.empty(
            self.num_ubatches,
            len(layers),
            max_tokens,
            width,
            dtype=torch.uint8,
            device=device,
        )
        self.fp8_scales = torch.empty(
            self.num_ubatches,
            len(layers),
            mxfp8_scale_bytes(max_tokens, width),
            dtype=torch.uint8,
            device=device,
        )
        max_peer_slot = min(max_tokens, ENGRAM_A2A_MIN_SLOT - 1)
        self._max_peer_slot = max_peer_slot
        self.peer_exchange = None
        if table.cpu_offload and device.type != "meta":
            from vllm.models.deepseek_v41.nvidia.ops.engram_peer import (
                EngramPeerExchange,
            )

            self.peer_exchange = EngramPeerExchange.create(layers, max_peer_slot)
        for layer in layers:
            layer._batch = self
            # The layers read this batch's staging instead of their BF16 rows.
            layer.staged_rows = layer.staged_rows.new_empty(
                (0, *layer.staged_rows.shape[1:])
            )

    def materialize(self, device: torch.device) -> None:
        """Materialize staging buffers created under meta init onto `device`."""
        if self.packed_rows.is_meta:
            self.packed_rows = torch.empty_like(self.packed_rows, device=device)
            self.exchanged_rows = torch.empty_like(self.exchanged_rows, device=device)
            self.fp8_values = torch.empty_like(self.fp8_values, device=device)
            self.fp8_scales = torch.empty_like(self.fp8_scales, device=device)
        for layer in self.layers:
            if layer.staged_rows.is_meta:
                layer.staged_rows = torch.empty_like(layer.staged_rows, device=device)
        if (
            self.peer_exchange is None
            and self.layers[0].embed_tokens.cpu_offload
            and device.type == "cuda"
        ):
            from vllm.models.deepseek_v41.nvidia.ops.engram_peer import (
                EngramPeerExchange,
            )

            self.peer_exchange = EngramPeerExchange.create(
                self.layers, self._max_peer_slot
            )

    @classmethod
    def create(cls, layers: list["Engram"], max_tokens: int) -> "EngramBatch | None":
        """Batch DP-sharded tables whose WKV takes FlashInfer MXFP8 input."""
        if not layers:
            return None
        table = layers[0].embed_tokens
        if (
            table.dp_size == 1
            or any(layer.embed_tokens.packed_fp4 for layer in layers)
            or table.tp_size > 1
            or table.dim % 128
            or get_current_vllm_config().lora_config is not None
            or not can_fuse_query_quant([layer.wkv for layer in layers])
        ):
            return None
        return cls(layers, max_tokens)

    def prepare_embeddings(self, hashes: torch.Tensor) -> None:
        """Stage every layer's WKV input before the decoder layers.

        DP-sharded tables decide on the group's slot, so every rank agrees.
        """
        slot = engram_gathered_num_tokens()
        peer = self.peer_exchange is not None and slot < ENGRAM_A2A_MIN_SLOT
        self._stage(hashes if peer else gather_engram_hashes(hashes), slot, peer)

    @eager_break_during_capture
    def _stage(self, hashes: torch.Tensor, slot: int, peer: bool) -> None:
        if slot == 0:
            return
        if peer:
            assert self.peer_exchange is not None
            rows = self.peer_exchange.exchange(hashes, slot)
            rank = self.peer_exchange.dp_rank
        else:
            rows, rank = self.packed_rows[: hashes.shape[0]], 0
            for index, layer in enumerate(self.layers):
                layer.embed_tokens.lookup(
                    hashes[:, layer.layer_hash_index], rows[:, index]
                )
            group = get_engram_dp_group()
            assert group is not None
            sent, rows = rows, self.exchanged_rows[: rows.shape[0]]
            torch.distributed.all_to_all_single(rows, sent, group=group.device_group)
        table = self.layers[0].embed_tokens
        heads = table.n_hash_cols
        ubatch_idx = dbo_current_ubatch_id() if self.num_ubatches > 1 else 0
        fp8_values = self.fp8_values[ubatch_idx]
        fp8_scales = self.fp8_scales[ubatch_idx]
        grid = (triton.cdiv(slot, 128) * 128 * heads // 16, len(self.layers))
        _engram_unpack_fp8_kernel[grid](
            rows,
            fp8_values,
            fp8_scales,
            slot,
            fp8_values.stride(0),
            fp8_scales.stride(0),
            HEADS=heads,
            LOCAL_HEADS=table.part_n_hash_cols,
            LAYERS=len(self.layers),
            RANK=rank,
            DIM=table.dim,
            BLOCK=16,
            PEER=peer,
        )

    def wkv_input(self, layer: "Engram", num_tokens: int) -> QuantizedActivation:
        ubatch_idx = dbo_current_ubatch_id() if self.num_ubatches > 1 else 0
        index = layer.layer_hash_index - self.layers[0].layer_hash_index
        values = self.fp8_values[ubatch_idx, index, :num_tokens].view(
            torch.float8_e4m3fn
        )
        return QuantizedActivation(
            values,
            self.fp8_scales[
                ubatch_idx, index, : mxfp8_scale_bytes(num_tokens, values.shape[1])
            ],
            torch.bfloat16,
            values.shape,
            kMxfp8Dynamic,
        )


class Engram(nn.Module):
    """Writes an n-gram lookup into the residual stream, gated by how well it
    matches that stream.

    The hash ids fetch `n_hash_cols` rows; `wkv` turns them into one key per
    hc copy plus a shared value. The gate is a normalized dot product of the
    stream against the key, signed-sqrt'ed before the sigmoid (matching the
    training kernel).
    """

    _prefetch_stream: torch.cuda.Stream | None = None
    # Per microbatch, from its first lookup on.
    _prefetch_done: dict[int, torch.cuda.Event] | None = None
    _batch: EngramBatch | None = None
    # A model's own TP all-gather of a 2-D tensor's last dimension for the
    # TP-sharded heads and wkv output (set_column_gather); None uses the TP
    # group's.
    _gather_columns: Callable[[torch.Tensor], torch.Tensor] | None = None
    # Ranks whose dim slices make up one `wkv` output row (1 = replicated).
    kv_shards: int = 1
    # Packed value-slice + gate-partial shard width (`all_gather_widths`).
    tp_all_gather_width: int | None = None

    def __init__(
        self,
        config,
        quant_config: QuantizationConfig | None,
        layout: EngramLayout,
        layer_hash_index: int,
        use_sequence_parallel: bool,
        prefix: str,
        prefetch_stream: torch.cuda.Stream | None = None,
        row_parallel_wkv: bool = False,
        shard_wkv_gate: bool = False,
    ) -> None:
        super().__init__()
        # Layers sharing one stream serialize their offloaded lookups, so they
        # take turns instead of jointly starving decoder compute of SMs.
        self._prefetch_stream = prefetch_stream
        self.layer_hash_index = layer_hash_index
        self.layer_id = layout.layer_ids[layer_hash_index]
        self.dim = config.hidden_size
        self.hc_mult = config.hc_mult
        self.eps = config.rms_norm_eps
        self.clamp_value = 1e-6
        self.use_sequence_parallel = use_sequence_parallel
        self._shard_wkv_gate = shard_wkv_gate

        # Named ``embed_tokens`` so the checkpoint's ``engram.embed.weight``
        # survives the mapper's ``embed.weight`` -> ``embed_tokens.weight``
        # suffix rule.
        self.embed_tokens = self._create_embedding(layout, layer_hash_index)
        n_hash_cols = (layout.max_ngram_size - 1) * layout.n_heads
        self.wkv = self._create_wkv(
            n_hash_cols * layout.head_dim, quant_config, f"{prefix}.wkv"
        )
        self.wkv_row = (
            self._create_wkv_row(
                n_hash_cols * layout.head_dim, quant_config, f"{prefix}.wkv"
            )
            if row_parallel_wkv
            else None
        )
        self.q_weight = nn.Parameter(
            torch.empty(self.hc_mult, self.dim, dtype=torch.bfloat16),
            requires_grad=False,
        )
        self.k_weight = nn.Parameter(
            torch.empty(self.hc_mult, self.dim, dtype=torch.bfloat16),
            requires_grad=False,
        )

        max_tokens = get_current_vllm_config().scheduler_config.max_num_batched_tokens
        self._init_staging(max_tokens, layout.head_dim)

    def _can_shard_wkv_gate(
        self, quant_config: QuantizationConfig | None, tp_size: int
    ) -> bool:
        if not self._shard_wkv_gate or tp_size <= 1 or self.use_sequence_parallel:
            return False
        if self.dim % tp_size != 0:
            return False
        width = self.dim // tp_size
        if width % 2 != 0:
            return False
        weight_block_size = getattr(quant_config, "weight_block_size", None)
        block_n = weight_block_size[0] if weight_block_size else 1
        return width % block_n == 0

    def _create_wkv(
        self, input_size: int, quant_config: QuantizationConfig | None, prefix: str
    ) -> ColumnParallelLinear:
        tp_size = get_tensor_model_parallel_world_size()
        if self._can_shard_wkv_gate(quant_config, tp_size):
            # Each rank keeps one dim slice of every key and of the value; the
            # gate only needs per-token sums over dim, so ranks exchange those
            # and their value slices instead of replicating the full projection.
            self.kv_shards = tp_size
            self.tp_all_gather_width = self.dim // tp_size + 4 * self.hc_mult
            return MergedColumnParallelLinear(
                input_size,
                [self.dim] * (self.hc_mult + 1),
                bias=False,
                gather_output=False,
                quant_config=quant_config,
                return_bias=False,
                prefix=prefix,
            )
        # Each rank consumes the full key/value vector. Replicate this small
        # projection to avoid gathering its much larger token activations.
        return ColumnParallelLinear(
            input_size,
            self.dim * (self.hc_mult + 1),
            bias=False,
            gather_output=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=prefix,
            disable_tp=True,
        )

    def _create_wkv_row(
        self, input_size: int, quant_config: QuantizationConfig | None, prefix: str
    ) -> RowParallelLinear | None:
        """`wkv` split by input rows over the TP ranks that hold the heads.

        A step of up to `ROW_PARALLEL_WKV_MAX_ROWS` rows multiplies each
        rank's own heads by its rows of the weight and all-reduces the
        result: it reads 1/TP of the weight and gathers no heads. The model
        loads the checkpoint's `wkv` into both layers.
        """
        table = self.embed_tokens
        if (
            table.tp_size == 1
            or table.dp_size > 1
            or self.use_sequence_parallel
            or table.n_hash_cols % table.tp_size
        ):
            return None
        return RowParallelLinear(
            input_size,
            self.dim * (self.hc_mult + 1),
            bias=False,
            input_is_parallel=True,
            quant_config=quant_config,
            return_bias=False,
            prefix=prefix,
        )

    def _create_embedding(
        self, layout: EngramLayout, layer_hash_index: int
    ) -> ParallelEngramEmbedding:
        engram_config = get_current_vllm_config().engram_config
        assert engram_config is not None
        dp_shared_memory = bool(engram_config.dp_shared_memory)
        dp_shared_memory_per_numa = dp_shared_memory and (
            bool(engram_config.dp_shared_memory_per_numa)
            or bool(envs.VLLM_ENGRAM_DP_SHARED_MEMORY_PER_NUMA)
        )
        return ParallelEngramEmbedding(
            layout.num_embeddings[layer_hash_index],
            layout.head_dim,
            tuple(size for order in layout.primes[layer_hash_index] for size in order),
            cpu_offload=engram_config.cpu_offload,
            dp_shared_memory=dp_shared_memory,
            dp_shared_memory_per_numa=dp_shared_memory_per_numa,
            use_thp=engram_config.use_thp,
            packed_fp4=layout.packed_fp4,
        )

    def _init_staging(self, max_tokens: int, head_dim: int) -> None:
        # Persistent storage keeps lookup addresses stable across graph replays.
        # A microbatch stages its tokens at their rows of the step's batch.
        self.staged_rows = torch.empty(
            max_tokens * self.embed_tokens.dp_size,
            self.embed_tokens.part_n_hash_cols,
            head_dim,
            dtype=torch.bfloat16,
        )
        if not self.embed_tokens.cpu_offload:
            self._prefetch_stream = None
            return
        if self._prefetch_stream is None and not self.staged_rows.is_meta:
            self._prefetch_stream = torch.cuda.Stream(device=self.staged_rows.device)
        self._prefetch_done = {}

    def process_weights_after_loading(self) -> None:
        if self.staged_rows.is_meta and not self.q_weight.is_meta:
            device = self.q_weight.device
            self.staged_rows = torch.empty_like(self.staged_rows, device=device)
        if (
            self.embed_tokens.cpu_offload
            and self._prefetch_stream is None
            and self.staged_rows.is_cuda
        ):
            self._prefetch_stream = torch.cuda.Stream(device=self.staged_rows.device)

    def prepare_embeddings(self, hash_ids: torch.Tensor) -> None:
        """Look up, or prefetch from host memory, rows before the decoder layers
        consume them; DP-sharded tables take the group's gathered hash IDs."""
        start = dbo_current_ubatch_token_offset() * self.embed_tokens.dp_size
        rows = self.staged_rows[start : start + hash_ids.shape[0]]
        assert rows.shape[0] == hash_ids.shape[0], "engram staging buffer too small"
        if self._prefetch_stream is None:
            self.embed_tokens.lookup(hash_ids, rows)
        else:
            self._start_prefetch(hash_ids, rows)

    @eager_break_during_capture
    def _start_prefetch(self, hash_ids: torch.Tensor, rows: torch.Tensor) -> None:
        # Eager boundaries let the lookup span piecewise graph segments, and
        # decide per replay (on the replay stream) whether it runs inline.
        num_tokens = hash_ids.shape[0]
        # All DP ranks must agree, or EP collectives wait on the slowest one.
        if is_forward_context_available() and (dp := get_forward_context().dp_metadata):
            num_tokens = int(dp.num_tokens_across_dp_cpu.max())
        current = stream = torch.cuda.current_stream()
        # Big lookups stall persistent main-stream kernels anyway: run them inline.
        _, inline_min_tokens = _engram_lookup_thresholds(hash_ids.device)
        if inline_min_tokens is not None and num_tokens >= inline_min_tokens:
            self.embed_tokens.lookup(hash_ids, rows)
        else:
            stream = self._prefetch_stream
            capturing = torch.cuda.is_current_stream_capturing()
            if not capturing or envs.VLLM_DSV41_ENGRAM_CG_COMPUTE_AUX_STREAM:
                from vllm.utils.cuda_green_ctx import (
                    get_cached_compute_aux_stream,
                    get_or_create_compute_aux_stream,
                )

                aux_stream = (
                    get_cached_compute_aux_stream(hash_ids.device)
                    if capturing
                    else get_or_create_compute_aux_stream(hash_ids.device)
                )
                if aux_stream is not None:
                    stream = aux_stream
            assert stream is not None
            stream.wait_stream(current)
            # Keep temporary hash storage alive until lookup finishes reading it.
            hash_ids.record_stream(stream)
            with torch.cuda.stream(stream):
                self.embed_tokens.lookup(hash_ids, rows, background=True)
        self.prefetch_event().record(stream)

    def prefetch_event(self) -> torch.cuda.Event:
        """The event of the calling microbatch's host lookup."""
        assert self._prefetch_done is not None
        ubatch = dbo_current_ubatch_id()
        event = self._prefetch_done.get(ubatch)
        if event is None:
            event = self._prefetch_done[ubatch] = torch.cuda.Event()
        return event

    @eager_break_during_capture
    def _finish_prefetch(self, event: torch.cuda.Event) -> None:
        # Wait for this layer's lookup only, not for later layers on the stream.
        torch.cuda.current_stream().wait_event(event)

    def prefetch_reserved_ctas(self, device: torch.device) -> int:
        """CTAs reserved on compute GreenCtx SMs by background host prefetch."""
        if not self.embed_tokens.cpu_offload or self._prefetch_stream is None:
            return 0
        grid, _, _ = _engram_lookup_launch_config(
            rows=max(1, self.embed_tokens.part_n_hash_cols * 256),
            num_sms=self.embed_tokens._num_sms,
            cpu_offload=True,
            background=True,
        )
        return int(grid)

    def _ready_rows(self, num_tokens: int) -> torch.Tensor:
        if self._prefetch_done is not None:
            self._finish_prefetch(self.prefetch_event())
        start = dbo_current_ubatch_token_offset() * self.embed_tokens.dp_size
        if self.embed_tokens.dp_size > 1:
            slot = engram_gathered_num_tokens()
            staged = self.staged_rows[start : start + slot * self.embed_tokens.dp_size]
            return _gather_engram_rows(staged, num_tokens)
        return self.staged_rows[start : start + num_tokens]

    def set_column_gather(self, gather: Callable[[torch.Tensor], torch.Tensor]) -> None:
        """All-gather the TP-sharded heads and wkv output with `gather` (a
        2-D tensor's last dimension, every rank's columns side by side)
        instead of the TP group's all-gather. For TP-sharded tables without
        sequence parallelism or a DP-shared table."""
        assert self.embed_tokens.tp_size > 1 and self.embed_tokens.dp_size == 1
        assert not self.use_sequence_parallel and self._batch is None
        assert self.kv_shards == 1
        self._gather_columns = gather
        self.wkv.gather_output = False

    def embed(self, hash_ids: torch.Tensor) -> torch.Tensor:
        """Gather heads, returning only local tokens when SP is enabled."""
        rows = self._ready_rows(hash_ids.shape[0])
        if self.embed_tokens.tp_size == 1:
            return rows[:, : self.embed_tokens.n_hash_cols]
        if self._gather_columns is not None:
            dim = rows.shape[-1]
            rows = self._gather_columns(rows.flatten(1)).unflatten(1, (-1, dim))
            return rows[:, : self.embed_tokens.n_hash_cols]
        if self.use_sequence_parallel:
            tp_size = self.embed_tokens.tp_size
            num_tokens, local_heads, dim = rows.shape
            gathered = tensor_model_parallel_all_gather(rows, dim=0)
            chunk = (num_tokens + tp_size - 1) // tp_size
            out = rows.new_empty((chunk, self.embed_tokens.n_hash_cols, dim))
            _engram_select_rows(
                gathered,
                out,
                num_tokens,
                get_tensor_model_parallel_rank() * chunk,
                local_heads * dim,
            )
            return out
        rows = tensor_model_parallel_all_gather(rows, dim=1)
        return rows[:, : self.embed_tokens.n_hash_cols]

    def try_precompute_wkv_cublas(
        self,
        hash_ids: torch.Tensor,
        *,
        allow_capture: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | None:
        """Precompute `wkv` via non-persistent cuBLASLt so it overlaps cleanly
        with a pending deferred final-chunk RDMA combine (`C(last)`)."""
        if (
            type(self) is not Engram
            or self._batch is not None
            or self.kv_shards != 1
            or self._gather_columns is not None
            or self.use_sequence_parallel
            or self.embed_tokens.tp_size != 1
            or self.embed_tokens.dp_size != 1
        ):
            return None
        num_kv_tokens = int(hash_ids.shape[0])
        if num_kv_tokens < 16 or (
            self.wkv_row is not None and num_kv_tokens <= ROW_PARALLEL_WKV_MAX_ROWS
        ):
            return None
        if (
            type(self.wkv) is not ColumnParallelLinear
            or getattr(self.wkv, "requires_unquantized_input", False)
            or getattr(self.wkv, "bias", None) is not None
            or getattr(self.wkv, "gather_output", False)
            or getattr(self.wkv, "return_bias", True)
            or int(self.wkv.output_size_per_partition) != (self.hc_mult + 1) * self.dim
            or envs.VLLM_BATCH_INVARIANT
            or torch.compiler.is_compiling()
            or not hash_ids.is_cuda
        ):
            return None
        try:
            from vllm.model_executor.kernels.linear.mxfp8.b12x import (
                B12xMxfp8LinearKernel,
                apply_cublas_mxfp8_packed_linear_out,
            )
        except ImportError:
            return None
        qm = getattr(self.wkv, "quant_method", None)
        kernel = getattr(qm, "kernel", None)
        if kernel is None:
            kernel = getattr(getattr(qm, "scheme", None), "kernel", None)
        if type(kernel) is not B12xMxfp8LinearKernel:
            return None
        if getattr(self.wkv, "b12x_mxfp8_packed_weight", None) is None:
            return None
        if not allow_capture and torch.cuda.is_current_stream_capturing():
            return None

        emb = self.embed(hash_ids).flatten(-2)
        if emb.dtype != torch.bfloat16:
            return None
        if not emb.is_contiguous():
            emb = emb.contiguous()

        if _hybrid_wkv_enabled():
            head_target = _wkv_head_rows()
            if num_kv_tokens >= head_target + 1024:
                head = head_target
            else:
                head = (num_kv_tokens // 16) * 16
        else:
            head = (num_kv_tokens // 16) * 16
        kv_head = torch.empty(
            (head, int(self.wkv.output_size_per_partition)),
            dtype=emb.dtype,
            device=emb.device,
        )
        ok = apply_cublas_mxfp8_packed_linear_out(
            self.wkv, emb[:head], kv_head, allow_capture=allow_capture
        )
        if not ok:
            return None
        if head < num_kv_tokens:
            logger.info_once(
                "Engram hybrid wkv overlap active (cuBLASLt head=%d + b12x tail=%d)",
                head,
                num_kv_tokens - head,
            )
            return (kv_head, emb[head:])
        logger.info_once("Engram wkv cuBLASLt overlap with deferred C(last) active")
        return (kv_head, None)

    def can_use_fused_mhc_post_pre(self) -> bool:
        return (
            type(self) is Engram
            and self._batch is None
            and self.kv_shards == 1
            and self._gather_columns is None
            and not self.use_sequence_parallel
            and self.embed_tokens.tp_size == 1
            and self.embed_tokens.dp_size == 1
            and self.hc_mult == 4
        )

    def compute_wkv_unsharded(self, hash_ids: torch.Tensor) -> torch.Tensor:
        num_kv_tokens = int(hash_ids.shape[0])
        if self.wkv_row is not None and num_kv_tokens <= ROW_PARALLEL_WKV_MAX_ROWS:
            return self.wkv_row(self._ready_rows(num_kv_tokens).flatten(1))
        return self.wkv(self.embed(hash_ids).flatten(-2))

    def finish_from_precomputed_wkv(
        self,
        hidden_states: torch.Tensor,
        kv: torch.Tensor,
        emb_tail: torch.Tensor | None,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        head = int(kv.shape[0])
        tail = int(emb_tail.shape[0]) if emb_tail is not None else 0
        num_kv_tokens = head + tail
        assert hidden_states.shape[0] == num_kv_tokens
        assert token_mask is None or token_mask.shape == (num_kv_tokens,)
        if emb_tail is None:
            return self._post_wkv(
                hidden_states, kv, token_mask, num_kv_tokens, sharded=False
            )
        output = torch.empty_like(hidden_states)
        self._post_wkv_into(
            hidden_states[:head],
            kv,
            token_mask[:head] if token_mask is not None else None,
            head,
            output[:head],
        )
        del kv
        kv_tail = self.wkv(emb_tail)
        del emb_tail
        self._post_wkv_into(
            hidden_states[head:],
            kv_tail,
            token_mask[head:] if token_mask is not None else None,
            tail,
            output[head:],
        )
        del kv_tail
        return output

    def forward(
        self,
        hidden_states: torch.Tensor,
        hash_ids: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """hidden_states: [T, hc_mult, dim]; hash_ids: [T, n_hash_cols] (all
        tokens, pre sequence-parallel shard); token_mask: [T], False shuts
        the gate so those positions pass through untouched."""
        num_kv_tokens = hash_ids.shape[0]
        sharded_kv = self.kv_shards > 1
        if self._batch is not None:
            kv = self.wkv(self._batch.wkv_input(self, num_kv_tokens))
        elif self.wkv_row is not None and num_kv_tokens <= ROW_PARALLEL_WKV_MAX_ROWS:
            kv = self.wkv_row(self._ready_rows(num_kv_tokens).flatten(1))
            sharded_kv = False
        else:
            kv = self.wkv(self.embed(hash_ids).flatten(-2))
            if self._gather_columns is not None:
                kv = self._gather_columns(kv)
        assert token_mask is None or token_mask.shape == (num_kv_tokens,)
        if self.use_sequence_parallel:
            tp_size = get_tensor_model_parallel_world_size()
            tp_rank = get_tensor_model_parallel_rank()
            shard_size = (num_kv_tokens + tp_size - 1) // tp_size
            assert hidden_states.shape[0] == shard_size
            start = min(tp_rank * shard_size, num_kv_tokens)
            num_kv_tokens = min(shard_size, num_kv_tokens - start)
            if token_mask is not None:
                token_mask = token_mask[start : start + num_kv_tokens]
            if kv.shape[0] > shard_size:
                # A batched lookup (EngramBatch) yields every token's rows.
                kv = kv[start : start + num_kv_tokens]

        return self._post_wkv(
            hidden_states, kv, token_mask, num_kv_tokens, sharded=sharded_kv
        )

    def _post_wkv(
        self,
        hidden_states: torch.Tensor,
        kv: torch.Tensor,
        token_mask: torch.Tensor | None,
        num_kv_tokens: int,
        *,
        sharded: bool | None = None,
    ) -> torch.Tensor:
        """The gated update from the `wkv` output of `num_kv_tokens` tokens."""
        if sharded is None:
            sharded = self.kv_shards > 1
        if sharded:
            return self._post_wkv_sharded(hidden_states, kv, token_mask)
        num_tokens, hc_mult, dim = hidden_states.shape
        assert hc_mult == self.hc_mult and dim == self.dim
        assert kv.ndim == 2 and kv.shape[1] == (hc_mult + 1) * dim
        output = torch.empty_like(hidden_states)
        self._post_wkv_into(hidden_states, kv, token_mask, num_kv_tokens, output)
        return output

    def _post_wkv_into(
        self,
        hidden_states: torch.Tensor,
        kv: torch.Tensor,
        token_mask: torch.Tensor | None,
        num_kv_tokens: int,
        output: torch.Tensor,
    ) -> None:
        num_tokens, hc_mult, dim = hidden_states.shape
        assert hc_mult == self.hc_mult and dim == self.dim
        assert kv.ndim == 2 and kv.shape[1] == (hc_mult + 1) * dim
        assert output.shape == hidden_states.shape
        if num_tokens == 0:
            return

        block_size = triton.next_power_of_2(dim)
        num_warps = 8 if block_size >= 2048 else 4
        mask = token_mask if token_mask is not None else hidden_states
        _fused_engram_post_wkv_kernel[(num_tokens * hc_mult,)](
            hidden_states,
            kv,
            self.q_weight,
            self.k_weight,
            mask,
            output,
            num_kv_tokens,
            hidden_states.stride(0),
            hidden_states.stride(1),
            hidden_states.stride(2),
            kv.stride(0),
            kv.stride(1),
            self.q_weight.stride(0),
            self.q_weight.stride(1),
            self.k_weight.stride(0),
            self.k_weight.stride(1),
            token_mask.stride(0) if token_mask is not None else 0,
            output.stride(0),
            output.stride(1),
            output.stride(2),
            self.eps,
            self.clamp_value,
            DIM=dim,
            HC_MULT=hc_mult,
            BLOCK_SIZE=block_size,
            HAS_MASK=token_mask is not None,
            num_warps=num_warps,
        )

    def _post_wkv_sharded(
        self,
        hidden_states: torch.Tensor,
        kv: torch.Tensor,
        token_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Gated update from each TP rank's dim slice of keys and value: one
        dim-0 all-gather exchanges value slices and FP32 gate partial sums."""
        num_tokens, hc_mult, dim = hidden_states.shape
        width = dim // self.kv_shards
        assert hc_mult == self.hc_mult and dim == self.dim
        assert kv.element_size() == 2
        assert kv.shape == (num_tokens, (hc_mult + 1) * width)
        assert token_mask is None or token_mask.shape == (num_tokens,)
        output = torch.empty_like(hidden_states)
        if num_tokens == 0:
            return output

        # [value slice | FP32 (sum key^2, sum hidden*q*k*key) per hc] per token.
        send = kv.new_empty(num_tokens, width + 4 * hc_mult)
        send_f32 = send.view(torch.float32)
        _engram_gate_partials_kernel[(num_tokens * (hc_mult + 1),)](
            hidden_states,
            kv,
            self.q_weight,
            self.k_weight,
            send,
            send_f32,
            hidden_states.stride(0),
            hidden_states.stride(1),
            hidden_states.stride(2),
            kv.stride(0),
            kv.stride(1),
            self.q_weight.stride(0),
            self.q_weight.stride(1),
            self.k_weight.stride(0),
            self.k_weight.stride(1),
            send.stride(0),
            send_f32.stride(0),
            get_tensor_model_parallel_rank() * width,
            WIDTH=width,
            HC_MULT=hc_mult,
            BLOCK_SIZE=triton.next_power_of_2(width),
            num_warps=4,
        )
        gathered = tensor_model_parallel_all_gather(send, dim=0)
        gathered_f32 = gathered.view(torch.float32)

        block_size = triton.next_power_of_2(dim)
        _engram_gate_finish_kernel[(num_tokens * hc_mult,)](
            hidden_states,
            gathered,
            gathered_f32,
            token_mask if token_mask is not None else hidden_states,
            output,
            num_tokens,
            hidden_states.stride(0),
            hidden_states.stride(1),
            hidden_states.stride(2),
            gathered.stride(0),
            gathered_f32.stride(0),
            token_mask.stride(0) if token_mask is not None else 0,
            output.stride(0),
            output.stride(1),
            output.stride(2),
            self.eps,
            self.clamp_value,
            DIM=dim,
            WIDTH=width,
            TP_SIZE=self.kv_shards,
            HC_MULT=hc_mult,
            BLOCK_SIZE=block_size,
            HAS_MASK=token_mask is not None,
            num_warps=8 if block_size >= 2048 else 4,
        )
        return output
