// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Prompt block hashes computed in the frontend, so that the engine doesn't
//! hash long prompts on its input thread.
//!
//! Each hash must be byte-identical to the engine's own, because the engine
//! chains the hashes of blocks completed by outputs onto them, and because KV
//! connectors and KV-event consumers compare them across instances.
//!
//! Original Python definitions:
//! - `hash_block_tokens`, `generate_block_hash_extra_keys` and
//!   `get_request_block_hasher`:
//!   <https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/kv_cache_utils.py>
//! - `sha256`, `sha256_cbor`, `xxhash`, and `xxhash_cbor`:
//!   <https://github.com/vllm-project/vllm/blob/main/vllm/utils/hashing.py>

use std::sync::Arc;

use sha2::{Digest, Sha256};
use tracing::warn;
use twox_hash::XxHash3_128;

use crate::protocol::handshake::PrefixHashConfig;
use crate::protocol::request::{BlockHash, EngineCoreRequest};
use crate::protocol::tensor::WireNdArray;

/// Python's C pickler starts a new frame once one reaches 64 KiB, which this
/// encoder doesn't reproduce, so longer keys are left to the engine.
const PICKLE_FRAME_SIZE_TARGET: usize = 64 * 1024;

/// Prompt token count above which block hashing is offloaded to Tokio's
/// blocking thread pool so long prompts (e.g. 100K-1M tokens) keep request
/// worker threads responsive. Prompts at or below this threshold hash inline
/// with zero spawn overhead.
pub(crate) const BLOCKING_HASH_TOKEN_THRESHOLD: usize = 8192;

/// How the engine serializes `(parent_hash, tuple(block_tokens), extra_keys)`
/// before hashing it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KeyEncoding {
    /// `sha256` / `xxhash`: `pickle.dumps(key, protocol=5)`.
    Pickle,
    /// `sha256_cbor` / `xxhash_cbor`: `cbor2.dumps(key, canonical=True)`.
    Cbor,
}

/// Digest function applied to each serialized block key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HashDigest {
    /// SHA-256 (32-byte digest).
    Sha256,
    /// XXH3-128 big-endian canonical digest (16 bytes), matching Python's
    /// `xxhash.xxh3_128_digest`.
    Xxh3_128,
}

impl HashDigest {
    fn digest(self, bytes: &[u8]) -> Vec<u8> {
        match self {
            Self::Sha256 => Sha256::digest(bytes).to_vec(),
            Self::Xxh3_128 => XxHash3_128::oneshot(bytes).to_be_bytes().to_vec(),
        }
    }
}

/// A Python value in a block's extra keys, limited to the kinds this frontend
/// encodes.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ExtraKey<'a> {
    None,
    Int(i64),
    Str(&'a str),
    Tuple(Vec<ExtraKey<'a>>),
}

/// Minimal multimodal feature metadata needed to compute per-block extra keys,
/// cheap to clone when offloading long prompts to `spawn_blocking`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct MmHashFeature {
    identifier: String,
    offset: usize,
    length: usize,
}

/// Borrowed view of multimodal feature metadata for synchronous block hashing.
#[derive(Debug, Clone, Copy)]
struct MmHashFeatureRef<'a> {
    identifier: &'a str,
    offset: usize,
    length: usize,
}

/// The request-level inputs to `generate_block_hash_extra_keys` that this
/// frontend encodes.
struct RequestExtraKeys<'a> {
    /// `("lora", lora_name, lora_path)`, on every block.
    lora: Option<ExtraKey<'a>>,
    /// Multimodal items sorted by `offset`, with non-decreasing `offset + length`.
    mm_features: Vec<MmHashFeatureRef<'a>>,
    /// A non-empty cache salt, keyed on the first block only.
    cache_salt: Option<&'a str>,
}

impl<'a> RequestExtraKeys<'a> {
    /// The extra keys of the block `[start, end)` with hash window
    /// `[start, hash_end)`, advancing `curr_mm_idx` identically to Python's
    /// `generate_block_hash_extra_keys` / `generate_lookahead_block_hash_extra_keys`.
    ///
    /// Returns `None` when Pickle encoding would memoize a repeated `"mm"`
    /// tag across multiple items in the same block, or on offset overflow.
    fn for_block(
        &self,
        start: usize,
        end: usize,
        hash_end: usize,
        lookahead: usize,
        encoding: KeyEncoding,
        curr_mm_idx: &mut usize,
    ) -> Option<ExtraKey<'a>> {
        let mut mm_keys: Vec<ExtraKey<'a>> = Vec::new();
        if let Some(last) = self.mm_features.last()
            && last.offset + last.length > start
        {
            while *curr_mm_idx < self.mm_features.len() {
                let mm = self.mm_features[*curr_mm_idx];
                if hash_end > mm.offset {
                    if start >= mm.offset + mm.length {
                        *curr_mm_idx += 1;
                        continue;
                    }
                    let rel_offset = i64::try_from(mm.offset).ok()? - i64::try_from(start).ok()?;
                    mm_keys.push(ExtraKey::Tuple(vec![
                        ExtraKey::Str("mm"),
                        ExtraKey::Str(mm.identifier),
                        ExtraKey::Int(rel_offset),
                    ]));
                    if hash_end >= mm.offset + mm.length {
                        *curr_mm_idx += 1;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            if lookahead > 0 {
                while *curr_mm_idx > 0 {
                    let prev = self.mm_features[*curr_mm_idx - 1];
                    if prev.offset + prev.length <= end {
                        break;
                    }
                    *curr_mm_idx -= 1;
                }
            }
        }
        // In CPython pickle, the second `"mm"` literal in the same block is
        // emitted as a BINGET memo reference rather than a fresh string.
        if encoding == KeyEncoding::Pickle && mm_keys.len() > 1 {
            return None;
        }
        let cache_salt = self
            .cache_salt
            .filter(|_| start == 0)
            .map(|salt| ExtraKey::Tuple(vec![ExtraKey::Str("cache_salt"), ExtraKey::Str(salt)]));
        // Must match Python's exact order:
        // lora_extra_keys + mm_extra_keys + cache_salt_keys + prompt_embeds_keys
        let keys: Vec<_> = self.lora.iter().cloned().chain(mm_keys).chain(cache_salt).collect();
        if keys.is_empty() {
            Some(ExtraKey::None)
        } else {
            Some(ExtraKey::Tuple(keys))
        }
    }
}

/// Computes the hashes of a prompt's full blocks the way the engine would.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PromptBlockHasher {
    encoding: KeyEncoding,
    digest: HashDigest,
    block_size: usize,
    none_hash: Vec<u8>,
    num_lookahead_tokens: usize,
}

impl PromptBlockHasher {
    /// Return a hasher for the engine's config, or `None` when this frontend
    /// can't reproduce its hashes, in which case the engine hashes prompts.
    pub(crate) fn new(config: &PrefixHashConfig) -> Option<Self> {
        let (encoding, digest) = match config.hash_algo.as_str() {
            "sha256" => (KeyEncoding::Pickle, HashDigest::Sha256),
            "sha256_cbor" => (KeyEncoding::Cbor, HashDigest::Sha256),
            "xxhash" => (KeyEncoding::Pickle, HashDigest::Xxh3_128),
            "xxhash_cbor" => (KeyEncoding::Cbor, HashDigest::Xxh3_128),
            _ => return None,
        };
        let block_size = usize::try_from(config.hash_block_size).ok()?;
        let num_lookahead_tokens = usize::try_from(config.num_lookahead_tokens).ok()?;
        let none_hash = config.none_hash.0.clone();
        // Both encodings below write the parent hash with a 1-byte length.
        let supported = block_size > 0 && none_hash.len() < 256;
        supported.then_some(Self {
            encoding,
            digest,
            block_size,
            none_hash,
            num_lookahead_tokens,
        })
    }

    /// Validate that `request` only uses inputs this frontend reproduces and
    /// return its prompt token buffer plus request-level extra-key metadata.
    #[allow(clippy::type_complexity)]
    fn extract_inputs<'a>(
        &self,
        request: &'a EngineCoreRequest,
    ) -> Option<(
        &'a WireNdArray,
        Option<(&'a str, &'a str)>,
        Vec<MmHashFeatureRef<'a>>,
        Option<&'a str>,
    )> {
        // TODO: encode the prompt-embeds keys of mixed-mode requests once this
        // frontend supports prompt embeds.
        let unsupported = request.prompt_embeds.is_some() || request.prompt_is_token_ids.is_some();
        if unsupported {
            return None;
        }
        let mut mm_features = Vec::new();
        if let Some(features) = request.mm_features.as_deref() {
            mm_features.reserve(features.len());
            let mut prev_offset = 0usize;
            let mut prev_end = 0usize;
            for (i, feature) in features.iter().enumerate() {
                let offset = feature.mm_position.offset;
                let length = feature.mm_position.length;
                let end = offset.checked_add(length)?;
                // Python's `_gen_mm_extra_hash_keys` assumes features are
                // sorted by `offset` and checks `mm_features[-1]` for the tail
                // early-exit.
                if length == 0 || (i > 0 && (offset < prev_offset || end < prev_end)) {
                    return None;
                }
                prev_offset = offset;
                prev_end = end;
                mm_features.push(MmHashFeatureRef {
                    identifier: feature.identifier.as_str(),
                    offset,
                    length,
                });
            }
        }
        let lora = request
            .lora_request
            .as_ref()
            .map(|lora| (lora.lora_name.as_str(), lora.lora_path.as_str()));
        // Python adds no cache-salt key for an empty salt.
        let cache_salt = request.cache_salt.as_deref().filter(|salt| !salt.is_empty());
        let strings = lora
            .into_iter()
            .flat_map(|(name, path)| [name, path])
            .chain(mm_features.iter().map(|mm| mm.identifier))
            .chain(cache_salt);
        if self.encoding == KeyEncoding::Pickle && may_share_pickled_objects(strings) {
            return None;
        }
        let prompt_token_ids = request.prompt_token_ids.as_ref()?;
        Some((prompt_token_ids, lora, mm_features, cache_salt))
    }

    /// Return the request's prompt block hashes synchronously, or `None` if
    /// the engine has to compute them because they need inputs this frontend
    /// doesn't encode.
    #[cfg(test)]
    pub(crate) fn hash_request(&self, request: &EngineCoreRequest) -> Option<Vec<BlockHash>> {
        let (prompt_token_ids, lora, mm_features, cache_salt) = self.extract_inputs(request)?;
        let token_ids = prompt_token_ids.to_u32_vec()?;
        self.hash_prompt_with_meta(&token_ids, lora, mm_features, cache_salt)
    }

    /// Compute the request's prompt block hashes, offloading prompts longer
    /// than [`BLOCKING_HASH_TOKEN_THRESHOLD`] to `tokio::task::spawn_blocking`.
    pub(crate) async fn hash_request_async(
        self: &Arc<Self>,
        request: &EngineCoreRequest,
    ) -> Option<Vec<BlockHash>> {
        let (prompt_token_ids, lora, mm_features, cache_salt) = self.extract_inputs(request)?;
        let token_count = prompt_token_ids.u32_len()?;
        let num_blocks = token_count.saturating_sub(self.num_lookahead_tokens) / self.block_size;
        if num_blocks == 0 {
            return Some(Vec::new());
        }
        if token_count <= BLOCKING_HASH_TOKEN_THRESHOLD {
            let token_ids = prompt_token_ids.to_u32_vec()?;
            return self.hash_prompt_with_meta(&token_ids, lora, mm_features, cache_salt);
        }

        let hasher = Arc::clone(self);
        // `WireNdArray::clone` clones a `bytes::Bytes` refcount handle (O(1))
        // so the prompt token buffer is decoded and hashed on the blocking pool.
        let prompt_token_ids = prompt_token_ids.clone();
        let lora = lora.map(|(name, path)| (name.to_owned(), path.to_owned()));
        let mm_features: Vec<MmHashFeature> = mm_features
            .into_iter()
            .map(|mm| MmHashFeature {
                identifier: mm.identifier.to_owned(),
                offset: mm.offset,
                length: mm.length,
            })
            .collect();
        let cache_salt = cache_salt.map(str::to_owned);
        match tokio::task::spawn_blocking(move || {
            let token_ids = prompt_token_ids.to_u32_vec()?;
            let lora = lora.as_ref().map(|(name, path)| (name.as_str(), path.as_str()));
            let mm_refs = mm_features
                .iter()
                .map(|mm| MmHashFeatureRef {
                    identifier: mm.identifier.as_str(),
                    offset: mm.offset,
                    length: mm.length,
                })
                .collect();
            hasher.hash_prompt_with_meta(&token_ids, lora, mm_refs, cache_salt.as_deref())
        })
        .await
        {
            Ok(hashes) => hashes,
            Err(error) => {
                warn!(%error, "blocking prompt block hashing task failed; falling back to engine");
                None
            }
        }
    }

    fn hash_prompt_with_meta(
        &self,
        token_ids: &[u32],
        lora: Option<(&str, &str)>,
        mm_features: Vec<MmHashFeatureRef<'_>>,
        cache_salt: Option<&str>,
    ) -> Option<Vec<BlockHash>> {
        let keys = RequestExtraKeys {
            lora: lora.map(|(lora_name, lora_path)| {
                ExtraKey::Tuple(vec![
                    ExtraKey::Str("lora"),
                    ExtraKey::Str(lora_name),
                    ExtraKey::Str(lora_path),
                ])
            }),
            mm_features,
            cache_salt,
        };
        self.hash_prompt(token_ids, &keys)
    }

    /// Hash each full block of `token_ids` whose lookahead tokens are also in
    /// the prompt, chained from the engine's `NONE_HASH`. Returns `None` for a
    /// key this frontend can't encode exactly.
    fn hash_prompt(
        &self,
        token_ids: &[u32],
        keys: &RequestExtraKeys<'_>,
    ) -> Option<Vec<BlockHash>> {
        let lookahead = self.num_lookahead_tokens;
        let num_blocks = token_ids.len().saturating_sub(lookahead) / self.block_size;
        let mut key = Vec::new();
        let mut hashes = Vec::with_capacity(num_blocks);
        let mut curr_mm_idx = 0usize;
        for index in 0..num_blocks {
            let start = index * self.block_size;
            let end = start + self.block_size;
            let hash_end = end + lookahead;
            let mut extra_keys = keys.for_block(
                start,
                end,
                hash_end,
                lookahead,
                self.encoding,
                &mut curr_mm_idx,
            )?;
            // With lookahead, a block's extra keys become `(E, *tokens)`
            // with the lookahead tokens after it.
            if lookahead > 0 {
                let tokens = token_ids[end..hash_end].iter().map(|&t| ExtraKey::Int(i64::from(t)));
                extra_keys = ExtraKey::Tuple([extra_keys].into_iter().chain(tokens).collect());
            }
            let parent = hashes.last().map_or(self.none_hash.as_slice(), |hash: &BlockHash| {
                hash.0.as_slice()
            });
            key.clear();
            match self.encoding {
                KeyEncoding::Pickle => {
                    encode_pickle_key(&mut key, parent, &token_ids[start..end], &extra_keys)?
                }
                KeyEncoding::Cbor => {
                    encode_cbor_key(&mut key, parent, &token_ids[start..end], &extra_keys)
                }
            }
            hashes.push(BlockHash(self.digest.digest(&key)));
        }
        Some(hashes)
    }
}

/// Whether pickle may write one of these strings as a reference to an
/// identical object earlier in the key instead of writing it again: pickle's
/// memo is by object identity, CPython shares the empty and single-Latin-1-
/// character strings, and a string could also be the very object of a key
/// literal. Conservative; requests where this matters are left to the engine.
fn may_share_pickled_objects<'a>(strings: impl Iterator<Item = &'a str>) -> bool {
    let shared_by_cpython = |s: &str| {
        let mut chars = s.chars();
        match (chars.next(), chars.next()) {
            (None, _) => true,
            (Some(c), None) => u32::from(c) < 0x100,
            _ => false,
        }
    };
    let strings: Vec<_> = strings.collect();
    strings.iter().enumerate().any(|(i, s)| {
        ["lora", "mm", "cache_salt"].contains(s)
            || (shared_by_cpython(s) && strings[i + 1..].contains(s))
    })
}

const MEMOIZE: u8 = 0x94;

/// Write `pickle.dumps((parent, tuple(block), extra_keys), protocol=5)`, as
/// CPython's C pickler writes it.
fn encode_pickle_key(
    out: &mut Vec<u8>,
    parent: &[u8],
    block: &[u32],
    extra_keys: &ExtraKey<'_>,
) -> Option<()> {
    // PROTO 5, then FRAME with the length of everything after it.
    out.extend_from_slice(&[0x80, 0x05, 0x95]);
    let frame_len_at = out.len();
    out.extend_from_slice(&[0; 8]);
    // SHORT_BINBYTES parent.
    out.push(b'C');
    out.push(u8::try_from(parent.len()).ok()?);
    out.extend_from_slice(parent);
    out.push(MEMOIZE);
    write_pickle_tuple(out, block.len(), |out| {
        block.iter().try_for_each(|&token| write_pickle_int(out, i64::from(token)))
    })?;
    write_pickle_value(out, extra_keys)?;
    // TUPLE3 for the key itself, then STOP.
    out.extend_from_slice(&[0x87, MEMOIZE, b'.']);
    let frame_len = out.len() - frame_len_at - 8;
    if frame_len >= PICKLE_FRAME_SIZE_TARGET {
        return None;
    }
    out[frame_len_at..frame_len_at + 8].copy_from_slice(&(frame_len as u64).to_le_bytes());
    Some(())
}

/// Write a non-empty tuple whose items `write_items` writes.
fn write_pickle_tuple(
    out: &mut Vec<u8>,
    len: usize,
    write_items: impl FnOnce(&mut Vec<u8>) -> Option<()>,
) -> Option<()> {
    if len == 0 {
        // EMPTY_TUPLE, which pickle doesn't memoize.
        out.push(b')');
        return Some(());
    }
    // Tuples of up to three items have dedicated opcodes; longer ones use MARK.
    if len > 3 {
        out.push(b'(');
    }
    write_items(out)?;
    out.push(match len {
        1 => 0x85, // TUPLE1
        2 => 0x86, // TUPLE2
        3 => 0x87, // TUPLE3
        _ => b't', // TUPLE
    });
    out.push(MEMOIZE);
    Some(())
}

fn write_pickle_int(out: &mut Vec<u8>, value: i64) -> Option<()> {
    match value {
        // BININT1, BININT2, BININT (signed 32-bit).
        0..=0xff => out.extend_from_slice(&[b'K', value as u8]),
        0x100..=0xffff => {
            out.push(b'M');
            out.extend_from_slice(&(value as u16).to_le_bytes());
        }
        -0x8000_0000..=-1 | 0x1_0000..=0x7fff_ffff => {
            out.push(b'J');
            out.extend_from_slice(&(value as i32).to_le_bytes());
        }
        // Larger ints are pickled with LONG1, which no real token id or offset needs.
        _ => return None,
    }
    Some(())
}

fn write_pickle_value(out: &mut Vec<u8>, value: &ExtraKey<'_>) -> Option<()> {
    match value {
        ExtraKey::None => out.push(b'N'),
        ExtraKey::Int(value) => write_pickle_int(out, *value)?,
        ExtraKey::Str(s) => {
            // SHORT_BINUNICODE or BINUNICODE, of the UTF-8 bytes.
            match u8::try_from(s.len()) {
                Ok(len) => out.extend_from_slice(&[0x8c, len]),
                Err(_) => {
                    out.push(b'X');
                    out.extend_from_slice(&u32::try_from(s.len()).ok()?.to_le_bytes());
                }
            }
            out.extend_from_slice(s.as_bytes());
            out.push(MEMOIZE);
        }
        ExtraKey::Tuple(items) => write_pickle_tuple(out, items.len(), |out| {
            items.iter().try_for_each(|item| write_pickle_value(out, item))
        })?,
    }
    Some(())
}

const CBOR_NEGINT: u8 = 0x20;
const CBOR_BYTES: u8 = 0x40;
const CBOR_TEXT: u8 = 0x60;
const CBOR_ARRAY: u8 = 0x80;
const CBOR_NULL: u8 = 0xf6;

/// Write `cbor2.dumps((parent, tuple(block), extra_keys), canonical=True)`.
fn encode_cbor_key(out: &mut Vec<u8>, parent: &[u8], block: &[u32], extra_keys: &ExtraKey<'_>) {
    out.push(CBOR_ARRAY | 3);
    write_cbor_head(out, CBOR_BYTES, parent.len() as u64);
    out.extend_from_slice(parent);
    write_cbor_head(out, CBOR_ARRAY, block.len() as u64);
    for &token in block {
        write_cbor_head(out, 0x00, token.into());
    }
    write_cbor_value(out, extra_keys);
}

fn write_cbor_value(out: &mut Vec<u8>, value: &ExtraKey<'_>) {
    match value {
        ExtraKey::None => out.push(CBOR_NULL),
        ExtraKey::Int(value) => {
            if *value >= 0 {
                write_cbor_head(out, 0x00, *value as u64);
            } else {
                // RFC 8949 major type 1 encodes negative n as -1 - arg.
                write_cbor_head(out, CBOR_NEGINT, (-1_i128 - i128::from(*value)) as u64);
            }
        }
        ExtraKey::Str(s) => {
            write_cbor_head(out, CBOR_TEXT, s.len() as u64);
            out.extend_from_slice(s.as_bytes());
        }
        ExtraKey::Tuple(items) => {
            write_cbor_head(out, CBOR_ARRAY, items.len() as u64);
            items.iter().for_each(|item| write_cbor_value(out, item));
        }
    }
}

/// Write a CBOR item head in its shortest form, as canonical encoding requires.
fn write_cbor_head(out: &mut Vec<u8>, major: u8, value: u64) {
    match value {
        0..=23 => out.push(major | value as u8),
        24..=0xff => out.extend_from_slice(&[major | 24, value as u8]),
        0x100..=0xffff => {
            out.push(major | 25);
            out.extend_from_slice(&(value as u16).to_be_bytes());
        }
        0x1_0000..=0xffff_ffff => {
            out.push(major | 26);
            out.extend_from_slice(&(value as u32).to_be_bytes());
        }
        _ => {
            out.push(major | 27);
            out.extend_from_slice(&value.to_be_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use serde::Deserialize;

    use super::*;
    use crate::protocol::lora::LoraRequest;
    use crate::protocol::multimodal::{MmFeatureSpec, MmModality, PlaceholderRange};

    const SHA256_NONE_HASH: &str =
        "066b1e8987e027138e98701c46128929378935f9b6cd1549105ae6b4f0d71198";
    const SHA256_CBOR_NONE_HASH: &str =
        "9bd96a485ad84efdafb72ee48a1d7a69bcead0f8f0433173941b276b9581eef0";
    const XXHASH_NONE_HASH: &str = "d98f72b9c430d985211489af307f0229";
    const XXHASH_CBOR_NONE_HASH: &str = "a4e364baa0791a6f63bbf917db9b700d";

    fn hasher(hash_algo: &str, block_size: u64, lookahead: u64) -> PromptBlockHasher {
        let none_hash = match hash_algo {
            "sha256" => SHA256_NONE_HASH,
            "sha256_cbor" => SHA256_CBOR_NONE_HASH,
            "xxhash" => XXHASH_NONE_HASH,
            "xxhash_cbor" => XXHASH_CBOR_NONE_HASH,
            other => panic!("unexpected hash_algo in test: {other}"),
        };
        hasher_with_none_hash(hash_algo, block_size, lookahead, none_hash)
    }

    fn hasher_with_none_hash(
        hash_algo: &str,
        block_size: u64,
        lookahead: u64,
        none_hash_hex: &str,
    ) -> PromptBlockHasher {
        PromptBlockHasher::new(&PrefixHashConfig {
            hash_algo: hash_algo.to_string(),
            hash_block_size: block_size,
            none_hash: BlockHash(hex::decode(none_hash_hex).unwrap()),
            num_lookahead_tokens: lookahead,
        })
        .unwrap()
    }

    fn request(prompt_token_ids: Vec<u32>) -> EngineCoreRequest {
        EngineCoreRequest {
            prompt_token_ids: Some(prompt_token_ids.into()),
            ..EngineCoreRequest::default()
        }
    }

    fn lora_request(lora_name: &str, lora_path: &str) -> LoraRequest {
        LoraRequest {
            lora_name: lora_name.to_string(),
            lora_int_id: 1,
            lora_path: lora_path.to_string(),
            base_model_name: None,
            load_inplace: false,
            is_3d_lora_weight: false,
        }
    }

    /// Prompt block hashes from the Python engine, kept current by
    /// `tests/v1/core/test_prompt_block_hash_vectors.py` in the repo root, which
    /// fails if the engine's hashing changes.
    const PYTHON_VECTORS: &str = include_str!("tests/prompt_block_hash_vectors.json");

    #[derive(Deserialize)]
    struct Vectors {
        none_hashes: HashMap<String, String>,
        cases: Vec<VectorCase>,
    }

    #[derive(Deserialize)]
    struct VectorCase {
        name: String,
        hash_algo: String,
        block_size: u64,
        num_lookahead_tokens: u64,
        lora: Option<VectorLora>,
        cache_salt: Option<String>,
        prompt_token_ids: Vec<u32>,
        block_hashes: Vec<String>,
    }

    #[derive(Deserialize)]
    struct VectorLora {
        name: String,
        path: String,
    }

    /// Plain, LoRA, cache-salt and lookahead requests at several block sizes,
    /// against `Request.block_hashes` from the real `get_request_block_hasher`
    /// with `sha256`, `sha256_cbor`, `xxhash`, and `xxhash_cbor`.
    #[test]
    fn prompt_block_hashes_match_python_engine() {
        let vectors: Vectors = serde_json::from_str(PYTHON_VECTORS).unwrap();
        // The vectors chain from the engine's default-seed `NONE_HASH`.
        assert_eq!(vectors.none_hashes["sha256"], SHA256_NONE_HASH);
        assert_eq!(vectors.none_hashes["sha256_cbor"], SHA256_CBOR_NONE_HASH);
        assert_eq!(vectors.none_hashes["xxhash"], XXHASH_NONE_HASH);
        assert_eq!(vectors.none_hashes["xxhash_cbor"], XXHASH_CBOR_NONE_HASH);
        assert!(!vectors.cases.is_empty());
        for algo in ["sha256", "sha256_cbor", "xxhash", "xxhash_cbor"] {
            assert!(
                vectors.cases.iter().any(|case| case.hash_algo == algo),
                "missing golden cases for {algo}"
            );
        }
        for case in vectors.cases {
            let request = EngineCoreRequest {
                lora_request: case.lora.map(|lora| lora_request(&lora.name, &lora.path)),
                cache_salt: case.cache_salt,
                ..request(case.prompt_token_ids)
            };
            let hashes = hasher(&case.hash_algo, case.block_size, case.num_lookahead_tokens)
                .hash_request(&request)
                .unwrap_or_else(|| panic!("{} {}: not hashed", case.hash_algo, case.name));
            let hashes: Vec<_> = hashes.iter().map(|hash| hex::encode(&hash.0)).collect();
            assert_eq!(
                hashes, case.block_hashes,
                "{} {}",
                case.hash_algo, case.name
            );
        }
    }

    /// Verify XXH3-128 big-endian byte layout matches Python's
    /// `xxhash.xxh3_128_digest` across every internal length threshold.
    #[test]
    fn xxh3_128_digest_matches_python_xxhash_bytes() {
        let cases: &[(&[u8], &str)] = &[
            (b"", "99aa06d3014798d86001c324468d497f"),
            (b"a", "a96faf705af16834e6c632b61e964e1f"),
            (b"hello world", "df8d09e93f874900a99b8775cc15b6c7"),
            (&[b'x'; 16], "ceb3fbd8af7001ac76ba55acf0be061e"),
            (&[b'x'; 17], "9e8a29b5dfc13013416e526dfb687d89"),
            (&[b'x'; 240], "bfede978870834bedf2b586ca80bb7aa"),
            (&[b'x'; 241], "586c2f1b13edf30f14da9e5c301a6a1d"),
            (&[b'x'; 1024], "445dcf97d7880d62fc56a7ce85b3164a"),
        ];
        for (input, expected_hex) in cases {
            assert_eq!(
                hex::encode(HashDigest::Xxh3_128.digest(input)),
                *expected_hex,
                "len={}",
                input.len()
            );
        }
    }

    /// Verify `xxhash` and `xxhash_cbor` with an engine-provided random 16-byte
    /// `NONE_HASH` (the default when `PYTHONHASHSEED` is unset).
    #[test]
    fn xxhash_matches_python_with_arbitrary_none_hash() {
        const RANDOM_NONE_HASH: &str = "0123456789abcdef0123456789abcdef";
        let edge_tokens = [0, 1, 23, 24, 255, 256, 65535, 65536, 151_645, 0x7fff_ffff];
        let req = EngineCoreRequest {
            lora_request: Some(lora_request("lora-r", "/p/r")),
            cache_salt: Some("rand-salt".to_string()),
            ..request([edge_tokens.repeat(3), vec![7, 8]].concat())
        };

        for (algo, expected) in [
            (
                "xxhash",
                [
                    "5bcdc3a3d98992915569dd2021a86667",
                    "64887fb48a7d9b0c30e0cf0692497715",
                ],
            ),
            (
                "xxhash_cbor",
                [
                    "975da669eabd10217fba1c8d9a9902c2",
                    "85ca984de7c0c26a0524ad272425d2d2",
                ],
            ),
        ] {
            let hashes =
                hasher_with_none_hash(algo, 16, 0, RANDOM_NONE_HASH).hash_request(&req).unwrap();
            let hashes: Vec<_> = hashes.iter().map(|h| hex::encode(&h.0)).collect();
            assert_eq!(hashes, expected, "{algo}");
        }
    }

    #[test]
    fn prompt_without_a_full_block_has_no_hashes() {
        for algo in ["sha256", "sha256_cbor", "xxhash", "xxhash_cbor"] {
            assert_eq!(
                hasher(algo, 16, 0).hash_request(&request(vec![1; 15])),
                Some(vec![]),
                "{algo}"
            );
            // The lookahead tokens of the only full block are missing.
            assert_eq!(
                hasher(algo, 16, 2).hash_request(&request(vec![1; 17])),
                Some(vec![]),
                "{algo}"
            );
        }
    }

    #[test]
    fn token_id_beyond_i32_is_left_to_the_engine() {
        let tokens = vec![1, 0x8000_0000];
        for algo in ["sha256", "xxhash"] {
            assert_eq!(
                hasher(algo, 2, 0).hash_request(&request(tokens.clone())),
                None,
                "{algo}"
            );
        }
        // CBOR encodes every u32 directly.
        for algo in ["sha256_cbor", "xxhash_cbor"] {
            assert!(
                hasher(algo, 2, 0).hash_request(&request(tokens.clone())).is_some(),
                "{algo}"
            );
        }
    }

    #[test]
    fn key_longer_than_a_pickle_frame_is_left_to_the_engine() {
        let tokens = vec![70_000; 16 * 1024];
        for algo in ["sha256", "xxhash"] {
            assert_eq!(
                hasher(algo, 16 * 1024, 0).hash_request(&request(tokens.clone())),
                None,
                "{algo}"
            );
        }
        for algo in ["sha256_cbor", "xxhash_cbor"] {
            assert!(
                hasher(algo, 16 * 1024, 0).hash_request(&request(tokens.clone())).is_some(),
                "{algo}"
            );
        }
    }

    #[test]
    fn unsupported_configs_are_left_to_the_engine() {
        let config = |hash_algo: &str, hash_block_size, none_hash_len| PrefixHashConfig {
            hash_algo: hash_algo.to_string(),
            hash_block_size,
            none_hash: BlockHash(vec![0; none_hash_len]),
            num_lookahead_tokens: 0,
        };
        assert!(PromptBlockHasher::new(&config("sha256", 16, 32)).is_some());
        assert!(PromptBlockHasher::new(&config("sha256_cbor", 16, 32)).is_some());
        assert!(PromptBlockHasher::new(&config("xxhash", 16, 16)).is_some());
        assert!(PromptBlockHasher::new(&config("xxhash_cbor", 16, 16)).is_some());
        assert!(PromptBlockHasher::new(&config("blake3", 16, 32)).is_none());
        assert!(PromptBlockHasher::new(&config("sha256", 0, 32)).is_none());
        assert!(PromptBlockHasher::new(&config("xxhash", 16, 256)).is_none());
    }

    fn mm_feature(identifier: &str, offset: usize, length: usize) -> MmFeatureSpec {
        MmFeatureSpec {
            data: None,
            modality: MmModality::Image,
            identifier: identifier.to_string(),
            mm_position: PlaceholderRange {
                offset,
                length,
                is_embed: None,
            },
            mm_hash: Some(identifier.to_string()),
            is_metadata_only: true,
        }
    }

    #[test]
    fn multimodal_prompt_block_hashes_match_python_engine() {
        let tokens: Vec<u32> = (100..125).collect();

        // Case 1: multi-block image span (positive, 0, negative relative
        // offsets) combined with LoRA and cache_salt.
        let req1 = EngineCoreRequest {
            mm_features: Some(vec![
                mm_feature("uuid:img-1", 2, 10),
                mm_feature("content:img-2", 16, 4),
            ]),
            lora_request: Some(lora_request("adapter-1", "/models/a")),
            cache_salt: Some("salt-1".to_string()),
            ..request(tokens.clone())
        };
        for (algo, expected) in [
            (
                "sha256",
                &[
                    "6e3b9d4a7326fc1e45fffe43c39814b3999ec769e5864b9a433466055597fa3a",
                    "4e7e7e511b9aedc4ed63cc12f095a97a5638d336e74601a0bf099ec0150273e2",
                    "9e4fff64907344346ee0f0686b9bd6f6bc7b53d583eb535f43ea4b7c6ed45578",
                    "8c0404b0f05e13f81e77a4b88ed24049a217eec10b962f3c420a7f42cf75c337",
                    "a8450cf0cfd072ad3649d120eb6613bf26d0671096bc1cb22e21956d7a8643b2",
                    "b6a47cecf4d1ccc8e1ed4f7d83a9e204528b470a0c2e98e03823c6bbed3a4d4e",
                ][..],
            ),
            (
                "sha256_cbor",
                &[
                    "22821d7c063847d66034192c4382df11161dd76bc5d63153097094964b34f077",
                    "73dc826cd04c905735b0f3accbbb94ca5c7be7bf7d036419f5d458d829a54632",
                    "72c9ca7b7357b06eb03186de954ae5ff845e813cbe0ad124386e2dd798b98893",
                    "0cee978c370b916c4c5e41d4932708a420c7c36d8b1cfa50adbea75309f360e0",
                    "6fb0f789bc0a3fd8368fc3df1d1c8490ced8f93be762de06132f694899d78a7e",
                    "2e378cf79bddc5ab7ec09138daab5a3df998013ed8dd2eb9b2e7076f4366180d",
                ][..],
            ),
            (
                "xxhash",
                &[
                    "62ca660824624c3437497e946e8ea181",
                    "081f7c2d3179c6646270b50583b27fc4",
                    "24368a7501e5028282b272a84f9f008a",
                    "ee0b6b22276502ee6a05b84306707cec",
                    "a6d07f480cfe86cf3bdeb8027544441d",
                    "6d10c668f98d0afbccf95f1a13b4df66",
                ][..],
            ),
            (
                "xxhash_cbor",
                &[
                    "19c6a659fb677d02389e8da894d2d4eb",
                    "4b3b80fcc29bb967b57f69488228dbe1",
                    "11988f5420f9c250ed086a9bd3c45e56",
                    "3413500dd954178d096115d4134a90cf",
                    "1e9942f3a0fdf085047929645eaa8a93",
                    "8c712ea7865c86be67237a71f1ae9f4f",
                ][..],
            ),
        ] {
            let got: Vec<_> = hasher(algo, 4, 0)
                .hash_request(&req1)
                .unwrap_or_else(|| panic!("{algo} should hash req1"))
                .into_iter()
                .map(|h| hex::encode(h.0))
                .collect();
            assert_eq!(got, expected, "case1 {algo}");
        }

        // Case 2: lookahead=2 overlapping subsequent image and rewinding mm_idx.
        let req2 = EngineCoreRequest {
            mm_features: Some(vec![
                mm_feature("uuid:img-a", 5, 6),
                mm_feature("uuid:img-b", 15, 3),
            ]),
            ..request(tokens.clone())
        };
        for (algo, expected) in [
            (
                "sha256",
                &[
                    "d4faf711ebb4b7a2756048177e719ca27775611ab1d171ef46f173c64bc2c874",
                    "e6d0f2a59f80519fdd7aaebf4202bf6cb9e06e1bda91eba788cbf050687e5f72",
                    "6249f790f2dacd8ac7bbc5aa83f6b2cc4a7eddefda3f340082e0f24617c9f84d",
                    "ded8263876ab2c6ef3245bb7c634ec78aae845e2c43fe38991589590468a8a3b",
                    "20ee7d27a97abb87f31cd23b57e2a324a68d2215540082f6ae4b639103d1aed7",
                ][..],
            ),
            (
                "sha256_cbor",
                &[
                    "976110a9f2016a1bd4b7b5def6ae6b80ca9f90ad6159ca3a362b6962a468e056",
                    "d3c75f22f9132076f4fd6e96eceb45106431d6b30498cb7e458fbb2906d60efd",
                    "25c1a43a755a01b530ebcc59b8953141ecf90314604535318544d5f283d91e0c",
                    "bd6be60a28d658e59fb62b96baf113f2e546694517dadbfedd7fda0c78da776d",
                    "7bd88c1c5f24bfad9aecd32c9e1b1d5a02a8c0cda89e20200cc27754f24c7523",
                ][..],
            ),
            (
                "xxhash",
                &[
                    "78d40c6135223c2688f4930d1af3275f",
                    "148ae1fc450680dd3baf72e915b28fcb",
                    "fdc5a02a93da28e44a677ee7474b290c",
                    "e1103a389e7d54d46a23a31dc997feb1",
                    "b1741b77b421fa60762ce64e89e75375",
                ][..],
            ),
            (
                "xxhash_cbor",
                &[
                    "6f89c7a6943c2d5cdc5a86e408925066",
                    "d94ad5e0d1420c9c4790db7e89c661c4",
                    "ab8edeaf066e2ab20cca32de4e4e050e",
                    "effdc5c2876cc90d19944f9b4a9bac1f",
                    "645e709f2ba5371f14144d032df2fbd3",
                ][..],
            ),
        ] {
            let got: Vec<_> = hasher(algo, 4, 2)
                .hash_request(&req2)
                .unwrap_or_else(|| panic!("{algo} should hash req2"))
                .into_iter()
                .map(|h| hex::encode(h.0))
                .collect();
            assert_eq!(got, expected, "case2 {algo}");
        }

        // Case 2b: lookahead window spanning two MM items -> CBOR hashes
        // identically while Pickle conservatively falls back to the engine.
        let req2b = EngineCoreRequest {
            mm_features: Some(vec![
                mm_feature("uuid:img-a", 5, 6),
                mm_feature("uuid:img-b", 13, 3),
            ]),
            ..request(tokens.clone())
        };
        for algo in ["sha256", "xxhash"] {
            assert_eq!(
                hasher(algo, 4, 2).hash_request(&req2b),
                None,
                "case2b {algo}"
            );
        }
        for (algo, expected) in [
            (
                "sha256_cbor",
                &[
                    "976110a9f2016a1bd4b7b5def6ae6b80ca9f90ad6159ca3a362b6962a468e056",
                    "d3c75f22f9132076f4fd6e96eceb45106431d6b30498cb7e458fbb2906d60efd",
                    "f9ca6f3f664f3147a43460a38854722ccfc672c54baa75551ffe17e4d5e47510",
                    "0dac7ebebf68b1c822502df379249d056a72e6cbce226ab8a1ded08ad10c68fe",
                    "afc84045bdf3657bd02e43eb0234ea6c9a78f52b4f3fa984624d38dbdd3157ff",
                ][..],
            ),
            (
                "xxhash_cbor",
                &[
                    "6f89c7a6943c2d5cdc5a86e408925066",
                    "d94ad5e0d1420c9c4790db7e89c661c4",
                    "8b63ec21ee44a000d781ee6cca986cf1",
                    "d5b9ad88672885d8862b521f69eba059",
                    "d0accf9b6ce58f9c875eb7646ca01151",
                ][..],
            ),
        ] {
            let got: Vec<_> = hasher(algo, 4, 2)
                .hash_request(&req2b)
                .unwrap()
                .into_iter()
                .map(|h| hex::encode(h.0))
                .collect();
            assert_eq!(got, expected, "case2b {algo}");
        }

        // Case 3: two MM items in one block -> CBOR hashes identically, Pickle
        // conservatively falls back to the engine because `"mm"` is memoized.
        let req3 = EngineCoreRequest {
            mm_features: Some(vec![
                mm_feature("uuid:first", 1, 2),
                mm_feature("uuid:second", 4, 3),
            ]),
            ..request(tokens[..16].to_vec())
        };
        for algo in ["sha256", "xxhash"] {
            assert_eq!(hasher(algo, 8, 0).hash_request(&req3), None, "case3 {algo}");
        }
        for (algo, expected) in [
            (
                "sha256_cbor",
                &[
                    "f163364d3017e230ef0d4156b35305fc64d324fd4f2cd17968b21cab1598d181",
                    "fd9958de401451d6e30373098688a769d2eaaaae400508d240efec6e1d9e021f",
                ][..],
            ),
            (
                "xxhash_cbor",
                &[
                    "943b6d99b601c7ed0e781154596e148d",
                    "43c691a8c57faebf8f58e503a57048b0",
                ][..],
            ),
        ] {
            let got: Vec<_> = hasher(algo, 8, 0)
                .hash_request(&req3)
                .unwrap()
                .into_iter()
                .map(|h| hex::encode(h.0))
                .collect();
            assert_eq!(got, expected, "case3 {algo}");
        }

        // Case 4: deep negative relative offsets (-63, -127, -191, -255) across
        // CBOR negative-integer encoding widths.
        let tokens4: Vec<u32> = (0..320u32).map(|i| i % 1000).collect();
        let req4 = EngineCoreRequest {
            mm_features: Some(vec![mm_feature("uuid:long-img", 1, 300)]),
            ..request(tokens4)
        };
        for (algo, expected) in [
            (
                "sha256",
                &[
                    "719291786d763dd9bcb8c3cdf42cb3f85a16517953cc944290641301bd35d49c",
                    "76d9ae0ae609e22de84c9eeabbb401139582a9b683542d5934cf2acbbb1e8f0f",
                    "a2783841a9a5dda03ae96b29f8baec7db1c5057a0448026126e59432564faa56",
                    "c20f494307ba61a9ec3514093b55bb2a0769ea49caf4b60d088a87586ca1efb3",
                    "0945a74f743879485a19e60c62d837968de9b0c54905240425df5692f6de1dd7",
                ][..],
            ),
            (
                "sha256_cbor",
                &[
                    "ccc44f2eee53aa60b2703989510d97c13a6f292bcf1483ea370167cef588c596",
                    "c394df85a892d6c3c3521598450deb506b96eaf5bc6fa998ef370dcebe6ba27f",
                    "143334324bc1333f94dbdba59989e6e72294b9fe54c83d6591bac980bd3e2498",
                    "56e76dfebb34caaaacd152a0722b327831669c4888a4c23b4171f5b45cf633b1",
                    "905976f643b4b59f0213a8f35c35a404073bf1fcbcf2090185537979a6fc50ef",
                ][..],
            ),
            (
                "xxhash",
                &[
                    "6fd25ab3d1afdeb1f4718e362ecba1b7",
                    "76eea3eceaab59424306af970d0d49b6",
                    "ef4d8cc44e3a0b83704513efd4853300",
                    "0d389ee7cc9eef94c1b812dc31d47dfd",
                    "299493cb43f507937e8c6e6c0ae09ff8",
                ][..],
            ),
            (
                "xxhash_cbor",
                &[
                    "6820e21539299f940dabe3e1d12b9c2e",
                    "ae862eb0d6ef4a925df3650e47ee22df",
                    "9d4bdc842685ebb151c21487a7fd5327",
                    "25699fcc67b3638d124e3f3dcf9ca5f9",
                    "088bef231d08320be27207c8a8b96cd8",
                ][..],
            ),
        ] {
            let got: Vec<_> = hasher(algo, 64, 0)
                .hash_request(&req4)
                .unwrap()
                .into_iter()
                .map(|h| hex::encode(h.0))
                .collect();
            assert_eq!(got, expected, "case4 {algo}");
        }
    }

    #[test]
    fn unsupported_requests_are_left_to_the_engine() {
        let base = request(vec![1, 2, 3, 4]);
        let empty_mm_req = EngineCoreRequest {
            mm_features: Some(Vec::new()),
            ..base.clone()
        };
        let unsorted_mm_req = EngineCoreRequest {
            mm_features: Some(vec![mm_feature("img-2", 2, 2), mm_feature("img-1", 0, 2)]),
            ..base.clone()
        };
        let zero_len_mm_req = EngineCoreRequest {
            mm_features: Some(vec![mm_feature("img-0", 0, 0)]),
            ..base.clone()
        };
        for algo in ["sha256", "sha256_cbor", "xxhash", "xxhash_cbor"] {
            let h = hasher(algo, 2, 0);
            assert_eq!(
                h.hash_request(&empty_mm_req),
                h.hash_request(&base),
                "{algo}"
            );
            assert_eq!(h.hash_request(&unsorted_mm_req), None, "{algo}");
            assert_eq!(h.hash_request(&zero_len_mm_req), None, "{algo}");
        }

        let lora = |lora_name: &str, lora_path: &str, cache_salt: Option<&str>| EngineCoreRequest {
            lora_request: Some(lora_request(lora_name, lora_path)),
            cache_salt: cache_salt.map(str::to_string),
            ..base.clone()
        };

        for algo in ["sha256", "xxhash"] {
            let pickle = hasher(algo, 2, 0);
            // Python adds no cache-salt key for an empty salt.
            let empty_salt = EngineCoreRequest {
                cache_salt: Some(String::new()),
                ..base.clone()
            };
            assert_eq!(pickle.hash_request(&empty_salt), pickle.hash_request(&base));
            let mixed = EngineCoreRequest {
                prompt_is_token_ids: Some(vec![true; 4]),
                ..base.clone()
            };
            assert_eq!(pickle.hash_request(&mixed), None);
            // Pickle might write these strings as references to an earlier object:
            // repeated shared strings, or one that could be a key literal.
            let mm_literal = EngineCoreRequest {
                mm_features: Some(vec![mm_feature("mm", 0, 2)]),
                ..base.clone()
            };
            for request in [
                lora("a", "a", None),
                lora("", "", None),
                lora("x", "/p", Some("x")),
                lora("lora", "/p", None),
                lora("adapter", "/p", Some("cache_salt")),
                mm_literal,
            ] {
                assert_eq!(pickle.hash_request(&request), None, "{algo} {request:?}");
            }
            // Equal strings that CPython doesn't share are distinct objects.
            assert!(pickle.hash_request(&lora("adapter", "/p", Some("adapter"))).is_some());
            assert!(pickle.hash_request(&lora("a", "b", None)).is_some());
        }

        // CBOR has no memo.
        for algo in ["sha256_cbor", "xxhash_cbor"] {
            let cbor = hasher(algo, 2, 0);
            assert!(cbor.hash_request(&lora("a", "a", None)).is_some(), "{algo}");
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn hash_request_async_handles_inline_and_blocking_offload_paths() {
        // Short prompt at the exact inline boundary (<= 8192 tokens).
        let short_tokens: Vec<u32> = (0..BLOCKING_HASH_TOKEN_THRESHOLD as u32).collect();
        let short_req = request(short_tokens);
        let sha_hasher = Arc::new(hasher("sha256", 16, 0));
        assert_eq!(
            sha_hasher.hash_request_async(&short_req).await,
            sha_hasher.hash_request(&short_req)
        );

        // Long prompt (> 8192 tokens) offloads to Tokio's blocking pool and
        // matches Python golden first/last block hashes.
        let long_tokens: Vec<u32> = (0..8208u32).map(|i| (i * 131 + 7) % 151_936).collect();
        let long_req = request(long_tokens);
        for (algo, expected_first, expected_last) in [
            (
                "xxhash",
                "02e154e63763784bcd796ca21aaa2628",
                "af612fa74e72f8ab379538a915f3f94a",
            ),
            (
                "xxhash_cbor",
                "77976c97938ff95d7032d0f74707c396",
                "823a5e59ff29e97e1e6e221a807af4f1",
            ),
        ] {
            let h = Arc::new(hasher(algo, 16, 0));
            let async_hashes = h.hash_request_async(&long_req).await.expect("long prompt hashed");
            assert_eq!(async_hashes.len(), 513);
            assert_eq!(hex::encode(&async_hashes[0].0), expected_first, "{algo}");
            assert_eq!(hex::encode(&async_hashes[512].0), expected_last, "{algo}");
            assert_eq!(Some(async_hashes), h.hash_request(&long_req), "{algo}");
        }

        // Long multimodal prompt (> 8192 tokens) offloads via `spawn_blocking`
        // and matches synchronous hashing identically.
        let long_mm_req = EngineCoreRequest {
            mm_features: Some(vec![mm_feature("uuid:long-offload-img", 64, 512)]),
            ..long_req.clone()
        };
        for algo in ["sha256", "xxhash_cbor"] {
            let h = Arc::new(hasher(algo, 64, 0));
            let async_hashes = h.hash_request_async(&long_mm_req).await;
            assert!(async_hashes.is_some(), "{algo}");
            assert_eq!(async_hashes, h.hash_request(&long_mm_req), "{algo}");
        }

        // Long prompt with block_size larger than prompt returns empty hashes
        // without error.
        let huge_block = Arc::new(hasher("xxhash_cbor", 16_384, 0));
        assert_eq!(huge_block.hash_request_async(&long_req).await, Some(vec![]));
    }
}
