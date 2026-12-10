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
    use serde::Deserialize;

    use super::*;
    use crate::protocol::lora::LoraRequest;
    use crate::protocol::multimodal::{MmFeatureSpec, MmModality, PlaceholderRange};

    const HASH_ALGOS: [&str; 4] = ["sha256", "sha256_cbor", "xxhash", "xxhash_cbor"];

    /// A hasher chaining from an arbitrary `NONE_HASH`, for tests that don't
    /// compare hashes with the engine's.
    fn hasher(hash_algo: &str, block_size: u64, lookahead: u64) -> PromptBlockHasher {
        PromptBlockHasher::new(&PrefixHashConfig {
            hash_algo: hash_algo.to_string(),
            hash_block_size: block_size,
            none_hash: BlockHash(vec![0; 32]),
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
        cases: Vec<VectorCase>,
    }

    /// The prefix hash config an engine reports, a request, and that engine's
    /// prompt block hashes for it.
    #[derive(Deserialize)]
    struct VectorCase {
        name: String,
        hash_algo: String,
        block_size: u64,
        num_lookahead_tokens: u64,
        none_hash: String,
        lora: Option<VectorLora>,
        cache_salt: Option<String>,
        mm_features: Vec<VectorMmFeature>,
        prompt_token_ids: Vec<u32>,
        block_hashes: Vec<String>,
    }

    #[derive(Deserialize)]
    struct VectorLora {
        name: String,
        path: String,
    }

    #[derive(Deserialize)]
    struct VectorMmFeature {
        identifier: String,
        offset: usize,
        length: usize,
    }

    impl VectorCase {
        fn prompt_block_hasher(&self) -> PromptBlockHasher {
            PromptBlockHasher::new(&PrefixHashConfig {
                hash_algo: self.hash_algo.clone(),
                hash_block_size: self.block_size,
                none_hash: BlockHash(hex::decode(&self.none_hash).unwrap()),
                num_lookahead_tokens: self.num_lookahead_tokens,
            })
            .unwrap_or_else(|| panic!("{} {}: config not supported", self.hash_algo, self.name))
        }

        fn request(&self) -> EngineCoreRequest {
            let mm_features = (self.mm_features.iter())
                .map(|mm| mm_feature(&mm.identifier, mm.offset, mm.length))
                .collect::<Vec<_>>();
            EngineCoreRequest {
                lora_request: (self.lora.as_ref()).map(|lora| lora_request(&lora.name, &lora.path)),
                cache_salt: self.cache_salt.clone(),
                mm_features: (!mm_features.is_empty()).then_some(mm_features),
                ..request(self.prompt_token_ids.clone())
            }
        }

        /// This frontend's hashes for the request, or `None` if it leaves
        /// them to the engine.
        fn frontend_hashes(&self) -> Option<Vec<String>> {
            let hashes = self.prompt_block_hasher().hash_request(&self.request())?;
            Some(hashes.iter().map(|hash| hex::encode(&hash.0)).collect())
        }
    }

    fn python_vectors() -> Vectors {
        serde_json::from_str(PYTHON_VECTORS).unwrap()
    }

    /// Cases with two multimodal items in one block's keys, where pickle
    /// would reference the repeated `"mm"` tag, so the engine hashes them.
    const PICKLE_FALLBACK_CASES: [&str; 2] = [
        "mm_two_images_one_block",
        "mm_lookahead_window_spans_two_images",
    ];

    /// Plain, LoRA, cache-salt, multimodal and lookahead requests, with the
    /// default and a seeded `NONE_HASH`, against `Request.block_hashes` from
    /// the real `get_request_block_hasher` with `sha256`, `sha256_cbor`,
    /// `xxhash`, and `xxhash_cbor`.
    #[test]
    fn prompt_block_hashes_match_python_engine() {
        let vectors = python_vectors();
        for algo in HASH_ALGOS {
            assert!(
                vectors.cases.iter().any(|case| case.hash_algo == algo),
                "missing golden cases for {algo}"
            );
        }
        for name in PICKLE_FALLBACK_CASES {
            assert!(
                vectors.cases.iter().any(|case| case.name == name),
                "missing golden case {name}"
            );
        }
        for case in &vectors.cases {
            let hashes = case.frontend_hashes();
            if case.prompt_block_hasher().encoding == KeyEncoding::Pickle
                && PICKLE_FALLBACK_CASES.contains(&case.name.as_str())
            {
                assert_eq!(hashes, None, "{} {}", case.hash_algo, case.name);
                continue;
            }
            let hashes =
                hashes.unwrap_or_else(|| panic!("{} {}: not hashed", case.hash_algo, case.name));
            assert_eq!(
                hashes, case.block_hashes,
                "{} {}",
                case.hash_algo, case.name
            );
        }
    }

    /// Requests that differ only in their image share the hashes of the
    /// blocks before it and none from its first block on, so neither reuses
    /// the other's KV for the image.
    #[test]
    fn requests_with_different_images_share_only_blocks_before_them() {
        let vectors = python_vectors();
        for algo in HASH_ALGOS {
            let [a, b] = ["mm_same_prefix_image_a", "mm_same_prefix_image_b"].map(|name| {
                (vectors.cases.iter())
                    .find(|case| case.hash_algo == algo && case.name == name)
                    .unwrap_or_else(|| panic!("missing golden case {algo} {name}"))
            });
            let ([image_a], [image_b]) = (&a.mm_features[..], &b.mm_features[..]) else {
                panic!("{algo}: expected one image per request");
            };
            assert_eq!(
                (a.block_size, &a.prompt_token_ids),
                (b.block_size, &b.prompt_token_ids)
            );
            assert_eq!(
                (image_a.offset, image_a.length),
                (image_b.offset, image_b.length)
            );
            assert_ne!(image_a.identifier, image_b.identifier);

            let a_hashes = a.frontend_hashes().unwrap();
            let b_hashes = b.frontend_hashes().unwrap();
            let image_block = image_a.offset / usize::try_from(a.block_size).unwrap();
            assert!(0 < image_block && image_block < a_hashes.len(), "{algo}");
            assert_eq!(a_hashes[..image_block], b_hashes[..image_block], "{algo}");
            for (a_hash, b_hash) in a_hashes[image_block..].iter().zip(&b_hashes[image_block..]) {
                assert_ne!(a_hash, b_hash, "{algo}");
            }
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
        // matches synchronous hashing, which the Python vectors check.
        let long_tokens: Vec<u32> = (0..8208u32).map(|i| (i * 131 + 7) % 151_936).collect();
        let long_req = request(long_tokens);
        for algo in HASH_ALGOS {
            let h = Arc::new(hasher(algo, 16, 0));
            let async_hashes = h.hash_request_async(&long_req).await.expect("long prompt hashed");
            assert_eq!(async_hashes.len(), 513, "{algo}");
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
