# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import asyncio
import copy
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, cast

import pytest
from tokenizers import (
    AddedToken,
    Regex,
    Tokenizer,
    models,
    normalizers,
    pre_tokenizers,
    processors,
)
from transformers import TokenizersBackend

from vllm.renderers import ChatParams, TokenizeParams, base
from vllm.renderers.chat_utils.content_parser import PROMPT_EMBEDS_PLACEHOLDER_TOKEN
from vllm.renderers.hf import HfRenderer, safe_apply_chat_template
from vllm.tokenizers.cached_region_encoder import CachedRegionEncoder
from vllm.tokenizers.hf import get_cached_tokenizer
from vllm.tokenizers.text_ids_cache import TextIdsCache, compile_added_tokens_pattern

CHAT_TEMPLATE = (
    "{% for m in messages %}"
    "{% if m['role'] == 'system' %}<|system|>{{ m['content'] }}"
    "{% elif m['role'] == 'user' %}<|user|>{{ m['content'] }}"
    "{% elif m['role'] == 'assistant' %}<|assistant|>"
    "{% if m.get('reasoning_content') %}"
    "<think>{{ m['reasoning_content'] }}</think>{% endif %}"
    "{{ m['content'] }}{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)


@dataclass(slots=True)
class _MockHFConfig:
    model_type: str = "llama"
    use_unified_vision_chunk: bool = False


@dataclass
class _MockModelConfig:
    model: str = "mock-model"
    tokenizer: str = "mock-model"
    tokenizer_revision: str | None = None
    revision: str | None = None
    code_revision: str | None = None
    trust_remote_code: bool = False
    runner_type: str = "generate"
    hf_config: _MockHFConfig = field(default_factory=_MockHFConfig)
    multimodal_config: Any = None
    encoder_config: Any = None
    allowed_local_media_path: str = ""
    allowed_media_domains: Any = None
    enable_prompt_embeds: bool = False
    skip_tokenizer_init: bool = False
    is_encoder_decoder: bool = False
    is_multimodal_model: bool = False
    supports_multimodal_inputs: bool = False
    renderer_num_workers: int = 4
    max_model_len: int = 4096


@dataclass(slots=True)
class _MockParallelConfig:
    _api_process_rank: int = 0


@dataclass(slots=True)
class _MockVllmConfig:
    model_config: _MockModelConfig
    parallel_config: _MockParallelConfig = field(default_factory=_MockParallelConfig)
    observability_config: Any = None


def _build_bpe_tokenizer(
    *,
    norm: Any = None,
    pre: Any = None,
    post: Any = None,
    added: list[AddedToken] | None = None,
    dropout: float | None = None,
    chat_template: str | None = CHAT_TEMPLATE,
) -> TokenizersBackend:
    base_chars = pre_tokenizers.ByteLevel.alphabet()
    vocab = {c: i for i, c in enumerate(base_chars)}
    extra = [
        "[UNK]",
        "a",
        "b",
        "c",
        "d",
        "e",
        " ",
        "▁",
        "▁a",
        "▁b",
        "▁ab",
        "Ġa",
        "Ġb",
        "Ġab",
        "ab",
        "abc",
        "'s",
        "'t",
        "Ġ't",
        "don",
        "Ġdon",
        "Ġhello",
        "Ġworld",
        "hello",
        "world",
        "é",
        "Ġé",
        "\u0301",
        "ĠĊ",
        "<BOS>",
        "<EOS>",
        "[CLS]",
        "[SEP]",
    ]
    for tok in extra:
        if tok not in vocab:
            vocab[tok] = len(vocab)
    merges = [
        ("▁", "a"),
        ("▁", "b"),
        ("▁a", "b"),
        ("Ġ", "a"),
        ("Ġ", "b"),
        ("Ġa", "b"),
        ("a", "b"),
        ("ab", "c"),
        ("'", "s"),
        ("'", "t"),
        ("Ġ", "'t"),
        ("Ġ", "Ċ"),
        ("Ġ", "é"),
    ]
    backend = Tokenizer(
        models.BPE(vocab=vocab, merges=merges, unk_token="[UNK]", dropout=dropout)
    )
    if norm is not None:
        backend.normalizer = norm
    if pre is not None:
        backend.pre_tokenizer = pre
    if post is not None:
        backend.post_processor = post
    tokens = (
        added
        if added is not None
        else [
            AddedToken("<|system|>", special=True, normalized=False),
            AddedToken("<|user|>", special=True, normalized=False),
            AddedToken("<|assistant|>", special=True, normalized=False),
            AddedToken("<think>", special=False, normalized=False),
            AddedToken("</think>", special=False, normalized=False),
            AddedToken("<|user|>_ext", special=True, normalized=False),
        ]
    )
    if tokens:
        backend.add_tokens(tokens)
    tok = TokenizersBackend(
        tokenizer_object=backend,
        unk_token="[UNK]",
        chat_template=chat_template,
    )
    return get_cached_tokenizer(tok)


def test_compile_added_tokens_pattern_leftmost_longest():
    assert compile_added_tokens_pattern([]).split("abc") == ["abc"]
    pat = compile_added_tokens_pattern(
        ["a", "ab", "abc", "bc", "[gMASK]", "<|user|>", "<|user|>_ext", "a+b"]
    )
    assert pat.findall("abc ab a bc [gMASK] <|user|>_ext <|user|> a+b") == [
        "abc",
        "ab",
        "a",
        "bc",
        "[gMASK]",
        "<|user|>_ext",
        "<|user|>",
        "a+b",
    ]
    # Leftmost match at index 0 ("ab") wins over longer later match ("bcd").
    pat2 = compile_added_tokens_pattern(["ab", "abcd", "bcd"])
    assert pat2.findall("abcd abc") == ["abcd", "ab"]


def test_text_ids_cache_lru_oversized_and_serialization():
    calls: list[list[str]] = []

    def encode_batch(texts: list[str]) -> list[list[int]]:
        calls.append(texts)
        return [[len(t)] * len(t) for t in texts]

    def entry_size(text: str) -> int:
        return sys.getsizeof(text) + sys.getsizeof((0,) * len(text))

    budget = entry_size("aa") + entry_size("bb")
    cache = TextIdsCache(max_bytes=budget)
    assert cache.encode(["aa", "bb", "aa"], encode_batch) == [
        (2, 2),
        (2, 2),
        (2, 2),
    ]
    # Touch "aa" so "bb" becomes LRU, then insert an oversized item (> max_bytes):
    # oversized item must return exact IDs without evicting warm entries.
    cache.encode(["aa"], encode_batch)
    huge = "x" * 2048
    assert cache.encode([huge], encode_batch) == [(2048,) * 2048]
    assert cache.encode(["aa", "bb"], encode_batch) == [(2, 2), (2, 2)]
    assert calls == [["aa", "bb"], [huge]]

    # Deep copy shares the cache; __reduce__ creates an empty cache with same bound.
    assert copy.deepcopy(cache) is cache
    cls, args = cache.__reduce__()
    rebuilt = cls(*args)
    assert rebuilt is not cache
    assert rebuilt.max_bytes == budget
    assert rebuilt._entries == {}


def test_text_ids_cache_thread_safety():
    cache = TextIdsCache(max_bytes=1 << 20)

    def encode_batch(texts: list[str]) -> list[list[int]]:
        return [[ord(c) for c in t] for t in texts]

    work = [[f"shared_{i % 5}", f"uniq_{i}_{j}"] for i in range(64) for j in range(2)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda batch: cache.encode(batch, encode_batch), work))
    for batch, got in zip(work, results, strict=True):
        expected = [tuple(ord(c) for c in t) for t in batch]
        assert got == expected


@pytest.mark.parametrize(
    ("norm", "pre"),
    [
        (None, pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)),
        (None, pre_tokenizers.ByteLevel(add_prefix_space=True, use_regex=True)),
        (
            normalizers.NFC(),
            pre_tokenizers.Sequence(
                [
                    pre_tokenizers.Split(Regex(r"'t|'s|\w+|\s+"), "isolated"),
                    pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
                ]
            ),
        ),
        (
            normalizers.Sequence(
                [normalizers.Replace(" ", "▁"), normalizers.Prepend("▁")]
            ),
            None,
        ),
        (normalizers.Lowercase(), pre_tokenizers.Metaspace(prepend_scheme="always")),
        (
            normalizers.Strip(True, True),
            pre_tokenizers.Metaspace(prepend_scheme="never"),
        ),
        (normalizers.BertNormalizer(), pre_tokenizers.BertPreTokenizer()),
    ],
)
def test_region_encoder_exactness_across_bpe_pipelines(norm, pre):
    tok = _build_bpe_tokenizer(norm=norm, pre=pre)
    enc = CachedRegionEncoder.try_from_tokenizer(tok)
    assert enc is not None

    cases = [
        "",
        "hello world",
        "<|user|><|assistant|><think></think>",
        "<|user|>_ext<|user|>abc<think>ab</think>abc",
        "don<|user|>'t ab<think>c</think>a b  \n\t ",
        "e\u0301<|user|>e\u0301<|assistant|>  ab  ",
        "<|use<|user|>user<thin<think>a</thin</think>",
    ]
    for text in cases:
        ref = tok.encode(text, add_special_tokens=False)
        assert enc.encode(text) == ref  # cold
        assert enc.encode(text) == ref  # warm


def test_region_encoder_exactness_unigram_and_wordpiece():
    uni_backend = Tokenizer(
        models.Unigram(
            [
                ("<unk>", 0.0),
                ("▁", -1.0),
                ("a", -2.0),
                ("b", -2.0),
                ("ab", -1.5),
                ("▁a", -1.2),
                ("▁ab", -1.1),
                ("▁b", -1.2),
            ],
            unk_id=0,
        )
    )
    uni_backend.normalizer = normalizers.Sequence(
        [normalizers.Replace(" ", "▁"), normalizers.Prepend("▁")]
    )
    uni_backend.add_special_tokens([AddedToken("<T>", special=True, normalized=False)])
    uni = TokenizersBackend(tokenizer_object=uni_backend, unk_token="<unk>")
    uni_enc = CachedRegionEncoder.try_from_tokenizer(uni)
    assert uni_enc is not None
    for s in ["", "a<T>b", "ab<T>a b", "<T>ab<T><T>a", " <T> a b "]:
        assert uni_enc.encode(s) == uni.encode(s, add_special_tokens=False)

    wp_backend = Tokenizer(
        models.WordPiece(
            vocab={"[UNK]": 0, "hello": 1, "world": 2, "##s": 3, "a": 4, "##b": 5},
            unk_token="[UNK]",
        )
    )
    wp_backend.normalizer = normalizers.BertNormalizer()
    wp_backend.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    wp_backend.add_special_tokens([AddedToken("<T>", special=True, normalized=False)])
    wp = TokenizersBackend(tokenizer_object=wp_backend, unk_token="[UNK]")
    wp_enc = CachedRegionEncoder.try_from_tokenizer(wp)
    assert wp_enc is not None
    for s in ["", "Hello<T>worlds", "ab<T>ab<T>", "<T>Hello worlds<T>"]:
        assert wp_enc.encode(s) == wp.encode(s, add_special_tokens=False)


@pytest.mark.parametrize(
    "post_kind",
    [
        "none",
        "byte_level",
        "bos",
        "bos_eos",
        "bert",
        "roberta",
        "seq_byte_bos",
    ],
)
def test_region_encoder_post_processors_and_truncation(post_kind):
    tok = _build_bpe_tokenizer(pre=pre_tokenizers.Whitespace())
    v = tok.get_vocab()
    if post_kind == "byte_level":
        tok._tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)
    elif post_kind == "bos":
        tok._tokenizer.post_processor = processors.TemplateProcessing(
            single=["<BOS>", "$A"], special_tokens=[("<BOS>", v["<BOS>"])]
        )
    elif post_kind == "bos_eos":
        tok._tokenizer.post_processor = processors.TemplateProcessing(
            single=["<BOS>", "$A", "<EOS>"],
            special_tokens=[("<BOS>", v["<BOS>"]), ("<EOS>", v["<EOS>"])],
        )
    elif post_kind == "bert":
        tok._tokenizer.post_processor = processors.BertProcessing(
            ("[SEP]", v["[SEP]"]), ("[CLS]", v["[CLS]"])
        )
    elif post_kind == "roberta":
        tok._tokenizer.post_processor = processors.RobertaProcessing(
            ("<EOS>", v["<EOS>"]), ("<BOS>", v["<BOS>"])
        )
    elif post_kind == "seq_byte_bos":
        tok._tokenizer.post_processor = processors.Sequence(
            [
                processors.ByteLevel(trim_offsets=False),
                processors.TemplateProcessing(
                    single=["<BOS>", "$A"],
                    special_tokens=[("<BOS>", v["<BOS>"])],
                ),
            ]
        )
    enc = CachedRegionEncoder.try_from_tokenizer(tok)
    assert enc is not None
    text = "<|user|> a b c <|assistant|> ab abc"
    for side in ("right", "left"):
        tok.truncation_side = side
        for add_sp in (False, True):
            for max_len in (None, 0, 1, 2, 3, 5, 32):
                trunc = max_len is not None
                ref = tok(
                    text,
                    add_special_tokens=add_sp,
                    truncation=trunc,
                    max_length=max_len,
                )["input_ids"]
                got = enc.try_encode(
                    tok,
                    text,
                    add_special_tokens=add_sp,
                    truncation=trunc,
                    max_length=max_len,
                )
                assert got == ref


def test_region_encoder_rejects_ineligible_tokenizers():
    # Metaspace prepend_scheme="first" depends on split index.
    tok_first = _build_bpe_tokenizer(
        pre=pre_tokenizers.Metaspace(prepend_scheme="first")
    )
    assert CachedRegionEncoder.try_from_tokenizer(tok_first) is None

    # Boundary-modifying or normalized added tokens.
    for kw in (
        {"single_word": True},
        {"lstrip": True},
        {"rstrip": True},
        {"normalized": True},
    ):
        tok_flag = _build_bpe_tokenizer(
            added=[AddedToken("<|user|>", special=True, **kw)]
        )
        assert CachedRegionEncoder.try_from_tokenizer(tok_flag) is None

    # No added tokens, or BPE dropout enabled.
    no_added_backend = Tokenizer(models.BPE(vocab={"a": 0, "b": 1}, merges=[]))
    no_added_tok = TokenizersBackend(tokenizer_object=no_added_backend)
    assert CachedRegionEncoder.try_from_tokenizer(no_added_tok) is None
    assert (
        CachedRegionEncoder.try_from_tokenizer(_build_bpe_tokenizer(dropout=0.1))
        is None
    )

    # Custom subclass overriding __call__ or apply_chat_template.
    tok = _build_bpe_tokenizer()
    tok_cls: Any = type(tok)

    class _CustomCallTok(tok_cls):  # type: ignore[valid-type, misc]
        def __call__(self, *args, **kwargs):
            return super().__call__(*args, **kwargs)

    custom_call = copy.copy(tok)
    custom_call.__class__ = _CustomCallTok
    assert CachedRegionEncoder.try_from_tokenizer(custom_call) is None

    class _CustomChatTok(tok_cls):  # type: ignore[valid-type, misc]
        def apply_chat_template(self, *args, **kwargs):
            return super().apply_chat_template(*args, **kwargs)

    custom_chat = copy.copy(tok)
    custom_chat.__class__ = _CustomChatTok
    enc_chat = CachedRegionEncoder.try_from_tokenizer(custom_chat)
    assert enc_chat is not None
    assert enc_chat.supports_chat_template_fast_path is False


def test_runtime_guards_split_special_tokens_and_vocab_mutation():
    tok = _build_bpe_tokenizer(pre=pre_tokenizers.ByteLevel(add_prefix_space=False))
    enc = CachedRegionEncoder.try_from_tokenizer(tok)
    assert enc is not None
    text = "<|user|>hello<|assistant|>world"
    assert enc.try_encode(tok, text) == tok.encode(text, add_special_tokens=False)

    # Runtime flip of split_special_tokens bypasses cache.
    tok.split_special_tokens = True
    assert enc.try_encode(tok, text) is None
    tok.split_special_tokens = False
    assert enc.try_encode(tok, text) is not None

    # Runtime addition of a new token invalidates the cached encoder.
    tok.add_tokens([AddedToken("<|brand_new|>", special=True, normalized=False)])
    assert enc.try_encode(tok, "<|brand_new|>hello") is None


@pytest.mark.parametrize("tokenize_in_template", [False, True])
@pytest.mark.parametrize("is_async", [False, True])
def test_hf_renderer_multiturn_incremental_reuse_and_exactness(
    tokenize_in_template, is_async, monkeypatch
):
    raw_tok = _build_bpe_tokenizer(
        norm=normalizers.NFC(),
        pre=pre_tokenizers.ByteLevel(add_prefix_space=False),
    )
    config = _MockVllmConfig(_MockModelConfig())
    renderer = HfRenderer(config, raw_tok)
    assert renderer._region_encoder is not None

    encoded_batches: list[list[str]] = []
    orig_encode_plain = renderer._region_encoder._encode_plain

    def spy_encode_plain(texts: list[str]) -> list[list[int]]:
        encoded_batches.append(list(texts))
        return orig_encode_plain(texts)

    monkeypatch.setattr(renderer._region_encoder, "_encode_plain", spy_encode_plain)

    history: list[dict[str, Any]] = [
        {"role": "system", "content": "system prompt a b c"},
    ]
    turns = [
        [{"role": "user", "content": "turn 1 hello world"}],
        [
            {
                "role": "assistant",
                "reasoning_content": "think 1 ab",
                "content": "reply 1 abc",
            },
            {"role": "user", "content": "turn 2 don't e\u0301"},
        ],
        [
            {
                "role": "assistant",
                "reasoning_content": "think 2 ab",
                "content": "reply 2 abc",
            },
            {"role": "user", "content": "turn 3 final"},
        ],
    ]
    chat_params = ChatParams(
        chat_template=CHAT_TEMPLATE,
        chat_template_content_format="string",
        chat_template_kwargs={
            "add_generation_prompt": True,
            "tokenize": tokenize_in_template,
        },
    )
    tok_params = TokenizeParams(max_total_tokens=4096, add_special_tokens=False)

    try:
        for turn_idx, delta in enumerate(turns):
            history = history + delta
            encoded_batches.clear()
            messages = cast(list[Any], history)
            if is_async:
                (conv,), (out,) = asyncio.run(
                    renderer.render_chat_async([messages], chat_params, tok_params)
                )
            else:
                (conv,), (out,) = renderer.render_chat(
                    [messages], chat_params, tok_params
                )

            ref_text = raw_tok.apply_chat_template(
                conv,
                chat_template=CHAT_TEMPLATE,
                tokenize=False,
                add_generation_prompt=True,
            )
            ref_ids = raw_tok.encode(ref_text, add_special_tokens=False)
            assert out["prompt_token_ids"] == ref_ids

            flat_encoded = [t for batch in encoded_batches for t in batch]
            if turn_idx > 0:
                # Earlier unchanged system/user turns must hit TextIdsCache.
                assert "system prompt a b c" not in flat_encoded
                assert "turn 1 hello world" not in flat_encoded

        # Re-running the exact same turn incurs zero new BPE encodes.
        encoded_batches.clear()
        _, (out_repeat,) = renderer.render_chat(
            [cast(list[Any], history)], chat_params, tok_params
        )
        assert out_repeat["prompt_token_ids"] == ref_ids
        assert encoded_batches == []

        # Non-default kwargs (return_offsets / return_dict) bypass cleanly.
        off_out = cast(
            dict[str, Any],
            renderer.tokenize_prompt(
                {"prompt": ref_text},
                TokenizeParams(
                    max_total_tokens=4096,
                    add_special_tokens=False,
                    return_token_offsets=True,
                ),
            ),
        )
        assert off_out["prompt_token_ids"] == ref_ids
        assert len(off_out["prompt_token_offsets"]) == len(ref_ids)

        batch_enc = cast(
            Any,
            safe_apply_chat_template(
                cast(Any, config.model_config),
                renderer.get_tokenizer(),
                conv,
                chat_template=CHAT_TEMPLATE,
                tokenize=True,
                return_dict=True,
                add_generation_prompt=True,
                region_encoder=renderer._region_encoder,
            ),
        )
        assert batch_enc["input_ids"] == ref_ids
    finally:
        renderer.shutdown()


def test_hf_renderer_concurrent_async_multiturn_exactness():
    raw_tok = _build_bpe_tokenizer(pre=pre_tokenizers.ByteLevel(add_prefix_space=False))
    renderer = HfRenderer(
        _MockVllmConfig(_MockModelConfig(renderer_num_workers=4)), raw_tok
    )
    chat_params = ChatParams(
        chat_template=CHAT_TEMPLATE,
        chat_template_content_format="string",
        chat_template_kwargs={"add_generation_prompt": True, "tokenize": False},
    )
    tok_params = TokenizeParams(max_total_tokens=4096, add_special_tokens=False)
    convs = [
        [
            {"role": "system", "content": "shared system a b c"},
            {"role": "user", "content": f"shared turn {i % 4} hello"},
            {"role": "assistant", "content": f"reply {i % 3} world"},
            {"role": "user", "content": f"unique query {i} don't ab"},
        ]
        for i in range(32)
    ]
    expected = [
        raw_tok.encode(
            raw_tok.apply_chat_template(
                c,
                chat_template=CHAT_TEMPLATE,
                tokenize=False,
                add_generation_prompt=True,
            ),
            add_special_tokens=False,
        )
        for c in convs
    ]

    async def run():
        return await asyncio.gather(
            *(
                renderer.render_chat_async(
                    [cast(list[Any], c)], chat_params, tok_params
                )
                for c in convs
            )
        )

    try:
        results = asyncio.run(run())
        got = [outs[0]["prompt_token_ids"] for _, outs in results]
        assert got == expected
    finally:
        renderer.shutdown()


def test_hf_renderer_captures_prepare_and_mm_added_tokens(monkeypatch):
    audio_token = "<|AUDIO|>"

    def create_processor(model_config, tokenizer):
        tokenizer.add_tokens([audio_token], special_tokens=True)
        return object()

    monkeypatch.setattr(base.mm_registry, "create_processor", create_processor)
    monkeypatch.setattr(base, "processor_cache_from_config", lambda config: None)
    monkeypatch.setattr(base, "processor_only_cache_from_config", lambda config: None)
    monkeypatch.setattr(base, "MultiModalTimingRegistry", lambda config: None)

    raw_tok = _build_bpe_tokenizer(pre=pre_tokenizers.ByteLevel(add_prefix_space=False))
    config = _MockVllmConfig(
        _MockModelConfig(enable_prompt_embeds=True, supports_multimodal_inputs=True)
    )
    renderer = HfRenderer(config, raw_tok)
    try:
        enc = renderer._region_encoder
        assert enc is not None
        assert PROMPT_EMBEDS_PLACEHOLDER_TOKEN in enc.added_vocab
        assert audio_token in enc.added_vocab

        pooled = renderer.get_tokenizer()
        prompt = f"<|user|>{audio_token} hello {PROMPT_EMBEDS_PLACEHOLDER_TOKEN}"
        got = cast(
            dict[str, Any],
            renderer.tokenize_prompt(
                {"prompt": prompt},
                TokenizeParams(max_total_tokens=4096, add_special_tokens=False),
            ),
        )
        assert got["prompt_token_ids"] == pooled.encode(
            prompt, add_special_tokens=False
        )
    finally:
        renderer.shutdown()
