# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline unit tests for skipping redundant slow Python tokenizer loading
on RustFrontend headless EngineCore processes."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm.config.model import ModelConfig
from vllm.config.reasoning import ReasoningConfig
from vllm.config.structured_outputs import StructuredOutputsConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.v1.structured_output import StructuredOutputManager


def _make_fake_vllm_config(
    *,
    skip_tokenizer_init: bool = False,
    max_num_seqs: int = 16,
) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(
            skip_tokenizer_init=skip_tokenizer_init,
            tokenizer="fake-slow-tokenizer",
            model="fake-slow-tokenizer",
            tokenizer_mode="auto",
            tokenizer_revision=None,
            trust_remote_code=False,
            runner_type="generate",
            hf_config=None,
        ),
        parallel_config=SimpleNamespace(distributed_executor_backend="mp"),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
        structured_outputs_config=StructuredOutputsConfig(),
    )


def test_structured_output_manager_defers_tokenizer_under_rust_frontend(monkeypatch):
    """With VLLM_USE_RUST_FRONTEND=1, StructuredOutputManager must NOT eagerly
    load the slow Python tokenizer during __init__, yet still loads it lazily
    on first access when a structured-output request arrives."""
    load_calls: list[object] = []
    fake_tok = SimpleNamespace(name="lazy_tok")

    def fake_cached_tok(model_config, **kwargs):
        load_calls.append(model_config)
        return fake_tok

    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "1")
    monkeypatch.setattr(
        "vllm.v1.structured_output.cached_tokenizer_from_config",
        fake_cached_tok,
    )

    mgr = StructuredOutputManager(_make_fake_vllm_config(skip_tokenizer_init=False))
    try:
        # Startup did NOT touch the slow Python tokenizer.
        assert load_calls == []
        # First structured-output access lazily initializes and caches it.
        assert mgr.tokenizer is fake_tok
        assert mgr.tokenizer is fake_tok
        assert len(load_calls) == 1
    finally:
        mgr.clear_backend()


def test_structured_output_manager_eager_without_rust_frontend(monkeypatch):
    """Without VLLM_USE_RUST_FRONTEND, preserve existing eager tokenizer init."""
    load_calls: list[object] = []
    fake_tok = SimpleNamespace(name="eager_tok")

    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "0")
    monkeypatch.setattr(
        "vllm.v1.structured_output.cached_tokenizer_from_config",
        lambda model_config, **kwargs: load_calls.append(model_config) or fake_tok,
    )

    mgr = StructuredOutputManager(_make_fake_vllm_config(skip_tokenizer_init=False))
    try:
        assert len(load_calls) == 1
        assert mgr.tokenizer is fake_tok
    finally:
        mgr.clear_backend()


def test_structured_output_manager_skip_tokenizer_init_has_no_tokenizer(monkeypatch):
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "1")
    monkeypatch.setenv("VLLM_RUST_HEADLESS_SKIP_TOKENIZER", "0")
    mgr = StructuredOutputManager(_make_fake_vllm_config(skip_tokenizer_init=True))
    assert not hasattr(mgr, "tokenizer")
    with pytest.raises(AttributeError, match="skip_tokenizer_init=True"):
        _ = mgr.tokenizer
    mgr.clear_backend()


def test_structured_output_manager_lazy_init_under_rust_headless_skip(monkeypatch):
    """Under VLLM_RUST_HEADLESS_SKIP_TOKENIZER=1, StructuredOutputManager keeps
    zero startup cost (no eager tokenizer load or executor creation) yet lazily
    initializes and caches both tokenizer and executor on first grammar request."""
    load_calls: list[tuple[object, bool]] = []
    fake_tok = SimpleNamespace(name="headless_lazy_tok")

    def fake_cached_tok(model_config, *, ignore_skip_tokenizer_init=False, **kwargs):
        load_calls.append((model_config, ignore_skip_tokenizer_init))
        return fake_tok

    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "1")
    monkeypatch.setenv("VLLM_RUST_HEADLESS_SKIP_TOKENIZER", "1")
    monkeypatch.setattr(
        "vllm.v1.structured_output.cached_tokenizer_from_config",
        fake_cached_tok,
    )

    mgr = StructuredOutputManager(_make_fake_vllm_config(skip_tokenizer_init=True))
    try:
        # Startup must not load tokenizer or create ThreadPoolExecutor.
        assert load_calls == []
        assert not hasattr(mgr, "executor")

        # First access lazily loads with ignore_skip_tokenizer_init=True and caches.
        assert mgr.tokenizer is fake_tok
        assert mgr.tokenizer is fake_tok
        assert len(load_calls) == 1
        assert load_calls[0][1] is True

        # Lazy executor creation on async grammar submission + caching.
        exec1 = mgr._get_executor()
        exec2 = mgr._get_executor()
        assert exec1 is exec2
        assert mgr.executor is exec1
    finally:
        mgr.clear_backend()


def test_cached_tokenizer_from_config_ignore_skip_flag(monkeypatch):
    """cached_tokenizer_from_config returns None when skip_tokenizer_init=True
    unless ignore_skip_tokenizer_init=True is explicitly requested."""
    from vllm.tokenizers import registry as tok_registry

    fake_tok = SimpleNamespace(name="tok")
    monkeypatch.setattr(
        tok_registry, "cached_get_tokenizer", lambda *a, **kw: fake_tok
    )
    mc = _make_fake_vllm_config(skip_tokenizer_init=True).model_config
    assert tok_registry.cached_tokenizer_from_config(mc) is None
    assert (
        tok_registry.cached_tokenizer_from_config(mc, ignore_skip_tokenizer_init=True)
        is fake_tok
    )


def test_rust_headless_skip_tokenizer_block_reasons():
    """Verify every Python-side tokenizer consumer blocks auto-skip cleanly."""
    args = EngineArgs(model="dummy-model")
    text_only_mc = SimpleNamespace(supports_multimodal_inputs=False)
    vlm_mc = SimpleNamespace(supports_multimodal_inputs=True)

    # Safe text-only case -> None (allowed to skip).
    assert (
        args._rust_headless_skip_tokenizer_block_reason(
            text_only_mc, explicit_reasoning_config=False
        )
        is None
    )

    # Active multimodal model -> blocked.
    reason = args._rust_headless_skip_tokenizer_block_reason(
        vlm_mc, explicit_reasoning_config=False
    )
    assert reason is not None and "multimodal" in reason

    # Explicit --reasoning-config -> blocked.
    reason = args._rust_headless_skip_tokenizer_block_reason(
        text_only_mc, explicit_reasoning_config=True
    )
    assert reason is not None and "reasoning_config" in reason

    # Ergo tokenizer_mode -> blocked.
    args_ergo = EngineArgs(model="dummy-model", tokenizer_mode="ergo")
    reason = args_ergo._rust_headless_skip_tokenizer_block_reason(
        text_only_mc, explicit_reasoning_config=False
    )
    assert reason is not None and "ergo" in reason

    # Structured-output reasoning parser -> blocked.
    args_soc = EngineArgs(
        model="dummy-model",
        structured_outputs_config=StructuredOutputsConfig(reasoning_parser="kimi_k3"),
    )
    reason = args_soc._rust_headless_skip_tokenizer_block_reason(
        text_only_mc, explicit_reasoning_config=False
    )
    assert reason is not None and "structured_outputs_config" in reason


def test_reasoning_config_initialize_token_ids_safe_when_skip_tokenizer_init():
    """ReasoningConfig.initialize_token_ids must no-op cleanly when
    skip_tokenizer_init=True instead of crashing on None tokenizer."""
    rc = ReasoningConfig(reasoning_parser="deepseek_r1")
    mc = SimpleNamespace(skip_tokenizer_init=True)
    rc.initialize_token_ids(mc)  # type: ignore[arg-type]
    assert not rc.enabled
    assert rc.reasoning_start_token_ids is None


def test_model_config_supports_multimodal_probes_without_tokenizer_first(monkeypatch):
    """ModelConfig._supports_multimodal_inputs() tries load_tokenizer=False
    first so text-only `--limit-mm-per-prompt '{"image": 0}'` on VLMs avoids
    loading the slow Python tokenizer, falling back only when required."""
    calls: list[bool] = []

    class FakeRegistry:
        def get_processing_info(self, model_config, *, load_tokenizer: bool = True):
            calls.append(load_tokenizer)
            return SimpleNamespace(supported_mm_limits={"image": None})

    import vllm.multimodal as mm_mod

    monkeypatch.setattr(mm_mod, "MULTIMODAL_REGISTRY", FakeRegistry())

    fake_self = SimpleNamespace(
        is_multimodal_model=True,
        skip_tokenizer_init=False,
        runner_type="generate",
        model="fake-vlm",
        get_multimodal_config=lambda: SimpleNamespace(
            get_limit_per_prompt=lambda m: 0,
            enable_mm_embeds=False,
        ),
    )

    supported = ModelConfig._supports_multimodal_inputs(fake_self)  # type: ignore[arg-type]
    assert supported is False
    assert calls == [False]

    # When ProcessingInfo.__init__ raises ValueError without a tokenizer,
    # fall back to load_tokenizer=True if skip_tokenizer_init is False.
    calls.clear()

    class FallbackRegistry:
        def get_processing_info(self, model_config, *, load_tokenizer: bool = True):
            calls.append(load_tokenizer)
            if not load_tokenizer:
                raise ValueError("tokenizer required")
            return SimpleNamespace(supported_mm_limits={"image": None})

    monkeypatch.setattr(mm_mod, "MULTIMODAL_REGISTRY", FallbackRegistry())
    fake_self_vlm = SimpleNamespace(
        is_multimodal_model=True,
        skip_tokenizer_init=False,
        runner_type="generate",
        model="fake-vlm",
        get_multimodal_config=lambda: SimpleNamespace(
            get_limit_per_prompt=lambda m: 4,
            enable_mm_embeds=False,
        ),
    )
    assert ModelConfig._supports_multimodal_inputs(fake_self_vlm) is True  # type: ignore[arg-type]
    assert calls == [False, True]


def test_kimi_k3_processing_info_supports_limits_without_tokenizer():
    """KimiK3ProcessingInfo can report supported_mm_limits when ctx.tokenizer is
    None (load_tokenizer=False probe) without loading tokenizer/image_processor."""
    from vllm.models.kimi_k3.common.mm_preprocess import KimiK3ProcessingInfo
    from vllm.multimodal.processing.context import InputProcessingContext
    from vllm.transformers_utils.configs.kimi_k3 import KimiK3Config

    fake_cfg = MagicMock(spec=KimiK3Config)
    fake_mc = SimpleNamespace(hf_config=fake_cfg)
    ctx = InputProcessingContext(fake_mc, tokenizer=None)  # type: ignore[arg-type]

    info = KimiK3ProcessingInfo(ctx)
    assert info.get_supported_mm_limits() == {"image": None}
    # Accessing tokenizer-backed properties still raises cleanly when None.
    with pytest.raises(ValueError, match="skip_tokenizer_init=True"):
        _ = info.media_token_id
