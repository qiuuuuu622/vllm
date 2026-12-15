# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which deployments record the attention metadata builds of FULL decode steps
on SM80, SM90 and SM12x, that every metadata builder of their layers is one
the recording accepts, and which steps replay a recording."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.config import CUDAGraphMode
from vllm.models.deepseek_v41.compressor import CompressorBackend
from vllm.models.deepseek_v41.nvidia import specialized_decode
from vllm.models.deepseek_v41.nvidia.flashinfer_sparse import (
    DeepseekV4FlashInferSM120Attention,
)
from vllm.models.deepseek_v41.nvidia.specialized_decode import ampere, hopper
from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.attention import (
    DeepseekV41AmpereAttention,
)
from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.indexer_metadata import (  # noqa: E501
    AmpereIndexerBackend,
    AmpereIndexerMetadataBuilder,
)
from vllm.models.deepseek_v41.nvidia.specialized_decode.hopper.attention import (
    DeepseekV41HopperAttention,
)
from vllm.models.deepseek_v41.nvidia.specialized_decode.runtime.metadata_graphs import (  # noqa: E501
    AttnMetadataCudaGraphs,
    _recordable_builders,
    is_varlen_graph_key,
)
from vllm.models.deepseek_v41.nvidia.specialized_decode.runtime.model_state import (
    padded_decode_batch,
)
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerMetadataBuilder,
    DeepseekV41IndexerBackend,
)
from vllm.v1.worker.gpu.input_batch import InputBuffers


def _config(mode=CUDAGraphMode.FULL_AND_PIECEWISE, ubatching=False, dcp=1, pcp=1):
    return SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_mode=mode),
        parallel_config=SimpleNamespace(
            use_ubatching=ubatching,
            decode_context_parallel_size=dcp,
            prefill_context_parallel_size=pcp,
        ),
    )


@pytest.mark.parametrize("arch", ["sm80", "sm90", "sm120", "other"])
def test_sm80_sm90_and_sm12x_record(monkeypatch, arch):
    monkeypatch.setattr(ampere, "is_ampere", lambda: arch == "sm80")
    monkeypatch.setattr(hopper, "is_hopper", lambda: arch == "sm90")
    monkeypatch.setattr(
        specialized_decode,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: True,
            is_device_capability_family=lambda family: arch == f"sm{family}",
        ),
    )
    assert specialized_decode.records_decode_metadata(_config()) == (arch != "other")


@pytest.mark.parametrize(
    "config",
    [
        _config(mode=CUDAGraphMode.PIECEWISE),
        _config(mode=CUDAGraphMode.NONE),
        _config(ubatching=True),
        _config(dcp=2),
        _config(pcp=2),
    ],
)
def test_other_deployments_build_eagerly(monkeypatch, config):
    monkeypatch.setattr(hopper, "is_hopper", lambda: True)
    assert not specialized_decode.records_decode_metadata(config)


@pytest.mark.parametrize(
    "backend",
    [
        DeepseekV41AmpereAttention.backend_cls,
        DeepseekV41AmpereAttention.swa_backend_cls,
        AmpereIndexerBackend,
        DeepseekV41HopperAttention.backend_cls,
        DeepseekV41HopperAttention.swa_backend_cls,
        DeepseekV4FlashInferSM120Attention.backend_cls,
        DeepseekV4FlashInferSM120Attention.swa_backend_cls,
        # The SM90 and SM12x indexer keeps the stock backend without sparse logits.
        DeepseekV41IndexerBackend,
        CompressorBackend,
    ],
)
def test_builders_are_recordable(backend):
    assert backend.get_builder_cls() in _recordable_builders()


def _batch(query_lens, *, has_prefill, decode_graph_eligible, max_query_len=None):
    padded_reqs = len(query_lens) + 1
    return SimpleNamespace(
        num_reqs=len(query_lens),
        num_reqs_after_padding=padded_reqs,
        num_tokens=sum(query_lens),
        num_tokens_after_padding=padded_reqs * max(query_lens),
        num_scheduled_tokens=np.array(query_lens, dtype=np.int32),
        has_prefill=has_prefill,
        decode_graph_eligible=decode_graph_eligible,
        max_query_len=max_query_len,
    )


def test_admission_step_replays_decode_metadata():
    """A P/D decode admits a request with its prompt's last token, padded with
    placeholder drafts to the decode query length: the step replays the FULL
    decode graph, so it replays that shape's recorded metadata build too."""
    batch = _batch([6, 6, 6], has_prefill=True, decode_graph_eligible=True)
    assert AttnMetadataCudaGraphs.key(batch, CUDAGraphMode.FULL) == (3, 4, 18, 24)


@pytest.mark.parametrize(
    "batch, mode",
    [
        # A prefill chunk that does not run as a decode.
        (_batch([6, 6], has_prefill=True, decode_graph_eligible=False), "FULL"),
        (_batch([6, 6], has_prefill=False, decode_graph_eligible=True), "NONE"),
        (_batch([6, 6], has_prefill=False, decode_graph_eligible=True), "PIECEWISE"),
        # Full-packed max_query_len batch (num_tokens == padded_reqs * max_query_len)
        # cannot be varlen; falls back to eager.
        (
            SimpleNamespace(
                num_reqs=2,
                num_reqs_after_padding=2,
                num_tokens=12,
                num_tokens_after_padding=12,
                num_scheduled_tokens=np.array([6, 6], dtype=np.int32),
                has_prefill=False,
                decode_graph_eligible=True,
                max_query_len=6,
            ),
            "FULL",
        ),
    ],
)
def test_other_steps_build_eagerly(batch, mode):
    assert AttnMetadataCudaGraphs.key(batch, CUDAGraphMode[mode]) is None


def test_varlen_decode_steps_produce_varlen_key():
    """Adaptive verification and mixed-length pure-decode steps map to a
    5-tuple varlen key independent of unpadded num_reqs."""
    # Adaptive verification trimmed batch: host num_scheduled_tokens is the
    # upper bound [6]*58 while num_tokens=240 fits the 240 varlen bucket.
    av_b58 = SimpleNamespace(
        num_reqs=58,
        num_reqs_after_padding=64,
        num_tokens=240,
        num_tokens_after_padding=240,
        num_scheduled_tokens=np.full(58, 6, dtype=np.int32),
        has_prefill=False,
        decode_graph_eligible=True,
        max_query_len=6,
    )
    av_b48 = SimpleNamespace(
        num_reqs=48,
        num_reqs_after_padding=64,
        num_tokens=240,
        num_tokens_after_padding=240,
        num_scheduled_tokens=np.full(48, 6, dtype=np.int32),
        has_prefill=False,
        decode_graph_eligible=True,
        max_query_len=6,
    )
    key_58 = AttnMetadataCudaGraphs.key(av_b58, CUDAGraphMode.FULL)
    key_48 = AttnMetadataCudaGraphs.key(av_b48, CUDAGraphMode.FULL)
    assert key_58 == (0, 64, 240, 240, 6)
    assert key_48 == key_58
    assert is_varlen_graph_key(key_58)

    # Adaptive verification with host uniform [6, 6] and max_query_len=6.
    av_small = _batch(
        [6, 6], has_prefill=False, decode_graph_eligible=True, max_query_len=6
    )
    assert AttnMetadataCudaGraphs.key(av_small, CUDAGraphMode.FULL) == (0, 3, 12, 18, 6)

    # Non-AV mixed-length pure decode.
    mixed = _batch([6, 3], has_prefill=False, decode_graph_eligible=True)
    assert AttnMetadataCudaGraphs.key(mixed, CUDAGraphMode.FULL) == (0, 3, 9, 18, 6)


def test_varlen_capture_keys_and_padded_decode_batch():
    """Varlen FULL decode keys are emitted when enabled and padded_decode_batch
    constructs strictly non-uniform dummy query lengths reaching max_query_len."""
    req_sizes = [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64]
    vl_sizes = [8, 16, 32, 64, 128, 192, 224, 240, 256, 320, 384]
    comp = SimpleNamespace(
        decode_cudagraph_capture_request_sizes=req_sizes,
        max_decode_cudagraph_capture_requests=64,
        max_decode_cudagraph_capture_tokens=384,
        cudagraph_capture_sizes=vl_sizes,
        max_cudagraph_capture_size=384,
    )
    cfg = SimpleNamespace(
        compilation_config=comp,
        scheduler_config=SimpleNamespace(max_num_seqs=64),
        parallel_config=SimpleNamespace(data_parallel_size=24),
        get_decode_cudagraph_query_lens=lambda _q: {6: 64},
        get_varlen_decode_cudagraph_token_sizes=lambda _q: vl_sizes,
    )
    graphs = AttnMetadataCudaGraphs(cfg, decode_query_len=6)
    keys = set(graphs.capture_keys(include_varlen=True))
    assert (0, 64, 224, 224, 6) in keys
    assert (0, 64, 240, 240, 6) in keys
    assert (0, 64, 256, 256, 6) in keys
    assert (0, 64, 232, 240, 6) in keys
    # 384 == 64 * 6 is necessarily uniform, never a varlen key.
    assert (0, 64, 384, 384, 6) not in keys

    keys_no_varlen = graphs.capture_keys(include_varlen=False)
    assert not any(is_varlen_graph_key(k) for k in keys_no_varlen)

    buffers = InputBuffers(
        max_num_reqs=64, max_num_tokens=384, device=torch.device("cpu")
    )
    for key in [(0, 64, 224, 224, 6), (0, 64, 240, 240, 6), (0, 4, 20, 20, 6)]:
        batch = padded_decode_batch(key, buffers, max_model_len=8192)
        _, padded_reqs, num_tokens, padded_tokens, max_q = key
        assert batch.num_reqs_after_padding == padded_reqs
        assert batch.num_tokens == num_tokens
        assert batch.num_tokens_after_padding == padded_tokens
        assert batch.max_query_len == max_q
        assert int(batch.query_start_loc_np[-1]) == num_tokens
        assert batch.query_start_loc.tolist() == batch.query_start_loc_np.tolist()
        lens = np.diff(batch.query_start_loc_np)
        assert int(lens.max()) == min(max_q, num_tokens)
        assert int(lens.min()) < int(lens.max())


def test_can_record_varlen_checks_indexer_support():
    """Varlen recording requires flattened or varlen-native indexer support
    (or Ampere's own varlen kernel)."""
    cfg = SimpleNamespace()

    def _group(builder):
        return SimpleNamespace(get_metadata_builder=lambda: builder)

    # Flattened SM120/SM90 indexer -> varlen-recordable.
    flat_idx = DeepseekV32IndexerMetadataBuilder.__new__(
        DeepseekV32IndexerMetadataBuilder
    )
    flat_idx.use_flattening = True
    flat_idx.supports_varlen = False
    graphs_flat = AttnMetadataCudaGraphs(cfg, decode_query_len=6)
    assert graphs_flat.can_record_varlen([[_group(flat_idx)]])

    # Native-only indexer -> uniform recordable, not varlen recordable.
    native_idx = DeepseekV32IndexerMetadataBuilder.__new__(
        DeepseekV32IndexerMetadataBuilder
    )
    native_idx.use_flattening = False
    native_idx.supports_varlen = False
    graphs_native = AttnMetadataCudaGraphs(cfg, decode_query_len=6)
    assert graphs_native.can_record([[_group(native_idx)]])
    assert not graphs_native.can_record_varlen([[_group(native_idx)]])

    # Ampere indexer uses its own varlen decode kernel -> varlen-recordable.
    amp_idx = AmpereIndexerMetadataBuilder.__new__(AmpereIndexerMetadataBuilder)
    amp_idx.use_flattening = False
    amp_idx.supports_varlen = False
    graphs_amp = AttnMetadataCudaGraphs(cfg, decode_query_len=6)
    assert graphs_amp.can_record_varlen([[_group(amp_idx)]])
