# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which deployments record the attention metadata builds of FULL decode steps
on SM80, SM90 and SM12x, that every metadata builder of their layers is one
the recording accepts, and which steps replay a recording."""

from types import SimpleNamespace

import numpy as np
import pytest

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
)
from vllm.models.deepseek_v41.nvidia.specialized_decode.hopper.attention import (
    DeepseekV41HopperAttention,
)
from vllm.models.deepseek_v41.nvidia.specialized_decode.runtime.metadata_graphs import (  # noqa: E501
    AttnMetadataCudaGraphs,
    _recordable_builders,
)
from vllm.v1.attention.backends.mla.indexer import DeepseekV41IndexerBackend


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
        # Adaptive verification: host query lengths are only bounds.
        (
            _batch(
                [6, 6], has_prefill=False, decode_graph_eligible=True, max_query_len=6
            ),
            "FULL",
        ),
        (_batch([6, 3], has_prefill=False, decode_graph_eligible=True), "FULL"),
    ],
)
def test_other_steps_build_eagerly(batch, mode):
    assert AttnMetadataCudaGraphs.key(batch, CUDAGraphMode[mode]) is None
