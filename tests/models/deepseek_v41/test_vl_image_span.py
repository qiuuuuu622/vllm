# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.models.deepseek_v41.common.mm_preprocess import (
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_START,
)
from vllm.models.deepseek_v41.common.vl_cudagraph import (
    DeepseekV4VLEncoderCudaGraphMixin,
)


class _Span(DeepseekV4VLEncoderCudaGraphMixin):
    def __init__(self, dim: int, device: str):
        self.image_start = torch.randn(dim, device=device)
        self.image_end = torch.randn(dim, device=device)
        self.image_newline = torch.randn(dim, device=device)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("on_device", [False, True])
def test_image_span_places_rows_and_delimiters(on_device: bool):
    """A 2 x 3 grid: START, 2 rows of (3 IMAGE + NEW_LINE), END."""
    h, w, dim = 2, 3, 8
    row = [IMAGE] * w + [IMAGE_NEW_LINE]
    types = torch.tensor([IMAGE_START] + row * h + [IMAGE_END])
    if on_device:
        types = types.cuda()
    span_module = _Span(dim, "cuda")
    embeds = torch.randn(h * w, dim, device="cuda", dtype=torch.bfloat16)

    span = span_module._build_image_span(embeds, types)

    types = types.cpu()
    assert span.shape == (types.numel(), dim)
    torch.testing.assert_close(span[types == IMAGE], embeds, rtol=0, atol=0)
    for kind, vector in (
        (IMAGE_START, span_module.image_start),
        (IMAGE_NEW_LINE, span_module.image_newline),
        (IMAGE_END, span_module.image_end),
    ):
        expected = vector.to(torch.bfloat16).expand(int((types == kind).sum()), -1)
        torch.testing.assert_close(span[types == kind], expected, rtol=0, atol=0)
