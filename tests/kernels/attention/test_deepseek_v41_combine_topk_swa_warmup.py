# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CombineTopkSwaIndicesKernel warmup must cover the pointer alignments that the
chunked sparse prefill passes at runtime."""

import ast
import inspect
from contextlib import contextmanager
from dataclasses import fields
from types import SimpleNamespace

import pytest
import torch

from vllm.models.deepseek_v4.common.ops import cache_utils as v4_cache_utils
from vllm.models.deepseek_v41.common.ops import cache_utils as v41_cache_utils
from vllm.models.deepseek_v41.common.ops.cache_utils import (
    _COMBINE_TOPK_SWA_INDICES_KERNEL,
    combine_topk_swa_indices,
)
from vllm.platforms import current_platform

TOPK = 512
WINDOW = 128
NUM_REQS = 3
QUERY_LEN = 4


def _extract_kernel_do_not_specialize(
    module_path: str, class_name: str, method_name: str
) -> set[str]:
    """Parse `@triton.jit(do_not_specialize=[...])` directly from source so
    CPU-only CI without Triton can verify specialization exclusions."""
    with open(module_path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=module_path)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    for dec in item.decorator_list:
                        if isinstance(dec, ast.Call):
                            for kw in dec.keywords:
                                if kw.arg == "do_not_specialize":
                                    values = ast.literal_eval(kw.value)
                                    return set(values)
    raise AssertionError(
        f"do_not_specialize not found on {class_name}.{method_name} in {module_path}"
    )


def _vllm_config():
    hf_config = SimpleNamespace(
        compress_ratios=[0, 0, 2, 2, 1, 1, 0],
        index_topk=TOPK,
        sliding_window=WINDOW,
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16384),
    )


def test_dsv41_combine_topk_swa_no_pointer_specialization_cpu() -> None:
    """DSv4.1 CombineTopkSwaIndicesKernel must exclude all pointer arguments
    from Triton specialization and drop TritonPointerInputVariant from CompileKey."""
    kernel_cls = v41_cache_utils.CombineTopkSwaIndicesKernel
    key_fields = [f.name for f in fields(kernel_cls.CompileKey)]
    assert "input_variant" not in key_fields
    assert key_fields == ["TOP_K", "COMPRESS_RATIO", "WINDOW_SIZE", "PADDED_TOP_K"]

    do_not_spec = _extract_kernel_do_not_specialize(
        inspect.getsourcefile(v41_cache_utils) or "",
        "CombineTopkSwaIndicesKernel",
        "kernel",
    )
    expected_unspecialized = {
        "combined_indices_ptr",
        "combined_indices_stride",
        "combined_lens_ptr",
        "topk_indices_ptr",
        "topk_indices_stride",
        "query_start_loc_ptr",
        "seq_lens_ptr",
        "gather_lens_ptr",
        "M",
        "N",
    }
    assert expected_unspecialized <= do_not_spec

    keys = _COMBINE_TOPK_SWA_INDICES_KERNEL.get_warmup_keys(_vllm_config())
    assert len(keys) == 3
    assert {k.COMPRESS_RATIO for k in keys} == {0, 1, 2}
    assert all(k.WINDOW_SIZE == WINDOW and k.PADDED_TOP_K == TOPK for k in keys)

    # Verify compile() forwards plain unspecialized warmup tensors cleanly.
    warmup_calls: list[tuple[tuple, dict]] = []
    stub_kernel = SimpleNamespace(
        warmup=lambda *args, **kwargs: warmup_calls.append((args, kwargs))
    )
    inst = kernel_cls()
    inst.kernel = stub_kernel  # type: ignore[assignment]
    inst.compile(keys[0])
    assert len(warmup_calls) == 1
    assert warmup_calls[0][1]["TOP_K"] == keys[0].TOP_K
    assert warmup_calls[0][1]["COMPRESS_RATIO"] == keys[0].COMPRESS_RATIO


def test_dsv4_combine_topk_swa_no_pointer_specialization_cpu() -> None:
    """DSv4 CombineTopkSwaIndicesKernel must exclude all pointer arguments
    from Triton specialization and drop TritonPointerInputVariant from CompileKey."""
    kernel_cls = v4_cache_utils.CombineTopkSwaIndicesKernel
    key_fields = [f.name for f in fields(kernel_cls.CompileKey)]
    assert "input_variant" not in key_fields
    assert key_fields == [
        "TOP_K",
        "COMPRESS_RATIO",
        "WINDOW_SIZE",
        "IMAGE_WIDTH",
        "PADDED_TOP_K",
    ]

    do_not_spec = _extract_kernel_do_not_specialize(
        inspect.getsourcefile(v4_cache_utils) or "",
        "CombineTopkSwaIndicesKernel",
        "kernel",
    )
    expected_unspecialized = {
        "combined_indices_ptr",
        "combined_indices_stride",
        "combined_lens_ptr",
        "topk_indices_ptr",
        "topk_indices_stride",
        "query_start_loc_ptr",
        "seq_lens_ptr",
        "gather_lens_ptr",
        "left_visible_ptr",
        "right_visible_ptr",
        "M",
        "N",
    }
    assert expected_unspecialized <= do_not_spec

    v4_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=32768,
            hf_config=SimpleNamespace(
                compress_ratios=[1, 4, 128],
                index_topk=2048,
                sliding_window=WINDOW,
            ),
        ),
    )
    inst = kernel_cls()
    keys = inst.get_warmup_keys(v4_cfg)
    assert keys
    # No duplicate keys across alignment variants.
    assert len(keys) == len(set(keys))
    inputs = inst.warmup_inputs(keys[0])
    assert inputs["TOP_K"] == keys[0].TOP_K
    assert inputs["topk_indices"].shape == (1, keys[0].PADDED_TOP_K)


@contextmanager
def _record_compiles():
    from triton import knobs

    previous = knobs.runtime.jit_post_compile_hook
    compiled: list[str] = []

    def hook(**kwargs):
        compiled.append(getattr(kwargs.get("fn"), "name", "<unknown>"))
        if previous is not None:
            return previous(**kwargs)
        return None

    knobs.runtime.jit_post_compile_hook = hook
    try:
        yield compiled
    finally:
        knobs.runtime.jit_post_compile_hook = previous


def _int32(values: int, fill: int, offset: int) -> torch.Tensor:
    buffer = torch.full((offset + values,), fill, dtype=torch.int32, device="cuda")
    return buffer[offset:]


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Triton kernels require a GPU"
)
def test_warmup_covers_chunked_prefill_pointer_alignments():
    pytest.importorskip("triton")
    _COMBINE_TOPK_SWA_INDICES_KERNEL.warmup(_vllm_config())

    topk_indices = torch.zeros(
        (NUM_REQS * QUERY_LEN, TOPK), dtype=torch.int32, device="cuda"
    )
    # The chunked prefill slices query_start_loc at num_decodes + chunk_start
    # and gather_lens at chunk_start. ROCm's seq_lens is seq_lens[num_decodes:]
    # sliced again at chunk_start, so it carries the num_decodes offset too.
    num_decodes, chunk_start = 1, 1
    batch_offset = num_decodes + chunk_start
    query_start_loc = torch.arange(
        0,
        (batch_offset + NUM_REQS + 1) * QUERY_LEN,
        QUERY_LEN,
        dtype=torch.int32,
        device="cuda",
    )[batch_offset : batch_offset + NUM_REQS + 1]
    seq_lens = _int32(NUM_REQS, 4096, batch_offset)
    gather_lens = _int32(NUM_REQS, 1024, chunk_start)
    with _record_compiles() as compiled:
        for ratio in (0, 1, 2):
            combine_topk_swa_indices(
                topk_indices,
                query_start_loc,
                seq_lens,
                gather_lens,
                WINDOW,
                ratio,
                TOPK if ratio else 0,
                4096,
                4096,
            )
        torch.accelerator.synchronize()

    assert not compiled, f"JIT compiled after warmup: {compiled}"
