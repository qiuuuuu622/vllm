# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Warmup kernels used during model execution.
This is useful specifically for JIT'ed kernels as we don't want JIT'ing to
happen during model execution.
"""

import gc
import json
import sys
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.warmup.attention_warmup import (
    mixed_batch_attention_warmup,
)
from vllm.model_executor.warmup.b12x_warmup import b12x_warmup
from vllm.model_executor.warmup.cutedsl_warmup import cutedsl_warmup
from vllm.model_executor.warmup.deep_gemm_warmup import deep_gemm_warmup
from vllm.model_executor.warmup.flashinfer_autotune_cache import (
    flashinfer_autotune_skip_ops,
    get_flashinfer_mm_encoder_autotune_config,
    resolve_flashinfer_autotune_v2_root,
    resolve_rank_flashinfer_autotune_file,
    use_flashinfer_autotune_v2,
)
from vllm.model_executor.warmup.flashinfer_sparse_mla_warmup import (
    autotune_hisparse_flashinfer_attention,
    deepseek_v4_sparse_mla_attention_warmup,
    flashinfer_sparse_mla_decode_autotune_warmup,
)
from vllm.model_executor.warmup.humming_warmup import humming_warmup
from vllm.model_executor.warmup.kimi_k3_triton_warmup import (
    kimi_k3_triton_warmup,
)
from vllm.model_executor.warmup.qwen4_exp_qsa_warmup import (
    qwen4_exp_qsa_triton_warmup,
)
from vllm.model_executor.warmup.qwen_triton_warmup import qwen_triton_warmup
from vllm.model_executor.warmup.qwen_vl_triton_warmup import qwen_vl_triton_warmup
from vllm.model_executor.warmup.replayssm_warmup import (
    replayssm_autotune_warmup,
    replayssm_lifecycle_warmup,
)
from vllm.model_executor.warmup.scheduler import (
    estimate_shape_compile_weight,
    schedule_warmup_items_for_rank,
)
from vllm.model_executor.warmup.watermark_sample_warmup import (
    watermark_sample_warmup,
)
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import is_deep_gemm_supported
from vllm.utils.flashinfer import has_flashinfer
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.worker.utils import copy_kv_cache_blocks_inplace

if TYPE_CHECKING:
    from vllm.config import MultiModalConfig
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)

_LL_BF16_WARMUP_M_RANGE = range(1, 17)


@contextmanager
def _outside_kv_cache_transient_window(worker: "Worker") -> Generator[None]:
    """Keep a one-off tuning step out of the extensible KV cache's reserve.

    An extensible KV cache keeps free the allocator peak its warmup steps reach
    (`reserved_headroom_bytes`). Autotuning profiles every candidate tactic
    over all token buckets on scratch buffers that serving never allocates
    again, so its peak is not a serving transient. Record the transient reached
    before tuning, then restart peak tracking afterwards; the warmup steps that
    follow run with the tuned tactics and measure their own transients.
    """
    kv_cache = worker.model_runner.extensible_kv_cache
    if kv_cache is None:
        yield
        return
    kv_cache.record_transient_peak()
    try:
        yield
    finally:
        gc.collect()
        torch.accelerator.synchronize()
        torch.accelerator.reset_peak_memory_stats(worker.device)


def _warmup_flashinfer_attention(worker: "Worker") -> None:
    from vllm.distributed.parallel_state import get_pp_group

    # Only warmup if the model has FlashInfer attention groups
    # and is not a pooling model
    def _is_flashinfer_backend(backend):
        try:
            return backend.get_name() == "FLASHINFER"
        except NotImplementedError:
            return False

    local_flashinfer_warmup = (
        not worker.model_runner.is_pooling_model
        and bool(worker.model_runner.attn_groups)
        and any(
            _is_flashinfer_backend(group.backend)
            for groups in worker.model_runner.attn_groups
            for group in groups
        )
    )
    # The mixed warmup uses worker.execute_model, which participates in PP
    # send/recv operations. Every PP rank must make the same warmup decision.
    pp_group = get_pp_group()
    eligible_pp_ranks = int(local_flashinfer_warmup)
    if pp_group.world_size > 1:
        eligibility = torch.tensor([eligible_pp_ranks], dtype=torch.int32, device="cpu")
        pp_group.cpu_all_reduce_(eligibility)
        eligible_pp_ranks = int(eligibility.item())

    if eligible_pp_ranks > 0:
        logger.info_once("Warming up FlashInfer attention.")
        mixed_batch_attention_warmup(worker)


def _ll_bf16_router_shapes_from_model(
    model: torch.nn.Module,
) -> tuple[tuple[int, int], ...]:
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

    shapes: set[tuple[int, int]] = set()
    for module in model.modules():
        if not isinstance(module, GateLinear):
            continue
        weight = getattr(module, "weight", None)
        if not isinstance(weight, torch.Tensor):
            continue
        if weight.dim() != 2 or weight.dtype != torch.bfloat16:
            continue
        n, k = weight.shape
        if k % 8 == 0:
            shapes.add((int(k), int(n)))
    return tuple(sorted(shapes))


def _warmup_ll_bf16_router_gemm(model: torch.nn.Module) -> None:
    from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import (
        SM12X_LM_HEAD_MIN_K,
        SM12X_LM_HEAD_MIN_N,
        LLBf16Gemm,
        ll_bf16_gemm_c1_pdl_kernel,
        ll_bf16_gemm_kernel,
        low_batch_warmup_shapes_by_dtype,
    )
    from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import (
        is_available as is_ll_bf16_gemm_available,
    )

    if not is_ll_bf16_gemm_available():
        return

    shapes_by_dtype: dict[torch.dtype, set[tuple[int, int]]] = {}
    router_shapes = _ll_bf16_router_shapes_from_model(model)
    if router_shapes:
        shapes_by_dtype.setdefault(torch.float32, set()).update(router_shapes)
    for out_dtype, low_shapes in low_batch_warmup_shapes_by_dtype().items():
        if low_shapes:
            shapes_by_dtype.setdefault(out_dtype, set()).update(low_shapes)

    if not shapes_by_dtype:
        logger.debug_once(
            "Skipping ll_bf16 router GEMM warmup: no bf16 GateLinear shapes found."
        )
        return

    non_c1_m_values = tuple(m for m in _LL_BF16_WARMUP_M_RANGE if m != 1)
    warm_c1 = 1 in _LL_BF16_WARMUP_M_RANGE
    is_sm120 = current_platform.is_device_capability_family(120)

    # Flatten (kernel, compile_key) across dtypes and non-c1/c1 variants into a
    # single deterministic list so all local ranks shard every compile key cleanly.
    compile_units: dict[tuple[LLBf16Gemm, LLBf16Gemm.CompileKey], None] = {}
    for out_dtype, shape_set in sorted(
        shapes_by_dtype.items(), key=lambda item: str(item[0])
    ):
        shapes = tuple(sorted(shape_set))
        logger.info_once(
            "Warming up ll_bf16 GEMM kernels (%s) for shapes: %s.",
            out_dtype,
            shapes,
        )
        if non_c1_m_values:
            for compile_key in ll_bf16_gemm_kernel.get_warmup_keys(
                shapes=shapes,
                m_values=non_c1_m_values,
                output_dtype=out_dtype,
            ):
                compile_units[(ll_bf16_gemm_kernel, compile_key)] = None
        if warm_c1:
            # On SM120, wide-N LM-head shapes are gated to 2 <= M <= 16
            # (cuBLAS handles M=1), so skip unused M=1 c1_pdl warmup for them.
            c1_shapes = (
                tuple(
                    (k, n)
                    for k, n in shapes
                    if not (k >= SM12X_LM_HEAD_MIN_K and n >= SM12X_LM_HEAD_MIN_N)
                )
                if is_sm120
                else shapes
            )
            if c1_shapes:
                for compile_key in ll_bf16_gemm_c1_pdl_kernel.get_warmup_keys(
                    shapes=c1_shapes,
                    m_values=(1,),
                    output_dtype=out_dtype,
                ):
                    compile_units[(ll_bf16_gemm_c1_pdl_kernel, compile_key)] = None

    for kernel, compile_key in schedule_warmup_items_for_rank(
        list(compile_units),
        weight_fn=lambda unit: estimate_shape_compile_weight(unit[1]),
    ):
        kernel.compile(compile_key)


def _warmup_skinny_gemm(model: torch.nn.Module) -> None:
    from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
        SkinnyGemmConfig,
        shape_dynamic_skinny_gemm,
    )
    from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm_plans import (
        get_skinny_gemm_plan,
    )

    configs: set[SkinnyGemmConfig] = set()
    for module in model.modules():
        if not getattr(module, "use_skinny_gemm", False):
            continue
        plan = get_skinny_gemm_plan(*module.weight.shape)
        if plan is not None:
            configs.update(plan.values())
    if configs:
        # Compiled by cutedsl_warmup() below.
        shape_dynamic_skinny_gemm.request_warmup_configs(torch.bfloat16, configs)


def _warmup_bf16x3_router_gemm(
    model: torch.nn.Module,
    max_num_tokens: int,
) -> None:
    from vllm.model_executor.layers.fused_moe.router.bf16x3_router_gemm_sm100 import (  # noqa: E501
        warmup_bf16x3_router_gemm,
    )
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

    gate = next(
        (
            module
            for module in model.modules()
            if isinstance(module, GateLinear) and module.allow_bf16x3_router_gemm
        ),
        None,
    )
    if gate is None:
        logger.debug_once(
            "Skipping BF16x3 router GEMM warmup: no eligible GateLinear found."
        )
        return

    min_num_tokens = gate.FP32_MAX_TOKENS + 1 if gate.allow_fp32_router_gemm else 1
    logger.info_once(
        "Warming up BF16x3 router GEMM for K=%d, M=%d.",
        gate.input_size,
        gate.output_size,
    )
    configs = warmup_bf16x3_router_gemm(
        gate.input_size,
        gate.output_size,
        min_num_tokens,
        max_num_tokens,
    )
    logger.info_once("Warmed up BF16x3 router GEMM configs: %s.", configs)


def _warmup_gemm_rs_ar() -> None:
    # Model construction (Kimi-K3, DeepSeek-V4.1) imports this module only
    # when GEMM-RS/AR is enabled and initializes its singleton before
    # kernel_warmup runs. Avoid importing it here so other models do not
    # compile the RS/AR variants.
    module = sys.modules.get("vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar")
    if module is None:
        return
    compiled = module.warmup_gemm_rs_ar()
    if compiled:
        logger.info_once("Warmed up %d GEMM-RS/AR variants.", compiled)


def _autotune_kimi_k3_kda_qkvg(model: torch.nn.Module) -> None:
    module = sys.modules.get("vllm.models.kimi_k3.nvidia.low_latency_gemm")
    if module is not None:
        module.autotune_kda_qkvg(model)


def _aiter_gemm_m_buckets(max_m: int) -> list[int]:
    """One token count per AITER tuned-GEMM bucket up to `max_m`.

    AITER pads M to 1, 2, 4 or 8 below 16, then to multiples of 16 / 32 / 64 /
    128 up to 256 / 1024 / 4096 / beyond, and builds each bucket's kernel on
    first use.
    """
    buckets = [m for m in (1, 2, 4, 8) if m <= max_m]
    for step, upper in ((16, 256), (32, 1024), (64, 4096), (128, max_m)):
        start = (buckets[-1] // step + 1) * step if buckets else step
        buckets.extend(range(start, min(upper, max_m) + 1, step))
    if max_m > 0 and buckets[-1] != max_m:
        buckets.append(max_m)
    return buckets


def _rocm_aiter_topk_warmup(worker: "Worker") -> None:
    """Pre-import and launch AITER per-row top-k modules (including the
    long-row `module_top_k_per_row_sampled` variant on `gfx950`) with minimal
    1-row dummy tensors so first long-context prefill/decode requests never
    stall on lazy `.so` loading or kernel init."""
    if not worker.vllm_config.kernel_config.enable_jit_warmup:
        return
    try:
        import inspect

        from vllm._aiter_ops import rocm_aiter_ops

        if not rocm_aiter_ops.is_indexer_top_k_enabled():
            return
        from aiter.ops import topk as aiter_topk
    except Exception:
        logger.debug("Skipping ROCm AITER top_k_per_row warmup.", exc_info=True)
        return

    prefill_fn = getattr(aiter_topk, "top_k_per_row_prefill", None)
    decode_fn = getattr(aiter_topk, "top_k_per_row_decode", None)
    if not callable(prefill_fn) and not callable(decode_fn):
        return

    device = getattr(worker, "device", None) or torch.device("cuda")
    k = 2048
    prefill_has_stable = (
        callable(prefill_fn) and "stable" in inspect.signature(prefill_fn).parameters
    )
    decode_has_stable = (
        callable(decode_fn) and "stable" in inspect.signature(decode_fn).parameters
    )
    decode_has_values = (
        callable(decode_fn) and "values" in inspect.signature(decode_fn).parameters
    )

    try:
        with torch.inference_mode():
            # Exercise both short (4K -> module_top_k_per_row) and long
            # (64K / 256K -> module_top_k_per_row_sampled, <= 1 MiB for 1 row)
            # row widths across prefill and decode entrypoints.
            for width in (4096, 65536, 262144):
                logits = torch.zeros((1, width), dtype=torch.float32, device=device)
                starts = torch.zeros((1,), dtype=torch.int32, device=device)
                ends = torch.full((1,), width, dtype=torch.int32, device=device)
                indices = torch.empty((1, k), dtype=torch.int32, device=device)
                if callable(prefill_fn):
                    if prefill_has_stable:
                        for stable in (False, True):
                            prefill_fn(
                                logits,
                                starts,
                                ends,
                                indices,
                                None,
                                1,
                                logits.stride(0),
                                logits.stride(1),
                                k=k,
                                stable=stable,
                            )
                    else:
                        prefill_fn(
                            logits,
                            starts,
                            ends,
                            indices,
                            None,
                            1,
                            logits.stride(0),
                            logits.stride(1),
                            k=k,
                        )
                if callable(decode_fn):
                    values_buf = (
                        torch.empty((1, k), dtype=torch.float32, device=device)
                        if decode_has_values
                        else None
                    )
                    for stable in (False, True) if decode_has_stable else (False,):
                        for vals in (
                            (None, values_buf) if decode_has_values else (None,)
                        ):
                            kw: dict[str, object] = {"k": k}
                            if decode_has_stable:
                                kw["stable"] = stable
                            if decode_has_values:
                                kw["values"] = vals
                            decode_fn(
                                logits,
                                1,
                                ends,
                                indices,
                                1,
                                logits.stride(0),
                                logits.stride(1),
                                **kw,
                            )
            torch.accelerator.synchronize()
    except Exception:
        logger.debug("ROCm AITER top_k_per_row warmup failed.", exc_info=True)


def _warmup_dcp_a2a_pack_send(worker: "Worker") -> None:
    """Launch `_dcp_a2a_pack_send` with minimal dummy tensors when DCP A2A is
    enabled (`decode_context_parallel_size > 1`), covering both latent
    (`output_head_dim`) and V-first (`v_head_dim`) shapes and mask modes."""
    if not worker.vllm_config.kernel_config.enable_jit_warmup:
        return
    parallel_config = worker.vllm_config.parallel_config
    dcp_size = int(getattr(parallel_config, "decode_context_parallel_size", 1) or 1)
    if dcp_size <= 1:
        return
    if getattr(parallel_config, "dcp_comm_backend", "ag_rs") not in (
        "a2a",
        "flashinfer_a2a_fused",
    ):
        return

    from vllm.triton_utils import HAS_TRITON

    if not HAS_TRITON:
        return

    try:
        from vllm.v1.attention.ops.dcp import (
            MLADCPManager,
            _dcp_a2a_lse_pack_dim,
            _dcp_a2a_pack_send,
            _next_num_seqs_specialization,
        )
    except Exception:
        return

    shapes: set[tuple[torch.dtype, int, int, int]] = set()
    sfc = (
        getattr(worker.vllm_config.compilation_config, "static_forward_context", None)
        or {}
    )
    for layer in sfc.values():
        mgr = getattr(layer, "dcp_manager", None)
        if isinstance(mgr, MLADCPManager):
            if not mgr.use_a2a:
                continue
            w = int(mgr.group.world_size)
            if w <= 1:
                continue
            total_heads = int(mgr.num_heads) * w
            shapes.add((mgr.output_dtype, total_heads, int(mgr.output_head_dim), w))
            if (
                mgr.v_up_proj_combine is not None
                and mgr.v_head_dim is not None
                and int(mgr.v_head_dim) != int(mgr.output_head_dim)
            ):
                shapes.add((mgr.output_dtype, total_heads, int(mgr.v_head_dim), w))
            continue
        impl = getattr(layer, "impl", None)
        layer_dcp_ws = int(getattr(impl, "dcp_world_size", 0) or 0)
        num_heads = getattr(layer, "num_heads", None)
        head_size = getattr(layer, "head_size", None)
        if (
            layer_dcp_ws > 1
            and getattr(parallel_config, "dcp_comm_backend", "ag_rs") == "a2a"
            and isinstance(num_heads, int)
            and isinstance(head_size, int)
            and num_heads > 0
            and head_size > 0
        ):
            out_dtype = getattr(worker.model_config, "dtype", torch.bfloat16)
            shapes.add((out_dtype, num_heads * layer_dcp_ws, head_size, layer_dcp_ws))

    if not shapes:
        return

    device = getattr(worker, "device", None) or torch.device("cuda")
    max_num_seqs = max(int(worker.vllm_config.scheduler_config.max_num_seqs or 1), 1)
    seq_buckets: list[int] = []
    cur = 1
    while cur <= max_num_seqs:
        seq_buckets.append(cur)
        cur = _next_num_seqs_specialization(cur)

    try:
        with torch.inference_mode():
            for out_dtype, total_heads, head_dim, world_size in sorted(
                shapes, key=lambda item: (str(item[0]), item[1], item[2], item[3])
            ):
                h_per_rank = total_heads // world_size
                lse_pack_dim = _dcp_a2a_lse_pack_dim(out_dtype)
                for num_tokens in (1, 2):
                    cp_out = torch.zeros(
                        (num_tokens, total_heads, head_dim),
                        dtype=out_dtype,
                        device=device,
                    )
                    send_buf = torch.empty(
                        (world_size, num_tokens, h_per_rank, head_dim + lse_pack_dim),
                        dtype=out_dtype,
                        device=device,
                    )
                    for lse_dtype in tuple(dict.fromkeys((torch.float32, out_dtype))):
                        cp_lse = torch.zeros(
                            (num_tokens, total_heads),
                            dtype=lse_dtype,
                            device=device,
                        )
                        _dcp_a2a_pack_send(
                            cp_out,
                            cp_lse,
                            send_buf,
                            None,
                            None,
                            has_mask=False,
                            world_size=world_size,
                            h_per_rank=h_per_rank,
                            head_dim=head_dim,
                            lse_pack_dim=lse_pack_dim,
                        )
                        for num_seqs in seq_buckets:
                            seq_lens = torch.ones(
                                (num_seqs,), dtype=torch.int32, device=device
                            )
                            qsl = torch.zeros(
                                (num_seqs + 1,), dtype=torch.int32, device=device
                            )
                            _dcp_a2a_pack_send(
                                cp_out,
                                cp_lse,
                                send_buf,
                                seq_lens,
                                qsl,
                                has_mask=True,
                                world_size=world_size,
                                h_per_rank=h_per_rank,
                                head_dim=head_dim,
                                lse_pack_dim=lse_pack_dim,
                            )
            torch.accelerator.synchronize()
    except Exception:
        logger.debug("DCP A2A pack-send dummy warmup failed.", exc_info=True)


def _rocm_aiter_gemm_warmup(worker: "Worker") -> None:
    if not worker.vllm_config.kernel_config.enable_rocm_aiter_gemm_warmup:
        return
    max_m = worker.scheduler_config.max_num_batched_tokens
    # Other AITER tables key exact M at multiples of 8 up to 512; max_m - 1
    # covers Triton's divisibility specialization.
    sizes = sorted(
        {
            m
            for m in (
                *_aiter_gemm_m_buckets(max_m),
                *range(8, min(512, max_m) + 1, 8),
                max_m - 1,
            )
            if m > 0
        }
    )
    start = time.perf_counter()
    for num_tokens in sizes:
        worker.model_runner._dummy_run(num_tokens, skip_eplb=True)
    logger.info(
        "Warmed up AITER GEMMs at %d token counts in %.1fs.",
        len(sizes),
        time.perf_counter() - start,
    )


def kernel_warmup(worker: "Worker", *, process_local_only: bool = False):
    from vllm.model_executor.warmup.step5_dsa_warmup import step5_dsa_warmup

    enable_jit_warmup = worker.vllm_config.kernel_config.enable_jit_warmup
    if enable_jit_warmup:
        logger.info("JIT kernel warmup starting.")
        jit_warmup_start = time.perf_counter()
        try:
            worker.model_runner.jit_warmup_registry.warmup()
        except Exception:
            logger.exception(
                "JIT kernel warmup failed after %.2fs.",
                time.perf_counter() - jit_warmup_start,
            )
            raise
        logger.info(
            "JIT kernel warmup finished in %.2fs.",
            time.perf_counter() - jit_warmup_start,
        )

    qwen_triton_warmup(worker.model_runner, worker.vllm_config.model_config)
    qwen_vl_triton_warmup(worker.model_runner)
    replayssm_lifecycle_warmup(worker.model_runner)
    if enable_jit_warmup and worker.vllm_config.cache_config.enable_prefix_caching:
        # Copy-on-write first copies blocks mid-serving.
        blocks = torch.zeros(2, 1, dtype=torch.int64, device=worker.device)
        copy_kv_cache_blocks_inplace([blocks], 2, [KVCacheBlockCopy(0, 1)])

    compilation_config = worker.vllm_config.compilation_config
    cudagraph_capture_sizes = list(compilation_config.cudagraph_capture_sizes or [])

    # Run next so input-prep kernels JIT against pristine runner state.
    if enable_jit_warmup:
        kimi_k3_triton_warmup(worker)
        watermark_sample_warmup(worker)
        qwen4_exp_qsa_triton_warmup(worker)

    if enable_jit_warmup and current_platform.is_device_capability_family(100):
        _warmup_bf16x3_router_gemm(
            worker.get_model(),
            worker.scheduler_config.max_num_batched_tokens,
        )

    if current_platform.has_device_capability(90):
        _warmup_ll_bf16_router_gemm(worker.get_model())

    _warmup_gemm_rs_ar()

    if worker.vllm_config.kernel_config.enable_cutedsl_warmup:
        # TODO(roberto): Remove after registered CuTeDSL warmups are migrated
        # to the shared JIT warmup infrastructure.
        # https://github.com/vllm-project/vllm/pull/47451
        _warmup_skinny_gemm(worker.get_model())
        cutedsl_warmup()

    if process_local_only:
        return

    _warmup_dcp_a2a_pack_send(worker)

    if current_platform.is_rocm():
        from vllm.model_executor.warmup.rocm_segmented_attn_autotune_warmup import (
            rocm_segmented_attn_autotune_warmup,
        )

        _rocm_aiter_topk_warmup(worker)
        rocm_segmented_attn_autotune_warmup(worker)
        _rocm_aiter_gemm_warmup(worker)
        if worker.vllm_config.model_config.hf_text_config.model_type == (
            "muse_spark_text"
        ):
            from vllm.models.muse_spark.amd import ulysses_sp

            ulysses_sp.warmup(worker)
        if "vllm.models.deepseek_v41.amd.akr_hooks" in sys.modules:
            from vllm.models.deepseek_v41.amd import akr_warmup

            akr_warmup.prefill_warmup(worker)

    flashinfer_sparse_mla_decode_autotune_warmup(worker)
    deepseek_v4_sparse_mla_attention_warmup(worker)
    step5_dsa_warmup(worker)

    # Deep GEMM warmup
    do_deep_gemm_warmup = (
        is_deep_gemm_supported() and envs.VLLM_DEEP_GEMM_WARMUP != "skip"
    )
    if do_deep_gemm_warmup:
        max_tokens = worker.scheduler_config.max_num_batched_tokens
        # The drafter is outside the target's module tree and its o_proj can
        # land on a different einsum kernel than the target's.
        for model in (worker.get_model(), worker.get_draft_model()):
            if model is not None:
                deep_gemm_warmup(model, max_tokens)

    b12x_warmup(worker, cudagraph_capture_sizes)
    humming_warmup(worker)

    # The MSA kernels, and the CuTe DSL their modules import, are CUDA-only.
    # Only MiniMax-M3 has MSA layers, and its package is loaded iff it is served.
    if current_platform.is_cuda() and "vllm.models.minimax_m3" in sys.modules:
        from vllm.model_executor.warmup.minimax_m3_msa_warmup import (
            minimax_m3_msa_warmup,
        )

        minimax_m3_msa_warmup(worker)

    # Where the PCIe DMA ring beats NCCL; the PCIe IPC envelopes below time
    # against whichever of the two runs.
    if current_platform.is_cuda():
        from vllm.distributed.device_communicators.pcie_dma_ring import (
            warmup_pcie_dma_ring,
        )

        warmup_pcie_dma_ring(worker)

    # Allocate the exact decode-sized workspaces, autotune cache misses, and
    # resolve every CUDA Graph bucket before capture begins.
    # Lazy import: flashinfer_pcie_ipc_all_reduce imports flashinfer.comm,
    # which initializes CUDA at import time and must not run at module scope.
    if current_platform.is_cuda():
        if (
            envs.VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC
            or envs.VLLM_DP_AG_RS_USE_FLASHINFER_PCIE_IPC
        ):
            from vllm.distributed.device_communicators import (
                flashinfer_pcie_ipc_all_reduce,
            )

            flashinfer_pcie_ipc_all_reduce.warmup_flashinfer_pcie_ipc(worker)

        from vllm.distributed.device_communicators.pcie_ipc_vocab_all_to_all import (
            warmup_pcie_ipc_vocab_all_to_all,
        )
        from vllm.distributed.parallel_state import get_tp_group
        from vllm.models.kimi_k3.nvidia.ops.sm120_pcie_ipc_ar_attn_res import (
            warmup_sm120_pcie_ipc_attn_res,
        )

        tp_group = get_tp_group()
        warmup_pcie_ipc_vocab_all_to_all(tp_group)
        warmup_sm120_pcie_ipc_attn_res(tp_group)

        # Calibrate the MLA DCP All-to-All combine strategy once per unique model
        # geometry (disk-cached, rank-0 broadcast) after PCIe IPC setup and before
        # CUDA Graph capture, independent of FlashInfer GEMM autotune.
        from vllm.v1.attention.ops.dcp_comm_calibration import (
            warmup_dcp_combine_policy,
        )

        warmup_dcp_combine_policy(worker)

    # Time the all-reduce backends once their workspaces exist, before capture.
    if current_platform.is_cuda_alike():
        from vllm.distributed.device_communicators.collectives.calibration import (
            calibrate_all_reduce,
        )

        calibrate_all_reduce(worker)

    enable_flashinfer_autotune = (
        worker.vllm_config.kernel_config.enable_flashinfer_autotune
    )
    # FlashInfer autotune for Hopper (SM 9.0) and Blackwell (SM 10.0) GPUs
    if enable_flashinfer_autotune is False:
        logger.info_once("Skipping FlashInfer autotune because it is disabled.")
    elif has_flashinfer() and current_platform.has_device_capability(90):
        with _outside_kv_cache_transient_window(worker):
            flashinfer_autotune(worker.model_runner)

    _warmup_flashinfer_attention(worker)


def _flashinfer_deferred_moe_token_counts(
    runner: "GPUModelRunner",
) -> tuple[int, ...]:
    """Return bounded token counts that exercise deferred MoE finalization."""
    from vllm.model_executor.layers.fused_moe import MoERunner

    max_tokens = runner.scheduler_config.max_num_batched_tokens
    token_counts: list[int] = []
    for module in runner.get_model().modules():
        if not isinstance(module, MoERunner):
            continue

        moe_config = module.moe_config
        max_deferred_tokens = moe_config.defer_moe_finalize_max_num_tokens
        if moe_config.use_deferred_moe_finalize and max_deferred_tokens > 0:
            token_counts.append(min(max_tokens, max_deferred_tokens))

    return tuple(dict.fromkeys(token_counts))


def _flashinfer_autotune_token_counts(runner: "GPUModelRunner") -> tuple[int, ...]:
    max_tokens = runner.scheduler_config.max_num_batched_tokens
    # Tune the widest bucket set first so bounded passes reuse its configs.
    token_counts = [max_tokens]
    token_counts.extend(_flashinfer_deferred_moe_token_counts(runner))
    return tuple(dict.fromkeys(token_counts))


def _flashinfer_mm_encoder_autotune_num_items(
    num_items: int, mm_config: "MultiModalConfig", tp_size: int
) -> int:
    # Identical dummy items must split evenly for matching rank caches.
    if mm_config.mm_encoder_tp_mode == "data":
        return num_items // tp_size * tp_size
    return num_items


def _run_flashinfer_autotune_mm_encoder(runner: "GPUModelRunner") -> None:
    mm_config = get_flashinfer_mm_encoder_autotune_config(runner.vllm_config)
    if mm_config is None:
        return

    from vllm.distributed.parallel_state import get_pp_group
    from vllm.multimodal.encoder_budget import MultiModalBudget

    if not get_pp_group().is_first_rank:
        return
    budget = MultiModalBudget(
        runner.vllm_config, runner.mm_registry, enable_cache=False
    )

    if budget.get_encoder_budget() <= 0 or not budget.mm_max_toks_per_item:
        return

    encoder_runner = runner.model_state.encoder_runner
    tp_size = runner.vllm_config.parallel_config.tensor_parallel_size

    for modality in budget.mm_max_toks_per_item:
        num_profile_items = budget.mm_max_items_per_batch[modality]
        num_items = _flashinfer_mm_encoder_autotune_num_items(
            num_profile_items,
            mm_config,
            tp_size,
        )
        if num_items == 0:
            logger.warning_once(
                "Skipping FlashInfer autotuning for the %s encoder: the "
                "profiling budget of %d items is smaller than TP size %d "
                "and cannot give every rank nonempty work in data mode.",
                modality,
                num_profile_items,
                tp_size,
            )
            continue
        dummy_inputs = budget.get_dummy_encoder_profile_inputs(
            modality, max_items_per_batch=num_items
        )
        logger.info(
            "Running FlashInfer autotune for the %s encoder with %d items.",
            modality,
            len(dummy_inputs),
        )
        # Keep FlashInfer's per-op buckets: raw vision token counts can
        # exceed the budget for projected multimodal embeddings.
        outputs = encoder_runner.execute_mm_encoder(dummy_inputs)
        del outputs


def _run_flashinfer_autotune_dummy_runs(
    runner: "GPUModelRunner", *, skip_attn: bool = False
) -> None:
    import vllm.utils.flashinfer as fi_utils
    from vllm.models.deepseek_v41.attention import autotune_indexer_wq_b

    dummy_run_kwargs = {"skip_attn": True} if skip_attn else {}
    for num_tokens in _flashinfer_autotune_token_counts(runner):
        # The drafter may use more tokens than this pass in the same dummy run.
        # Include its max M when building the autotune buckets.
        max_tuning_tokens = num_tokens
        speculator = runner.speculator
        if speculator is not None:
            num_query_per_req = speculator.num_query_per_req
            num_draft_reqs = min(
                num_tokens,
                runner.max_num_reqs,
                runner.max_num_tokens // num_query_per_req,
            )
            max_tuning_tokens = max(
                max_tuning_tokens, num_draft_reqs * num_query_per_req
            )

        tuning_buckets = fi_utils.flashinfer_get_hybrid_num_tokens_buckets(
            max_tuning_tokens
        )
        logger.info(
            "Running FlashInfer autotune with %d tokens and token buckets %s.",
            num_tokens,
            tuning_buckets,
        )
        # Round M up to match serving-time bucket selection for non-bucket M.
        # See https://github.com/flashinfer-ai/flashinfer/issues/5450
        with fi_utils.autotune(tuning_buckets=tuning_buckets, round_up=True):
            runner._dummy_run(
                num_tokens=num_tokens,
                skip_eplb=True,
                is_profile=True,
                randomize_inputs=True,
                **dummy_run_kwargs,
            )
            autotune_indexer_wq_b(runner.get_model(), max_tuning_tokens)


def _autotune_cache_fingerprint(path: Path) -> tuple[str, int] | None:
    """Identify a saved autotune file by its FlashInfer metadata and size."""
    try:
        configs = json.loads(path.read_text())
        metadata = configs.pop("_metadata", None)
    except (OSError, ValueError, AttributeError):
        return None
    return json.dumps(metadata, sort_keys=True), len(configs)


def _all_ranks_have_matching_cache(path: Path, group) -> bool:
    """True iff every rank in `group` has its own, mutually consistent file."""
    fingerprint = _autotune_cache_fingerprint(path)
    if group.world_size == 1:
        return fingerprint is not None
    gathered: list[tuple[str, int] | None] = [None] * group.world_size
    torch.distributed.all_gather_object(gathered, fingerprint, group=group.cpu_group)
    return fingerprint is not None and all(f == fingerprint for f in gathered)


def _load_shared_autotune_cache(cache_path: Path, tuner, tune_group) -> bool:
    """Load the per-rank autotune cache into the tuner, group-wide.

    Returns True only when every rank of the tune group had a matching file
    and loaded it: the dummy-run sweep contains collectives, so skipping it
    is safe only if the decision is unanimous.
    """
    if not _all_ranks_have_matching_cache(cache_path, tune_group):
        return False
    loaded = tuner.load_configs(str(cache_path))
    if tune_group.world_size > 1:
        loaded_by_rank: list[bool | None] = [None] * tune_group.world_size
        torch.distributed.all_gather_object(
            loaded_by_rank, loaded, group=tune_group.cpu_group
        )
        loaded = all(loaded_by_rank)
    if not loaded:
        tuner.clear_cache()
    return loaded


def flashinfer_autotune(runner: "GPUModelRunner", *, skip_attn: bool = False) -> None:
    """Autotune FlashInfer operations.
    FlashInfer have many implementations for the same operation,
    autotuning runs benchmarks for each implementation and stores
    the results. The results are cached transparently and
    future calls to FlashInfer will use the best implementation.
    Without autotuning, FlashInfer will rely on heuristics, which may
    be significantly slower.

    Args:
        runner: The model runner to tune.
        skip_attn: Additionally skip attention in the tuning dummy runs.

    With PP > 1, stages run different layers and may profile different ops,
    so each stage's TP group tunes separately with its own cache file;
    otherwise the world group tunes together. Per-tactic timings are
    averaged over the tuning group so all its ranks select the same tactic.

    Legacy results are persisted per rank: FlashInfer keys MoE entries by tp/ep rank
    (`MoERunner.get_cache_key_extras`), so one rank's file only hits on that
    rank. A rank with a cache hit skips the per-tactic reduce the others block
    in, so ranks keep loaded configs only if every rank in the tuning group
    has a matching file and successfully loads it.

    """
    from flashinfer.autotuner import AutoTuner, set_autotune_process_group

    import vllm.utils.flashinfer as fi_utils
    from vllm.distributed.parallel_state import (
        get_pp_group,
        get_tp_group,
        get_world_group,
    )

    world = get_world_group()
    pp_size = get_pp_group().world_size
    tune_group = get_tp_group() if pp_size > 1 else world
    is_leader = tune_group.rank_in_group == 0
    tuner = AutoTuner.get()

    autotune_kwargs: dict = {}
    skip_ops = flashinfer_autotune_skip_ops(runner)
    if skip_ops:
        logger.info_once(
            "Skipping FlashInfer autotuning for ops %s",
            tuple(sorted(skip_ops)),
        )
        autotune_kwargs["skip_ops"] = skip_ops

    use_autotune_v2 = use_flashinfer_autotune_v2(runner)
    cache_hit = False
    if use_autotune_v2:
        from flashinfer import autotune_v2, autotune_v2_reload

        cache_root = resolve_flashinfer_autotune_v2_root()
        if is_leader:
            logger.info_once(
                "Using FlashInfer managed autotune cache (root=%s). Pass "
                "--disable-flashinfer-autotune to skip autotuning.",
                cache_root if cache_root is not None else "flashinfer default",
            )
        autotune_context = autotune_v2(
            mode="tune", cache_root=cache_root, **autotune_kwargs
        )
    else:
        cache_path = resolve_rank_flashinfer_autotune_file(runner)
        if is_leader:
            logger.info_once(
                "Using FlashInfer autotune cache file: %s. Pass "
                "--disable-flashinfer-autotune to skip autotuning.",
                cache_path,
            )

        cache_hit = _load_shared_autotune_cache(cache_path, tuner, tune_group)
        autotune_context = fi_utils.autotune(tune_mode=True, **autotune_kwargs)

    group = tune_group.cpu_group if tune_group.world_size > 1 else None
    set_autotune_process_group(group)
    try:
        with torch.inference_mode(), autotune_context:
            hisparse_enabled = (
                runner.vllm_config.attention_config.hisparse_config is not None
            )
            skip_attn = skip_attn or hisparse_enabled
            if hisparse_enabled:
                # HiSparse hot-buffer attention is bounded by decode batch
                # size, not the prefill-sized batch used for the full model.
                autotune_hisparse_flashinfer_attention(runner)
            if not cache_hit:
                _run_flashinfer_autotune_dummy_runs(runner, skip_attn=skip_attn)
                _run_flashinfer_autotune_mm_encoder(runner)
            replayssm_autotune_warmup(runner)
            _autotune_kimi_k3_kda_qkvg(runner.get_model())
    finally:
        set_autotune_process_group(None)

    if world.world_size > 1:
        world.barrier()
    if use_autotune_v2:
        if world.world_size > 1:
            # All ranks serve the shared store's final state after publishing.
            autotune_v2_reload()
            world.barrier()
    elif tuner._dirty:
        tuner.save_configs(str(cache_path))
