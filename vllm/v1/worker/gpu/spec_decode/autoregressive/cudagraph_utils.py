# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import Any

import torch
import torch.nn as nn

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.spec_decode.dynamic.utils import (
    build_dynamic_sd_schedule_lookup,
    get_dynamic_sd_candidate_depths,
)
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_regimes import resolve_model_from_capture_args
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
    prepare_inputs_to_capture,
)
from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.utils import AttentionGroup


@dataclass(frozen=True)
class SpeculatorBatchDescriptor(BatchExecutionDescriptor):
    num_speculative_tokens: int = 0


class SpeculatorCudaGraphManager(CudaGraphManager):
    """CudaGraphManager for draft prefill and decode.

    Builds fresh dummy inputs and attention metadata for every warmup and
    capture pass so that the contents of the shared persistent buffers
    (e.g. query_start_loc, seq_lens, FA3 scheduler metadata) always match
    the batch descriptor being captured. Reusing metadata built during an
    earlier capture would execute kernels with stale buffer contents.
    """

    def _warmup_regime_key(self, desc: BatchExecutionDescriptor) -> tuple[Any, ...]:
        base_key = super()._warmup_regime_key(desc)
        if isinstance(desc, SpeculatorBatchDescriptor):
            return (*base_key, desc.num_speculative_tokens)
        return base_key

    def specialize_spec_tokens(
        self, desc: BatchExecutionDescriptor, num_speculative_tokens: int
    ) -> BatchExecutionDescriptor:
        if desc.cg_mode != CUDAGraphMode.FULL or desc in self.graphs:
            return desc
        desc = SpeculatorBatchDescriptor(
            **vars(desc), num_speculative_tokens=num_speculative_tokens
        )
        return (
            desc if desc in self.graphs else replace(desc, cg_mode=CUDAGraphMode.NONE)
        )

    def capture(
        self,
        forward_fn: Callable,
        model_state: ModelState,
        input_buffers: InputBuffers,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        progress_bar_desc: str = "Capturing CUDA graphs",
        specialize_spec_tokens: bool = False,
        slot_mappings_buffer: torch.Tensor | None = None,
        model: nn.Module | None = None,
        breakpoints: Iterable[int] | None = None,
    ) -> None:
        if specialize_spec_tokens:
            speculative_config = self.vllm_config.speculative_config
            assert speculative_config is not None
            if (
                speculative_config.num_speculative_tokens_per_batch_size is not None
                and not speculative_config.dynamic_speculative_tokens
            ):
                dense_schedule = build_dynamic_sd_schedule_lookup(
                    speculative_config.num_speculative_tokens_per_batch_size,
                    vllm_max_batch_size=self.max_num_reqs,
                    vllm_num_speculative_tokens=self.vllm_config.num_speculative_tokens,
                )
                # K follows the unpadded scheduled request count, so one graph
                # size can need several widths.
                reachable = {
                    (desc, k)
                    for table in self._decode_descs.values()
                    for desc, k in zip(table, dense_schedule)
                    if k > 1
                }
                widths = sorted(set(dense_schedule), reverse=True)
                self._capture_descs = {
                    mode: [
                        SpeculatorBatchDescriptor(
                            **vars(desc), num_speculative_tokens=k
                        )
                        for desc in descs
                        for k in widths
                        if (desc, k) in reachable
                    ]
                    for mode, descs in self._capture_descs.items()
                }
            else:
                candidate_depths = get_dynamic_sd_candidate_depths(
                    speculative_config,
                    max_batch_size=self.max_num_reqs,
                    max_k=self.vllm_config.num_speculative_tokens,
                )
                multi_step_depths = sorted(
                    (d for d in candidate_depths if d > 1), reverse=True
                )
                self._capture_descs = {
                    mode: [
                        SpeculatorBatchDescriptor(
                            **vars(desc), num_speculative_tokens=k
                        )
                        for desc in descs
                        for k in multi_step_depths
                    ]
                    for mode, descs in self._capture_descs.items()
                }

        def create_forward_fn(
            desc: BatchExecutionDescriptor,
        ) -> Callable[[CUDAGraphMode], None]:
            num_tokens = desc.num_tokens
            num_reqs = desc.dummy_num_reqs(self.max_num_reqs)
            num_tokens_across_dp = (
                torch.full((self.dp_size,), num_tokens, dtype=torch.int32, device="cpu")
                if self.dp_size > 1
                else None
            )
            attn_metadata, slot_mappings = prepare_inputs_to_capture(
                num_reqs,
                num_tokens,
                model_state,
                input_buffers,
                block_tables,
                attn_groups,
                kv_cache_config,
                full_cudagraph=desc.cg_mode == CUDAGraphMode.FULL,
                max_query_len=desc.max_query_len or desc.uniform_token_count,
                slot_mappings_buffer=slot_mappings_buffer,
            )
            self._set_capture_attn_metadatas([(num_tokens, attn_metadata)])

            forward_kwargs = {}
            # Only draft decode takes num_speculative_steps. Draft prefill can also
            # have query length 1 when verification is disabled.
            if (
                self.decode_query_len == 1
                and self.vllm_config.num_spec_tokens_for_verification > 0
            ):
                forward_kwargs["num_speculative_steps"] = (
                    desc.num_speculative_tokens
                    if isinstance(desc, SpeculatorBatchDescriptor)
                    else self.vllm_config.num_speculative_tokens
                )
            return lambda cg_mode: forward_fn(
                num_reqs,
                num_tokens,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cg_mode,
                **forward_kwargs,
            )

        resolved_model = (
            model
            if model is not None
            else resolve_model_from_capture_args(model_state, forward_fn)
        )
        self.configure_warmup_breakpoints(model=resolved_model, breakpoints=breakpoints)
        super().capture(create_forward_fn, progress_bar_desc)
