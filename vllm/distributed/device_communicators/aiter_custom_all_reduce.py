# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM-owned wrapper over AITER's `CustomAllreduce`.

vLLM's `CudaCommunicator` stores one of these as `aiter_ar_comm` (when
`VLLM_ROCM_USE_AITER_CUSTOM_AR` is set) so the plain allreduce and
the fused allreduce+RMSNorm path share a single AITER instance with its IPC buffers.

"""

from collections.abc import Callable

import torch
from torch.distributed import ProcessGroup


class AiterCustomAllreduce:
    # Default IPC buffer size for AITER's CustomAllreduce.
    MAX_SIZE: int = 8192 * 1024 * 8 * 2
    # AITER's built-in gfx950 TP8 Lamport two-shot cap is 1 MiB, though it
    # allocates a 2 MiB inbox. On 8x MI350X xGMI, Lamport two-shot still beats
    # cross_device_reduce_2stage up to 1.5 MiB and loses above it.
    _GFX950_TP8_LAMPORT_MIN_BYTES: int = 1 << 20
    _GFX950_TP8_LAMPORT_MAX_BYTES: int = 3 << 19
    _LAMPORT_TWO_SHOT_KERNEL: int = 2

    @classmethod
    def effective_max_size(cls) -> int:
        """Max input byte size eligible for AITER custom allreduce."""
        return cls.MAX_SIZE // 2

    def __init__(
        self,
        group: ProcessGroup,
        device: int | str | torch.device,
        max_size: int | None = None,
        *,
        register_graph_buffers: bool = True,
    ):
        from aiter.dist.device_communicators.custom_all_reduce import (
            CustomAllreduce as _AiterCustomAllreduce,
        )
        from aiter.ops import custom_all_reduce as _aiter_ar_ops
        from vllm.platforms.rocm import on_gfx950

        if max_size is None:
            max_size = self.MAX_SIZE

        kwargs = {}
        if not register_graph_buffers:
            kwargs["enable_register_for_capturing"] = False
        self._impl = _AiterCustomAllreduce(group, device, max_size=max_size, **kwargs)
        self._register_graph_buffers = register_graph_buffers
        self._is_gfx950: bool = on_gfx950()
        self._lamport_ar_fn: (
            Callable[[int, torch.Tensor, torch.Tensor, int], None] | None
        ) = getattr(_aiter_ar_ops, "lamportAllReduce", None)

    @property
    def aiter_ca(self):
        return self._impl

    @property
    def disabled(self) -> bool:
        return self._impl.disabled

    @property
    def lamport_enabled(self) -> bool:
        return not self.disabled and bool(getattr(self._impl, "lamport_enabled", False))

    @property
    def prefers_unfused_lamport_ar_rms(self) -> bool:
        """Whether unfused Lamport AR + RMSNorm beats AITER's 1-stage fused op.

        On gfx950 TP8 with Lamport active, AITER's barrier-based 1-stage
        `fused_allreduce_rmsnorm` is consistently slower than Lamport AR
        followed by a separate RMSNorm across the entire decode range.
        """
        return (
            self.lamport_enabled
            and self._is_gfx950
            and self._impl.world_size == 8
        )

    @property
    def registers_graph_buffers(self) -> bool:
        """Whether graph capture registers its inputs once expandable segments
        are off, which AITER decides when capture begins from v0.1.26."""
        from vllm.platforms.rocm import on_gfx1250

        return (
            self._register_graph_buffers
            and not self.disabled
            and not on_gfx1250()
            and getattr(type(self._impl), "defers_capture_registration", False)
        )

    def should_custom_ar(self, inp: torch.Tensor) -> bool:
        # AITER's own check accepts any dtype, but its kernel then raises.
        if inp.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            return False
        return self._impl.should_custom_ar(inp)

    def _should_extend_lamport_2shot(self, inp: torch.Tensor) -> bool:
        """Rank-uniform gate for routing (1 MiB, 1.5 MiB] to Lamport two-shot."""
        if (
            self._lamport_ar_fn is None
            or not self.lamport_enabled
            or not self._is_gfx950
            or self._impl.world_size != 8
            or inp.dtype not in (torch.bfloat16, torch.float16)
            or not inp.is_contiguous()
        ):
            return False
        nbytes = inp.numel() * inp.element_size()
        return (
            self._GFX950_TP8_LAMPORT_MIN_BYTES
            < nbytes
            <= self._GFX950_TP8_LAMPORT_MAX_BYTES
            and nbytes % 128 == 0
            and self.should_custom_ar(inp)
        )

    def custom_all_reduce(self, inp: torch.Tensor) -> torch.Tensor | None:
        if self._should_extend_lamport_2shot(inp):
            if (
                getattr(self._impl, "_IS_CAPTURING", False)
                and not torch.cuda.is_current_stream_capturing()
            ):
                return torch.zeros_like(inp)
            aligned = inp if inp.data_ptr() % 16 == 0 else inp.clone()
            out = torch.empty_like(aligned)
            assert self._lamport_ar_fn is not None
            self._lamport_ar_fn(
                self._impl._ptr, aligned, out, self._LAMPORT_TWO_SHOT_KERNEL
            )
            return out
        return self._impl.custom_all_reduce(inp)

    def should_custom_ag(self, inp: torch.Tensor) -> bool:
        return self._impl.should_custom_ag(inp)

    def should_custom_rs(self, inp: torch.Tensor, dim: int) -> bool:
        return self._impl.should_custom_rs(inp, dim)

    def custom_all_gather(self, inp: torch.Tensor, dim: int = 0) -> torch.Tensor | None:
        return self._impl.custom_all_gather(inp, dim=dim)

    def all_gather_unreg(self, inp: torch.Tensor, dim: int = 0) -> torch.Tensor:
        return self._impl.all_gather_unreg(inp, dim=dim)

    def custom_reduce_scatter(
        self, inp: torch.Tensor, out: torch.Tensor, dim: int = 0
    ) -> torch.Tensor | None:
        return self._impl.custom_reduce_scatter(inp, out, dim=dim)

    def use_1stage_fused_ar_rms(self, inp: torch.Tensor) -> bool:
        """Whether AITER's fused allreduce+RMSNorm runs as its one-stage kernel.

        Mirrors the launcher contract of aiter's `fused_allreduce_rmsnorm`
        (csrc/include/custom_all_reduce.cuh): rows of 16-byte packs, at most
        1024 packs per row, at most 80 tokens, and the byte cap of the
        one-stage custom allreduce for this TP size and topology. Outside it
        the fused op runs the two-stage variant (cross-device reduce-scatter
        + local norm), which is slower than an explicit `all_reduce` + norm,
        so callers that can fall back should require this. Capture-static:
        depends only on shape, dtype, TP size and topology.
        """
        hidden_dim = inp.shape[-1]
        # Token cap first: prefill-sized inputs leave here with one comparison.
        if inp.numel() // hidden_dim > 80:
            return False
        if inp.dtype not in (torch.bfloat16, torch.float16):
            return False
        pack_size = 16 // inp.element_size()
        if hidden_dim % pack_size != 0 or hidden_dim // pack_size > 1024:
            return False
        ca = self._impl
        world_size = ca.world_size
        if world_size == 2:
            return True
        if not ca.fully_connected:
            return False
        total_bytes = inp.numel() * inp.element_size()
        if world_size <= 4:
            return total_bytes < 256 * 1024
        if world_size <= 8:
            return total_bytes < 128 * 1024
        return False

    def capture(self):
        return self._impl.capture()

    def close(self) -> None:
        self._impl.close()

    @property
    def supports_dynamic_hidden_dim(self) -> bool:
        """Aiter's fused_allreduce_rmsnorm kernel dispatches on hidden_dim.
        Before aiter v0.1.12 the launcher was template-specialized on HIDDEN_DIM
        and silently no-op'd for sizes outside {512, 1024, 2048, 4096}. From v0.1.12
        hidden_dim is a runtime argument. Older builds are detected via
        AiterCustomAllreduce.supports_dynamic_hidden_dim; This function is used to
        skip fusion for unsupported sizes on them.
        Ref (old kernel): https://github.com/ROCm/aiter/blob/6a0e7b26ccf33164785531212cc2ec2cde0b9243/csrc/include/custom_all_reduce.cuh#L2590
        """
        return hasattr(self._impl, "_pool")

    @staticmethod
    def build_supports_per_group_quant() -> bool:
        """True if the running AITER build exposes the per-group AR+RMS+quant
        kernel (added in ROCm/aiter PR #2823).

        The pattern registration in `RocmAiterAllReduceFusionPass` keys off
        this so vLLM degrades to the AR+RMS-only fusion when run against an
        older aiter that lacks the per-group launcher.
        """
        from aiter.dist.device_communicators.custom_all_reduce import (
            CustomAllreduce as _AiterCustomAllreduce,
        )

        return hasattr(_AiterCustomAllreduce, "fused_ar_rms_per_group_quant")

    # TODO(frida-andersson): drop once vLLM pins AITER >= 0.1.14 (ROCm/aiter#2823).
    @property
    def supports_per_group_quant(self) -> bool:
        return self.build_supports_per_group_quant()
