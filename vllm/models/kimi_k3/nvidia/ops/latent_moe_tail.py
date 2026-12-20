# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from functools import partial
from typing import ClassVar

import torch
import torch.distributed as dist

from vllm.distributed import get_tp_group
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.warmup.cutedsl_warmup import (
    CuTeDSLCompileUnit,
    register_cutedsl_warmup_provider,
)

_MAX_NUM_TOKENS = 128
_SKINNY_MAX_NUM_TOKENS = 5
_MMA_TILER_MN = (64, 32)
_GEMM_CLUSTER_MN = (1, 8)
_WIDE_MID_MMA_TILER_MN = (64, 64)
_WIDE_MID_CLUSTER_MN = (2, 2)
_B_PRIME_STAGES = 2
_COLLECTIVE_TOKEN_CTAS = 32
_LAMPORT_COPY_CTAS = 32
_WIDE_LAMPORT_COPY_CTAS = 128
_LAMPORT_COPY_THREADS = 128
_WIDE_LAMPORT_COPY_THREADS = 256
_SUPPORTED_TP_SIZES = (8, 16)


def _parse_explicit_tiler_schedule(
    spec: str,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Parse '<BM>x<BN>@<CM>x<CN>' (e.g. '128x64@2x2')."""
    if "@" not in spec:
        raise ValueError(
            f"Unsupported K3 tail schedule {spec!r}; expected '', 'auto', "
            "'legacy', 'flat-legacy', or '<BM>x<BN>@<CM>x<CN>'."
        )
    tile_part, cluster_part = spec.split("@", 1)
    tile_bits = tile_part.split("x")
    cluster_bits = cluster_part.split("x")
    if len(tile_bits) != 2 or len(cluster_bits) != 2:
        raise ValueError(f"Malformed K3 tail schedule {spec!r}.")
    try:
        bm, bn = int(tile_bits[0]), int(tile_bits[1])
        cm, cn = int(cluster_bits[0]), int(cluster_bits[1])
    except ValueError as exc:
        raise ValueError(f"Non-integer K3 tail schedule {spec!r}.") from exc
    if bm not in (64, 128):
        raise ValueError(f"K3 tail MMA M tile must be 64 or 128, got {bm}.")
    if bn not in range(32, 257, 32):
        raise ValueError(
            f"K3 tail MMA N tile must be a multiple of 32 in [32, 256], got {bn}."
        )
    if cm <= 0 or cn <= 0 or (cm & (cm - 1)) or (cn & (cn - 1)) or cm * cn > 16:
        raise ValueError(
            f"K3 tail cluster ({cm}, {cn}) must be powers of two with product <= 16."
        )
    return (bm, bn), (cm, cn)


def _resolve_tail_schedule(
    tail_schedule: str,
    *,
    max_num_tokens: int,
    tp_size: int,
    latent_size: int,
    hidden_size: int,
    experts_per_token: int,
) -> tuple[int, tuple[tuple[int, tuple[int, int], tuple[int, int]], ...]]:
    """Resolve `(wide_flat_min_m, dynamic_schedules)` for `KimiK3LatentMoETailOp`.

    Strict opt-in: empty `""` or `"legacy"` preserves the exact stock 32-CTA
    cluster collective + `(64, 32)@(1, 8)` GEMM for every `max_num_tokens`.
    Explicit `"auto"` on wide TP=8 contracts (`max_num_tokens > 128`,
    `experts_per_token == 0`) enables the non-cluster 2-phase WideFlat
    collective (`m >= 129`) and the 64x64@2x2 wide MMA tiler for all
    `m > 128` (proven faster than `128x64@2x2` across all 7 B300 batches
    `M=192..576`), aligned to `N_shard=896=14*64` and running single-wave on
    B300 (148 SMs).
    """
    spec = tail_schedule.strip().lower()
    stock_schedules = ((max_num_tokens, _MMA_TILER_MN, _GEMM_CLUSTER_MN),)
    wide_tp8 = (
        (tp_size, latent_size, hidden_size) == (8, 3584, 7168)
        and experts_per_token == 0
    )
    if spec in ("", "legacy"):
        return 0, stock_schedules
    if spec == "auto":
        if max_num_tokens <= _MAX_NUM_TOKENS or not wide_tp8:
            return 0, stock_schedules
        return _MAX_NUM_TOKENS + 1, (
            (_MAX_NUM_TOKENS, _MMA_TILER_MN, _GEMM_CLUSTER_MN),
            (max_num_tokens, _WIDE_MID_MMA_TILER_MN, _WIDE_MID_CLUSTER_MN),
        )
    if spec == "flat-legacy":
        wide_min = (
            (_MAX_NUM_TOKENS + 1 if max_num_tokens > _MAX_NUM_TOKENS else 1)
            if wide_tp8
            else 0
        )
        return wide_min, stock_schedules

    tiler, cluster = _parse_explicit_tiler_schedule(spec)
    wide_min = (
        (_MAX_NUM_TOKENS + 1 if max_num_tokens > _MAX_NUM_TOKENS else 1)
        if wide_tp8
        else 0
    )
    if max_num_tokens > _MAX_NUM_TOKENS:
        return wide_min, (
            (_MAX_NUM_TOKENS, _MMA_TILER_MN, _GEMM_CLUSTER_MN),
            (max_num_tokens, tiler, cluster),
        )
    return wide_min, ((max_num_tokens, tiler, cluster),)


@dataclass(frozen=True, slots=True)
class KimiK3LatentMoETailContract:
    tp_group_id: int
    tp_size: int
    device: torch.device
    dtype: torch.dtype
    hidden_size: int
    latent_size: int
    max_num_tokens: int
    rms_eps: float
    experts_per_token: int
    skinny_max_m: int = _SKINNY_MAX_NUM_TOKENS
    lamport_copy_ctas: int = _LAMPORT_COPY_CTAS
    lamport_copy_threads: int = _LAMPORT_COPY_THREADS
    tail_schedule: str = ""


class KimiK3LatentMoETailOp:
    """Process-wide cached K3 latent-MoE tail implementation."""

    # Holds process-local symmetric-memory workspaces, live peer GPU VAs, and
    # Lamport generation flags — never checkpoint weights.
    _exclude_from_weight_snapshot: ClassVar[bool] = True

    _instances: ClassVar[
        dict[KimiK3LatentMoETailContract, "KimiK3LatentMoETailOp"]
    ] = {}

    @classmethod
    def _contract_and_group(
        cls,
        *,
        hidden_size: int,
        latent_size: int,
        dtype: torch.dtype,
        device: torch.device,
        rms_eps: float,
        experts_per_token: int = 0,
        max_num_tokens: int = _MAX_NUM_TOKENS,
        skinny_max_m: int | None = None,
        lamport_copy_ctas: int | None = None,
        lamport_copy_threads: int | None = None,
        tail_schedule: str = "",
    ) -> tuple[KimiK3LatentMoETailContract, dist.ProcessGroup]:
        tp = get_tp_group()
        group = tp.device_group
        device = torch.device(device)
        tp_device = torch.device(tp.device)
        if device != tp_device:
            raise ValueError(
                f"Input device {device} does not match TP device {tp_device}."
            )
        if max_num_tokens < 1:
            raise ValueError(
                f"K3 latent-MoE tail max_num_tokens must be >= 1, got {max_num_tokens}."
            )
        resolved_skinny = (
            min(_SKINNY_MAX_NUM_TOKENS, max_num_tokens)
            if skinny_max_m is None
            else int(skinny_max_m)
        )
        if not 0 <= resolved_skinny <= min(8, max_num_tokens):
            raise ValueError(
                "K3 latent-MoE tail skinny_max_m must be in "
                f"[0, {min(8, max_num_tokens)}], got {resolved_skinny}."
            )
        normalized_schedule = tail_schedule.strip().lower()
        if normalized_schedule == "legacy":
            normalized_schedule = ""
        resolved_copy_ctas = (
            (
                _WIDE_LAMPORT_COPY_CTAS
                if max_num_tokens > _MAX_NUM_TOKENS
                else _LAMPORT_COPY_CTAS
            )
            if lamport_copy_ctas is None
            else int(lamport_copy_ctas)
        )
        if resolved_copy_ctas < 1:
            raise ValueError(
                "K3 latent-MoE tail lamport_copy_ctas must be >= 1, "
                f"got {resolved_copy_ctas}."
            )
        resolved_copy_threads = (
            (
                _WIDE_LAMPORT_COPY_THREADS
                if (
                    max_num_tokens > _MAX_NUM_TOKENS
                    and normalized_schedule not in ("", "flat-legacy")
                )
                else _LAMPORT_COPY_THREADS
            )
            if lamport_copy_threads is None
            else int(lamport_copy_threads)
        )
        if not 1 <= resolved_copy_threads <= 1024:
            raise ValueError(
                "K3 latent-MoE tail lamport_copy_threads must be in [1, 1024], "
                f"got {resolved_copy_threads}."
            )
        tp_size = dist.get_world_size(group)
        # Validate schedule string eagerly so malformed overrides fail fast.
        _resolve_tail_schedule(
            normalized_schedule,
            max_num_tokens=int(max_num_tokens),
            tp_size=tp_size,
            latent_size=latent_size,
            hidden_size=hidden_size,
            experts_per_token=experts_per_token,
        )
        return (
            KimiK3LatentMoETailContract(
                tp_group_id=id(group),
                tp_size=tp_size,
                device=device,
                dtype=dtype,
                hidden_size=hidden_size,
                latent_size=latent_size,
                max_num_tokens=int(max_num_tokens),
                rms_eps=float(rms_eps),
                experts_per_token=experts_per_token,
                skinny_max_m=resolved_skinny,
                lamport_copy_ctas=resolved_copy_ctas,
                lamport_copy_threads=resolved_copy_threads,
                tail_schedule=normalized_schedule,
            ),
            group,
        )

    @classmethod
    def initialize(
        cls,
        *,
        hidden_size: int,
        latent_size: int,
        dtype: torch.dtype,
        device: torch.device,
        rms_eps: float,
        experts_per_token: int = 0,
        max_num_tokens: int = _MAX_NUM_TOKENS,
        skinny_max_m: int | None = None,
        lamport_copy_ctas: int | None = None,
        lamport_copy_threads: int | None = None,
        tail_schedule: str = "",
    ) -> "KimiK3LatentMoETailOp":
        contract, group = cls._contract_and_group(
            hidden_size=hidden_size,
            latent_size=latent_size,
            experts_per_token=experts_per_token,
            dtype=dtype,
            device=device,
            rms_eps=rms_eps,
            max_num_tokens=max_num_tokens,
            skinny_max_m=skinny_max_m,
            lamport_copy_ctas=lamport_copy_ctas,
            lamport_copy_threads=lamport_copy_threads,
            tail_schedule=tail_schedule,
        )
        op = cls._instances.get(contract)
        if op is None:
            op = cls(contract, group)
            cls._instances[contract] = op
        return op

    def __init__(
        self,
        contract: KimiK3LatentMoETailContract,
        group: dist.ProcessGroup,
    ) -> None:
        if contract.tp_size not in _SUPPORTED_TP_SIZES:
            raise ValueError(
                "K3 latent-MoE tail fusion requires TP in "
                f"{_SUPPORTED_TP_SIZES}, got {contract.tp_size}."
            )
        if contract.device.type != "cuda":
            raise ValueError("K3 latent-MoE tail fusion requires a CUDA device.")
        if torch.cuda.get_device_capability(contract.device)[0] != 10:
            raise ValueError("K3 latent-MoE tail fusion requires SM100.")
        if contract.dtype != torch.bfloat16:
            raise ValueError("K3 latent-MoE tail fusion requires bfloat16.")
        if (contract.hidden_size, contract.latent_size) != (7168, 3584):
            raise ValueError(
                "K3 latent-MoE tail fusion requires hidden_size=7168 and "
                "latent_size=3584."
            )

        self.contract = contract
        self.rank = dist.get_rank(group)
        wide_flat_min_m, dynamic_schedules = _resolve_tail_schedule(
            contract.tail_schedule,
            max_num_tokens=contract.max_num_tokens,
            tp_size=contract.tp_size,
            latent_size=contract.latent_size,
            hidden_size=contract.hidden_size,
            experts_per_token=contract.experts_per_token,
        )
        from .cute_dsl.latent_moe_tail import (
            AdaptiveUpProjectionKernel,
            CollectiveKernel,
            LamportCopyKernel,
            allocate_pooled_symmetric_workspaces,
        )

        with torch.accelerator.device_index(contract.device.index):
            pooled_workspaces = allocate_pooled_symmetric_workspaces(
                group=group,
                tp_size=contract.tp_size,
                latent_dim=contract.latent_size,
                hidden_dim=contract.hidden_size,
                max_m=contract.max_num_tokens,
                device=contract.device,
                include_mailbox=True,
            )
            self._pooled_workspaces = pooled_workspaces
            self._collective = CollectiveKernel(
                group=group,
                rank=self.rank,
                tp_size=contract.tp_size,
                latent_dim=contract.latent_size,
                hidden_dim=contract.hidden_size,
                max_m=contract.max_num_tokens,
                max_token_ctas=_COLLECTIVE_TOKEN_CTAS,
                rms_eps=contract.rms_eps,
                fp32_internal=False,
                top_k=contract.experts_per_token,
                wide_flat_min_m=wide_flat_min_m,
                pooled_workspaces=pooled_workspaces,
            )
            self._up_projection = AdaptiveUpProjectionKernel(
                group=group,
                rank=self.rank,
                tp_size=contract.tp_size,
                latent_dim=contract.latent_size,
                hidden_dim=contract.hidden_size,
                max_m=contract.max_num_tokens,
                skinny_max_m=contract.skinny_max_m,
                mma_tiler_mn=_MMA_TILER_MN,
                cluster_shape_mn=_GEMM_CLUSTER_MN,
                b_prime_stages=_B_PRIME_STAGES,
                dynamic_schedules=dynamic_schedules,
                mailbox=pooled_workspaces.mailbox,
                mailbox_multicast_ptr=pooled_workspaces.mailbox_multicast_ptr,
                mailbox_symm_mem=pooled_workspaces.symm_mem_handle,
            )
            self._lamport_copy = LamportCopyKernel(
                hidden_dim=contract.hidden_size,
                max_m=contract.max_num_tokens,
                ctas=contract.lamport_copy_ctas,
                threads=contract.lamport_copy_threads,
            )
        register_cutedsl_warmup_provider(self)

    def get_cutedsl_warmup_compile_units(self) -> tuple[CuTeDSLCompileUnit, ...]:
        contract = self.contract
        skinny_units = tuple(
            CuTeDSLCompileUnit(
                name="K3 latent MoE tail Skinny up-projection",
                key=(
                    "k3-latent-moe-tail-skinny-up-projection",
                    contract,
                    m,
                ),
                compile=partial(self._up_projection.compile_skinny, m),
            )
            for m in range(1, self._up_projection.skinny_max_m + 1)
        )
        dynamic_units = tuple(
            CuTeDSLCompileUnit(
                name="K3 latent MoE tail dynamic up-projection",
                key=(
                    "k3-latent-moe-tail-dynamic-up-projection",
                    contract,
                    tiler,
                    cluster,
                    _B_PRIME_STAGES,
                ),
                compile=partial(self._up_projection.compile_dynamic, (tiler, cluster)),
            )
            for tiler, cluster in self._up_projection.unique_schedules
        )
        return skinny_units + dynamic_units

    def run_to_mailbox(
        self,
        routed_output: torch.Tensor | UnfinalizedMoEOutput,
        shared_output: torch.Tensor,
        rms_weight: torch.Tensor,
        up_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Run collective + NVLS-multicast up-projection into the shared
        Lamport mailbox `[1, max_m, hidden_size]` without copying out.

        The caller MUST consume and re-arm all `num_tokens` rows of the
        returned mailbox (using the `0x80000000` Lamport sentinel protocol)
        before the next call to this op.
        """
        self._validate_inputs(
            routed_output,
            shared_output,
            rms_weight,
            up_weight,
        )
        num_tokens = (
            routed_output.expanded_idx_to_permuted_idx.shape[0]
            if isinstance(routed_output, UnfinalizedMoEOutput)
            else routed_output.shape[0]
        )
        self._up_projection.ensure_compiled(num_tokens)
        latent, shared_shard = self._collective(
            routed_output,
            shared_output,
            rms_weight,
        )
        local_hidden_size = self.contract.hidden_size // self.contract.tp_size
        local_up_weight = up_weight.narrow(
            0,
            self.rank * local_hidden_size,
            local_hidden_size,
        )
        return self._up_projection(
            latent,
            local_up_weight,
            shared_shard,
        )

    def __call__(
        self,
        routed_output: torch.Tensor | UnfinalizedMoEOutput,
        shared_output: torch.Tensor,
        rms_weight: torch.Tensor,
        up_weight: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens = (
            routed_output.expanded_idx_to_permuted_idx.shape[0]
            if isinstance(routed_output, UnfinalizedMoEOutput)
            else routed_output.shape[0]
        )
        mailbox = self.run_to_mailbox(
            routed_output,
            shared_output,
            rms_weight,
            up_weight,
        )
        return self._lamport_copy(
            mailbox,
            m=num_tokens,
        ).squeeze(0)

    def _validate_inputs(
        self,
        routed_output: torch.Tensor | UnfinalizedMoEOutput,
        shared_output: torch.Tensor,
        rms_weight: torch.Tensor,
        up_weight: torch.Tensor,
    ) -> None:
        contract = self.contract
        if isinstance(routed_output, UnfinalizedMoEOutput):
            num_tokens = routed_output.expanded_idx_to_permuted_idx.shape[0]
        else:
            if routed_output.ndim != 2:
                raise ValueError("routed_output must be a 2D tensor.")
            num_tokens = routed_output.shape[0]
            if routed_output.shape != (num_tokens, contract.latent_size):
                raise ValueError(
                    f"routed_output must have shape [M, {contract.latent_size}]."
                )
        if shared_output.shape != (num_tokens, contract.hidden_size):
            raise ValueError(
                f"shared_output must have shape [M, {contract.hidden_size}]."
            )
        if rms_weight.shape != (contract.latent_size,):
            raise ValueError(f"rms_weight must have shape [{contract.latent_size}].")
        if up_weight.shape != (contract.hidden_size, contract.latent_size):
            raise ValueError(
                "up_weight must have shape "
                f"[{contract.hidden_size}, {contract.latent_size}]."
            )
        if not 1 <= num_tokens <= contract.max_num_tokens:
            raise ValueError(
                "K3 latent-MoE tail fusion requires between 1 and "
                f"{contract.max_num_tokens} tokens."
            )

        tensors = (shared_output, rms_weight, up_weight)
        if any(tensor.device != contract.device for tensor in tensors):
            raise ValueError("All inputs must be on the contract device.")
        if any(tensor.dtype != contract.dtype for tensor in tensors):
            raise ValueError("All inputs must use the contract dtype.")
        if any(not tensor.is_contiguous() for tensor in tensors):
            raise ValueError("All inputs must be contiguous.")
