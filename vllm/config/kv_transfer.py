# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import enum
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Literal, get_args

import vllm.envs as envs
from vllm.config.utils import CompileFactors, config
from vllm.logger import init_logger

logger = init_logger(__name__)

KVProducer = Literal["kv_producer", "kv_both"]
KVConsumer = Literal["kv_consumer", "kv_both"]
KVRole = Literal[KVProducer, KVConsumer]

_NIXL_PULL_CONNECTORS = ("NixlConnector", "NixlPullConnector")

# Tight buckets preserve fast PCIe IPC AllReduce across small and mixed
# decode+replay steps on PRO 6000 (stride 16 on 64..256, stride 32 on
# 256..384) while avoiding over-padding around 160 / 192 / 256 / 288 rows.
_DSV41_SMALL_BOUNDARY_SUBGRAPH_SIZES: tuple[int, ...] = (
    1,
    2,
    4,
    8,
    12,
    16,
    24,
    32,
    48,
    64,
    80,
    96,
    112,
    128,
    144,
    160,
    176,
    192,
    208,
    224,
    240,
    256,
    288,
    320,
    352,
    384,
    416,
    448,
    480,
    512,
)


def dsv41_boundary_subgraph_capture_sizes(
    max_tokens: int,
    *,
    window: int = 128,
    extra_sizes: Iterable[int] = (),
) -> list[int]:
    """Compute sorted PIECEWISE capture sizes up to `max_tokens`."""
    assert max_tokens >= 1
    sizes = [s for s in _DSV41_SMALL_BOUNDARY_SUBGRAPH_SIZES if s <= max_tokens]
    step = 64 if envs.VLLM_DSV41_BOUNDARY_DECODER_DENSE_CG_SIZES else max(window, 128)
    s = 512 + step
    while s < max_tokens:
        sizes.append(s)
        if envs.VLLM_DSV41_BOUNDARY_DECODER_DENSE_CG_SIZES and s < 1024:
            s += 64
        else:
            s += max(step, 1 << max(s.bit_length() - 3, 0))
    if not sizes or sizes[-1] != max_tokens:
        sizes.append(max_tokens)
    for extra in extra_sizes:
        if 1 <= extra <= max_tokens:
            sizes.append(extra)
    return sorted(set(sizes))


@dataclass(frozen=True)
class Dsv41ReplayBudget:
    """Per-step replay token budget for DeepSeek-V4.1 boundary/SWA replay."""

    max_tokens_per_step: int | None = None
    target_total_tokens: int | None = None
    min_tokens_per_step: int | None = None
    max_step_tokens: int | None = None

    def __post_init__(self) -> None:
        if self.min_tokens_per_step is not None and self.target_total_tokens is None:
            raise ValueError(
                "dsv41_min_replay_tokens_per_step requires "
                "dsv41_replay_target_total_tokens."
            )
        if (
            self.min_tokens_per_step is not None
            and self.max_tokens_per_step is not None
            and self.min_tokens_per_step > self.max_tokens_per_step
        ):
            raise ValueError(
                "dsv41_min_replay_tokens_per_step "
                f"({self.min_tokens_per_step}) must not exceed "
                f"dsv41_max_replay_tokens_per_step ({self.max_tokens_per_step})."
            )
        if (
            self.min_tokens_per_step is not None
            and self.target_total_tokens is not None
            and self.min_tokens_per_step > self.target_total_tokens
        ):
            raise ValueError(
                "dsv41_min_replay_tokens_per_step "
                f"({self.min_tokens_per_step}) must not exceed "
                f"dsv41_replay_target_total_tokens ({self.target_total_tokens})."
            )
        if self.max_step_tokens is not None and self.max_step_tokens < 1:
            raise ValueError(
                f"max_step_tokens must be a positive integer, got "
                f"{self.max_step_tokens!r}."
            )
        if (
            self.target_total_tokens is not None
            and self.max_tokens_per_step is not None
            and self.max_tokens_per_step >= max(1, self.target_total_tokens - 1)
        ):
            logger.warning(
                "dsv41_max_replay_tokens_per_step (%d) has no effect when "
                "dsv41_replay_target_total_tokens (%d) is set because "
                "target - num_decode_tokens <= %d for all co-running steps; "
                "ignoring redundant max cap.",
                self.max_tokens_per_step,
                self.target_total_tokens,
                max(0, self.target_total_tokens - 1),
            )
            object.__setattr__(self, "max_tokens_per_step", None)
        if (
            self.max_step_tokens is not None
            and self.target_total_tokens is not None
            and self.target_total_tokens > self.max_step_tokens
        ):
            raise ValueError(
                "dsv41_replay_target_total_tokens "
                f"({self.target_total_tokens}) exceeds boundary decoder "
                f"CUDA graph max capture size ({self.max_step_tokens})."
            )

    def step_budget(self, num_decode_tokens: int) -> int | None:
        """Compute the step's replay token cap given `num_decode_tokens`
        co-running Decode tokens.

        When idle (`num_decode_tokens <= 0`), returns `max_step_tokens` (if
        set, keeping pure-replay bursts inside the boundary decoder CUDA graph)
        or None when unbounded.
        """
        if num_decode_tokens <= 0:
            return self.max_step_tokens
        budget = self.max_tokens_per_step
        floor = self.min_tokens_per_step if self.min_tokens_per_step is not None else 1
        if self.target_total_tokens is not None:
            adaptive = max(floor, self.target_total_tokens - num_decode_tokens)
            budget = adaptive if budget is None else min(budget, adaptive)
        if self.max_step_tokens is not None:
            graph_cap = max(floor, self.max_step_tokens - num_decode_tokens)
            budget = graph_cap if budget is None else min(budget, graph_cap)
        return budget

    def max_total_tokens(self, max_decode_tokens: int) -> int | None:
        """Maximum total tokens (`num_decode_tokens + replay_tokens`) reachable
        under this budget for `0 <= num_decode_tokens <= max_decode_tokens`."""
        assert max_decode_tokens >= 0
        candidates: list[int] = []
        if max_decode_tokens > 0:
            # `D + step_budget(D)` is monotonically non-decreasing for D >= 1,
            # so its maximum over [1, max_decode_tokens] is at `max_decode_tokens`.
            at_max_decode = self.step_budget(max_decode_tokens)
            if at_max_decode is not None:
                candidates.append(max_decode_tokens + at_max_decode)
        idle = self.step_budget(0)
        if idle is not None:
            candidates.append(idle)
        return max(candidates) if candidates else None


@dataclass(frozen=True)
class Dsv41BoundarySubgraphPlan:
    """Single source of truth for DeepSeek-V4.1 Decode boundary-skip subgraph
    CUDA graph capture sizes (`L0..19` encoder & `L20..39` decoder) and their
    aligned scheduler replay budget."""

    max_decode_tokens: int
    max_decoder_tokens: int
    encoder_sizes: tuple[int, ...]
    decoder_sizes: tuple[int, ...]
    replay_budget: Dsv41ReplayBudget | None


def resolve_dsv41_boundary_subgraph_plan(
    vllm_config: Any,
    *,
    window: int | None = None,
) -> Dsv41BoundarySubgraphPlan:
    """Derive boundary-skip encoder/decoder CUDA graph capture sizes and the
    scheduler replay budget from one canonical source of truth."""
    scheduler = vllm_config.scheduler_config
    max_num_seqs = int(scheduler.max_num_seqs)
    max_num_tokens = int(scheduler.max_num_batched_tokens)
    if window is None:
        model_config = getattr(vllm_config, "model_config", None)
        hf_text_config = getattr(model_config, "hf_text_config", None)
        hf_config = getattr(model_config, "hf_config", None)
        window = int(
            getattr(hf_text_config, "sliding_window", None)
            or getattr(hf_config, "sliding_window", None)
            or 128
        )
    num_spec = int(getattr(vllm_config, "num_scheduled_spec_tokens", 0) or 0)
    max_decode_tokens = min(max_num_seqs * (1 + num_spec), max_num_tokens)
    encoder_sizes = tuple(
        dsv41_boundary_subgraph_capture_sizes(max_decode_tokens, window=window)
    )

    kv_cfg = getattr(vllm_config, "kv_transfer_config", None)
    get_budget = getattr(kv_cfg, "get_dsv41_replay_budget", None)
    raw_budget: Dsv41ReplayBudget | None = (
        get_budget() if callable(get_budget) else None
    )
    get_custom_decoder = getattr(
        kv_cfg, "get_dsv41_boundary_decoder_cudagraph_sizes", None
    )
    custom_decoder_sizes: tuple[int, ...] | None = (
        get_custom_decoder() if callable(get_custom_decoder) else None
    )

    if custom_decoder_sizes is not None:
        merged_custom = set(custom_decoder_sizes)
        max_custom = max(merged_custom)
        if envs.VLLM_DSV41_BOUNDARY_DECODER_DENSE_CG_SIZES:
            dense_extras = (
                416,
                448,
                480,
                512,
                576,
                640,
                704,
                768,
                832,
                896,
            )
            for s in dense_extras:
                if s <= max_custom and s <= max_num_tokens:
                    merged_custom.add(s)
        decoder_sizes = tuple(sorted(merged_custom))
        max_decoder_tokens = decoder_sizes[-1]
        if raw_budget is not None:
            aligned_budget = Dsv41ReplayBudget(
                max_tokens_per_step=raw_budget.max_tokens_per_step,
                target_total_tokens=raw_budget.target_total_tokens,
                min_tokens_per_step=raw_budget.min_tokens_per_step,
                max_step_tokens=max_decoder_tokens,
            )
        else:
            aligned_budget = Dsv41ReplayBudget(max_step_tokens=max_decoder_tokens)
    else:
        required_decoder_tokens = max_decode_tokens + 2 * window
        if raw_budget is not None:
            budget_peak = raw_budget.max_total_tokens(max_decode_tokens)
            if budget_peak is not None:
                required_decoder_tokens = max(required_decoder_tokens, budget_peak)
            if raw_budget.target_total_tokens is not None:
                required_decoder_tokens = max(
                    required_decoder_tokens, raw_budget.target_total_tokens
                )
        max_decoder_tokens = min(required_decoder_tokens, max_num_tokens)
        extra_sizes: tuple[int, ...] = ()
        if raw_budget is not None:
            target = raw_budget.target_total_tokens
            min_tok = raw_budget.min_tokens_per_step
            max_tok = raw_budget.max_tokens_per_step
            if target is not None and target > max_decoder_tokens:
                logger.warning(
                    "Clamping dsv41_replay_target_total_tokens (%d) to "
                    "max_num_batched_tokens (%d).",
                    target,
                    max_decoder_tokens,
                )
                target = max_decoder_tokens
                if min_tok is not None:
                    min_tok = min(min_tok, target)
            if target is not None:
                extra_sizes = (target,)
            aligned_budget = Dsv41ReplayBudget(
                max_tokens_per_step=max_tok,
                target_total_tokens=target,
                min_tokens_per_step=min_tok,
                max_step_tokens=max_decoder_tokens,
            )
        else:
            aligned_budget = Dsv41ReplayBudget(max_step_tokens=max_decoder_tokens)
        decoder_sizes = tuple(
            dsv41_boundary_subgraph_capture_sizes(
                max_decoder_tokens, window=window, extra_sizes=extra_sizes
            )
        )

    return Dsv41BoundarySubgraphPlan(
        max_decode_tokens=max_decode_tokens,
        max_decoder_tokens=max_decoder_tokens,
        encoder_sizes=encoder_sizes,
        decoder_sizes=decoder_sizes,
        replay_budget=aligned_budget,
    )


def resolve_dsv41_replay_budget(vllm_config: Any) -> Dsv41ReplayBudget | None:
    """Resolve the scheduler's replay token budget, aligned with boundary
    decoder CUDA graph capture sizes whenever boundary graphs are enabled."""
    if (
        getattr(vllm_config, "uses_dsv41_encoder_only_handoff", False) is True
        and getattr(vllm_config, "is_dsv41_encoder_only_prefill", False) is not True
    ):
        model_config = getattr(vllm_config, "model_config", None)
        comp_cfg = getattr(vllm_config, "compilation_config", None)
        cg_mode = getattr(comp_cfg, "cudagraph_mode", None)
        cg_disabled = (
            bool(getattr(model_config, "enforce_eager", False))
            or (cg_mode is not None and not cg_mode)
            or getattr(comp_cfg, "use_breakable_cudagraph", None) is False
        )
        if not cg_disabled:
            return resolve_dsv41_boundary_subgraph_plan(vllm_config).replay_budget
    kv_cfg = getattr(vllm_config, "kv_transfer_config", None)
    return kv_cfg.get_dsv41_replay_budget() if kv_cfg is not None else None


def dsv41_encoder_only_boundary_layer(hf_config: Any) -> int:
    """Validate the supported V4.1 global-cache topology and return its cut."""
    kv_sources = tuple(getattr(hf_config, "kv_source_layer_ids", ()) or ())
    index_sources = tuple(getattr(hf_config, "index_source_layer_ids", ()) or ())
    if (
        getattr(hf_config, "num_hidden_layers", None) != 40
        or not kv_sources
        or max(kv_sources) != 20
        or not set(kv_sources) <= set(index_sources)
    ):
        raise ValueError(
            "dsv41_encoder_only_prefill requires the 40-layer V4.1-Flash "
            "topology with complete Main-KV/Indexer-K sources through L20."
        )
    if 20 in (getattr(hf_config, "engram_layer_ids", ()) or ()):
        raise ValueError(
            "The dsv41_encoder_only_prefill boundary cannot be an Engram layer."
        )
    return 20


def hisparse_host_pool_gib(
    kv_transfer_config: "KVTransferConfig | None",
) -> float | None:
    if kv_transfer_config is None:
        return None
    if kv_transfer_config.kv_connector == "MultiConnector":
        connectors = kv_transfer_config.kv_connector_extra_config.get("connectors", [])
    else:
        connectors = [
            {
                "kv_connector": kv_transfer_config.kv_connector,
                "kv_connector_extra_config": (
                    kv_transfer_config.kv_connector_extra_config
                ),
            }
        ]
    entries = [
        connector.get("kv_connector_extra_config", {})
        for connector in connectors
        if connector.get("kv_connector") == "HiSparseConnector"
    ]
    if len(entries) > 1:
        raise ValueError("Only one HiSparseConnector may be configured")
    if not entries:
        return None
    host_pool_gib = entries[0].get("host_pool_gib")
    if host_pool_gib is None:
        raise ValueError("HiSparseConnector requires host_pool_gib")
    host_pool_gib = float(host_pool_gib)
    if host_pool_gib <= 0:
        raise ValueError("HiSparseConnector host_pool_gib must be positive")
    return host_pool_gib


class KVCacheAccess(enum.IntFlag):
    """How a KV connector accesses the device KV cache, as flags of what it
    requires from the allocation; MultiConnector combines its children's."""

    IN_PROCESS = 0
    """In-process only (torch ops, copy kernels): any allocation works."""

    REGISTERS = enum.auto()
    """Registers it with UCX or RDMA: one physical allocation per segment."""

    EXPORTS_FD = enum.auto()
    """Another process imports it through POSIX file descriptors, or FABRIC
    handles alongside `EXPORTS_FABRIC`: the extensible KV cache, exportable,
    with one physical allocation per segment."""

    EXPORTS_FABRIC = enum.auto()
    """Another process on the host imports it through FABRIC handles (UCX
    cuda_ipc): one physical allocation per segment, and an IMEX channel."""

    LEGACY_IPC = enum.auto()
    """Shares it through legacy CUDA IPC: the extensible KV cache is unsupported."""

    def needs_single_chunk(self) -> bool:
        """Whether each segment must be backed by one physical allocation."""
        exports = KVCacheAccess.EXPORTS_FD | KVCacheAccess.EXPORTS_FABRIC
        return bool(self & (KVCacheAccess.REGISTERS | exports))


def kv_buffer_device_default_factory() -> str:
    from vllm.platforms import current_platform

    return current_platform.device_type


@config
class KVTransferConfig:
    """Configuration for distributed KV cache transfer."""

    kv_connector: str | None = None
    """The KV connector for vLLM to transmit KV caches between vLLM instances.
    """

    engine_id: str | None = None
    """The engine id for KV transfers."""

    kv_buffer_device: str = field(default_factory=kv_buffer_device_default_factory)
    """The device used by kv connector to buffer the KV cache. Choices are
    'cuda', 'cpu' and 'xpu'."""

    kv_role: KVRole | None = None
    """Whether this vLLM instance produces, consumes KV cache, or both. Choices
    are 'kv_producer', 'kv_consumer', and 'kv_both'. With MultiConnector, the
    roles of its connectors decide this instead."""

    kv_port: int = 14579
    """The KV connector port, used to build distributed connection."""

    kv_connector_extra_config: dict[str, Any] = field(default_factory=dict)
    """any extra config that the connector may need."""

    kv_connector_module_path: str | None = None
    """The Python module path to dynamically load the KV connector from.
    Only supported in V1."""

    enable_permute_local_kv: bool = False
    """Experiment feature flag to enable HND to NHD KV Transfer"""

    kv_load_failure_policy: Literal["recompute", "fail"] = "fail"
    """Policy for handling KV cache load failures.
    'recompute': reschedule the request to recompute failed blocks
    'fail': immediately fail the request with an error finish reason (default)"""

    dsv41_encoder_only_prefill: bool = False
    """DeepSeek-V4.1 encoder-only P/D handoff on NixlConnector (or
    MultiConnector pairing NixlConnector with MooncakeStoreConnector or
    SimpleCPUOffloadConnector).

    Both P and D instances must enable this option. The producer omits
    decoder-only replay weights past L20's global-cache producer and completes
    cache-only requests without sampling. The consumer transfers only the
    model's global Main-KV/Indexer-K state, encoder SWA/compressor rings, and
    L20 boundary activation cache (`h_20`), and replays L20..39 locally.
    """

    dsv41_exact_yoco_handoff: bool = False
    """DeepSeek-V4.1 YOCO exact trailing-128 SWA P/D handoff on NixlConnector
    (or MultiConnector pairing NixlConnector with MooncakeStoreConnector or
    SimpleCPUOffloadConnector).

    Both P and D instances must enable this option (mutually exclusive with
    `dsv41_encoder_only_prefill`). The producer runs L0..19 on all prompt
    tokens and L20..39 ONLY on each request's trailing `<= sliding_window`
    (128) tokens via `DecoderReplayLayers`, omits `lm_head`, and completes
    cache-only requests without sampling. NIXL transfers Global Main-KV and
    Indexer-K, complete L0..39 SWA KV, L2/L8/L14 compressor rings, and
    (when enabled via `prefill_context_kv_only`) DSpark context SWA KV — all
    TP-replicated (`max_tp_shards=1`), eliminating the `h_20` boundary cache,
    eliminating Decode's 128-token replay pass, and decoupling P parallelism
    from Decode (e.g. `P(TP4)` or `P(EP4, DP2xCP2, TP1)` -> `D(DP8, EP8, TP1)`).
    """

    def dsv41_handoff_nixl_role(self) -> str | None:
        """Resolve the NIXL role for direct NixlConnector or MultiConnector."""
        if self.kv_connector in _NIXL_PULL_CONNECTORS:
            return self.kv_role
        if self.kv_connector == "MultiConnector":
            nixl_children = [
                child
                for child in self.kv_connector_extra_config.get("connectors", [])
                if child.get("kv_connector") in _NIXL_PULL_CONNECTORS
            ]
            if len(nixl_children) == 1:
                return nixl_children[0].get("kv_role")
        return None

    def dsv41_encoder_only_nixl_role(self) -> str | None:
        """Resolve the NIXL role for direct NixlConnector or MultiConnector."""
        return self.dsv41_handoff_nixl_role()

    def compile_factors(self) -> CompileFactors:
        """Return fields that affect the compiled computation graph."""
        if self.dsv41_encoder_only_prefill:
            return {
                "dsv41_encoder_only_prefill": True,
                "kv_role": self.dsv41_handoff_nixl_role() or self.kv_role,
            }
        if self.dsv41_exact_yoco_handoff:
            return {
                "dsv41_exact_yoco_handoff": True,
                "kv_role": self.dsv41_handoff_nixl_role() or self.kv_role,
            }
        return {}

    def __post_init__(self) -> None:
        if self.engine_id is None:
            self.engine_id = str(uuid.uuid4())

        if self.dsv41_encoder_only_prefill and self.dsv41_exact_yoco_handoff:
            raise ValueError(
                "dsv41_encoder_only_prefill and dsv41_exact_yoco_handoff are "
                "mutually exclusive; enable at most one."
            )

        if self.kv_role is not None and self.kv_role not in get_args(KVRole):
            raise ValueError(
                f"Unsupported kv_role: {self.kv_role}. "
                f"Supported roles are {get_args(KVRole)}"
            )

        if self.kv_connector is not None and self.kv_role is None:
            raise ValueError(
                "Please specify kv_role when kv_connector "
                f"is set, supported roles are {get_args(KVRole)}"
            )

    @property
    def is_kv_transfer_instance(self) -> bool:
        return self.kv_connector is not None and self.kv_role in get_args(KVRole)

    @property
    def is_kv_producer(self) -> bool:
        return any(role in get_args(KVProducer) for role in self._connector_roles())

    @property
    def is_kv_consumer(self) -> bool:
        return any(role in get_args(KVConsumer) for role in self._connector_roles())

    def _connector_roles(self) -> list[str | None]:
        """The kv_role of each connector. MultiConnector does not pass its own
        kv_role to its connectors, so only theirs count."""
        if self.kv_connector is None:
            return []
        if self.kv_connector == "MultiConnector":
            return [
                child.get("kv_role")
                for child in self.kv_connector_extra_config.get("connectors", [])
            ]
        return [self.kv_role]

    def get_from_extra_config(self, key, default) -> Any:
        return self.kv_connector_extra_config.get(key, default)

    def _iter_extra_config_values(self, key: str) -> list[Any]:
        values: list[Any] = []
        if key in self.kv_connector_extra_config:
            values.append(self.kv_connector_extra_config[key])
        if self.kv_connector == "MultiConnector":
            for child in self.kv_connector_extra_config.get("connectors", []):
                extra = child.get("kv_connector_extra_config", {})
                if key in extra:
                    values.append(extra[key])
        return [v for v in values if v is not None]

    def _get_positive_int_extra_config(
        self, key: str, *, combine: Callable[[Iterable[int]], int] = min
    ) -> int | None:
        values = self._iter_extra_config_values(key)
        if not values:
            return None
        parsed: list[int] = []
        for v in values:
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f"{key} must be a positive integer, got {v!r}.")
            parsed.append(v)
        return combine(parsed)

    def get_dsv41_max_replay_tokens_per_step(self) -> int | None:
        """Optional per-step aggregate replay token cap during co-running Decode
        steps (e.g. `{"dsv41_max_replay_tokens_per_step": 32}`), preventing
        multi-arrival replay pileups while keeping idle single-request TTFT
        uncapped."""
        return self._get_positive_int_extra_config("dsv41_max_replay_tokens_per_step")

    def get_dsv41_replay_budget(self) -> Dsv41ReplayBudget | None:
        """Optional static or adaptive per-step replay token budget for
        co-running Decode steps."""
        max_tokens = self.get_dsv41_max_replay_tokens_per_step()
        target_total = self._get_positive_int_extra_config(
            "dsv41_replay_target_total_tokens"
        )
        min_tokens = self._get_positive_int_extra_config(
            "dsv41_min_replay_tokens_per_step", combine=max
        )
        if max_tokens is None and target_total is None and min_tokens is None:
            return None
        return Dsv41ReplayBudget(
            max_tokens_per_step=max_tokens,
            target_total_tokens=target_total,
            min_tokens_per_step=min_tokens,
        )

    def get_dsv41_boundary_block_size(self) -> int | None:
        """Optional max block size cap for `DeepseekV4BoundaryCache` (`h_20`),
        e.g. `{"dsv41_boundary_block_size": 1}` so heterogeneous `P(TP=4)` and
        `D(TP=1)` agree on `(block_size=1, shard_row_bytes=5632)` with zero
        KV pool `bytes_per_block` inflation."""
        value = self._get_positive_int_extra_config("dsv41_boundary_block_size")
        if value is None:
            return None
        if value > 32 or (value & (value - 1)) != 0:
            raise ValueError(
                "dsv41_boundary_block_size must be a power of two in [1, 32], "
                f"got {value!r}."
            )
        return value

    def get_dsv41_boundary_decoder_cudagraph_sizes(self) -> tuple[int, ...] | None:
        """Optional explicit PIECEWISE CUDA graph capture sizes for the
        DeepSeek-V4.1 boundary-skip decoder subgraph (`L20..39`)."""
        values = self._iter_extra_config_values(
            "dsv41_boundary_decoder_cudagraph_sizes"
        )
        if not values:
            return None
        sizes: set[int] = set()
        for raw in values:
            if not isinstance(raw, (list, tuple)) or not raw:
                raise ValueError(
                    "dsv41_boundary_decoder_cudagraph_sizes must be a non-empty "
                    f"sequence of positive integers, got {raw!r}."
                )
            for item in raw:
                if isinstance(item, bool) or not isinstance(item, int) or item < 1:
                    raise ValueError(
                        "dsv41_boundary_decoder_cudagraph_sizes entries must be "
                        f"positive integers, got {item!r}."
                    )
                sizes.add(item)
        return tuple(sorted(sizes))

    def uses_custom_mem_pool(self) -> bool:
        """Whether a connector allocates the KV cache from its own memory pool
        (custom_mem_pool), directly or in MultiConnector."""
        configs = [self.kv_connector_extra_config]
        if self.kv_connector == "MultiConnector":
            configs += [
                child.get("kv_connector_extra_config", {})
                for child in self.kv_connector_extra_config.get("connectors", [])
            ]
        return any(config.get("custom_mem_pool") for config in configs)

    def _connector_children(self) -> list[dict[str, Any]]:
        if self.kv_connector == "MultiConnector":
            return self.kv_connector_extra_config.get("connectors", [])
        return [{"kv_connector": self.kv_connector}]

    def kv_cache_access(self) -> KVCacheAccess:
        """How the configured connectors reach the device KV cache, directly or
        in MultiConnector. Imports the connector class to ask it, through
        `KVConnectorBase_V1.kv_cache_access`."""
        if self.kv_connector is None:
            return KVCacheAccess.IN_PROCESS
        from vllm.distributed.kv_transfer.kv_connector.factory import (
            KVConnectorFactory,
        )

        return KVConnectorFactory.kv_cache_access(self)

    def registers_kv_cache_memory(self) -> bool:
        """Whether a connector registers the device KV cache with UCX or RDMA,
        or another process imports it, directly or in MultiConnector: each
        segment must then be backed by one physical allocation."""
        return self.kv_cache_access().needs_single_chunk()

    def has_connector(self, connector_name: str) -> bool:
        """Whether `connector_name` is configured, directly or in MultiConnector."""
        nixl_pull_names = ("NixlConnector", "NixlPullConnector")
        connector_names = (
            nixl_pull_names if connector_name in nixl_pull_names else (connector_name,)
        )
        if self.kv_connector in connector_names:
            return True
        return self.kv_connector == "MultiConnector" and any(
            child.get("kv_connector") in connector_names
            for child in self.kv_connector_extra_config.get("connectors", [])
        )
