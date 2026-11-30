# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime strategy policy and analytical defaults for MLA DCP collectives."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Generic, Literal, TypeVar

import torch

import vllm.envs as envs

AgRsVUpProjStrategy = Literal[
    "b12x_latent", "ag_rs_v_first_int8", "ag_rs_v_first", "ag_rs_latent"
]
A2AVUpProjStrategy = Literal["v_first", "latent_first"]
_VALID_AG_RS = frozenset(
    {"b12x_latent", "ag_rs_v_first_int8", "ag_rs_v_first", "ag_rs_latent"}
)
_VALID_AG_RS_NO_B12X = frozenset(
    {"ag_rs_v_first_int8", "ag_rs_v_first", "ag_rs_latent"}
)
_VALID_A2A = frozenset({"v_first", "latent_first"})

# Analytical roofline/byte fallbacks used only when startup calibration has not
# run (e.g. CPU unit tests). Never a raw token count ignoring H / L / V / dtype:
# - v_first saves (N-1)*H_local*B*(L-V)*itemsize collective bytes while reading
#   (N-1)*H_local*L*V*itemsize extra W_UV HBM bytes:
#   B * (L - V) * (HBM_BW / COMM_BW) >= L * V.
_DEFAULT_HBM_TO_COMM_BW_RATIO = 32
# - b12x single-kernel latency beats multi-step FlashInfer PCIe IPC up to
#   128 KiB/rank shard payload.
_DEFAULT_B12X_LATENCY_SHARD_BYTES = 128 << 10

_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class StrategyCurve(Generic[_T]):
    """Piecewise-constant token-bucket lookup curve (zero runtime overhead)."""

    tokens: tuple[int, ...]
    choices: tuple[_T, ...]

    @classmethod
    def from_items(cls, items: Iterable[tuple[int, _T]]) -> StrategyCurve[_T]:
        ordered = sorted({int(k): v for k, v in items if int(k) > 0}.items())
        return cls(tuple(k for k, _ in ordered), tuple(v for _, v in ordered))

    def lookup(self, num_tokens: int) -> _T:
        idx = bisect_left(self.tokens, num_tokens)
        if idx == 0:
            return self.choices[0]
        if idx >= len(self.tokens):
            return self.choices[-1]
        return (
            self.choices[idx - 1]
            if (num_tokens - self.tokens[idx - 1]) <= (self.tokens[idx] - num_tokens)
            else self.choices[idx]
        )

    def to_list(self) -> list[list[Any]]:
        return [[t, c] for t, c in zip(self.tokens, self.choices)]


def default_v_first_preferred(
    *, num_tokens: int, head_dim_l: int, v_head_dim: int
) -> bool:
    """Roofline analytical fallback for up-projecting W_UV before collective."""
    return (
        num_tokens > 0
        and 0 < v_head_dim < head_dim_l
        and num_tokens * (head_dim_l - v_head_dim) * _DEFAULT_HBM_TO_COMM_BW_RATIO
        >= head_dim_l * v_head_dim
    )


def _fits_fi_pcie_ipc_cap(
    group: Any, num_tokens: int, width: int, dtype: torch.dtype, *, rs: bool
) -> bool:
    if envs.VLLM_BATCH_INVARIANT:
        return False
    comm_attr, ws_attr, env_attr, rows_attr = (
        ("fi_pcie_ipc_ar_comm", "rs_workspace", "rs_envelope", "rs_max_rows")
        if rs
        else ("fi_pcie_ipc_ag_comm", "workspace", "ag_envelope", "max_rows")
    )
    comm = getattr(getattr(group, "device_communicator", None), comm_attr, None)
    ws_dtype = getattr(comm, "dtype", None)
    if (
        comm is None
        or getattr(comm, "disabled", True) is not False
        or getattr(comm, ws_attr, None) is None
        or not isinstance(ws_dtype, torch.dtype)
    ):
        return False
    row_bytes = width * dtype.itemsize
    if dtype != ws_dtype and (rs or row_bytes % ws_dtype.itemsize != 0):
        return False
    ws_width = row_bytes // ws_dtype.itemsize
    envelopes = getattr(comm, env_attr, None)
    if isinstance(envelopes, dict) and (dec := envelopes.get(ws_width)) is not None:
        return bool(dec.allows(num_tokens))
    max_rows = getattr(comm, rows_attr, None)
    rows = max_rows.get(ws_width, 0) if isinstance(max_rows, dict) else 0
    return isinstance(rows, int) and not isinstance(rows, bool) and num_tokens <= rows


def default_pcie_ipc_midband_active(
    *, group: Any, num_tokens: int, width: int, dtype: torch.dtype, rs: bool
) -> bool:
    """Byte-normalized uncalibrated fallback for FlashInfer PCIe IPC vs b12x."""
    if (
        num_tokens <= 0
        or num_tokens * width * dtype.itemsize <= _DEFAULT_B12X_LATENCY_SHARD_BYTES
    ):
        return False
    return _fits_fi_pcie_ipc_cap(group, num_tokens, width, dtype, rs=rs)


def default_ag_rs_v_up_proj_strategy(
    *,
    num_tokens: int,
    world_size: int,
    total_heads: int,
    head_dim_l: int,
    v_head_dim: int,
    dtype: torch.dtype,
    group: Any | None = None,
    has_b12x: bool = False,
    has_v_first_int8: bool = False,
) -> AgRsVUpProjStrategy:
    """Uncalibrated physics-based strategy for `cp_lse_ag_out_rs_v_up_proj`."""
    if default_v_first_preferred(
        num_tokens=num_tokens, head_dim_l=head_dim_l, v_head_dim=v_head_dim
    ):
        return "ag_rs_v_first_int8" if has_v_first_int8 else "ag_rs_v_first"
    if has_b12x:
        h_local = total_heads // max(world_size, 1)
        if group is None or not default_pcie_ipc_midband_active(
            group=group,
            num_tokens=num_tokens,
            width=h_local * head_dim_l,
            dtype=dtype,
            rs=True,
        ):
            return "b12x_latent"
    return "ag_rs_latent"


def default_a2a_v_up_proj_strategy(
    *, num_tokens: int, head_dim_l: int, v_head_dim: int
) -> A2AVUpProjStrategy:
    """Uncalibrated physics-based strategy for `dcp_a2a_v_up_proj_lse_reduce`."""
    return (
        "v_first"
        if default_v_first_preferred(
            num_tokens=num_tokens, head_dim_l=head_dim_l, v_head_dim=v_head_dim
        )
        else "latent_first"
    )


def _parse_curve(raw: Any, validator: Any) -> StrategyCurve[Any] | None:
    if not isinstance(raw, list) or not raw:
        return None
    items: list[tuple[int, Any]] = []
    for entry in raw:
        if (
            not isinstance(entry, (list, tuple))
            or len(entry) != 2
            or not isinstance(entry[0], int)
            or isinstance(entry[0], bool)
            or not validator(entry[1])
        ):
            return None
        items.append((entry[0], entry[1]))
    return StrategyCurve.from_items(items)


@dataclass
class DCPCombinePolicy:
    """Unified runtime routing policy for MLA DCP combine and query gather."""

    group: Any
    total_heads: int
    head_dim_l: int
    v_head_dim: int | None
    query_head_dim: int
    output_dtype: torch.dtype
    query_dtype: torch.dtype
    use_a2a: bool
    has_b12x: bool = False
    b12x_max_batch_size: int = 0
    has_v_first_int8: bool = False
    v_first_int8_max_tokens: int = 0
    ag_rs_v_up_proj: StrategyCurve[AgRsVUpProjStrategy] | None = None
    ag_rs_v_up_proj_no_b12x: StrategyCurve[AgRsVUpProjStrategy] | None = None
    a2a_v_up_proj: StrategyCurve[A2AVUpProjStrategy] | None = None
    b12x_combine: StrategyCurve[bool] | None = None
    b12x_query_gather: StrategyCurve[bool] | None = None

    @property
    def calibrated(self) -> bool:
        return any(
            c is not None
            for c in (
                self.ag_rs_v_up_proj,
                self.a2a_v_up_proj,
                self.b12x_combine,
                self.b12x_query_gather,
            )
        )

    def select_ag_rs_v_up_proj(
        self, num_tokens: int, *, allow_b12x: bool = True
    ) -> AgRsVUpProjStrategy:
        can_b12x = (
            allow_b12x and self.has_b12x and 0 < num_tokens <= self.b12x_max_batch_size
        )
        can_v_first_int8 = (
            self.has_v_first_int8
            and envs.VLLM_DCP_V_FIRST_INT8_RS
            and not envs.VLLM_BATCH_INVARIANT
            and 0 < num_tokens <= self.v_first_int8_max_tokens
        )
        if self.ag_rs_v_up_proj is not None:
            choice: AgRsVUpProjStrategy | None = None
            if can_b12x:
                choice = self.ag_rs_v_up_proj.lookup(num_tokens)
            elif self.ag_rs_v_up_proj_no_b12x is not None:
                choice = self.ag_rs_v_up_proj_no_b12x.lookup(num_tokens)
            if choice is not None:
                if choice == "ag_rs_v_first_int8" and not can_v_first_int8:
                    return "ag_rs_v_first"
                return choice
        return default_ag_rs_v_up_proj_strategy(
            num_tokens=num_tokens,
            world_size=self.group.world_size,
            total_heads=self.total_heads,
            head_dim_l=self.head_dim_l,
            v_head_dim=self.v_head_dim or 0,
            dtype=self.output_dtype,
            group=self.group,
            has_b12x=can_b12x,
            has_v_first_int8=can_v_first_int8,
        )

    def select_a2a_v_up_proj(self, num_tokens: int) -> A2AVUpProjStrategy:
        if self.a2a_v_up_proj is not None:
            return self.a2a_v_up_proj.lookup(num_tokens)
        return default_a2a_v_up_proj_strategy(
            num_tokens=num_tokens,
            head_dim_l=self.head_dim_l,
            v_head_dim=self.v_head_dim or 0,
        )

    def should_use_b12x_combine(self, num_tokens: int) -> bool:
        if not self.has_b12x or not (0 < num_tokens <= self.b12x_max_batch_size):
            return False
        if self.b12x_combine is not None:
            return self.b12x_combine.lookup(num_tokens)
        if self.use_a2a:
            return True
        h_local = self.total_heads // max(self.group.world_size, 1)
        return not default_pcie_ipc_midband_active(
            group=self.group,
            num_tokens=num_tokens,
            width=h_local * self.head_dim_l,
            dtype=self.output_dtype,
            rs=True,
        )

    def should_use_b12x_query_gather(
        self, num_tokens: int, query_dtype: torch.dtype | None = None
    ) -> bool:
        if not self.has_b12x or not (0 < num_tokens <= self.b12x_max_batch_size):
            return False
        if self.b12x_query_gather is not None:
            return self.b12x_query_gather.lookup(num_tokens)
        if self.use_a2a:
            return True
        h_local = self.total_heads // max(self.group.world_size, 1)
        return not default_pcie_ipc_midband_active(
            group=self.group,
            num_tokens=num_tokens,
            width=h_local * self.query_head_dim,
            dtype=self.query_dtype if query_dtype is None else query_dtype,
            rs=False,
        )

    def apply_calibrated(self, payload: dict[str, Any]) -> bool:
        ag_rs = _parse_curve(
            payload.get("ag_rs_v_up_proj"), lambda v: v in _VALID_AG_RS
        )
        ag_rs_nb = _parse_curve(
            payload.get("ag_rs_v_up_proj_no_b12x"),
            lambda v: v in _VALID_AG_RS_NO_B12X,
        )
        a2a = _parse_curve(payload.get("a2a_v_up_proj"), lambda v: v in _VALID_A2A)
        b12x_c = _parse_curve(
            payload.get("b12x_combine"), lambda v: isinstance(v, bool)
        )
        b12x_q = _parse_curve(
            payload.get("b12x_query_gather"), lambda v: isinstance(v, bool)
        )
        if all(c is None for c in (ag_rs, a2a, b12x_c, b12x_q)):
            return False
        self.ag_rs_v_up_proj = ag_rs
        self.ag_rs_v_up_proj_no_b12x = ag_rs_nb
        self.a2a_v_up_proj = a2a
        self.b12x_combine = b12x_c
        self.b12x_query_gather = b12x_q
        return True

    def to_cache_payload(self) -> dict[str, Any]:
        fields = (
            ("ag_rs_v_up_proj", self.ag_rs_v_up_proj),
            ("ag_rs_v_up_proj_no_b12x", self.ag_rs_v_up_proj_no_b12x),
            ("a2a_v_up_proj", self.a2a_v_up_proj),
            ("b12x_combine", self.b12x_combine),
            ("b12x_query_gather", self.b12x_query_gather),
        )
        return {k: c.to_list() for k, c in fields if c is not None}
