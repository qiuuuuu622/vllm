# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM120 b12x rowwise-MXFP8 BMM support for absorbed MLA kv_b_proj weights."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.b12x import get_b12x_gemm, reuse_packed_weight_storage

logger = init_logger(__name__)

_BMM_MXFP8_SPEC = {
    "a_dtype": "bfloat16",
    "b_dtype": "float8_e4m3fn",
    "sf_dtype": "float8_e8m0fnu",
    "c_dtype": "bfloat16",
    "sf_vec_size": 32,
}
_B_MAJOR_TO_INT = {"k": 0, "n": 1}
_DEFAULT_MAX_ROWS = 65536


@dataclass(frozen=True, slots=True)
class _PreparedBmmEntry:
    session: Any
    result: Any
    plan: Any
    max_rows: int


_BMM_PLAN_CACHE: dict[tuple[int, int, int, int, str], _PreparedBmmEntry] = {}


def _normalize_device(device: torch.device) -> tuple[torch.device, int]:
    idx = (
        int(device.index)
        if device.index is not None
        else int(torch.accelerator.current_device_index())
    )
    return (torch.device("cuda", idx) if device.type == "cuda" else device), idx


def _get_or_prepare_bmm_plan(
    *,
    device: torch.device,
    batch: int,
    in_features: int,
    out_features: int,
    b_major: Literal["n", "k"],
    min_max_rows: int = _DEFAULT_MAX_ROWS,
) -> Any:
    dev, dev_idx = _normalize_device(device)
    target_max_rows = max(_DEFAULT_MAX_ROWS, int(min_max_rows))
    key = (dev_idx, int(batch), int(in_features), int(out_features), b_major)
    cached = _BMM_PLAN_CACHE.get(key)
    if cached is not None and cached.max_rows >= target_max_rows:
        return cached.plan

    gemm = get_b12x_gemm()
    if gemm is None:
        raise RuntimeError("b12x.gemm is unavailable")

    from b12x.gemm._bmm._tuning import BmmQuery
    from b12x.preparation import PreparationSession, PreparedCall

    query = BmmQuery(
        batch=int(batch),
        max_rows=target_max_rows,
        in_features=int(in_features),
        out_features=int(out_features),
        b_major=b_major,
        sf_axis=b_major,
    )
    plan = gemm.plan_bmm(query)

    def _make_prepare_call(state: Any) -> Any:
        pr, pc = (
            (in_features, out_features)
            if b_major == "n"
            else (out_features, in_features)
        )
        rhs = (
            torch.zeros((batch, pr, pc), dtype=torch.float8_e4m3fn, device=dev),
            torch.full((batch, pr, pc // 32), 127, dtype=torch.uint8, device=dev).view(
                torch.float8_e8m0fnu
            ),
        )
        l1 = torch.zeros((batch, 1, in_features), dtype=torch.bfloat16, device=dev)
        o1 = torch.empty((batch, 1, out_features), dtype=torch.bfloat16, device=dev)
        l32 = torch.zeros((batch, 32, in_features), dtype=torch.bfloat16, device=dev)
        o32 = torch.empty((batch, 32, out_features), dtype=torch.bfloat16, device=dev)

        def _prime() -> None:
            state.run(l1, rhs, o1, b_major=b_major, sf_axis=b_major)
            state.run(l32, rhs, o32, b_major=b_major, sf_axis=b_major)

        return PreparedCall(run=_prime)

    request = plan.request(
        name=f"mla_bmm_{b_major}_b{batch}_k{in_features}_n{out_features}",
        prepare_call=_make_prepare_call,
    )
    session = PreparationSession(device=dev, autotune=False)
    result = session.prepare((request,))
    _BMM_PLAN_CACHE[key] = _PreparedBmmEntry(session, result, plan, target_max_rows)
    logger.info_once(
        "Prepared b12x MXFP8 MLA BMM plan: b_major=%s batch=%d K=%d N=%d max_rows=%d",
        b_major,
        batch,
        in_features,
        out_features,
        target_max_rows,
    )
    return plan


@dataclass(slots=True)
class B12xMxfp8BmmWeight:
    """Packed rowwise-MXFP8 weight paired with its prepared b12x BMM plan."""

    values: torch.Tensor
    scales: torch.Tensor
    b_major: Literal["n", "k"]
    b_major_int: int
    batch: int
    in_features: int
    out_features: int
    plan_handle: int

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.batch, self.in_features, self.out_features)

    @property
    def device(self) -> torch.device:
        return self.values.device

    def slice_batch(self, start: int, end: int) -> B12xMxfp8BmmWeight:
        sub_batch = int(end) - int(start)
        if sub_batch == self.batch and start == 0:
            return self
        plan = _get_or_prepare_bmm_plan(
            device=self.values.device,
            batch=sub_batch,
            in_features=self.in_features,
            out_features=self.out_features,
            b_major=self.b_major,
        )
        return B12xMxfp8BmmWeight(
            self.values[start:end],
            self.scales[start:end],
            self.b_major,
            self.b_major_int,
            sub_batch,
            self.in_features,
            self.out_features,
            int(plan.handle),
        )


def can_use_b12x_mla_mxfp8_bmm(
    *,
    device: torch.device,
    act_dtype: torch.dtype,
    num_heads: int,
    qk_nope_head_dim: int,
    kv_lora_rank: int,
    v_head_dim: int,
    q_pad_num_heads: int | None,
    dcp_world_size: int = 1,
    dcp_q_replicate: bool = False,
    has_dcp_v_up_proj: bool = False,
    min_max_rows: int = _DEFAULT_MAX_ROWS,
) -> bool:
    """Return whether b12x SM120 MXFP8 BMM is enabled and qualified."""
    if not envs.VLLM_MLA_KV_B_PROJ_MXFP8:
        return False
    if (
        not current_platform.is_cuda()
        or not current_platform.is_device_capability_family(120)
        or device.type != "cuda"
        or act_dtype != torch.bfloat16
        or q_pad_num_heads is not None
    ):
        return False
    gemm = get_b12x_gemm()
    if (
        gemm is None
        or not hasattr(gemm, "is_bmm_supported")
        or not hasattr(gemm, "can_implement_bmm")
        or not hasattr(gemm, "quantize_bmm_mxfp8_weight")
        or not gemm.is_bmm_supported(device)
    ):
        logger.warning_once(
            "VLLM_MLA_KV_B_PROJ_MXFP8=1 requested, "
            "but b12x.gemm MXFP8 BMM is unavailable on %s; using BF16.",
            device,
        )
        return False

    max_m = max(_DEFAULT_MAX_ROWS, int(min_max_rows))
    h, nope_dim = int(num_heads), int(qk_nope_head_dim)
    latent_dim, v_dim = int(kv_lora_rank), int(v_head_dim)
    checks: list[tuple[str, int, int, int, Literal["n", "k"]]] = [
        ("W_UK", h, nope_dim, latent_dim, "n"),
        ("W_UV", h, latent_dim, v_dim, "k"),
    ]
    if dcp_q_replicate and dcp_world_size > 1:
        checks.append(("W_UK_dcp", h * int(dcp_world_size), nope_dim, latent_dim, "n"))
    if has_dcp_v_up_proj and dcp_world_size > 1:
        checks.append(("W_UV_dcp", h * int(dcp_world_size), latent_dim, v_dim, "k"))
    for label, b, k, n, major in checks:
        if not gemm.can_implement_bmm(
            batch=b,
            max_m=max_m,
            n=n,
            k=k,
            b_major=major,
            sf_axis=major,
            device=device,
            **_BMM_MXFP8_SPEC,
        ):
            logger.warning_once(
                "VLLM_MLA_KV_B_PROJ_MXFP8=1 skipped for %s (B=%d K=%d N=%d); "
                "using BF16.",
                label,
                b,
                k,
                n,
            )
            return False
    return True


@torch.no_grad()
def pack_and_store_mla_mxfp8_weight(
    module: torch.nn.Module,
    *,
    local_attr: str,
    dcp_attr: str,
    weight_bf16: torch.Tensor,
    b_major: Literal["n", "k"],
    dcp_group: Any | None = None,
    min_max_rows: int = _DEFAULT_MAX_ROWS,
) -> None:
    """Quantize logical `[H_local, K, N]` BF16 weight and attach MXFP8 storage."""
    gemm = get_b12x_gemm()
    assert gemm is not None
    h_local, k, n = map(int, weight_bf16.shape)
    major_int = _B_MAJOR_TO_INT[b_major]
    local_vals, local_scales = gemm.quantize_bmm_mxfp8_weight(
        weight_bf16, b_major=b_major
    )
    device = local_vals.device
    local_plan = _get_or_prepare_bmm_plan(
        device=device,
        batch=h_local,
        in_features=k,
        out_features=n,
        b_major=b_major,
        min_max_rows=min_max_rows,
    )

    if dcp_group is not None:
        dcp_vals = (
            dcp_group.all_gather(local_vals.view(torch.uint8).contiguous(), dim=0)
            .contiguous()
            .view(torch.float8_e4m3fn)
        )
        dcp_scales = (
            dcp_group.all_gather(local_scales.view(torch.uint8).contiguous(), dim=0)
            .contiguous()
            .view(torch.float8_e8m0fnu)
        )
        h_dcp = int(dcp_vals.shape[0])
        dcp_plan = _get_or_prepare_bmm_plan(
            device=device,
            batch=h_dcp,
            in_features=k,
            out_features=n,
            b_major=b_major,
            min_max_rows=min_max_rows,
        )
        stored_dcp = reuse_packed_weight_storage(
            getattr(module, dcp_attr, None),
            B12xMxfp8BmmWeight(
                dcp_vals,
                dcp_scales,
                b_major,
                major_int,
                h_dcp,
                k,
                n,
                int(dcp_plan.handle),
            ),
        )
        setattr(module, dcp_attr, stored_dcp)
        rank = int(dcp_group.rank_in_group)
        s_vals = stored_dcp.values[rank * h_local : (rank + 1) * h_local]
        s_scales = stored_dcp.scales[rank * h_local : (rank + 1) * h_local]
        cur = getattr(module, local_attr, None)
        if not (
            isinstance(cur, B12xMxfp8BmmWeight)
            and cur.values.data_ptr() == s_vals.data_ptr()
            and cur.scales.data_ptr() == s_scales.data_ptr()
            and cur.batch == h_local
            and cur.plan_handle == int(local_plan.handle)
        ):
            setattr(
                module,
                local_attr,
                B12xMxfp8BmmWeight(
                    s_vals,
                    s_scales,
                    b_major,
                    major_int,
                    h_local,
                    k,
                    n,
                    int(local_plan.handle),
                ),
            )
        return

    stored = reuse_packed_weight_storage(
        getattr(module, local_attr, None),
        B12xMxfp8BmmWeight(
            local_vals,
            local_scales,
            b_major,
            major_int,
            h_local,
            k,
            n,
            int(local_plan.handle),
        ),
    )
    setattr(module, local_attr, stored)
    setattr(module, dcp_attr, None)


def slice_mla_bmm_weight(
    weight: torch.Tensor | B12xMxfp8BmmWeight, start: int, end: int
) -> torch.Tensor | B12xMxfp8BmmWeight:
    if isinstance(weight, B12xMxfp8BmmWeight):
        return weight.slice_batch(start, end)
    return weight[start:end]


def mla_bmm(
    lhs: torch.Tensor,
    weight: torch.Tensor | B12xMxfp8BmmWeight,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute `lhs @ weight` via b12x MXFP8 BMM or `torch.bmm`."""
    if isinstance(weight, B12xMxfp8BmmWeight):
        if out is None:
            out = lhs.new_empty((lhs.shape[0], lhs.shape[1], weight.out_features))
        if not torch.compiler.is_compiling() and lhs.shape[1] == 0:
            return out
        torch.ops.b12x.bmm_mxfp8(
            lhs,
            weight.values,
            weight.scales,
            out,
            weight.b_major_int,
            weight.plan_handle,
            None,
        )
        return out
    return torch.bmm(lhs, weight) if out is None else torch.bmm(lhs, weight, out=out)


def clear_b12x_mla_bmm_plan_cache() -> None:
    """Close and clear cached prepared b12x MLA BMM plans."""
    for entry in _BMM_PLAN_CACHE.values():
        entry.result.close()
        entry.session.close()
    _BMM_PLAN_CACHE.clear()
