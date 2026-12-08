# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM120 b12x rowwise-MXFP8 BMM support for absorbed MLA kv_b_proj weights."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.b12x import get_b12x_gemm, reuse_packed_weight_storage
from vllm.v1.attention.ops.rocm_mla_bmm import maybe_rocm_mla_bmm

logger = init_logger(__name__)

_BMM_PREPARED_CACHE: dict[tuple[int, int, int, int, str], Any] = {}


def _normalize_device(device: torch.device) -> tuple[torch.device, int]:
    idx = (
        int(device.index)
        if device.index is not None
        else int(torch.accelerator.current_device_index())
    )
    return (torch.device("cuda", idx) if device.type == "cuda" else device), idx


def _get_or_prepare_bmm(
    *,
    device: torch.device,
    batch: int,
    in_features: int,
    out_features: int,
    b_major: Literal["n", "k"],
) -> Any:
    dev, dev_idx = _normalize_device(device)
    key = (dev_idx, int(batch), int(in_features), int(out_features), b_major)
    cached = _BMM_PREPARED_CACHE.get(key)
    if cached is not None:
        return cached

    gemm = get_b12x_gemm()
    if gemm is None:
        raise RuntimeError("b12x.gemm is unavailable")

    prepared = gemm.prepare_bmm(
        batch=int(batch),
        in_features=int(in_features),
        out_features=int(out_features),
        b_major=b_major,
        device=dev,
    )
    _BMM_PREPARED_CACHE[key] = prepared
    logger.info_once(
        "Prepared b12x MXFP8 MLA BMM: b_major=%s batch=%d K=%d N=%d",
        b_major,
        batch,
        in_features,
        out_features,
    )
    return prepared


@dataclass(slots=True)
class B12xMxfp8BmmWeight:
    """Packed rowwise-MXFP8 weight paired with its prepared b12x BMM handle."""

    values: torch.Tensor
    scales: torch.Tensor
    prepared: Any

    @property
    def b_major(self) -> Literal["n", "k"]:
        return self.prepared.b_major

    @property
    def batch(self) -> int:
        return int(self.prepared.batch)

    @property
    def in_features(self) -> int:
        return int(self.prepared.in_features)

    @property
    def out_features(self) -> int:
        return int(self.prepared.out_features)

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
        prepared = _get_or_prepare_bmm(
            device=self.values.device,
            batch=sub_batch,
            in_features=self.in_features,
            out_features=self.out_features,
            b_major=self.b_major,
        )
        return B12xMxfp8BmmWeight(
            self.values[start:end],
            self.scales[start:end],
            prepared,
        )


def can_use_b12x_mla_mxfp8_bmm(
    *,
    enabled: bool,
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
) -> bool:
    """Return whether b12x SM120 MXFP8 BMM is enabled and qualified."""
    if not enabled:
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
        or not hasattr(gemm, "prepare_bmm")
        or not hasattr(gemm, "can_implement_bmm")
        or not hasattr(gemm, "quantize_bmm_mxfp8_weight")
        or not gemm.is_bmm_supported(device)
    ):
        logger.warning_once(
            "KernelConfig.mla_kv_b_proj_mxfp8=True requested, "
            "but b12x.gemm MXFP8 BMM is unavailable on %s; using BF16.",
            device,
        )
        return False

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
        if not gemm.can_implement_bmm(batch=b, n=n, k=k, b_major=major, device=device):
            logger.warning_once(
                "KernelConfig.mla_kv_b_proj_mxfp8=True skipped for %s "
                "(B=%d K=%d N=%d); using BF16.",
                label,
                b,
                k,
                n,
            )
            return False
    return True


def _mla_mxfp8_buffer_names(attr: str) -> tuple[str, str]:
    return f"_{attr}_values", f"_{attr}_scales"


def _register_mla_mxfp8_buffers(
    module: torch.nn.Module,
    attr: str,
    weight: B12xMxfp8BmmWeight | None,
) -> None:
    values_name, scales_name = _mla_mxfp8_buffer_names(attr)
    if weight is None:
        module._buffers.pop(values_name, None)
        module._buffers.pop(scales_name, None)
        return
    module.register_buffer(values_name, weight.values, persistent=False)
    module.register_buffer(scales_name, weight.scales, persistent=False)


@torch.no_grad()
def pack_and_store_mla_mxfp8_weight(
    module: torch.nn.Module,
    *,
    local_attr: str,
    dcp_attr: str,
    weight_bf16: torch.Tensor,
    b_major: Literal["n", "k"],
    dcp_group: Any | None = None,
) -> None:
    """Quantize logical `[H_local, K, N]` BF16 weight and attach MXFP8 storage."""
    gemm = get_b12x_gemm()
    assert gemm is not None
    h_local, k, n = map(int, weight_bf16.shape)
    local_vals, local_scales = gemm.quantize_bmm_mxfp8_weight(
        weight_bf16, b_major=b_major
    )
    device = local_vals.device
    local_prep = _get_or_prepare_bmm(
        device=device, batch=h_local, in_features=k, out_features=n, b_major=b_major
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
        dcp_prep = _get_or_prepare_bmm(
            device=device, batch=h_dcp, in_features=k, out_features=n, b_major=b_major
        )
        stored_dcp = reuse_packed_weight_storage(
            getattr(module, dcp_attr, None),
            B12xMxfp8BmmWeight(dcp_vals, dcp_scales, dcp_prep),
        )
        setattr(module, dcp_attr, stored_dcp)
        _register_mla_mxfp8_buffers(module, dcp_attr, stored_dcp)
        _register_mla_mxfp8_buffers(module, local_attr, None)
        rank = int(dcp_group.rank_in_group)
        s_vals = stored_dcp.values[rank * h_local : (rank + 1) * h_local]
        s_scales = stored_dcp.scales[rank * h_local : (rank + 1) * h_local]
        cur = getattr(module, local_attr, None)
        if not (
            isinstance(cur, B12xMxfp8BmmWeight)
            and cur.values.data_ptr() == s_vals.data_ptr()
            and cur.scales.data_ptr() == s_scales.data_ptr()
            and cur.prepared == local_prep
        ):
            setattr(
                module,
                local_attr,
                B12xMxfp8BmmWeight(s_vals, s_scales, local_prep),
            )
        return

    stored = reuse_packed_weight_storage(
        getattr(module, local_attr, None),
        B12xMxfp8BmmWeight(local_vals, local_scales, local_prep),
    )
    setattr(module, local_attr, stored)
    setattr(module, dcp_attr, None)
    _register_mla_mxfp8_buffers(module, local_attr, stored)
    _register_mla_mxfp8_buffers(module, dcp_attr, None)


def restore_mla_mxfp8_weight(
    module: torch.nn.Module,
    *,
    local_attr: str,
    dcp_attr: str,
    batch: int,
    in_features: int,
    out_features: int,
    b_major: Literal["n", "k"],
    dcp_group: Any | None = None,
) -> bool:
    """Rebuild `B12xMxfp8BmmWeight` wrappers from pre-processed buffers exported
    by a weight cache daemon, without re-quantizing or running collectives."""
    if dcp_group is not None:
        values_name, scales_name = _mla_mxfp8_buffer_names(dcp_attr)
        dcp_vals = module._buffers.get(values_name)
        dcp_scales = module._buffers.get(scales_name)
        if dcp_vals is None or dcp_scales is None:
            return False
        device = dcp_vals.device
        h_dcp = int(dcp_vals.shape[0])
        dcp_prep = _get_or_prepare_bmm(
            device=device,
            batch=h_dcp,
            in_features=in_features,
            out_features=out_features,
            b_major=b_major,
        )
        local_prep = _get_or_prepare_bmm(
            device=device,
            batch=batch,
            in_features=in_features,
            out_features=out_features,
            b_major=b_major,
        )
        setattr(module, dcp_attr, B12xMxfp8BmmWeight(dcp_vals, dcp_scales, dcp_prep))
        rank = int(dcp_group.rank_in_group)
        setattr(
            module,
            local_attr,
            B12xMxfp8BmmWeight(
                dcp_vals[rank * batch : (rank + 1) * batch],
                dcp_scales[rank * batch : (rank + 1) * batch],
                local_prep,
            ),
        )
        return True

    values_name, scales_name = _mla_mxfp8_buffer_names(local_attr)
    local_vals = module._buffers.get(values_name)
    local_scales = module._buffers.get(scales_name)
    if local_vals is None or local_scales is None:
        return False
    local_prep = _get_or_prepare_bmm(
        device=local_vals.device,
        batch=batch,
        in_features=in_features,
        out_features=out_features,
        b_major=b_major,
    )
    setattr(
        module, local_attr, B12xMxfp8BmmWeight(local_vals, local_scales, local_prep)
    )
    setattr(module, dcp_attr, None)
    return True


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
    """Execute `lhs @ weight` via b12x MXFP8 BMM, gfx950 Triton W_UV BMM, or
    `torch.bmm`."""
    if isinstance(weight, B12xMxfp8BmmWeight):
        if out is None:
            out = lhs.new_empty((lhs.shape[0], lhs.shape[1], weight.out_features))
        if not torch.compiler.is_compiling() and lhs.shape[1] == 0:
            return out
        return weight.prepared.run(lhs, (weight.values, weight.scales), out)
    if not torch.compiler.is_compiling():
        rocm_out = maybe_rocm_mla_bmm(lhs, weight, out=out)
        if rocm_out is not None:
            return rocm_out
    return torch.bmm(lhs, weight) if out is None else torch.bmm(lhs, weight, out=out)


def clear_b12x_mla_bmm_plan_cache() -> None:
    """Close and clear cached prepared b12x MLA BMM handles."""
    for prepared in _BMM_PREPARED_CACHE.values():
        prepared.close()
    _BMM_PREPARED_CACHE.clear()
