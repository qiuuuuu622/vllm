# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dev-only in-process hot-reload HTTP endpoint (`/dev/hot_reload`).

Registered only when `VLLM_SERVER_DEV_MODE=1`. Updates environment variables,
clears cached `vllm.envs` entries, reloads allowlisted Python modules
(`vllm.*`, `flashinfer.*`, `humming.*`), and optionally recaptures CUDA graphs
across all DP EngineCore processes and GPU workers without restarting.
"""

from __future__ import annotations

import json
import time
from http import HTTPStatus
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from vllm.engine.protocol import EngineClient
from vllm.logger import init_logger
from vllm.v1.worker.hot_reload import (
    normalize_hot_reload_args,
    validate_hot_reload_env_updates,
)

logger = init_logger(__name__)

router = APIRouter()


def engine_client(request: Request) -> EngineClient:
    return request.app.state.engine_client


def _flatten_dp_results(raw_results: list[Any]) -> list[dict[str, Any]]:
    flattened: list[dict[str, Any]] = []
    for item in raw_results:
        if isinstance(item, list):
            for sub in item:
                if isinstance(sub, dict):
                    flattened.append(sub)
        elif isinstance(item, dict):
            flattened.append(item)
    return flattened


@router.post("/dev/hot_reload")
async def dev_hot_reload(raw_request: Request) -> JSONResponse:
    """Apply live env updates, module reloads, and optional CUDA graph
    recapture across EngineCore(s) and all worker ranks."""
    try:
        body = await raw_request.json()
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"JSON decode error: {exc}",
        ) from exc

    if not isinstance(body, dict):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail="Request body must be a JSON object",
        )

    timeout = body.get("timeout")
    if timeout is not None and (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or timeout <= 0
    ):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail="timeout must be a positive number or null",
        )

    try:
        norm_env, norm_mods, norm_recapture, norm_modes = (
            normalize_hot_reload_args(
                env_updates=body.get("env_updates"),
                reload_modules=body.get("reload_modules"),
                recapture_cudagraphs=body.get("recapture_cudagraphs", False),
                recapture_modes=body.get("recapture_modes"),
            )
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=str(exc),
        ) from exc

    env_error = validate_hot_reload_env_updates(norm_env)
    if env_error is not None:
        return JSONResponse(
            status_code=HTTPStatus.BAD_REQUEST.value,
            content={
                "ok": False,
                "status": "error",
                "error": env_error,
                "detail": env_error,
            },
        )

    rpc_kwargs: dict[str, Any] = {
        "env_updates": norm_env,
        "reload_modules": norm_mods,
        "recapture_cudagraphs": norm_recapture,
        "recapture_modes": norm_modes,
    }

    t0 = time.perf_counter()
    client = engine_client(raw_request)
    engine_core = getattr(client, "engine_core", None)
    call_all = getattr(engine_core, "call_utility_all_async", None)
    if callable(call_all):
        raw = await call_all(
            "collective_rpc",
            "hot_reload_tune",
            float(timeout) if timeout is not None else None,
            (),
            rpc_kwargs,
        )
    else:
        raw = await client.collective_rpc(
            method="hot_reload_tune",
            timeout=float(timeout) if timeout is not None else None,
            args=(),
            kwargs=rpc_kwargs,
        )
    elapsed_s = time.perf_counter() - t0

    dp_results = _flatten_dp_results(list(raw or []))
    all_rank_results: list[dict[str, Any]] = []
    for dp_entry in dp_results:
        dp_rank = dp_entry.get("dp_rank", 0)
        for rank_res in dp_entry.get("rank_results", []):
            if isinstance(rank_res, dict):
                all_rank_results.append({"dp_rank": dp_rank, **rank_res})

    ok = bool(dp_results) and all(
        bool(dp_entry.get("ok", False)) for dp_entry in dp_results
    )
    recaptured = any(
        bool(dp_entry.get("recaptured_cudagraphs", False))
        for dp_entry in dp_results
    )
    envs_cache_cleared = any(
        bool(dp_entry.get("envs_cache_cleared", False))
        for dp_entry in dp_results
    )

    response: dict[str, Any] = {
        "ok": ok,
        "status": "ok" if ok else "error",
        "elapsed_s": round(elapsed_s, 4),
        "elapsed_ms": round(elapsed_s * 1000.0, 2),
        "applied_env": norm_env,
        "envs_cache_cleared": envs_cache_cleared,
        "reloaded_modules": norm_mods,
        "recaptured_cudagraphs": recaptured,
        "recapture_modes": norm_modes,
        "rank_results": all_rank_results,
        "dp_results": dp_results,
    }
    if len(dp_results) == 1:
        response["phase_elapsed_s"] = dp_results[0].get("phase_elapsed_s", {})
        response["phase_elapsed_ms"] = dp_results[0].get("phase_elapsed_ms", {})
        response["engine_core"] = dp_results[0].get("engine_core")
    if not ok:
        first_err = next(
            (d["error"] for d in dp_results if isinstance(d, dict) and d.get("error")),
            None,
        )
        if first_err:
            response["error"] = first_err

    return JSONResponse(content=response)


def attach_router(app: FastAPI) -> None:
    app.include_router(router)
