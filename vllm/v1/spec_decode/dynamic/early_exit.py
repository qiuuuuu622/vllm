# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Draft confidence early-exit helpers for autoregressive speculation loops."""

from typing import Literal

import torch


def compute_draft_max_probs(logits: torch.Tensor) -> torch.Tensor:
    """Compute per-row maximum softmax probability in float32 without
    materializing the full softmax tensor. Non-finite rows map to 0.0."""
    if logits.numel() == 0:
        return logits.new_empty(logits.shape[:-1], dtype=torch.float32)
    logits_f32 = logits.float()
    max_logits = logits_f32.amax(dim=-1)
    lse = torch.logsumexp(logits_f32, dim=-1)
    probs = torch.exp(max_logits - lse)
    return torch.where(torch.isfinite(probs), probs, torch.zeros_like(probs))


def compute_draft_top1_margin(logits: torch.Tensor) -> torch.Tensor:
    """Compute per-row probability margin between the top-1 and top-2 tokens."""
    if logits.numel() == 0:
        return logits.new_empty(logits.shape[:-1], dtype=torch.float32)
    if logits.shape[-1] < 2:
        return compute_draft_max_probs(logits)
    logits_f32 = logits.float()
    top2 = torch.topk(logits_f32, k=2, dim=-1).values
    lse = torch.logsumexp(logits_f32, dim=-1)
    margin = torch.exp(top2[..., 0] - lse) - torch.exp(top2[..., 1] - lse)
    return torch.where(
        torch.isfinite(margin),
        margin.clamp(min=0.0, max=1.0),
        torch.zeros_like(margin),
    )


def should_early_exit_draft_step(
    confidences: torch.Tensor,
    threshold: float,
    *,
    completed_steps: int,
    min_steps: int = 1,
    reduce: Literal["mean", "max"] = "mean",
) -> bool:
    """Determine whether remaining autoregressive draft steps should stop."""
    if completed_steps < min_steps or confidences.numel() == 0:
        return False
    score = confidences.max().item() if reduce == "max" else confidences.mean().item()
    return score < threshold
