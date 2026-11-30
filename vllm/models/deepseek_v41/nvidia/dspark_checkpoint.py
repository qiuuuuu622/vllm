# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING

import regex as re

if TYPE_CHECKING:
    from vllm.config import VllmConfig

_MTP_WEIGHT = re.compile(r"mtp\.(\d+)\.(.*)")


def remap_dspark_weight_name(name: str) -> str | None:
    """Map a draft checkpoint key to its parameter path."""
    if name.startswith("context_wkv_proj."):
        return f"model.{name}"
    match = _MTP_WEIGHT.match(name)
    if match is None:
        return None
    stage = int(match.group(1))
    rest = match.group(2)
    if rest.startswith("markov_head.embed."):
        return "model.markov_head.markov_w1." + rest.removeprefix("markov_head.embed.")
    if rest.startswith("markov_head.head."):
        return "model.markov_head.markov_w2." + rest.removeprefix("markov_head.head.")
    if rest.startswith(
        ("main_proj.", "main_norm.", "norm.", "markov_head.", "confidence_head.")
    ):
        return f"model.{rest}"
    return f"model.layers.{stage}.{rest}"


def is_dspark_checkpoint_weight(name: str) -> bool:
    return remap_dspark_weight_name(name) is not None


def shared_dspark_checkpoint(config: "VllmConfig") -> str | None:
    spec = config.speculative_config
    if spec is None or not spec.use_dspark() or spec.draft_model_config is None:
        return None
    target = config.model_config
    draft = spec.draft_model_config
    path = target.model_weights or target.model
    if (
        draft.model_weights or draft.model
    ) == path and draft.revision == target.revision:
        return path
    return None
