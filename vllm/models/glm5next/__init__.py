# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .common.model import Glm5NextForCausalLM, Glm5NextForConditionalGeneration
    from .common.mtp import Glm5NextMTP


def __getattr__(name: str) -> Any:
    if name in ("Glm5NextForCausalLM", "Glm5NextForConditionalGeneration"):
        from .common import model

        return getattr(model, name)
    if name == "Glm5NextMTP":
        from .common.mtp import Glm5NextMTP

        return Glm5NextMTP
    raise AttributeError(name)


__all__ = [
    "Glm5NextForCausalLM",
    "Glm5NextForConditionalGeneration",
    "Glm5NextMTP",
]
