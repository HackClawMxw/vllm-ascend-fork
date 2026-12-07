# SPDX-License-Identifier: Apache-2.0

from typing import Any


def qwen4_thinking_options(kwargs: dict[str, Any]) -> tuple[bool | None, str | None]:
    """Normalize Qwen4's thinking options for both input and output."""
    thinking = kwargs.get("thinking", kwargs.get("enable_thinking"))
    if thinking is not None and not isinstance(thinking, bool):
        raise ValueError("Qwen4 thinking must be a boolean.")

    effort = kwargs.get("reasoning_effort")
    if effort not in (None, "none", "off", "low", "high", "xhigh"):
        raise ValueError("Qwen4 reasoning_effort must be low, high, xhigh, off, or none.")
    if thinking is False or effort in ("off", "none"):
        return False, "off"
    return thinking, effort
