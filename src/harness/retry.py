"""Error-feedback retries: turn a transient failure into a correction, bounded.

When an action cannot be parsed, a tool errors, a result fails verification, or the agent
spins, the loop feeds the specific error back and lets the model try again, up to
``max_retries`` times. The feedback messages use the shared transcript vocabulary so the
stub reads them as a fresh attempt. Bounded always: there is no unbounded retry loop.
"""

from __future__ import annotations

from src.models.base import (
    PARSE_FEEDBACK,
    TOOL_ERROR_FEEDBACK,
    VERIFY_FEEDBACK,
    Message,
)


def parse_feedback(error: str | None) -> Message:
    return Message(
        "user",
        f"{PARSE_FEEDBACK} {error}. Re-emit exactly one valid Action with a JSON Action "
        "Input, or a Final Answer.",
    )


def tool_error_feedback(tool: str | None, error: str) -> Message:
    return Message("user", f"{TOOL_ERROR_FEEDBACK} {tool} failed: {error}. Try again.")


def verify_feedback(reason: str) -> Message:
    return Message(
        "user",
        f"{VERIFY_FEEDBACK} {reason}. Do not guess; use a tool and ground your answer.",
    )
