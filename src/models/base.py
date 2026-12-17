"""The model interface: messages in, one completion out.

The harness holds a :class:`Model` and never inspects which concrete model it is, so
the controllable :class:`~src.models.stub.StubModel` and the optional local GGUF are
fully interchangeable. That interchangeability is the whole point: the arena changes
the harness around a fixed model, so the model must be a plain black box.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

Role = str  # one of: "system", "user", "assistant"

# Shared transcript vocabulary. The loop writes these prefixes and the stub reads
# them to reconstruct its progress from the messages alone (so it stays stateless).
TASK_ID_PREFIX = "[task_id="
OBSERVATION_PREFIX = "Observation:"
PARSE_FEEDBACK = "Could not parse your action:"
TOOL_ERROR_FEEDBACK = "Tool error:"
VERIFY_FEEDBACK = "Verification failed:"
LOOP_FEEDBACK = "Warning: repeated action,"
FEEDBACK_PREFIXES = (PARSE_FEEDBACK, TOOL_ERROR_FEEDBACK, VERIFY_FEEDBACK, LOOP_FEEDBACK)


@dataclass(frozen=True)
class Message:
    """One turn of the transcript."""

    role: Role
    content: str


class Model(ABC):
    """A text model: a list of messages becomes the next assistant turn."""

    @abstractmethod
    def complete(self, messages: list[Message]) -> str:
        """Return the assistant's next turn as raw text."""
        raise NotImplementedError
