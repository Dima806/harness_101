"""Context management: the transcript is a managed resource, not an ever-growing log.

Two moves, both faithful to real harnesses:

* keep bulky tool output OUT of the window: a long observation is replaced by a short
  handle that still carries its salient value, so the model is not buried in prose;
* bound the transcript size: if it is still too large, drop the oldest assistant turns
  (never the system prompt, the task, the observations, or the feedback).

Because the stub's competence decays as the rendered transcript grows (lost in the
middle), shrinking the transcript keeps competence high. That is the measured lift.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.models.base import OBSERVATION_PREFIX, Message
from src.models.stub import extract_number


def transcript_chars(messages: list[Message]) -> int:
    """Total characters the model would be shown."""

    return sum(len(m.content) for m in messages)


@dataclass
class ContextManager:
    """Prepares the transcript the model sees on each step."""

    manage: bool
    max_transcript_chars: int
    tool_output_cap_chars: int

    def _cap_observation(self, content: str) -> str:
        number = extract_number(content)
        summary = f"value={number}" if number is not None else "omitted"
        return f"{OBSERVATION_PREFIX} [tool output stored, {summary}]"

    def _truncate(self, messages: list[Message]) -> list[Message]:
        if transcript_chars(messages) <= self.max_transcript_chars:
            return messages
        # Drop the oldest assistant turns first. Never touch the system prompt, the task,
        # the observations, or the feedback, so the loop's bookkeeping stays intact.
        protected = {0, 1}  # system prompt and the task
        result = list(messages)
        for index, message in enumerate(messages):
            if transcript_chars(result) <= self.max_transcript_chars:
                break
            if index not in protected and message.role == "assistant":
                result[index] = Message("assistant", "[earlier reasoning omitted]")
        return result

    def prepare(self, messages: list[Message]) -> list[Message]:
        """Return the transcript to show the model this step."""

        if not self.manage:
            return messages
        capped: list[Message] = []
        for message in messages:
            if (
                message.content.startswith(OBSERVATION_PREFIX)
                and len(message.content) > self.tool_output_cap_chars
            ):
                capped.append(Message(message.role, self._cap_observation(message.content)))
            else:
                capped.append(message)
        return self._truncate(capped)
