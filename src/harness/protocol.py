"""The tool-call protocol: read the model's action out of its text, and REPAIR it.

A surprising share of "model failure" is really unparsed or malformed output. This layer
reads a ReAct turn (``Action`` / ``Action Input`` or ``Final Answer``) and, when repair is
on, fixes the common malformations the model produces: code fences around the JSON, prose
trailing the JSON object, and single quotes instead of double. When nothing actionable can
be recovered it returns a clean error the loop can feed back.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

_FENCE = re.compile(r"```[a-zA-Z0-9]*")


@dataclass(frozen=True)
class ParsedAction:
    """The outcome of parsing one assistant turn."""

    kind: str  # "tool", "final", or "error"
    tool: str | None = None
    args: dict[str, object] = field(default_factory=dict)
    final: str | None = None
    error: str | None = None


def _extract_braces(text: str) -> str | None:
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def _repair_blob(blob: str) -> str:
    cleaned = _FENCE.sub("", blob).replace("```", "").strip()
    extracted = _extract_braces(cleaned)
    return extracted if extracted is not None else cleaned


def _load_json_object(blob: str, repair: bool) -> dict[str, object] | None:
    candidate = _repair_blob(blob) if repair else blob.strip()
    for attempt in (candidate, candidate.replace("'", '"')) if repair else (candidate,):
        try:
            loaded = json.loads(attempt)
        except json.JSONDecodeError:
            continue
        if isinstance(loaded, dict):
            return loaded
    return None


def parse_action(text: str, repair: bool) -> ParsedAction:
    """Parse an assistant turn into a tool call, a final answer, or an error."""

    if "Final Answer:" in text:
        tail = text.split("Final Answer:", 1)[1].strip()
        final = tail.splitlines()[0].strip() if tail else ""
        return ParsedAction(kind="final", final=final)

    if "Action:" not in text or "Action Input:" not in text:
        return ParsedAction(kind="error", error="no Action/Action Input or Final Answer found")

    after = text.split("Action:", 1)[1]
    tool_part, blob = after.split("Action Input:", 1)
    tool = tool_part.strip().splitlines()[0].strip() if tool_part.strip() else ""
    if not tool:
        return ParsedAction(kind="error", error="missing tool name after 'Action:'")

    args = _load_json_object(blob, repair)
    if args is None:
        return ParsedAction(kind="error", error="Action Input was not a valid JSON object")
    return ParsedAction(kind="tool", tool=tool, args=args)
