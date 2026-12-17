"""The controllable stub model.

A real agent's model is a black box with some competence and some failure modes. The
stub makes both into knobs so the arena is reproducible and instant with no download.

The stub emits ReAct turns (``Action`` / ``Action Input`` or ``Final Answer``). It is
a PROCEDURE emitter, not an oracle: it knows which tool to call with which arguments
(its "plan"), but it never holds the answer. The answer only ever comes out of a real
tool call, which keeps the no-answer-leak rule intact even for the model itself.

It is fully stateless: on every call it reconstructs its progress from the messages, so
the same transcript always yields the same turn. ``competence`` is P(emit the correct
next action); on a miss it injects a seeded failure mode that a harness layer is meant
to recover:

* ``malformed``   valid intent, broken formatting   -> the repair layer fixes it
* ``wrong_tool``  a call that cannot execute          -> the error feeds a retry
* ``wrong_final`` an answer not grounded in a tool    -> verification withholds it
* ``spin``        a turn that makes no progress        -> loop detection / the budget stop it
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from random import Random

from src.config import SETTINGS, StubSettings
from src.models.base import (
    FEEDBACK_PREFIXES,
    OBSERVATION_PREFIX,
    TASK_ID_PREFIX,
    Message,
    Model,
)

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


@dataclass(frozen=True)
class ToolStep:
    """One planned tool call. String args may hold ``{n0}``/``{n1}`` templates that are
    filled with the number read out of the matching earlier observation."""

    tool: str
    args: dict[str, object]


def extract_number(text: str) -> str | None:
    """Return the first number in ``text`` as a string, or ``None``."""

    match = _NUMBER.search(text)
    return match.group(0) if match else None


def _seeded_rng(*parts: object) -> Random:
    digest = hashlib.sha256("|".join(repr(p) for p in parts).encode()).digest()
    return Random(int.from_bytes(digest[:8], "big"))


def _weighted_choice(weights: dict[str, float], rng: Random) -> str:
    total = sum(weights.values())
    threshold = rng.random() * total
    running = 0.0
    for name, weight in weights.items():
        running += weight
        if threshold < running:
            return name
    return next(iter(weights))


def _fill_args(args: dict[str, object], observations: list[str]) -> dict[str, object]:
    """Replace ``{nI}`` tokens with the number read from observation ``I``."""

    filled: dict[str, object] = {}
    for key, value in args.items():
        if isinstance(value, str) and "{n" in value:
            text = value
            for index, obs in enumerate(observations):
                number = extract_number(obs) or "0"
                text = text.replace(f"{{n{index}}}", number)
            filled[key] = text
        else:
            filled[key] = value
    return filled


class StubModel(Model):
    """Deterministic, tunable-competence model driven by per-task plans."""

    def __init__(
        self,
        plans: dict[str, list[ToolStep]],
        competence: float,
        seed: int = SETTINGS.seed,
        stub_settings: StubSettings | None = None,
    ) -> None:
        self.plans = plans
        self.competence = competence
        self.seed = seed
        self.cfg = stub_settings or SETTINGS.stub

    # -- transcript reading ------------------------------------------------

    @staticmethod
    def _task_id(messages: list[Message]) -> str:
        for message in messages:
            start = message.content.find(TASK_ID_PREFIX)
            if start != -1:
                rest = message.content[start + len(TASK_ID_PREFIX) :]
                return rest.split("]", 1)[0]
        raise ValueError("no task id found in transcript")

    @staticmethod
    def _observations(messages: list[Message]) -> list[str]:
        payloads = []
        for message in messages:
            if message.content.startswith(OBSERVATION_PREFIX):
                payloads.append(message.content[len(OBSERVATION_PREFIX) :].strip())
        return payloads

    @staticmethod
    def _attempt(messages: list[Message]) -> int:
        attempt = 0
        for message in reversed(messages):
            if message.content.startswith(OBSERVATION_PREFIX):
                break
            if any(message.content.startswith(p) for p in FEEDBACK_PREFIXES):
                attempt += 1
        return attempt

    def _effective_competence(self, conversation_chars: int) -> float:
        # Lost in the middle: competence decays as the CONVERSATION grows. The fixed system
        # prompt is excluded, so the penalty tracks accumulation, which is what context
        # management controls. Managed transcripts stay small and keep competence high.
        over = conversation_chars - self.cfg.context_soft_limit_chars
        if over <= 0:
            return self.competence
        steps = over / max(self.cfg.context_penalty_chars, 1)
        multiplier = max(self.cfg.context_penalty_floor, 1.0 - 0.15 * steps)
        return self.competence * multiplier

    # -- emission ----------------------------------------------------------

    @staticmethod
    def _tool_turn(tool: str, args: dict[str, object]) -> str:
        return (
            f"Thought: I will use {tool} to make progress.\n"
            f"Action: {tool}\n"
            f"Action Input: {json.dumps(args)}"
        )

    @staticmethod
    def _final_turn(value: str) -> str:
        return f"Thought: The tool result is the answer.\nFinal Answer: {value}"

    def _malformed_turn(self, tool: str, args: dict[str, object], rng: Random) -> str:
        payload = json.dumps(args)
        variant = rng.randint(0, 2)
        if variant == 0:  # fenced JSON
            body = f"```json\n{payload}\n```"
        elif variant == 1:  # trailing prose after the object
            body = f"{payload}  (let me know if that is what you wanted)"
        else:  # single quotes instead of double
            body = payload.replace('"', "'")
        return f"Thought: calling {tool}.\nAction: {tool}\nAction Input: {body}"

    @staticmethod
    def _wrong_tool_turn(rng: Random) -> str:
        if rng.random() < 0.5:  # a tool that does not exist
            return "Thought: let me try.\nAction: mystery_tool\nAction Input: {}"
        # a real tool with arguments that cannot execute
        return 'Thought: compute it.\nAction: calculator\nAction Input: {"expression": "???"}'

    @staticmethod
    def _wrong_final_turn(observations: list[str], rng: Random) -> str:
        base = extract_number(observations[-1]) if observations else None
        if base is None:
            guess = rng.randint(1, 99)
            return f"Thought: I think I know.\nFinal Answer: {guess}"
        number = float(base)
        perturbed = int(number) + 1 if number.is_integer() else round(number + 1.0, 4)
        return f"Thought: I am confident.\nFinal Answer: {perturbed}"

    @staticmethod
    def _spin_turn() -> str:
        return "Thought: let me think about this some more before I act."

    # -- the model -----------------------------------------------------------

    def complete(self, messages: list[Message]) -> str:
        task_id = self._task_id(messages)
        plan = self.plans[task_id]
        observations = self._observations(messages)
        step_index = len(observations)
        attempt = self._attempt(messages)
        conversation = sum(len(m.content) for m in messages if m.role != "system")
        competence = self._effective_competence(conversation)

        rng = _seeded_rng(self.seed, task_id, step_index, attempt)
        is_correct = rng.random() < competence
        weights = self.cfg.failure_weights

        if step_index >= len(plan):  # the final-answer step
            value = observations[-1] if observations else "0"
            if is_correct:
                return self._final_turn(value)
            choice = _weighted_choice(
                {
                    "wrong_final": weights.malformed + weights.wrong_tool + weights.wrong_final,
                    "spin": weights.spin,
                },
                rng,
            )
            return (
                self._spin_turn()
                if choice == "spin"
                else self._wrong_final_turn(observations, rng)
            )

        step = plan[step_index]
        filled = _fill_args(step.args, observations)
        if is_correct:
            return self._tool_turn(step.tool, filled)

        mode = _weighted_choice(
            {
                "malformed": weights.malformed,
                "wrong_tool": weights.wrong_tool,
                "wrong_final": weights.wrong_final,
                "spin": weights.spin,
            },
            rng,
        )
        if mode == "malformed":
            return self._malformed_turn(step.tool, filled, rng)
        if mode == "wrong_tool":
            return self._wrong_tool_turn(rng)
        if mode == "wrong_final":
            return self._wrong_final_turn(observations, rng)
        return self._spin_turn()
