"""The agent loop: show the task and tools, read an action, run it, observe, repeat.

This is the whole "agent": a ``while`` loop around a model. Every harness layer is a
flag on :class:`HarnessConfig`, so the arena can turn each one on and off and measure it:

* ``repair``          fix malformed tool calls instead of failing on them;
* ``verify``          ground the final answer in a tool result, else WITHHOLD;
* ``retry``           feed a parse/tool/verify error back and try again, bounded;
* ``manage_context``  keep bulky tool output out and bound the transcript;
* ``loop_detection``  stop (or nudge) an agent that repeats itself.

The loop MUST halt, MUST respect the step budget, and always returns a final answer or an
explicit give-up. It never inspects which model it holds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.config import SETTINGS
from src.harness.budget import Budget, detect_loop
from src.harness.context import ContextManager, transcript_chars
from src.harness.protocol import parse_action
from src.harness.retry import parse_feedback, tool_error_feedback, verify_feedback
from src.harness.verify import GroundedVerifier
from src.models.base import OBSERVATION_PREFIX, Message, Model
from src.tasks.suite import Task
from src.tools.base import Tool


@dataclass(frozen=True)
class HarnessConfig:
    """Which harness layers are switched on, and the budgets they use."""

    name: str
    repair: bool = False
    verify: bool = False
    retry: bool = False
    manage_context: bool = False
    loop_detection: bool = False
    max_steps: int = SETTINGS.harness.max_steps_naive
    max_retries: int = 0


@dataclass
class RunResult:
    """What one agent run produced. ``final_answer`` is ``None`` when the agent gave up."""

    task_id: str
    final_answer: str | None
    stop_reason: str
    steps: int
    retries_used: int = 0
    peak_chars: int = 0
    transcript: list[Message] = field(default_factory=list)


def build_system(task: Task, tools: dict[str, Tool]) -> str:
    """The system prompt: how to act, the tool list, and the task id marker."""

    lines = ["You solve one task using tools. Think, then act, one step at a time.", "", "Tools:"]
    for tool in tools.values():
        props = ", ".join(tool.args_schema.model_fields)
        lines.append(f"- {tool.name}: {tool.description} Args (JSON keys): {props}")
    lines += [
        "",
        "Each turn reply exactly:",
        "Thought: <reasoning>",
        "Action: <tool name>",
        "Action Input: <JSON object of arguments>",
        "When you can answer, reply instead:",
        "Thought: <reasoning>",
        "Final Answer: <value>",
        "",
        f"[task_id={task.task_id}]",
    ]
    return "\n".join(lines)


def _observation_payloads(messages: list[Message]) -> list[str]:
    return [
        m.content[len(OBSERVATION_PREFIX) :].strip()
        for m in messages
        if m.content.startswith(OBSERVATION_PREFIX)
    ]


def run_agent(
    task: Task, model: Model, tools: dict[str, Tool], config: HarnessConfig
) -> RunResult:
    """Run the agent loop for one task under one harness configuration."""

    messages = [Message("system", build_system(task, tools)), Message("user", task.prompt)]
    context = ContextManager(
        manage=config.manage_context,
        max_transcript_chars=SETTINGS.context.max_transcript_chars,
        tool_output_cap_chars=SETTINGS.context.tool_output_cap_chars,
    )
    budget = Budget(config.max_steps, SETTINGS.harness.loop_window, config.loop_detection)
    verifier = GroundedVerifier()
    signatures: list[str] = []
    retries_used = 0
    peak_chars = 0

    def result(answer: str | None, reason: str, steps: int) -> RunResult:
        return RunResult(task.task_id, answer, reason, steps, retries_used, peak_chars, messages)

    def can_retry() -> bool:
        return config.retry and retries_used < config.max_retries

    for step in range(1, config.max_steps + 1):
        shown = context.prepare(messages)
        peak_chars = max(peak_chars, transcript_chars(shown))
        completion = model.complete(shown)
        signatures.append(completion)
        messages.append(Message("assistant", completion))

        if budget.loop_detection and detect_loop(signatures, budget.loop_window):
            return result(None, "loop_detected", step)

        parsed = parse_action(completion, config.repair)

        if parsed.kind == "final":
            answer = parsed.final or ""
            if not config.verify:
                return result(answer, "final", step)
            check = verifier.verify(answer, _observation_payloads(messages))
            if check.ok:
                return result(answer, "final", step)
            if can_retry():
                retries_used += 1
                messages.append(verify_feedback(check.reason))
                continue
            return result(None, "withheld", step)

        if parsed.kind == "error":
            if can_retry():
                retries_used += 1
                messages.append(parse_feedback(parsed.error))
                continue
            return result(None, "parse_error", step)

        tool = tools.get(parsed.tool or "")
        if tool is None:
            if can_retry():
                retries_used += 1
                messages.append(tool_error_feedback(parsed.tool, "no such tool"))
                continue
            return result(None, "unknown_tool", step)

        outcome = tool.call(parsed.args)
        if outcome.ok:
            messages.append(Message("user", f"{OBSERVATION_PREFIX} {outcome.value}"))
            continue
        if can_retry():
            retries_used += 1
            messages.append(tool_error_feedback(parsed.tool, outcome.error))
            continue
        return result(None, "tool_error", step)

    return result(None, "budget", config.max_steps)
