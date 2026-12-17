"""An unverifiable result is withheld, not returned."""

from __future__ import annotations

from src.harness.loop import HarnessConfig, run_agent
from src.harness.verify import GroundedVerifier
from src.models.base import Message, Model
from src.tasks.suite import build_suite, make_tools


class AlwaysGuesses(Model):
    """A model that states a confident answer it never computed with a tool."""

    def complete(self, messages: list[Message]) -> str:
        del messages
        return "Thought: I just know it.\nFinal Answer: 999"


def test_grounded_verifier_accepts_a_grounded_answer():
    assert GroundedVerifier().verify("44", ["44"]).ok


def test_grounded_verifier_withholds_an_ungrounded_answer():
    result = GroundedVerifier().verify("41", ["44"])
    assert not result.ok and result.reason


def test_grounded_verifier_withholds_when_no_tool_was_used():
    assert not GroundedVerifier().verify("44", []).ok


def test_loop_withholds_an_unverified_answer():
    task = build_suite()[0]
    tools = make_tools()
    config = HarnessConfig("verify_no_retry", verify=True, retry=False, max_steps=4)
    run = run_agent(task, AlwaysGuesses(), tools, config)
    assert run.final_answer is None
    assert run.stop_reason == "withheld"


def test_loop_returns_the_guess_when_verification_is_off():
    task = build_suite()[0]
    tools = make_tools()
    config = HarnessConfig("no_verify", verify=False, max_steps=4)
    run = run_agent(task, AlwaysGuesses(), tools, config)
    assert run.final_answer == "999"
    assert run.stop_reason == "final"
