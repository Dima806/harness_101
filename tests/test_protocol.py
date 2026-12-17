"""Malformed tool calls are repaired or cleanly rejected; valid ones parse and validate."""

from __future__ import annotations

import pytest

from src.harness.protocol import parse_action
from src.tools.calculator import Calculator

VALID = 'Action: calculator\nAction Input: {"expression": "1+1"}'
FENCED = 'Action: calculator\nAction Input: ```json\n{"expression": "1+1"}\n```'
TRAILING = (
    'Action: calculator\nAction Input: {"expression": "1+1"}  (let me know if that is right)'
)
SINGLE_QUOTES = "Action: calculator\nAction Input: {'expression': '1+1'}"
MALFORMED = [FENCED, TRAILING, SINGLE_QUOTES]


def test_valid_action_parses_without_repair():
    parsed = parse_action(VALID, repair=False)
    assert parsed.kind == "tool"
    assert parsed.tool == "calculator"
    assert parsed.args == {"expression": "1+1"}


def test_final_answer_parses():
    parsed = parse_action("Thought: done.\nFinal Answer: 42", repair=False)
    assert parsed.kind == "final"
    assert parsed.final == "42"


@pytest.mark.parametrize("text", MALFORMED)
def test_malformed_is_repaired_when_repair_on(text):
    parsed = parse_action(text, repair=True)
    assert parsed.kind == "tool"
    assert parsed.args == {"expression": "1+1"}


@pytest.mark.parametrize("text", MALFORMED)
def test_malformed_is_cleanly_rejected_when_repair_off(text):
    parsed = parse_action(text, repair=False)
    assert parsed.kind == "error"
    assert parsed.error


def test_turn_with_no_action_is_an_error():
    parsed = parse_action("Thought: I am still thinking about it.", repair=True)
    assert parsed.kind == "error"


def test_schema_validation_rejects_bad_arguments():
    tool = Calculator()
    assert tool.call({"expression": "3 * 14 + 2"}).ok
    missing = tool.call({})
    assert not missing.ok and "invalid arguments" in missing.error
