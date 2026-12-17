"""The verification layer: check a result BEFORE accepting it, and WITHHOLD otherwise.

The mechanical verifier is a grounding check: the final answer must match the last
authoritative tool observation. It needs no answer key. It catches the model that states
a confident answer the tools never produced (the ``wrong_final`` failure mode), and an
answer emitted before any tool was run.

:class:`LenientModelVerifier` stands in for an LLM-as-judge. It is deliberately shown to
be unreliable: a model-based check needs its own evaluation and budget and does NOT carry
the authority of a mechanical check. Mechanical verification is preferred wherever the
task allows it. It is used only in the verification notebook to make that point.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.config import SETTINGS


@dataclass(frozen=True)
class VerifyResult:
    """Whether a result was verified, and why not when it was withheld."""

    ok: bool
    reason: str = ""


def _match(got: str, expected: str, tolerance: float) -> bool:
    got, expected = got.strip(), expected.strip()
    if got == expected:
        return True
    try:
        return abs(float(got) - float(expected)) <= tolerance
    except ValueError:
        return False


@dataclass
class GroundedVerifier:
    """Mechanical check: the answer must equal the last authoritative tool result."""

    tolerance: float = SETTINGS.harness.float_tolerance

    def verify(self, final_answer: str, observations: list[str]) -> VerifyResult:
        if not observations:
            return VerifyResult(False, "no tool result to ground the answer on")
        last = observations[-1].strip()
        if _match(final_answer, last, self.tolerance):
            return VerifyResult(True)
        return VerifyResult(
            False, f"answer '{final_answer}' is not grounded in the tool result '{last}'"
        )


class LenientModelVerifier:
    """A toy LLM-as-judge: confident but unreliable. NOT a mechanical check."""

    def verify(self, final_answer: str, observations: list[str]) -> VerifyResult:
        # It "looks at" the answer and usually says yes, grounded or not: exactly the
        # failure of trusting a confident checker without evaluating it.
        looks_answerish = bool(final_answer.strip())
        del observations
        if looks_answerish:
            return VerifyResult(True, "the judge found the answer plausible (not authoritative)")
        return VerifyResult(False, "the judge saw no answer")
