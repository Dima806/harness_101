"""Budgets and loop detection: nothing in the harness runs unbounded.

The step budget bounds the loop; loop detection catches an agent that emits the same
turn over and over (a spin) and stops it before it burns the whole budget.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Budget:
    """A step budget plus optional loop detection."""

    max_steps: int
    loop_window: int = 3
    loop_detection: bool = False


def detect_loop(signatures: list[str], window: int) -> bool:
    """True if the last ``window`` turns are identical (a spinning agent)."""

    if window < 2 or len(signatures) < window:
        return False
    tail = signatures[-window:]
    return len(set(tail)) == 1
