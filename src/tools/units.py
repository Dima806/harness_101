"""Unit and date conversions, each a pure function the grader also uses.

The suite builds a task's planted answer by calling these same functions, so the tool
result and the known answer always agree. The answer is computed, never stored, which
keeps the no-answer-leak rule intact.
"""

from __future__ import annotations

from datetime import date
from typing import ClassVar

from pydantic import BaseModel, Field

from src.tools.base import Tool, ToolError
from src.tools.calculator import format_number

_KM_PER_MILE = 1.609344
_KG_PER_LB = 0.45359237


def convert(op: str, value: float) -> float:
    """Scalar unit conversions."""

    if op == "c_to_f":
        return value * 9.0 / 5.0 + 32.0
    if op == "f_to_c":
        return (value - 32.0) * 5.0 / 9.0
    if op == "km_to_mi":
        return value / _KM_PER_MILE
    if op == "kg_to_lb":
        return value / _KG_PER_LB
    raise ToolError(f"unknown conversion '{op}'")


def days_between(date_a: str, date_b: str) -> int:
    """Whole days from ``date_a`` to ``date_b`` (ISO ``YYYY-MM-DD``)."""

    try:
        start, end = date.fromisoformat(date_a), date.fromisoformat(date_b)
    except ValueError as error:
        raise ToolError(f"bad date: {error}") from error
    return (end - start).days


SCALAR_OPS = ("c_to_f", "f_to_c", "km_to_mi", "kg_to_lb")


class UnitsArgs(BaseModel):
    """Arguments for the units tool."""

    op: str = Field(description="one of c_to_f, f_to_c, km_to_mi, kg_to_lb, days_between")
    value: float | None = Field(default=None, description="input for a scalar conversion")
    date_a: str | None = Field(default=None, description="start date for days_between")
    date_b: str | None = Field(default=None, description="end date for days_between")


class Units(Tool[UnitsArgs]):
    name: ClassVar[str] = "units"
    description: ClassVar[str] = (
        "Convert units (c_to_f, f_to_c, km_to_mi, kg_to_lb) or days_between."
    )
    args_schema = UnitsArgs

    def _run(self, args: UnitsArgs) -> object:
        if args.op == "days_between":
            if args.date_a is None or args.date_b is None:
                raise ToolError("days_between needs date_a and date_b")
            return days_between(args.date_a, args.date_b)
        if args.op in SCALAR_OPS:
            if args.value is None:
                raise ToolError(f"{args.op} needs a numeric value")
            return format_number(convert(args.op, args.value))
        raise ToolError(f"unknown op '{args.op}'")
