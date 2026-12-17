"""A calculator that evaluates arithmetic WITHOUT ``eval``.

The expression is parsed to an AST and walked with a tiny allow-list of node types, so
nothing but arithmetic on literal numbers can ever run. This is the model-facing lesson
in miniature: never hand model output to ``eval``; give it a narrow, safe surface.
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable
from typing import ClassVar

from pydantic import BaseModel, Field

from src.tools.base import Tool, ToolError

_BINOPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARYOPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_MAX_POW = 8  # keep CPU bounded: no runaway exponents


def safe_eval(expression: str) -> float:
    """Evaluate an arithmetic expression safely. Raises :class:`ToolError` otherwise."""

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as error:
        raise ToolError(f"could not parse expression: {error.msg}") from error
    return _eval(tree.body)


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARYOPS:
        return _UNARYOPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_POW:
            raise ToolError(f"exponent too large (max {_MAX_POW})")
        try:
            return _BINOPS[type(node.op)](left, right)
        except ZeroDivisionError as error:
            raise ToolError("division by zero") from error
    raise ToolError("only arithmetic on numbers is allowed")


def format_number(value: float) -> str:
    """Render a result: integers without a trailing ``.0``, floats trimmed."""

    if float(value).is_integer():
        return str(int(value))
    return f"{round(value, 6):g}"


class CalculatorArgs(BaseModel):
    """Arguments for the calculator."""

    expression: str = Field(description="an arithmetic expression, e.g. '3 * 14 + 2'")


class Calculator(Tool[CalculatorArgs]):
    name: ClassVar[str] = "calculator"
    description: ClassVar[str] = "Evaluate an arithmetic expression over numbers."
    args_schema = CalculatorArgs

    def _run(self, args: CalculatorArgs) -> object:
        return format_number(safe_eval(args.expression))
