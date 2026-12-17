"""The tool interface every tool implements.

Tools are built for the MODEL, not the human: small, named, and validated. Each tool
declares a pydantic argument schema, and :meth:`Tool.call` validates raw arguments
against it before running, so bad arguments become a clean error the harness can feed
back rather than a crash. Execution failures are raised as :class:`ToolError` and come
back the same way.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar, Generic, TypeVar

from pydantic import BaseModel, ValidationError

ArgsT = TypeVar("ArgsT", bound=BaseModel)


class ToolError(Exception):
    """Raised by a tool when valid arguments still cannot be executed."""


@dataclass(frozen=True)
class ToolResult:
    """The outcome of one tool call. ``value`` is the observation text when ``ok``."""

    ok: bool
    value: str = ""
    error: str = ""


def _summarise(error: ValidationError) -> str:
    parts = [f"{'.'.join(str(p) for p in e['loc']) or 'args'}: {e['msg']}" for e in error.errors()]
    return "; ".join(parts)


class Tool(ABC, Generic[ArgsT]):
    """Base class for a validated, sandboxed tool."""

    name: ClassVar[str]
    description: ClassVar[str]
    args_schema: type[ArgsT]

    def call(self, raw_args: dict[str, Any]) -> ToolResult:
        """Validate ``raw_args`` against the schema, then run the tool."""

        try:
            args = self.args_schema.model_validate(raw_args)
        except ValidationError as error:
            return ToolResult(ok=False, error=f"invalid arguments: {_summarise(error)}")
        try:
            return ToolResult(ok=True, value=str(self._run(args)))
        except ToolError as error:
            return ToolResult(ok=False, error=str(error))

    @abstractmethod
    def _run(self, args: ArgsT) -> object:
        """Run the tool on validated arguments and return the observation payload."""
        raise NotImplementedError

    def schema(self) -> dict[str, Any]:
        """The JSON schema of the arguments, for the tool inspector and the prompt."""

        return self.args_schema.model_json_schema()
