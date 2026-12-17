"""A sandboxed key-value store backed by files in a temp directory ONLY.

Keys are sanitised and every resolved path is asserted to live under the store's root,
so a key like ``../../etc/passwd`` cannot escape. This is the file-tool half of the
sandboxing lesson (the calculator is the eval half).
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel, Field

from src.tools.base import Tool, ToolError

_FORBIDDEN = ("/", "\\", "..", "\x00")


class KVStoreArgs(BaseModel):
    """Arguments for the key-value store."""

    op: str = Field(description="'get' or 'set'")
    key: str = Field(description="the key, letters/digits/underscore only")
    value: str | None = Field(default=None, description="the value to store, for 'set'")


class KVStore(Tool[KVStoreArgs]):
    name: ClassVar[str] = "kvstore"
    description: ClassVar[str] = (
        "Read ('get') or write ('set') a value by key in a sandboxed store."
    )
    args_schema = KVStoreArgs

    def __init__(self, root: Path | None = None, initial: dict[str, object] | None = None) -> None:
        self.root = Path(root) if root else Path(tempfile.mkdtemp(prefix="harness_kv_"))
        self.root.mkdir(parents=True, exist_ok=True)
        if initial:
            self.reset(initial)

    def reset(self, initial: dict[str, object]) -> None:
        """Clear the store and seed it with ``initial`` (used per task run)."""

        for existing in self.root.glob("*.val"):
            existing.unlink()
        for key, value in initial.items():
            self._path(key).write_text(str(value), encoding="utf-8")

    def _path(self, key: str) -> Path:
        if not key or any(token in key for token in _FORBIDDEN):
            raise ToolError(f"unsafe key '{key}'")
        candidate = (self.root / f"{key}.val").resolve()
        root = self.root.resolve()
        if root != candidate.parent:
            raise ToolError("key escapes the sandbox")
        return candidate

    def _run(self, args: KVStoreArgs) -> object:
        path = self._path(args.key)
        if args.op == "set":
            if args.value is None:
                raise ToolError("set needs a value")
            path.write_text(args.value, encoding="utf-8")
            return args.value
        if args.op == "get":
            if not path.exists():
                raise ToolError(f"no such key '{args.key}'")
            return path.read_text(encoding="utf-8")
        raise ToolError(f"unknown op '{args.op}'")
