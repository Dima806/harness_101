#!/usr/bin/env python
"""House and project convention checks (mechanical, not prose).

House rules: no em dashes anywhere; no pip/conda/poetry install instructions (uv only);
notebooks named with a two-digit 01..06 prefix. Project rule: the no-answer-leak rule,
checked by building the suite and asserting no task answer is reachable from a tool.

Exits non-zero (with the findings listed) if anything fails, so ``make guardrails`` and
``make ci`` fail loudly. Run from the repo root via ``uv run python tools/check_conventions.py``.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.tasks.check import answer_is_reachable  # noqa: E402
from src.tasks.suite import build_suite  # noqa: E402
from src.tools.corpus_search import load_corpus  # noqa: E402

EM_DASH = "\u2014"
NOTEBOOK_NAME = re.compile(r"^0[1-6]_[a-z0-9_]+\.ipynb$")

# Built from pieces so this file never contains the literal patterns it forbids.
_INSTALL = " install"
PACKAGER_PATTERNS = ("pip" + _INSTALL, "pip3" + _INSTALL, "conda" + _INSTALL, "poetry" + " add")

SCAN_GLOBS = (
    "src/**/*.py",
    "tests/**/*.py",
    "tools/**/*.py",
    "app/**/*.py",
    "notebooks/*.ipynb",
    "config/*.yaml",
    "*.md",
    ".claude/*.md",
    "Makefile",
    "pyproject.toml",
)


def _scanned_files() -> list[Path]:
    found: set[Path] = set()
    for pattern in SCAN_GLOBS:
        found.update(path for path in REPO.glob(pattern) if path.is_file())
    return sorted(found)


def _rel(path: Path) -> str:
    return str(path.relative_to(REPO))


def check_em_dashes(files: list[Path]) -> list[str]:
    findings = []
    for path in files:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if EM_DASH in line:
                findings.append(f"em dash at {_rel(path)}:{number}")
    return findings


def check_packagers(files: list[Path]) -> list[str]:
    findings = []
    for path in files:
        text = path.read_text(encoding="utf-8").lower()
        for pattern in PACKAGER_PATTERNS:
            if pattern in text:
                findings.append(f"non-uv install instruction '{pattern.strip()}' in {_rel(path)}")
    return findings


def check_notebook_names() -> list[str]:
    findings = []
    for path in sorted((REPO / "notebooks").glob("*.ipynb")):
        if not NOTEBOOK_NAME.match(path.name):
            findings.append(f"notebook name must be NN_title.ipynb (01..06): {path.name}")
    return findings


def check_no_answer_leak() -> list[str]:
    corpus = load_corpus()
    return [
        f"NO-ANSWER-LEAK: answer of {task.task_id} ('{task.answer}') is reachable from a tool"
        for task in build_suite()
        if answer_is_reachable(task, corpus)
    ]


def main() -> int:
    files = _scanned_files()
    findings = (
        check_em_dashes(files)
        + check_packagers(files)
        + check_notebook_names()
        + check_no_answer_leak()
    )
    if findings:
        print(f"check_conventions: {len(findings)} finding(s)")
        for item in findings:
            print(f"  - {item}")
        return 1
    print("check_conventions: all checks passed (0 findings)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
