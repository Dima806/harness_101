"""Search a tiny bundled corpus (retrieval as a tool the harness calls).

Returns the single best-matching document. The corpus is deliberately small and carries
no grader answer: lookup tasks retrieve a fact (a year, a height) and then COMPUTE the
graded answer from it, so the answer is never sitting in the tool's data.

Uses BM25 when ``rank-bm25`` is installed, with a substring-overlap fallback otherwise.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, Field

from src.config import REPO_ROOT
from src.tools.base import Tool, ToolError

CORPUS_PATH = REPO_ROOT / "data" / "corpus.json"
_TOKEN = re.compile(r"[a-z0-9]+")


def load_corpus(path: Path | None = None) -> list[str]:
    """Load the bundled corpus documents."""

    data = json.loads((path or CORPUS_PATH).read_text(encoding="utf-8"))
    return list(data["documents"])


def _tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class CorpusSearchArgs(BaseModel):
    """Arguments for corpus search."""

    query: str = Field(description="free-text query; distinctive words retrieve best")


class CorpusSearch(Tool[CorpusSearchArgs]):
    name: ClassVar[str] = "corpus_search"
    description: ClassVar[str] = "Search the bundled corpus and return the best-matching document."
    args_schema = CorpusSearchArgs

    def __init__(self, documents: list[str] | None = None) -> None:
        self.documents = documents if documents is not None else load_corpus()
        self._tokens = [_tokenize(doc) for doc in self.documents]
        self._bm25: Any = self._build_bm25()

    def _build_bm25(self) -> Any:
        try:
            from rank_bm25 import BM25Okapi  # optional dependency
        except ImportError:
            return None
        return BM25Okapi(self._tokens)

    def _best_index(self, query: str) -> int:
        query_tokens = _tokenize(query)
        if self._bm25 is not None:
            scores = self._bm25.get_scores(query_tokens)
            return int(max(range(len(scores)), key=lambda i: scores[i]))
        wanted = set(query_tokens)
        overlaps = [len(wanted & set(doc)) for doc in self._tokens]
        return int(max(range(len(overlaps)), key=lambda i: overlaps[i]))

    def _run(self, args: CorpusSearchArgs) -> object:
        if not self.documents:
            raise ToolError("the corpus is empty")
        return self.documents[self._best_index(args.query)]
