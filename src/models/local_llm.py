"""Optional local model: a small GGUF run on CPU through llama-cpp-python.

This exists only for the realism notebook. It is behind the ``local-model`` extra, it
downloads a tiny open-weights GGUF keyless from a public host, and the core arena never
touches it. Imports are lazy so ``import src`` never requires llama-cpp to be installed.

The point of the notebook is to show the SAME harness lift on a real (weak) model, so
the wrapper only has to speak the same ReAct protocol as the stub.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.config import SETTINGS, LocalModelSettings
from src.models.base import Message, Model

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Sequence


def ensure_model_file(cfg: LocalModelSettings | None = None) -> Path:
    """Download the GGUF if needed (keyless) and return its local path."""

    cfg = cfg or SETTINGS.local_model
    from huggingface_hub import hf_hub_download  # lazy: optional dependency

    path = hf_hub_download(repo_id=cfg.repo_id, filename=cfg.filename)
    return Path(path)


_SYSTEM = (
    "You are a tool-using agent. Reply with exactly one step in this format:\n"
    "Thought: <reasoning>\n"
    "Action: <tool name>\n"
    "Action Input: <a JSON object of arguments>\n"
    "When you have the answer, instead reply:\n"
    "Thought: <reasoning>\n"
    "Final Answer: <answer>"
)


class LocalLLM(Model):
    """A thin ReAct wrapper over a CPU GGUF. Slow but keyless and offline after download."""

    def __init__(self, cfg: LocalModelSettings | None = None) -> None:
        self.cfg = cfg or SETTINGS.local_model
        self._llm: Any = None

    def _ensure_llm(self) -> Any:
        if self._llm is None:
            from llama_cpp import Llama  # lazy: optional dependency

            self._llm = Llama(
                model_path=str(ensure_model_file(self.cfg)),
                n_ctx=self.cfg.context_length,
                n_threads=2,
                verbose=False,
            )
        return self._llm

    def _to_chat(self, messages: list[Message]) -> list[dict[str, str]]:
        chat: list[dict[str, str]] = [{"role": "system", "content": _SYSTEM}]
        for message in messages:
            role = "assistant" if message.role == "assistant" else "user"
            chat.append({"role": role, "content": message.content})
        return chat

    def complete(self, messages: list[Message]) -> str:
        llm = self._ensure_llm()
        result = llm.create_chat_completion(
            messages=self._to_chat(messages),
            max_tokens=self.cfg.max_tokens,
            temperature=0.0,
            stop=["Observation:", "\nObservation"],
        )
        choices: Sequence[dict[str, Any]] = result["choices"]
        return str(choices[0]["message"]["content"]).strip()
