"""Typed settings for harness_101, loaded from ``config/settings.yaml``.

One file holds every knob (seeds, stub competence, budgets, context limits) so the
arena is reproducible from configuration alone. See :data:`SETTINGS` for the eager
singleton the library and notebooks import.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "config" / "settings.yaml"


class FailureWeights(BaseModel):
    """Relative likelihood of each stub failure mode (normalised when sampled)."""

    malformed: float = 0.50
    wrong_final: float = 0.25
    wrong_tool: float = 0.15
    spin: float = 0.10


class StubSettings(BaseModel):
    """Competence presets and failure behaviour for the controllable stub model."""

    competence_weak: float = 0.45
    competence_mid: float = 0.60
    competence_strong: float = 0.85
    failure_weights: FailureWeights = Field(default_factory=FailureWeights)
    context_penalty_floor: float = 0.35
    context_penalty_chars: int = 1200
    context_soft_limit_chars: int = 1600


class HarnessSettings(BaseModel):
    """Budgets and bounded-attempt limits shared by the harness layers."""

    max_steps_naive: int = 16
    max_steps_full: int = 8
    max_retries: int = 3
    loop_window: int = 3
    float_tolerance: float = 1.0e-6


class ContextSettings(BaseModel):
    """Transcript-size limits used by the context manager in the full harness."""

    max_transcript_chars: int = 1600
    tool_output_cap_chars: int = 160


class LocalModelSettings(BaseModel):
    """Where to pull the optional GGUF from, keyless. Realism notebook only."""

    repo_id: str = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
    filename: str = "qwen2.5-0.5b-instruct-q4_k_m.gguf"
    context_length: int = 2048
    max_tokens: int = 256


class Settings(BaseSettings):
    """Root settings object. Values come from ``config/settings.yaml``."""

    model_config = SettingsConfigDict(extra="ignore")

    seed: int = 7
    trials_per_task: int = 6
    stub: StubSettings = Field(default_factory=StubSettings)
    harness: HarnessSettings = Field(default_factory=HarnessSettings)
    context: ContextSettings = Field(default_factory=ContextSettings)
    local_model: LocalModelSettings = Field(default_factory=LocalModelSettings)


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    return loaded if isinstance(loaded, dict) else {}


@lru_cache(maxsize=1)
def load_settings(path: Path | None = None) -> Settings:
    """Load and cache settings from ``config/settings.yaml`` (or ``path``)."""

    return Settings.model_validate(_read_yaml(path or CONFIG_PATH))


SETTINGS = load_settings()
