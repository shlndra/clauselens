"""Configuration loader for ClauseLens with zero-dependency .env parsing."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

GenAIMode = Literal["auto", "offline", "groq", "gemini", "openai", "off"]

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent.parent
DATA_DIR = PACKAGE_ROOT / "data"


def _resolve_samples_dir() -> Path:
    for candidate in (
        PROJECT_ROOT / "data" / "samples",
        Path.cwd() / "data" / "samples",
        PACKAGE_ROOT / "data" / "samples",
    ):
        if candidate.is_dir():
            return candidate
    return PROJECT_ROOT / "data" / "samples"


SAMPLES_DIR = _resolve_samples_dir()


def load_dotenv_file(env_path: Path | None = None) -> dict[str, str]:
    """Load key=value pairs from a .env file into a dict and os.environ (without overwriting)."""
    target = env_path or (PROJECT_ROOT / ".env")
    loaded: dict[str, str] = {}
    if not target.is_file():
        return loaded

    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            loaded[key] = value
            os.environ.setdefault(key, value)
    return loaded


class Settings(BaseModel):
    """Runtime settings for ClauseLens NLP and bounded GenAI layers."""

    genai_mode: GenAIMode = "auto"
    groq_api_key: str | None = None
    groq_model: str = "qwen/qwen3.8-27b"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    max_genai_clauses: int = Field(default=3, ge=0, le=10)
    min_risk_score_for_genai: int = Field(default=45, ge=0, le=100)
    spacy_model: str = "en_core_web_sm"

    @classmethod
    def from_env(
        cls,
        env_path: Path | None = None,
        genai_mode_override: GenAIMode | None = None,
        max_genai_clauses_override: int | None = None,
    ) -> "Settings":
        """Build Settings from environment variables and optional .env file."""
        load_dotenv_file(env_path)
        raw_mode = (genai_mode_override or os.getenv("CLAUSELENS_GENAI_MODE", "auto")).strip().lower()
        if raw_mode not in {"auto", "offline", "groq", "gemini", "openai", "off"}:
            raw_mode = "auto"

        raw_max = os.getenv("CLAUSELENS_MAX_GENAI_CLAUSES", "3").strip()
        try:
            max_clauses = int(raw_max)
        except ValueError:
            max_clauses = 3
        if max_genai_clauses_override is not None:
            max_clauses = max_genai_clauses_override
        max_clauses = max(0, min(10, max_clauses))

        groq_key = os.getenv("GROQ_API_KEY", "").strip() or None
        gemini_key = os.getenv("GEMINI_API_KEY", "").strip() or None
        openai_key = os.getenv("OPENAI_API_KEY", "").strip() or None

        return cls(
            genai_mode=raw_mode,  # type: ignore[arg-type]
            groq_api_key=groq_key,
            groq_model=os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b").strip() or "qwen/qwen3.8-27b",
            gemini_api_key=gemini_key,
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
            openai_api_key=openai_key,
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini",
            max_genai_clauses=max_clauses,
        )
