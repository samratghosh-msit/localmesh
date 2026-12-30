"""Configuration, paths, hardware defaults, and JSON settings persistence."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = PROJECT_ROOT / "workspace"
STUDY_PDFS_DIR = WORKSPACE_ROOT / "study_pdfs"
NOTES_DIR = WORKSPACE_ROOT / "notes"
DATA_DIR = PROJECT_ROOT / "data"
SETTINGS_FILE = DATA_DIR / "settings.json"
RAG_DB_PATH = DATA_DIR / "rag_store.sqlite3"
CHAT_DB_PATH = DATA_DIR / "chat_history.sqlite3"
FRONTEND_DIR = PROJECT_ROOT / "frontend"
DOWNLOADS_DIR = Path.home() / "Downloads"

NetworkMode = Literal["fast", "deep"]
ThemeMode = Literal["dark", "light"]
StudyMode = Literal["study_rag", "evaluator", "mcq", "general"]

ALLOWED_HOSTS = {"127.0.0.1", "localhost", "::1"}

DEFAULT_MODELS: dict[str, str] = {
    "embedder": "all-minilm",
    "router": "gemma3:1b",
    "drafter": "qwen3.5:2b",
    "critic": "phi4-mini",
}


class ModelSettings(BaseModel):
    """Ollama model name assigned to each LocalMesh network role."""

    embedder: str = Field(default=DEFAULT_MODELS["embedder"], min_length=1)
    router: str = Field(default=DEFAULT_MODELS["router"], min_length=1)
    drafter: str = Field(default=DEFAULT_MODELS["drafter"], min_length=1)
    critic: str = Field(default=DEFAULT_MODELS["critic"], min_length=1)


class LinkedFile(BaseModel):
    """External study file (from Downloads) indexed in place without copying."""

    path: str = Field(..., min_length=1)
    subject: str = Field(default="General", min_length=1)


class AppSettings(BaseModel):
    """User-configurable runtime settings persisted locally as JSON."""

    ollama_url: str = "http://127.0.0.1:11434"
    models: ModelSettings = Field(default_factory=ModelSettings)
    network_mode: NetworkMode = "fast"
    rag_top_k: int = Field(default=5, ge=1, le=15)
    num_ctx: Literal[2048, 4096, 8192] = 4096
    router_num_ctx: int = Field(default=2048, ge=512, le=4096)
    theme: ThemeMode = "dark"
    chunk_words: int = Field(default=500, ge=100, le=1200)
    chunk_overlap_words: int = Field(default=80, ge=0, le=300)
    max_tool_steps: int = Field(default=4, ge=1, le=8)
    linked_files: list[LinkedFile] = Field(default_factory=list)

    @field_validator("ollama_url")
    @classmethod
    def validate_local_ollama_url(cls, value: str) -> str:
        """Restrict outbound Ollama requests strictly to loopback addresses."""
        cleaned = value.strip().rstrip("/")
        parsed = urlparse(cleaned)
        if parsed.scheme not in {"http", "https"} or parsed.hostname not in ALLOWED_HOSTS:
            raise ValueError(
                "Ollama URL must point to localhost / 127.0.0.1 for local network isolation."
            )
        return cleaned


def ensure_directories() -> None:
    """Create workspace and data directories if missing."""
    for directory in (WORKSPACE_ROOT, STUDY_PDFS_DIR, NOTES_DIR, DATA_DIR):
        directory.mkdir(parents=True, exist_ok=True)


class SettingsStore:
    """Thread-safe JSON settings loader and saver."""

    def __init__(self, path: Path = SETTINGS_FILE) -> None:
        self._path = path
        self._lock = threading.Lock()
        ensure_directories()
        self._settings = self._load_from_disk()

    def _load_from_disk(self) -> AppSettings:
        """Read settings JSON from disk, falling back to defaults on error."""
        if not self._path.exists():
            return AppSettings()
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            return AppSettings.model_validate(raw)
        except Exception:
            return AppSettings()

    def get(self) -> AppSettings:
        """Return a copy of the current settings."""
        with self._lock:
            return self._settings.model_copy(deep=True)

    def update(self, patch: dict) -> AppSettings:
        """Merge a partial dict update, validate, persist, and return new settings."""
        with self._lock:
            merged = self._settings.model_dump()
            for key, value in patch.items():
                if key == "models" and isinstance(value, dict):
                    merged["models"].update(value)
                else:
                    merged[key] = value
            validated = AppSettings.model_validate(merged)
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(
                validated.model_dump_json(indent=2),
                encoding="utf-8",
            )
            self._settings = validated
            return validated.model_copy(deep=True)


settings_store = SettingsStore()
