"""Unit tests for LocalMesh multi-model orchestrator (mocked Ollama)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from backend.config import AppSettings
from backend.orchestrator import LocalMeshOrchestrator, parse_router_json, resolve_role_models
from backend.rag_engine import RAGEngine
from backend.tools import ApprovalQueue, WorkspaceTools


class FakeOllama:
    """Mock OllamaClient recording calls, options, and VRAM unloads."""

    def __init__(self, responses: list[str], stream_text: str = "Verified final answer.") -> None:
        self._responses = list(responses)
        self._stream_text = stream_text
        self.chat_calls: list[dict[str, Any]] = []
        self.stream_calls: list[dict[str, Any]] = []
        self.unloaded: list[str] = []

    async def list_models(self) -> list[dict[str, Any]]:
        return [{"name": "all-minilm"}, {"name": "gemma3:1b"}, {"name": "qwen3.5:2b"}, {"name": "phi4-mini"}]

    async def embed(self, model: str, inputs: Any, **kwargs: Any) -> list[list[float]]:
        items = [inputs] if isinstance(inputs, str) else inputs
        return [[1.0, 0.0, 0.0] for _ in items]

    async def chat(self, model: str, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        self.chat_calls.append({"model": model, "kwargs": kwargs, "messages": messages})
        reply = self._responses.pop(0) if self._responses else "Draft response."
        return {"message": {"content": reply}}

    async def chat_stream(self, model: str, messages: list[dict[str, Any]], **kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        self.stream_calls.append({"model": model, "kwargs": kwargs, "messages": messages})
        for part in self._stream_text.split(" "):
            yield {"message": {"content": part + " "}}

    async def unload_model(self, model: str) -> None:
        self.unloaded.append(model)


def _make_orchestrator(tmp_path: Path, fake: FakeOllama) -> tuple[LocalMeshOrchestrator, ApprovalQueue, WorkspaceTools]:
    ws = tmp_path / "workspace"
    rag = RAGEngine(tmp_path / "rag.sqlite3", ws / "study_pdfs", ws / "notes")
    tools = WorkspaceTools(ws)
    approvals = ApprovalQueue()
    return LocalMeshOrchestrator(fake, rag, tools, approvals), approvals, tools


def test_router_json_parsing_and_fallback() -> None:
    parsed = parse_router_json(
        '```json\n{"pipeline": "mcq", "needs_rag": true, "needs_tools": false, "reason": "quiz"}\n```',
        "study_rag",
    )
    assert parsed["pipeline"] == "mcq"
    assert parsed["needs_rag"] is True

    bad = parse_router_json("not valid json!", "evaluator")
    assert bad["pipeline"] == "evaluator"
    assert bad["reason"] == "fallback"


def test_graceful_model_fallback_when_nodes_missing() -> None:
    configured = {
        "embedder": "all-minilm",
        "router": "gemma3:1b",
        "drafter": "qwen3.5:2b",
        "critic": "phi4-mini",
    }
    resolved, warnings = resolve_role_models(configured, ["all-minilm:latest", "qwen3.5:2b"])
    assert resolved["embedder"] == "all-minilm:latest"
    assert resolved["router"] == "qwen3.5:2b"
    assert resolved["critic"] == "qwen3.5:2b"
    assert len(warnings) == 2


def test_fast_mode_keeps_drafter_hot_without_unload(tmp_path: Path) -> None:
    fake = FakeOllama(
        responses=['{"pipeline":"study_rag","needs_rag":false,"needs_tools":false,"reason":"qa"}', "Draft answer"],
        stream_text="Self-critiqued answer.",
    )
    orch, _, _ = _make_orchestrator(tmp_path, fake)
    settings = AppSettings(network_mode="fast")

    async def run() -> list[tuple[str, dict[str, Any]]]:
        return [evt async for evt in orch.run_turn(user_message="Explain Article 14", history=[], settings=settings)]

    events = asyncio.run(run())
    assert fake.unloaded == []
    assert fake.chat_calls[0]["kwargs"]["num_gpu"] == 0  # Router pinned to CPU
    assert fake.stream_calls[0]["model"] == "qwen3.5:2b"  # Same hot GPU model
    done = dict(events)["done"]
    assert "Self-critiqued" in done["content"]


def test_deep_relay_unloads_drafter_before_critic(tmp_path: Path) -> None:
    fake = FakeOllama(
        responses=['{"pipeline":"study_rag","needs_rag":false,"needs_tools":false,"reason":"deep"}', "Draft answer"],
        stream_text="Critic refined answer.",
    )
    orch, _, _ = _make_orchestrator(tmp_path, fake)
    settings = AppSettings(network_mode="deep")

    async def run() -> list[tuple[str, dict[str, Any]]]:
        return [evt async for evt in orch.run_turn(user_message="Analyze federalism", history=[], settings=settings)]

    events = asyncio.run(run())
    assert fake.unloaded == ["qwen3.5:2b"]
    assert fake.stream_calls[0]["model"] == "phi4-mini"
    assert any(kind == "done" and "Critic refined" in data["content"] for kind, data in events)


def test_mutating_tool_pauses_for_approval_and_executes(tmp_path: Path) -> None:
    tool_reply = '```tool\n{"name": "write_markdown_note", "args": {"relative_path": "polity_tip.md", "content": "Review Article 32"}}\n```'
    fake = FakeOllama(
        responses=[
            '{"pipeline":"general","needs_rag":false,"needs_tools":true,"reason":"save note"}',
            tool_reply,
            "Saved your note!",
        ],
        stream_text="Done saving polity_tip.md.",
    )
    orch, approvals, tools = _make_orchestrator(tmp_path, fake)
    settings = AppSettings(network_mode="fast")

    async def run() -> list[tuple[str, dict[str, Any]]]:
        collected: list[tuple[str, dict[str, Any]]] = []
        async for kind, data in orch.run_turn(
            user_message="Save a note about Article 32",
            history=[],
            settings=settings,
            selected_mode="general",
        ):
            collected.append((kind, data))
            if kind == "approval_required":
                approvals.resolve(data["approval_id"], True)
        return collected

    events = asyncio.run(run())
    assert any(kind == "approval_required" for kind, _ in events)
    assert any(kind == "approval_resolved" and data["approved"] is True for kind, data in events)
    assert (tools.notes_dir / "polity_tip.md").read_text(encoding="utf-8") == "Review Article 32"


def test_casual_greeting_fast_path_disables_thinking(tmp_path: Path) -> None:
    fake = FakeOllama(responses=[], stream_text="Hi! How can I help?")
    orch, _, _ = _make_orchestrator(tmp_path, fake)
    settings = AppSettings(network_mode="fast")

    async def run() -> list[tuple[str, dict[str, Any]]]:
        return [evt async for evt in orch.run_turn(user_message="hi", history=[], settings=settings, selected_mode="study_rag")]

    events = asyncio.run(run())
    assert fake.chat_calls == []  # Skipped Router + blocking Draft
    assert len(fake.stream_calls) == 1
    assert fake.stream_calls[0]["kwargs"]["think"] is False
    assert any(kind == "done" and "How can I help?" in data["content"] for kind, data in events)
