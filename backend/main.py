"""FastAPI backend, SSE streaming endpoints, static UI serving, and pywebview launcher."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.config import (
    CHAT_DB_PATH, FRONTEND_DIR, NOTES_DIR, RAG_DB_PATH,
    STUDY_PDFS_DIR, WORKSPACE_ROOT, ensure_directories, settings_store,
)
from backend.linked_files import resolve_linked_extra_files, router as linked_router
from backend.ollama_client import OllamaClient, OllamaError
from backend.orchestrator import LocalMeshOrchestrator, resolve_role_models
from backend.rag_engine import SUPPORTED_EXTENSIONS, RAGEngine
from backend.storage import ChatStorage, export_anki_csv
from backend.tools import ApprovalQueue, SecurityError, WorkspaceTools, resolve_safe_path

ensure_directories()
_init = settings_store.get()
ollama_client = OllamaClient(_init.ollama_url)
rag_engine = RAGEngine(RAG_DB_PATH, STUDY_PDFS_DIR, NOTES_DIR, chunk_words=_init.chunk_words, chunk_overlap_words=_init.chunk_overlap_words)
workspace_tools = WorkspaceTools(WORKSPACE_ROOT, NOTES_DIR)
approval_queue = ApprovalQueue()
chat_storage = ChatStorage(CHAT_DB_PATH)
orchestrator = LocalMeshOrchestrator(ollama_client, rag_engine, workspace_tools, approval_queue)
active_stops: dict[str, asyncio.Event] = {}

app = FastAPI(title="LocalMesh — Local AI", docs_url=None, redoc_url=None)
app.include_router(linked_router)
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


class ChatRequest(BaseModel):
    request_id: str = Field(..., min_length=1, max_length=64)
    conversation_id: str | None = None
    message: str = Field(..., min_length=1)
    mode: str = "study_rag"
    network_mode: str | None = None
    subjects: list[str] = Field(default_factory=list)
    images: list[str] = Field(default_factory=list)

class ApprovalRequest(BaseModel):
    approved: bool

class SaveNoteRequest(BaseModel):
    filename: str = Field(default="study_note.md", min_length=1, max_length=120)
    content: str = Field(..., min_length=1)
    subject: str = "General"

class AnkiExportRequest(BaseModel):
    filename: str = Field(default="flashcards.csv", min_length=1, max_length=120)
    content: str = Field(..., min_length=1)
    tag: str = "LocalMesh"

class ConversationCreateRequest(BaseModel):
    title: str = "New Chat"
    mode: str = "study_rag"

def _slug(value: str, fallback: str, allow_space: bool = False) -> str:
    return re.sub(r"[^a-zA-Z0-9._ -]" if allow_space else r"[^a-zA-Z0-9._-]", "_", value).strip(" _") or fallback

@app.get("/")
async def serve_index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")

@app.get("/api/health")
async def get_health() -> dict[str, Any]:
    settings = settings_store.get()
    ollama_client.set_base_url(settings.ollama_url)
    health = await ollama_client.check_health()
    resolved, warnings = resolve_role_models(settings.models.model_dump(), health.get("models", []))
    return {"ok": True, "ollama": health, "resolved_models": resolved, "warnings": warnings, "rag": rag_engine.get_stats(), "network_mode": settings.network_mode}

@app.get("/api/settings")
async def get_settings() -> dict[str, Any]:
    return settings_store.get().model_dump()

@app.post("/api/settings")
async def update_settings(patch: dict[str, Any]) -> dict[str, Any]:
    try:
        updated = settings_store.update(patch)
        ollama_client.set_base_url(updated.ollama_url)
        return updated.model_dump()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

@app.get("/api/conversations")
async def list_conversations(q: str = "") -> dict[str, Any]:
    return {"conversations": chat_storage.list_conversations(q)}

@app.post("/api/conversations")
async def create_conversation(body: ConversationCreateRequest) -> dict[str, Any]:
    return chat_storage.create_conversation(title=body.title, mode=body.mode)

@app.get("/api/conversations/{conversation_id}")
async def get_conversation(conversation_id: str) -> dict[str, Any]:
    return {"conversation_id": conversation_id, "messages": chat_storage.get_messages(conversation_id)}

@app.delete("/api/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str) -> dict[str, Any]:
    if not chat_storage.delete_conversation(conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"ok": True}

@app.post("/api/chat/stop/{request_id}")
async def stop_chat(request_id: str) -> dict[str, Any]:
    evt = active_stops.get(request_id)
    if evt:
        evt.set()
    return {"ok": True, "stopped": bool(evt)}


@app.post("/api/chat/stream")
async def chat_stream(body: ChatRequest) -> StreamingResponse:
    """Run one LocalMesh multi-model turn and stream SSE events."""
    settings = settings_store.get()
    if body.network_mode in {"fast", "deep"}:
        settings = settings.model_copy(update={"network_mode": body.network_mode})
    conv_id = chat_storage.ensure_conversation(body.conversation_id, body.message, body.mode)
    prior = [{"role": m["role"], "content": m["content"]} for m in chat_storage.get_messages(conv_id)]
    chat_storage.add_message(conv_id, "user", body.message)
    stop_event = asyncio.Event()
    active_stops[body.request_id] = stop_event

    async def event_gen():
        yield f"event: meta\ndata: {json.dumps({'conversation_id': conv_id, 'request_id': body.request_id})}\n\n"
        try:
            async for event_name, payload in orchestrator.run_turn(
                user_message=body.message, history=prior, settings=settings,
                selected_mode=body.mode, subjects=body.subjects,
                images=body.images or None, stop_event=stop_event,
            ):
                if event_name == "done" and payload.get("content"):
                    chat_storage.add_message(conv_id, "assistant", str(payload["content"]), citations=payload.get("citations", []), trace=payload.get("trace", []))
                yield f"event: {event_name}\ndata: {json.dumps(payload)}\n\n"
        finally:
            active_stops.pop(body.request_id, None)

    return StreamingResponse(event_gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/approvals")
async def list_approvals() -> dict[str, Any]:
    return {"approvals": approval_queue.list_pending()}

@app.post("/api/approvals/{approval_id}")
async def resolve_approval(approval_id: str, body: ApprovalRequest) -> dict[str, Any]:
    if not approval_queue.resolve(approval_id, body.approved):
        raise HTTPException(status_code=404, detail="Approval ID not found or expired")
    return {"ok": True, "approval_id": approval_id, "approved": body.approved}

@app.get("/api/knowledge")
async def get_knowledge() -> dict[str, Any]:
    return {"subjects": rag_engine.list_subjects(), "files": rag_engine.list_files(), "stats": rag_engine.get_stats()}

@app.post("/api/knowledge/reindex")
async def reindex_knowledge() -> dict[str, Any]:
    settings = settings_store.get()
    try:
        health = await ollama_client.check_health()
        resolved, _ = resolve_role_models(settings.models.model_dump(), health.get("models", []))
        stats = await rag_engine.index_workspace(lambda t: ollama_client.embed(resolved["embedder"], t, num_gpu=0), extra_files=resolve_linked_extra_files(settings))
        return {"ok": True, "stats": stats, "subjects": rag_engine.list_subjects()}
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

@app.post("/api/knowledge/upload")
async def upload_knowledge(file: UploadFile = File(...), subject: str = Form("General")) -> dict[str, Any]:
    raw_name = Path(file.filename or "document.txt").name
    suffix = Path(raw_name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix}")
    clean_subj, clean_name = _slug(subject, "General", True), _slug(raw_name, f"doc{suffix}", True)
    try:
        target = resolve_safe_path(STUDY_PDFS_DIR, f"{clean_subj}/{clean_name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(await file.read())
        return {"ok": True, "filename": clean_name, "subject": clean_subj, "path": str(target.relative_to(WORKSPACE_ROOT)).replace("\\", "/")}
    except SecurityError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

@app.post("/api/notes/save")
async def save_note(body: SaveNoteRequest) -> dict[str, Any]:
    clean_subj, clean_name = _slug(body.subject, "General", True), _slug(body.filename, "study_note.md")
    if not clean_name.lower().endswith(".md"):
        clean_name += ".md"
    rel = f"{clean_subj}/{clean_name}" if clean_subj != "General" else clean_name
    return workspace_tools.execute_mutating("write_markdown_note", {"relative_path": rel, "content": body.content})

@app.post("/api/notes/export-anki")
async def export_anki(body: AnkiExportRequest) -> dict[str, Any]:
    return export_anki_csv(body.content, NOTES_DIR, filename=body.filename, tag=body.tag)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def main() -> None:
    """Launch FastAPI on 127.0.0.1 and open pywebview (or system browser)."""
    if sys.stdout is None or sys.stderr is None:
        log_file = (WORKSPACE_ROOT.parent / "data" / "app.log").open("a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stdout or log_file
        sys.stderr = sys.stderr or log_file
    parser = argparse.ArgumentParser(description="LocalMesh — Local Multi-Model AI Workspace")
    parser.add_argument("--browser", action="store_true", help="Open in default browser instead of pywebview")
    parser.add_argument("--port", type=int, default=0, help="Bind port (0 = auto free port)")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open browser window")
    args = parser.parse_args()
    port = args.port or _find_free_port()
    url = f"http://127.0.0.1:{port}"
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    if args.browser:
        if not args.no_open:
            threading.Timer(0.8, lambda: webbrowser.open(url)).start()
        print(f"LocalMesh running at {url}")
        server.run()
        return
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                break
        time.sleep(0.1)
    import webview
    webview.create_window("LocalMesh — Local AI", url, width=1160, height=760, resizable=True, background_color="#0e0f11")
    webview.start()
    server.should_exit = True


if __name__ == "__main__":
    main()
