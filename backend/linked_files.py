"""Zero-copy selective file linking from the user's Downloads folder."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.config import DOWNLOADS_DIR, AppSettings, settings_store
from backend.rag_engine import SUPPORTED_EXTENSIONS
from backend.tools import SecurityError, resolve_safe_path

router = APIRouter()


class LinkFilesRequest(BaseModel):
    """Payload to link one or more selected Downloads files without copying."""

    relative_paths: list[str] = Field(..., min_length=1)
    subject: str = Field(default="General", min_length=1, max_length=60)


class UnlinkFileRequest(BaseModel):
    """Payload to remove a linked file reference (never deletes the file)."""

    path: str = Field(..., min_length=1)


def _clean_subject(subject: str) -> str:
    return re.sub(r"[^a-zA-Z0-9 _-]", "", subject).strip() or "General"


def resolve_linked_extra_files(settings: AppSettings) -> list[tuple[Path, str]]:
    """Validate persisted linked Downloads files and return existing (path, subject) pairs."""
    pairs: list[tuple[Path, str]] = []
    if not DOWNLOADS_DIR.exists():
        return pairs
    for entry in settings.linked_files:
        try:
            resolved = resolve_safe_path(DOWNLOADS_DIR, entry.path)
            if resolved.is_file() and resolved.suffix.lower() in SUPPORTED_EXTENSIONS:
                pairs.append((resolved, _clean_subject(entry.subject)))
        except SecurityError:
            continue
    return pairs


@router.get("/api/downloads")
async def list_downloads(q: str = "") -> dict[str, Any]:
    """List only study-compatible files (.pdf/.md/.txt) in ~/Downloads."""
    if not DOWNLOADS_DIR.exists():
        return {"ok": True, "folder": str(DOWNLOADS_DIR), "files": []}
    settings = settings_store.get()
    linked_map = {str(Path(e.path).resolve()): e.subject for e in settings.linked_files}
    needle = q.strip().lower()
    items: list[dict[str, Any]] = []
    for item in DOWNLOADS_DIR.rglob("*"):
        if not item.is_file() or item.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        if needle and needle not in item.name.lower():
            continue
        resolved = item.resolve()
        if not resolved.is_relative_to(DOWNLOADS_DIR.resolve()):
            continue
        stat = resolved.stat()
        rel = str(resolved.relative_to(DOWNLOADS_DIR.resolve())).replace("\\", "/")
        items.append({
            "relative_path": rel,
            "path": str(resolved),
            "filename": resolved.name,
            "size": stat.st_size,
            "mtime": stat.st_mtime,
            "linked": str(resolved) in linked_map,
            "subject": linked_map.get(str(resolved), ""),
        })
    items.sort(key=lambda x: x["mtime"], reverse=True)
    return {"ok": True, "folder": str(DOWNLOADS_DIR), "files": items[:300]}


@router.get("/api/knowledge/links")
async def get_linked_files() -> dict[str, Any]:
    """Return currently linked Downloads files and their on-disk status."""
    settings = settings_store.get()
    out: list[dict[str, Any]] = []
    for entry in settings.linked_files:
        p = Path(entry.path)
        exists = p.is_file()
        out.append({
            "path": str(p),
            "filename": p.name,
            "subject": entry.subject,
            "exists": exists,
            "size": p.stat().st_size if exists else 0,
        })
    return {"folder": str(DOWNLOADS_DIR), "links": out}


@router.post("/api/knowledge/link")
async def link_download_files(body: LinkFilesRequest) -> dict[str, Any]:
    """Add selected Downloads files to linked_files without copying them."""
    subject = _clean_subject(body.subject)
    settings = settings_store.get()
    by_path = {str(Path(e.path).resolve()): e.model_dump() for e in settings.linked_files}
    added = 0
    for rel in body.relative_paths:
        try:
            target = resolve_safe_path(DOWNLOADS_DIR, rel)
        except SecurityError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not target.is_file() or target.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise HTTPException(status_code=400, detail=f"Not a supported study file: {rel}")
        by_path[str(target)] = {"path": str(target), "subject": subject}
        added += 1
    settings_store.update({"linked_files": list(by_path.values())})
    return {"ok": True, "linked": added, "total_links": len(by_path)}


@router.post("/api/knowledge/unlink")
async def unlink_download_file(body: UnlinkFileRequest) -> dict[str, Any]:
    """Remove a linked file entry without deleting the file from Downloads."""
    target = str(Path(body.path).resolve())
    settings = settings_store.get()
    kept = [e.model_dump() for e in settings.linked_files if str(Path(e.path).resolve()) != target]
    settings_store.update({"linked_files": kept})
    return {"ok": True, "total_links": len(kept)}
