"""Local SQLite chat history persistence and Anki CSV card exporter."""

from __future__ import annotations

import csv
import io
import json
import re
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any


class ChatStorage:
    """Thread-safe local SQLite store for LocalMesh conversations and messages."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                "CREATE TABLE IF NOT EXISTS conversations ("
                "id TEXT PRIMARY KEY, title TEXT NOT NULL, mode TEXT NOT NULL DEFAULT 'study_rag', "
                "created_at REAL NOT NULL, updated_at REAL NOT NULL);"
                "CREATE TABLE IF NOT EXISTS messages ("
                "id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, role TEXT NOT NULL, "
                "content TEXT NOT NULL, citations_json TEXT NOT NULL DEFAULT '[]', "
                "trace_json TEXT NOT NULL DEFAULT '[]', created_at REAL NOT NULL, "
                "FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE);"
                "CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, created_at);"
            )

    def create_conversation(self, title: str = "New Chat", mode: str = "study_rag") -> dict[str, Any]:
        """Create a new conversation record and return it."""
        cid = uuid.uuid4().hex[:12]
        now = time.time()
        clean_title = (title.strip() or "New Chat")[:80]
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO conversations (id, title, mode, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (cid, clean_title, mode, now, now),
            )
            conn.commit()
        return {"id": cid, "title": clean_title, "mode": mode, "created_at": now, "updated_at": now}

    def ensure_conversation(self, conversation_id: str | None, first_prompt: str, mode: str) -> str:
        """Return existing conversation ID or create one titled from `first_prompt`."""
        if conversation_id:
            with self._connect() as conn:
                row = conn.execute("SELECT id FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
                if row:
                    return str(row["id"])
        title = " ".join(first_prompt.strip().split())[:60] or "New Chat"
        return self.create_conversation(title=title, mode=mode)["id"]

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        *,
        citations: list[dict[str, Any]] | None = None,
        trace: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Persist a chat message and touch parent conversation's updated_at."""
        mid = uuid.uuid4().hex[:12]
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO messages (id, conversation_id, role, content, citations_json, trace_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    mid, conversation_id, role, content,
                    json.dumps(citations or []), json.dumps(trace or []), now,
                ),
            )
            conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
            conn.commit()
        return {
            "id": mid, "conversation_id": conversation_id, "role": role,
            "content": content, "citations": citations or [], "trace": trace or [],
            "created_at": now,
        }

    def list_conversations(self, search: str = "") -> list[dict[str, Any]]:
        """List conversations ordered by recency, optionally filtered by query."""
        q = f"%{search.strip()}%"
        with self._connect() as conn:
            if search.strip():
                rows = conn.execute(
                    "SELECT DISTINCT c.id, c.title, c.mode, c.created_at, c.updated_at "
                    "FROM conversations c LEFT JOIN messages m ON m.conversation_id = c.id "
                    "WHERE c.title LIKE ? OR m.content LIKE ? ORDER BY c.updated_at DESC LIMIT 100",
                    (q, q),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, title, mode, created_at, updated_at FROM conversations "
                    "ORDER BY updated_at DESC LIMIT 100"
                ).fetchall()
        return [dict(r) for r in rows]

    def get_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        """Return ordered messages for a conversation."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, conversation_id, role, content, citations_json, trace_json, created_at "
                "FROM messages WHERE conversation_id = ? ORDER BY created_at ASC",
                (conversation_id,),
            ).fetchall()
        return [
            {
                "id": r["id"], "conversation_id": r["conversation_id"], "role": r["role"],
                "content": r["content"], "citations": json.loads(r["citations_json"]),
                "trace": json.loads(r["trace_json"]), "created_at": r["created_at"],
            }
            for r in rows
        ]

    def delete_conversation(self, conversation_id: str) -> bool:
        """Delete a conversation and its messages."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
            conn.commit()
            return cur.rowcount > 0


def extract_anki_cards(markdown: str, tag: str = "LocalMesh") -> list[tuple[str, str, str]]:
    """Extract (Front, Back, Tag) flashcards from Markdown MCQs, Q/A, or bullets."""
    cards: list[tuple[str, str, str]] = []
    # Pattern 1: LocalMesh MCQ blocks with <details> answers
    mcq_pattern = re.compile(
        r"(\*\*Q\d+\.?\*\*.*?)<details>.*?</summary>\s*(.*?)</details>",
        re.DOTALL | re.IGNORECASE,
    )
    for front, back in mcq_pattern.findall(markdown):
        clean_f = re.sub(r"\s+", " ", front).strip()
        clean_b = re.sub(r"\s+", " ", back).strip()
        if clean_f and clean_b:
            cards.append((clean_f, clean_b, tag))

    # Pattern 2: Bold key-value bullets (- **Term:** Definition)
    if not cards:
        for line in markdown.splitlines():
            match = re.match(r"^\s*[-*]\s+\*\*([^*]{2,120}):?\*\*\s*[:\-–—]?\s*(.+)$", line)
            if match:
                cards.append((match.group(1).strip(), match.group(2).strip(), tag))

    # Pattern 3: Fallback summary card from headings/body
    if not cards and markdown.strip():
        lines = [ln.strip() for ln in markdown.strip().splitlines() if ln.strip()]
        front = re.sub(r"^#+\s*", "", lines[0])[:160]
        back = " ".join(lines[1:])[:800] or lines[0][:800]
        cards.append((front, back, tag))
    return cards


def export_anki_csv(markdown: str, notes_dir: Path, filename: str = "flashcards.csv", tag: str = "LocalMesh") -> dict[str, Any]:
    """Generate an Anki-ready CSV file inside `notes_dir` and return CSV content."""
    cards = extract_anki_cards(markdown, tag=tag)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Front", "Back", "Tags"])
    writer.writerows(cards)
    csv_text = buf.getvalue()

    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", filename).strip("_") or "flashcards.csv"
    if not safe_name.lower().endswith(".csv"):
        safe_name += ".csv"
    notes_dir.mkdir(parents=True, exist_ok=True)
    out_path = notes_dir / safe_name
    out_path.write_text(csv_text, encoding="utf-8")
    return {"ok": True, "filename": safe_name, "path": f"notes/{safe_name}", "count": len(cards), "csv": csv_text}
