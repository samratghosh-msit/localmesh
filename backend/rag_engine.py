"""Local PDF/Markdown RAG engine backed by SQLite and NumPy cosine search."""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf
import numpy as np

EmbedFn = Callable[[list[str]], Awaitable[list[list[float]]]]
SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt"}


@dataclass(slots=True)
class ChunkResult:
    """Single retrieved chunk with metadata and cosine similarity score."""

    chunk_id: int
    file_path: str
    filename: str
    subject: str
    page_number: int
    chunk_index: int
    text: str
    score: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize chunk for API responses and citation popovers."""
        return {
            "chunk_id": self.chunk_id,
            "file_path": self.file_path,
            "filename": self.filename,
            "subject": self.subject,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "score": round(self.score, 4),
            "citation": f"[{self.filename}, p. {self.page_number}]",
        }


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalize_vector(vec: list[float]) -> np.ndarray:
    """Convert a float list to an L2-normalized float32 NumPy vector."""
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 0.0 else arr


def _chunk_words(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    """Split text into overlapping word windows preserving order."""
    words = text.split()
    if not words:
        return []
    step = max(1, chunk_size - min(overlap, chunk_size - 1))
    chunks: list[str] = []
    for s in range(0, len(words), step):
        chunks.append(" ".join(words[s : s + chunk_size]))
        if s + chunk_size >= len(words):
            break
    return chunks


def extract_pages(path: Path) -> list[tuple[int, str]]:
    """Extract (page_number, text) pairs from PDF, Markdown, or TXT files."""
    if path.suffix.lower() == ".pdf":
        with pymupdf.open(path) as doc:
            return [(i, t) for i, p in enumerate(doc, 1) if (t := p.get_text("text").strip())]
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    return [(1, text)] if text else []


def infer_subject(file_path: Path, base_dir: Path) -> str:
    """Return immediate subfolder name as subject tag, or 'General' at root."""
    rel = file_path.resolve().relative_to(base_dir.resolve())
    return rel.parts[0] if len(rel.parts) > 1 else "General"


class RAGEngine:
    """Incremental SQLite + NumPy vector index scoped to study_pdfs and notes."""

    def __init__(self, db_path: Path, study_pdfs_dir: Path, notes_dir: Path, *, chunk_words: int = 500, chunk_overlap_words: int = 80) -> None:
        self.db_path = db_path
        self.study_pdfs_dir = study_pdfs_dir
        self.notes_dir = notes_dir
        self.chunk_words = chunk_words
        self.chunk_overlap_words = chunk_overlap_words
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
                "CREATE TABLE IF NOT EXISTS files (file_path TEXT PRIMARY KEY, "
                "filename TEXT NOT NULL, subject TEXT NOT NULL, content_hash TEXT NOT NULL, "
                "chunk_count INTEGER NOT NULL DEFAULT 0);"
                "CREATE TABLE IF NOT EXISTS chunks (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "file_path TEXT NOT NULL, filename TEXT NOT NULL, subject TEXT NOT NULL, "
                "page_number INTEGER NOT NULL, chunk_index INTEGER NOT NULL, "
                "content_hash TEXT NOT NULL, text TEXT NOT NULL, embedding BLOB NOT NULL, "
                "dim INTEGER NOT NULL, FOREIGN KEY(file_path) REFERENCES files(file_path) "
                "ON DELETE CASCADE);"
                "CREATE INDEX IF NOT EXISTS idx_chunks_subject ON chunks(subject);"
            )

    def _scan_files(self) -> list[tuple[Path, str]]:
        """Collect supported files along with inferred subject tags."""
        found: list[tuple[Path, str]] = []
        for root in (self.study_pdfs_dir, self.notes_dir):
            if not root.exists():
                continue
            for item in sorted(root.rglob("*")):
                if item.is_file() and item.suffix.lower() in SUPPORTED_EXTENSIONS:
                    found.append((item.resolve(), infer_subject(item, root)))
        return found

    async def index_workspace(self, embed_fn: EmbedFn, *, extra_files: list[tuple[Path, str]] | None = None) -> dict[str, int]:
        """Incrementally index workspace files plus optional linked files in place."""
        merged: dict[str, tuple[Path, str]] = {str(p): (p, s) for p, s in self._scan_files()}
        for p, subj in extra_files or []:
            rp = p.resolve()
            if rp.is_file() and rp.suffix.lower() in SUPPORTED_EXTENSIONS:
                merged[str(rp)] = (rp, subj or "General")
        scanned = list(merged.values())
        seen_paths = set(merged)
        stats = {"indexed": 0, "skipped": 0, "pruned": 0, "chunks_added": 0}

        with self._connect() as conn:
            rows = conn.execute("SELECT file_path, content_hash, subject FROM files").fetchall()
            existing = {r["file_path"]: (r["content_hash"], r["subject"]) for r in rows}
            for old_path in set(existing) - seen_paths:
                conn.execute("DELETE FROM files WHERE file_path = ?", (old_path,))
                stats["pruned"] += 1
            conn.commit()

        for file_path, subject in scanned:
            key = str(file_path)
            content_hash = _sha256_file(file_path)
            if existing.get(key) == (content_hash, subject):
                stats["skipped"] += 1
                continue

            records = [
                (pg, idx, chunk)
                for pg, text in extract_pages(file_path)
                for idx, chunk in enumerate(_chunk_words(text, self.chunk_words, self.chunk_overlap_words))
            ]
            embeddings: list[list[float]] = []
            texts = [r[2] for r in records]
            for start in range(0, len(texts), 16):
                embeddings.extend(await embed_fn(texts[start : start + 16]))

            with self._connect() as conn:
                conn.execute("DELETE FROM files WHERE file_path = ?", (key,))
                conn.execute(
                    "INSERT INTO files VALUES (?, ?, ?, ?, ?)",
                    (key, file_path.name, subject, content_hash, len(records)),
                )
                for seq, ((pg, _, text), vec) in enumerate(zip(records, embeddings, strict=True)):
                    normed = _normalize_vector(vec)
                    conn.execute(
                        "INSERT INTO chunks (file_path, filename, subject, page_number, "
                        "chunk_index, content_hash, text, embedding, dim) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (key, file_path.name, subject, pg, seq, content_hash, text, normed.tobytes(), int(normed.shape[0])),
                    )
                conn.commit()
            stats["indexed"] += 1
            stats["chunks_added"] += len(records)
        return stats

    async def search(
        self,
        query: str,
        embed_fn: EmbedFn,
        *,
        subjects: list[str] | None = None,
        top_k: int = 5,
    ) -> list[ChunkResult]:
        """Return top-K most similar chunks filtered by optional subject tags."""
        if not query.strip():
            return []
        q_vecs = await embed_fn([query])
        if not q_vecs:
            return []
        q_vec = _normalize_vector(q_vecs[0])
        sql = "SELECT id, file_path, filename, subject, page_number, chunk_index, text, embedding FROM chunks WHERE dim = ?"
        params: list[Any] = [int(q_vec.shape[0])]
        if subjects:
            sql += f" AND subject IN ({','.join('?' for _ in subjects)})"
            params.extend(subjects)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        if not rows:
            return []
        matrix = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        scores = matrix @ q_vec
        ranked = np.argsort(scores)[::-1][: max(1, top_k)]
        return [ChunkResult(int(rows[i]["id"]), str(rows[i]["file_path"]), str(rows[i]["filename"]), str(rows[i]["subject"]), int(rows[i]["page_number"]), int(rows[i]["chunk_index"]), str(rows[i]["text"]), float(scores[i])) for i in ranked]

    def list_subjects(self) -> list[dict[str, Any]]:
        """Return indexed subjects with file and chunk counts."""
        with self._connect() as conn:
            rows = conn.execute("SELECT subject, COUNT(*) AS files, COALESCE(SUM(chunk_count), 0) AS chunks FROM files GROUP BY subject ORDER BY subject COLLATE NOCASE").fetchall()
        return [{"subject": r["subject"], "files": int(r["files"]), "chunks": int(r["chunks"])} for r in rows]

    def list_files(self) -> list[dict[str, Any]]:
        """Return metadata for all indexed files."""
        with self._connect() as conn:
            rows = conn.execute("SELECT file_path, filename, subject, chunk_count FROM files ORDER BY subject, filename").fetchall()
        return [dict(r) for r in rows]

    def get_stats(self) -> dict[str, int]:
        """Return total file and chunk counts in the index."""
        with self._connect() as conn:
            files = int(conn.execute("SELECT COUNT(*) FROM files").fetchone()[0])
            chunks = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        return {"files": files, "chunks": chunks}
