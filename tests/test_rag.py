"""Unit tests for LocalMesh local RAG engine (PDF/MD chunking, incremental index, tag filter)."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path

import pymupdf

from backend.rag_engine import RAGEngine


async def _deterministic_embed(texts: list[str]) -> list[list[float]]:
    """Lightweight bag-of-keywords embedding for offline tests."""
    vocab = ["constitution", "parliament", "rights", "inflation", "gdp", "monetary", "history", "ashoka"]
    vectors: list[list[float]] = []
    for text in texts:
        low = text.lower()
        vec = [float(low.count(word)) for word in vocab]
        if not any(vec):
            vec = [1.0] + [0.0] * (len(vocab) - 1)
        norm = math.sqrt(sum(v * v for v in vec))
        vectors.append([v / norm for v in vec])
    return vectors


def _create_sample_pdf(path: Path, pages: list[str]) -> None:
    """Create a multi-page PDF using PyMuPDF."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()


def test_pdf_and_markdown_chunking_with_subject_filter(tmp_path: Path) -> None:
    pdfs_dir = tmp_path / "workspace" / "study_pdfs"
    notes_dir = tmp_path / "workspace" / "notes"
    db_path = tmp_path / "rag.sqlite3"

    _create_sample_pdf(
        pdfs_dir / "Polity" / "polity.pdf",
        [
            "The constitution guarantees fundamental rights to every citizen.",
            "Parliament exercises legislative power under the constitution.",
        ],
    )
    econ_dir = notes_dir / "Economy"
    econ_dir.mkdir(parents=True)
    (econ_dir / "macro.md").write_text(
        "Monetary policy manages inflation and supports sustainable GDP growth.",
        encoding="utf-8",
    )
    (pdfs_dir / "root_note.txt").write_text(
        "Emperor Ashoka promoted dharma across ancient history.",
        encoding="utf-8",
    )

    rag = RAGEngine(db_path, pdfs_dir, notes_dir, chunk_words=10, chunk_overlap_words=2)
    stats = asyncio.run(rag.index_workspace(_deterministic_embed))
    assert stats["indexed"] == 3
    assert stats["pruned"] == 0

    subjects = {row["subject"] for row in rag.list_subjects()}
    assert subjects == {"Polity", "Economy", "General"}

    # Filtered search for Polity returns PDF citation with page number
    polity_hits = asyncio.run(
        rag.search("fundamental rights constitution", _deterministic_embed, subjects=["Polity"], top_k=2)
    )
    assert len(polity_hits) >= 1
    assert all(h.subject == "Polity" for h in polity_hits)
    assert polity_hits[0].filename == "polity.pdf"
    assert polity_hits[0].page_number == 1

    # Filtered search for Economy only returns Economy notes
    econ_hits = asyncio.run(
        rag.search("inflation monetary gdp", _deterministic_embed, subjects=["Economy"], top_k=2)
    )
    assert len(econ_hits) == 1
    assert econ_hits[0].subject == "Economy"
    assert econ_hits[0].filename == "macro.md"


def test_incremental_skip_reindex_and_prune(tmp_path: Path) -> None:
    pdfs_dir = tmp_path / "study_pdfs"
    notes_dir = tmp_path / "notes"
    pdfs_dir.mkdir(parents=True)
    notes_dir.mkdir(parents=True)
    note = notes_dir / "Economy" / "inflation.md"
    note.parent.mkdir(parents=True)
    note.write_text("Inflation affects purchasing power.", encoding="utf-8")

    rag = RAGEngine(tmp_path / "rag.sqlite3", pdfs_dir, notes_dir)
    first = asyncio.run(rag.index_workspace(_deterministic_embed))
    assert first["indexed"] == 1

    second = asyncio.run(rag.index_workspace(_deterministic_embed))
    assert second["indexed"] == 0
    assert second["skipped"] == 1

    note.write_text("Inflation and GDP are linked via monetary policy.", encoding="utf-8")
    third = asyncio.run(rag.index_workspace(_deterministic_embed))
    assert third["indexed"] == 1

    note.unlink()
    fourth = asyncio.run(rag.index_workspace(_deterministic_embed))
    assert fourth["pruned"] == 1
    assert rag.get_stats() == {"files": 0, "chunks": 0}


def test_zero_copy_linked_downloads_and_personal_file_isolation(tmp_path: Path) -> None:
    pdfs_dir = tmp_path / "workspace" / "study_pdfs"
    notes_dir = tmp_path / "workspace" / "notes"
    downloads_dir = tmp_path / "Downloads"
    pdfs_dir.mkdir(parents=True)
    notes_dir.mkdir(parents=True)
    downloads_dir.mkdir(parents=True)

    study_pdf = downloads_dir / "polity_pick.pdf"
    _create_sample_pdf(study_pdf, ["Parliament exercises legislative power under the constitution."])
    personal_file = downloads_dir / "private_diary.md"
    personal_file.write_text("Personal secret bank statement and history.", encoding="utf-8")

    rag = RAGEngine(tmp_path / "rag.sqlite3", pdfs_dir, notes_dir)
    stats = asyncio.run(rag.index_workspace(_deterministic_embed, extra_files=[(study_pdf, "Polity")]))
    assert stats["indexed"] == 1
    # Zero copy: study_pdfs remains completely empty
    assert list(pdfs_dir.rglob("*")) == []
    # Only the chosen file is indexed — personal file is untouched & excluded
    indexed_names = {f["filename"] for f in rag.list_files()}
    assert indexed_names == {"polity_pick.pdf"}
    assert "private_diary.md" not in indexed_names

    # Unlinking prunes from index while leaving original in Downloads intact
    pruned = asyncio.run(rag.index_workspace(_deterministic_embed, extra_files=[]))
    assert pruned["pruned"] == 1
    assert study_pdf.exists()
    assert personal_file.exists()
