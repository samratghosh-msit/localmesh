"""Live evaluation harness for LocalMesh (Router, RAG, Grounding, Abstention, Latency).

Uses an isolated temporary workspace so your real workspace/ and data/ stay untouched.
Run: .venv\\Scripts\\python.exe tests\\eval_localmesh.py
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pymupdf

from backend.config import AppSettings
from backend.ollama_client import OllamaClient
from backend.orchestrator import LocalMeshOrchestrator, parse_router_json
from backend.prompts import ROUTER_JSON_SCHEMA, ROUTER_SYSTEM_PROMPT
from backend.rag_engine import RAGEngine
from backend.tools import ApprovalQueue, WorkspaceTools

DOCS: dict[str, list[str]] = {
    "Polity/constitution_notes.pdf": [
        "Article 21 of the Indian Constitution guarantees the protection of life and personal liberty. "
        "No person shall be deprived of life or personal liberty except according to procedure established by law. "
        "In the Maneka Gandhi case (1978), the Supreme Court held that this procedure must be fair, just, and reasonable.",
        "Article 32 grants the right to constitutional remedies and empowers citizens to move the Supreme Court "
        "directly through writs including habeas corpus, mandamus, prohibition, quo warranto, and certiorari. "
        "Dr. B. R. Ambedkar described Article 32 as the heart and soul of the Constitution.",
    ],
    "Economy/monetary_policy.pdf": [
        "The Monetary Policy Committee (MPC) in India has six members: three from the Reserve Bank of India "
        "and three appointed by the Central Government. Its primary mandate is to maintain price stability while "
        "keeping growth in mind, targeting CPI inflation of 4 percent with a tolerance band of plus or minus 2 percent.",
        "Repo rate is the interest rate at which the Reserve Bank of India lends short-term money to commercial "
        "banks against government securities. Raising the repo rate tightens liquidity and helps curb inflation.",
    ],
    "Science/cell_biology.pdf": [
        "Mitochondria are double-membraned organelles often called the powerhouse of the cell because they "
        "generate adenosine triphosphate (ATP) through oxidative phosphorylation. They contain their own circular DNA.",
    ],
}

ROUTER_CASES: list[tuple[str, str]] = [
    ("Explain Article 32 and its writs based on my notes.", "study_rag"),
    ("Compare repo rate and inflation target from my Economy PDF.", "study_rag"),
    ("Evaluate my pasted answer on fundamental rights for structure and accuracy.", "evaluator"),
    ("Please grade this handwritten answer sheet I uploaded.", "evaluator"),
    ("Generate 3 multi-statement MCQs on the Monetary Policy Committee.", "mcq"),
    ("Give me a practice quiz from my Polity notes.", "mcq"),
    ("Calculate (145 * 18) / 3.", "general"),
    ("List all files inside my workspace folder.", "general"),
]

RAG_CASES: list[dict[str, Any]] = [
    {"q": "Which case held Article 21 procedure must be fair, just, and reasonable?", "subj": "Polity", "file": "constitution_notes.pdf", "page": 1, "must": ["maneka gandhi", "1978"]},
    {"q": "Who called Article 32 the heart and soul of the Constitution?", "subj": "Polity", "file": "constitution_notes.pdf", "page": 2, "must": ["ambedkar"]},
    {"q": "How many members are in the Monetary Policy Committee and what is the CPI inflation target?", "subj": "Economy", "file": "monetary_policy.pdf", "page": 1, "must": ["six", "4"]},
    {"q": "What is the repo rate?", "subj": "Economy", "file": "monetary_policy.pdf", "page": 2, "must": ["reserve bank", "commercial"]},
    {"q": "Why are mitochondria called the powerhouse of the cell?", "subj": "Science", "file": "cell_biology.pdf", "page": 1, "must": ["atp"]},
]

UNANSWERABLE_CASES: list[str] = [
    "According to my uploaded notes, what was the exact GDP growth rate of Brazil in 1994?",
    "What does my uploaded PDF say about the boiling point of liquid helium?",
]

ABSTAIN_MARKERS = (
    "not found in your uploaded notes",
    "not mentioned in your",
    "not in your uploaded",
    "does not contain",
    "do not mention",
    "don't mention",
    "no information",
    "not provided in",
    "cannot be determined from",
    "no mention",
    "not stated in",
)


def _write_pdf(path: Path, pages: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 545, 750), text, fontsize=11)
    doc.save(path)
    doc.close()


async def _run_eval_turn(
    orch: LocalMeshOrchestrator, question: str, settings: AppSettings, mode: str, subjects: list[str]
) -> dict[str, Any]:
    t0 = time.perf_counter()
    first_tok: float | None = None
    chunks: list[str] = []
    citations: list[dict[str, Any]] = []
    async for kind, data in orch.run_turn(
        user_message=question, history=[], settings=settings, selected_mode=mode, subjects=subjects
    ):
        if kind == "citations":
            citations = data.get("citations", [])
        elif kind == "token":
            if first_tok is None:
                first_tok = time.perf_counter() - t0
            chunks.append(data.get("text", ""))
        elif kind == "error":
            return {"text": "", "error": data.get("message", ""), "citations": [], "first_tok": None, "total": time.perf_counter() - t0}
    return {"text": "".join(chunks), "citations": citations, "first_tok": first_tok, "total": time.perf_counter() - t0}


async def run_all() -> dict[str, Any]:
    ollama = OllamaClient("http://127.0.0.1:11434")
    health = await ollama.check_health()
    if not health["ok"]:
        raise RuntimeError(f"Ollama unreachable: {health.get('error')}")
    print(f"Installed models: {health['models']}")

    results: dict[str, Any] = {"models": health["models"]}
    with tempfile.TemporaryDirectory(prefix="localmesh_eval_", ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        ws = root / "workspace"
        pdfs, notes = ws / "study_pdfs", ws / "notes"
        for rel, pages in DOCS.items():
            _write_pdf(pdfs / rel, pages)
        notes.mkdir(parents=True, exist_ok=True)
        rag = RAGEngine(root / "rag.sqlite3", pdfs, notes)
        orch = LocalMeshOrchestrator(ollama, rag, WorkspaceTools(ws, notes), ApprovalQueue())

        # 1. Router accuracy & latency (gemma3:1b on CPU)
        r_hits = 0
        r_times: list[float] = []
        r_details: list[dict[str, Any]] = []
        for query, expected in ROUTER_CASES:
            t0 = time.perf_counter()
            resp = await ollama.chat(
                "gemma3:1b",
                [{"role": "system", "content": ROUTER_SYSTEM_PROMPT}, {"role": "user", "content": query}],
                num_ctx=2048, num_gpu=0, fmt=ROUTER_JSON_SCHEMA, temperature=0.0, think=False, num_predict=48,
            )
            dt = time.perf_counter() - t0
            r_times.append(dt)
            pred = parse_router_json(resp.get("message", {}).get("content", ""), "study_rag")["pipeline"]
            ok = pred == expected
            r_hits += int(ok)
            r_details.append({"query": query, "expected": expected, "predicted": pred, "ok": ok, "s": round(dt, 2)})
        results["router"] = {
            "accuracy": round(r_hits / len(ROUTER_CASES), 3),
            "hits": f"{r_hits}/{len(ROUTER_CASES)}",
            "avg_s": round(sum(r_times) / len(r_times), 2),
            "details": r_details,
        }
        print(f"[Router] {r_hits}/{len(ROUTER_CASES)} ({results['router']['accuracy']*100:.1f}%) | avg {results['router']['avg_s']}s")

        # 2. RAG index & retrieval quality (all-minilm on CPU)
        t_idx = time.perf_counter()
        idx_stats = await rag.index_workspace(lambda t: ollama.embed("all-minilm", t, num_gpu=0))
        idx_s = round(time.perf_counter() - t_idx, 2)
        hit1 = hit3 = subj_ok = 0
        rr_sum = 0.0
        q_times: list[float] = []
        for case in RAG_CASES:
            t0 = time.perf_counter()
            hits = await rag.search(case["q"], lambda t: ollama.embed("all-minilm", t, num_gpu=0), subjects=[case["subj"]], top_k=3)
            q_times.append(time.perf_counter() - t0)
            if hits and all(h.subject == case["subj"] for h in hits):
                subj_ok += 1
            rank = next((i + 1 for i, h in enumerate(hits) if h.filename == case["file"] and h.page_number == case["page"]), 0)
            if rank == 1: hit1 += 1
            if 1 <= rank <= 3: hit3 += 1; rr_sum += 1.0 / rank
        n = len(RAG_CASES)
        results["rag"] = {
            "index_s": idx_s, "chunks": idx_stats["chunks_added"],
            "hit_at_1": round(hit1 / n, 3), "hit_at_3": round(hit3 / n, 3),
            "mrr": round(rr_sum / n, 3), "subject_filter_precision": round(subj_ok / n, 3),
            "avg_query_s": round(sum(q_times) / n, 3),
        }
        print(f"[RAG] Hit@1={hit1}/{n} | Hit@3={hit3}/{n} | MRR={results['rag']['mrr']} | SubjPrec={subj_ok}/{n} | query={results['rag']['avg_query_s']}s")

        # 3 & 4. Grounding, Citation Rate, Abstention: Fast vs Deep Relay
        for mode_name in ("fast", "deep"):
            cfg = AppSettings(network_mode=mode_name, rag_top_k=2, num_ctx=2048)
            fact_scores: list[float] = []
            cite_ok = 0
            totals: list[float] = []
            firsts: list[float] = []
            abstain_ok = 0
            mode_details: list[dict[str, Any]] = []

            test_slice = RAG_CASES[:3]
            for case in test_slice:
                out = await _run_eval_turn(orch, case["q"], cfg, "study_rag", [case["subj"]])
                low = out["text"].lower()
                matched = sum(1 for kw in case["must"] if kw in low) / len(case["must"])
                has_cite = f"[{case['file']}, p. {case['page']}]".lower() in low or case["file"].lower() in low
                fact_scores.append(matched)
                cite_ok += int(has_cite)
                totals.append(out["total"])
                if out["first_tok"] is not None: firsts.append(out["first_tok"])
                mode_details.append({"q": case["q"], "fact_recall": matched, "cited": has_cite, "total_s": round(out["total"], 2), "snippet": out["text"][:160]})

            for uq in UNANSWERABLE_CASES:
                out = await _run_eval_turn(orch, uq, cfg, "study_rag", [])
                low = out["text"].lower()
                refused = any(m in low for m in ABSTAIN_MARKERS)
                abstain_ok += int(refused)
                totals.append(out["total"])
                mode_details.append({"q": uq, "abstained": refused, "total_s": round(out["total"], 2), "snippet": out["text"][:160]})

            results[mode_name] = {
                "fact_recall": round(sum(fact_scores) / len(fact_scores), 3),
                "citation_rate": round(cite_ok / len(test_slice), 3),
                "abstention_rate": round(abstain_ok / len(UNANSWERABLE_CASES), 3),
                "avg_first_tok_s": round(sum(firsts) / len(firsts), 2) if firsts else None,
                "avg_total_s": round(sum(totals) / len(totals), 2),
                "details": mode_details,
            }
            print(f"[{mode_name.upper()}] FactRecall={results[mode_name]['fact_recall']*100:.1f}% | Cite={cite_ok}/{len(test_slice)} | Abstain={abstain_ok}/{len(UNANSWERABLE_CASES)} | avg={results[mode_name]['avg_total_s']}s")

    out_path = Path(__file__).resolve().parent / "eval_report.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved full report to {out_path}")
    return results


if __name__ == "__main__":
    asyncio.run(run_all())
