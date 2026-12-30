# LocalMesh

**Privacy-first local multi-model AI workspace for Windows** — built with **FastAPI**, **pywebview**, **SQLite + NumPy**, and **Ollama**. No PyTorch, LangChain, ChromaDB, Electron, or cloud APIs required.

## Highlights
- **VRAM-safe 4-node Ollama pipeline** tuned for consumer GPUs (4 GB VRAM):
  - **Embedder (`all-minilm`, CPU)** — computes embeddings via `/api/embed` (`num_gpu: 0`)
  - **Router (`gemma3:1b`, CPU)** — structured JSON schema intent classification (`num_gpu: 0`)
  - **Drafter / Vision (`qwen3.5:2b`, GPU)** — primary responder, image input, and tool caller
  - **Critic / Verifier (`phi4-mini`, GPU)** — optional second-pass verifier in Deep Relay mode (`keep_alive: 0` swap)
- **Zero-dependency local RAG:** PyMuPDF page-aware PDF/Markdown/TXT chunking, SHA-256 incremental indexing, normalized `float32` SQLite BLOB storage, NumPy cosine similarity search, tag filtering, and inline `[file.pdf, p. X]` citation popovers.
- **Zero-copy file linking:** Pick individual `.pdf`/`.md`/`.txt` files directly from `~/Downloads` without duplicating them into the workspace — personal files stay unindexed and untouched.
- **Sandboxed ReAct tool execution:** Path-traversal protection (`is_relative_to`), AST-only `safe_calculate` (no `eval()`), 40 KB read cap, and an async **human-in-the-loop approval queue** for every mutating file action.
- **100% offline desktop UI:** Single-page vanilla HTML/CSS/ES6 app hosted inside native Edge WebView2 (`pywebview`) with SSE streaming, Stop/Abort control, collapsible agent trace, Anki CSV export, and Markdown note saving.

## Architecture

```mermaid
flowchart LR
    UI["Offline Desktop UI (pywebview / WebView2)"] <-->|SSE + REST| API["FastAPI Backend (127.0.0.1)"]
    API --> Router["Router (gemma3:1b, CPU)"]
    API --> RAG["SQLite + NumPy RAG (all-minilm, CPU)"]
    API --> Drafter["Drafter / Vision (qwen3.5:2b, GPU)"]
    Drafter -->|"Deep Relay (keep_alive: 0)"| Critic["Critic (phi4-mini, GPU)"]
    Drafter <--> Tools["Sandboxed Tools + Approval Queue"]
    RAG <--> Docs["Workspace + Linked Downloads (Zero-Copy)"]
```

## Benchmarks (NVIDIA RTX 2050 Laptop, 4 GB VRAM, 16 GB RAM)
Measured with the included live harness (`tests/eval_localmesh.py`) against an isolated 3-topic, 5-chunk PDF corpus:

| Component / Metric | Result | Notes |
| :--- | :---: | :--- |
| Casual greeting (`"hi"`, Fast path) | **1.11s** 1st tok / **2.06s** total | Direct stream, `think: false` |
| Router accuracy (`gemma3:1b`, CPU) | **8/8 (100%)** · avg `2.95s` | Compact JSON schema + `num_predict=48` |
| RAG retrieval (`all-minilm`, CPU) | **Hit@1: 5/5** · **MRR: 1.00** · `0.296s` | Tag filter precision: **5/5** |
| Fast mode (`qwen3.5:2b` self-critique) | Fact Recall **100%** · Cite **3/3** · Abstain **2/2** | `15.42s` 1st tok / `17.11s` total |
| Deep Relay (`qwen3.5:2b → phi4-mini`) | Fact Recall **100%** · Cite **3/3** · Abstain **2/2** | `25.85s` 1st tok / `31.22s` total (incl. GPU swap) |

## Engineering Notes & Real Bugs Caught
1. **39× greeting speedup:** Default thinking mode on `qwen3.5:2b` generated ~342 chars of hidden reasoning just to say *"Hi!"* (`14.53s`). Sending `think: false` dropped single-turn latency to **`0.37s`**.
2. **Router infinite whitespace loop:** `gemma3:1b` with `format: "json"` entered a runaway `\n  \n  ...` loop until HTTP timeout. Switching to a strict enum **JSON Schema** (`ROUTER_JSON_SCHEMA`) with few-shot examples and `num_predict=48` fixed it permanently (**8/8** accuracy).
3. **Silent `pythonw.exe` crash on Windows:** Launching without a console sets `sys.stdout = None`, causing `uvicorn`'s `sys.stdout.isatty()` check to crash silently. Redirecting `None` streams to `data/app.log` fixes windowless launch cleanly.
4. **Zero-copy file indexing:** Linking selected files from `~/Downloads` in place avoids duplicating large PDFs while keeping unlinked personal files out of the index.

## Project Layout
```text
LocalMesh/
├── backend/
│   ├── main.py            # FastAPI app, SSE endpoints, pywebview / --browser launcher
│   ├── config.py          # Loopback-only settings & JSON persistence
│   ├── ollama_client.py   # Async httpx client (trust_env=False, keep_alive, think)
│   ├── rag_engine.py      # PyMuPDF + SQLite/NumPy incremental vector store
│   ├── linked_files.py    # Zero-copy selective ~/Downloads linker API
│   ├── orchestrator.py    # Multi-model pipeline, Fast vs Deep Relay, tool loop
│   ├── prompts.py         # Router schema, mode prompts, grounding rules
│   ├── tools.py           # Sandboxed workspace tools, AST math, approval queue
│   └── storage.py         # SQLite chat history & Anki CSV exporter
├── frontend/              # Zero-CDN HTML/CSS/ES6 UI + custom app.ico
├── tests/                 # Unit, security, orchestrator, and live eval harness
├── launch.vbs             # Windowless desktop launcher
├── run.bat                # Auto-venv bootstrapper & launcher
└── setup_models.bat       # Ollama VRAM env vars & model pull helper
```

## Quick Start
1. Install [Ollama](https://ollama.com/download) and run `setup_models.bat` (configures `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, and pulls the 4 models).
2. Double-click `run.bat` (or `launch.vbs`) to launch the desktop window. Pass `--browser` to run in your regular web browser.

## Tests & Evaluation
```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe tests\eval_localmesh.py
```

## Security & Network Isolation
- Outbound HTTP requests are restricted to loopback (`127.0.0.1` / `localhost`) with `trust_env=False` so system proxies never intercept local traffic.
- Every file tool validates resolved paths via `is_relative_to()` inside its sandbox root, and `safe_calculate` evaluates arithmetic via Python's `ast` module.
- Mutating file operations pause and require explicit user approval in the UI before executing.

## License
[MIT](LICENSE)
