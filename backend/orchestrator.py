"""Multi-model Mixture-of-Agents orchestrator with VRAM-safe relay and tool approvals."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator
from typing import Any

from backend.config import AppSettings
from backend.ollama_client import OllamaClient, OllamaError
from backend.prompts import (
    CRITIC_SYSTEM_PROMPT, ROUTER_JSON_SCHEMA, ROUTER_SYSTEM_PROMPT, SELF_CRITIQUE_INSTRUCTION,
    build_drafter_system, format_rag_context, is_casual_greeting,
)
from backend.rag_engine import RAGEngine
from backend.tools import MUTATING_TOOLS, ApprovalQueue, SecurityError, WorkspaceTools, safe_calculate

SSEEvent = tuple[str, dict[str, Any]]
_TOOL_BLOCK_RE = re.compile(r"```tool\s*(\{.*?\})\s*```", re.DOTALL)


def _match_model(desired: str, installed: list[str]) -> str | None:
    """Return exact or prefix/tag match of `desired` among installed Ollama names."""
    if desired in installed: return desired
    base = desired.split(":")[0].lower()
    return next((n for n in installed if n.lower() == desired.lower() or n.lower().startswith(f"{base}:")), None)

def resolve_role_models(configured: dict[str, str], installed: list[str]) -> tuple[dict[str, str], list[str]]:
    """Map missing role models gracefully onto installed models with warning messages."""
    resolved: dict[str, str] = {}
    warnings: list[str] = []
    if not installed:
        return dict(configured), ["No Ollama models detected. Pull models or run setup_models.bat."]
    chat_candidates = [m for m in installed if "minilm" not in m.lower() and "embed" not in m.lower()]
    fallback_chat = _match_model(configured["drafter"], installed) or (chat_candidates[0] if chat_candidates else installed[0])
    for role, target in configured.items():
        found = _match_model(target, installed)
        if found: resolved[role] = found
        elif role == "embedder":
            resolved[role] = target
            warnings.append(f"Embedder model '{target}' not installed; RAG search requires it.")
        else:
            resolved[role] = fallback_chat
            warnings.append(f"Role '{role}' model '{target}' missing; using '{fallback_chat}'.")
    return resolved, warnings

def parse_router_json(raw: str, fallback_mode: str) -> dict[str, Any]:
    """Parse strict Router JSON output with safe fallback to selected UI mode."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?|```$", "", cleaned, flags=re.IGNORECASE).strip()
    try:
        data = json.loads(cleaned)
        pipeline = str(data.get("pipeline", fallback_mode))
        if pipeline not in {"study_rag", "evaluator", "mcq", "general"}: pipeline = fallback_mode
        return {"pipeline": pipeline, "needs_rag": bool(data.get("needs_rag", pipeline != "general")), "needs_tools": bool(data.get("needs_tools", pipeline == "general")), "reason": str(data.get("reason", "routed"))}
    except Exception:
        return {"pipeline": fallback_mode, "needs_rag": fallback_mode != "general", "needs_tools": fallback_mode == "general", "reason": "fallback"}

def extract_tool_call(text: str) -> dict[str, Any] | None:
    """Extract first fenced ```tool {...} ``` JSON call if present."""
    match = _TOOL_BLOCK_RE.search(text)
    if not match: return None
    try:
        payload = json.loads(match.group(1))
        if isinstance(payload, dict) and "name" in payload:
            return {"name": str(payload["name"]), "args": dict(payload.get("args", {}))}
    except Exception:
        return None
    return None


class LocalMeshOrchestrator:
    """Coordinates Router, Retriever, Drafter, Critic, and safe ReAct tool calls."""

    def __init__(self, ollama: OllamaClient, rag: RAGEngine, tools: WorkspaceTools, approvals: ApprovalQueue) -> None:
        self.ollama = ollama
        self.rag = rag
        self.tools = tools
        self.approvals = approvals

    async def _run_read_tool(self, name: str, args: dict[str, Any], embed_model: str) -> dict[str, Any]:
        if name == "list_workspace_files": return self.tools.list_workspace_files(str(args.get("subfolder", "")))
        if name == "read_workspace_file": return self.tools.read_workspace_file(str(args.get("relative_path", "")))
        if name == "safe_calculate": return safe_calculate(str(args.get("expression", "")))
        if name == "search_study_notes":
            query, subject = str(args.get("query", "")), str(args.get("subject", ""))
            try:
                hits = await self.rag.search(query, lambda t: self.ollama.embed(embed_model, t, num_gpu=0), subjects=[subject] if subject else None, top_k=5)
                if hits: return {"ok": True, "hits": [h.to_dict() for h in hits]}
            except OllamaError:
                pass
            return self.tools.search_study_notes_keyword(query, subject)
        return {"ok": False, "error": f"Unknown tool: {name}"}

    async def _execute_tool(self, name: str, args: dict[str, Any], embed_model: str) -> tuple[dict[str, Any], SSEEvent | None]:
        """Run a read-only tool or request human approval for mutating tools."""
        try:
            if name not in MUTATING_TOOLS: return await self._run_read_tool(name, args, embed_model), None
            target, preview = self.tools.build_preview(name, args)
            pending = self.approvals.create(name, target, preview, args)
            return {"pending": pending}, ("approval_required", pending.to_event())
        except (SecurityError, ValueError) as exc:
            return {"ok": False, "error": str(exc)}, None

    async def _stream_once(self, model: str, messages: list[dict[str, Any]], *, num_ctx: int, temperature: float, node: str, detail: str, citations: list[dict[str, Any]], trace: list[dict[str, Any]], warnings: list[str], stop_event: asyncio.Event | None) -> AsyncIterator[SSEEvent]:
        """Stream a single non-thinking pass and emit done."""
        parts: list[str] = []
        yield ("stage", {"step": "drafter", "label": f"{node} ({model})", "status": "running"})
        try:
            async for ch in self.ollama.chat_stream(model, messages, num_ctx=num_ctx, temperature=temperature, think=False):
                if stop_event and stop_event.is_set(): break
                tok = str(ch.get("message", {}).get("content", ""))
                if tok:
                    parts.append(tok)
                    yield ("token", {"text": tok})
        except OllamaError as exc:
            yield ("error", {"message": str(exc)})
            return
        trace.append({"node": node, "model": model, "detail": detail, "device": "GPU"})
        yield ("done", {"content": "".join(parts), "citations": citations, "trace": trace, "warnings": warnings})

    async def run_turn(
        self, *, user_message: str, history: list[dict[str, str]], settings: AppSettings,
        selected_mode: str = "study_rag", subjects: list[str] | None = None,
        images: list[str] | None = None, installed_models: list[str] | None = None,
        stop_event: asyncio.Event | None = None,
    ) -> AsyncIterator[SSEEvent]:
        """Execute one full multi-model turn and yield structured SSE events."""
        trace: list[dict[str, Any]] = []
        citations: list[dict[str, Any]] = []
        if installed_models is None:
            try:
                installed_models = [m.get("name", "") for m in await self.ollama.list_models() if m.get("name")]
            except OllamaError as exc:
                yield ("error", {"message": str(exc)})
                return

        role_models, warnings = resolve_role_models(settings.models.model_dump(), installed_models)
        if warnings:
            yield ("stage", {"step": "models", "label": "Fallback Active", "detail": "; ".join(warnings), "warnings": warnings})

        if settings.network_mode == "fast" and not images and is_casual_greeting(user_message):
            fast_msgs = [{"role": "system", "content": "You are LocalMesh, a concise friendly local AI assistant."}, *history[-4:], {"role": "user", "content": user_message}]
            async for evt in self._stream_once(role_models["drafter"], fast_msgs, num_ctx=min(settings.num_ctx, 2048), temperature=0.3, node="Direct", detail="fast greeting", citations=[], trace=trace, warnings=warnings, stop_event=stop_event):
                yield evt
            return

        # 1. Router (CPU: num_gpu=0, think=False)
        yield ("stage", {"step": "router", "label": f"Router ({role_models['router']})", "status": "running"})
        try:
            router_resp = await self.ollama.chat(
                role_models["router"], [{"role": "system", "content": ROUTER_SYSTEM_PROMPT}, {"role": "user", "content": user_message}],
                num_ctx=settings.router_num_ctx, num_gpu=0, fmt=ROUTER_JSON_SCHEMA, temperature=0.0, think=False, num_predict=48,
            )
            route = parse_router_json(router_resp.get("message", {}).get("content", ""), selected_mode)
        except OllamaError:
            route = {"pipeline": selected_mode, "needs_rag": selected_mode != "general", "needs_tools": selected_mode == "general", "reason": "router_unavailable"}
        active_mode = selected_mode if selected_mode != "general" else route["pipeline"]
        trace.append({"node": "Router", "model": role_models["router"], "detail": active_mode, "device": "CPU"})
        yield ("stage", {"step": "router", "label": f"Router ({active_mode})", "status": "done", "trace": trace})
        if stop_event and stop_event.is_set():
            yield ("done", {"content": "", "citations": citations, "trace": trace, "stopped": True})
            return

        # 2. Retriever (CPU embedder via /api/embed)
        if (route["needs_rag"] or active_mode in {"study_rag", "evaluator", "mcq"}) and self.rag.get_stats()["chunks"] > 0:
            yield ("stage", {"step": "retriever", "label": "Retriever", "status": "running"})
            try:
                hits = await self.rag.search(
                    user_message, lambda t: self.ollama.embed(role_models["embedder"], t, num_gpu=0),
                    subjects=subjects or None, top_k=settings.rag_top_k,
                )
                citations = [h.to_dict() for h in hits]
                yield ("citations", {"citations": citations})
                trace.append({"node": "Retriever", "model": role_models["embedder"], "detail": f"{len(citations)} chunks", "device": "CPU"})
            except OllamaError as exc:
                trace.append({"node": "Retriever", "model": role_models["embedder"], "detail": f"skipped: {exc}", "device": "CPU"})
            yield ("stage", {"step": "retriever", "label": f"Retriever ({len(citations)} chunks)", "status": "done", "trace": trace})

        # 3. Drafter + bounded ReAct tool loop
        system_prompt = build_drafter_system(active_mode, bool(citations), enable_tools=True)
        rag_block = format_rag_context(citations)
        user_content = f"{rag_block}\n\nUSER REQUEST:\n{user_message}" if rag_block else user_message
        user_msg: dict[str, Any] = {"role": "user", "content": user_content}
        if images:
            user_msg["images"] = images
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}, *history[-8:], user_msg]

        if settings.network_mode == "fast" and active_mode == "general" and not citations and not route["needs_tools"]:
            async for evt in self._stream_once(role_models["drafter"], messages, num_ctx=settings.num_ctx, temperature=0.3, node="Drafter", detail="stream", citations=citations, trace=trace, warnings=warnings, stop_event=stop_event):
                yield evt
            return

        draft = ""
        yield ("stage", {"step": "drafter", "label": f"Drafter ({role_models['drafter']})", "status": "running"})
        for _ in range(settings.max_tool_steps):
            if stop_event and stop_event.is_set():
                break
            resp = await self.ollama.chat(role_models["drafter"], messages, num_ctx=settings.num_ctx, temperature=0.2, think=False)
            draft = str(resp.get("message", {}).get("content", ""))
            call = extract_tool_call(draft)
            if not call:
                break
            result, approval_evt = await self._execute_tool(call["name"], call["args"], role_models["embedder"])
            if approval_evt:
                pending = result["pending"]
                yield approval_evt
                approved = await self.approvals.wait(pending.approval_id)
                result = self.tools.execute_mutating(call["name"], call["args"]) if approved else {"ok": False, "rejected": True, "message": "User rejected this action."}
                yield ("approval_resolved", {"approval_id": pending.approval_id, "approved": approved, "result": result})
                trace.append({"node": "Tool", "model": call["name"], "detail": "approved" if approved else "rejected", "device": "local"})
            else:
                trace.append({"node": "Tool", "model": call["name"], "detail": "auto", "device": "local"})
            messages.append({"role": "assistant", "content": draft})
            messages.append({"role": "user", "content": f"TOOL_RESULT ({call['name']}): {json.dumps(result)}\nContinue answering the user."})
        trace.append({"node": "Drafter", "model": role_models["drafter"], "detail": "drafted", "device": "GPU"})
        yield ("stage", {"step": "drafter", "label": "Drafter", "status": "done", "trace": trace})

        # 4. Critic / Verifier: Fast (single hot GPU model) vs Deep Relay (keep_alive=0 swap)
        final_parts: list[str] = []
        if settings.network_mode == "deep":
            yield ("stage", {"step": "critic", "label": f"Unloading {role_models['drafter']} → Critic ({role_models['critic']})", "status": "running"})
            await self.ollama.unload_model(role_models["drafter"])
            critic_msgs = [
                {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
                {"role": "user", "content": f"{rag_block}\n\nUSER REQUEST:\n{user_message}\n\nDRAFTER OUTPUT:\n{draft}"},
            ]
            critic_model = role_models["critic"]
        else:
            yield ("stage", {"step": "critic", "label": f"Self-Critique ({role_models['drafter']})", "status": "running"})
            critic_msgs = [*messages, {"role": "assistant", "content": draft}, {"role": "user", "content": SELF_CRITIQUE_INSTRUCTION}]
            critic_model = role_models["drafter"]

        try:
            async for chunk in self.ollama.chat_stream(critic_model, critic_msgs, num_ctx=settings.num_ctx, temperature=0.15, think=False):
                if stop_event and stop_event.is_set(): break
                token = str(chunk.get("message", {}).get("content", ""))
                if token:
                    final_parts.append(token)
                    yield ("token", {"text": token})
        except OllamaError as exc:
            yield ("error", {"message": str(exc)})
            return
        final_text = "".join(final_parts) or draft
        trace.append({"node": "Critic", "model": critic_model, "detail": settings.network_mode, "device": "GPU"})
        yield ("stage", {"step": "critic", "label": "Critic", "status": "done", "trace": trace})
        yield ("done", {"content": final_text, "citations": citations, "trace": trace, "warnings": warnings})
