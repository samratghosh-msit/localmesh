"""Sandboxed workspace tools, safe AST math evaluator, and approval queue."""

from __future__ import annotations

import ast
import asyncio
import difflib
import math
import operator
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MAX_READ_BYTES = 40 * 1024
MAX_EXPONENT = 1000
MUTATING_TOOLS = {"write_markdown_note", "append_to_note", "rename_workspace_file", "create_folder"}
READ_ONLY_TOOLS = {"list_workspace_files", "read_workspace_file", "search_study_notes", "safe_calculate"}

_BIN_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_SAFE_FUNCS = {
    "abs": abs, "round": round, "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos,
    "tan": math.tan, "log": math.log, "log10": math.log10, "floor": math.floor, "ceil": math.ceil,
}
_SAFE_CONSTS = {"pi": math.pi, "e": math.e}


class SecurityError(PermissionError):
    """Raised when a tool call violates the workspace path sandbox."""


def resolve_safe_path(root: Path, user_path: str) -> Path:
    """Resolve a path strictly inside `root`, rejecting escapes and symlinks."""
    if "\x00" in user_path:
        raise SecurityError("Invalid NUL byte in path.")
    raw = Path(user_path.replace("\\", "/"))
    base = root.resolve()
    resolved = (raw if raw.is_absolute() else base / raw).resolve(strict=False)
    if not resolved.is_relative_to(base):
        raise SecurityError(f"Path '{user_path}' escapes sandboxed workspace.")
    return resolved


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _SAFE_CONSTS:
        return _SAFE_CONSTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_ast(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval_ast(node.left), _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise ValueError(f"Exponent {right} exceeds safety limit ({MAX_EXPONENT}).")
        return float(_BIN_OPS[type(node.op)](left, right))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        if node.func.id in _SAFE_FUNCS:
            return float(_SAFE_FUNCS[node.func.id](*(_eval_ast(a) for a in node.args)))
    raise ValueError(f"Unsupported or disallowed expression element: {type(node).__name__}.")


def safe_calculate(expression: str) -> dict[str, Any]:
    """Safely evaluate arithmetic expressions using Python AST (never eval)."""
    cleaned = expression.strip()
    if not cleaned or len(cleaned) > 200:
        return {"ok": False, "error": "Expression must be between 1 and 200 characters."}
    try:
        result = _eval_ast(ast.parse(cleaned, mode="eval"))
        val: int | float = int(result) if math.isfinite(result) and result.is_integer() else round(result, 10)
        return {"ok": True, "expression": cleaned, "result": val}
    except Exception as exc:
        return {"ok": False, "expression": cleaned, "error": str(exc)}


@dataclass(slots=True)
class PendingApproval:
    """Paused mutating tool call waiting for explicit user confirmation."""

    approval_id: str
    action: str
    target_path: str
    preview: str
    args: dict[str, Any]
    event: asyncio.Event = field(default_factory=asyncio.Event)
    approved: bool = False

    def to_event(self) -> dict[str, Any]:
        """Serialize public fields for SSE approval_required events."""
        return {"approval_id": self.approval_id, "action": self.action, "target_path": self.target_path, "preview": self.preview}


class ApprovalQueue:
    """Async human-in-the-loop gate for mutating workspace tool calls."""

    def __init__(self) -> None:
        self._pending: dict[str, PendingApproval] = {}

    def create(self, action: str, target_path: str, preview: str, args: dict[str, Any]) -> PendingApproval:
        """Register a new pending approval request."""
        item = PendingApproval(uuid.uuid4().hex[:12], action, target_path, preview, args)
        self._pending[item.approval_id] = item
        return item

    def resolve(self, approval_id: str, approved: bool) -> bool:
        """Approve or reject a pending action, waking the waiting coroutine."""
        item = self._pending.get(approval_id)
        if not item:
            return False
        item.approved = approved
        item.event.set()
        return True

    async def wait(self, approval_id: str, timeout: float = 300.0) -> bool:
        """Wait for user approval decision; defaults to False on timeout."""
        item = self._pending.get(approval_id)
        if not item:
            return False
        try:
            await asyncio.wait_for(item.event.wait(), timeout=timeout)
            return item.approved
        except TimeoutError:
            return False
        finally:
            self._pending.pop(approval_id, None)

    def list_pending(self) -> list[dict[str, Any]]:
        """Return currently waiting approval requests."""
        return [item.to_event() for item in self._pending.values()]


class WorkspaceTools:
    """Executes sandboxed read-only and approved mutating workspace operations."""

    def __init__(self, workspace_root: Path, notes_dir: Path | None = None) -> None:
        self.workspace_root = workspace_root.resolve()
        self.notes_dir = (notes_dir or (self.workspace_root / "notes")).resolve()
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self.notes_dir.mkdir(parents=True, exist_ok=True)

    def _rel(self, path: Path) -> str:
        return str(path.relative_to(self.workspace_root)).replace("\\", "/")

    def _note_path(self, rel: str) -> Path:
        target = resolve_safe_path(self.notes_dir, rel)
        return target if target.suffix.lower() in {".md", ".txt", ".csv"} else target.with_suffix(".md")

    def list_workspace_files(self, subfolder: str = "") -> dict[str, Any]:
        """List files and directories inside the sandboxed workspace."""
        target = resolve_safe_path(self.workspace_root, subfolder)
        if not target.exists():
            return {"ok": False, "error": f"Folder not found: {subfolder}"}
        entries = [
            {"path": self._rel(p), "type": "dir" if p.is_dir() else "file", "size": p.stat().st_size if p.is_file() else 0}
            for p in sorted(target.rglob("*"))
        ]
        return {"ok": True, "entries": entries[:200]}

    def read_workspace_file(self, relative_path: str) -> dict[str, Any]:
        """Read a UTF-8 text file inside workspace, capped at 40 KB."""
        target = resolve_safe_path(self.workspace_root, relative_path)
        if not target.is_file():
            return {"ok": False, "error": f"File not found: {relative_path}"}
        data = target.read_bytes()
        return {"ok": True, "path": self._rel(target), "truncated": len(data) > MAX_READ_BYTES, "content": data[:MAX_READ_BYTES].decode("utf-8", errors="replace")}

    def search_study_notes_keyword(self, query: str, subject: str = "") -> dict[str, Any]:
        """Offline keyword fallback search across Markdown/TXT notes."""
        needle, hits = query.strip().lower(), []
        for root in (self.notes_dir, self.workspace_root / "study_pdfs"):
            if not root.exists():
                continue
            for p in root.rglob("*"):
                if not p.is_file() or p.suffix.lower() not in {".md", ".txt"}:
                    continue
                rel = p.relative_to(root)
                subj = rel.parts[0] if len(rel.parts) > 1 else "General"
                if subject and subj.lower() != subject.lower():
                    continue
                text = p.read_text(encoding="utf-8", errors="replace")
                pos = text.lower().find(needle)
                if needle and pos != -1:
                    hits.append({"file": p.name, "subject": subj, "snippet": text[max(0, pos - 80) : pos + 200]})
        return {"ok": True, "hits": hits[:10]}

    def build_preview(self, action: str, args: dict[str, Any]) -> tuple[str, str]:
        """Validate target paths and return (target_display, preview_text)."""
        if action in {"write_markdown_note", "append_to_note"}:
            target = self._note_path(str(args.get("relative_path", "")))
            old = target.read_text(encoding="utf-8", errors="replace") if target.exists() else ""
            content = str(args.get("content", ""))
            new = content if action == "write_markdown_note" else (f"{old}\n{content}" if old else content)
            diff = "\n".join(difflib.unified_diff(old.splitlines(), new.splitlines(), fromfile="before", tofile="after", lineterm=""))
            return self._rel(target), diff or new[:1500]
        if action == "rename_workspace_file":
            old_p = resolve_safe_path(self.workspace_root, str(args.get("old_path", "")))
            new_p = resolve_safe_path(self.workspace_root, str(args.get("new_path", "")))
            return f"{self._rel(old_p)} -> {self._rel(new_p)}", f"Rename '{self._rel(old_p)}' to '{self._rel(new_p)}'"
        if action == "create_folder":
            target = resolve_safe_path(self.workspace_root, str(args.get("relative_path", "")))
            return self._rel(target), f"Create directory workspace/{self._rel(target)}"
        raise ValueError(f"Unknown mutating tool: {action}")

    def execute_mutating(self, action: str, args: dict[str, Any]) -> dict[str, Any]:
        """Execute a mutating action AFTER user approval has been granted."""
        if action == "write_markdown_note":
            target = self._note_path(str(args.get("relative_path", "")))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(str(args.get("content", "")), encoding="utf-8")
            return {"ok": True, "path": self._rel(target)}
        if action == "append_to_note":
            target = self._note_path(str(args.get("relative_path", "")))
            target.parent.mkdir(parents=True, exist_ok=True)
            old = target.read_text(encoding="utf-8", errors="replace") if target.exists() else ""
            sep = "\n" if old and not old.endswith("\n") else ""
            target.write_text(old + sep + str(args.get("content", "")), encoding="utf-8")
            return {"ok": True, "path": self._rel(target)}
        if action == "rename_workspace_file":
            old_p = resolve_safe_path(self.workspace_root, str(args.get("old_path", "")))
            new_p = resolve_safe_path(self.workspace_root, str(args.get("new_path", "")))
            if not old_p.exists():
                return {"ok": False, "error": f"Source not found: {args.get('old_path')}"}
            new_p.parent.mkdir(parents=True, exist_ok=True)
            old_p.rename(new_p)
            return {"ok": True, "path": self._rel(new_p)}
        if action == "create_folder":
            target = resolve_safe_path(self.workspace_root, str(args.get("relative_path", "")))
            target.mkdir(parents=True, exist_ok=True)
            return {"ok": True, "path": self._rel(target)}
        return {"ok": False, "error": f"Unsupported action: {action}"}
