"""Security unit tests for LocalMesh workspace sandbox and safe AST calculator."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.tools import SecurityError, WorkspaceTools, resolve_safe_path, safe_calculate


def test_path_traversal_attacks_blocked(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    tools = WorkspaceTools(workspace)

    attack_paths = [
        "../../Windows/win.ini",
        "..\\..\\Windows\\System32\\cmd.exe",
        "C:/Windows/win.ini",
        "/etc/passwd",
        "notes/../../../secret.txt",
        "notes/ok.md\x00.txt",
    ]
    for bad in attack_paths:
        with pytest.raises(SecurityError):
            resolve_safe_path(workspace, bad)
        with pytest.raises(SecurityError):
            tools.read_workspace_file(bad)
        with pytest.raises(SecurityError):
            tools.build_preview("write_markdown_note", {"relative_path": bad, "content": "x"})


def test_write_restricted_to_notes_directory(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    tools = WorkspaceTools(workspace)

    with pytest.raises(SecurityError):
        tools.execute_mutating(
            "write_markdown_note",
            {"relative_path": "../study_pdfs/hijack.md", "content": "blocked"},
        )

    res = tools.execute_mutating(
        "write_markdown_note",
        {"relative_path": "Polity/summary.md", "content": "# Article 21"},
    )
    assert res["ok"] is True
    assert res["path"] == "notes/Polity/summary.md"
    read_back = tools.read_workspace_file("notes/Polity/summary.md")
    assert read_back["content"] == "# Article 21"


def test_read_file_cap_at_40kb(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    tools = WorkspaceTools(workspace)
    big_file = workspace / "notes" / "big.txt"
    big_file.write_text("A" * (60 * 1024), encoding="utf-8")

    result = tools.read_workspace_file("notes/big.txt")
    assert result["ok"] is True
    assert result["truncated"] is True
    assert len(result["content"]) == 40 * 1024


def test_safe_calculate_allows_math_and_blocks_code_execution() -> None:
    assert safe_calculate("(12 + 8) * 3 / 2") == {"ok": True, "expression": "(12 + 8) * 3 / 2", "result": 30}
    assert safe_calculate("sqrt(81) + 2**3")["result"] == 17

    malicious = [
        "__import__('os').system('echo pwned')",
        "eval('1+1')",
        "open('C:/Windows/win.ini').read()",
        "(lambda: 1)()",
        "10 ** 999999",
        "__builtins__",
    ]
    for expr in malicious:
        out = safe_calculate(expr)
        assert out["ok"] is False, f"Expression should have been rejected: {expr}"
