"""Pi-lens style instant syntax check extension (`extensions/code_check.py`).

Automatically validates `.py` (via `ast.parse`) and `.json` (via `json.loads`)
immediately after every successful `write` or `edit` tool call.
- Zero external dependencies (pure Python stdlib).
- Silent (zero extra tokens) when the edited file has valid syntax.
- Immediately appends exact line/column syntax errors to the tool result so the
  agent fixes mistakes on the next step without waiting for a manual test run.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

from extensions import ExtensionContext, ExtensionRegistry


def _extract_path(fn_args: Any) -> str:
    if isinstance(fn_args, dict):
        return str(fn_args.get("path") or "").strip()
    if isinstance(fn_args, str) and fn_args.strip():
        try:
            parsed = json.loads(fn_args)
            if isinstance(parsed, dict):
                return str(parsed.get("path") or "").strip()
        except json.JSONDecodeError:
            return ""
    return ""


def _after_tool_check(
    fn_name: str,
    fn_args: Any,
    result: str,
    ctx: ExtensionContext,
) -> str | None:
    if fn_name not in ("write", "edit"):
        return None
    if not result or result.startswith("Error:"):
        return None

    raw_path = _extract_path(fn_args)
    if not raw_path:
        return None

    path = Path(raw_path)
    if not path.is_absolute():
        path = (ctx.workspace_root / path).resolve()
    if not path.is_file():
        return None

    suffix = path.suffix.lower()
    if suffix == ".py":
        try:
            source = path.read_text(encoding="utf-8")
            ast.parse(source, filename=str(path))
        except SyntaxError as exc:
            loc = f"line {exc.lineno}" + (f", col {exc.offset}" if exc.offset else "")
            return (
                f"[code_check] Python SyntaxError in {path.name} ({loc}): {exc.msg}. "
                "Please fix this syntax error before finishing."
            )
        except OSError:
            return None
    elif suffix == ".json":
        try:
            source = path.read_text(encoding="utf-8")
            json.loads(source)
        except json.JSONDecodeError as exc:
            return (
                f"[code_check] JSON syntax error in {path.name} "
                f"(line {exc.lineno}, col {exc.colno}): {exc.msg}. "
                "Please fix this JSON error before finishing."
            )
        except OSError:
            return None

    return None


def setup(api: ExtensionRegistry) -> None:
    """Register post-edit Python/JSON syntax validation hook."""
    api.on("after_tool", _after_tool_check)
