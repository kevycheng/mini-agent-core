"""Session persistence for mini-agent (JSONL files under ./sessions/)."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_SESSIONS_DIR = Path("sessions")


def new_session_id() -> str:
    """Generate a unique OpenCode-compatible session ID."""
    return f"ses_{uuid.uuid4().hex[:16]}"


def _validate_session_id(session_id: str) -> str:
    """Reject session IDs that could escape the sessions directory.

    Blocks path separators, parent-traversal and empty ids. Deliberately does
    NOT force the canonical `ses_<16 hex>` shape so legacy/manual ids (e.g.
    `ses_r1` in tests and old session files) keep working.
    """
    sid = str(session_id or "").strip()
    if not sid or ".." in sid or "/" in sid or "\\" in sid or "\x00" in sid:
        raise ValueError(f"Invalid session_id: {session_id!r}")
    return sid


def _restrict_file_acl(path: Path) -> bool:
    """Best-effort tighten file permissions for secret-bearing local files.

    Windows: a single `icacls` invocation removes inheritance and grants
    only the current user (deny others) — one command, so there is no
    intermediate window where the file has neither inherited nor explicit
    access.
    POSIX: `chmod 0600`. Never raises — returns False on any failure so callers
    (e.g. `.env` / `providers.json` writers) can continue degraded.
    """
    try:
        if not path.is_file():
            return False
        if platform.system() == "Windows":
            user = os.getenv("USERNAME") or ""
            if not user:
                return False
            # Single instruction: drop inherited ACEs and grant the current
            # user explicit (R,W) in the same call (no two-step gap).
            r = subprocess.run(
                ["icacls", str(path), "/inheritance:r", "/grant:r", f"{user}:(R,W)"],
                capture_output=True, timeout=10, check=False,
            )
            return r.returncode == 0
        os.chmod(path, 0o600)
        return True
    except Exception:
        return False


def _atomic_write_text(path: Path, text: str, *, restrict_acl: bool = False) -> None:
    """Write `text` to `path` atomically (same-dir temp file + os.replace).

    A crash/power loss mid-write can no longer truncate the previous good copy.
    With `restrict_acl=True` the replaced file is also permission-tightened
    (best-effort; see `_restrict_file_acl`).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    if restrict_acl:
        _restrict_file_acl(path)


def _session_file(session_id: str, sessions_dir: Path = DEFAULT_SESSIONS_DIR) -> Path:
    return sessions_dir / f"{_validate_session_id(session_id)}.jsonl"


def _transcript_file(session_id: str, sessions_dir: Path = DEFAULT_SESSIONS_DIR) -> Path:
    """Companion append-only UI transcript (non-.jsonl so list_sessions never globs it)."""
    return sessions_dir / f"{_validate_session_id(session_id)}.transcript"


def append_transcript(
    session_id: str,
    entry: dict[str, Any],
    sessions_dir: Path = DEFAULT_SESSIONS_DIR,
) -> Path:
    """Append one visible UI message entry to the session's permanent transcript."""
    sessions_dir.mkdir(parents=True, exist_ok=True)
    path = _transcript_file(session_id, sessions_dir)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return path


def save_transcript(
    session_id: str,
    entries: list[dict[str, Any]],
    sessions_dir: Path = DEFAULT_SESSIONS_DIR,
) -> Path:
    """Write the full visible UI transcript for a session."""
    path = _transcript_file(session_id, sessions_dir)
    lines = [json.dumps(e, ensure_ascii=False) for e in entries]
    _atomic_write_text(path, ("\n".join(lines) + "\n") if lines else "")
    return path


def load_transcript(
    session_id: str,
    sessions_dir: Path = DEFAULT_SESSIONS_DIR,
) -> list[dict[str, Any]]:
    """Load the permanent UI transcript for a session (empty list if none exists)."""
    path = _transcript_file(session_id, sessions_dir)
    if not path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                entries.append(obj)
    except (OSError, json.JSONDecodeError):
        pass
    return entries


def save_session(
    session_id: str,
    messages: list[dict[str, Any]],
    *,
    model: str = "",
    cwd: str | None = None,
    sessions_dir: Path = DEFAULT_SESSIONS_DIR,
) -> Path:
    """Persist metadata and conversation messages to a JSONL file."""
    sessions_dir.mkdir(parents=True, exist_ok=True)
    path = _session_file(session_id, sessions_dir)

    now_iso = datetime.now().astimezone().isoformat(timespec="seconds")
    created_at = now_iso
    saved_cwd = cwd or os.getcwd()
    saved_title = ""
    saved_preview = ""
    if path.exists():
        try:
            first_line = path.read_text(encoding="utf-8").splitlines()[0]
            existing_meta = json.loads(first_line)
            if isinstance(existing_meta, dict) and existing_meta.get("_meta"):
                created_at = existing_meta.get("created_at", now_iso)
                if cwd is None and existing_meta.get("cwd"):
                    saved_cwd = str(existing_meta["cwd"])
                if existing_meta.get("title"):
                    saved_title = str(existing_meta["title"])
                if existing_meta.get("preview"):
                    saved_preview = str(existing_meta["preview"])
        except (OSError, IndexError, json.JSONDecodeError):
            pass

    preview = ""
    for msg in messages:
        if msg.get("role") == "user":
            raw_c = msg.get("content")
            if isinstance(raw_c, list):
                content = " ".join(
                    str(p.get("text") or "").strip()
                    for p in raw_c
                    if isinstance(p, dict) and p.get("type") == "text"
                ).strip()
            else:
                content = str(raw_c or "").strip()
            if content and not content.startswith("<previous_summary>"):
                preview = content.replace("\n", " ")[:60]
                break
    if not preview:
        preview = saved_preview

    meta = {
        "_meta": True,
        "session_id": session_id,
        "title": saved_title,
        "model": model,
        "cwd": saved_cwd,
        "created_at": created_at,
        "updated_at": now_iso,
        "message_count": len(messages),
        "preview": preview,
    }

    lines = [json.dumps(meta, ensure_ascii=False)]
    for msg in messages:
        lines.append(json.dumps(msg, ensure_ascii=False))

    _atomic_write_text(path, "\n".join(lines) + "\n")
    return path


def load_session(
    session_id_or_prefix: str,
    sessions_dir: Path = DEFAULT_SESSIONS_DIR,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Load a session by exact ID or unique prefix.

    Returns (session_id, messages, metadata).
    """
    if not sessions_dir.exists():
        raise FileNotFoundError("No saved sessions directory found.")

    exact = _session_file(session_id_or_prefix, sessions_dir)
    if exact.exists():
        target = exact
    else:
        matches = sorted(sessions_dir.glob(f"{session_id_or_prefix}*.jsonl"))
        if not matches:
            raise FileNotFoundError(
                f"No session found matching '{session_id_or_prefix}'."
            )
        if len(matches) > 1:
            names = ", ".join(p.stem for p in matches[:5])
            raise ValueError(
                f"Ambiguous session prefix '{session_id_or_prefix}'. "
                f"Matches: {names}"
            )
        target = matches[0]

    raw_lines = [
        line for line in target.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    meta: dict[str, Any] = {"session_id": target.stem}
    messages: list[dict[str, Any]] = []
    for idx, line in enumerate(raw_lines):
        obj = json.loads(line)
        if idx == 0 and isinstance(obj, dict) and obj.get("_meta"):
            meta = obj
        else:
            messages.append(obj)

    return meta.get("session_id", target.stem), messages, meta


def list_sessions(
    sessions_dir: Path = DEFAULT_SESSIONS_DIR,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """List saved sessions sorted by most recently updated first."""
    if not sessions_dir.exists():
        return []

    entries: list[dict[str, Any]] = []
    for path in sessions_dir.glob("*.jsonl"):
        try:
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                first_line = fh.readline().strip()
            if not first_line:
                continue
            first = json.loads(first_line)
            if isinstance(first, dict) and first.get("_meta"):
                meta = first
            else:
                meta = {
                    "session_id": path.stem,
                    "updated_at": datetime.fromtimestamp(
                        path.stat().st_mtime
                    ).isoformat(timespec="seconds"),
                    "message_count": 0,
                    "preview": "",
                }
            meta["_mtime"] = path.stat().st_mtime
            entries.append(meta)
        except (OSError, json.JSONDecodeError):
            continue

    entries.sort(
        key=lambda e: (e.get("updated_at", ""), e.get("_mtime", 0)),
        reverse=True,
    )
    for e in entries:
        e.pop("_mtime", None)
    return entries[:limit]


def get_latest_session_id(sessions_dir: Path = DEFAULT_SESSIONS_DIR) -> str | None:
    """Return the most recently updated session ID, or None if none exist."""
    sessions = list_sessions(sessions_dir=sessions_dir, limit=1)
    if not sessions:
        return None
    return sessions[0].get("session_id")


def rename_session(
    session_id: str,
    new_title: str,
    sessions_dir: Path = DEFAULT_SESSIONS_DIR,
) -> dict[str, Any]:
    """Update the display title in a session's metadata header."""
    sid, messages, meta = load_session(session_id, sessions_dir)
    path = _session_file(sid, sessions_dir)
    meta = dict(meta)
    meta["_meta"] = True
    meta["session_id"] = sid
    meta["title"] = new_title.strip()[:80]

    lines = [json.dumps(meta, ensure_ascii=False)]
    for msg in messages:
        lines.append(json.dumps(msg, ensure_ascii=False))
    _atomic_write_text(path, "\n".join(lines) + "\n")
    return meta


def delete_session(
    session_id: str,
    sessions_dir: Path = DEFAULT_SESSIONS_DIR,
) -> str:
    """Delete a saved session file by exact ID or unique prefix."""
    sid, _, _ = load_session(session_id, sessions_dir)
    path = _session_file(sid, sessions_dir)
    if path.exists():
        path.unlink()
    tpath = _transcript_file(sid, sessions_dir)
    if tpath.exists():
        tpath.unlink()
    return sid
