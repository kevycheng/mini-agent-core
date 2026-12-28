"""Core 4 tools for mini-agent (Pi Agent minimalist design): read, write, edit, bash."""

from __future__ import annotations

import base64
import fnmatch
import json
import locale
import os
import re
import signal
import subprocess
from pathlib import Path
from typing import Any, Callable, Iterator

BASH_TIMEOUT_SECONDS = 60
BASH_MAX_TIMEOUT_SECONDS = 600
BASH_MAX_OUTPUT_CHARS = 8_000
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB
SEARCH_IGNORE_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".svn",
        ".hg",
        ".vs",
        "__pycache__",
        "node_modules",
        ".venv",
        "venv",
        "target",
        "release",
        "debug",
        "rel_vc142",
        "release_6ch",
        "x64",
        "x86",
    }
)
SEARCH_BINARY_EXTS: frozenset[str] = frozenset(
    {
        ".dll",
        ".exe",
        ".pdb",
        ".obj",
        ".lib",
        ".ipdb",
        ".iobj",
        ".dmp",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".zip",
        ".7z",
        ".rar",
        ".tar",
        ".gz",
        ".pdf",
        ".bin",
        ".res",
        ".tlog",
        ".pch",
    }
)
IMAGE_RESULT_PREFIX = "[Image: "
SENSITIVE_FILENAMES: frozenset[str] = frozenset(
    {
        ".env",
        ".env.local",
        ".env.production",
        ".env.development",
        ".env.staging",
        "id_rsa",
        "id_ed25519",
        "id_dsa",
        "credentials.json",
        "secrets.json",
        "providers.json",
        ".npmrc",
        ".pypirc",
        ".git-credentials",
        ".netrc",
        "_netrc",
    }
)
SENSITIVE_ALLOWED_NAMES: frozenset[str] = frozenset(
    {
        ".env.example",
        ".env.sample",
        ".env.template",
    }
)
SENSITIVE_EXTS: frozenset[str] = frozenset(
    {".pem", ".key", ".pfx", ".p12", ".jks"}
)
_SECRET_TOKEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\bgsk_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
)
_SECRET_KV_PATTERN = re.compile(
    r"(?i)(\b(?:LLM_API_KEY|OPENAI_API_KEY|GEMINI_API_KEY|ANTHROPIC_API_KEY|"
    r"API_KEY|SECRET_KEY|ACCESS_TOKEN|AUTH_TOKEN|PRIVATE_KEY|PASSWORD|PASSWD)"
    r"\s*[:=]\s*['\"]?)([^\s'\"`,;]{8,})(['\"]?)"
)


def is_sensitive_path(path: Path) -> bool:
    """Return True if `path` looks like a secret/credential file that should not be read."""
    name = path.name.lower()
    if name in SENSITIVE_ALLOWED_NAMES:
        return False
    if name in SENSITIVE_FILENAMES or name.startswith(".env."):
        return True
    if path.suffix.lower() in SENSITIVE_EXTS:
        return True
    return False


def resolve_allowed_roots(
    workspace_root: Path,
    allowed_paths: list[str] | None = None,
    *,
    extra_roots: list[Path] | None = None,
) -> list[Path]:
    """Build normalized, deduplicated list of allowed root directories for Workspace Jail."""
    ws = workspace_root.expanduser().resolve()
    candidates: list[Path] = [ws]

    raw_paths: list[str] = list(allowed_paths or [])
    env_extra = os.getenv("MINI_AGENT_ALLOWED_PATHS", "").strip()
    if env_extra:
        raw_paths.extend(p.strip() for p in env_extra.split(os.pathsep) if p.strip())

    for raw in raw_paths:
        p = Path(raw).expanduser()
        if not p.is_absolute():
            p = ws / p
        try:
            candidates.append(p.resolve())
        except OSError:
            continue

    for extra in extra_roots or []:
        try:
            candidates.append(extra.expanduser().resolve())
        except OSError:
            continue

    roots: list[Path] = []
    seen: set[str] = set()
    for r in candidates:
        key = os.path.normcase(str(r))
        if key not in seen:
            seen.add(key)
            roots.append(r)
    return roots


def is_path_within_roots(target: Path, roots: list[Path]) -> bool:
    """Return True if `target` (after resolving symlinks & '..') is inside any allowed root."""
    try:
        resolved = target.expanduser().resolve()
    except OSError:
        return False

    norm_target = os.path.normcase(str(resolved))
    for root in roots:
        try:
            resolved_root = root.expanduser().resolve()
        except OSError:
            continue
        if resolved.is_relative_to(resolved_root):
            return True
        norm_root = os.path.normcase(str(resolved_root))
        if norm_target == norm_root or norm_target.startswith(norm_root.rstrip("\\/") + os.sep):
            return True
    return False


def _get_windows_documents_dir() -> Path | None:
    """Resolve the real Windows Documents folder (handles OneDrive redirection)."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        import uuid

        class _GUID(ctypes.Structure):
            _fields_ = [
                ("Data1", ctypes.c_uint32),
                ("Data2", ctypes.c_uint16),
                ("Data3", ctypes.c_uint16),
                ("Data4", ctypes.c_ubyte * 8),
            ]

        folder_id = uuid.UUID("{FDD39AD0-238F-46AF-ADB4-6C85480369C7}")
        guid = _GUID(
            folder_id.time_low,
            folder_id.time_mid,
            folder_id.time_hi_version,
            (ctypes.c_ubyte * 8)(*folder_id.bytes[8:]),
        )
        ptr = ctypes.c_wchar_p()
        hr = ctypes.windll.shell32.SHGetKnownFolderPath(
            ctypes.byref(guid), 0, None, ctypes.byref(ptr)
        )
        if hr == 0 and ptr.value:
            val = Path(ptr.value)
            ctypes.windll.ole32.CoTaskMemFree(ptr)
            return val
    except Exception:
        pass
    return None


def is_high_risk_path(resolved: Path) -> bool:
    """Return True if `resolved` falls inside a protected OS or user credential directory."""
    try:
        target = resolved.expanduser().resolve()
    except OSError:
        return True

    home = Path.home().resolve()
    cred_dirs = [
        home / ".ssh",
        home / ".aws",
        home / ".gnupg",
        home / ".kube",
        home / ".docker",
        home / ".config" / "git",
        home / "Documents" / "PowerShell",
        home / "Documents" / "WindowsPowerShell",
    ]
    win_docs = _get_windows_documents_dir()
    if win_docs is not None:
        cred_dirs.extend(
            [
                win_docs / "PowerShell",
                win_docs / "WindowsPowerShell",
            ]
        )
    if is_path_within_roots(target, cred_dirs):
        return True
    low_name = target.name.lower()
    if low_name.endswith("_profile.ps1") or low_name in {
        ".git-credentials",
        ".gitconfig",
        ".netrc",
        "_netrc",
        ".bashrc",
        ".zshrc",
        ".profile",
        ".bash_profile",
        "profile.ps1",
    }:
        return True

    if os.name == "nt":
        sys_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
        win_protected = [
            sys_root,
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")),
            Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")),
            Path(os.environ.get("ProgramData", r"C:\ProgramData")),
            Path(r"C:\System Volume Information"),
        ]
        if is_path_within_roots(target, win_protected):
            return True
        # Protect ~/AppData (browser cookies, tokens, roaming secrets) except Local\Temp
        appdata = home / "AppData"
        temp_dir = appdata / "Local" / "Temp"
        if is_path_within_roots(target, [appdata]) and not is_path_within_roots(
            target, [temp_dir]
        ):
            return True
    else:
        posix_protected = [
            Path("/etc"),
            Path("/usr"),
            Path("/bin"),
            Path("/sbin"),
            Path("/boot"),
            Path("/sys"),
            Path("/proc"),
        ]
        if is_path_within_roots(target, posix_protected):
            return True

    return False


def resolve_workspace_path(
    raw_path: str,
    allowed_roots: list[Path] | None,
) -> Path:
    """Resolve `raw_path` relative to `allowed_roots[0]` (workspace root) when not absolute."""
    p = Path(raw_path).expanduser()
    if not p.is_absolute() and allowed_roots:
        p = allowed_roots[0] / p
    return p


def check_workspace_path(
    raw_path: str,
    allowed_roots: list[Path] | None,
    *,
    action: str,
    ask_user_callback: Callable[[str, list[str]], str] | None = None,
    session_approved_roots: list[Path] | None = None,
    turbo_mode: bool = False,
) -> str | None:
    """Return an error string if `raw_path` escapes Workspace Jail, else None.

    Policy for paths outside `allowed_roots`:
    - High-risk OS / credential directories -> hard deny (never prompt).
    - Ordinary outside paths -> ask_user confirmation when interactive
      (allow once / allow folder for this session / deny); hard deny when non-interactive.
    """
    if allowed_roots is None or not allowed_roots:
        return None
    p = resolve_workspace_path(raw_path, allowed_roots)
    try:
        resolved = p.resolve()
    except OSError as exc:
        return f"Error: Invalid path '{raw_path}': {exc}"

    if is_path_within_roots(resolved, allowed_roots):
        return None
    if session_approved_roots and is_path_within_roots(resolved, session_approved_roots):
        return None

    # Red zone: high-risk OS or credential directory -> hard deny (even in Turbo mode)
    if is_high_risk_path(resolved):
        return (
            f"Error: Access denied — '{raw_path}' is inside a high-risk protected "
            f"system or credential directory (resolved: '{resolved}')."
        )

    # Yellow zone: ordinary directory outside workspace -> auto-allow in Turbo mode
    if turbo_mode:
        return None

    # Yellow zone in Safe mode -> ask user if interactive
    if ask_user_callback is not None:
        grant_dir = resolved if resolved.is_dir() else resolved.parent
        opt_once = "允許這次"
        opt_dir = f"本輪允許此資料夾 ({grant_dir.name or str(grant_dir)})"
        opt_deny = "拒絕"
        question = (
            f"安全確認：Agent 請求 {action} 工作區外的路徑\n"
            f"目標：{resolved}\n"
            f"目錄：{grant_dir}"
        )
        try:
            choice = (ask_user_callback(question, [opt_once, opt_dir, opt_deny]) or "").strip()
        except Exception as exc:
            return f"Error: Access denied (confirmation failed for '{raw_path}': {exc})."

        if choice == opt_once:
            return None
        if choice == opt_dir or choice.startswith("本輪允許此資料夾"):
            if session_approved_roots is not None:
                if not is_path_within_roots(grant_dir, session_approved_roots):
                    session_approved_roots.append(grant_dir)
            return None
        return (
            f"Error: Access denied by user — cannot {action} '{raw_path}' "
            f"outside workspace jail (resolved: '{resolved}')."
        )

    roots_preview = ", ".join(str(r) for r in allowed_roots[:4])
    if len(allowed_roots) > 4:
        roots_preview += f", ... (+{len(allowed_roots) - 4} more)"
    return (
        f"Error: Access denied — cannot {action} '{raw_path}' outside workspace jail "
        f"(resolved: '{resolved}'). Allowed roots: {roots_preview}. "
        "Switch workspace or add the directory to profile 'allowed_paths'."
    )


def redact_secrets(text: str) -> str:
    """Mask common API keys and secret assignments before returning tool output to an LLM."""
    if not text:
        return text
    redacted = text
    for pat in _SECRET_TOKEN_PATTERNS:
        redacted = pat.sub("***REDACTED***", redacted)

    def _mask_kv(match: re.Match[str]) -> str:
        prefix, val, suffix = match.group(1), match.group(2), match.group(3)
        low = val.lower()
        if low.startswith(("your-", "your_", "example", "placeholder", "***")):
            return match.group(0)
        return f"{prefix}***REDACTED***{suffix}"

    return _SECRET_KV_PATTERN.sub(_mask_kv, redacted)
IMAGE_MIME_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


def truncate_head_tail(text: str, max_chars: int = BASH_MAX_OUTPUT_CHARS) -> str:
    """Truncate long text while keeping both head and tail sections."""
    if len(text) <= max_chars:
        return text

    omitted = len(text) - max_chars
    marker = f"\n\n... [truncated {omitted} chars; total {len(text)} chars] ...\n\n"
    keep = max_chars - len(marker)
    if keep <= 0:
        return text[:max_chars]

    head_len = keep // 2
    tail_len = keep - head_len
    return f"{text[:head_len]}{marker}{text[-tail_len:]}"


def tool_read(
    path: str,
    offset: int = 1,
    limit: int = 200,
    allowed_roots: list[Path] | None = None,
    ask_user_callback: Callable[[str, list[str]], str] | None = None,
    session_approved_roots: list[Path] | None = None,
    turbo_mode: bool = False,
) -> str:
    """Read a text file with 1-based line offset and line limit, or inspect an image."""
    jail_err = check_workspace_path(
        path,
        allowed_roots,
        action="read",
        ask_user_callback=ask_user_callback,
        session_approved_roots=session_approved_roots,
        turbo_mode=turbo_mode,
    )
    if jail_err is not None:
        return jail_err
    file_path = resolve_workspace_path(path, allowed_roots)
    if not file_path.exists():
        return f"Error: File not found: {path}"
    if file_path.is_dir():
        return f"Error: Path is a directory, not a file: {path}"
    if is_sensitive_path(file_path):
        return (
            f"Error: Access denied — '{path}' is protected as a sensitive "
            "credential/secret file and cannot be sent to the LLM."
        )

    mime = IMAGE_MIME_TYPES.get(file_path.suffix.lower())
    if mime is not None:
        try:
            size_bytes = file_path.stat().st_size
        except OSError as exc:
            return f"Error reading image '{path}': {exc}"
        if size_bytes == 0:
            return f"Error: Image file '{path}' is empty (0 bytes)."
        if size_bytes > MAX_IMAGE_BYTES:
            return (
                f"Error: Image file '{path}' is too large ({size_bytes} bytes; "
                f"max {MAX_IMAGE_BYTES} bytes)."
            )
        return (
            f"{IMAGE_RESULT_PREFIX}{path} | {mime} | {size_bytes} bytes]\n"
            "Image attached in the following user message for visual inspection."
        )

    if offset < 1:
        return "Error: offset must be >= 1."
    if limit < 1:
        return "Error: limit must be >= 1."

    try:
        content = file_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return f"Error reading file '{path}': {exc}"

    lines = content.splitlines()
    total_lines = len(lines)
    if total_lines == 0:
        return f"File '{path}' is empty (0 lines)."

    start_idx = offset - 1
    if start_idx >= total_lines:
        return (
            f"Error: offset {offset} exceeds total lines ({total_lines}) "
            f"in '{path}'."
        )

    end_idx = min(start_idx + limit, total_lines)
    numbered_lines = [
        f"{line_no}: {line}"
        for line_no, line in enumerate(lines[start_idx:end_idx], start=offset)
    ]
    header = f"[File: {path} | Lines {offset}-{end_idx} of {total_lines}]"
    footer = ""
    if end_idx < total_lines:
        footer = (
            f"\n[More lines available. Use offset={end_idx + 1} to continue reading.]"
        )
    return redact_secrets(header + "\n" + "\n".join(numbered_lines) + footer)


def tool_write(
    path: str,
    content: str,
    allowed_roots: list[Path] | None = None,
    ask_user_callback: Callable[[str, list[str]], str] | None = None,
    session_approved_roots: list[Path] | None = None,
    turbo_mode: bool = False,
) -> str:
    """Create or overwrite a text file, creating parent directories if needed."""
    jail_err = check_workspace_path(
        path,
        allowed_roots,
        action="write",
        ask_user_callback=ask_user_callback,
        session_approved_roots=session_approved_roots,
        turbo_mode=turbo_mode,
    )
    if jail_err is not None:
        return jail_err
    file_path = resolve_workspace_path(path, allowed_roots)
    if is_sensitive_path(file_path):
        return (
            f"Error: Access denied — '{path}' is protected as a sensitive "
            "credential/secret file and cannot be modified by the agent."
        )
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")
    except OSError as exc:
        return f"Error writing file '{path}': {exc}"

    line_count = len(content.splitlines())
    byte_count = len(content.encode("utf-8"))
    return f"Successfully wrote {byte_count} bytes ({line_count} lines) to '{path}'."


def tool_edit(
    path: str,
    old_text: str,
    new_text: str,
    allowed_roots: list[Path] | None = None,
    ask_user_callback: Callable[[str, list[str]], str] | None = None,
    session_approved_roots: list[Path] | None = None,
    turbo_mode: bool = False,
) -> str:
    """Replace a unique exact substring in a file.

    Returns an error if old_text is empty, not found, or matches multiple times
    so the model can inspect and retry with more surrounding context.
    """
    if not old_text:
        return "Error: old_text must not be empty."

    jail_err = check_workspace_path(
        path,
        allowed_roots,
        action="edit",
        ask_user_callback=ask_user_callback,
        session_approved_roots=session_approved_roots,
        turbo_mode=turbo_mode,
    )
    if jail_err is not None:
        return jail_err

    file_path = resolve_workspace_path(path, allowed_roots)
    if not file_path.exists():
        return f"Error: File not found: {path}"
    if file_path.is_dir():
        return f"Error: Path is a directory, not a file: {path}"
    if is_sensitive_path(file_path):
        return (
            f"Error: Access denied — '{path}' is protected as a sensitive "
            "credential/secret file and cannot be sent to the LLM."
        )

    try:
        content = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        return f"Error reading file '{path}': {exc}"

    occurrences = content.count(old_text)
    if occurrences == 0:
        return (
            f"Error: old_text not found in '{path}'. "
            "Read the file again and provide an exact matching snippet."
        )
    if occurrences > 1:
        return (
            f"Error: old_text matched {occurrences} times in '{path}'. "
            "Provide more surrounding context so the match is unique."
        )

    updated = content.replace(old_text, new_text, 1)
    try:
        file_path.write_text(updated, encoding="utf-8")
    except OSError as exc:
        return f"Error writing file '{path}': {exc}"

    return f"Successfully edited '{path}' (replaced 1 unique occurrence)."


def decode_process_output(data: bytes | str | None) -> str:
    """Decode subprocess bytes preferring UTF-8, falling back to system locale (e.g. CP932/CP950)."""
    if not data:
        return ""
    if isinstance(data, str):
        return data
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        fallback_enc = locale.getpreferredencoding(False) or "mbcs"
        try:
            return data.decode(fallback_enc)
        except (LookupError, UnicodeDecodeError):
            return data.decode("utf-8", errors="replace")


def _terminate_process_tree(proc: subprocess.Popen[Any]) -> None:
    """Force-terminate a subprocess and its entire child process tree."""
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except OSError:
            proc.kill()


DEFAULT_RED_COMMAND_PATTERNS: tuple[tuple[str, str], ...] = (
    ("disk format", r"\bformat\s+[a-z]:"),
    ("diskpart", r"\bdiskpart\b"),
    ("root wipe", r"\brm\s+-[a-z]*r[a-z]*f[a-z]*\s+(?:/(?:\*|\s|$)|[a-z]:\\?(?:\s|$))"),
    ("drive wipe", r"\b(?:rd|rmdir)\s+/s\s+/q\s+[a-z]:\\?(?:\s|$)"),
    ("system shutdown", r"\b(?:shutdown\s+/(?:s|r|f)\b|Stop-Computer\b|Restart-Computer\b)"),
    (
        "read sensitive credential file",
        r"\b(?:type|cat|more|less|head|tail|Get-Content|gc)\b[^\n|;&]*(?:^|[\s\"'\\/])"
        r"(?:\.env(?:\.local|\.production|\.development|\.staging)?|id_rsa|id_ed25519|id_dsa|credentials\.json|secrets\.json|providers\.json)(?:[\s\"']|$)",
    ),
)

DEFAULT_YELLOW_COMMAND_PATTERNS: tuple[tuple[str, str], ...] = (
    (
        "recursive delete",
        r"\b(?:rm\s+(?:-[a-z]*r|--recursive\b)|Remove-Item\b[^\n|;&]*-Recurse|ri\b[^\n|;&]*-Recurse|(?:rd|rmdir)\s+/s\b|erase\s+/s\b|del\s+/(?:s|f)\b)",
    ),
    ("git push", r"\bgit(?:\.exe)?\s+(?:(?:-\S+|\S+)\s+)*?push(?=\s|$|[|;&])"),
    ("git reset --hard", r"\bgit\s+reset\s+--hard\b"),
    ("git clean -f", r"\bgit\s+clean\s+-[a-z]*f"),
    ("process termination", r"\b(?:taskkill|Stop-Process)\b"),
    ("registry/service change", r"\b(?:reg\s+(?:delete|add)|sc\s+(?:delete|stop)|net\s+stop)\b"),
)

# Yellow categories that are irreversible / cross-machine and must be confirmed
# even in Turbo mode. Turbo only auto-allows the remaining categories; this keeps
# Turbo fast without ever silently pushing to a remote or deleting a tree.
TURBO_ASK_COMMAND_LABELS: frozenset[str] = frozenset(
    {"git push", "recursive delete", "git clean -f"}
)


def check_blocked_command(
    command: str,
    blocked_patterns: list[str] | None = None,
) -> str | None:
    """Return the first matched guardrail pattern if `command` is blocked, else None."""
    if not blocked_patterns:
        return None
    for pattern in blocked_patterns:
        try:
            if re.search(pattern, command, re.IGNORECASE):
                return pattern
        except re.error:
            if pattern.lower() in command.lower():
                return pattern
    return None


_YELLOW_COMMAND_LABELS_ZH: dict[str, str] = {
    "recursive delete": "刪除檔案或整個資料夾（刪除後無法復原）",
    "git push": "推送程式碼到遠端 Git 倉庫",
    "git reset --hard": "強制還原 Git 變更（未提交的修改將遺失）",
    "git clean -f": "強制清除未追蹤檔案（刪除後無法復原）",
    "process termination": "強制結束執行中的背景程式",
    "registry/service change": "修改 Windows 登錄檔或系統服務",
}


def check_command_safety(
    command: str,
    *,
    reason: str = "",
    blocked_patterns: list[str] | None = None,
    turbo_mode: bool = False,
    ask_user_callback: Callable[[str, list[str]], str] | None = None,
    session_approved_commands: set[str] | None = None,
    enforce_default_guardrails: bool = True,
) -> str | None:
    """Evaluate bash command against Red (always deny) and Yellow (ask in Safe, auto in Turbo) rules."""
    matched = check_blocked_command(command, blocked_patterns)
    if matched is not None:
        return (
            f"Error: Command blocked by agent safety guardrail "
            f"(matched pattern: '{matched}')."
        )

    if not enforce_default_guardrails:
        return None

    for label, pattern in DEFAULT_RED_COMMAND_PATTERNS:
        if re.search(pattern, command, re.IGNORECASE):
            return (
                f"Error: Command blocked by high-risk red-zone guardrail "
                f"({label}). This command is disallowed even in Turbo mode."
            )

    # Collect every Yellow category first. In Turbo mode ordinary Yellow
    # commands auto-run, but EVERY irreversible category (git push /
    # recursive delete) present in a compound command must be approved;
    # returning after the first approval would let a later `git push` hide
    # behind an approved recursive delete (or vice versa). In Safe mode the
    # existing single-prompt flow is preserved: one "allow once" approves
    # this exact command.
    matched_yellow = [
        label
        for label, pattern in DEFAULT_YELLOW_COMMAND_PATTERNS
        if re.search(pattern, command, re.IGNORECASE)
    ]
    if not matched_yellow:
        return None

    labels_to_check = (
        [label for label in matched_yellow if label in TURBO_ASK_COMMAND_LABELS] if turbo_mode else matched_yellow
    )
    if not labels_to_check:
        return None

    for label in labels_to_check:
        if session_approved_commands is not None and label in session_approved_commands:
            continue
        if ask_user_callback is None:
            if turbo_mode:
                return (
                    f"Error: Command requires confirmation ({label}) even in Turbo mode "
                    "and cannot run in non-interactive mode (turn off Turbo or approve the category first)."
                )
            return (
                f"Error: Command requires confirmation ({label}) in Safe mode "
                "and cannot run in non-interactive mode (use --turbo to allow)."
            )
        zh_desc = _YELLOW_COMMAND_LABELS_ZH.get(label, label)
        all_labels_zh = "、".join(
            _YELLOW_COMMAND_LABELS_ZH.get(lb, lb).split("（")[0] for lb in matched_yellow
        )
        type_line = (
            f"{zh_desc}（全部命中：{all_labels_zh}）"
            if len(matched_yellow) > 1
            else zh_desc
        )
        opt_once = "允許這次"
        opt_cat = f"本輪允許此類指令 ({zh_desc.split('（')[0]})"
        opt_deny = "拒絕"
        reason_line = f"用途：{reason.strip()[:160]}\n" if reason and reason.strip() else ""
        cmd_clean = command.strip()
        cmd_preview = (
            cmd_clean[:1200] + f"\n... (共 {len(cmd_clean)} 字，已截斷)"
            if len(cmd_clean) > 1200
            else cmd_clean
        )
        question = (
            f"安全確認：類型：{type_line}\n"
            f"{reason_line}"
            f"指令：{cmd_preview}"
        )
        try:
            choice = (ask_user_callback(question, [opt_once, opt_cat, opt_deny]) or "").strip()
        except Exception as exc:
            return f"Error: Command denied (confirmation failed: {exc})."
        if choice == opt_once:
            if turbo_mode:
                # "Allow once" covers only this category; a compound command
                # with another ask-labelled category still needs its own OK.
                continue
            return None
        if choice == opt_cat or choice.startswith("本輪允許此類指令"):
            if session_approved_commands is not None:
                session_approved_commands.add(label)
            if turbo_mode:
                continue
            return None
        return f"Error: Command denied by user ({label})."

    return None


_SUBPROCESS_STRIP_ENV_EXACT: frozenset[str] = frozenset(
    {
        "LLM_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GROQ_API_KEY",
        "DASHSCOPE_API_KEY",
        "QWEN_API_KEY",
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "DATABASE_URL",
        "REDIS_URL",
    }
)
_SUBPROCESS_STRIP_ENV_PREFIXES: tuple[str, ...] = (
    # P0-2 Plan A stores every provider key under this deterministic prefix;
    # none of them may ever leak into a bash/background subprocess.
    "LLM_PROVIDER_KEY_",
    "AWS_",
)
_SUBPROCESS_STRIP_ENV_SUFFIXES: tuple[str, ...] = (
    "_API_KEY",
    "_ACCESS_KEY",
    "_SECRET_KEY",
    "_SECRET",
    "_ACCESS_TOKEN",
    "_AUTH_TOKEN",
    "_TOKEN",
    "_PRIVATE_KEY",
    "_PASSWORD",
    "_PASSWD",
    "_CREDENTIALS",
    "_CREDENTIAL",
    "_CONNECTION_STRING",
    "_DATABASE_URL",
    "_DSN",
)


def _sanitized_subprocess_env() -> dict[str, str]:
    """Return a copy of os.environ with LLM/API secret variables removed for bash child processes."""
    cleaned: dict[str, str] = {}
    for k, v in os.environ.items():
        ku = k.upper()
        if (
            ku in _SUBPROCESS_STRIP_ENV_EXACT
            or ku.startswith(_SUBPROCESS_STRIP_ENV_PREFIXES)
            or ku.endswith(_SUBPROCESS_STRIP_ENV_SUFFIXES)
        ):
            continue
        cleaned[k] = v
    return cleaned


def tool_bash(
    command: str,
    timeout: int = BASH_TIMEOUT_SECONDS,
    max_chars: int = BASH_MAX_OUTPUT_CHARS,
    reason: str = "",
    blocked_patterns: list[str] | None = None,
    turbo_mode: bool = False,
    ask_user_callback: Callable[[str, list[str]], str] | None = None,
    session_approved_commands: set[str] | None = None,
    enforce_default_guardrails: bool = True,
    cwd: str | Path | None = None,
) -> str:
    """Execute a shell command with a hard timeout, guardrails, and head/tail truncation."""
    if not command or not command.strip():
        return "Error: command must not be empty."

    safety_err = check_command_safety(
        command,
        reason=reason,
        blocked_patterns=blocked_patterns,
        turbo_mode=turbo_mode,
        ask_user_callback=ask_user_callback,
        session_approved_commands=session_approved_commands,
        enforce_default_guardrails=enforce_default_guardrails,
    )
    if safety_err is not None:
        return safety_err

    try:
        effective_timeout = int(timeout)
    except (TypeError, ValueError):
        effective_timeout = BASH_TIMEOUT_SECONDS
    effective_timeout = max(1, min(effective_timeout, BASH_MAX_TIMEOUT_SECONDS))

    popen_kwargs: dict[str, Any] = {
        "shell": True,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "env": _sanitized_subprocess_env(),
    }
    if cwd is not None:
        cwd_path = Path(cwd).expanduser()
        if cwd_path.is_dir():
            popen_kwargs["cwd"] = str(cwd_path)
    if os.name != "nt":
        popen_kwargs["start_new_session"] = True

    try:
        proc = subprocess.Popen(command, **popen_kwargs)
    except OSError as exc:
        return f"Error executing command: {exc}"

    try:
        raw_out, raw_err = proc.communicate(timeout=effective_timeout)
        stdout = decode_process_output(raw_out)
        stderr = decode_process_output(raw_err)
        output_parts: list[str] = []
        if stdout:
            output_parts.append(stdout)
        if stderr:
            output_parts.append(f"[stderr]\n{stderr}")

        combined = "\n".join(output_parts).strip()
        if not combined:
            combined = "(no output)"

        result = f"[exit_code={proc.returncode}]\n{combined}"
        return redact_secrets(truncate_head_tail(result, max_chars=max_chars))
    except subprocess.TimeoutExpired:
        _terminate_process_tree(proc)
        try:
            raw_out, raw_err = proc.communicate(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            raw_out, raw_err = b"", b""

        stdout = decode_process_output(raw_out)
        stderr = decode_process_output(raw_err)

        partial_parts: list[str] = []
        if stdout:
            partial_parts.append(stdout)
        if stderr:
            partial_parts.append(f"[stderr]\n{stderr}")

        partial = "\n".join(partial_parts).strip()
        msg = f"Error: Command timed out after {effective_timeout} seconds and was terminated."
        if partial:
            msg += f"\n[partial output]\n{partial}"
        return redact_secrets(truncate_head_tail(msg, max_chars=max_chars))


def _iter_searchable_files(root: Path) -> Iterator[Path]:
    """Lazily walk `root` skipping common VCS and build artifact directories."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d.lower() not in SEARCH_IGNORE_DIRS
        )
        base = Path(dirpath)
        for fn in sorted(filenames):
            yield base / fn


def tool_glob(
    pattern: str,
    path: str = ".",
    max_results: int = 80,
    allowed_roots: list[Path] | None = None,
    ask_user_callback: Callable[[str, list[str]], str] | None = None,
    session_approved_roots: list[Path] | None = None,
    turbo_mode: bool = False,
) -> str:
    """Find files matching a glob pattern (skips VCS and build artifact dirs)."""
    if not pattern or not pattern.strip():
        return "Error: pattern must not be empty."

    jail_err = check_workspace_path(
        path,
        allowed_roots,
        action="glob",
        ask_user_callback=ask_user_callback,
        session_approved_roots=session_approved_roots,
        turbo_mode=turbo_mode,
    )
    if jail_err is not None:
        return jail_err

    root = resolve_workspace_path(path, allowed_roots)
    if not root.exists():
        return f"Error: Path not found: {path}"
    if not root.is_dir():
        return f"Error: Path is not a directory: {path}"

    pat = pattern.strip().replace("\\", "/")
    match_full_rel = "/" in pat
    cap = max(1, min(int(max_results or 80), 300))

    matched: list[str] = []
    truncated = False
    for fpath in _iter_searchable_files(root):
        try:
            rel = fpath.relative_to(root).as_posix()
        except ValueError:
            rel = fpath.as_posix()
        target_str = rel if match_full_rel else fpath.name
        if fnmatch.fnmatch(target_str, pat) or (
            match_full_rel and pat.startswith("**/") and fnmatch.fnmatch(rel, pat[3:])
        ):
            if len(matched) < cap:
                matched.append(str(fpath))
            else:
                truncated = True
                break

    if not matched:
        return f"No files matched '{pattern}' under '{path}'."

    suffix = "+" if truncated else ""
    header = f"[glob '{pattern}' in '{path}': {len(matched)}{suffix} file(s)]"
    body = "\n".join(matched)
    footer = (
        f"\n[... truncated at {cap} files; narrow path or pattern]"
        if truncated
        else ""
    )
    return header + "\n" + body + footer


def tool_grep(
    pattern: str,
    path: str = ".",
    glob_filter: str | None = None,
    ignore_case: bool = False,
    max_results: int = 50,
    allowed_roots: list[Path] | None = None,
    ask_user_callback: Callable[[str, list[str]], str] | None = None,
    session_approved_roots: list[Path] | None = None,
    turbo_mode: bool = False,
) -> str:
    """Search for a regex (or literal) pattern in a file or directory tree."""
    if not pattern:
        return "Error: pattern must not be empty."

    jail_err = check_workspace_path(
        path,
        allowed_roots,
        action="grep",
        ask_user_callback=ask_user_callback,
        session_approved_roots=session_approved_roots,
        turbo_mode=turbo_mode,
    )
    if jail_err is not None:
        return jail_err

    target = resolve_workspace_path(path, allowed_roots)
    if not target.exists():
        return f"Error: Path not found: {path}"
    if target.is_file() and is_sensitive_path(target):
        return (
            f"Error: Access denied — '{path}' is protected as a sensitive "
            "credential/secret file and cannot be searched."
        )

    flags = re.IGNORECASE if ignore_case else 0
    try:
        regex = re.compile(pattern, flags)
    except re.error:
        regex = re.compile(re.escape(pattern), flags)

    cap = max(1, min(int(max_results or 50), 200))
    files: Iterator[Path] = (
        iter([target]) if target.is_file() else _iter_searchable_files(target)
    )
    filt = glob_filter.strip() if glob_filter and glob_filter.strip() else None

    hits: list[str] = []
    truncated = False
    files_searched = 0

    for fpath in files:
        if target.is_dir():
            if is_sensitive_path(fpath):
                continue
            if fpath.suffix.lower() in SEARCH_BINARY_EXTS:
                continue
            if filt and not fnmatch.fnmatch(fpath.name, filt):
                continue
        try:
            if fpath.stat().st_size > 8 * 1024 * 1024:  # skip >8MB files
                continue
            raw = fpath.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw[:2048]:  # skip binary files
            continue

        text = decode_process_output(raw)
        files_searched += 1
        for line_no, line in enumerate(text.splitlines(), start=1):
            if regex.search(line):
                if len(hits) < cap:
                    snippet = line.strip()
                    if len(snippet) > 220:
                        snippet = snippet[:217] + "..."
                    hits.append(f"{fpath}:{line_no}: {snippet}")
                else:
                    truncated = True
                    break
        if truncated:
            break

    if not hits:
        return f"No matches for '{pattern}' in '{path}' ({files_searched} file(s) searched)."

    suffix = "+" if truncated else ""
    header = (
        f"[grep '{pattern}' in '{path}': showing {len(hits)}{suffix} match(es) "
        f"across {files_searched} file(s)]"
    )
    footer = (
        f"\n[... truncated at {cap} matches; narrow path or glob_filter]"
        if truncated
        else ""
    )
    return redact_secrets(
        truncate_head_tail(
            header + "\n" + "\n".join(hits) + footer, max_chars=BASH_MAX_OUTPUT_CHARS
        )
    )


TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": (
                "Read a text file with 1-based line numbers (use offset/limit to paginate), "
                "or read an image file (.png, .jpg, .jpeg, .webp, .gif) for visual inspection."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file to read.",
                    },
                    "offset": {
                        "type": "integer",
                        "description": "1-based starting line number (default: 1).",
                        "default": 1,
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of lines to read (default: 200).",
                        "default": 200,
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": (
                "Create a new file or overwrite an existing file with UTF-8 text. "
                "Automatically creates parent directories."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file to write.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Full text content to write to the file.",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": (
                "Replace an exact unique substring in a file. "
                "Fails if old_text is not found or matches more than once."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file to edit.",
                    },
                    "old_text": {
                        "type": "string",
                        "description": "Exact existing text to replace (must occur once).",
                    },
                    "new_text": {
                        "type": "string",
                        "description": "Replacement text.",
                    },
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": (
                "Run a shell command with a configurable timeout (default 60s, max 600s) "
                "and 8,000-character head/tail output truncation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command to execute.",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Short plain-language explanation of what this command does (shown to the user if confirmation is needed).",
                    },
                    "timeout": {
                        "type": "integer",
                        "description": "Optional timeout in seconds (1-600). Increase for long builds or tests.",
                    },
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "glob",
            "description": (
                "Find files matching a glob pattern (e.g. '*.cpp', '*DXGI*.h') under a directory. "
                "Automatically skips .git, Release, Debug, x64, target, and node_modules."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Filename or relative glob pattern (e.g. '*.cpp', 'src/**/*.h').",
                    },
                    "path": {
                        "type": "string",
                        "description": "Root directory to search (default: current directory '.').",
                        "default": ".",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum files to return (default: 80).",
                        "default": 80,
                    },
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": (
                "Search text/code files for a regex or literal string, returning 'path:line: content'. "
                "Works on a single file or a directory tree (auto-skips binary & build artifact dirs)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Regex or literal substring to search for.",
                    },
                    "path": {
                        "type": "string",
                        "description": "File or directory path to search (default: '.').",
                        "default": ".",
                    },
                    "glob_filter": {
                        "type": "string",
                        "description": "Optional filename filter (e.g. '*.cpp', '*.h', '*.py').",
                    },
                    "ignore_case": {
                        "type": "boolean",
                        "description": "Case-insensitive search (default: false).",
                        "default": False,
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum matching lines to return (default: 50).",
                        "default": 50,
                    },
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_user",
            "description": (
                "Ask the user a guided multiple-choice question with clickable options "
                "when requirements are ambiguous or confirmation is needed. "
                "Only use in interactive sessions; avoid for trivial questions."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "Clear question to show the user.",
                    },
                    "options": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "2 to 6 concise selectable choices (put recommended option first).",
                    },
                },
                "required": ["question", "options"],
            },
        },
    },
]

TOOL_HANDLERS = {
    "read": tool_read,
    "write": tool_write,
    "edit": tool_edit,
    "bash": tool_bash,
    "glob": tool_glob,
    "grep": tool_grep,
}


def get_tools_schema(
    allowed_tools: list[str] | None = None,
    *,
    include_ask_user: bool = False,
    extra_schemas: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Return OpenAI tool schemas filtered by optional `allowed_tools`."""
    all_schemas = list(TOOLS_SCHEMA)
    if extra_schemas:
        all_schemas.extend(extra_schemas)
    if allowed_tools is None:
        return [
            schema
            for schema in all_schemas
            if include_ask_user
            or schema.get("function", {}).get("name", "").lower() != "ask_user"
        ]
    allowed_set = {name.strip().lower() for name in allowed_tools}
    if include_ask_user:
        allowed_set.add("ask_user")
    return [
        schema
        for schema in all_schemas
        if schema.get("function", {}).get("name", "").lower() in allowed_set
    ]


def execute_tool(
    name: str,
    arguments: dict[str, Any] | str,
    *,
    allowed_tools: list[str] | None = None,
    default_bash_timeout: int | None = None,
    blocked_command_patterns: list[str] | None = None,
    ask_user_callback: Callable[[str, list[str]], str] | None = None,
    write_allowed_roots: list[Path] | None = None,
    read_allowed_roots: list[Path] | None = None,
    session_approved_write_roots: list[Path] | None = None,
    session_approved_read_roots: list[Path] | None = None,
    session_approved_commands: set[str] | None = None,
    turbo_mode: bool = False,
    extra_handlers: dict[str, Callable[..., str]] | None = None,
) -> str:
    """Dispatch a tool call by name and JSON arguments."""
    if name == "ask_user":
        if ask_user_callback is None:
            return (
                "Error: ask_user is unavailable in non-interactive mode. "
                "Proceed with your best judgment."
            )
        if isinstance(arguments, str):
            try:
                parsed_args = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError as exc:
                return f"Error: Invalid JSON arguments for 'ask_user': {exc}"
        else:
            parsed_args = dict(arguments)
        question = str(parsed_args.get("question") or "").strip()
        raw_options = parsed_args.get("options")
        options = (
            [str(o).strip() for o in raw_options if str(o).strip()]
            if isinstance(raw_options, list)
            else []
        )
        if not question or not options:
            return "Error: ask_user requires a non-empty 'question' and non-empty 'options' list."
        try:
            answer = ask_user_callback(question, options)
            return f"User selected: {answer}"
        except Exception as exc:
            return f"Error asking user: {exc}"

    if allowed_tools is not None and name not in allowed_tools:
        return (
            f"Error: Tool '{name}' is not allowed for the current agent profile "
            f"(allowed: {', '.join(allowed_tools) or 'none'})."
        )

    handler = TOOL_HANDLERS.get(name)
    is_extension_tool = False
    if handler is None and extra_handlers is not None:
        handler = extra_handlers.get(name)
        is_extension_tool = handler is not None
    if handler is None:
        return f"Error: Unknown tool '{name}'."

    if isinstance(arguments, str):
        try:
            parsed_args = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError as exc:
            return f"Error: Invalid JSON arguments for '{name}': {exc}"
    else:
        parsed_args = dict(arguments)

    if not isinstance(parsed_args, dict):
        return f"Error: Arguments for '{name}' must be a JSON object."

    # Strip internal security kwargs so the LLM cannot spoof them via JSON arguments
    for _sec_key in (
        "allowed_roots",
        "blocked_patterns",
        "ask_user_callback",
        "session_approved_roots",
        "session_approved_commands",
        "turbo_mode",
        "enforce_default_guardrails",
        "cwd",
    ):
        parsed_args.pop(_sec_key, None)

    if name in ("write", "edit") and write_allowed_roots is not None:
        parsed_args["allowed_roots"] = write_allowed_roots
        parsed_args["ask_user_callback"] = ask_user_callback
        parsed_args["session_approved_roots"] = session_approved_write_roots
        parsed_args["turbo_mode"] = turbo_mode
    elif name in ("read", "glob", "grep"):
        effective_read_roots = (
            read_allowed_roots if read_allowed_roots is not None else write_allowed_roots
        )
        if effective_read_roots is not None:
            # Directories already approved for write are also readable
            combined_read = list(effective_read_roots)
            for wr in session_approved_write_roots or []:
                if wr not in combined_read:
                    combined_read.append(wr)
            parsed_args["allowed_roots"] = combined_read
            parsed_args["ask_user_callback"] = ask_user_callback
            parsed_args["session_approved_roots"] = session_approved_read_roots
            parsed_args["turbo_mode"] = turbo_mode

    if name == "bash":
        if parsed_args.get("timeout") is None:
            if default_bash_timeout is not None:
                parsed_args["timeout"] = default_bash_timeout
            else:
                parsed_args.pop("timeout", None)
        if blocked_command_patterns:
            parsed_args["blocked_patterns"] = blocked_command_patterns
        parsed_args["turbo_mode"] = turbo_mode
        parsed_args["ask_user_callback"] = ask_user_callback
        parsed_args["session_approved_commands"] = session_approved_commands
        bash_roots = write_allowed_roots or read_allowed_roots
        if bash_roots:
            parsed_args["cwd"] = str(bash_roots[0])

    try:
        return handler(**parsed_args)
    except TypeError as exc:
        return f"Error: Invalid parameters for '{name}': {exc}"


def extract_image_attachment(
    tool_name: str,
    arguments: dict[str, Any] | str,
    result: str,
    *,
    workspace_root: Path | None = None,
) -> dict[str, Any] | None:
    """If a `read` tool call loaded an image, build a multimodal user message."""
    if tool_name != "read" or not result.startswith(IMAGE_RESULT_PREFIX):
        return None

    if isinstance(arguments, str):
        try:
            parsed_args = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            return None
    else:
        parsed_args = arguments

    raw_path = parsed_args.get("path") if isinstance(parsed_args, dict) else None
    if not raw_path or not isinstance(raw_path, str):
        return None

    file_path = resolve_workspace_path(
        raw_path, [workspace_root] if workspace_root is not None else None
    )
    mime = IMAGE_MIME_TYPES.get(file_path.suffix.lower())
    if mime is None or not file_path.is_file():
        return None

    try:
        data = file_path.read_bytes()
    except OSError:
        return None
    if not data or len(data) > MAX_IMAGE_BYTES:
        return None

    b64 = base64.b64encode(data).decode("ascii")
    return {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": f"[Image loaded via read('{raw_path}') — {mime}, {len(data)} bytes]",
            },
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{b64}"},
            },
        ],
    }
