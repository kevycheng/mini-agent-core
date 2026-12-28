"""Managed background process extension for mini-agent & Mini-Team (`extensions/bg_proc.py`).

Lets agents launch local dev servers / preview servers (`python -m http.server`,
`uvicorn`, `npm run dev`, etc.) cleanly via `run_background` instead of detached
`start /b` commands so:
- The UI can display live running status, port links, and a 1-click Stop button.
- Closing the app window automatically terminates all spawned process trees
  (`taskkill /F /T /PID` on Windows) with zero zombie servers left behind.
"""

from __future__ import annotations

import atexit
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from extensions import ExtensionContext, ExtensionRegistry
from tools import _sanitized_subprocess_env, check_command_safety

_STATE = sys.modules.setdefault(
    "_mini_agent_bg_state",
    {"lock": threading.Lock(), "procs": {}, "counter": 0, "atexit_registered": False},
)
_LOCK: threading.Lock = _STATE["lock"]
_PROCS: dict[str, "BgProcess"] = _STATE["procs"]


@dataclass
class BgProcess:
    proc_id: str
    label: str
    command: str
    cwd: str
    port: int
    popen: subprocess.Popen[bytes]
    started_at: float = field(default_factory=time.time)

    def is_running(self) -> bool:
        return self.popen.poll() is None

    def returncode(self) -> int | None:
        return self.popen.poll()

    def to_dict(self) -> dict[str, Any]:
        running = self.is_running()
        return {
            "id": self.proc_id,
            "label": self.label,
            "command": self.command,
            "cwd": self.cwd,
            "pid": self.popen.pid,
            "port": self.port,
            "url": f"http://localhost:{self.port}/" if self.port > 0 else "",
            "running": running,
            "returncode": self.returncode(),
            "uptime_s": int(max(0, time.time() - self.started_at)),
        }


def _sanitized_env() -> dict[str, str]:
    """Strip sensitive API keys before spawning child processes.

    Single implementation shared with the bash tool (`tools._sanitized_subprocess_env`)
    so both child-process paths strip exactly the same variables.
    """
    return _sanitized_subprocess_env()


def _kill_proc_tree(popen: subprocess.Popen[bytes]) -> None:
    if popen.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(popen.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
            return
        except Exception:
            pass
    try:
        popen.terminate()
        popen.wait(timeout=3)
    except Exception:
        try:
            popen.kill()
        except Exception:
            pass


def snapshot_background_processes() -> list[dict[str, Any]]:
    """Return current status of all tracked background processes for UI display."""
    with _LOCK:
        return [p.to_dict() for p in _PROCS.values()]


def stop_background_by_id(proc_id: str) -> tuple[bool, str]:
    """Stop a tracked background process by id."""
    key = str(proc_id or "").strip()
    with _LOCK:
        entry = _PROCS.get(key)
    if entry is None:
        return False, f"Unknown background process id: '{key}'"
    _kill_proc_tree(entry.popen)
    return True, f"Stopped background process {key} ({entry.label}, PID {entry.popen.pid})."


def stop_all_background() -> None:
    """Terminate all running background processes on app shutdown."""
    with _LOCK:
        entries = list(_PROCS.values())
    for entry in entries:
        _kill_proc_tree(entry.popen)


if not _STATE["atexit_registered"]:
    atexit.register(stop_all_background)
    _STATE["atexit_registered"] = True


def _handle_run_background(args: dict[str, Any], ctx: ExtensionContext) -> str:
    cmd = str(args.get("command") or "").strip()
    if not cmd:
        return "Error: 'command' is required."

    # Enforce the same red-zone / profile blocked-pattern safety checks as bash
    safety_err = check_command_safety(
        cmd,
        blocked_patterns=ctx.blocked_command_patterns,
        turbo_mode=ctx.turbo_mode,
        enforce_default_guardrails=True,
    )
    if safety_err is not None:
        return safety_err

    raw_port = args.get("port")
    try:
        port = int(raw_port) if raw_port is not None and not isinstance(raw_port, bool) else 0
    except (TypeError, ValueError, OverflowError):
        port = 0
    if port < 0 or port > 65535:
        port = 0

    label = str(args.get("label") or "").strip() or (f"Port {port}" if port else cmd[:36])
    cwd_path = ctx.workspace_root if ctx.workspace_root.is_dir() else Path.cwd()

    creationflags = 0
    if os.name == "nt":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    try:
        popen = subprocess.Popen(
            cmd,
            shell=True,
            cwd=str(cwd_path),
            env=_sanitized_env(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
    except Exception as exc:
        return f"Error starting background command: {exc}"

    # Brief settle check to detect immediate crash
    time.sleep(0.4)
    if popen.poll() is not None:
        return f"Error: Background command exited immediately with code {popen.returncode}: {cmd}"

    with _LOCK:
        _STATE["counter"] += 1
        proc_id = f"bg_{_STATE['counter']}"
        entry = BgProcess(
            proc_id=proc_id,
            label=label,
            command=cmd,
            cwd=str(cwd_path),
            port=port,
            popen=popen,
        )
        _PROCS[proc_id] = entry

    url_note = f"\nURL: http://localhost:{port}/" if port else ""
    return (
        f"Started background process `{proc_id}` ({label}, PID={popen.pid}).{url_note}\n"
        f"Command: {cmd}\n"
        "The user can see and stop it from the UI panel, and it will auto-stop on exit."
    )


def _handle_list_background(_args: dict[str, Any], _ctx: ExtensionContext) -> str:
    items = snapshot_background_processes()
    if not items:
        return "No tracked background processes."
    lines = []
    for it in items:
        st = "RUNNING" if it["running"] else f"EXITED({it['returncode']})"
        url = f" | {it['url']}" if it["url"] else ""
        lines.append(f"- {it['id']} [{st}] {it['label']} (PID {it['pid']}){url} — `{it['command']}`")
    return "\n".join(lines)


def _handle_stop_background(args: dict[str, Any], _ctx: ExtensionContext) -> str:
    pid = str(args.get("proc_id") or "").strip()
    if not pid:
        return "Error: 'proc_id' is required."
    ok, msg = stop_background_by_id(pid)
    return msg if ok else f"Error: {msg}"


def setup(api: ExtensionRegistry) -> None:
    """Register managed background process tools."""
    api.register_tool(
        name="run_background",
        description=(
            "Start a long-running local server or background command (e.g. `python -m http.server 8765`, "
            "`uvicorn`, dev server) tracked by the UI so the user can see its status, open its URL, "
            "or click Stop, and it automatically shuts down when the app closes."
        ),
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to run in the background."},
                "label": {"type": "string", "description": "Short human-readable label (e.g. '數獨預覽伺服器')."},
                "port": {"type": "integer", "description": "Optional localhost port number (e.g. 8765)."},
            },
            "required": ["command"],
        },
        handler=_handle_run_background,
    )
    api.register_tool(
        name="list_background",
        description="List all managed background processes and whether each is still running.",
        parameters={"type": "object", "properties": {}},
        handler=_handle_list_background,
    )
    api.register_tool(
        name="stop_background",
        description="Stop a managed background process by its proc_id (e.g. 'bg_1').",
        parameters={
            "type": "object",
            "properties": {
                "proc_id": {"type": "string", "description": "Background process ID returned by run_background."}
            },
            "required": ["proc_id"],
        },
        handler=_handle_stop_background,
    )
    api.add_system_prompt(
        "Background server rule: Whenever starting a local web server or long-running process "
        "(such as `python -m http.server`, `uvicorn`, or `npm run dev`), ALWAYS use `run_background` "
        "(passing `port` and a short `label`) instead of detached `start /b` in `bash`, so the user "
        "can see and stop it from the UI.",
        required_tool="run_background",
    )
