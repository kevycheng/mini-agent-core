"""Rich + prompt_toolkit console UI helpers for mini-agent.

Automatically degrades to clean plain text when stdin/stdout/stderr is not a TTY
(e.g. cron jobs, Windows Task Scheduler, or piped test scripts).
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.styles import Style
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

SLASH_COMMANDS = [
    "/agents",
    "/agent",
    "/models",
    "/model",
    "/sessions",
    "/resume",
    "/skills",
    "/prompts",
    "/clear",
    "/help",
    "/exit",
    "/quit",
    "exit",
    "quit",
]


def is_stdout_tty() -> bool:
    stream = sys.__stdout__ if sys.__stdout__ is not None else sys.stdout
    return bool(getattr(sys.stdout, "isatty", lambda: False)()) or (
        sys.stdout is stream and bool(getattr(stream, "isatty", lambda: False)())
    )


def is_stderr_tty() -> bool:
    return bool(getattr(sys.stderr, "isatty", lambda: False)())


def is_stdin_tty() -> bool:
    return bool(getattr(sys.stdin, "isatty", lambda: False)())


def get_stdout_console() -> Console:
    return Console(file=sys.stdout, soft_wrap=True)


def get_stderr_console() -> Console:
    return Console(file=sys.stderr, soft_wrap=True)


def truncate_preview(text: str, max_len: int = 48) -> str:
    """Shorten tool argument preview so spinner lines stay single-line even with CJK."""
    compact = " ".join(text.split())
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 3] + "..."


class StatusSpinner:
    """Rich animated spinner with live elapsed seconds on TTY stderr."""

    def __init__(self, label: str, enabled: bool = True) -> None:
        self._label = label
        self._enabled = enabled
        self._is_tty = is_stderr_tty()
        self._start = 0.0
        self._stopped = False
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._console: Console | None = None
        self._spinner: Spinner | None = None
        self._status: Live | None = None

    def _formatted_label(self) -> str:
        elapsed = time.monotonic() - self._start if self._start else 0.0
        with self._lock:
            return f"[cyan]{self._label}[/cyan] [dim]({elapsed:.1f}s)[/dim]"

    def start(self) -> StatusSpinner:
        if not self._enabled:
            return self
        self._start = time.monotonic()
        if not self._is_tty:
            print(self._label, file=sys.stderr, flush=True)
            return self

        self._console = get_stderr_console()
        self._spinner = Spinner(
            "dots",
            text=self._formatted_label(),
            style="cyan",
        )
        self._status = Live(
            self._spinner,
            console=self._console,
            refresh_per_second=12,
            transient=True,
            redirect_stdout=False,
            redirect_stderr=False,
        )
        self._status.start()
        self._thread = threading.Thread(target=self._tick, daemon=True)
        self._thread.start()
        return self

    def _tick(self) -> None:
        while not self._stop_event.wait(0.15):
            if self._status is not None and self._spinner is not None:
                self._spinner.update(text=self._formatted_label())

    def update(self, label: str) -> None:
        with self._lock:
            self._label = label
        if self._is_tty and self._spinner is not None:
            self._spinner.update(text=self._formatted_label())

    def elapsed(self) -> float:
        return time.monotonic() - self._start if self._start else 0.0

    def stop(self, final_line: str | None = None) -> float:
        elapsed = self.elapsed()
        if not self._enabled or self._stopped:
            return elapsed
        self._stopped = True
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
        if self._status is not None:
            self._status.stop()
            self._status = None
        if final_line:
            if self._is_tty and self._console is not None:
                self._console.print(final_line, highlight=False)
            else:
                print(final_line, file=sys.stderr, flush=True)
        return elapsed


class StreamMarkdownWriter:
    """Streams assistant tokens as live-rendered Markdown on TTY, or plain text."""

    def __init__(self, prefix: str = "") -> None:
        self._prefix = prefix
        self._is_tty: bool | None = None
        self._console: Console | None = None
        self._live: Live | None = None
        self._buffer: list[str] = []
        self._started = False

    @property
    def started(self) -> bool:
        return self._started

    def write(self, chunk: str) -> None:
        if not chunk:
            return
        self._buffer.append(chunk)
        if self._is_tty is None:
            self._is_tty = is_stdout_tty()
            if self._is_tty:
                self._console = get_stdout_console()

        if not self._is_tty:
            if not self._started:
                if self._prefix:
                    sys.stdout.write(self._prefix)
                self._started = True
            sys.stdout.write(chunk)
            sys.stdout.flush()
            return

        assert self._console is not None
        if not self._started:
            self._started = True
            if self._prefix:
                self._console.print()
                self._console.print(Text(self._prefix.strip(), style="bold green"))
            self._live = Live(
                Markdown("".join(self._buffer)),
                console=self._console,
                refresh_per_second=12,
                vertical_overflow="visible",
            )
            self._live.start()
        elif self._live is not None:
            self._live.update(Markdown("".join(self._buffer)))

    def finish(self) -> None:
        if not self._started:
            return
        if not self._is_tty:
            sys.stdout.write("\n")
            sys.stdout.flush()
            return
        if self._live is not None:
            self._live.update(Markdown("".join(self._buffer)))
            self._live.stop()
            self._live = None


def print_agent_reply(text: str, prefix: str = "Agent>") -> None:
    """Print a complete (non-streamed) assistant reply with Markdown on TTY."""
    if not is_stdout_tty():
        print(f"\n{prefix} {text}\n")
        return
    console = get_stdout_console()
    console.print()
    console.print(Text(prefix, style="bold green"))
    console.print(Markdown(text))
    console.print()


def print_banner(
    *,
    model: str,
    fallback_model: str | None,
    session_id: str,
    stream: bool,
    max_steps: int,
    agent_name: str = "default",
    allowed_tools: list[str] | None = None,
    skill_names: list[str] | None = None,
    prompt_names: list[str] | None = None,
) -> None:
    """Render startup banner for interactive mode."""
    fb_info = f" | fallback: {fallback_model}" if fallback_model else ""
    stream_info = "on" if stream else "off"
    tools_str = ", ".join(allowed_tools) if allowed_tools is not None else "all"
    skills_str = ", ".join(skill_names) if skill_names else "(none)"
    prompts_str = (
        ", ".join(f"/{p}" for p in prompt_names) if prompt_names else "(none)"
    )

    if not is_stdout_tty():
        print(
            f"Mini-Agent interactive mode (agent: {agent_name}, model: {model}"
            f"{f', fallback: {fallback_model}' if fallback_model else ''}, "
            f"tools: {tools_str}, stream: {stream_info}, max_steps: {max_steps})"
        )
        print(f"Session: {session_id}")
        if skill_names:
            print(f"Skills: {skills_str}")
        if prompt_names:
            print(f"Prompts: {prompts_str}")
        print(
            "Commands: '/agents', '/agent <name>', '/sessions', '/resume [id]', "
            "'/skills', '/prompts', '/clear', '/help', 'exit'/'quit'.\n"
        )
        return

    console = get_stdout_console()
    body = (
        f"[bold]Agent:[/bold] [bold magenta]{agent_name}[/bold magenta]  |  "
        f"[bold]Model:[/bold] [cyan]{model}[/cyan]{fb_info}\n"
        f"[bold]Session:[/bold] [yellow]{session_id}[/yellow]  |  "
        f"[bold]Tools:[/bold] {tools_str}  |  [bold]Stream:[/bold] {stream_info}\n"
        f"[bold]Skills:[/bold] [magenta]{skills_str}[/magenta]  |  "
        f"[bold]Prompts:[/bold] [cyan]{prompts_str}[/cyan]\n"
        f"[dim]Commands: /agents, /agent <name>, /sessions, /resume \\[id], /skills, /prompts, /clear, /help, exit | "
        f"Enter=send, Alt+Enter=newline[/dim]"
    )
    console.print(
        Panel(
            body,
            title=f"[bold green]Mini-Agent ({agent_name})[/bold green]",
            border_style="green",
            expand=False,
        )
    )
    console.print()


def print_help() -> None:
    """Show interactive keyboard and command shortcuts."""
    if not is_stdout_tty():
        print(
            "Commands: /agents, /agent <name>, /sessions, /resume [id], /skills, "
            "/skill:<name>, /prompts, /<template>, /clear, /help, exit, quit\n"
            "Keys: Enter to submit, Alt+Enter for newline, Up/Down for history.\n"
        )
        return

    console = get_stdout_console()
    table = Table(title="Mini-Agent Help", show_header=True, header_style="bold cyan")
    table.add_column("Command / Key", style="yellow")
    table.add_column("Description")
    table.add_row("/agents", "列出所有 Agent Profile（標記目前啟用角色）")
    table.add_row("/agent <name>", "手動切換 Agent Profile（下次重開會自動延續）")
    table.add_row("/models", "查詢目前 API Endpoint 可用的所有模型 ID")
    table.add_row("/model [id|reset]", "對話中途無縫切換模型（保留全部記憶；reset 還原預設）")
    table.add_row("/sessions", "列出目前 Agent 的所有已儲存對話")
    table.add_row("/resume [id]", "切換並續接指定或最近一次的對話")
    table.add_row("/skills", "列出目前 Agent 可用的 Skills（懶載入）")
    table.add_row("/skill:<name> [指示]", "手動載入指定 Skill 並執行任務")
    table.add_row("/prompts", "列出 prompts/ 內所有 Prompt 模板")
    table.add_row("/<模板名> [參數]", "展開 Prompt 模板並送出執行")
    table.add_row("/clear", "清空目前對話並開啟新 Session")
    table.add_row("exit / quit", "離開互動模式（對話已自動存檔）")
    table.add_row("Enter / Alt+Enter", "送出訊息 / 插入換行（支援多行貼上）")
    table.add_row("執行中按 Enter", "中途插話導航（Steer> 輸入新指示，或輸入 /stop 優雅停止）")
    table.add_row("Up / Down / Tab", "瀏覽歷史指令 / 指令自動補全")
    console.print(table)
    console.print()


def print_agents_table(profiles: dict[str, Any], active_name: str) -> None:
    """Render available Agent Profiles as a Rich table on TTY, or plain text."""
    if not profiles:
        print("No agent profiles found.")
        return

    if not is_stdout_tty():
        print("Agent profiles (* = active):")
        for name in sorted(profiles.keys()):
            prof = profiles[name]
            mark = "*" if name == active_name else " "
            model_str = prof.model or "(env default)"
            tools_str = (
                ",".join(prof.allowed_tools)
                if prof.allowed_tools is not None
                else "all"
            )
            print(
                f"  {mark} {name}  [model={model_str}, tools={tools_str}]  {prof.description}"
            )
        return

    console = get_stdout_console()
    table = Table(
        title="Agent Profiles (* = active)",
        show_header=True,
        header_style="bold magenta",
    )
    table.add_column("Active", justify="center", no_wrap=True, min_width=6)
    table.add_column("Name", style="yellow", no_wrap=True, min_width=10)
    table.add_column("Model", style="cyan", no_wrap=True, min_width=12)
    table.add_column("Tools", style="dim", overflow="fold", max_width=36)
    table.add_column("Description", overflow="fold")

    for name in sorted(profiles.keys()):
        prof = profiles[name]
        mark = "[bold green]*[/bold green]" if name == active_name else ""
        model_str = prof.model or "(env default)"
        tools_str = (
            ", ".join(prof.allowed_tools)
            if prof.allowed_tools is not None
            else "all"
        )
        table.add_row(mark, name, model_str, tools_str, prof.description)
    console.print(table)


def print_skills_table(skills: list[Any]) -> None:
    """Render discovered skills as a Rich table on TTY, or plain text."""
    if not skills:
        print("No skills found (place SKILL.md under ./skills/ or ~/.agents/skills/).")
        return

    if not is_stdout_tty():
        print("Available skills (lazy-loaded):")
        for sk in skills:
            print(f"  {sk.name} [{sk.scope}] - {sk.description}")
        return

    console = get_stdout_console()
    table = Table(
        title="Available Skills (lazy-loaded)",
        show_header=True,
        header_style="bold magenta",
    )
    table.add_column("Skill", style="yellow", no_wrap=True)
    table.add_column("Scope", style="dim", no_wrap=True)
    table.add_column("Description")
    for sk in skills:
        table.add_row(sk.name, sk.scope, sk.description)
    console.print(table)


def print_prompts_table(templates: dict[str, Any]) -> None:
    """Render discovered prompt templates as a Rich table on TTY, or plain text."""
    if not templates:
        print("No prompt templates found (add .md files under ./prompts/).")
        return

    if not is_stdout_tty():
        print("Prompt templates:")
        for tpl in templates.values():
            print(f"  /{tpl.name} [{tpl.scope}] - {tpl.description}")
        return

    console = get_stdout_console()
    table = Table(
        title="Prompt Templates",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Command", style="yellow", no_wrap=True)
    table.add_column("Scope", style="dim", no_wrap=True)
    table.add_column("Description")
    for tpl in templates.values():
        table.add_row(f"/{tpl.name}", tpl.scope, tpl.description)
    console.print(table)


def print_sessions_table(items: list[dict[str, Any]]) -> None:
    """Render saved sessions as a Rich table on TTY, or plain text."""
    if not items:
        print("No saved sessions yet.")
        return

    if not is_stdout_tty():
        print("Saved sessions (newest first):")
        for item in items:
            sid = item.get("session_id", "?")
            updated = item.get("updated_at", "?")
            count = item.get("message_count", 0)
            preview = item.get("preview") or "(empty)"
            print(f"  {sid}  [{updated}] ({count} msgs)  {preview}")
        return

    console = get_stdout_console()
    table = Table(
        title="Saved Sessions (newest first)",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Session ID", style="yellow", no_wrap=True)
    table.add_column("Updated", style="dim", no_wrap=True)
    table.add_column("Msgs", justify="right")
    table.add_column("Preview")

    for item in items:
        table.add_row(
            str(item.get("session_id", "?")),
            str(item.get("updated_at", "?")),
            str(item.get("message_count", 0)),
            str(item.get("preview") or "(empty)"),
        )
    console.print(table)


def format_context_meter(used_chars: int, max_chars: int) -> tuple[str, str]:
    """Return (meter_text, style_tag) for the bottom status toolbar."""
    pct = min(100, int(round((used_chars / max_chars) * 100))) if max_chars > 0 else 0
    if pct < 15:
        icon = "○"
    elif pct < 45:
        icon = "◔"
    elif pct < 70:
        icon = "◑"
    elif pct < 90:
        icon = "◕"
    else:
        icon = "●"

    if pct < 60:
        style_tag = "ctx-ok"
    elif pct < 85:
        style_tag = "ctx-warn"
    else:
        style_tag = "ctx-hot"

    used_k = f"{used_chars / 1000:.1f}k" if used_chars >= 1000 else f"{used_chars}"
    max_k = f"{max_chars // 1000}k" if max_chars >= 1000 else f"{max_chars}"
    return f"{icon} {pct}% ({used_k}/{max_k})", style_tag


def build_bottom_toolbar(
    *,
    model: str,
    session_id: str,
    used_chars: int,
    max_chars: int,
    msg_count: int,
    agent_name: str = "default",
) -> HTML:
    """Build a styled single-line bottom status bar for prompt_toolkit."""
    meter_text, style_tag = format_context_meter(used_chars, max_chars)
    short_sid = session_id[:12]
    return HTML(
        f" <agent>@{agent_name}</agent>"
        f" <sep>|</sep> <model>{model}</model>"
        f" <sep>|</sep> <sid>{short_sid}</sid>"
        f" <sep>|</sep> Context: <{style_tag}>{meter_text}</{style_tag}>"
        f" <sep>|</sep> <dim>{msg_count} msgs</dim>"
        f" <sep>|</sep> <dim>Alt+Enter 換行</dim> "
    )


TOOLBAR_STYLE = Style.from_dict(
    {
        "bottom-toolbar": "bg:#1e1e1e #cccccc",
        "agent": "bold #ce93d8",
        "model": "bold #4fc3f7",
        "sid": "#ffd54f",
        "sep": "#666666",
        "dim": "#9e9e9e",
        "ctx-ok": "bold #81c784",
        "ctx-warn": "bold #ffb74d",
        "ctx-hot": "bold #e57373",
    }
)


class PromptInput:
    """Interactive prompt powered by prompt_toolkit with history, multiline & bottom bar."""

    def __init__(
        self,
        history_path: Path,
        toolbar_provider: Callable[[], Any] | None = None,
        extra_commands: list[str] | None = None,
    ) -> None:
        self._is_tty = is_stdin_tty()
        self._session: PromptSession[str] | None = None
        if not self._is_tty:
            return

        history_path.parent.mkdir(parents=True, exist_ok=True)
        kb = KeyBindings()

        @kb.add("enter")
        def _submit(event: Any) -> None:
            event.current_buffer.validate_and_handle()

        @kb.add("escape", "enter")
        def _newline(event: Any) -> None:
            event.current_buffer.insert_text("\n")

        commands = list(SLASH_COMMANDS)
        if extra_commands:
            for cmd in extra_commands:
                if cmd not in commands:
                    commands.append(cmd)

        self._session = PromptSession(
            history=FileHistory(str(history_path)),
            completer=WordCompleter(commands, ignore_case=True, sentence=True),
            key_bindings=kb,
            multiline=True,
            prompt_continuation=lambda width, line_no, is_soft_wrap: "... ",
            bottom_toolbar=toolbar_provider,
            style=TOOLBAR_STYLE,
        )

    def read(self) -> str:
        if not self._is_tty or self._session is None:
            return input("You> ").strip()
        return self._session.prompt("You> ").strip()
