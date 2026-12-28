"""Agent Profile management for mini-agent (`agents/*.json`).

Each profile can customize:
- `system_prompt`: persona & specialized rules
- `model` / `fallback_model`: optional LLM overrides (falls back to .env)
- `max_steps`: optional step limit override
- `skills`: optional list of skill names (null = all discovered skills)
- `allowed_tools`: optional subset of ["read", "write", "edit", "bash"]

The active agent name is persisted in `sessions/.active_agent` so restarting
`mini_agent.py` continues with the last selected agent (or `default`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sessions import DEFAULT_SESSIONS_DIR
from tools import TOOL_HANDLERS

DEFAULT_AGENTS_DIR = Path("agents")
ACTIVE_AGENT_FILE = ".active_agent"
DEFAULT_PROFILE_NAME = "default"
ALL_TOOL_NAMES = list(TOOL_HANDLERS.keys())


@dataclass(frozen=True)
class AgentProfile:
    name: str
    description: str
    system_prompt: str | None = None
    model: str | None = None
    fallback_model: str | None = None
    max_steps: int | None = None
    max_context_chars: int | None = None
    skills: list[str] | None = None
    allowed_tools: list[str] | None = None
    default_bash_timeout: int | None = None
    blocked_command_patterns: list[str] | None = None
    allowed_paths: list[str] | None = None
    starter_prompts: list[dict[str, str]] | None = None
    source_path: Path | None = None

    def sessions_dir(self, base_sessions_dir: Path = DEFAULT_SESSIONS_DIR) -> Path:
        """Return isolated sessions folder (`sessions/` for default, `sessions/<name>/` otherwise)."""
        if self.name == DEFAULT_PROFILE_NAME:
            return base_sessions_dir
        return base_sessions_dir / self.name


def get_default_profile() -> AgentProfile:
    return AgentProfile(
        name=DEFAULT_PROFILE_NAME,
        description="預設通用 Mini-Agent（使用 .env 模型與全部工具）",
    )


def _parse_profile_file(path: Path) -> AgentProfile:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Profile '{path}' must be a JSON object.")

    name = str(data.get("name") or path.stem).strip().lower()
    description = str(data.get("description") or "(no description)").strip()
    system_prompt = data.get("system_prompt")
    if system_prompt is not None:
        system_prompt = str(system_prompt).strip() or None

    model = data.get("model")
    if model is not None:
        model = str(model).strip() or None

    fallback_model = data.get("fallback_model")
    if fallback_model is not None:
        fallback_model = str(fallback_model).strip() or None

    max_steps = data.get("max_steps")
    if max_steps is not None:
        max_steps = int(max_steps)

    max_context_chars = data.get("max_context_chars")
    if max_context_chars is not None:
        max_context_chars = int(max_context_chars)

    raw_skills = data.get("skills")
    skills = [str(s).strip() for s in raw_skills] if isinstance(raw_skills, list) else None

    raw_tools = data.get("allowed_tools")
    allowed_tools: list[str] | None = None
    if isinstance(raw_tools, list):
        allowed_tools = [
            str(t).strip().lower()
            for t in raw_tools
            if str(t).strip()
        ]

    default_bash_timeout = data.get("default_bash_timeout")
    if default_bash_timeout is not None:
        default_bash_timeout = int(default_bash_timeout)

    raw_blocked = data.get("blocked_command_patterns")
    blocked_command_patterns: list[str] | None = None
    if isinstance(raw_blocked, list):
        blocked_command_patterns = [str(p) for p in raw_blocked if str(p).strip()]

    raw_allowed_paths = data.get("allowed_paths")
    allowed_paths: list[str] | None = None
    if isinstance(raw_allowed_paths, list):
        allowed_paths = [str(p).strip() for p in raw_allowed_paths if str(p).strip()]

    raw_starters = data.get("starter_prompts")
    starter_prompts: list[dict[str, str]] | None = None
    if isinstance(raw_starters, list):
        parsed_starters: list[dict[str, str]] = []
        for item in raw_starters:
            if isinstance(item, dict) and str(item.get("prompt") or "").strip():
                parsed_starters.append(
                    {
                        "title": str(item.get("title") or item.get("prompt")).strip(),
                        "prompt": str(item.get("prompt")).strip(),
                    }
                )
            elif isinstance(item, str) and item.strip():
                parsed_starters.append({"title": item.strip()[:28], "prompt": item.strip()})
        if parsed_starters:
            starter_prompts = parsed_starters

    return AgentProfile(
        name=name,
        description=description,
        system_prompt=system_prompt,
        model=model,
        fallback_model=fallback_model,
        max_steps=max_steps,
        max_context_chars=max_context_chars,
        skills=skills,
        allowed_tools=allowed_tools,
        default_bash_timeout=default_bash_timeout,
        blocked_command_patterns=blocked_command_patterns,
        allowed_paths=allowed_paths,
        starter_prompts=starter_prompts,
        source_path=path.resolve(),
    )


def discover_profiles(
    agents_dir: Path = DEFAULT_AGENTS_DIR,
) -> dict[str, AgentProfile]:
    """Return all available profiles keyed by lowercase name (always includes `default`)."""
    profiles: dict[str, AgentProfile] = {DEFAULT_PROFILE_NAME: get_default_profile()}
    if not agents_dir.exists() or not agents_dir.is_dir():
        return profiles

    for json_path in sorted(agents_dir.glob("*.json")):
        try:
            prof = _parse_profile_file(json_path)
            profiles[prof.name] = prof
        except (OSError, ValueError, json.JSONDecodeError):
            continue
    return profiles


def load_active_agent_name(
    sessions_dir: Path = DEFAULT_SESSIONS_DIR,
) -> str:
    """Read last selected agent name, defaulting to `default`."""
    state_file = sessions_dir / ACTIVE_AGENT_FILE
    if not state_file.exists():
        return DEFAULT_PROFILE_NAME
    try:
        name = state_file.read_text(encoding="utf-8").strip().lower()
        return name or DEFAULT_PROFILE_NAME
    except OSError:
        return DEFAULT_PROFILE_NAME


def save_active_agent_name(
    name: str,
    sessions_dir: Path = DEFAULT_SESSIONS_DIR,
) -> None:
    """Persist the currently selected agent name."""
    sessions_dir.mkdir(parents=True, exist_ok=True)
    state_file = sessions_dir / ACTIVE_AGENT_FILE
    state_file.write_text(name.strip().lower() + "\n", encoding="utf-8")


APP_MANIFEST_FILE = "app.json"


@dataclass(frozen=True)
class AppManifest:
    """Declarative dedicated-agent manifest (`app.json`) layered on top of mini-agent."""

    name: str
    root_dir: Path
    source_path: Path
    profile: AgentProfile
    badge: str | None = None
    lock_workspace: bool = False
    presets: list[dict[str, str]] | None = None


def load_app_manifest(
    *,
    app_dir: Path | None = None,
    cwd: Path | None = None,
) -> AppManifest | None:
    """Discover and parse `app.json` from cwd, app_dir, or app_dir.parent (skipping dev `runtime/`)."""
    candidates: list[Path] = []
    if cwd is not None:
        candidates.append(cwd.resolve() / APP_MANIFEST_FILE)
    if app_dir is not None:
        resolved_app = app_dir.resolve()
        candidates.append(resolved_app / APP_MANIFEST_FILE)
        if resolved_app.name.lower() != "runtime":
            candidates.append(resolved_app.parent / APP_MANIFEST_FILE)

    seen: set[str] = set()
    manifest_path: Path | None = None
    for cand in candidates:
        key = str(cand).lower()
        if key in seen:
            continue
        seen.add(key)
        if cand.is_file():
            manifest_path = cand
            break

    if manifest_path is None:
        return None

    try:
        data: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        profile = _parse_profile_file(manifest_path)
    except (OSError, ValueError, json.JSONDecodeError):
        return None

    display_name = str(data.get("name") or manifest_path.parent.name or "Mini-Agent").strip()
    raw_badge = data.get("badge")
    badge = str(raw_badge).strip() if raw_badge is not None and str(raw_badge).strip() else None
    lock_workspace = bool(data.get("lock_workspace", False))

    presets: list[dict[str, str]] | None = None
    raw_presets = data.get("presets")
    if isinstance(raw_presets, list):
        parsed_presets: list[dict[str, str]] = []
        for item in raw_presets:
            if isinstance(item, dict) and str(item.get("name") or "").strip():
                parsed_presets.append(
                    {
                        "name": str(item.get("name") or "").strip(),
                        "base_url": str(item.get("base_url") or "").strip(),
                        "model": str(item.get("model") or "").strip(),
                    }
                )
        if parsed_presets:
            presets = parsed_presets

    return AppManifest(
        name=display_name,
        root_dir=manifest_path.parent.resolve(),
        source_path=manifest_path.resolve(),
        profile=profile,
        badge=badge,
        lock_workspace=lock_workspace,
        presets=presets,
    )


def resolve_profile(
    requested_name: str | None = None,
    *,
    agents_dir: Path = DEFAULT_AGENTS_DIR,
    sessions_dir: Path = DEFAULT_SESSIONS_DIR,
    persist_if_requested: bool = True,
) -> AgentProfile:
    """Resolve an AgentProfile by explicit name, or sticky last-active, or `default`."""
    profiles = discover_profiles(agents_dir=agents_dir)

    if requested_name is not None:
        key = requested_name.strip().lower()
        if key not in profiles:
            available = ", ".join(sorted(profiles.keys()))
            raise KeyError(
                f"Unknown agent profile '{requested_name}'. Available: {available}"
            )
        if persist_if_requested:
            save_active_agent_name(key, sessions_dir=sessions_dir)
        return profiles[key]

    sticky_name = load_active_agent_name(sessions_dir=sessions_dir)
    if sticky_name in profiles:
        return profiles[sticky_name]
    return profiles[DEFAULT_PROFILE_NAME]
