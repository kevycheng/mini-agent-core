"""Mini-Agent: Minimalist local coding & automation agent inspired by Pi Agent.

Supports two modes:
- Interactive REPL mode: `python mini_agent.py` (with Rich Markdown streaming,
  prompt_toolkit history/multiline input, live spinner, and session persistence)
- Non-interactive single-run mode (for cron / Windows Task Scheduler):
    `python mini_agent.py "your instruction here"`
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import platform
import re
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from dotenv import dotenv_values, load_dotenv
from openai import OpenAI

from compaction import (
    DEFAULT_KEEP_RECENT,
    DEFAULT_MAX_CHARS,
    compact_messages,
    estimate_chars,
    get_default_max_chars,
)
from extensions import ExtensionContext, ExtensionRegistry, load_extensions
from profiles import (
    DEFAULT_AGENTS_DIR,
    AgentProfile,
    discover_profiles,
    resolve_profile,
)
from resources import (
    PromptTemplate,
    SkillInfo,
    discover_prompt_templates,
    discover_skills,
    format_skills_for_system_prompt,
    load_skill_body,
)
from sessions import (
    DEFAULT_SESSIONS_DIR,
    get_latest_session_id,
    list_sessions,
    load_session,
    new_session_id,
    save_session,
)
from tools import (
    execute_tool,
    extract_image_attachment,
    get_tools_schema,
    resolve_allowed_roots,
)
from ui import (
    PromptInput,
    StatusSpinner,
    StreamMarkdownWriter,
    build_bottom_toolbar,
    is_stderr_tty,
    print_agent_reply,
    print_agents_table,
    print_banner,
    print_help,
    print_prompts_table,
    print_sessions_table,
    print_skills_table,
    truncate_preview,
)

# Backwards-compatible alias
LiveSpinner = StatusSpinner

DEFAULT_MAX_STEPS = 0  # 0 = unlimited (stop anytime via Stop button / /stop / Ctrl+C)
DEFAULT_LLM_TIMEOUT = 60.0

PROVIDER_PRESETS: dict[str, tuple[str, str]] = {
    "opencode": ("https://opencode.ai/zen/go/v1", "muse-ember-1.1"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-2.5-flash"),
    "openai": ("https://api.openai.com/v1", "gpt-4o-mini"),
}
_PLACEHOLDER_KEYS = {"", "your-api-key-here", "sk-your-key-here", "replace-me", "changeme"}


def get_app_dir() -> Path:
    """Return runtime root (directory of executable when frozen, or mini_agent.py dir)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def load_app_env() -> Path:
    """Load ONLY the .env file co-located with mini-agent (never parent or workspace .env)."""
    env_path = get_app_dir() / ".env"
    load_dotenv(dotenv_path=env_path, override=False)
    return env_path


def _load_env_file_into_environ(env_path: Path) -> None:
    """Load one explicit .env file without replacing already-set variables.

    Provider operations accept an explicit app_dir (the web/studio/team
    frontends each pass their own root). Resolving keys only from
    os.environ made those frontends miss keys that were present in their
    .env whenever the process had not previously loaded that exact file.
    """
    load_dotenv(dotenv_path=env_path, override=False)


def has_usable_api_key() -> bool:
    key = os.getenv("LLM_API_KEY", "").strip()
    if key.lower() not in _PLACEHOLDER_KEYS:
        return True
    base_url = os.getenv("LLM_BASE_URL", "").strip().lower()
    # Allow keyless local servers (Ollama / LM Studio)
    if base_url and any(h in base_url for h in ("127.0.0.1", "localhost", "0.0.0.0")):
        return True
    return False


def _upsert_env_file(env_path: Path, updates: dict[str, str]) -> None:
    """Upsert arbitrary keys into the .env file (atomic + ACL) and os.environ.

    Existing non-target lines are preserved verbatim (first occurrence wins
    for duplicated keys). Used by provider-key persistence where the key set
    is dynamic (`LLM_PROVIDER_KEY_*`), unlike the fixed LLM_* trio below.
    """
    lines: list[str] = []
    if env_path.is_file():
        lines = env_path.read_text(encoding="utf-8", errors="replace").splitlines()

    normalized_updates: dict[str, str] = {}
    for raw_key, raw_value in updates.items():
        value = "" if raw_value is None else str(raw_value)
        if "\n" in value or "\r" in value:
            raise ValueError(f"Invalid newline in .env value for {raw_key}")
        normalized_updates[str(raw_key)] = value
    updates = normalized_updates

    seen: set[str] = set()
    new_lines: list[str] = []
    for ln in lines:
        m = re.match(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=", ln)
        if m and m.group(1) in updates:
            k = m.group(1)
            if k not in seen:
                new_lines.append(f"{k}={updates[k]}")
                seen.add(k)
        else:
            new_lines.append(ln)

    for k, v in updates.items():
        if k not in seen:
            new_lines.append(f"{k}={v}")

    # Auto-wire parent validator-agent SKILL.md if not already configured
    if not any(ln.strip().startswith("EXTRA_SKILLS_DIRS=") for ln in new_lines):
        parent_skill = env_path.resolve().parent.parent / "SKILL.md"
        if parent_skill.is_file():
            new_lines.append(f"EXTRA_SKILLS_DIRS={parent_skill.parent}")

    from sessions import _atomic_write_text

    _atomic_write_text(
        env_path, "\n".join(new_lines).rstrip() + "\n", restrict_acl=True
    )

    for k, v in updates.items():
        if v:
            os.environ[k] = v
        else:
            os.environ.pop(k, None)


def _remove_env_keys(
    env_path: Path,
    keys: set[str],
    *,
    extra_updates: dict[str, str] | None = None,
) -> None:
    """Remove `keys` from the .env file (atomic + ACL) and os.environ.

    `extra_updates` lets callers remove a stale mirrored key and write the
    replacement base_url/model in the same atomic rewrite, avoiding a
    window where the old key remains paired with the new provider.
    """
    if not keys and not extra_updates:
        return
    lines: list[str] = []
    if env_path.is_file():
        lines = env_path.read_text(encoding="utf-8", errors="replace").splitlines()
    kept: list[str] = []
    seen_updates: set[str] = set()
    updates = dict(extra_updates or {})
    for key, value in list(updates.items()):
        value = "" if value is None else str(value)
        if "\n" in value or "\r" in value:
            raise ValueError(f"Invalid newline in .env value for {key}")
        updates[key] = value
    for ln in lines:
        m = re.match(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=", ln)
        if m and m.group(1) in keys:
            continue
        if m and m.group(1) in updates:
            key = m.group(1)
            if key not in seen_updates:
                kept.append(f"{key}={updates[key]}")
            seen_updates.add(key)
            continue
        kept.append(ln)
    for key, value in updates.items():
        if key not in seen_updates:
            kept.append(f"{key}={value}")
    from sessions import _atomic_write_text

    _atomic_write_text(env_path, "\n".join(kept).rstrip() + "\n", restrict_acl=True)
    for k in keys:
        os.environ.pop(k, None)
    for k, v in updates.items():
        if v:
            os.environ[k] = v
        else:
            os.environ.pop(k, None)


def save_env_config(
    env_path: Path,
    *,
    api_key: str,
    base_url: str,
    model: str,
) -> None:
    """Upsert LLM_API_KEY / LLM_BASE_URL / LLM_MODEL into .env while preserving other entries."""
    _upsert_env_file(
        env_path,
        {
            "LLM_API_KEY": api_key.strip(),
            "LLM_BASE_URL": base_url.strip(),
            "LLM_MODEL": model.strip() or "muse-ember-1.1",
        },
    )


PROVIDERS_FILE = "providers.json"

# --- Provider key storage (Plan A: .env is the single source of truth) ---
# providers.json NEVER stores a plaintext key. Each provider's key lives in the
# environment under a deterministic name; the json file only stores the name in
# `api_key_env`. The active provider's key is mirrored to LLM_API_KEY / .env.
# Legacy stores may still carry a plaintext `api_key`; those are migrated on
# load (see `_migrate_legacy_provider_keys`) and never re-written.
_PROVIDER_LEGACY_MIGRATION_WARNED = False


def _is_allowed_provider_key_env_name(env_name: str) -> bool:
    """Allow only this app's own provider-key variables.

    A tampered providers.json must not redirect resolution to an arbitrary
    environment variable (e.g. GITHUB_TOKEN) and then send that value to a
    provider base_url.
    """
    name = str(env_name or "").strip()
    return name == "LLM_API_KEY" or name.startswith("LLM_PROVIDER_KEY_")


def _resolve_provider_key(provider: dict[str, Any], *, app_dir: Path | None = None) -> str:
    """Resolve a provider's API key: env reference first, legacy plaintext fallback.

    Deliberately does NOT consult the providers store (no recursion via
    load_providers_store): the active provider's key is mirrored to
    LLM_API_KEY by activate/upsert at write time, and every provider's key is
    persisted in .env under its deterministic name at write time.

    When `app_dir` is supplied, its co-located .env is loaded first. This
    prevents web/studio/team processes that never called load_app_env() from
    incorrectly reporting a present key as missing.
    """
    if not isinstance(provider, dict):
        return ""
    if app_dir is not None:
        _load_env_file_into_environ(Path(app_dir) / ".env")
    env_name = str(provider.get("api_key_env") or "").strip()
    if env_name and not _is_allowed_provider_key_env_name(env_name):
        env_name = ""
    if env_name:
        val = os.getenv(env_name, "").strip()
        if val:
            return val
    # Deterministic persistence name (covers dropped/missing references).
    pid = str(provider.get("id") or "")
    if pid:
        val = os.getenv(_provider_key_env_name(pid), "").strip()
        if val:
            return val
    return str(provider.get("api_key") or "").strip()


def _provider_key_env_name(provider_id: str) -> str:
    """Deterministic env-var name holding `provider_id`'s API key."""
    pid = re.sub(r"[^A-Z0-9]+", "_", str(provider_id or "").upper()).strip("_")
    base = f"LLM_PROVIDER_KEY_{pid}" if pid else "LLM_PROVIDER_KEY_DEFAULT"
    if len(base) > 64:
        digest = uuid.uuid5(uuid.NAMESPACE_URL, str(provider_id)).hex[:8].upper()
        base = f"{base[:55]}_{digest}"
    return base


def _persist_provider_key_env(
    provider: dict[str, Any], key: str, app_dir: Path | None = None
) -> None:
    """Persist `key` for `provider` into `<app_dir>/.env` + os.environ.

    Also stamps `api_key_env` on the dict so the next save_providers_store
    records only the reference, never the plaintext. Falls back to the app
    dir's .env when `app_dir` is None (same file save_env_config edits).
    """
    clean = (key or "").strip()
    pid = str(provider.get("id") or "")
    if not pid or not clean:
        return
    env_name = _provider_key_env_name(pid)
    provider["api_key_env"] = env_name
    provider.pop("api_key", None)
    root = app_dir or get_app_dir()
    _upsert_env_file(root / ".env", {env_name: clean})


def resolve_provider_key(provider: dict[str, Any], *, app_dir: Path | None = None) -> str:
    """Public wrapper for front-ends (web/studio/team) to fetch a provider key."""
    return _resolve_provider_key(provider, app_dir=app_dir)


def _strip_key_refs(store: dict[str, Any]) -> dict[str, Any]:
    """Deep-copy `store` with every plaintext `api_key` removed (write-side guard)."""
    import copy as _copy

    clean = _copy.deepcopy(store)
    for p in clean.get("providers") or []:
        if isinstance(p, dict):
            p.pop("api_key", None)
    return clean


def _migrate_legacy_provider_key(
    provider: dict[str, Any], *, is_active: bool, app_dir: Path | None = None
) -> bool:
    """Move a legacy plaintext `api_key` into .env + environment. True if migrated.

    The in-memory dict is mutated only after the .env write succeeds. If the
    write fails, the exception propagates and the plaintext remains visible
    to the caller instead of being silently treated as migrated.
    """
    legacy = str(provider.get("api_key") or "").strip()
    pid = str(provider.get("id") or "")
    if not legacy or not pid:
        return False
    env_name = _provider_key_env_name(pid)
    updates: dict[str, str] = {env_name: legacy}
    if is_active:
        updates["LLM_API_KEY"] = legacy
    root = app_dir or get_app_dir()
    _upsert_env_file(root / ".env", updates)
    provider["api_key_env"] = env_name
    provider.pop("api_key", None)
    return True


def mask_api_key(key: str) -> str:
    """Return a masked preview of an API key safe to display in UI."""
    k = (key or "").strip()
    if not k:
        return ""
    if len(k) <= 8:
        return "*" * len(k)
    return f"{k[:4]}...{k[-4:]}"


def _infer_provider_name(base_url: str, model: str) -> str:
    explicit = os.getenv("LLM_PROVIDER_NAME", "").strip()
    if explicit:
        return explicit[:32]
    low = (base_url or "").lower()
    if "opencode" in low:
        return "OpenCode Go"
    if "generativelanguage.googleapis.com" in low:
        return "Google Gemini"
    if "api.openai.com" in low:
        return "OpenAI"
    if "127.0.0.1" in low or "localhost" in low:
        return "Local LLM"
    return "API Gateway" if low else (model or "Default Provider").strip()[:32]


def load_providers_store(app_dir: Path | None = None) -> dict[str, Any]:
    """Load providers.json; if absent and .env has a usable config, seed the first entry.

    Plan A: the seeded entry (and every later write) stores only an
    `api_key_env` reference — the key itself stays in .env. Legacy stores that
    still carry a plaintext `api_key` are migrated on load (key moved to .env,
    plaintext stripped, store rewritten without it). If either migration write
    fails, loading continues read-only with a loud warning and the plaintext
    remains in the returned in-memory store (it is NOT silently upgraded), so
    the operator can fix the filesystem and reload.
    """
    global _PROVIDER_LEGACY_MIGRATION_WARNED
    root = app_dir or get_app_dir()
    _load_env_file_into_environ(root / ".env")
    path = root / PROVIDERS_FILE
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("providers"), list):
                raw_dirs = data.get("extra_read_dirs")
                extra_dirs = (
                    [str(d).strip() for d in raw_dirs if str(d).strip()]
                    if isinstance(raw_dirs, list)
                    else []
                )
                providers = [p for p in data["providers"] if isinstance(p, dict) and p.get("id")]
                active_id = str(data.get("active") or "")
                store = {
                    "active": active_id,
                    "providers": providers,
                    "extra_read_dirs": extra_dirs,
                }
                # Legacy migration: plaintext api_key -> .env reference.
                migrated_any = False
                for p in providers:
                    try:
                        if _migrate_legacy_provider_key(
                            p, is_active=(p.get("id") == active_id), app_dir=app_dir
                        ):
                            migrated_any = True
                    except Exception as exc:
                        print(
                            "[mini-agent] WARNING: legacy provider-key migration failed "
                            f"for provider {p.get('id')!r} ({exc}); plaintext key remains "
                            "in providers.json until the next successful load. "
                            "Fix the filesystem permissions and reload."
                        )
                if migrated_any:
                    try:
                        save_providers_store(store, app_dir)
                    except Exception as exc:
                        print(
                            "[mini-agent] WARNING: could not rewrite providers.json after "
                            f"legacy key migration ({exc}); keys were moved to .env but the "
                            "on-disk providers.json still contains plaintext until rewritten. "
                            "Fix the filesystem permissions and reload."
                        )
                    else:
                        if not _PROVIDER_LEGACY_MIGRATION_WARNED:
                            _PROVIDER_LEGACY_MIGRATION_WARNED = True
                            print(
                                "[mini-agent] migrated legacy plaintext provider key(s) "
                                "from providers.json into .env (providers.json no longer stores keys)."
                            )
                return store
        except (OSError, json.JSONDecodeError):
            pass

    # Auto-seed from current .env when providers.json does not exist yet
    # (or exists but failed to parse above). Reference-only seed: the key
    # stays in .env as LLM_API_KEY.
    # Seed only from this app dir's .env (already loaded above), not from
    # ambient process env that another app/test may have populated.
    _seed_env = dotenv_values(root / ".env")
    seed_key = (_seed_env.get("LLM_API_KEY") or "").strip()
    if seed_key and seed_key.lower() not in _PLACEHOLDER_KEYS:
        base_url = (_seed_env.get("LLM_BASE_URL") or "").strip()
        model = (_seed_env.get("LLM_MODEL") or "").strip() or "gpt-4o-mini"
        pid = "prov_default"
        seed_key_env = _provider_key_env_name(pid)
        _upsert_env_file(root / ".env", {seed_key_env: seed_key})
        store = {
            "active": pid,
            "providers": [
                {
                    "id": pid,
                    "name": _infer_provider_name(base_url, model),
                    "base_url": base_url,
                    "api_key_env": seed_key_env,
                    "model": model,
                }
            ],
        }
        save_providers_store(store, root)
        return store

    return {"active": "", "providers": [], "extra_read_dirs": []}


def save_providers_store(store: dict[str, Any], app_dir: Path | None = None) -> Path:
    """Persist the providers store WITHOUT any plaintext key (Plan A).

    Keys live only in .env; this file records `api_key_env` references.
    Atomic write + ACL tightening (best-effort) like .env itself.
    """
    from sessions import _atomic_write_text

    root = app_dir or get_app_dir()
    path = root / PROVIDERS_FILE
    _atomic_write_text(
        path,
        json.dumps(_strip_key_refs(store), ensure_ascii=False, indent=2) + "\n",
        restrict_acl=True,
    )
    return path


def load_extra_read_dirs(app_dir: Path | None = None) -> list[Path]:
    """Return deduplicated existing read-only reference directories from local config + MINI_AGENT_READ_DIRS."""
    store = load_providers_store(app_dir)
    raw_items: list[str] = list(store.get("extra_read_dirs") or [])
    env_dirs = os.getenv("MINI_AGENT_READ_DIRS", "").strip()
    if env_dirs:
        for part in env_dirs.split(os.pathsep):
            cleaned = part.strip()
            if cleaned:
                raw_items.append(cleaned)

    seen: set[str] = set()
    resolved_dirs: list[Path] = []
    for item in raw_items:
        try:
            p = Path(item).expanduser().resolve()
        except OSError:
            continue
        if not p.is_dir():
            continue
        key = os.path.normcase(str(p))
        if key not in seen:
            seen.add(key)
            resolved_dirs.append(p)
    return resolved_dirs


def save_extra_read_dirs(paths: list[str], app_dir: Path | None = None) -> list[str]:
    """Persist deduplicated read-only reference directory paths into local providers.json."""
    store = load_providers_store(app_dir)
    seen: set[str] = set()
    cleaned_list: list[str] = []
    for raw in paths:
        s = str(raw or "").strip()
        if not s:
            continue
        try:
            p = str(Path(s).expanduser().resolve())
        except OSError:
            continue
        key = os.path.normcase(p)
        if key not in seen:
            seen.add(key)
            cleaned_list.append(p)
    store["extra_read_dirs"] = cleaned_list
    save_providers_store(store, app_dir)
    return cleaned_list


def format_extra_read_dirs_prompt(dirs: list[Path] | None) -> str:
    """Build a concise system-prompt note for configured read-only reference/KB directories."""
    if not dirs:
        return ""
    kb_lines: list[str] = []
    ref_lines: list[str] = []
    for d in dirs:
        idx_file = d / "INDEX.md"
        if idx_file.is_file():
            kb_lines.append(str(idx_file))
        else:
            ref_lines.append(str(d))
    parts: list[str] = []
    if kb_lines:
        parts.append(
            "Personal/reference knowledge base available (read-only): "
            + ", ".join(kb_lines)
            + ". When asked about past projects, conventions, playbooks, or prior decisions, "
            "read the INDEX.md first and then read only the relevant entries."
        )
    if ref_lines:
        parts.append(
            "Additional read-only reference directories directly readable via read/glob/grep: "
            + ", ".join(ref_lines)
            + "."
        )
    return " " + " ".join(parts) if parts else ""


def get_public_providers(app_dir: Path | None = None) -> tuple[str, list[dict[str, Any]]]:
    """Return (active_id, providers_with_masked_keys) safe for frontend display."""
    store = load_providers_store(app_dir)
    root = app_dir or get_app_dir()
    public: list[dict[str, Any]] = []
    for p in store["providers"]:
        raw_key = _resolve_provider_key(p, app_dir=root)
        if raw_key:
            key_source = "legacy" if str(p.get("api_key") or "").strip() else "env"
        else:
            key_source = "none"
        public.append(
            {
                "id": str(p.get("id") or ""),
                "name": str(p.get("name") or p.get("model") or "Provider"),
                "base_url": str(p.get("base_url") or ""),
                "model": str(p.get("model") or ""),
                "has_key": bool(raw_key.strip()),
                "api_key_masked": mask_api_key(raw_key),
                "key_source": key_source,
            }
        )
    return str(store.get("active") or ""), public


def upsert_provider(
    app_dir: Path,
    *,
    provider_id: str | None,
    name: str,
    base_url: str,
    api_key: str,
    model: str,
    activate: bool = True,
) -> dict[str, Any]:
    """Create or update a provider entry; preserves existing key if `api_key` is blank on edit.

    Plan A: the key is persisted in `<app_dir>/.env` under the provider's
    deterministic env name (`LLM_PROVIDER_KEY_*`); providers.json only stores
    the `api_key_env` reference. Blank key on edit keeps the stored key.
    """
    store = load_providers_store(app_dir)
    providers: list[dict[str, Any]] = store["providers"]
    cleaned_url = base_url.strip()
    cleaned_model = model.strip() or "gpt-4o-mini"
    cleaned_name = name.strip() or _infer_provider_name(cleaned_url, cleaned_model)
    cleaned_key = api_key.strip()

    target: dict[str, Any] | None = None
    if provider_id:
        for p in providers:
            if p.get("id") == provider_id:
                target = p
                break

    if target is not None:
        target["name"] = cleaned_name
        target["base_url"] = cleaned_url
        target["model"] = cleaned_model
        if cleaned_key:
            _persist_provider_key_env(target, cleaned_key, app_dir)
        final_id = str(target["id"])
        final_key = _resolve_provider_key(target, app_dir=app_dir)
    else:
        final_id = f"prov_{uuid.uuid4().hex[:8]}"
        final_key = cleaned_key
        target = {
            "id": final_id,
            "name": cleaned_name,
            "base_url": cleaned_url,
            "model": cleaned_model,
        }
        providers.append(target)
        if cleaned_key:
            _persist_provider_key_env(target, cleaned_key, app_dir)
            final_key = cleaned_key

    if activate or not store.get("active"):
        store["active"] = final_id
        # Mirror to LLM_API_KEY so generic .env loaders (load_dotenv) see it.
        # A keyless activation must clear the previous provider's mirrored
        # key; leaving it would silently send provider A's credential to
        # provider B's base_url.
        if final_key:
            _upsert_env_file(
                app_dir / ".env",
                {"LLM_API_KEY": final_key, "LLM_BASE_URL": cleaned_url, "LLM_MODEL": cleaned_model},
            )
        else:
            _remove_env_keys(
                app_dir / ".env",
                {"LLM_API_KEY"},
                extra_updates={"LLM_BASE_URL": cleaned_url, "LLM_MODEL": cleaned_model},
            )

    save_providers_store(store, app_dir)
    return store


def activate_provider(app_dir: Path, provider_id: str) -> dict[str, Any]:
    """Activate a saved provider and sync it into .env + os.environ."""
    store = load_providers_store(app_dir)
    for p in store["providers"]:
        if p.get("id") == provider_id:
            key = _resolve_provider_key(p, app_dir=app_dir)
            env_updates = {
                "LLM_BASE_URL": str(p.get("base_url") or ""),
                "LLM_MODEL": str(p.get("model") or ""),
            }
            if key:
                _upsert_env_file(app_dir / ".env", {"LLM_API_KEY": key, **env_updates})
            else:
                # Never leave the previous provider's key mirrored for a
                # keyless provider: it would be sent to the wrong base_url.
                _remove_env_keys(
                    app_dir / ".env", {"LLM_API_KEY"}, extra_updates=env_updates
                )
            store["active"] = provider_id
            save_providers_store(store, app_dir)
            return p
    raise KeyError(f"Provider not found: {provider_id}")


def delete_provider(app_dir: Path, provider_id: str) -> dict[str, Any]:
    """Delete a saved provider; if it was active, switch active to the first remaining one."""
    store = load_providers_store(app_dir)
    before = len(store["providers"])
    remaining = [p for p in store["providers"] if p.get("id") != provider_id]
    if len(remaining) == before:
        raise KeyError(f"Provider not found: {provider_id}")
    was_active = store.get("active") == provider_id
    fallback = remaining[0] if (was_active and remaining) else None
    fallback_key = _resolve_provider_key(fallback, app_dir=app_dir) if fallback else ""

    env_keys_to_remove = {_provider_key_env_name(provider_id)}
    env_updates: dict[str, str] = {}
    if fallback is not None:
        env_updates = {
            "LLM_BASE_URL": str(fallback.get("base_url") or ""),
            "LLM_MODEL": str(fallback.get("model") or ""),
        }
        if fallback_key:
            env_updates["LLM_API_KEY"] = fallback_key
        else:
            env_keys_to_remove.add("LLM_API_KEY")
    elif was_active:
        # Deleted the last provider: clear the mirrored key too.
        env_keys_to_remove.add("LLM_API_KEY")

    _remove_env_keys(
        app_dir / ".env", env_keys_to_remove, extra_updates=env_updates or None
    )
    store["providers"] = remaining
    if was_active:
        store["active"] = str(fallback["id"]) if fallback is not None else ""
    # else: deleting a non-active provider preserves the current active id.
    save_providers_store(store, app_dir)
    return store


def test_provider_connection(
    *,
    base_url: str,
    api_key: str,
    model: str,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Test an OpenAI-compatible provider (latency, chat reply, tool calling, models)."""
    cleaned_url = base_url.strip()
    cleaned_model = model.strip()
    cleaned_key = api_key.strip()
    if not cleaned_model:
        return {"ok": False, "error": "請填寫 Model 名稱"}
    if not cleaned_key:
        low_url = cleaned_url.lower()
        if any(h in low_url for h in ("127.0.0.1", "localhost", "0.0.0.0")):
            cleaned_key = "local-no-key"
        else:
            return {"ok": False, "error": "請填寫 API Key"}

    kwargs: dict[str, Any] = {
        "api_key": cleaned_key,
        "timeout": timeout,
        "max_retries": 0,
    }
    if cleaned_url:
        kwargs["base_url"] = cleaned_url
        if "opencode" in cleaned_url.lower():
            kwargs["default_headers"] = {
                "User-Agent": "mini-agent/0.1",
                "x-opencode-session": new_session_id(),
            }

    client = OpenAI(**kwargs)
    t0 = time.perf_counter()
    try:
        resp = client.chat.completions.create(
            model=cleaned_model,
            messages=[{"role": "user", "content": "Reply with OK only."}],
            max_tokens=16,
        )
        latency_ms = int(round((time.perf_counter() - t0) * 1000))
        reply = (resp.choices[0].message.content or "").strip()[:60]
    except Exception as exc:
        return {
            "ok": False,
            "latency_ms": int(round((time.perf_counter() - t0) * 1000)),
            "error": f"{type(exc).__name__}: {str(exc)[:220]}",
        }

    tools_ok = False
    try:
        t_resp = client.chat.completions.create(
            model=cleaned_model,
            messages=[{"role": "user", "content": "Call ping tool."}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "ping",
                        "description": "Connectivity test tool",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
            max_tokens=48,
        )
        tools_ok = bool(getattr(t_resp.choices[0].message, "tool_calls", None))
    except Exception:
        tools_ok = False

    models_found: list[str] = []
    try:
        m_resp = client.models.list()
        models_found = sorted(
            {m.id for m in getattr(m_resp, "data", []) if getattr(m, "id", None)}
        )[:30]
    except Exception:
        pass

    return {
        "ok": True,
        "latency_ms": latency_ms,
        "reply": reply or "OK",
        "tools_ok": tools_ok,
        "models": models_found,
    }

SYSTEM_PROMPT = (
    "You are Mini-Agent, a minimalist local coding and automation assistant. "
    "You have 4 core tools: read, write, edit, and bash. "
    "Inspect files before editing, keep edits surgical and exact, and verify "
    "important changes with bash when appropriate. "
    "Respond concisely and clearly."
)


def filter_skills_for_profile(
    all_skills: list[SkillInfo],
    profile: AgentProfile | None,
) -> list[SkillInfo]:
    """Filter discovered skills according to profile.skills (None = all)."""
    if profile is None or profile.skills is None:
        return all_skills
    wanted = {s.lower() for s in profile.skills}
    return [s for s in all_skills if s.name.lower() in wanted]


def discover_workspace_instructions(
    workspace_dir: Path | None = None,
    *,
    max_chars: int = 8000,
) -> str:
    """Auto-load AGENTS.md from the workspace root or its parent directory (OpenCode/Codex compatible)."""
    base_dir = (workspace_dir or Path.cwd()).resolve()
    candidates = [base_dir / "AGENTS.md"]
    if base_dir.parent != base_dir:
        candidates.append(base_dir.parent / "AGENTS.md")

    seen: set[Path] = set()
    sections: list[str] = []
    remaining = max_chars
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        try:
            content = resolved.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if not content:
            continue
        if len(content) > remaining:
            content = content[:remaining] + "\n...[AGENTS.md truncated]"
        sections.append(
            f"\n\n<workspace_instructions source=\"{resolved}\">\n{content}\n</workspace_instructions>"
        )
        remaining -= len(content)
        if remaining <= 0:
            break
    return "".join(sections)


def build_system_prompt(
    skills: list[SkillInfo] | None = None,
    profile: AgentProfile | None = None,
    *,
    workspace_dir: Path | None = None,
    include_workspace_instructions: bool = True,
    extensions: ExtensionRegistry | None = None,
    extra_read_dirs: list[Path] | None = None,
) -> str:
    """Build system prompt with profile persona, OS/shell context, AGENTS.md, extensions, KB dirs, and lazy skill index."""
    shell_hint = (
        "Windows cmd.exe (use dir, type, python, etc.; avoid bash-only syntax)"
        if os.name == "nt"
        else "POSIX sh"
    )
    persona = (
        profile.system_prompt
        if (profile is not None and profile.system_prompt)
        else SYSTEM_PROMPT
    )
    today_str = datetime.now().strftime("%Y-%m-%d (%A)")
    base = (
        f"{persona} "
        f"Runtime environment: OS={platform.system()}, shell={shell_hint}, "
        f"python={sys.executable}, local_date={today_str}."
    )
    if profile is not None and profile.allowed_tools is not None:
        base += f" Allowed tools: {', '.join(profile.allowed_tools) or 'none'}."
    if extensions is not None:
        ext_hints = extensions.get_system_prompts(
            profile.allowed_tools if profile is not None else None
        )
        if ext_hints:
            base += " " + " ".join(ext_hints)
    if extra_read_dirs:
        base += format_extra_read_dirs_prompt(extra_read_dirs)
    if include_workspace_instructions:
        base += discover_workspace_instructions(workspace_dir=workspace_dir)
    active_skills = skills if skills is not None else discover_skills()
    return base + format_skills_for_system_prompt(active_skills)


def expand_user_command(
    raw_input: str,
    skills_by_name: dict[str, SkillInfo],
    templates: dict[str, PromptTemplate],
) -> tuple[str, str | None]:
    """Expand `/skill:<name>` or `/<template>` commands into a full prompt.

    Returns (expanded_prompt, status_notice_or_None).
    """
    stripped = raw_input.strip()
    if not stripped.startswith("/"):
        return stripped, None

    parts = stripped.split(maxsplit=1)
    cmd = parts[0]
    args = parts[1].strip() if len(parts) > 1 else ""

    if cmd.lower().startswith("/skill:"):
        skill_name = cmd[len("/skill:") :].strip()
        skill = skills_by_name.get(skill_name)
        if skill is None:
            # Case-insensitive fallback
            for k, v in skills_by_name.items():
                if k.lower() == skill_name.lower():
                    skill = v
                    break
        if skill is None:
            raise KeyError(f"Unknown skill '{skill_name}'. Use /skills to list.")
        body = load_skill_body(skill)
        expanded = (
            f"Follow the instructions in skill '{skill.name}' below:\n\n"
            f"<skill name=\"{skill.name}\">\n{body}\n</skill>"
        )
        if args:
            expanded += f"\n\nUser request:\n{args}"
        return expanded, f"[Loaded skill: {skill.name}]"

    tpl_name = cmd[1:].lower()
    if tpl_name in templates:
        tpl = templates[tpl_name]
        return tpl.render(args), f"[Expanded prompt template: /{tpl.name}]"

    return stripped, None


def load_llm_config() -> tuple[str, str | None, str, str | None]:
    """Load LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, and optional LLM_FALLBACK_MODEL."""
    load_app_env()

    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "").strip() or None
    model = os.getenv("LLM_MODEL", "").strip() or "gpt-4o-mini"
    fallback_model = os.getenv("LLM_FALLBACK_MODEL", "").strip() or None

    if not api_key:
        if base_url:
            # Local OpenAI-compatible servers (e.g. LM Studio, Ollama) often accept any key
            api_key = "local-no-key"
        else:
            raise RuntimeError(
                "Missing LLM_API_KEY environment variable. "
                "Set LLM_API_KEY (or configure .env from .env.example)."
            )

    return api_key, base_url, model, fallback_model


def create_client(
    api_key: str | None = None,
    base_url: str | None = None,
    session_id: str | None = None,
) -> tuple[OpenAI, str, str | None]:
    """Create an OpenAI-compatible client and return (client, model, fallback_model)."""
    env_key, env_base_url, model, fallback_model = load_llm_config()
    final_key = api_key if api_key is not None else env_key
    final_base_url = base_url if base_url is not None else env_base_url

    timeout = float(os.getenv("LLM_TIMEOUT", str(DEFAULT_LLM_TIMEOUT)))
    client_kwargs: dict[str, Any] = {
        "api_key": final_key,
        "timeout": timeout,
        "max_retries": 1,
    }
    if final_base_url:
        client_kwargs["base_url"] = final_base_url
        if "opencode" in final_base_url.lower():
            sid = session_id or new_session_id()
            client_kwargs["default_headers"] = {
                "User-Agent": "mini-agent/0.1",
                "x-opencode-session": sid,
            }

    return OpenAI(**client_kwargs), model, fallback_model


def _assistant_message_to_dict(message: Any) -> dict[str, Any]:
    """Convert an OpenAI SDK ChatCompletionMessage (or plain dict) into a plain dict."""
    if isinstance(message, dict):
        return message

    msg_dict: dict[str, Any] = {
        "role": "assistant",
        "content": message.content or "",
    }
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        msg_dict["tool_calls"] = [
            {
                "id": tc.id,
                "type": getattr(tc, "type", "function"),
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in tool_calls
        ]
    return msg_dict


def _consume_completion(
    response: Any,
    *,
    spinner: StatusSpinner | None = None,
    stream_prefix: str = "",
    step_label: str = "",
    model: str = "",
    token_callback: Callable[[str], None] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Consume either a standard ChatCompletion or a streaming chunk iterator.

    Returns (assistant_msg_dict, printed_to_stdout).
    """
    if hasattr(response, "choices"):
        if spinner:
            spinner.stop()
        return _assistant_message_to_dict(response.choices[0].message), False

    content_parts: list[str] = []
    tool_calls_acc: dict[int, dict[str, Any]] = {}
    writer = None if token_callback is not None else StreamMarkdownWriter(prefix=stream_prefix)
    saw_reasoning = False

    try:
        for chunk in response:
            choices = getattr(chunk, "choices", None)
            if not choices:
                continue
            delta = getattr(choices[0], "delta", None)
            if delta is None:
                continue

            reasoning = getattr(delta, "reasoning_content", None) or getattr(
                delta, "reasoning", None
            )
            if reasoning and spinner and not saw_reasoning:
                saw_reasoning = True
                spinner.update(f"{step_label} reasoning ({model})...")

            text_piece = getattr(delta, "content", None)
            if text_piece:
                if token_callback is not None:
                    token_callback(text_piece)
                elif writer is not None:
                    if not writer.started and spinner:
                        spinner.stop()
                    writer.write(text_piece)
                content_parts.append(text_piece)

            tc_deltas = getattr(delta, "tool_calls", None)
            if tc_deltas:
                if spinner and not saw_reasoning:
                    spinner.update(f"{step_label} preparing tool call...")
                for tc in tc_deltas:
                    idx = getattr(tc, "index", 0) or 0
                    entry = tool_calls_acc.setdefault(
                        idx,
                        {
                            "id": "",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    if getattr(tc, "id", None):
                        entry["id"] = tc.id
                    if getattr(tc, "type", None):
                        entry["type"] = tc.type
                    fn = getattr(tc, "function", None)
                    if fn is not None:
                        if getattr(fn, "name", None):
                            entry["function"]["name"] += fn.name
                        if getattr(fn, "arguments", None):
                            entry["function"]["arguments"] += fn.arguments
    finally:
        if spinner:
            spinner.stop()
        if writer is not None:
            writer.finish()

    msg_dict: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(content_parts),
    }
    if tool_calls_acc:
        msg_dict["tool_calls"] = [
            tool_calls_acc[i] for i in sorted(tool_calls_acc.keys())
        ]
    return msg_dict, bool(writer.started) if writer is not None else False


def _request_completion_with_fallback(
    client: Any,
    model: str,
    fallback_model: str | None,
    messages: list[dict[str, Any]],
    *,
    allowed_tools: list[str] | None = None,
    include_ask_user: bool = False,
    extra_tool_schemas: list[dict[str, Any]] | None = None,
    stream: bool = True,
    verbose: bool = True,
    step_label: str = "",
    stream_prefix: str = "",
    token_callback: Callable[[str], None] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Call chat.completions.create (with optional streaming), falling back on error."""
    tools_schema = get_tools_schema(
        allowed_tools,
        include_ask_user=include_ask_user,
        extra_schemas=extra_tool_schemas,
    )
    req_kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    if tools_schema:
        req_kwargs["tools"] = tools_schema
        req_kwargs["tool_choice"] = "auto"
    if stream:
        req_kwargs["stream"] = True

    spinner = StatusSpinner(
        f"{step_label} thinking ({model})...".strip(),
        enabled=verbose,
    ).start()

    try:
        response = client.chat.completions.create(**req_kwargs)
        return _consume_completion(
            response,
            spinner=spinner,
            stream_prefix=stream_prefix,
            step_label=step_label,
            model=model,
            token_callback=token_callback,
        )
    except Exception as primary_exc:
        spinner.stop()
        if not fallback_model or fallback_model == model:
            raise
        if verbose:
            print(
                f"[fallback] primary model '{model}' failed ({primary_exc}); "
                f"retrying with '{fallback_model}'",
                file=sys.stderr,
                flush=True,
            )
        req_kwargs["model"] = fallback_model
        fb_spinner = StatusSpinner(
            f"{step_label} thinking ({fallback_model})...".strip(),
            enabled=verbose,
        ).start()
        try:
            response = client.chat.completions.create(**req_kwargs)
            return _consume_completion(
                response,
                spinner=fb_spinner,
                stream_prefix=stream_prefix,
                step_label=step_label,
                model=fallback_model,
                token_callback=token_callback,
            )
        finally:
            fb_spinner.stop()


def _poll_steering_input() -> str | None:
    """Non-blocking check for user steering trigger (Enter key on Windows TTY).

    When triggered between tool steps, prompts cleanly for a steering message
    (or `/stop` to halt the current turn gracefully).
    """
    if os.name != "nt":
        return None
    try:
        if not sys.stdin or not sys.stdin.isatty():
            return None
        import msvcrt

        triggered = False
        while msvcrt.kbhit():
            ch = msvcrt.getwch()
            if ch in ("\r", "\n"):
                triggered = True
        if not triggered:
            return None

        print(
            "\n[Steering paused — 輸入插話指示後按 Enter（留空繼續，輸入 /stop 提前停止）]",
            file=sys.stderr,
            flush=True,
        )
        return input("Steer> ")
    except (EOFError, KeyboardInterrupt):
        return "/stop"
    except Exception:
        return None


def _ask_user_cli(question: str, options: list[str]) -> str:
    """Simple numbered interactive prompt for classic CLI mode."""
    print(f"\n[Agent Question] {question}")
    for idx, opt in enumerate(options, start=1):
        print(f"  {idx}. {opt}")
    raw = input("Choice (number or custom text)> ").strip()
    if raw.isdigit():
        pick = int(raw)
        if 1 <= pick <= len(options):
            return options[pick - 1]
    return raw or options[0]


def _skill_read_roots(skills: list[SkillInfo]) -> list[Path]:
    """Return read-only paths for discovered skills so lazy `read` still works.

    If a skill lives inside a dedicated `.../skills/<name>/SKILL.md` folder, allow
    reading that skill folder; if `SKILL.md` sits directly at a repo root, allow
    reading only the `SKILL.md` file itself (not the entire parent repository).
    """
    roots: list[Path] = []
    seen: set[str] = set()
    for skill in skills:
        try:
            skill_file = skill.path.resolve()
        except OSError:
            continue
        parent = skill_file.parent
        allowed = (
            parent
            if parent.parent.name.lower() == "skills"
            else skill_file
        )
        key = os.path.normcase(str(allowed))
        if key not in seen:
            seen.add(key)
            roots.append(allowed)
    return roots


def run_agent_turn(
    messages: list[dict[str, Any]],
    client: Any,
    model: str,
    fallback_model: str | None = None,
    allowed_tools: list[str] | None = None,
    default_bash_timeout: int | None = None,
    blocked_command_patterns: list[str] | None = None,
    workspace_root: Path | None = None,
    allowed_paths: list[str] | None = None,
    extra_read_roots: list[Path] | None = None,
    enforce_workspace_jail: bool = True,
    session_approved_write_roots: list[Path] | None = None,
    session_approved_read_roots: list[Path] | None = None,
    session_approved_commands: set[str] | None = None,
    turbo_mode: bool | Callable[[], bool] = False,
    max_steps: int = DEFAULT_MAX_STEPS,
    keep_recent: int = DEFAULT_KEEP_RECENT,
    max_chars: int = DEFAULT_MAX_CHARS,
    verbose: bool = True,
    stream: bool = False,
    stream_prefix: str = "",
    steering_checker: Callable[[], str | None] | None = None,
    event_callback: Callable[[str, str], None] | None = None,
    ask_user_callback: Callable[[str, list[str]], str] | None = None,
    token_callback: Callable[[str], None] | None = None,
    extensions: ExtensionRegistry | None = None,
    profile_name: str = "default",
    agents_dir: Path = DEFAULT_AGENTS_DIR,
    sessions_dir: Path = DEFAULT_SESSIONS_DIR,
    call_depth: int = 0,
    call_stack: tuple[str, ...] = (),
    wrap_up_on_max_steps: bool = False,
) -> tuple[str, list[dict[str, Any]], bool]:
    """Execute one user turn with up to `max_steps` tool-calling iterations.

    Returns (reply_text, updated_messages, already_streamed_to_stdout).
    """
    write_allowed_roots: list[Path] | None = None
    read_allowed_roots: list[Path] | None = None
    turn_approved_write: list[Path] | None = session_approved_write_roots
    turn_approved_read: list[Path] | None = session_approved_read_roots
    turn_approved_cmds: set[str] = (
        session_approved_commands if session_approved_commands is not None else set()
    )
    if enforce_workspace_jail:
        effective_ws = (workspace_root or Path.cwd()).expanduser().resolve()
        write_allowed_roots = resolve_allowed_roots(effective_ws, allowed_paths)
        read_allowed_roots = resolve_allowed_roots(
            effective_ws, allowed_paths, extra_roots=extra_read_roots
        )
        if turn_approved_write is None:
            turn_approved_write = []
        if turn_approved_read is None:
            turn_approved_read = []

    extra_tool_schemas = (
        extensions.get_tool_schemas(allowed_tools)
        if extensions is not None and extensions.tools
        else None
    )

    unlimited = max_steps <= 0
    step_iter = itertools.count(1) if unlimited else range(1, max_steps + 1)
    sig_counts: dict[tuple[str, str], int] = {}
    hit_loop_guard = False
    for step in step_iter:
        messages = compact_messages(
            messages,
            client=client,
            model=model,
            fallback_model=fallback_model,
            keep_recent=keep_recent,
            max_chars=max_chars,
            current_step=step,
        )

        step_tag = f"step {step}" if unlimited else f"step {step}/{max_steps}"
        step_label = f"[{step_tag}]"
        if event_callback is not None:
            event_callback("thinking", f"{step_tag} • thinking...")
        assistant_dict, streamed = _request_completion_with_fallback(
            client=client,
            model=model,
            fallback_model=fallback_model,
            messages=messages,
            allowed_tools=allowed_tools,
            include_ask_user=ask_user_callback is not None,
            extra_tool_schemas=extra_tool_schemas,
            stream=stream,
            verbose=verbose,
            step_label=step_label,
            stream_prefix=stream_prefix,
            token_callback=token_callback,
        )
        messages.append(assistant_dict)

        tool_calls = assistant_dict.get("tool_calls")
        if not tool_calls:
            final_reply = (assistant_dict.get("content") or "").strip()
            if extensions is not None:
                ext_ctx = ExtensionContext(
                    workspace_root=(workspace_root or Path.cwd()).expanduser().resolve(),
                    profile_name=profile_name,
                    allowed_tools=allowed_tools,
                    allowed_paths=allowed_paths,
                    blocked_command_patterns=blocked_command_patterns,
                    agents_dir=agents_dir,
                    sessions_dir=sessions_dir,
                    client=client,
                    model=model,
                    fallback_model=fallback_model,
                    turbo_mode=turbo_mode() if callable(turbo_mode) else bool(turbo_mode),
                    event_callback=event_callback,
                    steering_checker=steering_checker,
                    call_depth=call_depth,
                    call_stack=call_stack,
                    run_once=run_once,
                    registry=extensions,
                )
                extensions.emit("after_turn", final_reply, ext_ctx)
            return final_reply, messages, streamed

        interim_text = (assistant_dict.get("content") or "").strip()
        if interim_text and event_callback is not None:
            event_callback("thought", interim_text)

        pending_image_msgs: list[dict[str, Any]] = []
        for tc in tool_calls:
            fn_name = tc["function"]["name"]
            fn_args = tc["function"]["arguments"]
            preview = truncate_preview(fn_args, max_len=64)
            if event_callback is not None:
                event_callback("tool_start", f"{step_tag} • {fn_name}({preview})")
            tool_spinner = StatusSpinner(
                f"{step_label} tool -> {fn_name}({preview})",
                enabled=verbose and fn_name != "ask_user",
            ).start()
            current_turbo = turbo_mode() if callable(turbo_mode) else bool(turbo_mode)
            ext_handlers: dict[str, Callable[..., str]] | None = None
            ext_ctx: ExtensionContext | None = None
            if extensions is not None and (extensions.tools or extensions.hooks):
                ext_ctx = ExtensionContext(
                    workspace_root=(workspace_root or Path.cwd()).expanduser().resolve(),
                    profile_name=profile_name,
                    allowed_tools=allowed_tools,
                    allowed_paths=allowed_paths,
                    blocked_command_patterns=blocked_command_patterns,
                    agents_dir=agents_dir,
                    sessions_dir=sessions_dir,
                    client=client,
                    model=model,
                    fallback_model=fallback_model,
                    turbo_mode=current_turbo,
                    event_callback=event_callback,
                    steering_checker=steering_checker,
                    call_depth=call_depth,
                    call_stack=call_stack,
                    run_once=run_once,
                    registry=extensions,
                )
                if extensions.tools:
                    ext_handlers = extensions.build_bound_handlers(ext_ctx)
            blocked_by_hook: str | None = None
            if extensions is not None and ext_ctx is not None:
                try:
                    extensions.emit("before_tool", fn_name, fn_args, ext_ctx)
                except PermissionError as exc:
                    blocked_by_hook = f"Error: Blocked by extension hook: {exc}"
            if blocked_by_hook is not None:
                result = blocked_by_hook
            else:
                result = execute_tool(
                    fn_name,
                    fn_args,
                    allowed_tools=allowed_tools,
                    default_bash_timeout=default_bash_timeout,
                    blocked_command_patterns=blocked_command_patterns,
                    ask_user_callback=ask_user_callback,
                    write_allowed_roots=write_allowed_roots,
                    read_allowed_roots=read_allowed_roots,
                    session_approved_write_roots=turn_approved_write,
                    session_approved_read_roots=turn_approved_read,
                    session_approved_commands=turn_approved_cmds,
                    turbo_mode=current_turbo,
                    extra_handlers=ext_handlers,
                )
            if extensions is not None and ext_ctx is not None:
                try:
                    feedback_notes = extensions.emit(
                        "after_tool", fn_name, fn_args, result, ext_ctx
                    )
                    if feedback_notes:
                        result = f"{result}\n\n" + "\n".join(feedback_notes)
                except PermissionError:
                    pass
            elapsed = tool_spinner.elapsed()
            if event_callback is not None:
                event_callback(
                    "tool_done",
                    f"↳ {fn_name}({preview}) [{elapsed:.1f}s]",
                )
            if verbose:
                if is_stderr_tty():
                    done_line = (
                        f"[dim]{step_label}[/dim] [green]tool ->[/green] "
                        f"[bold]{fn_name}[/bold]({preview}) [dim][{elapsed:.1f}s][/dim]"
                    )
                else:
                    done_line = (
                        f"{step_label} tool -> {fn_name}({preview}) [{elapsed:.1f}s]"
                    )
            else:
                done_line = None
            tool_spinner.stop(done_line)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": result,
                }
            )
            img_msg = extract_image_attachment(
                fn_name, fn_args, result, workspace_root=effective_ws
            )
            if img_msg is not None:
                pending_image_msgs.append(img_msg)

        messages.extend(pending_image_msgs)

        # Loop guard: detect repeated identical tool calls (e.g. amnesia re-read loops)
        repeated_sig: tuple[str, str] | None = None
        repeated_count = 0
        for tc in tool_calls:
            sig = (tc["function"]["name"], (tc["function"]["arguments"] or "").strip())
            sig_counts[sig] = sig_counts.get(sig, 0) + 1
            if sig_counts[sig] > repeated_count:
                repeated_count = sig_counts[sig]
                repeated_sig = sig
        if repeated_sig is not None and repeated_count >= 6:
            hit_loop_guard = True
            if event_callback is not None:
                event_callback(
                    "steer",
                    f"Loop guard: repeated {repeated_sig[0]} {repeated_count}x; wrapping up.",
                )
            break
        if repeated_sig is not None and repeated_count >= 3:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"[Loop guard]: You have already called `{repeated_sig[0]}` with the "
                        f"exact same arguments {repeated_count} times in this turn. Do NOT "
                        "repeat the same call again; act on what you already have or wrap up "
                        "and return your result now."
                    ),
                }
            )

        if steering_checker is not None:
            steer_msg = steering_checker()
            if steer_msg is not None:
                cleaned_steer = steer_msg.strip()
                if cleaned_steer.lower() in {"/stop", "stop"}:
                    if event_callback is not None:
                        event_callback("steer", "Stopped by user steering (/stop).")
                    return "[Stopped by user steering request.]", messages, False
                if cleaned_steer:
                    if event_callback is not None:
                        event_callback("steer", f"Applied steering: {cleaned_steer}")
                    messages.append(
                        {
                            "role": "user",
                            "content": f"[User steering mid-run — please address this in your next step/reply]: {cleaned_steer}",
                        }
                    )

    if hit_loop_guard or (wrap_up_on_max_steps and max_steps > 0):
        if event_callback is not None:
            event_callback("thinking", "summarizing findings...")
        wrap_reason = (
            "Loop guard triggered (repeated identical tool call detected). "
            "Stop calling tools and immediately return a concise summary of "
            "what is already completed and any remaining blocker."
            if hit_loop_guard
            else (
                "Step budget reached. Stop calling tools and immediately return "
                "a concise summary of everything you have found so far."
            )
        )
        messages.append({"role": "user", "content": wrap_reason})
        try:
            wrap_msg, wrap_streamed = _request_completion_with_fallback(
                client=client,
                model=model,
                fallback_model=fallback_model,
                messages=messages,
                allowed_tools=[],
                include_ask_user=False,
                extra_tool_schemas=None,
                stream=stream,
                verbose=verbose,
                step_label="[wrap-up]",
                stream_prefix=stream_prefix,
                token_callback=token_callback,
            )
            messages.append(wrap_msg)
            wrap_reply = (wrap_msg.get("content") or "").strip()
            if wrap_reply:
                return wrap_reply, messages, wrap_streamed
        except Exception:
            pass

    limit_msg = (
        f"[Stopped: reached max_steps={max_steps} without a final response.]"
    )
    return limit_msg, messages, False


def run_once(
    prompt: str,
    *,
    client: Any | None = None,
    model: str | None = None,
    fallback_model: str | None = None,
    agent_name: str | None = None,
    max_steps: int | None = None,
    verbose: bool = False,
    stream: bool = False,
    agents_dir: Path = DEFAULT_AGENTS_DIR,
    sessions_dir: Path = DEFAULT_SESSIONS_DIR,
    workspace_root: Path | None = None,
    turbo_mode: bool = False,
    extensions: ExtensionRegistry | None = None,
    allowed_tools_override: list[str] | None = None,
    allowed_paths_override: list[str] | None = None,
    blocked_command_patterns_override: list[str] | None = None,
    system_prompt_override: str | None = None,
    call_depth: int = 0,
    call_stack: tuple[str, ...] = (),
    event_callback: Callable[[str, str], None] | None = None,
    steering_checker: Callable[[], str | None] | None = None,
    wrap_up_on_max_steps: bool = False,
) -> str:
    """Run a single non-interactive prompt with a fresh messages list.

    Designed for cron jobs, Windows Task Scheduler, or programmatic scripts.
    """
    load_app_env()
    profile = resolve_profile(
        agent_name,
        agents_dir=agents_dir,
        sessions_dir=sessions_dir,
        persist_if_requested=False,
    )

    if client is None or model is None:
        default_client, default_model, default_fallback = create_client()
        client = client or default_client
        model = model or profile.model or default_model
        if fallback_model is None:
            fallback_model = profile.fallback_model or default_fallback
    elif fallback_model is None:
        fallback_model = profile.fallback_model

    effective_max_steps = (
        max_steps
        if max_steps is not None
        else (profile.max_steps if profile.max_steps is not None else DEFAULT_MAX_STEPS)
    )

    skills = filter_skills_for_profile(discover_skills(), profile)
    skills_by_name = {s.name: s for s in skills}
    templates = discover_prompt_templates()
    expanded_prompt, notice = expand_user_command(prompt, skills_by_name, templates)
    if notice and verbose:
        print(notice, file=sys.stderr, flush=True)

    effective_allowed_tools = (
        allowed_tools_override
        if allowed_tools_override is not None
        else profile.allowed_tools
    )
    configured_read_dirs = load_extra_read_dirs(get_app_dir())
    effective_system_prompt = (
        system_prompt_override
        if system_prompt_override is not None
        else build_system_prompt(
            skills, profile, extensions=extensions, extra_read_dirs=configured_read_dirs
        )
    )
    effective_allowed_paths = (
        allowed_paths_override
        if allowed_paths_override is not None
        else profile.allowed_paths
    )
    effective_blocked_patterns = (
        blocked_command_patterns_override
        if blocked_command_patterns_override is not None
        else profile.blocked_command_patterns
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": effective_system_prompt},
        {"role": "user", "content": expanded_prompt},
    ]
    reply, _, streamed = run_agent_turn(
        messages,
        client=client,
        model=model,
        fallback_model=fallback_model,
        allowed_tools=effective_allowed_tools,
        default_bash_timeout=profile.default_bash_timeout,
        blocked_command_patterns=effective_blocked_patterns,
        workspace_root=workspace_root or Path.cwd(),
        allowed_paths=effective_allowed_paths,
        extra_read_roots=_skill_read_roots(skills) + configured_read_dirs,
        turbo_mode=turbo_mode,
        max_steps=effective_max_steps,
        max_chars=get_default_max_chars(profile.max_context_chars),
        verbose=verbose,
        stream=stream,
        steering_checker=steering_checker,
        event_callback=event_callback,
        extensions=extensions,
        profile_name=profile.name,
        agents_dir=agents_dir,
        sessions_dir=sessions_dir,
        call_depth=call_depth,
        call_stack=call_stack,
        wrap_up_on_max_steps=wrap_up_on_max_steps,
    )
    if stream and not streamed and reply:
        print(reply)
    return reply


def run_interactive(
    *,
    client: Any | None = None,
    model: str | None = None,
    fallback_model: str | None = None,
    agent_name: str | None = None,
    max_steps: int | None = None,
    stream: bool = True,
    resume: str | None = None,
    agents_dir: Path = DEFAULT_AGENTS_DIR,
    sessions_dir: Path = DEFAULT_SESSIONS_DIR,
    turbo_mode: bool = False,
) -> None:
    """Start an interactive multi-turn CLI session with sticky Agent Profiles."""
    load_app_env()
    profile = resolve_profile(
        agent_name,
        agents_dir=agents_dir,
        sessions_dir=sessions_dir,
        persist_if_requested=True,
    )
    all_profiles = discover_profiles(agents_dir=agents_dir)
    active_sessions_dir = profile.sessions_dir(sessions_dir)
    skills = filter_skills_for_profile(discover_skills(), profile)
    skills_by_name = {s.name: s for s in skills}
    templates = discover_prompt_templates()

    session_id = new_session_id()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": build_system_prompt(skills, profile)}
    ]

    if resume is not None:
        target_id = (
            resume
            if resume != "__LATEST__"
            else get_latest_session_id(active_sessions_dir)
        )
        if not target_id:
            print(
                f"[Resume] No previous session found for agent '{profile.name}'; "
                "starting a new session."
            )
        else:
            try:
                session_id, loaded_msgs, meta = load_session(
                    target_id, active_sessions_dir
                )
                messages = loaded_msgs or messages
                print(
                    f"[Resumed session {session_id} (@{profile.name})] "
                    f"({len(messages)} messages, updated {meta.get('updated_at', '?')})"
                )
            except (FileNotFoundError, ValueError) as exc:
                print(f"[Resume error] {exc} Starting a new session.")

    custom_client = client is not None
    env_model_default: str | None = None
    env_fallback_default: str | None = None
    if client is None or model is None:
        default_client, env_model_default, env_fallback_default = create_client(
            session_id=session_id
        )
        client = client or default_client

    active_model = model or profile.model or env_model_default or "gpt-4o-mini"
    active_fallback = (
        fallback_model
        if fallback_model is not None
        else (profile.fallback_model or env_fallback_default)
    )
    effective_max_steps = (
        max_steps
        if max_steps is not None
        else (profile.max_steps if profile.max_steps is not None else DEFAULT_MAX_STEPS)
    )

    print_banner(
        model=active_model,
        fallback_model=active_fallback,
        session_id=session_id,
        stream=stream,
        max_steps=effective_max_steps,
        agent_name=profile.name,
        allowed_tools=profile.allowed_tools,
        skill_names=[s.name for s in skills],
        prompt_names=list(templates.keys()),
    )

    def _toolbar() -> Any:
        return build_bottom_toolbar(
            model=active_model,
            session_id=session_id,
            used_chars=estimate_chars(messages),
            max_chars=get_default_max_chars(profile.max_context_chars),
            msg_count=len(messages),
            agent_name=profile.name,
        )

    extra_cmds = (
        [f"/agent {name}" for name in sorted(all_profiles.keys())]
        + [f"/skill:{s.name}" for s in skills]
        + [f"/{name}" for name in templates]
    )
    active_extensions = load_extensions(app_dir=get_app_dir())
    prompt_reader = PromptInput(
        history_path=sessions_dir / ".input_history",
        toolbar_provider=_toolbar,
        extra_commands=extra_cmds,
    )
    session_approved_write_roots: list[Path] = []
    session_approved_read_roots: list[Path] = []
    session_approved_commands: set[str] = set()
    active_turbo = bool(turbo_mode)
    saved_any = len(messages) > 1

    while True:
        try:
            user_input = prompt_reader.read()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "/exit", "/quit"}:
            print("Bye!")
            break
        if user_input.lower() == "/help":
            print_help()
            continue
        if user_input.lower() in {"/turbo", "/safe"}:
            active_turbo = user_input.lower() == "/turbo"
            mode_label = "⚡ Turbo（跳過黃燈確認，仍守住紅燈底線）" if active_turbo else "🛡️ Safe（黃燈需確認）"
            print(f"[Security Mode] {mode_label}\n")
            continue
        if user_input.lower() == "/agents":
            all_profiles = discover_profiles(agents_dir=agents_dir)
            print_agents_table(all_profiles, profile.name)
            print()
            continue
        if user_input.lower() == "/models":
            try:
                resp_models = client.models.list()
                model_ids = sorted(
                    {m.id for m in getattr(resp_models, "data", []) if getattr(m, "id", None)}
                )
                if not model_ids:
                    print("[No models returned by endpoint]\n")
                else:
                    print(f"[Available models ({len(model_ids)})]")
                    for mid in model_ids:
                        mark = " *" if mid == active_model else ""
                        print(f"  - {mid}{mark}")
                    print()
            except Exception as exc:
                print(f"[Error listing models] {exc}\n", file=sys.stderr)
            continue
        if user_input.lower().startswith("/model"):
            parts = user_input.split(maxsplit=1)
            target_model = parts[1].strip() if len(parts) > 1 else ""
            if not target_model:
                fb_txt = f" (fallback: {active_fallback})" if active_fallback else ""
                print(f"[Current model: {active_model}{fb_txt}]\n")
                continue
            if target_model.lower() == "reset":
                active_model = model or profile.model or env_model_default or "gpt-4o-mini"
                print(f"[Model reset to default: {active_model}] (conversation kept)\n")
            else:
                active_model = target_model
                print(f"[Switched model to: {active_model}] (conversation kept)\n")
            continue
        if user_input.lower().startswith("/agent"):
            parts = user_input.split(maxsplit=1)
            target_agent = parts[1].strip() if len(parts) > 1 else ""
            if not target_agent:
                all_profiles = discover_profiles(agents_dir=agents_dir)
                print_agents_table(all_profiles, profile.name)
                print()
                continue
            try:
                profile = resolve_profile(
                    target_agent,
                    agents_dir=agents_dir,
                    sessions_dir=sessions_dir,
                    persist_if_requested=True,
                )
            except KeyError as exc:
                print(f"[Error] {exc}\n", file=sys.stderr)
                continue

            active_sessions_dir = profile.sessions_dir(sessions_dir)
            skills = filter_skills_for_profile(discover_skills(), profile)
            skills_by_name = {s.name: s for s in skills}
            templates = discover_prompt_templates()
            session_id = new_session_id()
            messages = [
                {"role": "system", "content": build_system_prompt(skills, profile)}
            ]
            if not custom_client:
                client, env_model_default, env_fallback_default = create_client(
                    session_id=session_id
                )
            active_model = model or profile.model or env_model_default or "gpt-4o-mini"
            active_fallback = (
                fallback_model
                if fallback_model is not None
                else (profile.fallback_model or env_fallback_default)
            )
            effective_max_steps = (
                max_steps
                if max_steps is not None
                else (profile.max_steps or DEFAULT_MAX_STEPS)
            )
            saved_any = False
            session_approved_write_roots.clear()
            session_approved_read_roots.clear()
            session_approved_commands.clear()
            print(
                f"[Switched to agent '@{profile.name}'] "
                f"(model: {active_model}, session: {session_id})\n"
            )
            continue
        if user_input.lower() == "/skills":
            skills = filter_skills_for_profile(discover_skills(), profile)
            skills_by_name = {s.name: s for s in skills}
            print_skills_table(skills)
            print()
            continue
        if user_input.lower() == "/prompts":
            templates = discover_prompt_templates()
            print_prompts_table(templates)
            print()
            continue
        if user_input.lower() == "/sessions":
            print_sessions_table(
                list_sessions(sessions_dir=active_sessions_dir, limit=15)
            )
            print()
            continue
        if user_input.lower() == "/clear":
            skills = filter_skills_for_profile(discover_skills(), profile)
            skills_by_name = {s.name: s for s in skills}
            templates = discover_prompt_templates()
            session_id = new_session_id()
            messages = [
                {"role": "system", "content": build_system_prompt(skills, profile)}
            ]
            if not custom_client:
                client, env_model_default, env_fallback_default = create_client(
                    session_id=session_id
                )
            saved_any = False
            session_approved_write_roots.clear()
            session_approved_read_roots.clear()
            session_approved_commands.clear()
            print(f"[New session started for @{profile.name}: {session_id}]\n")
            continue
        if user_input.lower().startswith("/resume"):
            parts = user_input.split(maxsplit=1)
            arg = parts[1].strip() if len(parts) > 1 else ""
            target_id = arg or get_latest_session_id(active_sessions_dir)
            if not target_id:
                print(f"[Resume] No saved sessions found for @{profile.name}.\n")
                continue
            try:
                session_id, loaded_msgs, meta = load_session(
                    target_id, active_sessions_dir
                )
                messages = loaded_msgs or [
                    {"role": "system", "content": build_system_prompt(skills, profile)}
                ]
                if not custom_client:
                    client, env_model_default, env_fallback_default = create_client(
                        session_id=session_id
                    )
                saved_any = True
                session_approved_write_roots.clear()
                session_approved_read_roots.clear()
                session_approved_commands.clear()
                print(
                    f"[Resumed session {session_id} (@{profile.name})] "
                    f"({len(messages)} messages, updated {meta.get('updated_at', '?')})\n"
                )
            except (FileNotFoundError, ValueError) as exc:
                print(f"[Resume error] {exc}\n")
            continue

        try:
            final_prompt, notice = expand_user_command(
                user_input, skills_by_name, templates
            )
            if notice:
                print(notice, file=sys.stderr, flush=True)
        except KeyError as exc:
            print(f"[Error] {exc}\n", file=sys.stderr)
            continue

        messages.append({"role": "user", "content": final_prompt})
        try:
            reply, messages, streamed = run_agent_turn(
                messages,
                client=client,
                model=active_model,
                fallback_model=active_fallback,
                allowed_tools=profile.allowed_tools,
                default_bash_timeout=profile.default_bash_timeout,
                blocked_command_patterns=profile.blocked_command_patterns,
                workspace_root=Path.cwd(),
                allowed_paths=profile.allowed_paths,
                extra_read_roots=_skill_read_roots(skills),
                session_approved_write_roots=session_approved_write_roots,
                session_approved_read_roots=session_approved_read_roots,
                session_approved_commands=session_approved_commands,
                turbo_mode=active_turbo,
                max_steps=effective_max_steps,
                max_chars=get_default_max_chars(profile.max_context_chars),
                verbose=True,
                stream=stream,
                stream_prefix="\nAgent> ",
                steering_checker=_poll_steering_input,
                ask_user_callback=_ask_user_cli if sys.stdin.isatty() else None,
                extensions=active_extensions,
                profile_name=profile.name,
                agents_dir=agents_dir,
                sessions_dir=sessions_dir,
            )
            if not streamed:
                print_agent_reply(reply)
            else:
                print()
            save_session(
                session_id,
                messages,
                model=active_model,
                sessions_dir=active_sessions_dir,
            )
            saved_any = True
        except KeyboardInterrupt:
            print("\n[Interrupted current turn]\n", file=sys.stderr)
        except Exception as exc:
            print(f"\n[Error] {exc}\n", file=sys.stderr)

    if saved_any:
        print(f"Session saved (@{profile.name}): {session_id}")
        agent_flag = f"--agent {profile.name} " if profile.name != "default" else ""
        print(
            f"Resume next time with: python mini_agent.py {agent_flag}--resume {session_id}"
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Mini-Agent: Minimalist local coding & automation agent."
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        help="Prompt to execute once (omit to enter interactive mode).",
    )
    parser.add_argument(
        "--agent",
        default=None,
        metavar="NAME",
        help="Select an Agent Profile from agents/<NAME>.json (sticky in interactive mode).",
    )
    parser.add_argument(
        "--agents",
        action="store_true",
        help="List all available Agent Profiles and exit.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help=f"Maximum tool-calling steps per turn (default: profile or {DEFAULT_MAX_STEPS}).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print live thinking/tool progress to stderr in single-run mode.",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable streaming output.",
    )
    parser.add_argument(
        "--resume",
        nargs="?",
        const="__LATEST__",
        default=None,
        metavar="SESSION_ID",
        help="Resume the latest interactive session, or specify a session ID/prefix.",
    )
    parser.add_argument(
        "--new",
        action="store_true",
        help="Start a fresh empty session instead of auto-resuming the latest session.",
    )
    parser.add_argument(
        "--sessions",
        action="store_true",
        help="List saved interactive sessions for the active agent and exit.",
    )
    parser.add_argument(
        "--turbo",
        action="store_true",
        help="Enable Turbo mode for this run (auto-approve yellow-zone prompts while keeping red-zone hard denies).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.agents:
        active = resolve_profile(persist_if_requested=False).name
        print_agents_table(discover_profiles(), active)
        return 0

    if args.sessions:
        profile = resolve_profile(args.agent, persist_if_requested=False)
        print_sessions_table(
            list_sessions(sessions_dir=profile.sessions_dir(), limit=15)
        )
        return 0

    if args.prompt:
        prompt_text = " ".join(args.prompt).strip()
        stream_enabled = not args.no_stream
        output = run_once(
            prompt_text,
            agent_name=args.agent,
            max_steps=args.max_steps,
            verbose=args.verbose,
            stream=stream_enabled,
            turbo_mode=args.turbo,
            extensions=load_extensions(app_dir=get_app_dir()),
        )
        if not stream_enabled:
            print(output)
        return 0

    effective_resume = None if args.new else (args.resume or "__LATEST__")

    run_interactive(
        agent_name=args.agent,
        max_steps=args.max_steps,
        stream=not args.no_stream,
        resume=effective_resume,
        turbo_mode=args.turbo,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
