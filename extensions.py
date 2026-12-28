"""Lightweight Pi-style extension system for mini-agent (`extensions/*.py`).

Drop any `.py` file with a `setup(api)` function into `extensions/` to extend
mini-agent with custom tools or lifecycle hooks without modifying core files.

Example extension (`extensions/my_tool.py`):

    def setup(api):
        api.register_tool(
            name="hello",
            description="Say hello to someone.",
            parameters={
                "type": "object",
                "properties": {"who": {"type": "string"}},
                "required": ["who"],
            },
            handler=lambda args, ctx: f"Hello, {args['who']}!",
        )
"""

from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

DEFAULT_EXTENSIONS_DIR = Path("extensions")
RESERVED_CORE_TOOLS = frozenset(
    {"read", "write", "edit", "bash", "glob", "grep", "ask_user"}
)


@dataclass(frozen=True)
class ExtensionContext:
    """Runtime context passed to extension tool handlers and hooks."""

    workspace_root: Path
    profile_name: str = "default"
    allowed_tools: list[str] | None = None
    allowed_paths: list[str] | None = None
    blocked_command_patterns: list[str] | None = None
    agents_dir: Path = Path("agents")
    sessions_dir: Path = Path("sessions")
    client: Any = None
    model: str = ""
    fallback_model: str | None = None
    turbo_mode: bool = False
    event_callback: Callable[[str, str], None] | None = None
    steering_checker: Callable[[], str | None] | None = None
    call_depth: int = 0
    call_stack: tuple[str, ...] = ()
    run_once: Callable[..., str] | None = None
    registry: ExtensionRegistry | None = None


@dataclass(frozen=True)
class ExtensionTool:
    """Tool registered by an extension."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any], ExtensionContext], str]
    source: Path | None = None

    def to_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class ExtensionRegistry:
    """Holds tools and lifecycle hooks registered by loaded extensions."""

    tools: dict[str, ExtensionTool] = field(default_factory=dict)
    hooks: dict[str, list[Callable[..., Any]]] = field(default_factory=dict)
    system_prompts: list[tuple[str, str | None]] = field(default_factory=list)
    loaded_files: list[Path] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    _current_source: Path | None = field(default=None, repr=False)

    def register_tool(
        self,
        *,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: Callable[[dict[str, Any], ExtensionContext], str],
    ) -> None:
        clean_name = name.strip().lower()
        if not clean_name:
            raise ValueError("Extension tool name cannot be empty.")
        if clean_name in RESERVED_CORE_TOOLS:
            raise ValueError(
                f"Extension cannot override built-in core tool '{clean_name}'."
            )
        if clean_name in self.tools:
            raise ValueError(
                f"Extension tool '{clean_name}' is already registered and cannot be overridden."
            )
        self.tools[clean_name] = ExtensionTool(
            name=clean_name,
            description=description.strip(),
            parameters=parameters,
            handler=handler,
            source=self._current_source,
        )

    def on(self, event_name: str, callback: Callable[..., Any]) -> None:
        key = event_name.strip().lower()
        if not key:
            raise ValueError("Hook event name cannot be empty.")
        self.hooks.setdefault(key, []).append(callback)

    def add_system_prompt(
        self, text: str, *, required_tool: str | None = None
    ) -> None:
        """Append a short instruction snippet to the system prompt when active."""
        cleaned = text.strip()
        if not cleaned:
            return
        req = required_tool.strip().lower() if required_tool else None
        self.system_prompts.append((cleaned, req))

    def get_system_prompts(
        self, allowed_tools: list[str] | None = None
    ) -> list[str]:
        allowed_set = (
            {t.strip().lower() for t in allowed_tools}
            if allowed_tools is not None
            else None
        )
        out: list[str] = []
        for text, req in self.system_prompts:
            if req is not None and allowed_set is not None and req not in allowed_set:
                continue
            out.append(text)
        return out

    def get_tool_schemas(
        self, allowed_tools: list[str] | None = None
    ) -> list[dict[str, Any]]:
        if allowed_tools is None:
            return [tool.to_schema() for tool in self.tools.values()]
        allowed_set = {t.strip().lower() for t in allowed_tools}
        return [
            tool.to_schema()
            for name, tool in self.tools.items()
            if name in allowed_set
        ]

    def build_bound_handlers(
        self, ctx: ExtensionContext
    ) -> dict[str, Callable[..., str]]:
        """Bind ExtensionContext to each tool handler for `execute_tool()`."""
        bound: dict[str, Callable[..., str]] = {}
        for name, ext_tool in self.tools.items():
            def _make_wrapper(
                tool_name: str,
                fn: Callable[[dict[str, Any], ExtensionContext], str],
            ) -> Callable[..., str]:
                def _wrapped(**kwargs: Any) -> str:
                    try:
                        return str(fn(kwargs, ctx))
                    except Exception as exc:
                        return f"Error in extension tool '{tool_name}': {exc}"

                return _wrapped

            bound[name] = _make_wrapper(name, ext_tool.handler)
        return bound

    def emit(self, event_name: str, *args: Any, **kwargs: Any) -> list[str]:
        """Invoke all hooks for `event_name` and return any non-empty string feedback."""
        key = event_name.strip().lower()
        notes: list[str] = []
        for cb in self.hooks.get(key, []):
            try:
                res = cb(*args, **kwargs)
                if isinstance(res, str) and res.strip():
                    notes.append(res.strip())
            except PermissionError:
                raise
            except Exception as exc:
                self.errors.append(f"hook:{key}: {exc}")
        return notes


def default_extension_dirs(app_dir: Path | None = None) -> list[Path]:
    """Return trusted extension directories.

    By default only loads `extensions/` from the trusted application directory so
    opening an untrusted third-party repository cannot auto-execute `cwd/extensions/*.py`.
    Set `MINI_AGENT_TRUST_WORKSPACE_EXTENSIONS=1` to explicitly opt into workspace extensions.
    """
    candidates: list[Path] = []
    if app_dir is not None:
        candidates.append((app_dir / DEFAULT_EXTENSIONS_DIR).resolve())
    else:
        candidates.append((Path(__file__).resolve().parent / DEFAULT_EXTENSIONS_DIR).resolve())

    if os.getenv("MINI_AGENT_TRUST_WORKSPACE_EXTENSIONS", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }:
        candidates.append((Path.cwd() / DEFAULT_EXTENSIONS_DIR).resolve())

    seen: set[str] = set()
    result: list[Path] = []
    for path in candidates:
        key = str(path).lower()
        if key not in seen:
            seen.add(key)
            result.append(path)
    return result


def load_extensions(
    dirs: list[Path] | None = None,
    *,
    app_dir: Path | None = None,
) -> ExtensionRegistry:
    """Discover and load `*.py` extensions (ignoring `_*.py`) from given directories."""
    registry = ExtensionRegistry()
    search_dirs = dirs if dirs is not None else default_extension_dirs(app_dir=app_dir)

    seen_files: set[str] = set()
    for ext_dir in search_dirs:
        if not ext_dir.exists() or not ext_dir.is_dir():
            continue
        for py_path in sorted(ext_dir.glob("*.py")):
            if py_path.name.startswith("_"):
                continue
            resolved = py_path.resolve()
            fkey = str(resolved).lower()
            if fkey in seen_files:
                continue
            seen_files.add(fkey)
            mod_name = f"mini_agent_ext_{py_path.stem}_{abs(hash(fkey)) & 0xFFFF:x}"
            try:
                spec = importlib.util.spec_from_file_location(mod_name, resolved)
                if spec is None or spec.loader is None:
                    raise RuntimeError(f"Could not create module spec for {resolved}")
                module = importlib.util.module_from_spec(spec)
                sys.modules[mod_name] = module
                try:
                    spec.loader.exec_module(module)
                except Exception:
                    sys.modules.pop(mod_name, None)
                    raise
                setup_fn = getattr(module, "setup", None)
                if callable(setup_fn):
                    prev_tools = dict(registry.tools)
                    prev_hooks = {k: list(v) for k, v in registry.hooks.items()}
                    prev_prompts = list(registry.system_prompts)
                    registry._current_source = resolved
                    try:
                        setup_fn(registry)
                    except Exception:
                        registry.tools = prev_tools
                        registry.hooks = prev_hooks
                        registry.system_prompts = prev_prompts
                        raise
                    finally:
                        registry._current_source = None
                    registry.loaded_files.append(resolved)
            except Exception as exc:
                registry.errors.append(f"{py_path.name}: {exc}")

    return registry
