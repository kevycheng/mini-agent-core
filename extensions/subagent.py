"""Role-less stealth subagent extension for mini-agent (`extensions/subagent.py`).

Registers `run_subagent(task, readonly=True, max_steps=10)` so the primary agent
can quietly offload noisy subtasks (scouting many files, reading long logs,
independent diff/code checks, or web research) into a clean, short-lived child
context without polluting the main conversation or requiring user-facing role cards.

Safety & reliability guardrails:
- Zero dependency on `agents/*.json` (works in pure Base and dedicated `app.json` apps).
- Default `readonly=True`: restricts child to read-only inspection tools only.
- Privilege escalation guard: read-only callers cannot request `readonly=False`.
- Max nesting depth = 1 (subagents cannot spawn nested subagents).
- Step budget clamped to 4..16 + graceful wrap-up if step limit is reached.
- Forwards parent steering/stop checks so UI Stop button cancels subagents immediately.
"""

from __future__ import annotations

from typing import Any

from extensions import ExtensionContext, ExtensionRegistry

MAX_SUBAGENT_DEPTH = 1
MIN_SUBAGENT_STEPS = 4
DEFAULT_SUBAGENT_STEPS = 10
MAX_SUBAGENT_STEPS = 16
MAX_RESULT_CHARS = 8000

WRITE_TOOLS = frozenset({"write", "edit", "bash"})
READONLY_BASE_TOOLS = ["read", "glob", "grep"]
READONLY_EXT_TOOLS = ("web_search", "fetch_url")

SUBAGENT_SYSTEM_PROMPT = (
    "You are an internal focused subagent helping the main assistant keep its context clean.\n"
    "Rules:\n"
    "1. Stay strictly within the requested scope — do NOT wander into unrelated files.\n"
    "2. Batch independent read-only tool calls in parallel in a single step whenever possible.\n"
    "3. Stop reading and answer as soon as you have enough concrete evidence.\n"
    "4. Return a concise, factual summary with exact file paths and line numbers where relevant."
)


def _is_readonly_tools(allowed_tools: list[str] | None) -> bool:
    """Return True if an explicit tool whitelist excludes all mutating tools."""
    if allowed_tools is None:
        return False
    lowered = {t.strip().lower() for t in allowed_tools}
    return lowered.isdisjoint(WRITE_TOOLS)


def _build_child_allowed_tools(
    readonly: bool,
    ctx: ExtensionContext,
) -> tuple[list[str] | None, ExtensionRegistry | None]:
    """Compute child tool whitelist (never broader than caller) and safe read-only extensions."""
    parent_allowed = (
        {t.strip().lower() for t in ctx.allowed_tools if str(t).strip()}
        if ctx.allowed_tools is not None
        else None
    )

    # Optional read-only web tools if loaded in parent registry AND permitted for caller
    child_ext: ExtensionRegistry | None = None
    extra_readonly_names: list[str] = []
    if ctx.registry is not None:
        filtered = ExtensionRegistry()
        for tname in READONLY_EXT_TOOLS:
            if tname in ctx.registry.tools and (
                parent_allowed is None or tname in parent_allowed
            ):
                filtered.tools[tname] = ctx.registry.tools[tname]
                extra_readonly_names.append(tname)
        if filtered.tools:
            child_ext = filtered

    if readonly:
        candidates = list(READONLY_BASE_TOOLS) + extra_readonly_names
        if parent_allowed is not None:
            candidates = [t for t in candidates if t in parent_allowed]
        return candidates, child_ext

    # Non-readonly: inherit normalized caller allowed tools minus run_subagent
    if parent_allowed is None:
        return None, child_ext
    inherited = sorted(t for t in parent_allowed if t != "run_subagent")
    return inherited, child_ext


def _handle_run_subagent(args: dict[str, Any], ctx: ExtensionContext) -> str:
    task = str(args.get("task") or "").strip()
    if not task:
        return "Error: 'task' must be a non-empty string describing what the subagent should do."

    if ctx.call_depth >= MAX_SUBAGENT_DEPTH:
        return (
            f"Error: Subagent nesting limit reached (max depth={MAX_SUBAGENT_DEPTH}). "
            "Complete this task directly without spawning another subagent."
        )

    raw_readonly = args.get("readonly", True)
    readonly = bool(raw_readonly) if isinstance(raw_readonly, bool) else str(raw_readonly).strip().lower() not in {"false", "0", "no"}

    # Prevent read-only callers from escalating privileges via readonly=False
    if not readonly and _is_readonly_tools(ctx.allowed_tools):
        return (
            f"Error: Read-only agent '{ctx.profile_name}' cannot spawn a write-enabled subagent "
            "(use readonly=true)."
        )

    raw_steps = args.get("max_steps")
    if isinstance(raw_steps, bool) or raw_steps is None:
        step_limit = DEFAULT_SUBAGENT_STEPS
    else:
        try:
            step_limit = int(raw_steps)
        except (TypeError, ValueError, OverflowError):
            step_limit = DEFAULT_SUBAGENT_STEPS
    step_limit = max(MIN_SUBAGENT_STEPS, min(step_limit, MAX_SUBAGENT_STEPS))

    if ctx.run_once is None:
        return "Error: Subagent runner is unavailable in this execution context."

    child_allowed_tools, child_ext = _build_child_allowed_tools(readonly, ctx)

    if ctx.event_callback is not None:
        ctx.event_callback("tool_start", "子任務處理中...")

    def _sub_event(kind: str, detail: str) -> None:
        if ctx.event_callback is None:
            return
        if kind in ("thinking", "tool_start"):
            ctx.event_callback("thinking", f"[子任務] {detail}")

    try:
        reply = ctx.run_once(
            task,
            client=ctx.client,
            model=ctx.model or None,
            fallback_model=ctx.fallback_model,
            agent_name="default",
            max_steps=step_limit,
            verbose=False,
            stream=False,
            agents_dir=ctx.agents_dir,
            sessions_dir=ctx.sessions_dir,
            workspace_root=ctx.workspace_root,
            turbo_mode=ctx.turbo_mode,
            extensions=child_ext,
            allowed_tools_override=child_allowed_tools,
            allowed_paths_override=ctx.allowed_paths,
            blocked_command_patterns_override=ctx.blocked_command_patterns,
            system_prompt_override=SUBAGENT_SYSTEM_PROMPT,
            call_depth=ctx.call_depth + 1,
            call_stack=(*ctx.call_stack, ctx.profile_name),
            event_callback=_sub_event,
            steering_checker=ctx.steering_checker,
            wrap_up_on_max_steps=True,
        )
    except Exception as exc:
        return f"Error running subagent: {exc}"

    cleaned = (reply or "").strip()
    if not cleaned:
        return "[subagent] completed with empty response."
    if len(cleaned) > MAX_RESULT_CHARS:
        cleaned = (
            cleaned[:MAX_RESULT_CHARS]
            + f"\n\n[Truncated subagent output at {MAX_RESULT_CHARS} chars]"
        )
    return f"[subagent]\n{cleaned}"


def setup(api: ExtensionRegistry) -> None:
    """Register the role-less `run_subagent` tool into mini-agent."""
    api.register_tool(
        name="run_subagent",
        description=(
            "Quietly offload a focused subtask to a clean, short-lived subagent so noisy "
            "file reads, long logs, web research, or independent code/diff reviews do not "
            "pollute the main conversation context. Use proactively whenever a subtask needs "
            "to inspect multiple files or large outputs; it returns only a concise summary."
        ),
        parameters={
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": (
                        "Self-contained task instructions, exact target file paths if known, "
                        "and what concise summary to return."
                    ),
                },
                "readonly": {
                    "type": "boolean",
                    "description": (
                        "Defaults to true (read-only inspection: read/glob/grep/web). "
                        "Set to false only if the subtask must edit files or run commands."
                    ),
                },
                "max_steps": {
                    "type": "integer",
                    "description": "Optional step budget (4-16, default 10).",
                },
            },
            "required": ["task"],
        },
        handler=_handle_run_subagent,
    )
    api.add_system_prompt(
        "Context-saving rule: When a task requires scanning or reading 4+ files, "
        "auditing an entire repository, inspecting long logs, or doing an independent "
        "code/diff review, proactively call `run_subagent` (with readonly=true) first "
        "instead of reading every file directly into the main conversation.",
        required_tool="run_subagent",
    )
