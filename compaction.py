"""Two-stage context compaction for mini-agent.

Stage 1: Keep the most recent `keep_recent` messages intact and replace older
         `tool` message outputs with a short placeholder.
Stage 2: If total character count still exceeds `max_chars` (default 160,000),
         call the LLM to condense older messages into `<previous_summary>`.
"""

from __future__ import annotations

import json
import os
from typing import Any

DEFAULT_KEEP_RECENT = 10
DEFAULT_MAX_CHARS = 160_000
MIN_MAX_CHARS = 4_000
IMAGE_ESTIMATED_CHARS = 4_000
MAX_CONTEXT_CHARS_ENV_VAR = "LLM_MAX_CONTEXT_CHARS"
TOOL_PLACEHOLDER_PREFIX = "[tool output compacted:"
IMAGE_PLACEHOLDER_PREFIX = "[image output compacted:"

# Stage-2 summary call caps: the summarizer input is hard-capped and the output
# is token-capped so a huge history can never trigger an unbounded-cost call.
MAX_SUMMARY_INPUT_CHARS = 24_000
SUMMARY_MAX_OUTPUT_TOKENS = 1_500
SUMMARY_FAILURE_COOLDOWN_STEPS = 5
_SUMMARY_FAILURE_AT_STEP: dict[tuple[str, str], int] = {}
_SUMMARY_FAILURE_MAX_ENTRIES = 32


def _summary_cooldown_key(client: Any, model: str) -> tuple[str, str]:
    """Stable cooldown identity (never `id(client)`, which CPython can reuse)."""
    base_url = ""
    for attr in ("base_url", "api_base"):
        value = getattr(client, attr, None)
        if value:
            base_url = str(value)
            break
    if not base_url:
        raw = os.getenv("LLM_BASE_URL", "").strip()
        base_url = raw
    return (base_url, str(model or ""))


def _prune_summary_failures(current_step: int) -> None:
    """Bound cooldown state: drop expired entries, then oldest if still too large.

    An entry is in cooldown only while `0 <= current_step - failed_at <
    SUMMARY_FAILURE_COOLDOWN_STEPS`. Anything else is expired — including a
    negative diff (`current_step < failed_at`, i.e. a new run whose steps
    restarted below the step recorded by a previous run).
    """
    expired = [
        key
        for key, failed_at in _SUMMARY_FAILURE_AT_STEP.items()
        if not 0 <= current_step - failed_at < SUMMARY_FAILURE_COOLDOWN_STEPS
    ]
    for key in expired:
        _SUMMARY_FAILURE_AT_STEP.pop(key, None)
    while len(_SUMMARY_FAILURE_AT_STEP) > _SUMMARY_FAILURE_MAX_ENTRIES:
        oldest_key = min(_SUMMARY_FAILURE_AT_STEP, key=lambda k: _SUMMARY_FAILURE_AT_STEP[k])
        _SUMMARY_FAILURE_AT_STEP.pop(oldest_key, None)


def _truncate_summary_input(text: str, limit: int = MAX_SUMMARY_INPUT_CHARS) -> str:
    """Cap summarizer input chars, preserving head+tail with an omission marker."""
    if len(text) <= limit:
        return text
    head = text[: limit // 2]
    tail = text[-(limit - limit // 2) :]
    omitted = len(text) - len(head) - len(tail)
    return f"{head}\n[... {omitted} chars omitted for summary budget ...]\n{tail}"


def get_default_max_chars(profile_override: int | None = None) -> int:
    """Resolve effective max context chars: profile override > LLM_MAX_CONTEXT_CHARS > DEFAULT_MAX_CHARS."""
    if profile_override is not None:
        return max(MIN_MAX_CHARS, int(profile_override))
    raw = os.getenv(MAX_CONTEXT_CHARS_ENV_VAR, "").strip()
    if raw:
        try:
            return max(MIN_MAX_CHARS, int(raw))
        except ValueError:
            pass
    return DEFAULT_MAX_CHARS

SUMMARY_SYSTEM_PROMPT = (
    "You are a concise technical summarizer for a coding/automation agent. "
    "Summarize the earlier conversation history into key facts, decisions, "
    "files modified, commands run, errors encountered, and pending tasks. "
    "Be accurate, structured, and compact."
)


def estimate_chars(messages: list[dict[str, Any]]) -> int:
    """Estimate total character count across all messages.

    Multimodal `image_url` blocks are counted as a fixed token-equivalent budget
    (`IMAGE_ESTIMATED_CHARS`) rather than raw base64 string length.
    """
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    total += IMAGE_ESTIMATED_CHARS
                elif isinstance(part, dict) and part.get("type") == "text":
                    total += len(str(part.get("text") or ""))
                else:
                    total += len(json.dumps(part, ensure_ascii=False))
        elif content is not None:
            total += len(json.dumps(content, ensure_ascii=False))

        tool_calls = msg.get("tool_calls")
        if tool_calls:
            total += len(json.dumps(tool_calls, ensure_ascii=False))
    return total


def _split_system_and_body(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate leading system messages from the conversation body."""
    idx = 0
    while idx < len(messages) and messages[idx].get("role") == "system":
        idx += 1
    return messages[:idx], messages[idx:]


def _find_safe_split_index(body: list[dict[str, Any]], keep_recent: int) -> int:
    """Find split index so the recent slice keeps at least `keep_recent` messages
    without starting on an orphaned `tool` message.
    """
    if len(body) <= keep_recent:
        return 0

    split_idx = len(body) - keep_recent
    # Avoid leaving orphaned `tool` messages at the start of the recent slice;
    # walk back to include the preceding assistant message that issued tool_calls.
    while split_idx > 0 and body[split_idx].get("role") == "tool":
        split_idx -= 1
    return split_idx


def compact_stage1_prune_tools(
    messages: list[dict[str, Any]],
    keep_recent: int = DEFAULT_KEEP_RECENT,
) -> list[dict[str, Any]]:
    """Stage 1: Replace older `tool` outputs with short placeholders."""
    system_msgs, body = _split_system_and_body(messages)
    split_idx = _find_safe_split_index(body, keep_recent)
    if split_idx == 0:
        return list(messages)

    older = body[:split_idx]
    recent = body[split_idx:]

    pruned_older: list[dict[str, Any]] = []
    for msg in older:
        if msg.get("role") == "tool":
            content = msg.get("content") or ""
            if isinstance(content, str) and content.startswith(TOOL_PLACEHOLDER_PREFIX):
                pruned_older.append(dict(msg))
            else:
                char_len = len(content) if isinstance(content, str) else len(str(content))
                new_msg = dict(msg)
                new_msg["content"] = (
                    f"{TOOL_PLACEHOLDER_PREFIX} {char_len} chars omitted]"
                )
                pruned_older.append(new_msg)
        elif msg.get("role") == "user" and isinstance(msg.get("content"), list):
            has_image = any(
                isinstance(part, dict) and part.get("type") == "image_url"
                for part in msg["content"]
            )
            if has_image:
                text_parts = [
                    part.get("text", "")
                    for part in msg["content"]
                    if isinstance(part, dict) and part.get("type") == "text"
                ]
                label = " ".join(t for t in text_parts if t).strip()
                new_msg = dict(msg)
                new_msg["content"] = (
                    f"{IMAGE_PLACEHOLDER_PREFIX} {label or 'attached image'} omitted]"
                )
                pruned_older.append(new_msg)
            else:
                pruned_older.append(dict(msg))
        else:
            pruned_older.append(dict(msg))

    return system_msgs + pruned_older + [dict(m) for m in recent]


def _format_messages_for_summary(messages: list[dict[str, Any]]) -> str:
    """Serialize older messages into a readable transcript for summarization."""
    lines: list[str] = []
    for msg in messages:
        role = msg.get("role", "unknown")
        content = msg.get("content") or ""
        if isinstance(content, list):
            parts_desc: list[str] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    parts_desc.append("[image omitted]")
                elif isinstance(part, dict) and part.get("type") == "text":
                    parts_desc.append(str(part.get("text", "")))
                else:
                    parts_desc.append(json.dumps(part, ensure_ascii=False))
            content = " ".join(p for p in parts_desc if p)
        elif not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)

        if msg.get("tool_calls"):
            calls_desc = ", ".join(
                f"{tc.get('function', {}).get('name', '?')}({tc.get('function', {}).get('arguments', '')})"
                for tc in msg["tool_calls"]
            )
            lines.append(f"[{role}] {content}\n  tool_calls: {calls_desc}".strip())
        else:
            lines.append(f"[{role}] {content}")
    return "\n".join(lines)


def compact_stage2_summarize(
    messages: list[dict[str, Any]],
    client: Any,
    model: str,
    fallback_model: str | None = None,
    keep_recent: int = DEFAULT_KEEP_RECENT,
    max_chars: int = DEFAULT_MAX_CHARS,
    *,
    current_step: int | None = None,
) -> list[dict[str, Any]]:
    """Stage 2: If total chars exceed `max_chars`, summarize older messages via LLM.

    Cost guards: input is capped at MAX_SUMMARY_INPUT_CHARS, output at
    SUMMARY_MAX_OUTPUT_TOKENS, and a failed attempt (both models) suppresses
    retries for SUMMARY_FAILURE_COOLDOWN_STEPS steps of the same run. Callers
    that cannot supply a monotonic step pass None: no cooldown is read or
    recorded for them (the legacy default step=0 permanently suppressed
    summarization after one failure).
    """
    if estimate_chars(messages) <= max_chars:
        return messages

    cooldown_key = _summary_cooldown_key(client, model)
    if current_step is not None:
        _prune_summary_failures(current_step)
        failed_at = _SUMMARY_FAILURE_AT_STEP.get(cooldown_key)
        if failed_at is not None and 0 <= current_step - failed_at < SUMMARY_FAILURE_COOLDOWN_STEPS:
            return messages

    def _record_failure() -> None:
        if current_step is not None:
            _SUMMARY_FAILURE_AT_STEP[cooldown_key] = current_step
            _prune_summary_failures(current_step)

    system_msgs, body = _split_system_and_body(messages)
    split_idx = _find_safe_split_index(body, keep_recent)
    if split_idx == 0:
        return messages

    older = body[:split_idx]
    recent = body[split_idx:]

    transcript = _truncate_summary_input(_format_messages_for_summary(older))
    summary_messages = [
        {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Summarize the following earlier conversation history concisely:\n\n"
                f"{transcript}"
            ),
        },
    ]

    def _create(_model: str) -> Any:
        try:
            return client.chat.completions.create(
                model=_model,
                messages=summary_messages,
                max_tokens=SUMMARY_MAX_OUTPUT_TOKENS,
            )
        except TypeError:
            # Clients/mocks that reject max_tokens: retry without it.
            return client.chat.completions.create(model=_model, messages=summary_messages)

    response = None
    try:
        response = _create(model)
    except Exception:
        if fallback_model and fallback_model != model:
            try:
                response = _create(fallback_model)
            except Exception:
                _record_failure()
                return messages
        else:
            _record_failure()
            return messages

    summary_text = (response.choices[0].message.content or "").strip()
    if not summary_text:
        _record_failure()
        return messages
    _SUMMARY_FAILURE_AT_STEP.pop(cooldown_key, None)

    summary_msg = {
        "role": "user",
        "content": f"<previous_summary>\n{summary_text}\n</previous_summary>",
    }
    return system_msgs + [summary_msg] + [dict(m) for m in recent]


def compact_messages(
    messages: list[dict[str, Any]],
    client: Any | None = None,
    model: str | None = None,
    fallback_model: str | None = None,
    keep_recent: int = DEFAULT_KEEP_RECENT,
    max_chars: int = DEFAULT_MAX_CHARS,
    *,
    current_step: int | None = None,
) -> list[dict[str, Any]]:
    """Run two-stage context compaction on conversation messages.

    Stage 1 only triggers once context exceeds 65% of `max_chars` so recent
    SKILL.md reads and tool outputs within a normal turn are never wiped early.
    """
    stage1_trigger = int(max_chars * 0.65)
    if estimate_chars(messages) <= stage1_trigger:
        return messages

    compacted = compact_stage1_prune_tools(messages, keep_recent=keep_recent)
    if (
        client is not None
        and model
        and estimate_chars(compacted) > max_chars
    ):
        compacted = compact_stage2_summarize(
            compacted,
            client=client,
            model=model,
            fallback_model=fallback_model,
            keep_recent=keep_recent,
            max_chars=max_chars,
            current_step=current_step,
        )
    return compacted
