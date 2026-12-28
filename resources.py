"""Lazy-loaded Skills and Prompt Templates for mini-agent (Pi Agent style).

Skills discovery:
  1. ~/.agents/skills/<name>/SKILL.md  (shared global skills)
  2. ./skills/<name>/SKILL.md or ./skills/<name>.md  (project-local skills)

Prompt templates discovery:
  1. ~/.mini-agent/prompts/<name>.md  (global prompt templates)
  2. ./prompts/<name>.md              (project-local prompt templates)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

EXTRA_SKILLS_ENV_VAR = "EXTRA_SKILLS_DIRS"


@dataclass(frozen=True)
class SkillInfo:
    name: str
    description: str
    path: Path
    scope: str  # "local" or "global"


@dataclass(frozen=True)
class PromptTemplate:
    name: str
    description: str
    body: str
    path: Path
    scope: str  # "local" or "global"

    def render(self, args: str = "") -> str:
        """Expand template with optional user arguments."""
        cleaned = args.strip()
        text = self.body
        if "{{input}}" in text:
            return text.replace("{{input}}", cleaned).strip()
        if "$ARGUMENTS" in text:
            return text.replace("$ARGUMENTS", cleaned).strip()
        if cleaned:
            return f"{text.strip()}\n\n{cleaned}"
        return text.strip()


def _parse_frontmatter(raw: str) -> tuple[dict[str, str], str]:
    """Parse simple key: value YAML frontmatter without external dependencies."""
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, raw

    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}, raw

    meta: dict[str, str] = {}
    for line in lines[1:end_idx]:
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        key = key.strip().lower()
        val = val.strip().strip('"').strip("'")
        if key:
            meta[key] = val

    body = "\n".join(lines[end_idx + 1 :]).lstrip("\r\n")
    return meta, body


def _fallback_description(body: str) -> str:
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        return stripped[:120]
    return "(no description)"


def _parse_extra_skill_dirs() -> list[Path]:
    """Parse EXTRA_SKILLS_DIRS env var (delimited by os.pathsep or ';')."""
    raw = os.getenv(EXTRA_SKILLS_ENV_VAR, "").strip()
    if not raw:
        return []
    # Support ';' on all platforms and os.pathsep (':' on POSIX, ';' on Windows)
    normalized = raw.replace(";", os.pathsep)
    paths: list[Path] = []
    for item in normalized.split(os.pathsep):
        cleaned = item.strip().strip('"').strip("'")
        if cleaned:
            paths.append(Path(cleaned).expanduser())
    return paths


def discover_skills(
    *,
    local_dir: Path | None = None,
    global_dirs: Iterable[Path] | None = None,
    extra_dirs: Iterable[Path] | None = None,
) -> list[SkillInfo]:
    """Discover skills lazily (metadata only; full content is read on demand)."""
    local_root = local_dir if local_dir is not None else Path("skills")
    if global_dirs is None:
        builtin_skills = Path(__file__).resolve().parent / "skills"
        global_roots = [builtin_skills, Path.home() / ".agents" / "skills"]
    else:
        global_roots = list(global_dirs)
    extra_roots = list(extra_dirs) if extra_dirs is not None else _parse_extra_skill_dirs()

    found: dict[str, SkillInfo] = {}

    def _scan_dir(root: Path, scope: str) -> None:
        if not root.exists() or not root.is_dir():
            return
        candidates: list[tuple[str, Path]] = []
        # Support a directory that directly contains SKILL.md (e.g. a skill repo root)
        direct_skill_md = root / "SKILL.md"
        if direct_skill_md.is_file():
            candidates.append((root.name, direct_skill_md))
        else:
            for child in sorted(root.iterdir()):
                if child.is_dir():
                    skill_md = child / "SKILL.md"
                    if skill_md.is_file():
                        candidates.append((child.name, skill_md))
                elif child.is_file() and child.suffix.lower() == ".md":
                    candidates.append((child.stem, child))

        for default_name, md_path in candidates:
            try:
                raw = md_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            meta, body = _parse_frontmatter(raw)
            name = meta.get("name") or default_name
            desc = meta.get("description") or _fallback_description(body)
            found[name] = SkillInfo(
                name=name,
                description=desc,
                path=md_path.resolve(),
                scope=scope,
            )

    for g_root in global_roots:
        _scan_dir(g_root, "global")
    for e_root in extra_roots:
        _scan_dir(e_root, "extra")
    if local_dir is None and (Path.cwd() / "SKILL.md").is_file():
        _scan_dir(Path.cwd(), "local")
    _scan_dir(local_root, "local")

    return sorted(found.values(), key=lambda s: s.name.lower())


def format_skills_for_system_prompt(skills: list[SkillInfo]) -> str:
    """Format a compact lazy-loading skill catalog for the system prompt."""
    if not skills:
        return ""
    lines = [
        "\n\n<available_skills>",
        "When a user request matches one of the skills below, use the `read` tool "
        "on its SKILL.md path first and follow its instructions:",
    ]
    for sk in skills:
        lines.append(f"- {sk.name} ({sk.path}): {sk.description}")
    lines.append("</available_skills>")
    return "\n".join(lines)


def load_skill_body(skill: SkillInfo) -> str:
    """Read full skill instructions for explicit `/skill:<name>` invocation."""
    raw = skill.path.read_text(encoding="utf-8", errors="replace")
    _, body = _parse_frontmatter(raw)
    return body.strip()


def discover_prompt_templates(
    *,
    local_dir: Path | None = None,
    global_dir: Path | None = None,
) -> dict[str, PromptTemplate]:
    """Discover Markdown prompt templates (`/<name>`)."""
    local_root = local_dir if local_dir is not None else Path("prompts")
    global_root = (
        global_dir
        if global_dir is not None
        else Path.home() / ".mini-agent" / "prompts"
    )

    templates: dict[str, PromptTemplate] = {}

    def _scan(root: Path, scope: str) -> None:
        if not root.exists() or not root.is_dir():
            return
        for md_path in sorted(root.glob("*.md")):
            try:
                raw = md_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            meta, body = _parse_frontmatter(raw)
            name = (meta.get("name") or md_path.stem).lower()
            desc = meta.get("description") or _fallback_description(body)
            templates[name] = PromptTemplate(
                name=name,
                description=desc,
                body=body.strip(),
                path=md_path.resolve(),
                scope=scope,
            )

    if global_dir is None:
        builtin_prompts = Path(__file__).resolve().parent / "prompts"
        _scan(builtin_prompts, "global")
    _scan(global_root, "global")
    _scan(local_root, "local")
    return dict(sorted(templates.items()))
