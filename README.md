# Mini-Agent Core

A minimalist, token-efficient, security-hardened local AI agent engine in Python — built by **Kairos Vector** (the open-source core powering **Kairos Agent**), inspired by `pi-agent`.

> **繁體中文簡介**：Mini-Agent Core 是一個極簡、不燒 Token、內建安全護欄的 Python 本地 AI Agent 核心引擎。零前端框架依賴，只要精簡的 CLI 核心套件即可運行；支援可插拔擴充（Extensions）、懶載入技能（Skills）、兩階段 Context 壓縮與子任務委派，適合作為開發任何專屬 AI Agent 的乾淨地基。

---

## Design Principles

1. **Minimalist Core, Zero Bloat**: Only 8 small Python modules power the entire agent loop, tool execution, compaction, sessions, profiles, and plugin loader. No LangChain, no heavy frameworks, no hidden background daemons.
2. **Token-Efficient by Default**:
   - **Lazy-loaded Skills (`SKILL.md`)**: Only skill names and 1-line descriptions enter the system prompt; full instructions are read on demand.
   - **Two-Stage Context Compaction**: Stage 1 prunes stale tool outputs for free; Stage 2 summarizes older turns with hard input/output token caps and failure cooldowns.
   - **Loop Guard**: Automatically detects repeated identical tool calls (amnesia loops) and wraps up cleanly instead of burning tokens.
3. **Defense-in-Depth Guardrails** *(application-level safety checks, not an OS container sandbox)*:
   - **Red / Yellow / Green Command Guardrails**: Dangerous commands are blocked; irreversible commands (`git push`, `git clean -f`, recursive delete) require explicit confirmation even in `--turbo` mode.
   - **Single Source of Truth for Secrets**: API keys live exclusively in `.env` (with atomic writes and `chmod 0600` / Windows `icacls` tightening). `providers.json` never stores plaintext keys.
   - **Subprocess Env Stripping & Secret Redaction**: Common API keys, tokens, AWS/DB credentials, and `LLM_PROVIDER_KEY_*` variables are stripped before spawning `bash` or background processes, and tool outputs redact common secret patterns.
4. **Pluggable Everything**: Optional capabilities (`subagent`, `bg_proc`, `web`, `browser`, `code_check`) live in `examples/extensions/*.py`; copy any file into `extensions/` to enable on demand with zero core edits.

---

## Quick Start (30 Seconds)

```bash
git clone https://github.com/kevycheng/mini-agent-core.git
cd mini-agent-core
pip install -e .
```

Copy `.env.example` to `.env` and set any OpenAI-compatible endpoint (OpenAI, OpenRouter, Gemini, Ollama, vLLM, etc.):

```bash
cp .env.example .env
# Edit .env with LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
```

Run interactively or in single-shot mode:

```bash
# Interactive CLI REPL (auto-resumes latest session; use --new for a fresh one)
mini-agent

# Single-shot prompt
mini-agent "Summarize the architecture of this repository"

# Optional: copy an example sandbox profile from examples/agents/ into agents/ to use --agent
# mini-agent --agent reviewer "Review the latest git diff for bugs"

# Enable Turbo mode (auto-approves routine yellow prompts, still confirms git push / recursive delete)
mini-agent --turbo
```

Optional Playwright browser extension:

```bash
pip install -e ".[browser]"
playwright install chromium
```

---

## Repository Layout

```text
mini-agent/
├── mini_agent.py          # Core agent loop, .env provider store, Loop Guard, steering, CLI
├── tools.py               # Built-in tools (read/write/edit/bash/glob/grep) + guardrails
├── compaction.py          # Two-stage context compaction + summary budget caps
├── sessions.py            # Atomic JSONL session persistence + append-only UI transcript
├── extensions.py          # Hook & custom tool plugin registry
├── resources.py           # Lazy-loaded SKILL.md & prompt templates
├── profiles.py            # JSON agent role profiles & path/tool sandboxing
├── ui.py                  # Minimal terminal rendering & spinner
├── examples/              # Optional opt-in templates (zero extra tokens loaded by default)
│   ├── extensions/        # Copy any .py into extensions/ to enable on demand:
│   │   ├── subagent.py    # Isolated sub-agent delegation
│   │   ├── bg_proc.py     # Managed background process lifecycle
│   │   ├── web.py         # Web search & URL fetch
│   │   ├── browser.py     # Optional Playwright browser automation
│   │   └── code_check.py  # Post-edit syntax/lint feedback hook
│   ├── agents/            # Optional sandbox profile templates (coder, reviewer, secretary)
│   └── skills/            # Optional lazy-loaded skill templates (iron-triangle, requires subagent.py)
├── prompts/               # Reusable prompt templates (/daily, /review)
├── docs/
│   └── BUILDING_AN_AGENT.md  # Step-by-step SOP & starter template for building new agents
└── tests/                 # Zero-network unit & security regression tests
```

---

## Building Your Own Agent (SOP)

Want to build a brand-new domain agent (e.g., expense tracker, contract reviewer, travel planner, or custom web/chat app) on top of `mini-agent-core` **without forking the core**?

Read **[docs/BUILDING_AN_AGENT.md](docs/BUILDING_AN_AGENT.md)** for the 5-step starter SOP, a runnable 30-line example (disabling built-in coding tools via `allowed_tools` and plugging in custom tools), and a copy-paste project kickoff prompt.

---

## Writing a Custom Extension (20 Lines)

Drop any `.py` file into `extensions/` implementing `setup(api)`:

```python
from extensions import ExtensionContext, ExtensionRegistry

def setup(api: ExtensionRegistry) -> None:
    def hello_tool(args: dict, ctx: ExtensionContext) -> str:
        name = str(args.get("name") or "world")
        return f"Hello, {name} from {ctx.workspace_root}!"

    api.register_tool(
        name="hello",
        description="Return a friendly greeting.",
        parameters={
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": [],
        },
        handler=hello_tool,
    )
```

---

## Running Tests

```bash
python -m unittest discover -s tests -p "test_mini_agent.py" -v
```

---

## License

MIT — see [LICENSE](LICENSE).
