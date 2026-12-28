"""Visible local browser extension for mini-agent (`extensions/browser.py`).

Uses Playwright driving the system's existing Microsoft Edge (`channel="msedge"`)
or Google Chrome (`channel="chrome"`) — no separate 300MB Chromium download needed.

Design highlights:
- Dedicated single worker thread (`_BrowserActor`) so Playwright's sync API is
  100% thread-safe across multiple Web UI turns.
- Visible browser window (`headless=False`) so the user can manually sign in or
  complete human verification / CAPTCHAs whenever a site asks.
- Tools registered:
  - `browser_open(url, max_chars=8000)`
  - `browser_click(target)`
  - `browser_type(target, text, submit=False)`
  - `browser_screenshot(filename="")`
  - `browser_close()`
"""

from __future__ import annotations

import atexit
import queue
import re
import threading
import urllib.parse
from pathlib import Path
from typing import Any, Callable

from extensions import ExtensionContext, ExtensionRegistry

DEFAULT_MAX_CHARS = 8000
MAX_CHARS_LIMIT = 20000
PAGE_TIMEOUT_MS = 25000

BLOCKED_HOSTS = frozenset(
    {
        "169.254.169.254",
        "metadata.google.internal",
        "metadata.goog",
    }
)


def validate_browser_url(url: str) -> str | None:
    """Allow only http:// and https:// URLs and block cloud metadata endpoints."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() not in ("http", "https"):
        return f"Error: Only http:// and https:// URLs are allowed (got '{parsed.scheme or 'none'}')."
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return "Error: URL must include a valid hostname."
    if host in BLOCKED_HOSTS:
        return f"Error: Access to metadata host '{host}' is blocked."
    return None


def _snapshot_page(page: Any, *, max_chars: int = DEFAULT_MAX_CHARS) -> str:
    """Extract clean page title, URL, readable body text, and top visible links."""
    title = ""
    try:
        title = (page.title() or "").strip()
    except Exception:
        pass
    cur_url = getattr(page, "url", "") or ""

    body_text = ""
    try:
        raw_text = page.evaluate(
            "() => (document.body && document.body.innerText) ? document.body.innerText : ''"
        )
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in str(raw_text).splitlines()]
        body_text = "\n".join(ln for ln in lines if ln)
    except Exception:
        body_text = ""

    links: list[str] = []
    try:
        raw_links = page.evaluate(
            """() => {
                const seen = new Set();
                const out = [];
                for (const a of document.querySelectorAll('a[href]')) {
                    const href = a.href || '';
                    const text = (a.innerText || a.getAttribute('aria-label') || '').replace(/\\s+/g, ' ').trim();
                    if (!href.startsWith('http') || !text || text.length < 2) continue;
                    if (seen.has(href)) continue;
                    seen.add(href);
                    out.push({text: text.slice(0, 80), href});
                    if (out.length >= 25) break;
                }
                return out;
            }"""
        )
        if isinstance(raw_links, list):
            for item in raw_links:
                if isinstance(item, dict) and item.get("text") and item.get("href"):
                    links.append(f"- [{item['text']}]({item['href']})")
    except Exception:
        pass

    parts = [f"Title: {title or '(untitled)'}", f"URL: {cur_url}"]
    if body_text:
        text_budget = max(500, min(max_chars, MAX_CHARS_LIMIT))
        if len(body_text) > text_budget:
            body_text = body_text[:text_budget] + f"\n...[Truncated at {text_budget} chars]"
        parts.append("\n[Page Text]\n" + body_text)
    if links:
        parts.append("\n[Links]\n" + "\n".join(links))
    return "\n".join(parts)


class _BrowserActor:
    """Single-threaded Playwright owner so sync API calls never cross threads."""

    def __init__(self) -> None:
        self._q: queue.Queue[tuple[Callable[[], Any] | None, queue.Queue[tuple[bool, Any]]]] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._pw: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._page: Any = None

    def _ensure_thread(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(target=self._loop, name="mini-agent-browser", daemon=True)
            self._thread.start()

    def _loop(self) -> None:
        while True:
            fn, reply_q = self._q.get()
            if fn is None:
                self._close_internal()
                reply_q.put((True, "closed"))
                break
            try:
                res = fn()
                reply_q.put((True, res))
            except Exception as exc:
                reply_q.put((False, exc))

    def run(self, fn: Callable[[], Any], timeout: float = 60.0) -> Any:
        self._ensure_thread()
        reply_q: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=1)
        self._q.put((fn, reply_q))
        ok, val = reply_q.get(timeout=timeout)
        if not ok:
            raise val
        return val

    def _ensure_page(self) -> Any:
        if self._page is not None:
            try:
                if not self._page.is_closed():
                    return self._page
            except Exception:
                pass
        from playwright.sync_api import sync_playwright

        if self._pw is None:
            self._pw = sync_playwright().start()
        if self._browser is None or not self._browser.is_connected():
            last_err: Exception | None = None
            for channel in ("msedge", "chrome", None):
                try:
                    kwargs: dict[str, Any] = {"headless": False}
                    if channel is not None:
                        kwargs["channel"] = channel
                    self._browser = self._pw.chromium.launch(**kwargs)
                    break
                except Exception as exc:
                    last_err = exc
            if self._browser is None:
                raise RuntimeError(
                    f"Failed to launch Edge/Chrome via Playwright: {last_err}"
                )
        if self._context is None:
            self._context = self._browser.new_context(
                viewport={"width": 1280, "height": 840},
                locale="zh-TW",
            )
        self._page = self._context.new_page()
        self._page.set_default_timeout(PAGE_TIMEOUT_MS)
        return self._page

    def _close_internal(self) -> None:
        for obj in (self._page, self._context, self._browser):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
        if self._pw is not None:
            try:
                self._pw.stop()
            except Exception:
                pass
        self._page = None
        self._context = None
        self._browser = None
        self._pw = None

    def close(self) -> str:
        if self._thread is None or not self._thread.is_alive():
            return "Browser is already closed."
        return str(self.run(lambda: (self._close_internal(), "Browser closed.")[1]))


_ACTOR = _BrowserActor()
atexit.register(lambda: _ACTOR.close() if _ACTOR._thread is not None else None)


def _handle_open(args: dict[str, Any], _ctx: ExtensionContext) -> str:
    url = str(args.get("url") or "").strip()
    if not url:
        return "Error: 'url' is required."
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    err = validate_browser_url(url)
    if err:
        return err

    raw_max = args.get("max_chars")
    try:
        max_chars = int(raw_max) if raw_max is not None and not isinstance(raw_max, bool) else DEFAULT_MAX_CHARS
    except (TypeError, ValueError, OverflowError):
        max_chars = DEFAULT_MAX_CHARS

    def _do() -> str:
        page = _ACTOR._ensure_page()
        page.goto(url, wait_until="domcontentloaded", timeout=PAGE_TIMEOUT_MS)
        try:
            page.wait_for_load_state("networkidle", timeout=5000)
        except Exception:
            pass
        return _snapshot_page(page, max_chars=max_chars)

    return str(_ACTOR.run(_do))


def _handle_click(args: dict[str, Any], _ctx: ExtensionContext) -> str:
    target = str(args.get("target") or "").strip()
    if not target:
        return "Error: 'target' (visible text or CSS selector) is required."

    def _do() -> str:
        page = _ACTOR._ensure_page()
        clicked = False
        # Try visible text match first if it doesn't look like a CSS selector
        if not any(ch in target for ch in ("#", ".", "[", ">", "=")):
            try:
                loc = page.get_by_text(target, exact=False).first
                if loc.is_visible(timeout=2000):
                    loc.click(timeout=8000)
                    clicked = True
            except Exception:
                clicked = False
        if not clicked:
            page.locator(target).first.click(timeout=8000)
        try:
            page.wait_for_load_state("domcontentloaded", timeout=5000)
        except Exception:
            pass
        return _snapshot_page(page, max_chars=6000)

    return str(_ACTOR.run(_do))


def _handle_type(args: dict[str, Any], _ctx: ExtensionContext) -> str:
    target = str(args.get("target") or "").strip()
    text = str(args.get("text") or "")
    submit = bool(args.get("submit", False))
    if not target:
        return "Error: 'target' (placeholder, label, or CSS selector) is required."

    def _do() -> str:
        page = _ACTOR._ensure_page()
        filled = False
        if not any(ch in target for ch in ("#", ".", "[", ">", "=")):
            for finder in (
                lambda: page.get_by_placeholder(target, exact=False).first,
                lambda: page.get_by_label(target, exact=False).first,
            ):
                try:
                    loc = finder()
                    if loc.is_visible(timeout=2000):
                        loc.fill(text, timeout=8000)
                        if submit:
                            loc.press("Enter")
                        filled = True
                        break
                except Exception:
                    continue
        if not filled:
            loc = page.locator(target).first
            loc.fill(text, timeout=8000)
            if submit:
                loc.press("Enter")
        if submit:
            try:
                page.wait_for_load_state("domcontentloaded", timeout=8000)
                page.wait_for_timeout(1500)
            except Exception:
                pass
        return _snapshot_page(page, max_chars=6000)

    return str(_ACTOR.run(_do))


def _handle_screenshot(args: dict[str, Any], ctx: ExtensionContext) -> str:
    raw_name = str(args.get("filename") or "").strip() or "browser_shot.png"
    safe_name = Path(raw_name).name
    if not safe_name.lower().endswith(".png"):
        safe_name += ".png"
    out_dir = ctx.workspace_root / "sessions"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / safe_name

    def _do() -> str:
        page = _ACTOR._ensure_page()
        page.screenshot(path=str(out_path), full_page=False)
        return (
            f"Saved browser screenshot to: {out_path}\n"
            f"URL: {page.url}\n"
            "You can call read() on this PNG path to visually inspect the page."
        )

    return str(_ACTOR.run(_do))


def _handle_close(_args: dict[str, Any], _ctx: ExtensionContext) -> str:
    return _ACTOR.close()


def setup(api: ExtensionRegistry) -> None:
    """Register browser automation tools if `playwright` is installed."""
    import importlib.util

    if importlib.util.find_spec("playwright") is None:
        return

    api.register_tool(
        name="browser_open",
        description=(
            "Open a real visible Edge/Chrome browser window to an http(s) URL (handles "
            "JavaScript-rendered sites like e-commerce, dashboards, and web apps) and "
            "return page title, readable text, and clickable links."
        ),
        parameters={
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Target URL to open."},
                "max_chars": {
                    "type": "integer",
                    "description": "Max text characters to return (default 8000).",
                },
            },
            "required": ["url"],
        },
        handler=_handle_open,
    )
    api.register_tool(
        name="browser_click",
        description="Click a button or link in the open browser window by visible text or CSS selector.",
        parameters={
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Visible button/link text or CSS selector.",
                }
            },
            "required": ["target"],
        },
        handler=_handle_click,
    )
    api.register_tool(
        name="browser_type",
        description="Type text into an input/search box in the open browser window, optionally pressing Enter.",
        parameters={
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Input placeholder, label text, or CSS selector (e.g. 'input[type=search]').",
                },
                "text": {"type": "string", "description": "Text to type."},
                "submit": {
                    "type": "boolean",
                    "description": "Set true to press Enter after typing (default false).",
                },
            },
            "required": ["target", "text"],
        },
        handler=_handle_type,
    )
    api.register_tool(
        name="browser_screenshot",
        description=(
            "Take a PNG screenshot of the open browser window so you can visually inspect "
            "the UI with read()."
        ),
        parameters={
            "type": "object",
            "properties": {
                "filename": {
                    "type": "string",
                    "description": "Optional PNG filename (default 'browser_shot.png').",
                }
            },
        },
        handler=_handle_screenshot,
    )
    api.register_tool(
        name="browser_close",
        description="Close the open browser window when done.",
        parameters={"type": "object", "properties": {}},
        handler=_handle_close,
    )
    api.add_system_prompt(
        "Browser rule: For dynamic JavaScript websites, shopping sites, or visual UI checks "
        "where plain fetch_url fails, use `browser_open` / `browser_type` / `browser_click` / "
        "`browser_screenshot`. If a site asks for login or human CAPTCHA verification, pause "
        "and ask the user to complete it in the visible browser window instead of bypassing it.",
        required_tool="browser_open",
    )
