"""Lightweight web search & URL reader extension for mini-agent (`extensions/web.py`).

Uses Python standard library only (zero extra pip dependencies, works out of the
box in Embeddable Python portable ZIPs).

Tools registered:
- `web_search(query, max_results=5)`: Search the web via DuckDuckGo HTML.
- `fetch_url(url, max_chars=8000)`: Fetch and extract readable text from a URL.
"""

from __future__ import annotations

import html
import ipaddress
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from typing import Any

from extensions import ExtensionContext, ExtensionRegistry

DEFAULT_TIMEOUT = 15
MAX_DOWNLOAD_BYTES = 1_500_000  # 1.5 MB cap
DEFAULT_MAX_CHARS = 8000
MAX_CHARS_LIMIT = 20000
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/128.0.0.0 Safari/537.36"
)

BLOCKED_HOSTS = frozenset(
    {
        "169.254.169.254",
        "metadata.google.internal",
        "metadata.goog",
    }
)


class _TextExtractor(HTMLParser):
    """Strip scripts/styles and extract clean readable text from HTML."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "head"})
    _BLOCK_TAGS = frozenset(
        {
            "p",
            "div",
            "br",
            "li",
            "tr",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "section",
            "article",
            "header",
            "footer",
            "pre",
            "blockquote",
        }
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        low = tag.lower()
        if low in self._SKIP_TAGS:
            self._skip_depth += 1
        elif self._skip_depth == 0 and low in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if low in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif self._skip_depth == 0 and low in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw.splitlines()]
        cleaned: list[str] = []
        blank_run = 0
        for ln in lines:
            if not ln:
                blank_run += 1
                if blank_run <= 1:
                    cleaned.append("")
            else:
                blank_run = 0
                cleaned.append(ln)
        return "\n".join(cleaned).strip()


def extract_html_text(raw_html: str) -> str:
    """Convert an HTML document into clean readable plain text."""
    parser = _TextExtractor()
    parser.feed(raw_html)
    parser.close()
    return parser.get_text()


def _is_disallowed_ip(ip_str: str) -> bool:
    """Return True if an IP literal is loopback, private, link-local, reserved, or multicast."""
    try:
        addr = ipaddress.ip_address(ip_str.strip("[]"))
    except ValueError:
        return True
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return bool(
        addr.is_loopback
        or addr.is_private
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def _validate_http_url(url: str) -> str | None:
    """Return an error string if the URL is invalid or points to a local/private/metadata IP."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() not in ("http", "https"):
        return f"Error: Only http:// and https:// URLs are allowed (got '{parsed.scheme or 'none'}')."
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return "Error: URL must include a valid hostname."
    if (
        host in BLOCKED_HOSTS
        or host == "localhost"
        or host.endswith(".localhost")
        or host.endswith(".internal")
        or host.endswith(".local")
    ):
        return f"Error: Access to local/metadata host '{host}' is blocked (SSRF protection)."
    try:
        port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    except ValueError:
        return "Error: URL contains an invalid port."
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        # Fallback: if host itself is a disallowed IP literal (e.g. hex/decimal IPv4) reject clearly
        if _is_disallowed_ip(host):
            return f"Error: Access to private/local address '{host}' is blocked (SSRF protection)."
        return f"Error: Could not resolve host '{host}': {exc}"
    if not infos:
        return f"Error: Could not resolve host '{host}'."
    for _fam, _type, _proto, _canon, sockaddr in infos:
        ip_str = str(sockaddr[0])
        if _is_disallowed_ip(ip_str):
            return (
                f"Error: Access to private/loopback/link-local IP '{ip_str}' "
                f"(host '{host}') is blocked (SSRF protection)."
            )
    return None


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-validate every HTTP redirect target against SSRF rules."""

    max_redirections = 5

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urljoin(req.full_url, newurl)
        err = _validate_http_url(target)
        if err is not None:
            raise urllib.error.URLError(err)
        return super().redirect_request(req, fp, code, msg, headers, target)


def _http_get_text(url: str, *, timeout: int = DEFAULT_TIMEOUT) -> tuple[str, str]:
    """Fetch a URL with SSRF/redirect checks and size cap; return (content_type, decoded_text)."""
    err = _validate_http_url(url)
    if err is not None:
        raise urllib.error.URLError(err)
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/json,text/plain;q=0.9,*/*;q=0.8",
            "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.8",
        },
    )
    opener = urllib.request.build_opener(_SafeRedirectHandler())
    with opener.open(req, timeout=timeout) as resp:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        charset = resp.headers.get_content_charset() or "utf-8"
        raw = resp.read(MAX_DOWNLOAD_BYTES + 1)
    truncated_bytes = len(raw) > MAX_DOWNLOAD_BYTES
    if truncated_bytes:
        raw = raw[:MAX_DOWNLOAD_BYTES]
    text = raw.decode(charset, errors="replace")
    return ctype, text


def _unwrap_ddg_url(href: str) -> str:
    """Extract the target URL from DuckDuckGo redirect links (`//duckduckgo.com/l/?uddg=...`)."""
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    parsed = urllib.parse.urlparse(href)
    if "duckduckgo.com" in (parsed.netloc or "") and parsed.path.startswith("/l/"):
        qs = urllib.parse.parse_qs(parsed.query)
        if "uddg" in qs and qs["uddg"]:
            return qs["uddg"][0]
    return href


def parse_ddg_html_results(raw_html: str, max_results: int = 5) -> list[dict[str, str]]:
    """Parse DuckDuckGo HTML search result blocks into [{title, url, snippet}]."""
    results: list[dict[str, str]] = []
    link_re = re.compile(
        r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
        re.IGNORECASE | re.DOTALL,
    )
    snippet_re = re.compile(
        r'class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</(?:a|div|span)>',
        re.IGNORECASE | re.DOTALL,
    )

    matches = list(link_re.finditer(raw_html))
    for idx, m in enumerate(matches):
        if len(results) >= max_results:
            break
        href = html.unescape(m.group(1)).strip()
        title = re.sub(r"<[^>]+>", "", m.group(2))
        title = re.sub(r"\s+", " ", html.unescape(title)).strip()
        url = _unwrap_ddg_url(href)

        end_pos = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_html)
        block = raw_html[m.end() : end_pos]
        sm = snippet_re.search(block)
        snippet = ""
        if sm:
            snippet = re.sub(r"<[^>]+>", "", sm.group(1))
            snippet = re.sub(r"\s+", " ", html.unescape(snippet)).strip()

        if title and url:
            results.append({"title": title, "url": url, "snippet": snippet})
    return results


def _handle_fetch_url(args: dict[str, Any], _ctx: ExtensionContext) -> str:
    url = str(args.get("url") or "").strip()
    if not url:
        return "Error: 'url' is required."
    err = _validate_http_url(url)
    if err:
        return err

    raw_max = args.get("max_chars")
    try:
        max_chars = int(raw_max) if raw_max is not None else DEFAULT_MAX_CHARS
    except (TypeError, ValueError):
        max_chars = DEFAULT_MAX_CHARS
    max_chars = max(500, min(max_chars, MAX_CHARS_LIMIT))

    try:
        ctype, body = _http_get_text(url)
    except urllib.error.HTTPError as exc:
        return f"Error: HTTP {exc.code} fetching {url}"
    except Exception as exc:
        return f"Error fetching {url}: {exc}"

    if "html" in ctype or ("<html" in body[:500].lower() and "json" not in ctype):
        text = extract_html_text(body)
    else:
        text = body.strip()

    if not text:
        return f"[fetch_url: {url}] (empty text content)"
    if len(text) > max_chars:
        text = text[:max_chars] + f"\n\n[Truncated at {max_chars} chars]"
    return f"[fetch_url: {url}]\n{text}"


def _handle_web_search(args: dict[str, Any], _ctx: ExtensionContext) -> str:
    query = str(args.get("query") or "").strip()
    if not query:
        return "Error: 'query' is required."

    raw_max = args.get("max_results")
    try:
        max_results = int(raw_max) if raw_max is not None else 5
    except (TypeError, ValueError):
        max_results = 5
    max_results = max(1, min(max_results, 10))

    search_url = "https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": query})
    try:
        _ctype, body = _http_get_text(search_url, timeout=12)
    except Exception as exc:
        return f"Error searching web for '{query}': {exc}"

    items = parse_ddg_html_results(body, max_results=max_results)
    if not items:
        return f"[web_search: {query}] No results found."

    lines = [f"[web_search: {query}] ({len(items)} results)"]
    for i, item in enumerate(items, 1):
        lines.append(f"{i}. {item['title']}")
        lines.append(f"   URL: {item['url']}")
        if item["snippet"]:
            lines.append(f"   {item['snippet']}")
    return "\n".join(lines)


def setup(api: ExtensionRegistry) -> None:
    """Register `web_search` and `fetch_url` tools into mini-agent."""
    api.register_tool(
        name="web_search",
        description=(
            "Search the public web for up-to-date documentation, error messages, "
            "news, or facts. Returns titles, URLs, and short snippets."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query keywords.",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Number of results to return (1-10, default 5).",
                },
            },
            "required": ["query"],
        },
        handler=_handle_web_search,
    )
    api.register_tool(
        name="fetch_url",
        description=(
            "Fetch an http:// or https:// web page or JSON/text endpoint and return "
            "clean extracted text (HTML tags/scripts stripped)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Target http:// or https:// URL to read.",
                },
                "max_chars": {
                    "type": "integer",
                    "description": "Max characters to return (500-20000, default 8000).",
                },
            },
            "required": ["url"],
        },
        handler=_handle_fetch_url,
    )
