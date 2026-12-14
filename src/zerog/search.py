"""Agentic web search tool with provider auto-detection (Brave, Exa, Tavily, SearXNG)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Callable
import urllib.error
import urllib.parse
import urllib.request

from zerog.config import SearchConfig, resolve_value

SEARCH_PROVIDERS = ("auto", "brave", "exa", "tavily", "searxng", "none")


@dataclass(frozen=True)
class SearchProviderConfig:
    """Resolved search provider credentials and endpoint."""

    name: str
    api_key: str | None = None
    base_url: str | None = None


def _resolve_provider(
    name: str,
    env_names: tuple[str, ...],
    config_value: str | None,
    *,
    is_url: bool = False,
) -> SearchProviderConfig | None:
    value = resolve_value(None, env_names, config_value)
    if not value:
        return None
    cleaned = str(value).strip()
    if not cleaned:
        return None
    if is_url:
        return SearchProviderConfig(name=name, base_url=cleaned.rstrip("/"))
    return SearchProviderConfig(name=name, api_key=cleaned)


def detect_search_provider(
    preferred: str | None = "auto",
    search_config: SearchConfig | None = None,
) -> SearchProviderConfig | None:
    """Detect or select a web search provider from env vars with SearchConfig fallback."""
    fallback_provider = search_config.provider if search_config is not None else None
    choice = (preferred or fallback_provider or "auto").strip().lower()
    if choice == "none":
        return None

    cfg_src = search_config or SearchConfig()
    specs: dict[str, tuple[tuple[str, ...], str | None, bool]] = {
        "brave": (("BRAVE_API_KEY", "BRAVE_SEARCH_API_KEY"), cfg_src.brave_api_key, False),
        "exa": (("EXA_API_KEY",), cfg_src.exa_api_key, False),
        "tavily": (("TAVILY_API_KEY",), cfg_src.tavily_api_key, False),
        "searxng": (("ZEROG_SEARXNG_URL", "SEARXNG_URL"), cfg_src.searxng_url, True),
    }

    if choice == "auto":
        for name in ("brave", "exa", "tavily", "searxng"):
            env_names, cfg_val, is_url = specs[name]
            cfg = _resolve_provider(name, env_names, cfg_val, is_url=is_url)
            if cfg is not None:
                return cfg
        return None

    if choice not in specs:
        raise ValueError(f"Unsupported search provider: {preferred}")

    env_names, cfg_val, is_url = specs[choice]
    cfg = _resolve_provider(choice, env_names, cfg_val, is_url=is_url)
    if cfg is None:
        raise ValueError(
            f"Search provider '{choice}' selected, but required env var or config value is not set."
        )
    return cfg


def _http_json(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: dict | None = None,
    timeout: float = 10.0,
) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req_headers = {"Accept": "application/json", "User-Agent": "zerog/0.1"}
    if body is not None:
        req_headers["Content-Type"] = "application/json"
    if headers:
        req_headers.update(headers)

    request = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _format_results(query: str, provider_name: str, items: list[tuple[str, str, str]]) -> str:
    if not items:
        return f"No results found for '{query}' (provider: {provider_name})."

    lines = [f"Search results for '{query}' (via {provider_name}):"]
    for idx, (title, url, snippet) in enumerate(items, start=1):
        clean_snippet = " ".join(snippet.split())
        if len(clean_snippet) > 500:
            clean_snippet = clean_snippet[:497] + "..."
        lines.append(f"{idx}. {title or '(untitled)'}\n   URL: {url}\n   {clean_snippet}")
    return "\n".join(lines)


def _search_brave(query: str, max_results: int, cfg: SearchProviderConfig) -> str:
    params = urllib.parse.urlencode({"q": query, "count": max_results})
    payload = _http_json(
        f"https://api.search.brave.com/res/v1/web/search?{params}",
        headers={"X-Subscription-Token": cfg.api_key or ""},
    )
    items: list[tuple[str, str, str]] = []
    for entry in (payload.get("web") or {}).get("results", [])[:max_results]:
        snippets = [entry.get("description") or ""]
        snippets.extend(entry.get("extra_snippets") or [])
        items.append((entry.get("title", ""), entry.get("url", ""), " ".join(s for s in snippets if s)))
    return _format_results(query, "brave", items)


def _search_exa(query: str, max_results: int, cfg: SearchProviderConfig) -> str:
    payload = _http_json(
        "https://api.exa.ai/search",
        method="POST",
        headers={"x-api-key": cfg.api_key or ""},
        body={
            "query": query,
            "numResults": max_results,
            "contents": {"highlights": {"maxCharacters": 800}},
        },
    )
    items: list[tuple[str, str, str]] = []
    for entry in payload.get("results", [])[:max_results]:
        highlights = entry.get("highlights") or []
        snippet = " ... ".join(highlights) if highlights else (entry.get("text") or "")
        items.append((entry.get("title", ""), entry.get("url", ""), snippet))
    return _format_results(query, "exa", items)


def _search_tavily(query: str, max_results: int, cfg: SearchProviderConfig) -> str:
    payload = _http_json(
        "https://api.tavily.com/search",
        method="POST",
        body={
            "api_key": cfg.api_key or "",
            "query": query,
            "max_results": max_results,
            "search_depth": "basic",
        },
    )
    items = [
        (entry.get("title", ""), entry.get("url", ""), entry.get("content", ""))
        for entry in payload.get("results", [])[:max_results]
    ]
    return _format_results(query, "tavily", items)


def _search_searxng(query: str, max_results: int, cfg: SearchProviderConfig) -> str:
    params = urllib.parse.urlencode({"q": query, "format": "json"})
    payload = _http_json(f"{cfg.base_url}/search?{params}")
    items = [
        (entry.get("title", ""), entry.get("url", ""), entry.get("content", ""))
        for entry in payload.get("results", [])[:max_results]
    ]
    return _format_results(query, "searxng", items)


_DISPATCH = {
    "brave": _search_brave,
    "exa": _search_exa,
    "tavily": _search_tavily,
    "searxng": _search_searxng,
}


def execute_search(query: str, max_results: int, cfg: SearchProviderConfig) -> str:
    """Execute a search request against the configured provider."""
    count = max(1, min(10, int(max_results)))
    handler = _DISPATCH[cfg.name]
    try:
        return handler(query, count, cfg)
    except urllib.error.HTTPError as exc:
        return f"Search error ({cfg.name}): HTTP {exc.code} {exc.reason}"
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return f"Search error ({cfg.name}): {exc}"


def make_search_tool(cfg: SearchProviderConfig) -> Callable[[str, int], str]:
    """Build a search_web custom tool function bound to the resolved provider."""

    def search_web(query: str, max_results: int = 5) -> str:
        """Search the web for up-to-date documentation, facts, or external references.

        Args:
            query: Search query string.
            max_results: Maximum number of results to return (1-10, default 5).
        """
        return execute_search(query, max_results, cfg)

    return search_web
