"""Unit tests for zerog.search."""

from __future__ import annotations

import os
import unittest
import urllib.error
from unittest.mock import patch

from zerog.cli import build_parser
from zerog.config import SearchConfig
from zerog.search import (
    SearchProviderConfig,
    detect_search_provider,
    execute_search,
    make_search_tool,
)


class TestSearch(unittest.TestCase):
    def test_autodetect_priority_and_env_variants(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(detect_search_provider("auto"))

        with patch.dict(os.environ, {"BRAVE_SEARCH_API_KEY": "bk-1"}, clear=True):
            cfg = detect_search_provider("auto")
            self.assertIsNotNone(cfg)
            self.assertEqual(cfg.name, "brave")
            self.assertEqual(cfg.api_key, "bk-1")

        with patch.dict(os.environ, {"EXA_API_KEY": "ek-1", "TAVILY_API_KEY": "tk-1"}, clear=True):
            cfg = detect_search_provider("auto")
            self.assertEqual(cfg.name, "exa")
            self.assertIsNone(detect_search_provider("none"))

        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                detect_search_provider("brave")

    @patch("zerog.search._http_json")
    def test_brave_and_exa_formatting(self, mock_http) -> None:
        mock_http.return_value = {
            "web": {
                "results": [
                    {
                        "title": "llama.cpp",
                        "url": "https://github.com/ggml-org/llama.cpp",
                        "description": "LLM inference in C/C++",
                        "extra_snippets": ["Supports Vulkan."],
                    }
                ]
            }
        }
        out = execute_search("llama.cpp", 3, SearchProviderConfig(name="brave", api_key="k"))
        self.assertIn("1. llama.cpp", out)
        self.assertIn("Supports Vulkan.", out)

        mock_http.return_value = {
            "results": [
                {
                    "title": "Exa Doc",
                    "url": "https://exa.ai",
                    "highlights": ["Neural search for agents."],
                }
            ]
        }
        out_exa = execute_search("exa", 2, SearchProviderConfig(name="exa", api_key="k"))
        self.assertIn("1. Exa Doc", out_exa)
        self.assertIn("Neural search for agents.", out_exa)

    @patch("zerog.search._http_json")
    def test_search_error_returns_message(self, mock_http) -> None:
        mock_http.side_effect = urllib.error.URLError("network down")
        out = execute_search("test", 5, SearchProviderConfig(name="tavily", api_key="k"))
        self.assertIn("Search error (tavily):", out)

    def test_make_search_tool_metadata_and_cli_flag(self) -> None:
        tool = make_search_tool(SearchProviderConfig(name="brave", api_key="k"))
        self.assertEqual(tool.__name__, "search_web")
        self.assertTrue(bool(tool.__doc__))

        args = build_parser().parse_args(["--search-provider", "exa"])
        self.assertEqual(args.search_provider, "exa")

    def test_search_config_fallback_and_env_precedence(self) -> None:
        search_cfg = SearchConfig(
            provider="tavily",
            brave_api_key="bk-cfg",
            exa_api_key="ek-cfg",
            tavily_api_key="tk-cfg",
            searxng_url="http://127.0.0.1:8080/",
        )

        # Config fallback when env is empty: auto-detect picks first configured (brave).
        with patch.dict(os.environ, {}, clear=True):
            resolved = detect_search_provider("auto", search_cfg)
            self.assertEqual(resolved, SearchProviderConfig(name="brave", api_key="bk-cfg"))

            # Explicit provider selection using config key / URL.
            self.assertEqual(
                detect_search_provider("tavily", search_cfg),
                SearchProviderConfig(name="tavily", api_key="tk-cfg"),
            )
            self.assertEqual(
                detect_search_provider("searxng", search_cfg),
                SearchProviderConfig(name="searxng", base_url="http://127.0.0.1:8080"),
            )

        # Env vars always override SearchConfig values.
        with patch.dict(
            os.environ,
            {
                "BRAVE_SEARCH_API_KEY": "bk-env",
                "EXA_API_KEY": "ek-env",
                "TAVILY_API_KEY": "tk-env",
                "SEARXNG_URL": "https://searx.example.org/",
            },
            clear=True,
        ):
            self.assertEqual(
                detect_search_provider("auto", search_cfg),
                SearchProviderConfig(name="brave", api_key="bk-env"),
            )
            self.assertEqual(
                detect_search_provider("exa", search_cfg),
                SearchProviderConfig(name="exa", api_key="ek-env"),
            )
            self.assertEqual(
                detect_search_provider("tavily", search_cfg),
                SearchProviderConfig(name="tavily", api_key="tk-env"),
            )
            self.assertEqual(
                detect_search_provider("searxng", search_cfg),
                SearchProviderConfig(name="searxng", base_url="https://searx.example.org"),
            )

        # Missing both env and config for explicit provider raises ValueError.
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                detect_search_provider("exa", SearchConfig(brave_api_key="bk-only"))


if __name__ == "__main__":
    unittest.main()
