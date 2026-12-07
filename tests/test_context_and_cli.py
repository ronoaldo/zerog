"""Unit tests for zerog.context, zerog.agent_runner, and zerog.cli."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from zerog.agent_runner import compute_compaction_threshold
from zerog.cli import build_parser
from zerog.context import (
    SessionStore,
    discover_skills_paths,
    load_workspace_instructions,
)


class TestContextAndCli(unittest.TestCase):
    def test_load_workspace_instructions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "AGENTS.md").write_text("Follow local rules.", encoding="utf-8")
            (ws / "GEMINI.md").write_text("Prefer stdlib.", encoding="utf-8")

            text = load_workspace_instructions([ws])
            self.assertIn("Follow local rules.", text)
            self.assertIn("Prefer stdlib.", text)

    def test_discover_skills_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "repo"
            home = root / "home"
            (ws / ".agents" / "skills").mkdir(parents=True)
            (home / ".gemini" / "skills").mkdir(parents=True)

            paths = discover_skills_paths([ws], home=home)
            self.assertEqual(len(paths), 2)
            self.assertIn(str((ws / ".agents" / "skills").resolve()), paths)
            self.assertIn(str((home / ".gemini" / "skills").resolve()), paths)

    def test_session_store_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = SessionStore(data_dir=root / "data")
            ws = root / "project"
            ws.mkdir()

            self.assertIsNone(store.get_last_conversation_id(ws))
            store.set_last_conversation_id(ws, "conv-123")
            self.assertEqual(store.get_last_conversation_id(ws), "conv-123")

            rec = store.append_telemetry(
                conversation_id="conv-123",
                model="google-gemma-4-26b-a4b",
                workspace=ws,
                duration_s=1.2345,
                prompt_tokens=100,
                cached_tokens=80,
                candidates_tokens=20,
                thoughts_tokens=10,
                total_tokens=130,
                session_total_tokens=130,
            )
            self.assertEqual(rec.duration_s, 1.234)
            lines = store.telemetry_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            self.assertIn('"cached_tokens": 80', lines[0])

    def test_compaction_threshold(self) -> None:
        self.assertEqual(compute_compaction_threshold(102400, None), 71680)
        self.assertEqual(compute_compaction_threshold(102400, 40000), 40000)

    def test_cli_parser_flags(self) -> None:
        parser = build_parser()
        args = parser.parse_args(
            [
                "-m",
                "qwen-3.6-35b",
                "-p",
                "hello",
                "-c",
                "--add-dir",
                "/tmp",
                "--dangerously-skip-permissions",
                "--show-thoughts",
            ]
        )
        self.assertEqual(args.model, "qwen-3.6-35b")
        self.assertEqual(args.print_prompt, "hello")
        self.assertTrue(args.continue_last)
        self.assertEqual(args.add_dir, [Path("/tmp")])
        self.assertTrue(args.dangerously_skip_permissions)
        self.assertTrue(args.show_thoughts)

        sub_args = parser.parse_args(["models"])
        self.assertEqual(sub_args.subcommand, "models")

        litert_args = parser.parse_args(["--backend", "litert", "--litert-backend", "npu"])
        self.assertEqual(litert_args.backend, "litert")
        self.assertEqual(litert_args.litert_backend, "npu")

        srv_args = parser.parse_args(["server", "start", "--port", "1234"])
        self.assertEqual(srv_args.subcommand, "server")
        self.assertEqual(srv_args.server_action, "start")
        self.assertEqual(srv_args.server_args, ["--port", "1234"])


if __name__ == "__main__":
    unittest.main()
