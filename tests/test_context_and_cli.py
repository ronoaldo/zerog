"""Unit tests for zerog.context, zerog.agent_runner, and zerog.cli."""

from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path
import stat
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

from zerog import __version__
from zerog.agent_runner import (
    RunOptions,
    _build_media_instructions,
    build_agent_config,
    compute_compaction_threshold,
)
from zerog.cli import build_parser, main
from zerog.config import AudioConfig, load_config
from zerog.context import (
    SessionStore,
    discover_skills_paths,
    load_workspace_instructions,
)
from zerog.media import MediaResult
from zerog.models import ResolvedModel, ServerConnectionError, ServerModel
from zerog.status import collect_status, format_status, probe_binary_version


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

            # Legacy line (without newer fields) + malformed line are tolerated by load_telemetry
            with store.telemetry_path.open("a", encoding="utf-8") as fh:
                fh.write("not json\n")
                fh.write(
                    '{"timestamp": "2026-12-01T00:00:00+00:00", "conversation_id": "legacy", '
                    '"model": "m", "workspace": "/w", "duration_s": 1.0, "prompt_tokens": 10, '
                    '"cached_tokens": 0, "candidates_tokens": 5, "thoughts_tokens": 0, '
                    '"total_tokens": 15, "session_total_tokens": 15}\n'
                )
            loaded = store.load_telemetry()
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[1].backend, "openai")
            self.assertTrue(loaded[1].usage_reported)
            self.assertEqual(len(store.load_telemetry(conversation_id="conv-123")), 1)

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

        status_args = parser.parse_args(["status"])
        self.assertEqual(status_args.subcommand, "status")

        litert_args = parser.parse_args(["--backend", "litert", "--litert-backend", "npu"])
        self.assertEqual(litert_args.backend, "litert")
        self.assertEqual(litert_args.litert_backend, "npu")

        srv_args = parser.parse_args(["server", "start", "--port", "1234"])
        self.assertEqual(srv_args.subcommand, "server")
        self.assertEqual(srv_args.server_action, "start")
        self.assertEqual(srv_args.server_args, ["--port", "1234"])

        cfg_args = parser.parse_args(["--config", "/tmp/c.toml", "config", "init", "--force"])
        self.assertEqual(cfg_args.config, Path("/tmp/c.toml"))
        self.assertEqual(cfg_args.subcommand, "config")
        self.assertEqual(cfg_args.config_action, "init")
        self.assertTrue(cfg_args.force)

        img_args = parser.parse_args(
            [
                "image",
                "a glowing fox",
                "--preset",
                "flux-schnell",
                "--width",
                "768",
                "--height",
                "512",
                "--steps",
                "4",
                "--no-unload",
            ]
        )
        self.assertEqual(img_args.subcommand, "image")
        self.assertEqual(img_args.prompt, "a glowing fox")
        self.assertEqual(img_args.preset, "flux-schnell")
        self.assertEqual(img_args.width, 768)
        self.assertEqual(img_args.height, 512)
        self.assertEqual(img_args.steps, 4)
        self.assertTrue(img_args.no_unload)

        mesh_args = parser.parse_args(
            [
                "3d",
                "fox.png",
                "--preset",
                "trellis2-fast",
                "--faces",
                "50000",
                "--resolution",
                "512",
                "--no-pbr",
                "--no-unload",
            ]
        )
        self.assertEqual(mesh_args.subcommand, "3d")
        self.assertEqual(mesh_args.input_image, Path("fox.png"))
        self.assertEqual(mesh_args.preset, "trellis2-fast")
        self.assertEqual(mesh_args.faces, 50000)
        self.assertEqual(mesh_args.resolution, 512)
        self.assertTrue(mesh_args.no_pbr)
        self.assertTrue(mesh_args.no_unload)

        sd_srv = parser.parse_args(["server", "sd", "install", "--check-only"])
        self.assertEqual(sd_srv.server_action, "sd")
        self.assertEqual(sd_srv.server_args, ["install", "--check-only"])

        tr_srv = parser.parse_args(["server", "trellis", "run", "--dry-run"])
        self.assertEqual(tr_srv.server_action, "trellis")
        self.assertEqual(tr_srv.server_args, ["run", "--dry-run"])

        audio_args = parser.parse_args(
            [
                "audio",
                "Olá aventureiro!",
                "-o",
                "guard.wav",
                "-p",
                "voxcpm2-f16",
                "--voice",
                "warm guard voice",
                "--ref-audio",
                "ref.wav",
                "--ref-text",
                "Ref transcript",
                "--steps",
                "12",
                "--cfg",
                "2.5",
                "--no-unload-llm",
                "--base-url",
                "http://127.0.0.1:9000/v1",
                "--binary",
                "/custom/audiocpp_cli",
            ]
        )
        self.assertEqual(audio_args.subcommand, "audio")
        self.assertEqual(audio_args.text, "Olá aventureiro!")
        self.assertEqual(audio_args.output, Path("guard.wav"))
        self.assertEqual(audio_args.preset, "voxcpm2-f16")
        self.assertEqual(audio_args.control, "warm guard voice")
        self.assertEqual(audio_args.ref_audio, Path("ref.wav"))
        self.assertEqual(audio_args.ref_text, "Ref transcript")
        self.assertEqual(audio_args.steps, 12)
        self.assertEqual(audio_args.cfg, 2.5)
        self.assertTrue(audio_args.no_unload_llm)
        self.assertEqual(audio_args.audio_base_url, "http://127.0.0.1:9000/v1")
        self.assertEqual(audio_args.binary, "/custom/audiocpp_cli")

        au_srv = parser.parse_args(["server", "audio", "run", "--dry-run"])
        self.assertEqual(au_srv.server_action, "audio")
        self.assertEqual(au_srv.server_args, ["run", "--dry-run"])

    def test_config_subcommands_init_path_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "zerog" / "config.toml"

            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = main(["--config", str(cfg_path), "config", "path"])
            self.assertEqual(rc, 0)
            self.assertEqual(out.getvalue().strip(), str(cfg_path))

            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = main(["--config", str(cfg_path), "config", "init"])
            self.assertEqual(rc, 0)
            self.assertTrue(cfg_path.is_file())
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(cfg_path.stat().st_mode), 0o600)

            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = main(["--config", str(cfg_path), "config", "init"])
            self.assertEqual(rc, 1)
            self.assertIn("--force", err.getvalue())

            cfg_path.write_text(
                '[search]\nbrave_api_key = "sk-1234567890abcd"\n',
                encoding="utf-8",
            )
            if os.name == "posix":
                os.chmod(cfg_path, 0o644)

            out = io.StringIO()
            err = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = main(["--config", str(cfg_path), "config", "check"])
            self.assertEqual(rc, 0)
            self.assertIn("sk-...abcd", out.getvalue())
            self.assertNotIn("sk-1234567890abcd", out.getvalue())
            if os.name == "posix":
                self.assertIn("chmod 600", err.getvalue())

    @patch("zerog.cli.run_3d_generation")
    @patch("zerog.cli.run_image_generation")
    def test_image_and_3d_subcommands_use_config_defaults(
        self, mock_img: MagicMock, mock_3d: MagicMock
    ) -> None:
        mock_img.return_value = MediaResult(
            ok=True,
            output_path=Path("out/img/test.png"),
            duration_s=1.2,
            unloaded_models=("gemma4",),
            command=("sd-run",),
            message="Generated out/img/test.png in 1.20s.",
        )
        mock_3d.return_value = MediaResult(
            ok=True,
            output_path=Path("out/3d/test.glb"),
            duration_s=3.4,
            unloaded_models=(),
            command=("trellis-run",),
            message="Generated out/3d/test.glb in 3.40s.",
        )

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.toml"
            cfg_path.write_text(
                """
[defaults]
base_url = "http://127.0.0.1:9999/v1"

[image]
preset = "z-image-turbo"
output_dir = "out/img"
auto_unload_llm = true

[mesh3d]
preset = "trellis2-hq"
output_dir = "out/3d"
auto_unload_llm = false
""",
                encoding="utf-8",
            )
            os.chmod(cfg_path, 0o600)

            with patch.dict(os.environ, {}, clear=True):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    rc = main(["--config", str(cfg_path), "image", "cyberpunk owl"])
                self.assertEqual(rc, 0)
                self.assertIn("Unloaded LLM models from VRAM: gemma4", out.getvalue())
                _, kwargs = mock_img.call_args
                self.assertEqual(kwargs["preset"], "z-image-turbo")
                self.assertEqual(kwargs["base_url"], "http://127.0.0.1:9999/v1")
                self.assertTrue(kwargs["auto_unload_llm"])
                self.assertTrue(str(mock_img.call_args.args[1]).startswith("out/img/image_"))

                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    rc = main(
                        [
                            "--config",
                            str(cfg_path),
                            "3d",
                            "owl.png",
                            "--faces",
                            "75000",
                            "--no-pbr",
                        ]
                    )
                self.assertEqual(rc, 0)
                _, kwargs3d = mock_3d.call_args
                self.assertEqual(kwargs3d["preset"], "trellis2-hq")
                self.assertEqual(kwargs3d["faces"], 75000)
                self.assertFalse(kwargs3d["pbr"])
                self.assertFalse(kwargs3d["auto_unload_llm"])

    @patch("zerog.cli.subprocess.run")
    @patch("zerog.cli.find_backend_script")
    def test_server_sd_and_trellis_forward_token_env(
        self, mock_find_script: MagicMock, mock_run: MagicMock
    ) -> None:
        mock_find_script.return_value = Path("/repo/backends/sd-cpp/sd-installer")
        mock_run.return_value = MagicMock(returncode=0)

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.toml"
            cfg_path.write_text(
                '[defaults]\nmodels_home = "/srv/zerog-models"\n'
                '[tokens]\nhf_token = "hf_cfg"\ngithub_token = "ghp_cfg"\n',
                encoding="utf-8",
            )
            os.chmod(cfg_path, 0o600)

            with patch.dict(os.environ, {"HF_TOKEN": "hf_env"}, clear=True):
                rc = main(
                    ["--config", str(cfg_path), "server", "sd", "install", "--check-only"]
                )
            self.assertEqual(rc, 0)
            mock_find_script.assert_called_with("sd-cpp", "sd-installer", Path.cwd())
            cmd, = mock_run.call_args.args
            self.assertEqual(cmd, ["/repo/backends/sd-cpp/sd-installer", "--check-only"])
            passed_env = mock_run.call_args.kwargs["env"]
            self.assertEqual(passed_env["HF_TOKEN"], "hf_env")
            self.assertEqual(passed_env["GITHUB_TOKEN"], "ghp_cfg")
            self.assertEqual(passed_env["ZEROG_MODELS_HOME"], "/srv/zerog-models")

            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                bad_rc = main(["--config", str(cfg_path), "server", "trellis"])
            self.assertEqual(bad_rc, 2)
            self.assertIn("Usage: zerog server trellis", err.getvalue())

            mock_find_script.return_value = Path("/repo/backends/audio-cpp/audio-installer")
            with patch.dict(os.environ, {}, clear=True):
                rc_audio_srv = main(
                    ["--config", str(cfg_path), "server", "audio", "install", "--check-only"]
                )
            self.assertEqual(rc_audio_srv, 0)
            mock_find_script.assert_called_with("audio-cpp", "audio-installer", Path.cwd())
            audio_cmd, = mock_run.call_args.args
            self.assertEqual(audio_cmd, ["/repo/backends/audio-cpp/audio-installer", "--check-only"])

    @patch("zerog.cli.run_audio_generation")
    def test_audio_subcommand_uses_config_defaults_and_overrides(
        self, mock_audio: MagicMock
    ) -> None:
        mock_audio.return_value = MediaResult(
            ok=True,
            output_path=Path("out/audio/line.wav"),
            duration_s=1.5,
            unloaded_models=("gemma4",),
            command=("audio-run",),
            message="Generated out/audio/line.wav in 1.50s.",
        )

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.toml"
            cfg_path.write_text(
                """
[defaults]
base_url = "http://127.0.0.1:9999/v1"

[audio]
preset = "voxcpm2-f16"
steps = 12
cfg = 2.4
output_dir = "out/audio"
auto_unload_llm = true
binary = "/cfg/audiocpp_cli"
""",
                encoding="utf-8",
            )
            os.chmod(cfg_path, 0o600)

            with patch.dict(os.environ, {}, clear=True):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    rc = main(
                        [
                            "--config",
                            str(cfg_path),
                            "audio",
                            "Olá aventureiro!",
                            "--control",
                            "deep guard voice",
                        ]
                    )
            self.assertEqual(rc, 0)
            self.assertIn("Unloaded LLM models from VRAM: gemma4", out.getvalue())
            self.assertEqual(mock_audio.call_args.args[0], "Olá aventureiro!")
            self.assertTrue(str(mock_audio.call_args.args[1]).startswith("out/audio/audio_"))
            self.assertTrue(str(mock_audio.call_args.args[1]).endswith(".wav"))
            kwargs = mock_audio.call_args.kwargs
            self.assertEqual(kwargs["preset"], "voxcpm2-f16")
            self.assertEqual(kwargs["control"], "deep guard voice")
            self.assertEqual(kwargs["steps"], 12)
            self.assertEqual(kwargs["cfg"], 2.4)
            self.assertEqual(kwargs["base_url"], "http://127.0.0.1:9999/v1")
            self.assertTrue(kwargs["auto_unload_llm"])
            self.assertEqual(kwargs["binary"], "/cfg/audiocpp_cli")

            # CLI flags override config defaults
            with patch.dict(os.environ, {}, clear=True):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    rc = main(
                        [
                            "--config",
                            str(cfg_path),
                            "audio",
                            "A taverna fica ali.",
                            "-o",
                            "custom.wav",
                            "-p",
                            "voxcpm2-q8",
                            "--ref-audio",
                            "ref.wav",
                            "--ref-text",
                            "Ref.",
                            "--steps",
                            "8",
                            "--cfg",
                            "1.8",
                            "--no-unload-llm",
                            "--base-url",
                            "http://127.0.0.1:7777/v1",
                            "--binary",
                            "/cli/audiocpp_cli",
                        ]
                    )
            self.assertEqual(rc, 0)
            self.assertEqual(mock_audio.call_args.args[1], Path("custom.wav"))
            kwargs = mock_audio.call_args.kwargs
            self.assertEqual(kwargs["preset"], "voxcpm2-q8")
            self.assertEqual(kwargs["ref_audio"], Path("ref.wav"))
            self.assertEqual(kwargs["ref_text"], "Ref.")
            self.assertEqual(kwargs["steps"], 8)
            self.assertEqual(kwargs["cfg"], 1.8)
            self.assertEqual(kwargs["base_url"], "http://127.0.0.1:7777/v1")
            self.assertFalse(kwargs["auto_unload_llm"])
            self.assertEqual(kwargs["binary"], "/cli/audiocpp_cli")

    def test_agent_runner_registers_generate_audio_tool(self) -> None:
        captured: list[dict] = []

        class _FakeConfig:
            capabilities = None

            def __init__(self, **kwargs):
                captured.append(kwargs)

            def lightweight(self):
                return self

        fake_types = types.SimpleNamespace(CompactionConfig=lambda **kw: kw)
        fake_sdk = types.SimpleNamespace(
            LiteRTAgentConfig=_FakeConfig,
            LocalOpenAIAgentConfig=_FakeConfig,
            types=fake_types,
        )
        fake_google = types.ModuleType("google")
        fake_google.antigravity = fake_sdk

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            store = SessionStore(data_dir=Path(tmp) / "data")
            resolved = ResolvedModel(
                model_id="test-m",
                source="requested",
                ctx_size=32768,
                server_reachable=True,
            )

            opts_enabled = RunOptions(
                base_url="http://127.0.0.1:1234/v1",
                resolved_model=resolved,
                workspaces=[ws],
                auto_approve=True,
                show_thoughts=False,
                compaction_threshold=None,
                continue_last=False,
                conversation_id=None,
                audio_config=AudioConfig(enabled=True, preset="voxcpm2-f16"),
            )
            opts_disabled = RunOptions(
                base_url="http://127.0.0.1:1234/v1",
                resolved_model=resolved,
                workspaces=[ws],
                auto_approve=True,
                show_thoughts=False,
                compaction_threshold=None,
                continue_last=False,
                conversation_id=None,
                audio_config=AudioConfig(enabled=False, preset="voxcpm2"),
            )

            with (
                patch("zerog.agent_runner.build_policies", return_value=[]),
                patch.dict(
                    sys.modules,
                    {"google": fake_google, "google.antigravity": fake_sdk},
                ),
            ):
                build_agent_config(opts_enabled, store, interactive=False)
                build_agent_config(opts_disabled, store, interactive=False)

        enabled_tools = [t.__name__ for t in captured[0].get("tools", [])]
        self.assertIn("generate_audio", enabled_tools)
        self.assertIn("generate_audio", captured[0]["system_instructions"])

        disabled_tools = [t.__name__ for t in captured[1].get("tools", [])]
        self.assertNotIn("generate_audio", disabled_tools)
        self.assertNotIn("generate_audio", _build_media_instructions(None, None, AudioConfig(enabled=False)))

    @patch("zerog.cli.resolve_model")
    @patch("zerog.agent_runner.run_print")
    def test_cli_env_config_precedence_in_main(
        self, mock_run_print: MagicMock, mock_resolve_model: MagicMock
    ) -> None:
        mock_run_print.return_value = 0
        mock_resolve_model.return_value = ResolvedModel(
            model_id="resolved-m",
            source="requested",
            ctx_size=32768,
            server_reachable=True,
        )

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.toml"
            cfg_path.write_text(
                """
[defaults]
model = "cfg-model"
backend = "openai"
base_url = "http://cfg-host:1234/v1"

[search]
provider = "tavily"
tavily_api_key = "tvly-from-config"
brave_api_key = "bsa-from-config"

[image]
enabled = false
preset = "flux-schnell"
""",
                encoding="utf-8",
            )
            os.chmod(cfg_path, 0o600)

            # 1) Config values apply when CLI flags and env vars are unset.
            with patch.dict(os.environ, {}, clear=True):
                rc = main(["--config", str(cfg_path), "-p", "hi"])
            self.assertEqual(rc, 0)
            mock_resolve_model.assert_called_with("cfg-model", "http://cfg-host:1234/v1", mock_resolve_model.call_args.args[2])
            opts = mock_run_print.call_args.args[1]
            self.assertEqual(opts.base_url, "http://cfg-host:1234/v1")
            self.assertEqual(opts.backend, "openai")
            self.assertEqual(opts.search_provider.name, "tavily")
            self.assertEqual(opts.search_provider.api_key, "tvly-from-config")
            self.assertFalse(opts.image_config.enabled)
            self.assertEqual(opts.image_config.preset, "flux-schnell")

            # 2) Env overrides config, CLI overrides env.
            with patch.dict(
                os.environ,
                {
                    "ZEROG_BASE_URL": "http://env-host:5555/v1",
                    "ZEROG_MODEL": "env-model",
                    "ZEROG_SEARCH_PROVIDER": "brave",
                    "BRAVE_API_KEY": "bsa-from-env",
                },
                clear=True,
            ):
                rc = main(
                    [
                        "--config",
                        str(cfg_path),
                        "--base-url",
                        "http://cli-host:7777/v1",
                        "-p",
                        "hi",
                    ]
                )
            self.assertEqual(rc, 0)
            mock_resolve_model.assert_called_with("env-model", "http://cli-host:7777/v1", mock_resolve_model.call_args.args[2])
            opts = mock_run_print.call_args.args[1]
            self.assertEqual(opts.base_url, "http://cli-host:7777/v1")
            self.assertEqual(opts.search_provider.name, "brave")
            self.assertEqual(opts.search_provider.api_key, "bsa-from-env")

    def test_zerog_status_reports_backends_symlinks_models_home_hf_home_and_server(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            local_bin = home / ".local" / "bin"
            local_bin.mkdir(parents=True)

            # Create fake versioned binaries + symlinks
            llama_real = home / ".local" / "share" / "llama.cpp" / "b13269-rocm" / "llama-cli"
            llama_real.parent.mkdir(parents=True)
            llama_real.write_text("#!/usr/bin/env bash\necho 'version: 13269 (rocm)'\n", encoding="utf-8")
            llama_real.chmod(0o755)
            (local_bin / "llama").symlink_to(llama_real)

            trellis_real = home / ".local" / "share" / "trellis.cpp" / "v0.8.1" / "trellis-cli"
            trellis_real.parent.mkdir(parents=True)
            trellis_real.write_text("#!/usr/bin/env bash\necho 'trellis-cli 0.8.1'\n", encoding="utf-8")
            trellis_real.chmod(0o755)
            (local_bin / "trellis-cli").symlink_to(trellis_real)

            audio_real = home / ".local" / "share" / "audio.cpp" / "v0.9.9" / "audiocpp_cli"
            audio_real.parent.mkdir(parents=True)
            audio_real.write_text("#!/usr/bin/env bash\necho 'audio.cpp 0.9.9'\n", encoding="utf-8")
            audio_real.chmod(0o755)
            (local_bin / "audiocpp_cli").symlink_to(audio_real)

            # sd-cli not installed; XDG sd models dir exists while ZEROG_MODELS_HOME/sd does not.
            # HF_HOME is set independently for Hugging Face / llama.cpp and must NOT be used for media models.
            hf_home = root / "hf_root"
            hf_home.mkdir(parents=True)
            models_home = root / "zerog_models"
            (models_home / "trellis").mkdir(parents=True)
            (models_home / "audio").mkdir(parents=True)
            xdg_sd = home / ".local" / "share" / "zerog" / "models" / "sd"
            xdg_sd.mkdir(parents=True)

            cfg_path = root / "config.toml"
            cfg_path.write_text(
                f"""
[defaults]
base_url = "http://127.0.0.1:4321/v1"
hf_home = "{hf_home}"
models_home = "{models_home}"

[search]
provider = "brave"
brave_api_key = "bsa-1234567890abcd"

[image]
enabled = true
preset = "z-image-turbo"

[mesh3d]
enabled = false
preset = "trellis2-hq"

[audio]
enabled = true
preset = "voxcpm2-f16"
""",
                encoding="utf-8",
            )
            if os.name == "posix":
                os.chmod(cfg_path, 0o644)

            cfg = load_config(cfg_path)
            env = {"PATH": "/usr/bin:/bin", "HOME": str(home)}

            with (
                patch("zerog.status.fetch_server_models") as mock_fetch,
                patch.dict(os.environ, env, clear=True),
            ):
                mock_fetch.return_value = [
                    ServerModel(id="google-gemma-4-26b-a4b", status="loaded", ctx_size=65536),
                    ServerModel(id="qwen-3.6-35b", status="unloaded", ctx_size=32768),
                ]
                status = collect_status(
                    cfg,
                    base_url="http://127.0.0.1:4321/v1",
                    search_provider="auto",
                    environ=env,
                    home=home,
                )
            rendered = format_status(status)

            self.assertIn(f"zerog {__version__}", rendered)
            self.assertIn(str(cfg_path), rendered)
            if os.name == "posix":
                self.assertIn("chmod 600", rendered)
            self.assertIn(f"HF_HOME: {hf_home} [config.toml]", rendered)
            self.assertIn(f"ZEROG_MODELS_HOME: {models_home} [config.toml]", rendered)
            self.assertIn(f"sd models: {xdg_sd} [XDG fallback from {models_home / 'sd'}, exists]", rendered)
            self.assertIn(f"trellis models: {models_home / 'trellis'} [ZEROG_MODELS_HOME (config.toml), exists]", rendered)
            self.assertIn(f"audio models: {models_home / 'audio'} [ZEROG_MODELS_HOME (config.toml), exists]", rendered)
            self.assertIn(f"{local_bin / 'llama'} -> {llama_real}", rendered)
            self.assertIn("b13269 (rocm) | version: 13269 (rocm)", rendered)
            self.assertIn("online @ http://127.0.0.1:4321/v1 (loaded: google-gemma-4-26b-a4b)", rendered)
            self.assertIn("stable-diffusion.cpp:", rendered)
            self.assertIn("not installed (run 'zerog server sd install')", rendered)
            self.assertIn(f"{local_bin / 'trellis-cli'} -> {trellis_real}", rendered)
            self.assertIn("v0.8.1 (vulkan) | trellis-cli 0.8.1", rendered)
            self.assertIn("audio.cpp:", rendered)
            self.assertIn(f"{local_bin / 'audiocpp_cli'} -> {audio_real}", rendered)
            self.assertIn("v0.9.9 (vulkan) | audio.cpp 0.9.9", rendered)
            self.assertIn("search: brave", rendered)
            self.assertIn("image: enabled (preset: z-image-turbo)", rendered)
            self.assertIn("mesh3d: disabled (preset: trellis2-hq)", rendered)
            self.assertIn("audio: enabled (preset: voxcpm2-f16)", rendered)

            # Verify env:ZEROG_MODELS_HOME overrides config.toml models_home
            env_override = {**env, "ZEROG_MODELS_HOME": str(root / "env_models")}
            (root / "env_models" / "sd").mkdir(parents=True)
            with patch("zerog.status.fetch_server_models", side_effect=ServerConnectionError("refused")):
                override_status = collect_status(
                    cfg,
                    base_url="http://127.0.0.1:4321/v1",
                    search_provider="auto",
                    environ=env_override,
                    home=home,
                )
            override_rendered = format_status(override_status)
            self.assertIn(f"ZEROG_MODELS_HOME: {root / 'env_models'} [env:ZEROG_MODELS_HOME]", override_rendered)
            self.assertIn(
                f"sd models: {root / 'env_models' / 'sd'} [ZEROG_MODELS_HOME (env:ZEROG_MODELS_HOME), exists]",
                override_rendered,
            )

            # Verify CLI entrypoint `zerog status` when server is offline
            out = io.StringIO()
            err = io.StringIO()
            with (
                patch("zerog.status.fetch_server_models", side_effect=ServerConnectionError("refused")),
                patch("pathlib.Path.home", return_value=home),
                patch.dict(os.environ, env, clear=True),
                contextlib.redirect_stdout(out),
                contextlib.redirect_stderr(err),
            ):
                rc = main(["--config", str(cfg_path), "status"])
            self.assertEqual(rc, 0)
            self.assertIn("server: offline (http://127.0.0.1:4321/v1)", out.getvalue())

            # Verify (unset) HF_HOME and ZEROG_MODELS_HOME and config not found formatting
            with (
                patch("zerog.status.fetch_server_models", side_effect=ServerConnectionError("refused")),
                patch("pathlib.Path.home", return_value=home),
                patch.dict(os.environ, {"PATH": "/usr/bin:/bin", "HOME": str(home)}, clear=True),
                contextlib.redirect_stdout(out := io.StringIO()),
            ):
                rc_missing = main(["--config", str(root / "missing.toml"), "status"])
            self.assertEqual(rc_missing, 0)
            self.assertIn("not found; using defaults", out.getvalue())
            self.assertIn("HF_HOME: (unset)", out.getvalue())
            self.assertIn("ZEROG_MODELS_HOME: (unset)", out.getvalue())

    def test_probe_binary_version_trellis_prepends_rocm_lib_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rocm_lib = root / "opt" / "rocm" / "lib"
            rocm_lib.mkdir(parents=True)
            fake_trellis = root / "trellis-cli"
            fake_trellis.write_text(
                "#!/usr/bin/env bash\necho \"LD=$LD_LIBRARY_PATH\"\n",
                encoding="utf-8",
            )
            fake_trellis.chmod(0o755)

            out = probe_binary_version(
                fake_trellis,
                is_trellis=True,
                rocm_lib_dir=rocm_lib,
                environ={"LD_LIBRARY_PATH": "/existing/lib"},
            )
            self.assertEqual(out, f"LD={rocm_lib}:{rocm_lib / 'llvm' / 'lib'}:/existing/lib")


if __name__ == "__main__":
    unittest.main()
