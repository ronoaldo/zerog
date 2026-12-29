"""Unit tests for zerog.config."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import os
from pathlib import Path
import stat
import tempfile
import tomllib
import unittest
from unittest.mock import patch

from zerog.config import (
    DEFAULT_AUDIO_PRESET,
    DEFAULT_IMAGE_PRESET,
    DEFAULT_MEDIA_OUTPUT_DIR,
    DEFAULT_MESH3D_PRESET,
    AudioConfig,
    DefaultsConfig,
    ImageBackendConfig,
    Mesh3DBackendConfig,
    SearchConfig,
    TokensConfig,
    ZerogConfig,
    apply_token_env_defaults,
    default_config_path,
    format_config_summary,
    init_config_file,
    load_config,
    mask_secret,
    resolve_value,
)


class TestDefaultConfigPath(unittest.TestCase):
    def test_precedence_zerog_config_then_xdg_then_home(self) -> None:
        with patch.dict(
            os.environ,
            {
                "ZEROG_CONFIG": "/tmp/custom-zerog.toml",
                "XDG_CONFIG_HOME": "/tmp/xdg",
            },
            clear=True,
        ):
            self.assertEqual(default_config_path(), Path("/tmp/custom-zerog.toml"))

        with patch.dict(
            os.environ,
            {"ZEROG_CONFIG": "   ", "XDG_CONFIG_HOME": "/tmp/xdg"},
            clear=True,
        ):
            self.assertEqual(default_config_path(), Path("/tmp/xdg/zerog/config.toml"))

        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                default_config_path(),
                Path.home() / ".config" / "zerog" / "config.toml",
            )


class TestDataclasses(unittest.TestCase):
    def test_frozen_dataclasses_and_defaults(self) -> None:
        cfg = ZerogConfig(path=Path("/tmp/config.toml"))
        self.assertFalse(cfg.exists)
        self.assertEqual(cfg.search, SearchConfig())
        self.assertEqual(cfg.tokens, TokensConfig())
        self.assertEqual(cfg.defaults, DefaultsConfig())
        self.assertEqual(
            cfg.image,
            ImageBackendConfig(
                enabled=True,
                preset=DEFAULT_IMAGE_PRESET,
                output_dir=DEFAULT_MEDIA_OUTPUT_DIR,
                auto_unload_llm=True,
                binary=None,
            ),
        )
        self.assertEqual(
            cfg.mesh3d,
            Mesh3DBackendConfig(
                enabled=True,
                preset=DEFAULT_MESH3D_PRESET,
                output_dir=DEFAULT_MEDIA_OUTPUT_DIR,
                auto_unload_llm=True,
                binary=None,
            ),
        )
        self.assertEqual(
            cfg.audio,
            AudioConfig(
                enabled=True,
                preset=DEFAULT_AUDIO_PRESET,
                steps=None,
                cfg=None,
                auto_unload_llm=True,
                binary=None,
                output_dir=None,
            ),
        )
        self.assertEqual(cfg.warnings, ())

        for instance, attr, val in (
            (cfg, "exists", True),
            (cfg.search, "provider", "brave"),
            (cfg.tokens, "hf_token", "x"),
            (cfg.defaults, "model", "m"),
            (cfg.image, "enabled", False),
            (cfg.mesh3d, "preset", "trellis2-fast"),
            (cfg.audio, "preset", "voxcpm2-f16"),
        ):
            with self.assertRaises(FrozenInstanceError):
                setattr(instance, attr, val)


class TestLoadConfig(unittest.TestCase):
    def test_missing_file_returns_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "does-not-exist.toml"
            cfg = load_config(missing)
            self.assertEqual(cfg.path, missing)
            self.assertFalse(cfg.exists)
            self.assertEqual(cfg.warnings, ())
            self.assertIsNone(cfg.search.provider)
            self.assertEqual(cfg.image.preset, "qwen-image-2.1")
            self.assertEqual(cfg.mesh3d.preset, "trellis2-balanced")
            self.assertEqual(cfg.audio.preset, "voxcpm2")
            self.assertTrue(cfg.audio.enabled)
            self.assertIsNone(cfg.audio.steps)
            self.assertIsNone(cfg.audio.cfg)

    def test_load_full_config_and_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.toml"
            cfg_path.write_text(
                """
[defaults]
model = "qwen-3.6-35b"
backend = "litert"
base_url = "http://localhost:8000/v1"
litert_model = "~/models/gemma.litertlm"
hf_home = "/mnt/models/hf"
models_home = "/mnt/models/zerog"

[search]
provider = "brave"
brave_api_key = "bsa-1234567890abcd"
exa_api_key = ""
tavily_api_key = "tvly-secretkey99"
searxng_url = "http://localhost:8080"

[tokens]
hf_token = "hf_abcdefghijklmnop"
github_token = "ghp_1234567890wxyz"

[image]
enabled = false
preset = "flux-schnell"
output_dir = "out/images"
auto_unload_llm = false
binary = "/usr/local/bin/sd-cli"

[mesh3d]
enabled = true
preset = "trellis2-hq"
output_dir = "out/meshes"
auto_unload_llm = true
binary = "/usr/local/bin/trellis-cli"

[audio]
enabled = false
preset = "voxcpm2-f16"
steps = 16
cfg = 2.5
output_dir = "out/audio"
auto_unload_llm = false
binary = "/usr/local/bin/audiocpp_cli"
""",
                encoding="utf-8",
            )
            os.chmod(cfg_path, 0o600)
            cfg = load_config(cfg_path)
            self.assertTrue(cfg.exists)
            self.assertEqual(cfg.warnings, ())
            self.assertEqual(cfg.defaults.model, "qwen-3.6-35b")
            self.assertEqual(cfg.defaults.backend, "litert")
            self.assertEqual(cfg.defaults.base_url, "http://localhost:8000/v1")
            self.assertEqual(cfg.defaults.litert_model, "~/models/gemma.litertlm")
            self.assertEqual(cfg.defaults.hf_home, "/mnt/models/hf")
            self.assertEqual(cfg.defaults.models_home, "/mnt/models/zerog")
            self.assertEqual(cfg.search.provider, "brave")
            self.assertEqual(cfg.search.brave_api_key, "bsa-1234567890abcd")
            self.assertIsNone(cfg.search.exa_api_key)
            self.assertEqual(cfg.search.tavily_api_key, "tvly-secretkey99")
            self.assertEqual(cfg.search.searxng_url, "http://localhost:8080")
            self.assertEqual(cfg.tokens.hf_token, "hf_abcdefghijklmnop")
            self.assertEqual(cfg.tokens.github_token, "ghp_1234567890wxyz")
            self.assertFalse(cfg.image.enabled)
            self.assertEqual(cfg.image.preset, "flux-schnell")
            self.assertEqual(cfg.image.output_dir, "out/images")
            self.assertFalse(cfg.image.auto_unload_llm)
            self.assertEqual(cfg.image.binary, "/usr/local/bin/sd-cli")
            self.assertTrue(cfg.mesh3d.enabled)
            self.assertEqual(cfg.mesh3d.preset, "trellis2-hq")
            self.assertEqual(cfg.mesh3d.output_dir, "out/meshes")
            self.assertTrue(cfg.mesh3d.auto_unload_llm)
            self.assertEqual(cfg.mesh3d.binary, "/usr/local/bin/trellis-cli")
            self.assertFalse(cfg.audio.enabled)
            self.assertEqual(cfg.audio.preset, "voxcpm2-f16")
            self.assertEqual(cfg.audio.steps, 16)
            self.assertEqual(cfg.audio.cfg, 2.5)
            self.assertEqual(cfg.audio.output_dir, "out/audio")
            self.assertFalse(cfg.audio.auto_unload_llm)
            self.assertEqual(cfg.audio.binary, "/usr/local/bin/audiocpp_cli")

            if os.name == "posix":
                os.chmod(cfg_path, 0o644)
                warn_cfg = load_config(cfg_path)
                self.assertEqual(len(warn_cfg.warnings), 1)
                self.assertIn("0o644", warn_cfg.warnings[0])
                self.assertIn("chmod 600", warn_cfg.warnings[0])

                os.chmod(cfg_path, 0o640)
                warn_group_cfg = load_config(cfg_path)
                self.assertEqual(len(warn_group_cfg.warnings), 1)

    def test_invalid_toml_and_types_raise(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_toml = Path(tmp) / "bad.toml"
            bad_toml.write_text("[search\nprovider = 'brave'\n", encoding="utf-8")
            os.chmod(bad_toml, 0o600)
            with self.assertRaises(tomllib.TOMLDecodeError):
                load_config(bad_toml)

            bad_type = Path(tmp) / "bad_type.toml"
            bad_type.write_text('[image]\nenabled = "yes"\n', encoding="utf-8")
            os.chmod(bad_type, 0o600)
            with self.assertRaises(ValueError):
                load_config(bad_type)

            bad_section = Path(tmp) / "bad_section.toml"
            bad_section.write_text('search = "brave"\n', encoding="utf-8")
            os.chmod(bad_section, 0o600)
            with self.assertRaises(ValueError):
                load_config(bad_section)

            for bad_audio in (
                "[audio]\nsteps = true\n",
                '[audio]\nsteps = "10"\n',
                '[audio]\ncfg = "high"\n',
                "[audio]\ncfg = false\n",
            ):
                bad_audio_path = Path(tmp) / "bad_audio.toml"
                bad_audio_path.write_text(bad_audio, encoding="utf-8")
                os.chmod(bad_audio_path, 0o600)
                with self.assertRaises(ValueError):
                    load_config(bad_audio_path)

            with self.assertRaises(ValueError):
                load_config(Path(tmp))


class TestPrecedenceAndTokens(unittest.TestCase):
    def test_resolve_value_precedence(self) -> None:
        with patch.dict(os.environ, {"PRIMARY": "from-env", "FALLBACK": "fb"}, clear=True):
            self.assertEqual(
                resolve_value("from-cli", ("PRIMARY", "FALLBACK"), "from-cfg", "from-def"),
                "from-cli",
            )
            self.assertEqual(
                resolve_value(None, ("PRIMARY", "FALLBACK"), "from-cfg", "from-def"),
                "from-env",
            )
            self.assertEqual(
                resolve_value("  ", ("MISSING", "FALLBACK"), "from-cfg", "from-def"),
                "fb",
            )
            self.assertEqual(
                resolve_value(None, ("MISSING",), "from-cfg", "from-def"),
                "from-cfg",
            )
            self.assertEqual(
                resolve_value(None, ("MISSING",), "", "from-def"),
                "from-def",
            )
            self.assertIsNone(resolve_value(None, ("MISSING",), None))

        # False and 0 are valid explicit CLI/config values.
        with patch.dict(os.environ, {}, clear=True):
            self.assertIs(resolve_value(False, ("FLAG",), True, True), False)
            self.assertEqual(resolve_value(0, ("COUNT",), 5, 10), 0)

    def test_apply_token_env_defaults_does_not_overwrite_env(self) -> None:
        cfg = ZerogConfig(
            path=Path("/tmp/config.toml"),
            exists=True,
            tokens=TokensConfig(hf_token="hf_from_cfg", github_token="ghp_from_cfg"),
            defaults=DefaultsConfig(hf_home="~/hf_from_cfg", models_home="~/zerog_from_cfg"),
        )
        with patch.dict(os.environ, {"HF_TOKEN": "hf_from_env", "PATH": "/usr/bin"}, clear=True):
            env = apply_token_env_defaults(cfg)
            self.assertEqual(env["HF_TOKEN"], "hf_from_env")
            self.assertEqual(env["GITHUB_TOKEN"], "ghp_from_cfg")
            self.assertEqual(env["HF_HOME"], str(Path("~/hf_from_cfg").expanduser()))
            self.assertEqual(env["ZEROG_MODELS_HOME"], str(Path("~/zerog_from_cfg").expanduser()))
            self.assertEqual(env["PATH"], "/usr/bin")
            # Does not mutate os.environ
            self.assertNotIn("GITHUB_TOKEN", os.environ)
            self.assertNotIn("HF_HOME", os.environ)
            self.assertNotIn("ZEROG_MODELS_HOME", os.environ)

        with patch.dict(
            os.environ,
            {"HF_HOME": "/env/hf", "ZEROG_MODELS_HOME": "/env/zerog"},
            clear=True,
        ):
            env_existing = apply_token_env_defaults(cfg)
            self.assertEqual(env_existing["HF_HOME"], "/env/hf")
            self.assertEqual(env_existing["ZEROG_MODELS_HOME"], "/env/zerog")


class TestInitAndFormatting(unittest.TestCase):
    def test_init_config_file_creates_600_template_and_guards_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "nested" / "zerog" / "config.toml"
            created = init_config_file(target)
            self.assertEqual(created, target)
            self.assertTrue(target.is_file())
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o600)

            loaded = load_config(target)
            self.assertTrue(loaded.exists)
            self.assertEqual(loaded.warnings, ())

            with self.assertRaises(FileExistsError):
                init_config_file(target, force=False)

            if os.name == "posix":
                os.chmod(target, 0o644)
            target.write_text("custom = true\n", encoding="utf-8")
            init_config_file(target, force=True)
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o600)
            content = target.read_text(encoding="utf-8")
            self.assertIn("[search]", content)
            self.assertIn("hf_home", content)
            self.assertIn("models_home", content)
            self.assertIn("[audio]", content)
            self.assertIn("voxcpm2", content)

    def test_mask_secret_and_format_summary(self) -> None:
        self.assertEqual(mask_secret(None), "(not set)")
        self.assertEqual(mask_secret("   "), "(not set)")
        self.assertEqual(mask_secret("short"), "***")
        self.assertEqual(mask_secret("12345678"), "***")
        self.assertEqual(mask_secret("sk-1234567890abcd"), "sk-...abcd")

        cfg = ZerogConfig(
            path=Path("/home/user/.config/zerog/config.toml"),
            exists=True,
            search=SearchConfig(
                provider="brave",
                brave_api_key="sk-secretbrave1234",
                exa_api_key="tiny",
            ),
            tokens=TokensConfig(hf_token="hf_1234567890wxyz"),
            defaults=DefaultsConfig(
                model="google-gemma-4-26b-a4b",
                hf_home="/data/hf",
                models_home="/data/zerog-models",
            ),
            audio=AudioConfig(
                enabled=True,
                preset="voxcpm2-f16",
                steps=12,
                cfg=2.2,
                output_dir="out/audio",
            ),
            warnings=("Config file has permissive mode 0o644",),
        )
        with patch.dict(os.environ, {"GITHUB_TOKEN": "ghp_envsecret9876"}, clear=True):
            summary = format_config_summary(cfg)

        self.assertIn("/home/user/.config/zerog/config.toml", summary)
        self.assertIn("Status: loaded", summary)
        self.assertIn("permissive mode 0o644", summary)
        self.assertIn("sk-...1234", summary)
        self.assertIn("***", summary)
        self.assertIn("hf_...wxyz", summary)
        self.assertIn("ghp...9876 [env:GITHUB_TOKEN]", summary)
        self.assertIn("google-gemma-4-26b-a4b [config.toml]", summary)
        self.assertIn("hf_home: /data/hf [config.toml]", summary)
        self.assertIn("models_home: /data/zerog-models [config.toml]", summary)
        self.assertIn("[audio]", summary)
        self.assertIn("preset: voxcpm2-f16 [config.toml]", summary)
        self.assertIn("steps: 12 [config.toml]", summary)
        self.assertIn("cfg: 2.2 [config.toml]", summary)
        self.assertIn("output_dir: out/audio [config.toml]", summary)
        self.assertNotIn("sk-secretbrave1234", summary)
        self.assertNotIn("hf_1234567890wxyz", summary)
        self.assertNotIn("ghp_envsecret9876", summary)
        self.assertNotIn("tiny", summary)

        missing_cfg = ZerogConfig(path=Path("/tmp/missing.toml"), exists=False)
        with patch.dict(os.environ, {}, clear=True):
            missing_summary = format_config_summary(missing_cfg)
        self.assertIn("Status: not found (using defaults)", missing_summary)
        self.assertNotIn("[config.toml]", missing_summary)


if __name__ == "__main__":
    unittest.main()
