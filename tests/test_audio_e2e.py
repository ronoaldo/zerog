"""Real local Vulkan GPU end-to-end tests for audio.cpp (VoxCPM2).

Disabled by default so the regular unit test suite stays fast and offline-safe.
Enable with:

    ZEROG_RUN_AUDIO_E2E=1 PYTHONPATH=src python3 -m unittest tests.test_audio_e2e -v

Optional environment variables:
- ``ZEROG_E2E_AUDIO_OUT_DIR``: directory for generated WAV outputs
  (defaults to the conversation scratch directory, never ``/tmp``).
- ``ZEROG_E2E_REF_AUDIO``: reference WAV for cloning tests (falls back to the
  Voice Design WAV generated in ``test_e2e_voice_design_npc_ptbr``).
- ``ZEROG_E2E_REF_TEXT``: transcript matching ``ZEROG_E2E_REF_AUDIO`` for
  continuation/ultimate cloning (falls back to the Voice Design text when using
  the generated Voice Design WAV).
- ``ZEROG_E2E_AUDIO_PRESET``: preset override (defaults to ``voxcpm2``).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import struct
import unittest
import wave

from zerog.config import apply_token_env_defaults, load_config
from zerog.media import run_audio_generation

REPO_ROOT = Path(__file__).resolve().parent.parent


def _default_out_dir() -> Path:
    xdg_cache = (os.environ.get("XDG_CACHE_HOME") or "").strip()
    cache_root = Path(xdg_cache).expanduser() if xdg_cache else Path.home() / ".cache"
    return cache_root / "zerog" / "e2e_audio"


DEFAULT_OUT_DIR = _default_out_dir()
NPC_TEXT = "Olá aventureiro! Seja bem-vindo ao nosso reino."
NPC_CONTROL = (
    "Middle-aged male fantasy RPG guard, warm deep voice, "
    "calm unhurried pace, welcoming tone"
)
CONTINUATION_TEXT = "A taverna fica logo após a ponte de pedra."


def _read_pcm_wav_samples(path: Path) -> tuple[int, int, int, list[float]]:
    """Read a PCM WAV file and return (sample_rate, channels, n_frames, normalized_samples)."""
    with wave.open(str(path), "rb") as wf:
        sample_rate = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 1:
        samples = [(b - 128) / 128.0 for b in raw]
    elif sampwidth == 2:
        count = len(raw) // 2
        ints = struct.unpack(f"<{count}h", raw)
        samples = [v / 32768.0 for v in ints]
    elif sampwidth == 3:
        samples = []
        for i in range(0, len(raw), 3):
            chunk = raw[i : i + 3]
            val = int.from_bytes(chunk, byteorder="little", signed=True)
            samples.append(val / 8388608.0)
    elif sampwidth == 4:
        count = len(raw) // 4
        ints = struct.unpack(f"<{count}i", raw)
        samples = [v / 2147483648.0 for v in ints]
    else:
        raise AssertionError(f"Unsupported WAV sample width: {sampwidth} bytes in {path}")

    return sample_rate, channels, n_frames, samples


@unittest.skipUnless(
    os.environ.get("ZEROG_RUN_AUDIO_E2E") == "1",
    "Set ZEROG_RUN_AUDIO_E2E=1 to run real local Vulkan GPU audio.cpp E2E tests.",
)
class TestAudioE2E(unittest.TestCase):
    out_dir: Path
    preset: str
    run_env: dict[str, str]
    base_url: str | None
    _voice_design_wav: Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        raw_out = os.environ.get("ZEROG_E2E_AUDIO_OUT_DIR", "").strip()
        cls.out_dir = Path(raw_out).expanduser() if raw_out else DEFAULT_OUT_DIR
        cls.out_dir.mkdir(parents=True, exist_ok=True)
        cls.preset = os.environ.get("ZEROG_E2E_AUDIO_PRESET", "voxcpm2").strip() or "voxcpm2"
        cfg = load_config()
        cls.run_env = apply_token_env_defaults(cfg)
        cls.base_url = os.environ.get("ZEROG_BASE_URL") or cfg.defaults.base_url

    def _validate_wav(
        self,
        wav_path: Path,
        label: str,
        elapsed_s: float,
        *,
        expected_sample_rate: int = 48000,
    ) -> dict[str, float | int]:
        self.assertTrue(wav_path.is_file(), f"{label}: missing WAV output {wav_path}")
        size_bytes = wav_path.stat().st_size
        self.assertGreater(size_bytes, 44, f"{label}: WAV file too small ({size_bytes} bytes)")

        sample_rate, channels, n_frames, samples = _read_pcm_wav_samples(wav_path)
        self.assertGreaterEqual(sample_rate, 16000, f"{label}: invalid sample rate {sample_rate}")
        self.assertEqual(
            sample_rate,
            expected_sample_rate,
            f"{label}: expected {expected_sample_rate} Hz for VoxCPM2, got {sample_rate} Hz",
        )
        self.assertGreaterEqual(channels, 1, f"{label}: invalid channel count {channels}")
        self.assertGreater(len(samples), 0, f"{label}: WAV contains no audio samples")

        duration_s = n_frames / float(sample_rate)
        self.assertGreaterEqual(
            duration_s,
            1.0,
            f"{label}: audio too short ({duration_s:.3f}s < 1.0s)",
        )

        sum_sq = 0.0
        peak = 0.0
        for s in samples:
            self.assertTrue(math.isfinite(s), f"{label}: found non-finite sample ({s})")
            abs_s = abs(s)
            if abs_s > peak:
                peak = abs_s
            sum_sq += s * s

        rms = math.sqrt(sum_sq / len(samples))
        self.assertGreater(rms, 0.005, f"{label}: audio appears silent (rms={rms:.6f})")
        self.assertLessEqual(peak, 1.0, f"{label}: audio clipped above 1.0 (peak={peak:.6f})")

        rtf = elapsed_s / duration_s if duration_s > 0 else float("inf")
        print(
            f"[E2E {label}] path={wav_path} sr={sample_rate}Hz ch={channels} "
            f"audio={duration_s:.2f}s wall={elapsed_s:.2f}s rtf={rtf:.2f}x "
            f"rms={rms:.4f} peak={peak:.4f} bytes={size_bytes}"
        )
        return {
            "sample_rate": sample_rate,
            "channels": channels,
            "duration_s": duration_s,
            "elapsed_s": elapsed_s,
            "rtf": rtf,
            "rms": rms,
            "peak": peak,
        }

    def _ensure_voice_design_wav(self) -> Path:
        cls = type(self)
        out_path = self.out_dir / "02_voice_design_npc_ptbr.wav"
        if cls._voice_design_wav is not None and cls._voice_design_wav.is_file():
            return cls._voice_design_wav

        result = run_audio_generation(
            NPC_TEXT,
            out_path,
            preset=self.preset,
            control=NPC_CONTROL,
            base_url=self.base_url,
            auto_unload_llm=True,
            cwd=REPO_ROOT,
            env=self.run_env,
        )
        self.assertTrue(result.ok, f"Voice Design generation failed: {result.message}")
        self._validate_wav(out_path, "voice_design_npc_ptbr", result.duration_s)
        cls._voice_design_wav = out_path
        return out_path

    def _resolve_ref_audio(self) -> tuple[Path, str]:
        env_ref = os.environ.get("ZEROG_E2E_REF_AUDIO", "").strip()
        env_ref_text = os.environ.get("ZEROG_E2E_REF_TEXT", "").strip()
        if env_ref:
            ref_path = Path(env_ref).expanduser()
            self.assertTrue(
                ref_path.is_file(),
                f"ZEROG_E2E_REF_AUDIO does not exist: {ref_path}",
            )
            return ref_path, env_ref_text
        return self._ensure_voice_design_wav(), NPC_TEXT

    def test_e2e_plain_tts_ptbr(self) -> None:
        out_path = self.out_dir / "01_plain_tts_ptbr.wav"
        result = run_audio_generation(
            NPC_TEXT,
            out_path,
            preset=self.preset,
            base_url=self.base_url,
            auto_unload_llm=True,
            cwd=REPO_ROOT,
            env=self.run_env,
        )
        self.assertTrue(result.ok, f"Plain TTS failed: {result.message}")
        self._validate_wav(out_path, "plain_tts_ptbr", result.duration_s)

    def test_e2e_voice_design_npc_ptbr(self) -> None:
        wav_path = self._ensure_voice_design_wav()
        self.assertTrue(wav_path.is_file())

    def test_e2e_controllable_voice_cloning(self) -> None:
        ref_audio, _ = self._resolve_ref_audio()
        out_path = self.out_dir / "03_controllable_voice_cloning.wav"
        result = run_audio_generation(
            NPC_TEXT,
            out_path,
            preset=self.preset,
            control="warm, calm, welcoming voice, unhurried pace",
            ref_audio=ref_audio,
            base_url=self.base_url,
            auto_unload_llm=True,
            cwd=REPO_ROOT,
            env=self.run_env,
        )
        self.assertTrue(result.ok, f"Controllable voice cloning failed: {result.message}")
        self._validate_wav(out_path, "controllable_voice_cloning", result.duration_s)

    def test_e2e_continuation_voice_cloning(self) -> None:
        ref_audio, ref_text = self._resolve_ref_audio()
        if not ref_text:
            self.fail(
                "ZEROG_E2E_REF_AUDIO was provided without ZEROG_E2E_REF_TEXT; "
                "continuation voice cloning requires a matching reference transcript."
            )
        out_path = self.out_dir / "04_continuation_voice_cloning.wav"
        result = run_audio_generation(
            CONTINUATION_TEXT,
            out_path,
            preset=self.preset,
            ref_audio=ref_audio,
            ref_text=ref_text,
            base_url=self.base_url,
            auto_unload_llm=True,
            cwd=REPO_ROOT,
            env=self.run_env,
        )
        self.assertTrue(result.ok, f"Continuation voice cloning failed: {result.message}")
        self._validate_wav(out_path, "continuation_voice_cloning", result.duration_s)


if __name__ == "__main__":
    unittest.main()
