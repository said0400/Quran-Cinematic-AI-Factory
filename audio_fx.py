"""Light stylistic processing of the recited audio: gentle tail-reducing gate + pitch shift (same duration).

A shift of a few semitones changes the voice colour while keeping the length, so the word timestamps of the
source stay valid (the result is checked against the original length). The gate only lowers the tails between
words; real reverb removal needs a machine-learning model and is not attempted here.
Disabled unless RECITATION_FX_LICENSE_CONFIRMED=true (the operator confirms the recitation licence allows editing).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from video_engine import VideoError, media_duration, run_checked

SAMPLE_RATE = 48000
MAX_SEMITONES = 5.0
DURATION_TOLERANCE = 0.12          # seconds
DEREVERB_PRESETS = {
    "off": "",
    "light": "agate=threshold=0.012:ratio=2:attack=10:release=300:range=0.35",
    "medium": "agate=threshold=0.02:ratio=3:attack=8:release=200:range=0.25",
}


def _flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def fx_settings_from_env() -> tuple[dict[str, Any] | None, str]:
    """(settings or None, reason). Invalid values fail loudly; a missing confirmation just disables the effect."""
    mode = os.getenv("RECITATION_FX", "").strip().lower() or "on"
    if mode not in {"on", "off"}:
        raise VideoError("RECITATION_FX يجب أن يكون on أو off.")
    if mode == "off":
        return None, "معطل: RECITATION_FX=off"
    if not _flag("RECITATION_FX_LICENSE_CONFIRMED"):
        return None, "معطل: أكد أن ترخيص التلاوة يسمح بتعديل الصوت عبر RECITATION_FX_LICENSE_CONFIRMED=true"
    raw = os.getenv("RECITATION_PITCH_SEMITONES", "").strip() or "-3"
    try:
        semitones = float(raw)
    except ValueError:
        raise VideoError("RECITATION_PITCH_SEMITONES يجب أن يكون رقمًا.") from None
    if abs(semitones) > MAX_SEMITONES:
        raise VideoError(f"RECITATION_PITCH_SEMITONES خارج المجال ±{MAX_SEMITONES:g}.")
    dereverb = os.getenv("RECITATION_DEREVERB", "").strip().lower() or "light"
    if dereverb not in DEREVERB_PRESETS:
        raise VideoError("RECITATION_DEREVERB يجب أن يكون off أو light أو medium.")
    return {"semitones": semitones, "dereverb": dereverb}, "مفعّل"


def build_filter(semitones: float, dereverb: str) -> str:
    parts = [f"aresample={SAMPLE_RATE}", "highpass=f=70"]
    if DEREVERB_PRESETS[dereverb]:
        parts.append(DEREVERB_PRESETS[dereverb])
    if abs(semitones) > 1e-6:
        factor = 2 ** (semitones / 12)
        parts += [f"asetrate={int(round(SAMPLE_RATE * factor))}", f"aresample={SAMPLE_RATE}", f"atempo={1 / factor:.6f}"]
    parts.append("alimiter=limit=0.95")
    return ",".join(parts)


def process_recitation_clip(source: Path, destination: Path, semitones: float,
                            dereverb: str = "light") -> tuple[Path, dict[str, Any]]:
    """Returns (WAV path, report). WAV is used on purpose: MP3 encoder delay would shift the word timings."""
    if abs(semitones) > MAX_SEMITONES or dereverb not in DEREVERB_PRESETS:
        raise VideoError("إعدادات معالجة التلاوة غير صالحة.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    before = media_duration(source)
    run_checked(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source), "-vn",
                 "-af", build_filter(semitones, dereverb), "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le",
                 str(destination)], timeout=300)
    after = media_duration(destination)
    if abs(after - before) > DURATION_TOLERANCE:
        destination.unlink(missing_ok=True)
        raise VideoError(f"غيّرت المعالجة مدة التلاوة ({before:.3f}s → {after:.3f}s)؛ رُفضت حفاظًا على التوقيتات.")
    return destination, {"semitones": semitones, "dereverb": dereverb,
                         "seconds_before": round(before, 3), "seconds_after": round(after, 3)}


if __name__ == "__main__":
    import tempfile
    import unittest
    from unittest.mock import patch

    class AudioFxTests(unittest.TestCase):
        def test_filter_chain(self):
            chain = build_filter(-3.0, "light")
            for part in ("agate", "asetrate=40363", "atempo=1.189207", "highpass"):
                self.assertIn(part, chain)
            self.assertNotIn("asetrate", build_filter(0, "off"))
            self.assertNotIn("agate", build_filter(2, "off"))

        def test_processing_keeps_the_duration_and_writes_wav(self):
            with tempfile.TemporaryDirectory() as temp:
                source = Path(temp) / "in.wav"
                run_checked(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
                             "-i", "sine=frequency=220:duration=3", "-ar", "44100", str(source)])
                for semitones in (-3.5, 3.0):
                    out, report = process_recitation_clip(source, Path(temp) / "fx" / f"o{semitones}.wav", semitones, "medium")
                    self.assertEqual(out.suffix, ".wav")
                    self.assertLess(abs(report["seconds_after"] - report["seconds_before"]), 0.05)
                with self.assertRaises(VideoError):
                    process_recitation_clip(source, Path(temp) / "bad.wav", 9.0)

        def test_settings_need_explicit_license_confirmation_and_valid_values(self):
            base = {"RECITATION_FX": "", "RECITATION_FX_LICENSE_CONFIRMED": "", "RECITATION_PITCH_SEMITONES": "",
                    "RECITATION_DEREVERB": ""}
            with patch.dict(os.environ, base):
                self.assertIsNone(fx_settings_from_env()[0])
            with patch.dict(os.environ, {**base, "RECITATION_FX_LICENSE_CONFIRMED": "true"}):
                self.assertEqual(fx_settings_from_env()[0], {"semitones": -3.0, "dereverb": "light"})
            with patch.dict(os.environ, {**base, "RECITATION_FX": "off", "RECITATION_FX_LICENSE_CONFIRMED": "true"}):
                self.assertIsNone(fx_settings_from_env()[0])
            for bad in ({"RECITATION_PITCH_SEMITONES": "9"}, {"RECITATION_PITCH_SEMITONES": "x"},
                        {"RECITATION_DEREVERB": "max"}, {"RECITATION_FX": "maybe"}):
                with patch.dict(os.environ, {**base, "RECITATION_FX_LICENSE_CONFIRMED": "true", **bad}):
                    with self.assertRaises(VideoError, msg=str(bad)):
                        fx_settings_from_env()

    unittest.main()
