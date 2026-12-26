#!/usr/bin/env python3
"""Připravuje, převzorkovává a segmentuje vstupní audio."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import subprocess
import os
from pathlib import Path


TARGET_SR = 16_000


@dataclass
class AudioSegment:
    index: int
    start_sec: float
    end_sec: float
    audio: np.ndarray

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)


# Původní implementace pomocí SciPy (polyfazní resamplování)
# def require_resample():
#     try:
#         from scipy import signal
#     except ImportError as exc:
#         raise RuntimeError("Pro resampling chybí balíček scipy.") from exc
#     return signal
#
# def resample_audio(audio: np.ndarray, source_sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
#     if source_sr == target_sr:
#         return audio.astype(np.float32, copy=False)
#     signal = require_resample()
#     gcd = np.gcd(source_sr, target_sr)
#     up = target_sr // gcd
#     down = source_sr // gcd
#     return signal.resample_poly(audio, up, down).astype(np.float32, copy=False)


def resample_file(input_file: Path, output_file: Path) -> None:
    """
    Provede resamplování audio souboru na 16kHz mono pomocí FFmpeg.
    """
    try:
        subprocess.run(
#            [
#                "ffmpeg",
#                "-y",
#                "-i",
#                str(input_file),
#                "-af",
#                "loudnorm=I=-16:TP=-1.0:LRA=7,"
#                "afftdn=nf=-20,"
#                "highpass=f=200,"
#                "lowpass=f=3800,"
#                "equalizer=f=1000:t=q:w=1:g=3",
#                "-ac",
#                "1",
#                "-ar",
#                str(TARGET_SR),
#                str(output_file),
#            ],
            [
                "ffmpeg",
                "-y",
                "-i",
                str(input_file),
                "-ac",
                "1",
                "-ar",
                str(TARGET_SR),
                str(output_file),
            ],

            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        raise RuntimeError(f"Chyba při resamplování pomocí FFmpeg (je nainstalován?): {exc}") from exc

def needs_resample(input_file: Path, output_file: Path) -> bool:
    if not output_file.exists():
        return True
    return input_file.stat().st_mtime_ns > output_file.stat().st_mtime_ns


def split_long_interval(start: float, end: float, max_seconds: float) -> list[tuple[float, float]]:
    if max_seconds <= 0 or end - start <= max_seconds:
        return [(start, end)]
    intervals = []
    current = start
    while current < end:
        next_end = min(end, current + max_seconds)
        intervals.append((current, next_end))
        current = next_end
    return intervals


def fixed_segments(audio: np.ndarray, max_seconds: float) -> list[tuple[float, float]]:
    duration = len(audio) / TARGET_SR
    return split_long_interval(0.0, duration, max_seconds)


@lru_cache(maxsize=2)
def load_silero_model(onnx: bool):
    try:
        from silero_vad import load_silero_vad
    except ImportError as exc:
        raise RuntimeError(
            "Segmentace silero_vad potrebuje balicek silero-vad."
        ) from exc
    return load_silero_vad(onnx=onnx)

def silero_vad_intervals(audio: np.ndarray, config: dict) -> list[tuple[float, float]]:
    """Najde oblasti řeči pomocí předtrénovaného modelu Silero VAD."""
    try:
        import torch
        from silero_vad import get_speech_timestamps
    except ImportError as exc:
        raise RuntimeError(
            "Segmentace silero_vad potrebuje balicek silero-vad a torch."
        ) from exc

    model = load_silero_model(bool(config.get("onnx", False)))
    timestamps = get_speech_timestamps(
        torch.from_numpy(audio),
        model,
        sampling_rate=TARGET_SR,
        threshold=float(config.get("threshold", 0.5)),
        min_speech_duration_ms=int(config.get("min_speech_duration_ms", 250)),
        min_silence_duration_ms=int(config.get("min_silence_duration_ms", 100)),
        speech_pad_ms=int(config.get("speech_pad_ms", 300)),
    )
    return [
        (float(item["start"]) / TARGET_SR, float(item["end"]) / TARGET_SR)
        for item in timestamps
    ]

def build_segments(
    audio_path: str | None,
    sampling_rate: int,
    config: dict,
    audio: np.ndarray | None = None,
) -> list[AudioSegment]:
    input_path = Path(audio_path) if audio_path and Path(audio_path).exists() else None

    if input_path is not None:
        converted_dir = Path(config.get("converted_dir", input_path.parent.parent / "converted"))
        output_path = converted_dir / f"{input_path.stem}_16k{input_path.suffix}"

        if needs_resample(input_path, output_path):
            converted_dir.mkdir(parents=True, exist_ok=True)
            if output_path.exists():
                print(f"Converted audio is older than source, regenerating: {output_path}")
            resample_file(input_path, output_path)

        try:
            import soundfile as sf
        except ImportError:
            raise RuntimeError("Pro nacitani resamplovaneho audia je potreba balicek soundfile.")

        audio_16k, sr = sf.read(output_path)
        if sr != TARGET_SR:
            raise RuntimeError(f"Resamplovany soubor ma spatny sampling rate: {sr} misto {TARGET_SR}")
    else:
        if audio is None:
            raise ValueError("Segmentace potrebuje audio_path nebo audio pole.")
        audio_16k = np.asarray(audio)
        if audio_16k.ndim > 1:
            audio_16k = audio_16k.mean(axis=1)
        audio_16k = audio_16k.astype(np.float32, copy=False)
        if sampling_rate != TARGET_SR:
            try:
                from scipy import signal
            except ImportError as exc:
                raise RuntimeError("Pro resampling audio pole je potreba balicek scipy.") from exc
            gcd = np.gcd(int(sampling_rate), TARGET_SR)
            audio_16k = signal.resample_poly(
                audio_16k,
                TARGET_SR // gcd,
                int(sampling_rate) // gcd,
            ).astype(np.float32, copy=False)

    if audio_16k.ndim > 1:
        audio_16k = audio_16k.mean(axis=1)
    audio_16k = audio_16k.astype(np.float32, copy=False)
    enabled = bool(config.get("enabled", False))
    method = config.get("method", "none")
    max_seconds = float(config.get("max_segment_seconds", 30))

    if not enabled or method == "none":
        intervals = fixed_segments(audio_16k, max_seconds) if max_seconds else [(0.0, len(audio_16k) / TARGET_SR)]
    elif method == "fixed":
        intervals = fixed_segments(audio_16k, max_seconds)
    elif method == "silero_vad":
        intervals = []
        for start, end in silero_vad_intervals(audio_16k, config):
            intervals.extend(split_long_interval(start, end, max_seconds))
    else:
        raise ValueError(f"Neznámá segmentační metoda: {method}")

    segments = []
    for index, (start, end) in enumerate(intervals):
        start_i = max(0, int(round(start * TARGET_SR)))
        end_i = min(len(audio_16k), int(round(end * TARGET_SR)))
        if end_i <= start_i:
            continue
        segments.append(
            AudioSegment(
                index=index,
                start_sec=start_i / TARGET_SR,
                end_sec=end_i / TARGET_SR,
                audio=audio_16k[start_i:end_i],
            )
        )
    if not segments and len(audio_16k):
        segments.append(AudioSegment(0, 0.0, len(audio_16k) / TARGET_SR, audio_16k))
    return segments

