#!/usr/bin/env python3
"""Interní dělení dlouhého audia pro paměťově omezené ASR modely."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import soundfile as sf
from faster_whisper.vad import VadOptions, get_speech_timestamps


TARGET_SAMPLE_RATE = 16_000
DEFAULT_MAX_SEGMENT_SECONDS = 60.0


@dataclass(frozen=True)
class AudioChunk:
    """Část celého audia s časem vůči původnímu souboru."""

    start_sec: float
    end_sec: float
    samples: np.ndarray


def _fixed_chunks(
    audio: np.ndarray,
    sample_rate: int,
    max_segment_seconds: float,
) -> Iterator[AudioChunk]:
    """Fallbackové dělení na souvislé bloky s omezenou délkou."""
    max_samples = max(1, int(round(max_segment_seconds * sample_rate)))
    for start_sample in range(0, len(audio), max_samples):
        end_sample = min(len(audio), start_sample + max_samples)
        yield AudioChunk(
            start_sec=start_sample / sample_rate,
            end_sec=end_sample / sample_rate,
            samples=audio[start_sample:end_sample],
        )


def merge_speech_timestamps(
    speech_timestamps: list[dict[str, int]],
    sample_rate: int,
    max_seconds: float,
    max_gap_seconds: float,
    min_seconds: float = 1.0,
    short_max_gap_seconds: float | None = None,
) -> list[dict[str, int]]:
    """Spojí sousední VAD úseky do delších celků.

    Úseky se spojují postupně, dokud by spojený celek nepřesáhl max_seconds;
    přes pauzu delší než max_gap_seconds se nespojuje (dlouhé ticho uvnitř
    úseku zvyšuje riziko halucinací Whisperu). Celek kratší než min_seconds
    se nakonec připojí k bližšímu sousedovi, pokud ho od něj nedělí pauza
    delší než short_max_gap_seconds (výchozí max_gap_seconds), i za cenu
    překročení max_seconds. Jednotlivý VAD úsek delší než max_seconds se nedělí.
    """
    max_len = max_seconds * sample_rate
    max_gap = max_gap_seconds * sample_rate
    min_len = min_seconds * sample_rate
    short_max_gap = (
        max_gap if short_max_gap_seconds is None else short_max_gap_seconds * sample_rate
    )

    groups: list[dict[str, int]] = []
    for item in speech_timestamps:
        current = groups[-1] if groups else None
        if (
            current is not None
            and item["start"] - current["end"] <= max_gap
            and item["end"] - current["start"] <= max_len
        ):
            current["end"] = item["end"]
        else:
            groups.append({"start": item["start"], "end": item["end"]})

    merged: list[dict[str, int]] = []
    index = 0
    while index < len(groups):
        group = dict(groups[index])
        index += 1
        if group["end"] - group["start"] >= min_len:
            merged.append(group)
            continue
        gap_prev = group["start"] - merged[-1]["end"] if merged else None
        gap_next = groups[index]["start"] - group["end"] if index < len(groups) else None
        use_prev = gap_prev is not None and gap_prev <= short_max_gap
        use_next = gap_next is not None and gap_next <= short_max_gap
        if use_prev and use_next:
            use_prev = gap_prev <= gap_next
            use_next = not use_prev
        if use_prev:
            merged[-1]["end"] = group["end"]
        elif use_next:
            groups[index] = {"start": group["start"], "end": groups[index]["end"]}
        else:
            merged.append(group)
    return merged


def iter_speech_chunks(
    audio_file: str,
    *,
    max_segment_seconds: float = DEFAULT_MAX_SEGMENT_SECONDS,
    threshold: float = 0.5,
    min_speech_duration_ms: int = 250,
    min_silence_duration_ms: int = 300,
    speech_pad_ms: int = 500,
    merge_max_seconds: float | None = None,
    merge_max_gap_seconds: float = 2.0,
    merge_min_seconds: float = 1.0,
    merge_short_max_gap_seconds: float | None = None,
) -> Iterator[AudioChunk]:
    """Vrátí Silero-VAD úseky audia s globálními časovými offsety.

    Audio je už předem převedené na mono/16 kHz v workeru. VAD slouží pouze
    jako ochrana proti příliš dlouhému vstupu do modelu; segmenty se po
    zpracování znovu skládají do časové osy původního souboru.

    Při zadaném merge_max_seconds se sousední úseky spojí funkcí
    merge_speech_timestamps(); spojený úsek obsahuje i pauzy mezi nimi.
    """
    if max_segment_seconds <= 0:
        raise ValueError("max_segment_seconds musí být kladné")

    audio, sample_rate = sf.read(audio_file, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1, dtype=np.float32)
    audio = np.asarray(audio, dtype=np.float32)
    if sample_rate != TARGET_SAMPLE_RATE:
        raise ValueError(
            f"Interní VAD očekává {TARGET_SAMPLE_RATE} Hz, ale audio má {sample_rate} Hz"
        )
    if not len(audio):
        return

    vad_options = VadOptions(
        threshold=threshold,
        min_speech_duration_ms=min_speech_duration_ms,
        max_speech_duration_s=max_segment_seconds,
        min_silence_duration_ms=min_silence_duration_ms,
        speech_pad_ms=speech_pad_ms,
    )
    speech_timestamps = get_speech_timestamps(audio, vad_options=vad_options)

    if not speech_timestamps:
        yield from _fixed_chunks(audio, sample_rate, max_segment_seconds)
        return

    if merge_max_seconds is not None:
        speech_timestamps = merge_speech_timestamps(
            speech_timestamps,
            sample_rate,
            merge_max_seconds,
            merge_max_gap_seconds,
            min_seconds=merge_min_seconds,
            short_max_gap_seconds=merge_short_max_gap_seconds,
        )

    for item in speech_timestamps:
        start_sample = max(0, int(item["start"]))
        end_sample = min(len(audio), int(item["end"]))
        if end_sample <= start_sample:
            continue
        yield AudioChunk(
            start_sec=start_sample / sample_rate,
            end_sec=end_sample / sample_rate,
            samples=audio[start_sample:end_sample],
        )
