#!/usr/bin/env python3
"""Jednorázový preprocessing vstupního audia pro ASR."""

from __future__ import annotations

import os
import subprocess
import tempfile


def preprocess_audio(input_path: str) -> str:
    """Vytvoří dočasný mono/16kHz PCM WAV bez dalších audio filtrů."""
    fd, output_path = tempfile.mkstemp(prefix="my_asr_preprocessed_", suffix=".wav")
    os.close(fd)

    command = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-i",
        input_path,
        "-af",
        'afftdn,loudnorm=I=-16:TP=-1.5:LRA=11',
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        output_path,
    ]
    try:
        subprocess.run(command, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        try:
            os.unlink(output_path)
        except FileNotFoundError:
            pass
        raise RuntimeError(f"Preprocessing audia přes FFmpeg selhal: {exc}") from exc

    return output_path
