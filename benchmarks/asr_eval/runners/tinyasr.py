#!/usr/bin/env python3
"""Runner pro TinyASR persistentní C wrapper."""

from __future__ import annotations

import atexit
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


class TinyASRRunner:
    """Lokální TinyASR runner, který načte model pouze jednou."""

    def __init__(self, config: dict[str, Any]):
        self.binary_path = Path(config["binary_path"])
        self.model_path = Path(config["model_path"])
        self.vad_path = Path(config["vad_path"])
        self.language = str(config.get("language", "cs"))
        self.beam_size = int(config.get("beam_size", 4))
        self.threads = int(config.get("threads", 4))

        for path in (self.binary_path, self.model_path, self.vad_path):
            if not path.is_file():
                raise FileNotFoundError(f"TinyASR soubor nenalezen: {path}")

        self.process = subprocess.Popen(
            [
                str(self.binary_path),
                str(self.model_path),
                str(self.vad_path),
                self.language,
                str(self.beam_size),
                str(self.threads),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        atexit.register(self.close)
        print(
            "TinyASR:",
            f"binary={self.binary_path}",
            f"model={self.model_path}",
            f"language={self.language}",
            f"beam={self.beam_size}",
            f"threads={self.threads}",
        )

    def transcribe(self, audio_16k, sampling_rate: int = 16000, **_) -> str:
        if sampling_rate != 16000:
            raise ValueError("tinyasr runner očekává audio se vzorkováním 16000 Hz.")

        import soundfile as sf

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_path = Path(temp_file.name)
        try:
            sf.write(temp_path, np.asarray(audio_16k, dtype=np.float32), 16000)
            return self._request(temp_path)
        finally:
            temp_path.unlink(missing_ok=True)

    def _request(self, audio_path: Path) -> str:
        if self.process.stdin is None or self.process.stdout is None:
            raise RuntimeError("TinyASR server nemá dostupný stdin/stdout.")

        self.process.stdin.write(f"{audio_path}\n")
        self.process.stdin.flush()
        texts: list[str] = []
        while True:
            line = self.process.stdout.readline()
            if not line:
                stderr = self.process.stderr.read() if self.process.stderr else ""
                raise RuntimeError(f"TinyASR server skončil. {stderr.strip()}")
            line = line.rstrip("\r\n")
            if line == "BEGIN":
                continue
            if line == "END":
                return " ".join(texts).strip()
            if line.startswith("ERROR\t"):
                raise RuntimeError(line.removeprefix("ERROR\t"))
            for item in json.loads(line):
                text = str(item.get("text", "")).strip()
                if text:
                    texts.append(text)

    def close(self) -> None:
        process = getattr(self, "process", None)
        if process is None or process.poll() is not None:
            return
        if process.stdin:
            process.stdin.close()
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()


def build_runner(config: dict[str, Any]):
    if config.get("runner") != "telegram_tinyasr":
        raise ValueError(f"Neznámý runner: {config.get('runner')}")
    return TinyASRRunner(config)
