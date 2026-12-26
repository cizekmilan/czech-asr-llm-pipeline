#!/usr/bin/env python3
"""Runner pro whisper.cpp (externí CLI binárka)."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


class WhisperCppRunner:
    """Runner pro whisper.cpp CLI binárku."""

    def __init__(self, config: dict[str, Any]):
        self.model_name = str(config.get("model") or config.get("name"))
        binary_config = config.get(
            "binary_path",
            "DP2026/whisper.cpp/build/bin",
        )
        model_config = config.get(
            "model_path",
            "DP2026/whisper.cpp/models",
        )
        self.binary_path = self._resolve_binary(binary_config)
        self.model_path = self._resolve_model(model_config, self.model_name)
        self.language = str(config.get("language", "cs"))

        # Stabilní výchozí benchmarkové nastavení. Jednotlivé hodnoty lze
        # v případě potřeby přepsat v configu; GPU vybírá CUDA_VISIBLE_DEVICES.
        self.threads = int(config.get("threads", 4))
        self.beam_size = int(config.get("beam_size", 5))
        self.temperature = float(config.get("temperature", 0.0))
        self.no_fallback = bool(config.get("no_fallback", True))
        self.flash_attn = bool(config.get("flash_attn", True))

        if not self.binary_path.is_file():
            raise FileNotFoundError(f"whisper.cpp binarka nenalezena: {self.binary_path}")

        if not self.model_path.is_file():
            self._download_model(model_config)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"whisper.cpp model nenalezen po pokusu o stazeni: {self.model_path}"
            )

        print(
            "whisper.cpp:",
            f"binary={self.binary_path}",
            f"model={self.model_path}",
            f"threads={self.threads}",
        )

    @staticmethod
    def _resolve_binary(value: str | Path) -> Path:
        path = Path(value)
        return path / "whisper-cli" if path.is_dir() else path

    def _resolve_model(self, value: str | Path, model_name: str) -> Path:
        path = Path(value)
        return path / f"ggml-{model_name}.bin" if path.is_dir() else path

    def _download_model(self, model_config: str | Path) -> None:
        model_dir = Path(model_config)
        if not model_dir.is_dir():
            return
        script = model_dir / "download-ggml-model.sh"
        if not script.is_file():
            raise FileNotFoundError(f"Download skript whisper.cpp nenalezen: {script}")

        print(f"whisper.cpp: model {self.model_name} chybi, spoustim {script.name}")
        subprocess.run(
            ["bash", str(script), self.model_name],
            cwd=str(model_dir),
            check=True,
        )
        self.model_path = model_dir / f"ggml-{self.model_name}.bin"

    def transcribe(self, audio_16k, sampling_rate: int = 16000, **_) -> str:
        if sampling_rate != 16000:
            raise ValueError("whisper_cpp runner ocekava audio se vzorkovanim 16000 Hz.")

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_path = Path(temp_file.name)

        try:
            import soundfile as sf
            sf.write(temp_path, np.asarray(audio_16k, dtype=np.float32), 16000)
            output_base = temp_path.with_suffix("")
            command = [
                str(self.binary_path),
                "--model", str(self.model_path),
                "--file", str(temp_path),
                "--language", self.language,
                "--threads", str(self.threads),
                "--beam-size", str(self.beam_size),
                "--temperature", str(self.temperature),
                "--no-timestamps",
                "--no-prints",
                "--output-txt",
                "--output-file", str(output_base),
            ]
            if self.flash_attn:
                command.append("--flash-attn")
            if self.no_fallback:
                command.append("--no-fallback")

            env = os.environ.copy()
            binary_dir = self.binary_path.parent
            library_dirs = [str(binary_dir), str(binary_dir.parent / "src")]
            if env.get("LD_LIBRARY_PATH"):
                library_dirs.append(env["LD_LIBRARY_PATH"])
            env["LD_LIBRARY_PATH"] = ":".join(library_dirs)

            result = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"whisper.cpp skoncil kodem {result.returncode}: "
                    f"{result.stderr.strip()}"
                )

            output_path = output_base.with_suffix(".txt")
            if not output_path.exists():
                raise RuntimeError(
                    f"whisper.cpp nevytvoril textovy vystup. "
                    f"stderr: {result.stderr.strip()}"
                )
            text = output_path.read_text(encoding="utf-8", errors="replace").strip()
            if not text:
                raise RuntimeError("whisper.cpp vratil prazdny prepis.")
            return text
        finally:
            temp_path.unlink(missing_ok=True)
            output_base.with_suffix(".txt").unlink(missing_ok=True)


def build_runner(config: dict[str, Any]):
    if config.get("runner") != "whisper_cpp":
        raise ValueError(f"Neznamy runner: {config.get('runner')}")
    return WhisperCppRunner(config)
