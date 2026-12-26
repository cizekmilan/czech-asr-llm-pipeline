#!/usr/bin/env python3
"""Runner pro referenční knihovnu openai-whisper."""

from __future__ import annotations

import os
from typing import Any


class OpenAIWhisperRunner:
    """Runner pro referenční implementaci openai-whisper.

    Používá oficiální knihovnu OpenAI Whisper a je odlišný od
    runners.whisper_hf, který stejný typ modelu obsluhuje přes Transformers.
    """

    def __init__(self, config: dict[str, Any]):
        self.model_name = config.get("model_path") or config.get("name", "large-v3")
        if self.model_name.startswith("openai/whisper-"):
            self.model_name = self.model_name.removeprefix("openai/whisper-")
        self.language = config.get("language", "czech")

        # Výchozí benchmarkové nastavení je deterministické: temperature=0,
        # beam search s pěti paprsky a bez přenášení textového kontextu.
        self.temperature = float(config.get("temperature", 0.0))
        self.beam_size = int(config.get("beam_size", 5))
        self.condition_on_previous_text = bool(
            config.get("condition_on_previous_text", False)
        )

        self.without_timestamps = bool(config.get("without_timestamps", True))
        self.device = config.get("device", "auto")
        self.download_root = config.get("download_root")

        try:
            import whisper
        except ImportError as exc:
            raise RuntimeError(
                "Runner openai_whisper potrebuje balicek openai-whisper."
            ) from exc

        if self.device == "auto":
            device = None
        elif self.device == "cpu":
            device = "cpu"
        elif isinstance(self.device, int) or str(self.device).isdigit():
            device = f"cuda:{self.device}"
        else:
            device = str(self.device)

        print(
            "OpenAI Whisper:",
            f"model={self.model_name}",
            f"device={device or 'auto'}",
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}",
        )
        self.model = whisper.load_model(
            self.model_name,
            device=device,
            download_root=self.download_root,
        )
        self.fp16 = bool(config.get("fp16", device != "cpu"))

    def transcribe(self, audio_16k, sampling_rate: int = 16000, **_) -> str:
        if sampling_rate != 16000:
            raise ValueError("openai_whisper runner ocekava audio se vzorkovanim 16000 Hz.")

        result = self.model.transcribe(
            audio_16k,
            language=self.language,
            task="transcribe",
            fp16=self.fp16,
            temperature=self.temperature,

            beam_size=self.beam_size,
            condition_on_previous_text=self.condition_on_previous_text,
            without_timestamps=self.without_timestamps,
        )
        return str(result.get("text", "")).strip()


def build_runner(config: dict[str, Any]):
    runner = config.get("runner")
    if runner != "openai_whisper":
        raise ValueError(f"Neznamy runner: {runner}")
    return OpenAIWhisperRunner(config)