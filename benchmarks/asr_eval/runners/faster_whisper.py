#!/usr/bin/env python3
"""Runner pro faster-whisper a CTranslate2."""

from __future__ import annotations

from typing import Any


class FasterWhisperRunner:
    def __init__(self, config: dict[str, Any]):
        model_source = config.get("model_path") or config.get("name", "large-v3")
        self.language = config.get("language", "cs")
        self.device = config.get("device", "cuda")
        self.compute_type = config.get("compute_type", "float16")
        # Výchozí benchmarkové nastavení je deterministické: temperature=0,
        # beam search s pěti paprsky a bez přenášení textového kontextu.
        self.beam_size = int(config.get("beam_size", 5))
        self.temperature = float(config.get("temperature", 0.0))
        self.condition_on_previous_text = bool(
            config.get("condition_on_previous_text", False)
        )

        self.vad_filter = bool(config.get("vad_filter", False))
        self.model_source = model_source

        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "Runner faster_whisper potrebuje balicek faster-whisper."
            ) from exc

        self.model = WhisperModel(
            model_source,
            device=self.device,
            compute_type=self.compute_type,
            download_root=config.get("download_root"),
        )

    def transcribe(self, audio_16k, sampling_rate: int = 16000, **_) -> str:
        if sampling_rate != 16000:
            raise ValueError("faster_whisper runner ocekava audio se vzorkovanim 16000 Hz.")

        segments, _info = self.model.transcribe(
            audio_16k,
            language=self.language,
            task="transcribe",
            beam_size=self.beam_size,
            temperature=self.temperature,
            condition_on_previous_text=self.condition_on_previous_text,
            vad_filter=self.vad_filter,
        )
        return " ".join(segment.text.strip() for segment in segments if segment.text.strip()).strip()


def build_runner(config: dict[str, Any]):
    runner = config.get("runner")
    if runner != "faster_whisper":
        raise ValueError(f"Neznamy runner: {runner}")
    return FasterWhisperRunner(config)