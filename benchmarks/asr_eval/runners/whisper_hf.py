#!/usr/bin/env python3
"""Runner pro Whisper přes Transformers a Hugging Face."""

from __future__ import annotations

import os
from typing import Any


class WhisperHFRunner:
    # Tento runner se v aktuálních configech nepoužívá. Zastupuje alternativní
    # implementaci přes Transformers pipeline pro případné srovnání s
    # referenčním runnerem openai_whisper, který používá knihovnu OpenAI Whisper.
    def __init__(self, config: dict[str, Any]):
        self.model_name = config.get("name", "openai/whisper-tiny")
        self.language = config.get("language", "czech")
        self.device = config.get("device", "auto")
        self.do_sample = bool(config.get("do_sample", False))
        self.temperature = float(config.get("temperature", 0.0))
        self.num_beams = int(config.get("num_beams", 5))

        try:
            import torch
            from transformers import pipeline
        except ImportError as exc:
            raise RuntimeError(
                "Runner whisper_hf potřebuje balíčky torch a transformers. "
                "Torch instaluj podle CUDA na daném stroji."
            ) from exc

        if self.device == "auto":
            device_id = 0 if torch.cuda.is_available() else -1
        elif self.device == "cpu":
            device_id = -1
        else:
            device_id = int(self.device)

        if torch.cuda.is_available():
            names = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
        else:
            names = []
        print(
            "CUDA:",
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}",
            f"torch_devices={torch.cuda.device_count()}",
            f"selected_device={device_id}",
            f"names={names}",
        )

        self.pipe = pipeline(
            task="automatic-speech-recognition",
            model=self.model_name,
            device=device_id,
        )
        if hasattr(self.pipe.model, "generation_config"):
            self.pipe.model.generation_config.forced_decoder_ids = None

    def transcribe(self, audio_16k, sampling_rate: int = 16000, **_) -> str:
        # Transformers Whisper nepoužívá condition_on_previous_text jako
        # openai-whisper/faster-whisper. Deterministické chování zde zajistí
        # vypnuté vzorkování, teplota 0 a beam search s pěti paprsky.
        generate_kwargs = {
            "do_sample": self.do_sample,
            "temperature": self.temperature,
            "num_beams": self.num_beams,
        }
        if self.language:
            generate_kwargs["language"] = self.language
            generate_kwargs["task"] = "transcribe"
        result = self.pipe(
            {"array": audio_16k, "sampling_rate": sampling_rate},
            generate_kwargs=generate_kwargs,
        )
        return str(result["text"]).strip()


def build_runner(config: dict[str, Any]):
    runner = config.get("runner")
    if runner != "whisper_hf":
        raise ValueError(f"Neznámý runner: {runner}")
    return WhisperHFRunner(config)

