#!/usr/bin/env python3
"""Runner pro NVIDIA Canary (NeMo)."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np


class CanaryRunner:
    """Runner pro NVIDIA Canary ASR modely v NeMo."""

    def __init__(self, config: dict[str, Any]):
        self.model_source = config.get("model_path") or config.get(
            "name", "nvidia/canary-1b-v2"
        )
        self.device = self._resolve_device(config.get("device", "cuda"))
        self.fp16 = bool(config.get("fp16", True))
        self.source_lang = config.get("source_lang", "cs")
        self.target_lang = config.get("target_lang", "cs")

        try:
            import torch
            import nemo.collections.asr as nemo_asr
            import soundfile as sf
        except ImportError as exc:
            raise RuntimeError(
                "Runner canary potrebuje nemo_toolkit[asr] a soundfile."
            ) from exc

        self.torch = torch
        self.sf = sf
        print(
            "Canary:",
            f"model={self.model_source}",
            f"device={self.device}",
            f"fp16={self.fp16 and self.device == 'cuda'}",
            f"source_lang={self.source_lang}",
            f"target_lang={self.target_lang}",
        )

        # Podporujeme HF model i lokální soubor .nemo.
        if Path(self.model_source).is_file():
            self.model = nemo_asr.models.ASRModel.restore_from(
                restore_path=self.model_source,
                map_location=self.device,
            )
        else:
            self.model = nemo_asr.models.ASRModel.from_pretrained(
                model_name=self.model_source,
                map_location=self.device,
            )

        if self.fp16 and self.device == "cuda":
            self.model = self.model.half()
        self.model.eval()

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device == "auto":
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device

    def transcribe(self, audio_16k, sampling_rate: int = 16000, **_) -> str:
        if sampling_rate != 16000:
            raise ValueError("canary runner ocekava audio se vzorkovanim 16000 Hz.")

        # Benchmark předává audio pole, NeMo Canary pracuje se souborem.
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_path = Path(temp_file.name)
        try:
            self.sf.write(temp_path, np.asarray(audio_16k, dtype=np.float32), 16000)
            # Canary/NeMo zde používá vlastní dekodér; transcribe()
            # neexponuje temperature, do_sample ani condition_on_previous_text.
            with self.torch.inference_mode():
                hypotheses = self.model.transcribe(
                    [str(temp_path)],
                    batch_size=1,
                    source_lang=self.source_lang,
                    target_lang=self.target_lang,
                    timestamps=False,
                    verbose=False,
                )
            result = hypotheses[0] if hypotheses else ""
            return str(getattr(result, "text", result)).strip()
        finally:
            temp_path.unlink(missing_ok=True)


def build_runner(config: dict[str, Any]):
    if config.get("runner") != "canary":
        raise ValueError(f"Neznamy runner: {config.get('runner')}")
    return CanaryRunner(config)
