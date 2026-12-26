#!/usr/bin/env python3
"""Runner pro NVIDIA Parakeet TDT (NeMo)."""

from __future__ import annotations
import tempfile
from pathlib import Path
from typing import Any
import numpy as np

class ParakeetTdtRunner:
    """Runner pro NVIDIA Parakeet TDT modely."""
    def __init__(self, config: dict[str, Any]):
        self.model_source = config.get("model_path") or config.get("name", "nvidia/parakeet-tdt-0.6b-v3")
        self.device = self._resolve_device(config.get("device", "cuda"))
        self.fp16 = bool(config.get("fp16", True))
        try:
            import torch
            import nemo.collections.asr as nemo_asr
            import soundfile as sf
        except ImportError as exc:
            raise RuntimeError("Runner parakeet_tdt potrebuje nemo_toolkit[asr] a soundfile.") from exc
        self.torch, self.sf = torch, sf
        print("Parakeet TDT:", f"model={self.model_source}", f"device={self.device}", f"fp16={self.fp16 and self.device == 'cuda'}")
        if Path(self.model_source).is_file():
            self.model = nemo_asr.models.ASRModel.restore_from(restore_path=self.model_source, map_location=self.device)
        else:
            self.model = nemo_asr.models.ASRModel.from_pretrained(model_name=self.model_source, map_location=self.device)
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
            raise ValueError("parakeet_tdt runner ocekava audio se vzorkovanim 16000 Hz.")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_path = Path(temp_file.name)
        try:
            self.sf.write(temp_path, np.asarray(audio_16k, dtype=np.float32), 16000)
            # NeMo Parakeet zde používá vlastní dekodér; transcribe()
            # neexponuje temperature, do_sample ani condition_on_previous_text.
            with self.torch.inference_mode():
                hypotheses = self.model.transcribe([str(temp_path)], batch_size=1, verbose=False)
            result = hypotheses[0] if hypotheses else ""
            return str(getattr(result, "text", result)).strip()
        finally:
            temp_path.unlink(missing_ok=True)

def build_runner(config: dict[str, Any]):
    if config.get("runner") != "parakeet_tdt":
        raise ValueError(f"Neznamy runner: {config.get('runner')}")
    return ParakeetTdtRunner(config)
