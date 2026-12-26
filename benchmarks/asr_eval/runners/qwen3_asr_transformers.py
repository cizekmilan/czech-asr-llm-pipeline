#!/usr/bin/env python3
"""Lokální runner pro Qwen3-ASR fine-tuny přes nativní Transformers API."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


_LANGUAGE_NAMES = {
    "cs": "Czech",
}

MAX_NEW_TOKENS_PER_SECOND = 15.0
MAX_NEW_TOKENS_BASE = 64
MAX_NEW_TOKENS_CAP = 16384


class Qwen3ASRTransformersRunner:
    """Runner pro modely Qwen3-ASR načítané přímo přes Transformers."""

    def __init__(self, config: dict[str, Any]):
        self.model_id = str(config.get("name", "inferRouter/qwen3-asr-cs-1.7b"))
        self.model_path = str(config.get("model_path") or self.model_id)
        self.device = str(config.get("device", "auto"))
        self.device_map = "auto" if self.device == "auto" else self.device
        self.language = config.get("language", "cs")
        self.max_new_tokens_per_second = float(
            config.get("max_new_tokens_per_second", MAX_NEW_TOKENS_PER_SECOND)
        )
        self.max_new_tokens_base = int(config.get("max_new_tokens_base", MAX_NEW_TOKENS_BASE))
        self.max_new_tokens = int(config.get("max_new_tokens", MAX_NEW_TOKENS_CAP))
        self.attn_implementation = config.get("attn_implementation")

        try:
            import torch
            from transformers import AutoModelForMultimodalLM, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "Runner qwen3_asr_transformers potřebuje torch a "
                "transformers s nativní podporou Qwen3-ASR (>= 5.13)."
            ) from exc

        self.torch = torch
        self.dtype = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }.get(str(config.get("dtype", "bfloat16")), torch.bfloat16)

        print(
            "Qwen3-ASR Transformers:",
            f"model={self.model_id}",
            f"model_path={self.model_path}",
            f"device={self.device_map}",
            f"dtype={self.dtype}",
            f"language={self.language}",
            f"max_new_tokens={self.max_new_tokens_per_second:g}/s+{self.max_new_tokens_base} "
            f"(max {self.max_new_tokens})",
        )

        self.processor = AutoProcessor.from_pretrained(self.model_path)
        model_kwargs: dict[str, Any] = {
            "dtype": self.dtype,
            "device_map": self.device_map,
        }
        if self.attn_implementation:
            model_kwargs["attn_implementation"] = self.attn_implementation
        self.model = AutoModelForMultimodalLM.from_pretrained(self.model_path, **model_kwargs)
        self.model.eval()
        self.input_device = next(self.model.parameters()).device

    def _language_name(self) -> str | None:
        if self.language is None:
            return None
        value = str(self.language)
        return _LANGUAGE_NAMES.get(value.lower(), value)

    def transcribe(self, audio_16k, sampling_rate: int = 16000, **_) -> str:
        if sampling_rate != 16000:
            raise ValueError(
                "qwen3_asr_transformers runner očekává audio se vzorkováním 16000 Hz."
            )

        audio = np.asarray(audio_16k, dtype=np.float32)
        max_new_tokens = self._max_new_tokens_for(len(audio), sampling_rate)
        # Tento fine-tune nekompatibilně zachází s continue_final_message,
        # který používá apply_transcription_request. Assistant prefix proto
        # přidáme běžným generation promptem přímo v chat template.
        conversation = [[
            {
                "role": "user",
                "content": [{"type": "audio", "audio": audio}],
            },
        ]]
        inputs = self.processor.apply_chat_template(
            conversation,
            tokenize=True,
            return_dict=True,
            add_generation_prompt=True,
        )
        inputs = inputs.to(self.input_device, dtype=self.dtype)

        with self.torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                # Greedy deterministické dekódování bez náhodného vzorkování.
                do_sample=False,
                num_beams=1,
            )

        prompt_length = inputs["input_ids"].shape[1]
        generated_ids = outputs[:, prompt_length:]
        decoded = self.processor.decode(
            generated_ids,
            return_format="transcription_only",
        )
        text = str(decoded[0] if isinstance(decoded, list) else decoded).strip()
        if generated_ids.shape[1] >= max_new_tokens:
            print(
                f"WARNING qwen3_asr_transformers: výstup dosáhl max_new_tokens="
                f"{max_new_tokens}; může být oříznutý.",
                flush=True,
            )
        return text

    def _max_new_tokens_for(self, num_samples: int, sampling_rate: int) -> int:
        duration_sec = num_samples / sampling_rate
        return min(
            self.max_new_tokens,
            math.ceil(duration_sec * self.max_new_tokens_per_second) + self.max_new_tokens_base,
        )


def build_runner(config: dict[str, Any]):
    if config.get("runner") != "qwen3_asr_transformers":
        raise ValueError(f"Neznámý runner: {config.get('runner')}")
    return Qwen3ASRTransformersRunner(config)
