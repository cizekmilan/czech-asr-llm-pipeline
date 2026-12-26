#!/usr/bin/env python3
"""Lokální runner pro modely Qwen3-ASR přes balíček qwen-asr."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


_LANGUAGE_NAMES = {
    "ar": "Arabic", "cs": "Czech", "da": "Danish", "de": "German",
    "el": "Greek", "en": "English", "es": "Spanish", "fa": "Persian",
    "fi": "Finnish", "fil": "Filipino", "fr": "French", "hi": "Hindi",
    "hu": "Hungarian", "id": "Indonesian", "it": "Italian", "ja": "Japanese",
    "ko": "Korean", "mk": "Macedonian", "ms": "Malay", "nl": "Dutch",
    "pl": "Polish", "pt": "Portuguese", "ro": "Romanian", "ru": "Russian",
    "sv": "Swedish", "th": "Thai", "tr": "Turkish", "vi": "Vietnamese",
    "zh": "Chinese",
}


# Limit délky generovaného přepisu v tokenech; počítá se pro každý vzorek zvlášť:
#   min(MAX_NEW_TOKENS_CAP, ceil(délka_s * MAX_NEW_TOKENS_PER_SECOND) + MAX_NEW_TOKENS_BASE)
#
# - MAX_NEW_TOKENS_PER_SECOND: naměřená rychlost řeči v tokenech (tokenizér Qwen3,
#   referenční přepisy) je na local datasetu max. 9,3 tok/s (medián 5,9), na CV17
#   max. 11,5 tok/s (medián 4,6). Hodnota 15 je rezerva: limit nemá oříznout
#   skutečný přepis, jen zastavit zacyklené generování úměrně délce nahrávky.
#   Pevný vysoký limit u krátkých vzorků dovolil smyčce běžet tisíce tokenů.
# - MAX_NEW_TOKENS_BASE: rezerva pro velmi krátké nahrávky a prefix výstupu Qwen3
#   ("language Czech<asr_text>"), který se generuje před textem.
# - MAX_NEW_TOKENS_CAP: pojistka pro velmi dlouhé nahrávky (kontext modelu).
#
# Hodnoty jsou součástí metodiky benchmarku, a proto se v konfiguracích neuvádějí.
# Výjimečně je lze přepsat polem modelu max_new_tokens_per_second,
# max_new_tokens_base a max_new_tokens.
MAX_NEW_TOKENS_PER_SECOND = 15.0
MAX_NEW_TOKENS_BASE = 64
MAX_NEW_TOKENS_CAP = 16384


class Qwen3ASRRunner:
    """Runner pro lokální Qwen3-ASR (transformers backend)."""

    def __init__(self, config: dict[str, Any]):
        self.model_id = str(config.get("name", "Qwen/Qwen3-ASR-0.6B"))
        self.model_path = str(config.get("model_path") or self.model_id)
        self.device = str(config.get("device", "auto"))
        self.language = config.get("language", "cs")
        # Bez explicitního limitu platí default knihovny qwen-asr (512 tokenů),
        # který na dlouhých nahrávkách nestačí; viz MAX_NEW_TOKENS_* výše.
        self.max_new_tokens_per_second = float(
            config.get("max_new_tokens_per_second", MAX_NEW_TOKENS_PER_SECOND)
        )
        self.max_new_tokens_base = int(config.get("max_new_tokens_base", MAX_NEW_TOKENS_BASE))
        self.max_new_tokens = int(config.get("max_new_tokens", MAX_NEW_TOKENS_CAP))
        self._current_max_new_tokens = self.max_new_tokens
        self.max_inference_batch_size = int(config.get("max_inference_batch_size", 1))
        self.dtype_name = str(config.get("dtype", "bfloat16"))
        self.attn_implementation = config.get("attn_implementation")

        try:
            import torch
            from qwen_asr import Qwen3ASRModel
        except ImportError as exc:
            raise RuntimeError(
                "Runner qwen3_asr potřebuje balíček qwen-asr a PyTorch. "
                "Instalace: pip install -U qwen-asr"
            ) from exc

        self.torch = torch
        if self.device == "auto":
            self.device_map = "cuda:0" if torch.cuda.is_available() else "cpu"
        elif self.device == "cpu":
            self.device_map = "cpu"
        else:
            self.device_map = self.device

        self.dtype = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }.get(self.dtype_name, torch.bfloat16)
        print(
            "Qwen3-ASR:", f"model={self.model_id}", f"model_path={self.model_path}",
            f"device={self.device_map}", f"dtype={self.dtype_name}", f"language={self.language}",
            f"max_new_tokens={self.max_new_tokens_per_second:g}/s+{self.max_new_tokens_base} (max {self.max_new_tokens})",
        )

        model_kwargs: dict[str, Any] = {
            "dtype": self.dtype,
            "device_map": self.device_map,
            "max_inference_batch_size": self.max_inference_batch_size,
            "max_new_tokens": self.max_new_tokens,
        }
        if self.attn_implementation:
            model_kwargs["attn_implementation"] = self.attn_implementation
        self.model = Qwen3ASRModel.from_pretrained(self.model_path, **model_kwargs)

    def _language_name(self) -> str | None:
        if self.language is None:
            return None
        value = str(self.language)
        return _LANGUAGE_NAMES.get(value.lower(), value)

    def transcribe(self, audio_16k, sampling_rate: int = 16000, **_) -> str:
        if sampling_rate != 16000:
            raise ValueError("qwen3_asr runner očekává audio se vzorkováním 16000 Hz.")
        audio = np.asarray(audio_16k, dtype=np.float32)
        self._current_max_new_tokens = self._max_new_tokens_for(len(audio), sampling_rate)
        # qwen-asr čte limit z atributu modelu až při generate(), lze ho tedy měnit po vzorcích.
        self.model.max_new_tokens = self._current_max_new_tokens
        with self.torch.inference_mode():
            results = self.model.transcribe(
                audio=(audio, sampling_rate), language=self._language_name()
            )
        text = str(getattr(results[0], "text", "") or "").strip() if results else ""
        self._warn_if_truncated(text)
        return text

    def _max_new_tokens_for(self, num_samples: int, sampling_rate: int) -> int:
        """Limit generovaných tokenů úměrný délce audia (viz MAX_NEW_TOKENS_*)."""
        duration_sec = num_samples / sampling_rate
        return min(
            self.max_new_tokens,
            math.ceil(duration_sec * self.max_new_tokens_per_second) + self.max_new_tokens_base,
        )

    def _warn_if_truncated(self, text: str) -> None:
        """Upozorní, pokud délka výstupu dosáhla max_new_tokens (pravděpodobný ořez).

        Počet tokenů je odhad: výstup modelu obsahuje navíc krátký prefix
        s jazykem, proto se porovnává s malou rezervou. qwen-asr dělí audio
        delší než 1200 s na části; limit pak platí pro každou část zvlášť.
        """
        tokenizer = getattr(getattr(self.model, "processor", None), "tokenizer", None)
        if tokenizer is None or not text:
            return
        token_count = len(tokenizer.encode(text, add_special_tokens=False))
        if token_count >= self._current_max_new_tokens - 32:
            print(
                f"WARNING qwen3_asr: výstup má cca {token_count} tokenů, "
                f"max_new_tokens={self._current_max_new_tokens}; výstup pravděpodobně oříznut "
                "(nejspíš zacyklené generování).",
                flush=True,
            )


def build_runner(config: dict[str, Any]):
    if config.get("runner") != "qwen3_asr":
        raise ValueError(f"Neznámý runner: {config.get('runner')}")
    return Qwen3ASRRunner(config)
