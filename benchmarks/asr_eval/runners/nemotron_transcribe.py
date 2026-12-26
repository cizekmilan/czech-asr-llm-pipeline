#!/usr/bin/env python3
"""Lokální runner pro NVIDIA Nemotron-3.5-Transcribe přes Transformers."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np


# Limit délky generovaného přepisu v tokenech; počítá se pro každý vzorek zvlášť:
#   min(MAX_NEW_TOKENS_CAP, ceil(délka_s * MAX_NEW_TOKENS_PER_SECOND) + MAX_NEW_TOKENS_BASE)
#
# - MAX_NEW_TOKENS_PER_SECOND: naměřená rychlost řeči v tokenech (tokenizér Qwen3,
#   referenční přepisy) je na local datasetu max. 9,3 tok/s (medián 5,9), na CV17
#   max. 11,5 tok/s (medián 4,6). Hodnota 15 je rezerva: limit nemá oříznout
#   skutečný přepis, jen zastavit zacyklené generování úměrně délce nahrávky.
#   Karta modelu uvádí pro hodinový hustý rozhovor zhruba 20 000 výstupních tokenů,
#   tj. cca 5,6 tok/s, rezerva tedy platí i pro tokenizér Nemotronu.
# - MAX_NEW_TOKENS_BASE: rezerva pro velmi krátké nahrávky.
# - MAX_NEW_TOKENS_CAP: pojistka pro velmi dlouhé nahrávky (kontext modelu 65 536 tokenů).
#
# Hodnoty jsou součástí metodiky benchmarku, a proto se v konfiguracích neuvádějí.
# Výjimečně je lze přepsat polem modelu max_new_tokens_per_second,
# max_new_tokens_base a max_new_tokens.
MAX_NEW_TOKENS_PER_SECOND = 15.0
MAX_NEW_TOKENS_BASE = 64
MAX_NEW_TOKENS_CAP = 24576

# Model nemá parametr jazyka; úloha i jazyk se zadávají textovým promptem.
# None = výchozí transkripční prompt procesoru (default_transcription_prompt):
# "Audio transcription. Language: as spoken. Wording: verbatim, including fillers
# and repetitions. ..." – doslovný přepis s automatickou identifikací jazyka
# (čeština: LID 99,45 % na FLEURS). Reasoning je v tomto requestu vypnutý.
# Prompt je součástí metodiky, proto se v konfiguracích neuvádí; výjimečně jej lze
# přepsat polem modelu prompt.
PROMPT = None

# Speciální značky, které model může vložit do přepisu (mluvčí, události, styl).
_TAG_RE = re.compile(r"<(?:spk|ev|sty):[^>]*>")


class NemotronTranscribeRunner:
    """Runner pro lokální NVIDIA Nemotron-3.5-Transcribe (Transformers backend)."""

    def __init__(self, config: dict[str, Any]):
        self.model_id = str(config.get("name", "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B"))
        self.model_path = str(config.get("model_path") or self.model_id)
        self.device = str(config.get("device", "auto"))
        self.prompt = config.get("prompt", PROMPT)
        self.max_new_tokens_per_second = float(
            config.get("max_new_tokens_per_second", MAX_NEW_TOKENS_PER_SECOND)
        )
        self.max_new_tokens_base = int(config.get("max_new_tokens_base", MAX_NEW_TOKENS_BASE))
        self.max_new_tokens = int(config.get("max_new_tokens", MAX_NEW_TOKENS_CAP))

        try:
            import torch
            from transformers import AutoModelForMultimodalLM, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "Runner nemotron_transcribe potřebuje torch a transformers>=5.22 "
                "s podporou Nemotron-3.5-Transcribe."
            ) from exc

        self.torch = torch
        self.dtype = torch.bfloat16
        print(
            "Nemotron-Transcribe:",
            f"model={self.model_id}",
            f"model_path={self.model_path}",
            f"device={self.device}",
            "dtype=bfloat16",
            f"prompt={self.prompt!r}",
            f"max_new_tokens={self.max_new_tokens_per_second:g}/s+{self.max_new_tokens_base} (max {self.max_new_tokens})",
        )
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        # Váhy BF16 mají cca 63 GiB; všichni experti MoE musí být v paměti,
        # i když je při dekódování aktivních jen cca 4,3B parametrů.
        self.model = AutoModelForMultimodalLM.from_pretrained(
            self.model_path,
            dtype=self.dtype,
            device_map=self.device,
        )
        self.model.eval()
        self.input_device = next(self.model.parameters()).device

    def transcribe(self, audio_16k, sampling_rate: int = 16000, **_) -> str:
        if sampling_rate != 16000:
            raise ValueError("nemotron_transcribe runner očekává audio se vzorkováním 16000 Hz.")

        # Procesor přijímá i pole NumPy (16 kHz mono) a sám sestaví chat request
        # s výchozím transkripčním promptem a vypnutým reasoningem.
        audio = np.asarray(audio_16k, dtype=np.float32)
        inputs = self.processor.apply_transcription_request(audio, prompt=self.prompt)
        inputs = inputs.to(self.input_device, dtype=self.dtype)
        max_new_tokens = self._max_new_tokens_for(len(audio), sampling_rate)
        with self.torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                # Karta modelu doporučuje pro přepis teplotu 0, tj. greedy dekódování
                # bez náhodného vzorkování; běh je tak deterministický.
                do_sample=False,
                num_beams=1,
            )

        # generate() vrací prompt i odpověď; dekódujeme pouze nově vygenerované tokeny.
        prompt_length = inputs["input_ids"].shape[1]
        generated_tokens = outputs.shape[1] - prompt_length
        if generated_tokens >= max_new_tokens:
            print(
                f"WARNING nemotron_transcribe: vygenerováno {generated_tokens} tokenů = "
                f"max_new_tokens; výstup je oříznut (nejspíš zacyklené generování).",
                flush=True,
            )
        decoded = self.processor.batch_decode(
            outputs[:, prompt_length:], skip_special_tokens=True
        )
        text = str(decoded[0]) if decoded else ""
        return re.sub(r"\s+", " ", _TAG_RE.sub(" ", text)).strip()

    def _max_new_tokens_for(self, num_samples: int, sampling_rate: int) -> int:
        """Limit generovaných tokenů úměrný délce audia (viz MAX_NEW_TOKENS_*)."""
        duration_sec = num_samples / sampling_rate
        return min(
            self.max_new_tokens,
            math.ceil(duration_sec * self.max_new_tokens_per_second) + self.max_new_tokens_base,
        )


def build_runner(config: dict[str, Any]):
    if config.get("runner") != "nemotron_transcribe":
        raise ValueError(f"Neznámý runner: {config.get('runner')}")
    return NemotronTranscribeRunner(config)
