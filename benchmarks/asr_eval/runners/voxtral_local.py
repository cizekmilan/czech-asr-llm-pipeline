#!/usr/bin/env python3
"""Runner pro lokální modely Voxtral."""

from __future__ import annotations

import math
from typing import Any


# Limit délky generovaného přepisu v tokenech; počítá se pro každý vzorek zvlášť:
#   min(MAX_NEW_TOKENS_CAP, ceil(délka_s * MAX_NEW_TOKENS_PER_SECOND) + MAX_NEW_TOKENS_BASE)
#
# - MAX_NEW_TOKENS_PER_SECOND: naměřená rychlost řeči v tokenech (tokenizér Qwen3,
#   referenční přepisy) je na local datasetu max. 9,3 tok/s (medián 5,9), na CV17
#   max. 11,5 tok/s (medián 4,6). Hodnota 15 je rezerva: limit nemá oříznout
#   skutečný přepis, jen zastavit zacyklené generování úměrně délce nahrávky.
#   Pevný vysoký limit u krátkých vzorků dovolil smyčce běžet tisíce tokenů.
# - MAX_NEW_TOKENS_BASE: rezerva pro velmi krátké nahrávky.
# - MAX_NEW_TOKENS_CAP: pojistka pro velmi dlouhé nahrávky (kontext modelu).
#
# Hodnoty jsou součástí metodiky benchmarku, a proto se v konfiguracích neuvádějí.
# Výjimečně je lze přepsat polem modelu max_new_tokens_per_second,
# max_new_tokens_base a max_new_tokens.
#
# U Voxtralu je limit zvlášť důležitý: celý přepis vzniká jedním generováním
# a beam search drží cache pozornosti pro všechny paprsky, takže zacyklení
# zabírá čas i VRAM úměrně počtu vygenerovaných tokenů.
MAX_NEW_TOKENS_PER_SECOND = 15.0
MAX_NEW_TOKENS_BASE = 64
MAX_NEW_TOKENS_CAP = 16384


class VoxtralLocalRunner:
    """Runner pro lokální Voxtral Mini/Small ASR modely."""

    def __init__(self, config: dict[str, Any]):
        self.model_id = config.get("name", "mistralai/Voxtral-Mini-3B-2507")
        self.model_path = config.get("model_path") or self.model_id
        self.device = config.get("device", "cuda")
        self.language = config.get("language", "cs")
        # Bez explicitního limitu platí default transformers (max_length=20
        # včetně promptu), tedy prakticky žádný přepis; viz MAX_NEW_TOKENS_* výše.
        self.max_new_tokens_per_second = float(
            config.get("max_new_tokens_per_second", MAX_NEW_TOKENS_PER_SECOND)
        )
        self.max_new_tokens_base = int(config.get("max_new_tokens_base", MAX_NEW_TOKENS_BASE))
        self.max_new_tokens = int(config.get("max_new_tokens", MAX_NEW_TOKENS_CAP))
        self.do_sample = bool(config.get("do_sample", False))
        # Deterministické dekódování: bez náhodného vzorkování a s beam search.
        # U Transformers se parametr jmenuje num_beams, nikoli beam_size.
        self.num_beams = int(config.get("num_beams", 5))

        try:
            import torch
            from transformers import AutoProcessor, VoxtralForConditionalGeneration
        except ImportError as exc:
            raise RuntimeError(
                "Runner voxtral_local potrebuje torch a aktualni transformers s podporou Voxtral."
            ) from exc

        self.torch = torch
        self.dtype = torch.bfloat16
        print(
            "Voxtral:",
            f"model={self.model_id}",
            f"model_path={self.model_path}",
            f"device={self.device}",
            "dtype=bfloat16",
            f"max_new_tokens={self.max_new_tokens_per_second:g}/s+{self.max_new_tokens_base} (max {self.max_new_tokens})",
        )
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        self.model = VoxtralForConditionalGeneration.from_pretrained(
            self.model_path,
            dtype=self.dtype,
            device_map=self.device,
        )
        self.model.eval()
        self.input_device = next(self.model.parameters()).device

    def transcribe(self, audio_16k, sampling_rate: int = 16000, **_) -> str:
        if sampling_rate != 16000:
            raise ValueError("voxtral_local runner ocekava audio se vzorkovanim 16000 Hz.")

        inputs = self.processor.apply_transcription_request(
            audio=audio_16k,
            sampling_rate=sampling_rate,
            format=["wav"],
            language=self.language,
            model_id=self.model_id,
        )
        inputs = inputs.to(self.input_device, dtype=self.dtype)
        max_new_tokens = self._max_new_tokens_for(len(audio_16k), sampling_rate)
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            # False vypíná náhodné vzorkování a zajišťuje deterministický běh.
            # Proto při výchozím nastavení nepoužíváme temperature, top_p ani top_k.
            do_sample=self.do_sample,
            num_beams=self.num_beams,
        )
        # generate() vrací prompt i odpověď; dekódujeme pouze nově vygenerované
        # tokeny, jinak by ve výstupu zůstal text promptu (např. "lang:cs").
        prompt_length = inputs["input_ids"].shape[1]
        generated_tokens = outputs.shape[1] - prompt_length
        if generated_tokens >= max_new_tokens:
            print(
                f"WARNING voxtral_local: vygenerováno {generated_tokens} tokenů = "
                f"max_new_tokens; výstup je oříznut (nejspíš zacyklené generování).",
                flush=True,
            )
        decoded = self.processor.batch_decode(
            outputs[:, prompt_length:], skip_special_tokens=True
        )
        return str(decoded[0]).strip() if decoded else ""

    def _max_new_tokens_for(self, num_samples: int, sampling_rate: int) -> int:
        """Limit generovaných tokenů úměrný délce audia (viz MAX_NEW_TOKENS_*)."""
        duration_sec = num_samples / sampling_rate
        return min(
            self.max_new_tokens,
            math.ceil(duration_sec * self.max_new_tokens_per_second) + self.max_new_tokens_base,
        )


def build_runner(config: dict[str, Any]):
    runner = config.get("runner")
    if runner != "voxtral_local":
        raise ValueError(f"Neznamy runner: {runner}")
    return VoxtralLocalRunner(config)
