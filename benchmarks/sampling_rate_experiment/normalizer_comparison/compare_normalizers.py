#!/usr/bin/env python3

import re
import unicodedata

from whisper.normalizers.basic import BasicTextNormalizer


WHISPER_NORMALIZER = BasicTextNormalizer()


def whisper_normalize(text: str) -> str:
    return WHISPER_NORMALIZER(text).strip()


def custom_normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(char if char.isalnum() or char.isspace() else " " for char in text)
    return re.sub(r"\s+", " ", text).strip()


SAMPLES = [
    "Čtyři.",
    "A končí to až ve dvě v noci.",
    "15 %",
    "2024",
    "A-123",
    "www.seznam.cz",
]


for sample in SAMPLES:
    whisper_result = whisper_normalize(sample)
    custom_result = custom_normalize(sample)
    print(f"IN      : {sample!r}")
    print(f"Whisper : {whisper_result!r}")
    print(f"Vlastní : {custom_result!r}")
    print(f"Shoda   : {whisper_result == custom_result}")
    print()
