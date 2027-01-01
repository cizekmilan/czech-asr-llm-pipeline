#!/usr/bin/env python3
"""Factory a registrace ASR runnerů."""

from __future__ import annotations

from importlib import import_module
from typing import Any


RUNNER_MODULES = {
    "openai_whisper": "runners.openai_whisper",
    "faster_whisper": "runners.faster_whisper",
    "whisper_cpp": "runners.whisper_cpp",
    "canary": "runners.canary",
    "parakeet_tdt": "runners.parakeet_tdt",
    "parakeet_rnnt": "runners.parakeet_rnnt",
    "voxtral_local": "runners.voxtral_local",
    "qwen3_asr": "runners.qwen3_asr",
    "qwen3_asr_transformers": "runners.qwen3_asr_transformers",
    "nemotron_transcribe": "runners.nemotron_transcribe",
    "whisper_hf": "runners.whisper_hf",
    "cloud_openai": "runners.cloud_openai",
    "cloud_google": "runners.cloud_google",
    "cloud_mistral": "runners.cloud_mistral",
    "cloud_elevenlabs": "runners.cloud_elevenlabs",
    "cloud_uwebasr": "runners.cloud_uwebasr",
    "starnet_asr_api": "runners.starnet_asr_api",
    "telegram_tinyasr": "runners.tinyasr",
}


def build_runner(config: dict[str, Any]):
    runner = config.get("runner")
    module_name = RUNNER_MODULES.get(runner)
    if not module_name:
        known = ", ".join(sorted(RUNNER_MODULES))
        raise ValueError(f"Neznamy runner: {runner}. Zname runnery: {known}")
    module = import_module(module_name)
    return module.build_runner(config)
