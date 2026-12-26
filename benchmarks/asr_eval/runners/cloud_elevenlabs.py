#!/usr/bin/env python3
"""Runner pro cloudovou službu ElevenLabs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .cloud_base import CloudASRRunner


class ElevenLabsCloudRunner(CloudASRRunner):
    service_name = "elevenlabs"

    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        self.model = config.get("model", config.get("name", "scribe_v2"))
        self.api_key = self.get_env_or_config("api_key", "ELEVENLABS_API_KEY")

    def transcribe_file(self, audio_path: Path) -> tuple[str, Any]:
        try:
            from elevenlabs.client import ElevenLabs
        except ImportError as exc:
            raise RuntimeError("ElevenLabs cloud runner potrebuje balicek elevenlabs.") from exc

        client = ElevenLabs(api_key=self.get_env_or_config("api_key", "ELEVENLABS_API_KEY"))
        with audio_path.open("rb") as audio:
            response = client.speech_to_text.convert(
                file=audio,
                model_id=self.model,
            )
        return getattr(response, "text", ""), response


def build_runner(config: dict[str, Any]):
    return ElevenLabsCloudRunner(config)

