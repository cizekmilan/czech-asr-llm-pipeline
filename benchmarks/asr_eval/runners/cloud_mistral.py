#!/usr/bin/env python3
"""Runner pro cloudovou službu Mistral."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .cloud_base import CloudASRRunner


class MistralCloudRunner(CloudASRRunner):
    service_name = "mistral"

    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        self.model = config.get("model", config.get("name", "voxtral-mini-2602"))
        self.api_key = self.get_env_or_config("api_key", "MISTRAL_API_KEY")

    def transcribe_file(self, audio_path: Path) -> tuple[str, Any]:
        try:
            from mistralai.client import Mistral
        except ImportError:
            try:
                from mistralai import Mistral
            except ImportError as exc:
                raise RuntimeError("Mistral cloud runner potrebuje balicek mistralai.") from exc

        client = Mistral(api_key=self.get_env_or_config("api_key", "MISTRAL_API_KEY"))
        with audio_path.open("rb") as audio:
            response = client.audio.transcriptions.complete(
                model=self.model,
                file={
                    "file_name": audio_path.name,
                    "content": audio,
                },
            )
        return getattr(response, "text", ""), response


def build_runner(config: dict[str, Any]):
    return MistralCloudRunner(config)

