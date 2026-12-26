#!/usr/bin/env python3
"""Runner pro cloudovou službu OpenAI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .cloud_base import CloudASRRunner


class OpenAICloudRunner(CloudASRRunner):
    service_name = "openai"

    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        self.model = config.get("model", config.get("name", "gpt-4o-transcribe"))
        self.api_key = self.get_env_or_config("api_key", "OPENAI_API_KEY")

    def transcribe_file(self, audio_path: Path) -> tuple[str, Any]:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("OpenAI cloud runner potrebuje balicek openai.") from exc

        client = OpenAI(api_key=self.get_env_or_config("api_key", "OPENAI_API_KEY"))
        with audio_path.open("rb") as audio:
            response = client.audio.transcriptions.create(
                model=self.model,
                file=audio,
                response_format="json",
            )
        return getattr(response, "text", ""), response


def build_runner(config: dict[str, Any]):
    return OpenAICloudRunner(config)

