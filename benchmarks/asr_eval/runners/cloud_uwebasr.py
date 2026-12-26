#!/usr/bin/env python3
"""Runner pro cloudovou službu UWebASR."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .cloud_base import CloudASRRunner


class UWebASRCloudRunner(CloudASRRunner):
    service_name = "uwebasr"

    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        self.url = config.get("url", "https://uwebasr.zcu.cz/api/v2/lindat/malach/cs")

    def transcribe_file(self, audio_path: Path) -> tuple[str, Any]:
        try:
            import requests
        except ImportError as exc:
            raise RuntimeError("UWebASR runner potrebuje balicek requests.") from exc

        with audio_path.open("rb") as audio:
            response = requests.post(
                self.url,
                files={"audio": (audio_path.name, audio, "audio/wav")},
                timeout=self.timeout_seconds,
            )
        response.raise_for_status()
        transcript = " ".join(line.strip() for line in response.text.splitlines() if line.strip())
        response_json = {
            "status_code": response.status_code,
            "headers": dict(response.headers),
            "text": response.text,
        }
        return transcript, response_json


def build_runner(config: dict[str, Any]):
    return UWebASRCloudRunner(config)
