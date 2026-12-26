#!/usr/bin/env python3
"""Runner pro cloudovou službu Google Speech."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .cloud_base import CloudASRRunner


class GoogleCloudRunner(CloudASRRunner):
    service_name = "google"

    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        self.model = config.get("model", config.get("name", "chirp_3"))
        self.location = config.get("location", "eu")
        self.language_codes = config.get("language_codes", [self.language])

    def transcribe_file(self, audio_path: Path) -> tuple[str, Any]:
        try:
            from google.api_core.client_options import ClientOptions
            from google.cloud.speech_v2 import SpeechClient
            from google.cloud.speech_v2.types import cloud_speech
            from google.oauth2 import service_account
            from google.protobuf.json_format import MessageToDict
        except ImportError as exc:
            raise RuntimeError("Google cloud runner potrebuje google-cloud-speech a google-auth.") from exc

        credentials_path = self.config.get("credentials_path") or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
        if not credentials_path:
            raise RuntimeError(
                "Chybi GOOGLE_APPLICATION_CREDENTIALS. Nastav environment variable nebo model.credentials_path."
            )
        credentials = service_account.Credentials.from_service_account_file(credentials_path)
        project_id = credentials.project_id
        if not project_id:
            raise RuntimeError("Google credentials neobsahuji project_id.")

        client = SpeechClient(
            credentials=credentials,
            client_options=ClientOptions(api_endpoint=f"{self.location}-speech.googleapis.com"),
        )
        audio_content = audio_path.read_bytes()
        request = cloud_speech.RecognizeRequest(
            recognizer=f"projects/{project_id}/locations/{self.location}/recognizers/_",
            config=cloud_speech.RecognitionConfig(
                auto_decoding_config=cloud_speech.AutoDetectDecodingConfig(),
                language_codes=self.language_codes,
                model=self.model,
            ),
            content=audio_content,
        )
        response = client.recognize(request=request)
        transcript = "\n".join(
            result.alternatives[0].transcript
            for result in response.results
            if result.alternatives
        )
        response_json = MessageToDict(response._pb, preserving_proto_field_name=True)
        return transcript, response_json


def build_runner(config: dict[str, Any]):
    return GoogleCloudRunner(config)
