#!/usr/bin/env python3
"""Runner pro vlastní STARNET ASR přes asynchronní REST API."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import requests

from .cloud_base import CloudASRRunner


class StarnetAsrApiRunner(CloudASRRunner):
    """Runner pro asynchronní REST API vlastního STARNET ASR."""

    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        self.base_url = str(config.get("base_url", "http://asr-server.example.com:4001")).rstrip("/")
        self.api_key_env = str(config.get("api_key_env", "STARNET_ASR_API_KEY"))
        self.priority = str(config.get("priority", "normal"))
        self.poll_interval_sec = float(config.get("poll_interval_sec", 2.0))
        self.timeout_sec = float(config.get("timeout_sec", 3600.0))
        # Opakovat pouze dočasné transportní chyby; HTTP odpovědi (včetně 500/502)
        # jsou skutečné chyby API a runner je nemá maskovat.
        self.transport_retries = max(0, int(config.get("transport_retries", 3)))
        self.transport_retry_backoff_sec = max(
            0.0, float(config.get("transport_retry_backoff_sec", 1.0))
        )
        self._processing_seconds: float | None = None
        self._duration_seconds: float | None = None

    def _request_json(
        self,
        session: requests.Session,
        method: str,
        url: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Provede HTTP požadavek, zkontroluje stav a vrátí JSON objekt."""
        for attempt in range(self.transport_retries + 1):
            try:
                response = session.request(
                    method,
                    url,
                    timeout=self.timeout_sec,
                    **kwargs,
                )
                response.raise_for_status()
            except requests.exceptions.HTTPError as exc:
                body = exc.response.text if exc.response is not None else str(exc)
                raise RuntimeError(
                    f"STARNET ASR API HTTP {exc.response.status_code if exc.response is not None else '?'}: {body}"
                ) from exc
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout, requests.exceptions.ChunkedEncodingError) as exc:
                if attempt >= self.transport_retries:
                    raise RuntimeError(f"STARNET ASR API request failed: {exc}") from exc
                delay = self.transport_retry_backoff_sec * (2**attempt)
                print(
                    f"[starnet_asr_api] transport error {type(exc).__name__}; "
                    f"retry {attempt + 1}/{self.transport_retries} in {delay:.1f}s",
                    flush=True,
                )
                if delay:
                    time.sleep(delay)
            except requests.exceptions.RequestException as exc:
                raise RuntimeError(f"STARNET ASR API request failed: {exc}") from exc
            else:
                break

        try:
            payload = response.json()
        except ValueError as exc:
            raise RuntimeError(
                f"STARNET ASR API returned invalid JSON ({response.status_code}): "
                f"{response.text[:500]}"
            ) from exc

        if not isinstance(payload, dict):
            raise RuntimeError(f"STARNET ASR API returned JSON of unexpected type: {type(payload).__name__}")
        return payload

    def transcribe_file(self, path: Path) -> tuple[str, Any]:
        api_key = os.environ.get(self.api_key_env)
        if not api_key:
            raise RuntimeError(f"Chybi promenna prostredi {self.api_key_env} s Bearer API klicem.")

        headers = {"Authorization": f"Bearer {api_key}"}
        with requests.Session() as session:
            session.headers.update(headers)

            # requests sám sestaví multipart/form-data včetně boundary.
            with path.open("rb") as audio:
                created = self._request_json(
                    session,
                    "POST",
                    f"{self.base_url}/jobs",
                    files={"file": (path.name, audio, "audio/wav")},
                    data={
                        "priority": self.priority,
                        "diarization": "false",
                    },
                )

            job_id = created.get("job_id") or created.get("id")
            if not job_id:
                raise RuntimeError(f"API nevratilo job_id: {created}")

            # Jeden soubor se odešle a jeho job se dokončí před odesláním dalšího.
            deadline = time.monotonic() + self.timeout_sec
            last_state = None
            while time.monotonic() < deadline:
                # Bez keep-alive: uvicorn zavírá nečinné spojení po 5s a poll
                # ve stejném intervalu narážel na právě zavírané spojení
                # (ConnectionError). Nové spojení pro každý poll souběh odstraní.
                status = self._request_json(
                    session,
                    "GET",
                    f"{self.base_url}/jobs/{job_id}",
                    headers={"Connection": "close"},
                )
                state = status.get("status")
                if state != last_state and state not in {"completed", "failed", "canceled"}:
                    if state == "queued":
                        eta = status.get("eta_seconds")
                        eta_text = f"{float(eta):.1f}s" if eta is not None else "neuvedeno"
                        print(f"[starnet_asr_api] job={job_id} status=queued eta={eta_text}", flush=True)
                    else:
                        print(f"[starnet_asr_api] job={job_id} status={state}", flush=True)
                    last_state = state

                if state == "completed":
                    text = status.get("transcription_text")
                    if text is None:
                        raise RuntimeError(f"Dokonceny job nema transcription_text: {status}")

                    processing_seconds = status.get("processing_seconds")
                    duration_seconds = status.get("duration_seconds")
                    if processing_seconds is None or duration_seconds is None:
                        raise RuntimeError(
                            f"Dokonceny job nema casove metriky: {status}"
                        )

                    # Čistý čas workeru, bez čekání ve frontě, pro výpočet RTFx.
                    self._processing_seconds = float(processing_seconds)
                    self._duration_seconds = float(duration_seconds)
                    print(
                        f"[starnet_asr_api] job={job_id} status=completed "
                        f"processing={self._processing_seconds:.2f}s",
                        flush=True,
                    )
                    return str(text).strip(), status

                if state in {"failed", "canceled"}:
                    print(f"[starnet_asr_api] job={job_id} status={state}", flush=True)
                    raise RuntimeError(f"ASR job {job_id} skoncil stavem {state}: {status}")

                time.sleep(self.poll_interval_sec)

        raise TimeoutError(f"Job {job_id} nedokoncil do {self.timeout_sec} s.")

    def transcribe(self, *args, **kwargs) -> str:
        self._processing_seconds = None
        self._duration_seconds = None
        text = super().transcribe(*args, **kwargs)
        if self._processing_seconds is not None:
            # CloudASRRunner mezitím uložil čas klienta. Nahradíme jej časem workeru
            # a opravenou hodnotu zapíšeme i do metadat cache.
            self.last_result_info["inference_elapsed_sec"] = self._processing_seconds
            self.last_result_info["api_duration_sec"] = self._duration_seconds
            # Při vypnuté cache CloudASRRunner metadata nezapisuje, takže
            # zde není co znovu načítat ani přepisovat.
            if self.cache_enabled:
                stem = self.last_result_info.get("cache_stem")
                if stem:
                    metadata_path = self.metadata_path(stem)
                    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                    metadata["inference_elapsed_sec"] = self._processing_seconds
                    metadata["api_duration_sec"] = self._duration_seconds
                    self.write_metadata(stem, metadata)
        return text


def build_runner(config: dict[str, Any]):
    if config.get("runner") != "starnet_asr_api":
        raise ValueError(f"Neznamy runner: {config.get('runner')}")
    return StarnetAsrApiRunner(config)