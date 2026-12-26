#!/usr/bin/env python3
"""Poskytuje společnou logiku cloudových ASR runnerů a jejich cache."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np


def cache_slug(value: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(value)).strip("._-")
    return value or "unknown"

class CloudASRRunner:
    service_name = "cloud"

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.name = config.get("name", self.service_name)
        self.language = config.get("language", "cs-CZ")
        self.cache_enabled = bool(config.get("cache", True))
        model_name = config.get("model") or config.get("name") or self.service_name
        dataset_name = config.get("_cache_dataset", "local")
        default_cache_dir = Path("data/cloud") / cache_slug(dataset_name) / cache_slug(self.service_name) / cache_slug(model_name)
        self.cache_dir = Path(config.get("cache_dir", default_cache_dir))
        self.metadata_cache_dir = Path(config.get("metadata_cache_dir", self.cache_dir / "metadata"))
        self.timeout_seconds = int(config.get("timeout_seconds", 300))
        self.last_result_info: dict[str, Any] = {}
        if self.cache_enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_cache_dir.mkdir(parents=True, exist_ok=True)

    def model_id(self) -> str:
        return str(getattr(self, "model", None) or self.config.get("model") or self.name)

    def cache_stem(self, sample_id: str, segment_index: int | None, segment_count: int | None) -> str:
        # HF datasety mohou mít v sample_id absolutní cestu k audio cache.
        # Sanitizace zabrání tomu, aby se cesta stala částí cesty k cache souboru.
        safe_sample_id = cache_slug(sample_id)
        if segment_count and segment_count > 1 and segment_index is not None:
            return f"{safe_sample_id}_seg{segment_index:04d}_{self.service_name}"
        return f"{safe_sample_id}_{self.service_name}"

    def transcript_path(self, stem: str) -> Path:
        return self.cache_dir / f"{stem}.txt"

    def metadata_path(self, stem: str) -> Path:
        return self.metadata_cache_dir / f"{stem}.json"
    def sha256_file(self, path: str | Path | None) -> str | None:
        if path is None:
            return None
        file_path = Path(path)
        digest = hashlib.sha256()
        with file_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def sha256_text(self, value: str | None) -> str | None:
        if value is None:
            return None
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    def sha256_audio(self, audio: Any | None) -> str | None:
        if audio is None:
            return None
        array = np.asarray(audio, dtype=np.float32)
        return hashlib.sha256(array.tobytes()).hexdigest()

    def cache_identity(
        self,
        original_audio_path: str | None,
        reference: str | None,
        segment_start_sec: float | None,
        segment_end_sec: float | None,
        audio: Any | None = None,
    ) -> dict[str, Any]:
        source_hash = None
        if original_audio_path and Path(original_audio_path).is_file():
            source_hash = self.sha256_file(original_audio_path)
        else:
            # HF datasety mohou vracet cestu z cache jiného stroje. V takovém
            # případě identitu určíme z audio pole, které už máme v paměti.
            source_hash = self.sha256_audio(audio)
        return {
            "service": self.service_name,
            "model": self.model_id(),
            "language": self.language,
            "source_audio_sha256": source_hash,
            "reference_sha256": self.sha256_text(reference),
            "segment_start_sec": segment_start_sec,
            "segment_end_sec": segment_end_sec,
        }

    def invalid_cache_reasons(self, metadata: dict[str, Any], identity: dict[str, Any]) -> list[str]:
        reasons = []
        if metadata.get("inference_elapsed_sec", metadata.get("elapsed_sec")) is None:
            reasons.append("missing inference_elapsed_sec")
        for key, expected in identity.items():
            if metadata.get(key) != expected:
                reasons.append(f"{key} changed")
        return reasons

    def purge_stale_sample_cache(self, sample_id: str, source_audio_sha256: str | None) -> None:
        if not source_audio_sha256:
            return

        safe_sample_id = cache_slug(sample_id)
        metadata_paths = list(
            self.metadata_cache_dir.glob(f"{safe_sample_id}_{self.service_name}.json")
        )
        metadata_paths.extend(
            self.metadata_cache_dir.glob(f"{safe_sample_id}_seg*_{self.service_name}.json")
        )
        has_stale_audio = False
        for metadata_path in metadata_paths:
            metadata = self.load_metadata(metadata_path.stem)
            if (
                metadata
                and metadata.get("sample_id") == sample_id
                and metadata.get("source_audio_sha256") != source_audio_sha256
            ):
                has_stale_audio = True
                break

        if not has_stale_audio:
            return

        transcript_paths = list(
            self.cache_dir.glob(f"{safe_sample_id}_{self.service_name}.txt")
        )
        transcript_paths.extend(
            self.cache_dir.glob(f"{safe_sample_id}_seg*_{self.service_name}.txt")
        )
        for cache_path in [*metadata_paths, *transcript_paths]:
            cache_path.unlink(missing_ok=True)

        print(
            f"[{self.service_name}] source audio changed, "
            f"cleared stale cache for sample {sample_id}"
        )

    def write_wav(self, path: Path, audio_16k, sampling_rate: int) -> None:
        try:
            import soundfile as sf
        except ImportError as exc:
            raise RuntimeError("Cloud runner potrebuje balicek soundfile pro zapis WAV segmentu.") from exc

        audio = np.asarray(audio_16k, dtype=np.float32)
        sf.write(path, audio, sampling_rate, subtype="PCM_16")

    def load_metadata(self, stem: str) -> dict[str, Any] | None:
        metadata_path = self.metadata_path(stem)
        if not metadata_path.exists():
            return None
        try:
            return json.loads(metadata_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None

    def write_metadata(self, stem: str, metadata: dict[str, Any]) -> None:
        self.metadata_path(stem).write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )

    def transcribe(
        self,
        audio_16k,
        sampling_rate: int = 16000,
        sample_id: str | None = None,
        segment_index: int | None = None,
        segment_count: int | None = None,
        segment_start_sec: float | None = None,
        segment_end_sec: float | None = None,
        original_audio_path: str | None = None,
        reference: str | None = None,
        **_: Any,
    ) -> str:
        if not sample_id:
            raise ValueError("Cloud runner potrebuje sample_id kvuli cache transkriptu.")

        stem = self.cache_stem(sample_id, segment_index, segment_count)
        transcript_path = self.transcript_path(stem)
        identity = (
            self.cache_identity(
                original_audio_path,
                reference,
                segment_start_sec,
                segment_end_sec,
                audio=audio_16k,
            )
            if self.cache_enabled
            else {}
        )
        if self.cache_enabled:
            self.purge_stale_sample_cache(
                sample_id,
                identity.get("source_audio_sha256"),
            )
        self.last_result_info = {
            "runner_kind": "cloud",
            "service": self.service_name,
            "cache_stem": stem,
            "transcript_path": str(transcript_path),
            "metadata_path": str(self.metadata_path(stem)),
        }
        if self.cache_enabled and transcript_path.exists():
            metadata = self.load_metadata(stem)
            if metadata is None:
                raise RuntimeError(
                    f"Transcript cache exists but metadata is missing: {transcript_path}. "
                    f"Expected metadata file: {self.metadata_path(stem)}."
                )
            invalid_reasons = self.invalid_cache_reasons(metadata, identity)
            if not invalid_reasons:
                self.last_result_info["inference_elapsed_sec"] = metadata.get("inference_elapsed_sec") or metadata["elapsed_sec"]
                print(f"[{self.service_name}] transcript exists, skipping paid API: {transcript_path}")
                return transcript_path.read_text(encoding="utf-8").strip()
            print(
                f"[{self.service_name}] transcript cache is stale ({'; '.join(invalid_reasons)}), "
                "calling API again."
            )

        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                temp_path = Path(temp_file.name)
            self.write_wav(temp_path, audio_16k, sampling_rate)
            request_start = time.perf_counter()
            transcript, _response = self.transcribe_file(temp_path)
            inference_elapsed_sec = time.perf_counter() - request_start
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
        transcript = transcript.strip()
        metadata = {
            "runner_kind": "cloud",
            **identity,
            "sample_id": sample_id,
            "segment_index": segment_index,
            "segment_count": segment_count,
            "sampling_rate": sampling_rate,
            "inference_elapsed_sec": inference_elapsed_sec,
            "transcript_path": str(transcript_path),
            "source_audio_path": original_audio_path,
            "created_at_unix": time.time(),
        }
        self.last_result_info.update(metadata)
        if self.cache_enabled:
            transcript_path.write_text(transcript, encoding="utf-8")
            # Surové odpovědi poskytovatelů se záměrně neukládají.
            self.write_metadata(stem, metadata)
        return transcript

    def get_env_or_config(self, config_key: str, env_name: str) -> str:
        value = self.config.get(config_key) or os.environ.get(env_name)
        if not value:
            raise RuntimeError(f"Chybi {env_name}. Nastav environment variable nebo model.{config_key} v konfiguraci.")
        return str(value)

    def transcribe_file(self, audio_path: Path) -> tuple[str, Any]:
        raise NotImplementedError
