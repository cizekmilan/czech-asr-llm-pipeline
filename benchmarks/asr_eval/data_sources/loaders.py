#!/usr/bin/env python3
"""Načítá lokální WAV+TXT a Common Voice datasety pro benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np


@dataclass
class Sample:
    id: str
    audio: np.ndarray
    sampling_rate: int
    reference: str
    audio_path: str | None = None
    load_error: str | None = None


def _require_package(import_name: str, install_name: str | None = None) -> None:
    try:
        __import__(import_name)
    except ImportError as exc:
        package = install_name or import_name
        raise RuntimeError(f"Chybí balíček '{package}'. Nainstaluj ho v benchmark .venv.") from exc


def to_mono_float32(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if np.issubdtype(audio.dtype, np.integer):
        audio = audio.astype(np.float32) / max(1, np.iinfo(audio.dtype).max)
    else:
        audio = audio.astype(np.float32, copy=False)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1.0:
        audio = audio / peak
    return audio


def resolve_path(project_dir: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_dir / path


def load_local_dir(config: dict, project_dir: Path) -> Iterator[Sample]:
    _require_package("soundfile")
    import soundfile as sf

    data_dir = resolve_path(project_dir, config.get("path", "data/local/raw"))
    if not data_dir.exists():
        raise FileNotFoundError(f"Adresář s lokálními daty nenalezen: {data_dir}")

    extensions = config.get("audio_extensions", [".wav"])
    extensions = [ext.lower() if str(ext).startswith(".") else f".{str(ext).lower()}" for ext in extensions]
    recursive = bool(config.get("recursive", False))
    candidates = data_dir.rglob("*") if recursive else data_dir.glob("*")
    audio_paths = sorted(
        path
        for path in candidates
        if path.is_file() and path.suffix.lower() in extensions
    )
    if not audio_paths:
        raise FileNotFoundError(f"V adresáři nejsou žádná audio data ({', '.join(extensions)}): {data_dir}")

    max_samples = config.get("max_samples")
    if max_samples is not None:
        audio_paths = audio_paths[:int(max_samples)]

    for audio_path in audio_paths:
        text_path = audio_path.with_name(f"{audio_path.stem}_ref.txt")
        if not text_path.exists():
            yield Sample(
                id=audio_path.stem,
                audio=np.empty(0, dtype=np.float32),
                sampling_rate=16000,
                reference="",
                audio_path=str(audio_path),
                load_error=f"Chyb\u00ed p\u0159epis: {text_path.name}",
            )
            continue

        try:
            reference = text_path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError) as exc:
            yield Sample(
                id=audio_path.stem,
                audio=np.empty(0, dtype=np.float32),
                sampling_rate=16000,
                reference="",
                audio_path=str(audio_path),
                load_error=f"Nelze na\u010d\u00edst referenci {text_path.name}: {exc}",
            )
            continue

        audio, sr = sf.read(audio_path, always_2d=False)
        yield Sample(
            id=audio_path.stem,
            audio=to_mono_float32(audio),
            sampling_rate=int(sr),
            reference=reference,
            audio_path=str(audio_path),
        )

def load_common_voice(config: dict, project_dir: Path) -> Iterator[Sample]:
    _require_package("datasets")
    from datasets import Audio, load_dataset

    load_kwargs = {}
    if config.get("data_dir"):
        load_kwargs["data_dir"] = config["data_dir"]

    dataset = load_dataset(
        config["dataset"],
        config.get("config"),
        split=config.get("split", "test"),
        streaming=bool(config.get("streaming", False)),
        **load_kwargs,
    )
    max_samples = config.get("max_samples")
    if max_samples is not None:
        dataset = dataset.take(max_samples) if config.get("streaming") else dataset.select(range(max_samples))

    audio_column = config.get("audio_column", "audio")
    text_column = config.get("text_column", "sentence")
    dataset = dataset.cast_column(audio_column, Audio(sampling_rate=None))

    for index, row in enumerate(dataset):
        audio_obj = row[audio_column]
        sample_id = str(row.get("path") or row.get("client_id") or f"cv_{index:06d}")
        yield Sample(
            id=sample_id,
            audio=to_mono_float32(audio_obj["array"]),
            sampling_rate=int(audio_obj["sampling_rate"]),
            reference=str(row[text_column]).strip(),
            audio_path=str(row.get("path")) if row.get("path") else None,
        )


def load_samples(config: dict, project_dir: Path) -> Iterator[Sample]:
    dataset_type = config["type"]
    if dataset_type == "local_dir":
        return load_local_dir(config, project_dir)
    if dataset_type == "common_voice":
        return load_common_voice(config, project_dir)
    raise ValueError(f"Neznámý dataset type: {dataset_type}")
