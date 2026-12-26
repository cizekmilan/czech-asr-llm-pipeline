#!/usr/bin/env python3
"""Diarizace mluvčích (pyannote) a rozdělení finálního přepisu na promluvy.

Diarizace se do ASR ani LLM nepromítá: LLM zpřesňuje text úseků stejně jako
bez diarizace a mluvčí se k výslednému textu přiřadí až potom.

1. pyannote určí na celé nahrávce časové úseky jednotlivých mluvčích,
2. slova referenční ASR varianty (Parakeet, má přesné časy slov) dostanou
   mluvčího podle největšího časového překryvu,
3. finální text LLM se slovo po slovu zarovná na slova referenční varianty
   a převezme jejich mluvčí,
4. text se rozdělí v místech změny mluvčího a navazující promluvy stejného
   mluvčího se spojí i přes hranice úseků.
"""

from __future__ import annotations

import difflib
import os
import re
from typing import Any

DIARIZATION_MODEL = os.getenv("DIARIZATION_MODEL", "pyannote/speaker-diarization-community-1")
# Model community-1 vyžaduje pyannote.audio 4.x (konfigurace obsahuje např. PLDA).
MIN_PYANNOTE_MAJOR = 4

# pyannote.audio 4.x standardně odesílá anonymní telemetrii o použití modelů
# a pipeline (OpenTelemetry). Ve službě ji vypínáme; proměnnou lze v prostředí
# explicitně přepsat.
os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "false")

_PIPELINE: Any | None = None


def load_diarization_pipeline(device: str) -> Any:
    """Načte pyannote pipeline jednou pro celý worker."""
    global _PIPELINE
    if _PIPELINE is not None:
        return _PIPELINE

    import torch
    from importlib.metadata import version

    installed = version("pyannote.audio")
    if int(installed.split(".")[0]) < MIN_PYANNOTE_MAJOR:
        raise RuntimeError(
            f"Diarizační model {DIARIZATION_MODEL} vyžaduje pyannote.audio>={MIN_PYANNOTE_MAJOR}, "
            f"nainstalováno {installed}."
        )
    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(DIARIZATION_MODEL, token=os.getenv("HF_TOKEN"))
    if pipeline is None:
        raise RuntimeError(
            f"Diarizační model {DIARIZATION_MODEL} se nepodařilo načíst "
            "(chybí HF_TOKEN nebo přístup k gated repozitáři na Hugging Face)."
        )
    pipeline.to(torch.device(device))
    _PIPELINE = pipeline
    return pipeline


def diarize(audio_file: str, device: str, num_speakers: int | None = None) -> list[dict[str, Any]]:
    """Vrátí časové úseky mluvčích seřazené podle času.

    num_speakers=None nebo 0 nechá počet mluvčích odhadnout pyannote.
    Mluvčí jsou přejmenováni na SPEAKER_00, SPEAKER_01, … v pořadí,
    v jakém poprvé promluví.
    """
    import soundfile as sf
    import torch

    pipeline = load_diarization_pipeline(device)
    # Audio předáváme jako tensor, aby pyannote nezáviselo na dekodérech
    # torchaudio/torchcodec; worker už audio převedl na mono 16 kHz.
    audio, sample_rate = sf.read(audio_file, dtype="float32", always_2d=True)
    waveform = torch.from_numpy(audio.T.copy())
    kwargs = {"num_speakers": int(num_speakers)} if num_speakers else {}
    output = pipeline({"waveform": waveform, "sample_rate": sample_rate}, **kwargs)

    # Exkluzivní diarizace nemá překryvy řeči, každý okamžik patří jednomu mluvčímu.
    annotation = output.exclusive_speaker_diarization

    turns = [
        {"start": float(segment.start), "end": float(segment.end), "speaker": str(label)}
        for segment, _, label in annotation.itertracks(yield_label=True)
    ]
    turns.sort(key=lambda turn: (turn["start"], turn["end"]))
    return relabel_speakers(turns)


def relabel_speakers(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Přejmenuje mluvčí na SPEAKER_00, SPEAKER_01, … podle prvního výskytu.

    Označení UNKNOWN (bez úseků diarizace) zůstává beze změny.
    """
    mapping: dict[str, str] = {"UNKNOWN": "UNKNOWN"}
    for turn in turns:
        mapping.setdefault(turn["speaker"], f"SPEAKER_{len(mapping) - 1:02d}")
    return [{**turn, "speaker": mapping[turn["speaker"]]} for turn in turns]


def speaker_for_interval(start: float, end: float, turns: list[dict[str, Any]]) -> str | None:
    """Mluvčí s největším překryvem; bez překryvu nejbližší úsek mluvčího."""
    if not turns:
        return None
    best_speaker, best_overlap = None, 0.0
    for turn in turns:
        overlap = min(end, turn["end"]) - max(start, turn["start"])
        if overlap > best_overlap:
            best_speaker, best_overlap = turn["speaker"], overlap
    if best_speaker is not None:
        return best_speaker
    middle = (start + end) / 2
    nearest = min(
        turns,
        key=lambda turn: 0.0 if turn["start"] <= middle <= turn["end"]
        else min(abs(turn["start"] - middle), abs(turn["end"] - middle)),
    )
    return nearest["speaker"]


def _word_key(word: str) -> str:
    return re.sub(r"[^\w]", "", word.lower())


def _reference_words(asr_output: dict[str, Any], start: float, end: float) -> list[dict[str, Any]]:
    """Slova první ASR varianty, která v daném úseku nějaká slova má.

    Varianty jsou v pořadí TRANSCRIPTION_TASKS, tedy Parakeet jako první.
    """
    for transcription in asr_output.get("transcriptions", []):
        words = [
            word
            for segment in transcription.get("segments") or []
            for word in segment.get("words") or []
            if start <= (float(word["start"]) + float(word["end"])) / 2 <= end
        ]
        if words:
            return sorted(words, key=lambda word: float(word["start"]))
    return []


def _label_tokens(
    tokens: list[str], reference: list[dict[str, Any]]
) -> list[tuple[str | None, dict[str, Any] | None]]:
    """Přiřadí každému slovu finálního textu mluvčí a slovo reference."""
    labelled: list[tuple[str | None, dict[str, Any] | None]] = [(None, None)] * len(tokens)
    matcher = difflib.SequenceMatcher(
        None,
        [_word_key(token) for token in tokens],
        [_word_key(str(word.get("word", ""))) for word in reference],
        autojunk=False,
    )
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag not in ("equal", "replace") or j2 <= j1:
            continue
        for offset in range(i2 - i1):
            # u "replace" různé délky rozložíme slova reference rovnoměrně
            ref_index = j1 + min(j2 - j1 - 1, offset * (j2 - j1) // (i2 - i1))
            word = reference[ref_index]
            labelled[i1 + offset] = (word.get("speaker"), word)
    return labelled


def build_speaker_turns(
    final_segments: list[dict[str, Any]],
    asr_output: dict[str, Any],
    turns: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Rozdělí finální segmenty LLM na promluvy mluvčích.

    Vrací seznam {"speaker", "start", "end", "text"} v časovém pořadí;
    po sobě jdoucí promluvy stejného mluvčího jsou spojené. Mluvčí jsou
    očíslováni podle prvního výskytu ve výsledných promluvách.
    """
    result: list[dict[str, Any]] = []

    def append(speaker: str, start: float, end: float, words: list[str]) -> None:
        text = " ".join(words).strip()
        if not text:
            return
        if result and result[-1]["speaker"] == speaker:
            result[-1]["end"] = max(result[-1]["end"], end)
            result[-1]["text"] = f"{result[-1]['text']} {text}"
        else:
            result.append({"speaker": speaker, "start": start, "end": end, "text": text})

    for segment in sorted(final_segments, key=lambda item: float(item["start"])):
        seg_start, seg_end = float(segment["start"]), float(segment["end"])
        tokens = str(segment.get("text", "")).split()
        if not tokens:
            continue
        fallback = speaker_for_interval(seg_start, seg_end, turns) or "UNKNOWN"

        reference = [
            {**word, "speaker": speaker_for_interval(float(word["start"]), float(word["end"]), turns)}
            for word in _reference_words(asr_output, seg_start, seg_end)
        ]
        labelled = _label_tokens(tokens, reference) if reference else [(None, None)] * len(tokens)

        # Slova bez protějšku v referenci převezmou mluvčího předchozího slova,
        # na začátku úseku prvního známého (jinak převažujícího v úseku).
        speakers = [speaker for speaker, _ in labelled]
        first_known = next((speaker for speaker in speakers if speaker), fallback)
        previous = first_known
        for index, speaker in enumerate(speakers):
            if speaker is None:
                speakers[index] = previous
            previous = speakers[index]

        # Skupiny po sobě jdoucích slov stejného mluvčího; časy z reference,
        # u skupiny bez slov reference navazují na předchozí skupinu.
        groups: list[tuple[str, list[str], float | None, float | None]] = []
        for token, speaker, (_, word) in zip(tokens, speakers, labelled):
            if not groups or groups[-1][0] != speaker:
                groups.append((speaker, [], None, None))
            group_speaker, words, start, end = groups[-1]
            words.append(token)
            if word is not None:
                start = float(word["start"]) if start is None else start
                end = float(word["end"])
            groups[-1] = (group_speaker, words, start, end)

        last_end = seg_start
        for index, (speaker, words, start, end) in enumerate(groups):
            start = last_end if start is None else start
            if end is None:
                end = seg_end if index == len(groups) - 1 else start
            append(speaker, start, end, words)
            last_end = end

    # Přečíslování až podle výsledných promluv: první úsek pyannote může být
    # bez přepsaných slov (např. krátké „haló“ nebo šum) a výstup by pak
    # začínal mluvčím SPEAKER_01.
    return relabel_speakers(result)
