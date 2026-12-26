#!/usr/bin/env python3

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2026-02-18

"""
Více-násobný přepis: 3–4 faster-whisper modely
-----------------------------------------------
- Načte WAV soubor
- Postupně přepíše audio více modely faster-whisper (CT2 formát)
- Každý přepis se uloží do vlastní proměnné
- Nakonec všechny vypíše
"""


import os
import sys
import tempfile
import gc
from bisect import bisect_right
from typing import Any, Dict, List, Tuple
from dotenv import load_dotenv

# potlačení vybraných varování (ještě před importem)
import warnings
warnings.filterwarnings("ignore", message=".*TF32.*disabled.*")
warnings.filterwarnings("ignore", message="std\\(\\): degrees of freedom is <= 0")
warnings.filterwarnings("ignore", message=".*torchaudio.*deprecated.*")
warnings.filterwarnings("ignore", category=UserWarning, module="torchaudio._backend")

import pyarrow as pa
if not hasattr(pa, "PyExtensionType"):
    pa.PyExtensionType = pa.ExtensionType

from nemo.utils import logging as nemo_logging
# Pri ladeni lze rucne prepnout ERROR na WARNING.
nemo_logging.setLevel(nemo_logging.WARNING)

import torch
import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel

# NeMo 2.7 stale API compatibility with NumPy 2.x.
if not hasattr(np, "sctypes"):
    np.sctypes = {
        "int": [np.int8, np.int16, np.int32, np.int64],
        "uint": [np.uint8, np.uint16, np.uint32, np.uint64],
        "float": [np.float16, np.float32, np.float64],
        "complex": [np.complex64, np.complex128],
        "others": [np.bool_],
    }
from misc import print_cuda_debug_info, truncate
from audio_segmentation import AudioChunk, iter_speech_chunks
from diarization import diarize, load_diarization_pipeline


# Wrapper kolem torch.load() pro zachování zpětné kompatibility.
# Novější PyTorch / Lightning používají výchozí parametr weights_only=True,
# který omezuje načítání pouze na váhy modelu. Některé starší checkpointy
# (např. z pyannote nebo NeMo) ale obsahují i další objekty potřebné
# pro správnou inicializaci.
# Vynucením weights_only=False umožňujeme korektní načtení těchto checkpointů
# a jednotné chování v celém projektu.
_original_torch_load = torch.load

def torch_load_compat(*args, **kwargs):
    kwargs["weights_only"] = False
    return _original_torch_load(*args, **kwargs)

torch.load = torch_load_compat

load_dotenv()
MODELS_DIR = os.getenv("MODELS_DIR")  # např. models/ct2

# [EXPERIMENTÁLNÍ] Společné VAD úseky: Parakeet i Faster-Whisper přepisují stejné
# úseky řeči ze Silero VAD a LLM refiner páruje varianty podle úseků místo podle
# časů slov. Lze vypnout (ASR_SHARED_CHUNKS=false) pro A/B srovnání s původním
# párováním.
ASR_SHARED_CHUNKS = os.getenv("ASR_SHARED_CHUNKS", "true").strip().lower() in {"1", "true", "yes"}
# Kolik VAD úseků se předá do jednoho volání Parakeet transcribe() (default=32)
# a s jakou velikostí dávky (default=1, tj. model vidí vždy jen jeden úsek a
# špička VRAM odpovídá zpracování po jednom úseku).
PARAKEET_CHUNKS_PER_CALL = max(1, int(os.getenv("PARAKEET_CHUNKS_PER_CALL", "32")))
PARAKEET_BATCH_SIZE = max(1, int(os.getenv("PARAKEET_BATCH_SIZE", "1")))
# Sousední VAD úseky se spojují do celků nejvýše SHARED_CHUNK_MAX_SEC (default=29,
# tj. do jednoho 30s okna Whisperu), ale ne přes pauzu delší než
# SHARED_CHUNK_MAX_GAP_SEC (default=2.0). Krátké samostatné úseky vedly
# u Parakeet k chybné detekci jazyka a u Whisperu k halucinacím na tichu.
SHARED_CHUNK_MAX_SEC = float(os.getenv("SHARED_CHUNK_MAX_SEC", "29"))
SHARED_CHUNK_MAX_GAP_SEC = float(os.getenv("SHARED_CHUNK_MAX_GAP_SEC", "2.0"))
# Úsek kratší než SHARED_CHUNK_MIN_SEC (default=5) se připojí k bližšímu sousedovi,
# pokud je pauza do SHARED_CHUNK_SHORT_MAX_GAP_SEC (default=5.0).
SHARED_CHUNK_MIN_SEC = float(os.getenv("SHARED_CHUNK_MIN_SEC", "5"))
SHARED_CHUNK_SHORT_MAX_GAP_SEC = float(os.getenv("SHARED_CHUNK_SHORT_MAX_GAP_SEC", "5.0"))
# Tolerance při přiřazení Whisper segmentu k úseku; začátek okna Faster-Whisper
# zaokrouhluje na 20ms rámce.
CHUNK_ASSIGN_TOLERANCE_SEC = 0.05

_MODEL_CACHE: dict[str, Any] = {}
_MODELS_INITIALIZED = False


# ===============================
#  KONSTANTY
# ===============================

HF_TOKEN = os.getenv("HF_TOKEN")
if not HF_TOKEN:
    raise RuntimeError("Chybí HF_TOKEN v .env")

# modely, které chceme použít
TRANSCRIPTION_TASKS = [
    {
        "engine": "parakeet_tdt",
        "name": "nvidia/parakeet-tdt-0.6b-v3",
        "temperature": 0.0,
        "task": "transcribe",
    },
    {
        # teplotní fallback není v aktuální verzi faster-whisper defaultně aktivní, je třeba jej definovat explicitně (konzervativně 3 hodnoty)
        "engine": "whisper",
        "path": "openai/whisper-large-v3",
        "temperature": (0.0, 0.2, 0.4),
        "repetition_penalty": 1.0,  # (default=1.0) faster-whisper; 1.0 = bez penalizace opakování
        "task": "transcribe",
    },
    # Dočasně vypnuto pro A/B test bez anglické translate nápovědy.
    #     {
    #         "engine": "whisper",
    #         "path": "openai/whisper-large-v3",
    #         "temperature": (0.0, 0.2, 0.4),
    #         "repetition_penalty": 1.0,
    #         "task": "translate",
    #         "role": "english_translation_hint",
    #     },
    # Původní alternativní běhy Whisperu – ponecháno pro pozdější aktivaci.
    # {
    #     "engine": "whisper",
    #     "path": "openai/whisper-large-v3",
    #     "temperature": 0.1,
    #     "repetition_penalty": 1.0,
    #     "task": "transcribe",
    # },
    # {
    #     "engine": "whisper",
    #     "path": "mikr/whisper-large-v3-czech-cv13",
    #     "temperature": 0.0,
    #     "repetition_penalty": 1.0,
    #     "task": "transcribe",
    # },
    # {
    #     "engine": "whisper",
    #     "path": "mikr/whisper-large-v3-czech-cv13",
    #     "temperature": 0.1,
    #     "repetition_penalty": 1.0,
    #     "task": "transcribe",
    # },
    # {
    #     "engine": "whisper",
    #     "path": "Cem13/whisper-large-v3-czech-ct2",
    #     "temperature": 0.0,
    #     "repetition_penalty": 1.0,
    #     "task": "transcribe",
    # },
]


# pomocné funkce
def detect_device(prefer_gpu: bool = True) -> str:
    """
    Vrací cpu/cuda dle detekce a preference
    """
    if prefer_gpu and torch.cuda.is_available():
        return "cuda"
    return "cpu"

def detect_ct2_weight_precision(model_dir: str) -> str:
    """
    Heuristicky určí kvantizaci CT2 modelu podle velikosti model.bin
    """
    model_bin = os.path.join(model_dir, "model.bin")
    if not os.path.isfile(model_bin):
        return "unknown (model.bin not found)"

    size_gb = os.path.getsize(model_bin) / (1024 ** 3)

    if size_gb > 5.5:
        return f"float32 (~{size_gb:.2f} GB)"
    elif size_gb > 2.5:
        return f"float16 (~{size_gb:.2f} GB)"
    elif size_gb > 1.2:
        return f"int8 (~{size_gb:.2f} GB)"
    else:
        return f"unknown (~{size_gb:.2f} GB)"



# ===========================================
#  FUNKCE: samotné přepisy přes Parakeet a FW
# ===========================================

# přepis přes faster-whisper (WhisperModel je importovaný z faster_whisper), only CT2
def _model_cache_key(engine: str, model_source: str) -> str:
    """Create a cache key independent of the transcription task."""
    normalized_source = (
        os.path.realpath(model_source)
        if os.path.isdir(model_source)
        else model_source
    )
    return f"{engine}:{normalized_source}"


def _whisper_model_source(model_path: str) -> str:
    full_path = os.path.join(MODELS_DIR, "ct2", model_path)
    return full_path if os.path.isdir(full_path) else "large-v3"


def _parakeet_model_name() -> str:
    return next(
        (
            task.get("name", "nvidia/parakeet-tdt-0.6b-v3")
            for task in TRANSCRIPTION_TASKS
            if task.get("engine") == "parakeet_tdt"
        ),
        "nvidia/parakeet-tdt-0.6b-v3",
    )


def initialize_models() -> None:
    """Nacte vsechny modely jednou pri startu dlouho zijiciho workeru."""
    global _MODELS_INITIALIZED
    if _MODELS_INITIALIZED:
        return

    device = detect_device()
    print(f"Inicializace ASR modelu (device={device})")

    for task in TRANSCRIPTION_TASKS:
        engine = task.get("engine", "whisper")
        if engine == "parakeet_tdt":
            import nemo.collections.asr as nemo_asr

            name = _parakeet_model_name()
            cache_key = _model_cache_key(engine, name)
            if cache_key in _MODEL_CACHE:
                print(f"=== Model already loaded: {name} ===")
                continue
            print(f"=== Nacitam Parakeet TDT: {name} ===")
            model = nemo_asr.models.ASRModel.from_pretrained(
                model_name=name,
                map_location=device,
            )
            from omegaconf import OmegaConf
            decoding_cfg = OmegaConf.create(
                OmegaConf.to_container(model.cfg.decoding, resolve=True)
            )
            # Alignmenty (logity každého kroku) nejsou potřeba, časy slov počítá
            # compute_timestamps z délek tokenů TDT. Uchovávání alignmentů
            # zbytečně zvyšovalo VRAM úměrně délce audia.
            decoding_cfg.preserve_alignments = False
            decoding_cfg.compute_timestamps = True
            decoding_cfg.confidence_cfg = {
                "preserve_word_confidence": False,
                "preserve_token_confidence": False,
                "preserve_frame_confidence": False,
                "aggregation": "mean",
            }
            model.change_decoding_strategy(decoding_cfg, verbose=False)
            if device == "cuda":
                model = model.half()
            model.eval()
            _MODEL_CACHE[cache_key] = model
        elif engine == "whisper":
            model_path = task["path"]
            model_source = _whisper_model_source(model_path)
            cache_key = _model_cache_key(engine, model_source)
            if cache_key in _MODEL_CACHE:
                print(f"=== Model already loaded: {model_path} ===")
                continue
            print(f"=== Nacitam Faster-Whisper: {model_source} ===")
            _MODEL_CACHE[cache_key] = WhisperModel(
                model_source,
                device="cuda" if device == "cuda" else "cpu",
                compute_type="float16" if device == "cuda" else "int8",
            )

    # Diarizace běží samostatně přes pyannote (diarization.py).
    print("=== Nacitam diarizacni pipeline (pyannote) ===")
    load_diarization_pipeline(device)

    _MODELS_INITIALIZED = True


def _get_whisper_model(model_path: str) -> Any:
    initialize_models()
    cache_key = _model_cache_key("whisper", _whisper_model_source(model_path))
    try:
        return _MODEL_CACHE[cache_key]
    except KeyError as exc:
        raise RuntimeError(f"Whisper model nebyl inicializovan: {model_path}") from exc


def _parakeet_hypotheses(transcription_result: Any) -> list[Any]:
    """Vrátí seznam hypotéz z výsledku NeMo transcribe()."""
    # NeMo 2.1 vrací dvojici (hypotheses, další výstupy), novější verze
    # mohou vracet přímo seznam hypotheses.
    hypotheses = (
        transcription_result[0]
        if isinstance(transcription_result, tuple)
        else transcription_result
    )
    return list(hypotheses or [])


def _parse_parakeet_hypothesis(
    hyp: Any,
    *,
    diarization: bool,
    offset_sec: float = 0.0,
) -> tuple[str, list[dict[str, Any]]]:
    """Převede jednu Parakeetovu hypotézu na naši strukturu a přidá offset."""
    if hyp is None:
        return "", []

    # NeMo 2.1 ukládá časové struktury do pole timestep, novější verze
    # používají timestamp.
    timestamp = (
        getattr(hyp, "timestamp", None)
        or getattr(hyp, "timestep", None)
        or {}
    )
    words = []
    for word in timestamp.get("word", []) or []:
        words.append({
            "word": str(word.get("word", "")),
            "start": float(word["start"]),
            "end": float(word["end"]),
        })

    segments = []
    for segment in timestamp.get("segment", []) or []:
        segment_out = {
            "start": float(segment["start"]),
            "end": float(segment["end"]),
            "text": str(segment.get("segment", "")).strip(),
        }
        if diarization:
            segment_out["speaker"] = "UNKNOWN"
        segments.append(segment_out)

    if not segments and words:
        segment_out = {
            "start": words[0]["start"],
            "end": words[-1]["end"],
            "text": str(getattr(hyp, "text", "")).strip(),
        }
        if diarization:
            segment_out["speaker"] = "UNKNOWN"
        segments = [segment_out]

    word_confidence = getattr(hyp, "word_confidence", None)
    if word_confidence is not None:
        for word, confidence in zip(words, word_confidence):
            word["confidence"] = float(
                confidence.item() if hasattr(confidence, "item") else confidence
            )

    for segment in segments:
        segment_words = [
            word for word in words
            if word["end"] >= segment["start"]
            and word["start"] <= segment["end"]
        ]
        if segment_words:
            segment["words"] = segment_words

    if offset_sec:
        for segment in segments:
            segment["start"] += offset_sec
            segment["end"] += offset_sec
            for word in segment.get("words", []):
                word["start"] += offset_sec
                word["end"] += offset_sec

    return str(getattr(hyp, "text", "")).strip(), segments


def transcribe_with_parakeet(
    audio_file: str,
    diarization: bool = True,
    chunks: list[AudioChunk] | None = None,
) -> tuple[str, list]:
    """Přepíše soubor Parakeetem po Silero-VAD úsecích.

    Parakeet nikdy nedostane celou nahrávku, ale jednotlivé úseky (nejvýše
    max_segment_seconds), aby VRAM nerostla s délkou audia. Úseky se předávají
    po skupinách v jednom volání transcribe() (méně režie dataloaderu),
    model je ale zpracovává po PARAKEET_BATCH_SIZE kusech. Každý segment
    nese chunk_index úseku, ze kterého vznikl.
    """
    initialize_models()
    model = _MODEL_CACHE[_model_cache_key("parakeet_tdt", _parakeet_model_name())]

    if chunks is None:
        chunks = list(iter_speech_chunks(audio_file))

    all_segments: list[dict[str, Any]] = []
    texts: list[str] = []

    with tempfile.TemporaryDirectory(prefix="my_asr_parakeet_") as temp_dir:
        for group_start in range(0, len(chunks), PARAKEET_CHUNKS_PER_CALL):
            group = list(enumerate(
                chunks[group_start:group_start + PARAKEET_CHUNKS_PER_CALL],
                start=group_start,
            ))
            paths = []
            for chunk_index, chunk in group:
                chunk_path = os.path.join(temp_dir, f"chunk_{chunk_index:05d}.wav")
                sf.write(
                    chunk_path,
                    chunk.samples,
                    16_000,
                    format="WAV",
                    subtype="PCM_16",
                )
                paths.append(chunk_path)

            print(
                f"Parakeet chunks {group[0][0] + 1}–{group[-1][0] + 1}/{len(chunks)}: "
                f"{group[0][1].start_sec:.2f}–{group[-1][1].end_sec:.2f}s"
            )

            with torch.inference_mode():
                # NeMo API Parakeetu-TDT v3 zde nepodporuje explicitní jazyk;
                # spoléháme se pouze na automatickou detekci jazyka.
                transcription_result = model.transcribe(
                    paths,
                    batch_size=PARAKEET_BATCH_SIZE,
                    verbose=False,
                    return_hypotheses=True,
                    timestamps=True,
                )
            hypotheses = _parakeet_hypotheses(transcription_result)
            if len(hypotheses) != len(group):
                raise RuntimeError(
                    f"Parakeet vrátil {len(hypotheses)} hypotéz pro {len(group)} úseků"
                )

            for (chunk_index, chunk), hyp in zip(group, hypotheses):
                text, segments = _parse_parakeet_hypothesis(
                    hyp,
                    diarization=diarization,
                    offset_sec=chunk.start_sec,
                )
                if text:
                    texts.append(text)
                for segment in segments:
                    segment["chunk_index"] = chunk_index
                all_segments.extend(segments)

            # Uvolníme výsledek před další skupinou. CUDA cache záměrně
            # nemažeme, protože NeMo TDT ji používá pro interní buffery.
            del transcription_result, hypotheses
            gc.collect()
            for path in paths:
                os.unlink(path)

    all_segments.sort(key=lambda segment: (segment["start"], segment["end"]))
    return " ".join(texts).strip(), all_segments


def transcribe_with_fw(
    audio_file: str,
    device: str,
    model_path: str,
    temperature: float = 0.0,
    repetition_penalty: float = 1.0,  # (default=1.0)
    task: str = "transcribe",
    language: str = "cs",
    clip_timestamps: list[float] | None = None,
) -> tuple[str, list]:
    """Prepis audia pres cached Faster-Whisper model.

    Při zadaných clip_timestamps ([start, end, start, end, ...] v sekundách)
    dekóduje Faster-Whisper jen tyto úseky a vlastní VAD nepoužije. Kontext
    (condition_on_previous_text) se přenáší i přes hranice úseků a segmenty
    nikdy nepřesáhnou konec úseku.
    """
    model = _get_whisper_model(model_path)
    full_path = os.path.join(MODELS_DIR, "ct2", model_path)
    print(f"\n=== Pouzivam cached FW model: {full_path} ===")
    print(f"  [CT2] weights      = {detect_ct2_weight_precision(full_path)}")
    print(f"  [CT2] compute_type = {model.model.compute_type}")
    print(f"  repetition_penalty = {repetition_penalty}")

    if clip_timestamps is not None:
        # společné VAD úseky s Parakeetem; vad_filter se při clip_timestamps ignoruje
        vad_kwargs: dict[str, Any] = {"vad_filter": False, "clip_timestamps": clip_timestamps}
    else:
        vad_kwargs = {
            "vad_filter": True,                   # zapíná VAD (Silero); výrazně pomáhá u telefonních hovorů s pauzami a šumem
            "vad_parameters": {
                "min_silence_duration_ms": 100,  # minimální délka ticha pro rozdělení segmentů (default: 100); nižší = jemnější segmentace
                "speech_pad_ms": 30,             # malé rozšíření segmentů kolem řeči, aby se neusekávaly začátky/konce slov (default: 30)
            },
        }

    # initial_prompt není instrukce pro model (jako u LLM), ale měkký jazykový bias;
    # slouží jako slovníček očekávaných výrazů a terminologie, které se v hovorech často vyskytují,
    # a pomáhá modelu preferovat tyto tvary při nejistém rozpoznání (např. "fifi" -> "WiFi")
    segments, info = model.transcribe(
        audio_file,
        #initial_prompt=(
        #    "čeština, technická podpora, zákaznická linka, Starnet, "
        #    "internet, WiFi, router, optické připojení, IPTV, "
        #    "set-top box, výpadek služby, nefunkční internet, "
        #    "fakturace, platba"
        #),
        language=language,
        condition_on_previous_text=True,     # prompt prosákne i do dalších segmentů (default: True)
        beam_size=9,                         # kvalita vs rychlost (default: 5); 1 = greedy (rychlé, horší) / 5–10 = dobrý kompromis / >10 = výrazně pomalejší
        compression_ratio_threshold=2.4,     # detekce "blábolu" (default: 2.4); snížit -> přísnější filtr / zvýšit -> tolerantnější
        no_speech_threshold=0.6,             # detekce ticha (default: 0.6); snížit, pokud mizí tiché věty / zvýšit při šumu
        **vad_kwargs,
        word_timestamps=True,                # nutné pro následnou diarizaci (časování na úrovni slov)
        temperature=temperature,
        repetition_penalty=repetition_penalty,  # penalizace opakování tokenů (default: 1.0 = vypnuto); >1 penalizuje, u ASR může škodit legitimním opakováním ("ano ano")
        task=task
    )

    segments = list(segments)    # <- ULOŽIT DŘÍV

    # plain text
    text_out = " ".join([seg.text.strip() for seg in segments])

    print(f"Hotovo, jazyk detekován: {info.language} ({info.language_probability:.2f})")

    return text_out.strip(), list(segments)


def _assign_chunk_indices(segments: list[dict[str, Any]], chunks: list[AudioChunk]) -> None:
    """Přiřadí Faster-Whisper segmentům index VAD úseku, ve kterém začínají.

    Při clip_timestamps dekóduje Faster-Whisper každý úsek zvlášť a segment
    nepřesáhne jeho konec, takže úsek určuje začátek segmentu.
    """
    starts = [chunk.start_sec for chunk in chunks]
    for segment in segments:
        index = bisect_right(starts, segment["start"] + CHUNK_ASSIGN_TOLERANCE_SEC) - 1
        segment["chunk_index"] = min(max(index, 0), len(chunks) - 1)


def run_asr_pipeline(
    audio_file: str,
    language: str = "cs",
    diarization: bool = True,
    num_speakers: int | None = 2,
) -> dict[str, Any]:
    device = detect_device()  # cuda/cpu
    print_cuda_debug_info()

    # Diarizace přes pyannote. Na ASR ani LLM nemá vliv, mluvčí se
    # k finálnímu textu přiřadí až po LLM (diarization.py).
    speaker_turns: list[dict[str, Any]] | None = None
    if diarization:
        speaker_turns = diarize(audio_file, device, num_speakers=num_speakers)
        print(
            f"Diarizace: {len(speaker_turns)} úseků, "
            f"{len({turn['speaker'] for turn in speaker_turns})} mluvčích"
        )


    # Společné VAD úseky pro všechny ASR varianty.
    shared_chunks: list[AudioChunk] | None = None
    if ASR_SHARED_CHUNKS:
        shared_chunks = list(iter_speech_chunks(
            audio_file,
            merge_max_seconds=SHARED_CHUNK_MAX_SEC,
            merge_max_gap_seconds=SHARED_CHUNK_MAX_GAP_SEC,
            merge_min_seconds=SHARED_CHUNK_MIN_SEC,
            merge_short_max_gap_seconds=SHARED_CHUNK_SHORT_MAX_GAP_SEC,
        ))
        print(f"Společné VAD úseky: {len(shared_chunks)}")

    # výsledky jednotlivých přepisů
    results = []

    #  PŘEPISY
    for task in TRANSCRIPTION_TASKS:
        engine = task.get("engine", "whisper")
        model_path = task.get("path", task.get("name", "unknown"))
        temp = task.get("temperature", 0.0)
        rep_pen = task.get("repetition_penalty", 1.0)  # (default=1.0)
        # repetition_penalty se skutečně předává jen faster-whisperu; ostatním
        # enginům se do metadat zapisuje None, aby neuváděla nepoužité nastavení.
        applied_rep_pen = None
        model_task = task.get("task", "transcribe")

        # Translation variant is experimental and enabled only in ASR-only mode.
        if model_task == "translate" and diarization:
            continue

        print("\n--------------------------------------------")
        print(f"Prepis modelem: {model_path} (temp={temp})")

        if engine == "parakeet_tdt":
            plain_text, segments = transcribe_with_parakeet(
                audio_file, diarization=diarization, chunks=shared_chunks
            )
            # Parakeet segmenty uz obsahuji slovni metadata; neslucovat je,
            # jinak by se pri slouceni zahodilo pole words.
            merged_segments = segments
            source_engine = "parakeet-tdt"
        else:
            if shared_chunks is not None and not shared_chunks:
                # bez úseků řeči není co přepisovat (clip_timestamps=[] by znamenalo celé audio)
                plain_text, fw_segments = "", []
            else:
                plain_text, fw_segments = transcribe_with_fw(
                    audio_file,
                    device,
                    model_path,
                    temp,
                    repetition_penalty=rep_pen,
                    task=model_task,
                    language=language,
                    clip_timestamps=(
                        [t for chunk in shared_chunks for t in (chunk.start_sec, chunk.end_sec)]
                        if shared_chunks is not None else None
                    ),
                )
            segments = []
            for seg in fw_segments:
                segment_out = {
                    "start": float(seg.start),
                    "end": float(seg.end),
                    "text": seg.text.strip(),
                    "words": [
                        {
                            "word": word.word.strip(),
                            "start": float(word.start),
                            "end": float(word.end),
                        }
                        for word in (getattr(seg, "words", None) or [])
                        if word.start is not None and word.end is not None
                    ],
                }
                if diarization:
                    segment_out["speaker"] = "UNKNOWN"
                segments.append(segment_out)
            if shared_chunks:
                _assign_chunk_indices(segments, shared_chunks)
            merged_segments = segments
            source_engine = "faster-whisper"
            applied_rep_pen = rep_pen
        results.append({
            "source": {
                "engine": source_engine,
                "model": model_path,
                "temperature": temp,
                "repetition_penalty": applied_rep_pen,
                "task": model_task,
                "role": task.get("role", "asr_transcription"),
            },
            "segments": merged_segments
        })

    output = {
        "language": language,
        "diarization": diarization,
        "audio_file": os.path.abspath(audio_file),
        "transcriptions": results
    }
    if shared_chunks is not None:
        output["chunks"] = [
            {"index": index, "start": chunk.start_sec, "end": chunk.end_sec}
            for index, chunk in enumerate(shared_chunks)
        ]
    if speaker_turns is not None:
        output["speaker_turns"] = speaker_turns
    return output


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(f"Usage: python3 {sys.argv[0]} <audio_file>")
        sys.exit(1)

    audio_file = sys.argv[1]

    if not os.path.isfile(audio_file):
        print(f"Error: audio file not found: {audio_file}")
        sys.exit(2)

    result = run_asr_pipeline(audio_file)

    print("\n=====================================")
    print(" VÝSLEDKY VŠECH PŘEPISŮ ")
    print("=====================================\n")

    for t in result["transcriptions"]:
        src = t["source"]
        print(f"\n=== Model: {src['model']} | temp={src['temperature']} | repetition_penalty={src['repetition_penalty']} ===\n")

        for seg in t["segments"]:
            print(
                f"[{seg['speaker']}] "
                f"{seg['start']:.2f}–{seg['end']:.2f}: "
                f"{seg['text']}"
            )
