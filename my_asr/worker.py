#!/usr/bin/env python3

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2026-11-17

import time
import os
import socket
import redis
import logging
import json
import logging

from typing import Tuple
from dotenv import load_dotenv
from datetime import datetime, UTC, timedelta

from db import (get_job, get_all_jobs, update_job_status, save_job_result)
from enums import (STATUS_QUEUED, STATUS_PROCESSING, STATUS_COMPLETED, STATUS_FAILED, STATUS_CANCELED, Priority)
from job_queue import (QUEUE_HIGH, QUEUE_NORMAL)

from misc import truncate
from asr_pipeline import run_asr_pipeline, initialize_models
from audio_preprocessing import preprocess_audio
from llm_refiner import refine_transcript
from diarization import build_speaker_turns


load_dotenv()  # načtení proměnných z .env

# Redis konfigurace (stejné jako v API)
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_DB   = int(os.getenv("REDIS_DB", "0"))

# jak dlouho může být job v processing, po tomto čase je označen jako failed (v sekundách)
PROCESSING_TIMEOUT_SECONDS = int(os.getenv("PROCESSING_TIMEOUT_SECONDS", "7200"))

# úroveň logování
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()


# Základní konfigurace root loggeru: drží cizí knihovny na konzervativní úrovni (INFO), zajišťuje jednotný formát logů
logging.basicConfig(level=LOG_LEVEL, format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s")
# pro vlastní backend (backend.*) povolím detailnější logování podle LOG_LEVEL, aniž bych ovlivnil cizí knihovny
#logging.getLogger("backend").setLevel(LOG_LEVEL)
# umlčím ukecanou knihovnu, která si sama nastavuje DEBUG úroveň
#logging.getLogger("speechbrain").propagate = False

logger = logging.getLogger("backend.worker")

r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=REDIS_DB)


def fail_stale_processing_jobs() -> None:
    """
    Najde joby, které jsou příliš dlouho v processing a označí je jako failed.
    """
    threshold = datetime.now(UTC) - timedelta(seconds=PROCESSING_TIMEOUT_SECONDS)

    processing_jobs = get_all_jobs(status="processing")
    failed_count = 0

    for job in processing_jobs:
        updated = datetime.fromisoformat(job["updated_at"])
        if updated < threshold:
            update_job_status(job["id"], STATUS_FAILED)
            logger.warning("Job %s → FAILED (timeout exceeded)", job["id"])
            failed_count += 1

    if failed_count:
        logger.warning("Processing timeout: označeno jako failed: %d jobů.", failed_count)


def get_next_job() -> tuple[str | None, str | None]:
    """
    Vrátí další job z Redis fronty podle priority.

    Priorita:
    - nejprve fronta HIGH
    - poté fronta NORMAL

    Returns:
        (job_id, priority) nebo (None, None), pokud není co zpracovávat
    """
    jid = r.lpop(QUEUE_HIGH)
    if jid:
        return jid.decode(), Priority.HIGH

    jid = r.lpop(QUEUE_NORMAL)
    if jid:
        return jid.decode(), Priority.NORMAL

    return None, None


def process_job(job_id: str, prio: Priority) -> None:
    """
    Kompletně zpracuje jeden job:
    - nastaví stav PROCESSING
    - spustí ASR pipeline
    - provede LLM postprocessing
    - uloží výsledek do DB

    V případě chyby:
    - zaloguje výjimku
    - nastaví stav FAILED
    """
    job = get_job(job_id)
    if not job:
        logger.error("Job %s nenalezen v DB.", job_id)
        return

    if job["status"] == STATUS_CANCELED:
        logger.info("Job %s je canceled — worker jej ignoruje.", job_id)
        return

    update_job_status(job_id, STATUS_PROCESSING)
    try:
        options = json.loads(job.get("options_json") or "{}")
    except (TypeError, json.JSONDecodeError):
        logger.warning("Job %s má neplatný options_json; používám výchozí volby.", job_id)
        options = {}
    if not isinstance(options, dict):
        logger.warning("Job %s má options_json jiného typu než objekt; používám výchozí volby.", job_id)
        options = {}
    diarization = bool(options.get("diarization", True))
    # 0 nebo prázdná hodnota = počet mluvčích odhadne pyannote
    try:
        num_speakers = int(options.get("num_speakers", 2) or 0) or None
    except (TypeError, ValueError):
        num_speakers = 2

    logger.info(
        "Job %s - processing (priority=%s, duration=%.1fs, diarization=%s)",
        job_id,
        prio,
        job["duration_seconds"],
        diarization,
    )

    processed_audio_path = None
    try:
        start = time.perf_counter()  # pro změření délky behu úlohy

        processed_audio_path = preprocess_audio(job["filepath"])
        logger.info("Job %s - preprocessing audio to mono/16 kHz PCM (no loudness/noise filters)", job_id)
        logger.info("Job %s - starting ASR pipeline (%s)", job_id, processed_audio_path)
        asr_output = run_asr_pipeline(
            processed_audio_path, diarization=diarization, num_speakers=num_speakers
        )
        speaker_turns = asr_output.get("speaker_turns")
        if diarization and speaker_turns is None:
            raise RuntimeError("Diarizace byla požadována, ale ASR pipeline nevrátila úseky mluvčích.")

        logger.debug("Job %s - ASR output preview: %s", job_id, truncate(json.dumps(asr_output, ensure_ascii=False), limit=800))

        variant_labels = []
        for transcription in asr_output.get("transcriptions", []):
            source = transcription.get("source", {})
            variant_labels.append(
                f"{source.get('engine', 'asr')}/{source.get('model', 'unknown')} "
                f"({len(transcription.get('segments', []))} segmentu)"
            )
        logger.info(
            "Job %s - sending %d ASR variant(s) to LLM (diarization=%s): %s",
            job_id,
            len(variant_labels),
            diarization,
            ", ".join(variant_labels) or "none",
        )
        # LLM zpřesňuje jen text (stejně jako bez diarizace); mluvčí se
        # k výsledku přiřadí až potom.
        llm_input = {**asr_output, "diarization": False}
        llm_result = refine_transcript(llm_input, audio_file=job["filepath"])

        logger.debug("Job %s - LLM result preview: %s", job_id, truncate(json.dumps(llm_result, ensure_ascii=False), limit=800))
        logger.info("Job %s - LLM result received", job_id)

        # jednoduchý textový výstup z JSON (zatím jen demo)
        lines = []
        result_turns = None
        if speaker_turns is not None:
            result_turns = [
                {**turn, "start": round(turn["start"], 3), "end": round(turn["end"], 3)}
                for turn in build_speaker_turns(llm_result.get("segments", []), asr_output, speaker_turns)
            ]
            for turn in result_turns:
                lines.append(f"[{turn['speaker']}] {turn['text']}")
        else:
            lines = [seg.get("text", "") for seg in llm_result.get("segments", [])]

        text = "\n".join(lines)

        # Desetinné sekundy (ms přesnost); int() u krátkých nahrávek
        # výrazně zkresloval RTFx, případně vracel 0.
        processing_seconds = round(time.perf_counter() - start, 3)
        # rovnou nastaví STATUS_COMPLETED
        save_job_result(job_id, text, processing_seconds, speaker_turns=result_turns)
        logger.info("Job %s - completed in %.1fs", job_id, processing_seconds)

    except Exception as e:
        logger.error("Job %s ERROR: %s", job_id, e, exc_info=True)
        update_job_status(job_id, STATUS_FAILED)
    finally:
        if processed_audio_path:
            try:
                os.unlink(processed_audio_path)
            except FileNotFoundError:
                pass



def main_loop():
    """Nekonečná smyčka workeru."""
    logger.info("Loading ASR models once at worker startup...")
    initialize_models()
    logger.info("Worker started. Waiting for jobs...")
    while True:
        # jobům ve stavu processing, které přesáhly PROCESSING_TIMEOUT_SECONDS, změním stav na failed
        fail_stale_processing_jobs()

        job_id, prio = get_next_job()

        if not job_id:
            # pokud není co zrpacovávat (žádné jobs), tak čekej
            time.sleep(1)
            continue

        logger.info("Picked job %s from %s queue", job_id, prio)
        process_job(job_id, prio)


if __name__ == "__main__":
    main_loop()
