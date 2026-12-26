#!/usr/bin/env python3

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2026-11-17

import json
import os
import sqlite3
from typing import Optional, List, Dict
from dotenv import load_dotenv
from datetime import datetime, UTC, timedelta

from enums import (STATUS_QUEUED, STATUS_PROCESSING, STATUS_COMPLETED, STATUS_FAILED, STATUS_CANCELED, Priority, JobStatus)


load_dotenv()  # načtení proměnných z .env

DB_PATH = os.getenv("DB_PATH", "jobs.db")
RETENTION_DAYS = int(os.getenv("JOB_RETENTION_DAYS", 30))
DEFAULT_OPTIONS_JSON = '{"diarization": true}'


def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY,
            filepath TEXT NOT NULL,
            priority INTEGER NOT NULL,
            options_json TEXT,
            duration_seconds INTEGER NOT NULL,
            status INTEGER NOT NULL,
            transcription_text TEXT,
            speaker_turns_json TEXT,
            audio_sha256 TEXT,
            cache_hit INTEGER NOT NULL DEFAULT 0,
            processing_seconds INTEGER,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)

    # Migrace starší databáze, která sloupec options_json ještě nemá.
    columns = {row[1] for row in cur.execute("PRAGMA table_info(jobs)")}
    if "options_json" not in columns:
        cur.execute("ALTER TABLE jobs ADD COLUMN options_json TEXT")
    if "audio_sha256" not in columns:
        cur.execute("ALTER TABLE jobs ADD COLUMN audio_sha256 TEXT")
    if "cache_hit" not in columns:
        cur.execute("ALTER TABLE jobs ADD COLUMN cache_hit INTEGER NOT NULL DEFAULT 0")
    if "speaker_turns_json" not in columns:
        cur.execute("ALTER TABLE jobs ADD COLUMN speaker_turns_json TEXT")

    cur.execute("""
        CREATE INDEX IF NOT EXISTS idx_jobs_result_cache
        ON jobs (audio_sha256, status, updated_at)
    """)

    # Starší joby mají implicitně produkční režim s diarizací.
    cur.execute(
        "UPDATE jobs SET options_json = ? WHERE options_json IS NULL",
        (DEFAULT_OPTIONS_JSON,),
    )

    conn.commit()
    conn.close()


def create_job(
    job_id: str,
    filepath: str,
    priority: int,
    duration_seconds: int,
    options_json: str = DEFAULT_OPTIONS_JSON,
    *,
    audio_sha256: str | None = None,
    cache_hit: bool = False,
    status: int = STATUS_QUEUED,
    transcription_text: str | None = None,
    speaker_turns_json: str | None = None,
    processing_seconds: float | None = None,
) -> None:
    now = datetime.now(UTC).isoformat()
    options_json = options_json or DEFAULT_OPTIONS_JSON

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute("""
        INSERT INTO jobs (
            id, filepath, priority, options_json, duration_seconds,
            status, transcription_text, speaker_turns_json, audio_sha256,
            cache_hit, processing_seconds, created_at, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        job_id,
        filepath,
        priority,
        options_json,
        duration_seconds,
        status,
        transcription_text,
        speaker_turns_json,
        audio_sha256,
        int(cache_hit),
        processing_seconds,
        now,
        now,
    ))

    conn.commit()
    conn.close()


def get_job(job_id: str) -> Optional[dict]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    cur.execute("SELECT * FROM jobs WHERE id = ?", (job_id,))
    row = cur.fetchone()
    conn.close()

    return dict(row) if row else None


def find_cached_result(
    audio_sha256: str,
    options_json: str,
) -> Optional[dict]:
    """Vrátí poslední platný výsledek pro stejný obsah a volby pipeline."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    cur.execute("""
        SELECT * FROM jobs
        WHERE audio_sha256 = ?
          AND options_json = ?
          AND status = ?
          AND transcription_text IS NOT NULL
          AND transcription_text <> ''
        ORDER BY updated_at DESC
        LIMIT 1
    """, (audio_sha256, options_json, STATUS_COMPLETED))
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def get_job_duration(job_id: str) -> int:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute("SELECT duration_seconds FROM jobs WHERE id = ?", (job_id,))
    r = cur.fetchone()
    conn.close()

    return int(r[0]) if r else 0


def update_job_status(job_id: str, status: int):
    now = datetime.now(UTC).isoformat()

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute("""
        UPDATE jobs SET status = ?, updated_at = ?
        WHERE id = ?
    """, (status, now, job_id))

    conn.commit()
    conn.close()


def save_job_result(
    job_id: str,
    transcription_text: str,
    processing_seconds: float,
    speaker_turns: list[dict] | None = None,
):
    """
    Uloží textový výsledek přepisu do DB, dobu zpracování a nastaví stav na COMPLETED.
    V režimu diarizace uloží i strukturované promluvy (speaker_turns).
    (worker volá po dokončení zpracování)
    """
    speaker_turns_json = (
        json.dumps(speaker_turns, ensure_ascii=False) if speaker_turns is not None else None
    )
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    now = datetime.now(UTC).isoformat()

    cur.execute("""
        UPDATE jobs
        SET transcription_text = ?, speaker_turns_json = ?, processing_seconds = ?,
            status = ?, updated_at = ?
        WHERE id = ?
    """, (transcription_text, speaker_turns_json, processing_seconds, STATUS_COMPLETED, now, job_id))

    conn.commit()
    conn.close()


def decode_speaker_turns(job: dict) -> dict:
    """Nahradí sloupec speaker_turns_json polem speaker_turns (None bez diarizace)."""
    raw = job.pop("speaker_turns_json", None)
    job["speaker_turns"] = json.loads(raw) if raw else None
    return job


def get_all_jobs(status: JobStatus | str | None = None, priority: Priority | str | None = None) -> list[dict]:
    """
    Vrátí všechny joby, případně filtrované podle statusu a/nebo priority.
    Používá se pro pooling (GET /jobs). Neplatná hodnota filtru vyvolá ValueError.
    """

    # převod na výčtové typy (validace) ještě před otevřením spojení
    status = JobStatus(status) if status is not None else None
    priority = Priority(priority) if priority is not None else None

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    # dynamická tvorba WHERE podmínek
    conditions = []
    params = []

    # filtr: status (textová hodnota → číslo v DB)
    if status is not None:
        conditions.append("status = ?")
        params.append(status.db)

    # filtr: priority
    if priority is not None:
        conditions.append("priority = ?")
        params.append(priority.db)

    # dáme dynamicky WHERE nebo ne
    if conditions:
        query = "SELECT * FROM jobs WHERE " + " AND ".join(conditions) + " ORDER BY created_at DESC"
        cur.execute(query, params)
    else:
        cur.execute("SELECT * FROM jobs ORDER BY created_at DESC")

    rows = cur.fetchall()
    conn.close()

    return [dict(r) for r in rows]


def get_counts_by_status() -> Dict[int, int]:
    """
    Vrátí mapu {status_int: count} pro všechny statusy v DB.
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    cur.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status")

    rows = cur.fetchall()
    conn.close()

    return {int(status): int(count) for status, count in rows}


def get_last_completed_job_ts() -> Optional[datetime]:
    """
    Vrátí čas posledního úspěšně dokončeného jobu (STATUS_COMPLETED).
    Slouží pro health-check a provozní diagnostiku.
    """
    conn = None
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()

        row = cur.execute(
            """
            SELECT updated_at
            FROM jobs
            WHERE status = ?
            ORDER BY updated_at DESC
            LIMIT 1
            """,
            (STATUS_COMPLETED,),
        ).fetchone()

        if not row or not row["updated_at"]:
            return None

        return datetime.fromisoformat(row["updated_at"])

    except Exception as e:
        print("get_last_completed_job_ts ERROR:", repr(e))
        return None

    finally:
        if conn:
            conn.close()


def get_processing_speed() -> float | None:
    """
    Vrátí průměrnou rychlost zpracování workery (RTFx, inverzní real-time factor):
    speed = avg(duration_seconds / processing_seconds).

    Hodnota udává, kolikrát rychleji než v reálném čase je audio zpracováno.
    Pokud ještě nejsou žádné dokončené joby -> vrací None.
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    cur.execute("""
        SELECT duration_seconds, processing_seconds
        FROM jobs
        WHERE status = ?
          AND processing_seconds IS NOT NULL
          AND processing_seconds > 0
    """, (STATUS_COMPLETED,))

    rows = cur.fetchall()
    conn.close()

    if not rows:
        return None

    factors = []
    for row in rows:
        duration = row["duration_seconds"]
        proc = row["processing_seconds"]

        if proc > 0:
            factors.append(duration / proc)

    if not factors:
        return None

    return sum(factors) / len(factors)


def get_fail_rate() -> float:
    """
    Spočítá poměr selhaných jobů vůči dokončeným dle vztahu: fail_rate = failed / (completed + failed).
    Vrací float v rozmezí [0.0, 1.0]. Pokud není žádný dokončený ani selhaný job, pak = 0.0.
    """

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # získáme počty completed a failed
    cur.execute("""
        SELECT
            SUM(CASE WHEN status = ? THEN 1 ELSE 0 END),
            SUM(CASE WHEN status = ? THEN 1 ELSE 0 END)
        FROM jobs
    """, (STATUS_COMPLETED, STATUS_FAILED))

    completed, failed = cur.fetchone()
    conn.close()

    completed = completed or 0
    failed = failed or 0

    if completed + failed == 0:
        return 0.0

    return failed / (completed + failed)


def get_cache_stats() -> dict[str, int | float]:
    """Vrátí počet zásahů cache a jejich podíl mezi dokončenými joby."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute(
        """
        SELECT
            COALESCE(SUM(CASE WHEN cache_hit = 1 THEN 1 ELSE 0 END), 0),
            COALESCE(SUM(CASE WHEN status = ? THEN 1 ELSE 0 END), 0)
        FROM jobs
        """,
        (STATUS_COMPLETED,),
    )
    cache_hits, completed_jobs = cur.fetchone()
    conn.close()

    cache_hits = int(cache_hits or 0)
    completed_jobs = int(completed_jobs or 0)
    hit_rate = cache_hits / completed_jobs if completed_jobs else 0.0

    return {
        "cache_hits": cache_hits,
        "cache_hit_rate": hit_rate,
    }


def cleanup_expired_jobs():
    """
    Smaže joby (i s jejich audio soubory), které jsou starší než RETENTION_DAYS
    """
    threshold = (datetime.now(UTC) - timedelta(days=RETENTION_DAYS)).isoformat()
    now = datetime.now(UTC).isoformat()

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    # Najdeme všechny staré joby
    cur.execute("""
        SELECT id, filepath FROM jobs
        WHERE updated_at < ?
    """, (threshold,))
    rows = cur.fetchall()

    # Smazat audio soubory
    for row in rows:
        fp = row["filepath"]
        try:
            if os.path.exists(fp):
                os.remove(fp)
        except Exception as e:
            print(f"[WARNING] Nemůžu smazat soubor {fp}: {e}")

    # Smazat z DB
    cur.execute("DELETE FROM jobs WHERE updated_at < ?", (threshold,))
    conn.commit()
    conn.close()

    if rows:
        print(f"[CLEANUP] Odstraněno {len(rows)} jobů starších než {RETENTION_DAYS} dnů.")
