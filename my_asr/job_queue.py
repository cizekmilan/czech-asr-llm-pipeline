#!/usr/bin/env python3

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2026-11-17

import os
import redis
from typing import Optional, List
from dotenv import load_dotenv

from db import get_job_duration, get_all_jobs
from enums import (STATUS_QUEUED, PRIORITY_HIGH, Priority)

load_dotenv()  # načtení proměnných z .env

# Redis připojení
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_DB   = int(os.getenv("REDIS_DB", "0"))
# názvy front (pokud nenajde v .env › použije default)
QUEUE_HIGH  = os.getenv("QUEUE_HIGH",  "transcription_jobs_high")
QUEUE_NORMAL = os.getenv("QUEUE_NORMAL", "transcription_jobs_normal")
# výchozí priorita; neplatná hodnota v .env vyvolá ValueError už při startu
DEFAULT_PRIORITY = Priority(os.getenv("DEFAULT_PRIORITY", Priority.NORMAL))


r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=REDIS_DB)


def queue_key(priority: Priority | str) -> str:
    """Vrátí název Redis fronty pro danou prioritu (neplatná hodnota → ValueError)."""
    return QUEUE_HIGH if Priority(priority) is Priority.HIGH else QUEUE_NORMAL


def enqueue_job(job_id: str, priority: Optional[Priority | str] = None) -> None:
    """
    Zařadí job do Redis fronty podle priority.

    Pokud priority není zadána, použije se DEFAULT_PRIORITY z .env.
    """
    if priority is None:
        priority = DEFAULT_PRIORITY

    r.rpush(queue_key(priority), job_id)


def get_queue_length() -> int:
    """Vrací celkovou délku obou front."""
    return r.llen(QUEUE_HIGH) + r.llen(QUEUE_NORMAL)


def get_job_position(job_id: str) -> int:
    """
    Vrací pozici jobu v jeho frontě (0-based). Pokud job není ve frontě, tak -1
    """
    jid = job_id.encode()

    high = r.lrange(QUEUE_HIGH, 0, -1)
    if jid in high:
        return high.index(jid)

    normal = r.lrange(QUEUE_NORMAL, 0, -1)
    if jid in normal:
        return normal.index(jid)

    return -1


def get_ids_in_queue(priority: Priority | str) -> list[str]:
    """
    Vrátí seznam job_id z fronty podle priority (Priority.HIGH nebo Priority.NORMAL).
    """
    raw = r.lrange(queue_key(priority), 0, -1)
    return [x.decode() for x in raw]


def get_total_duration_for_queue(priority: Priority | str) -> int:
    """
    Vrátí celkovou délku audia (v sekundách) pro všechny joby ve frontě.
    """
    ids = get_ids_in_queue(priority)
    total = 0
    for jid in ids:
        total += int(get_job_duration(jid) or 0)
    return total


def remove_job_from_queues(job_id: str) -> None:
    """Odstraní job z obou prioritních front."""
    r.lrem(QUEUE_HIGH, 1, job_id)
    r.lrem(QUEUE_NORMAL, 1, job_id)


def get_eta(job_id: str) -> int:
    """
    Výpočet ETA: odhad, kdy bude job dokončen.
    - pokud je job ve frontě HIGH – sečtou se:
        durations všech jobů před ním ve frontě HIGH + duration vlastního jobu
    - pokud je job ve frontě NORMAL – sečtou se:
        všechny durations jobů ve frontě HIGH +
        všechny durations jobů před ním ve frontě NORMAL +
        duration vlastního jobu
    - pokud job není ve frontě, vrací 0
    """
    jid = job_id.encode()

    high = r.lrange(QUEUE_HIGH, 0, -1)
    normal = r.lrange(QUEUE_NORMAL, 0, -1)

    # --- HIGH ---
    if jid in high:
        idx = high.index(jid)
        total = 0

        for item in high[:idx]:
            total += int(get_job_duration(item.decode()) or 0)

        # přičteme délku samotného jobu (novinka)
        total += int(get_job_duration(job_id) or 0)

        return total

    # --- NORMAL ---
    if jid in normal:
        idx = normal.index(jid)
        total = 0

        # všechno z high
        for item in high:
            total += int(get_job_duration(item.decode()) or 0)

        # joby před tím v normal
        for item in normal[:idx]:
            total += int(get_job_duration(item.decode()) or 0)

        # přičteme vlastní délku (novinka)
        total += int(get_job_duration(job_id) or 0)

        return total

    return 0


def restore_queues_if_empty():
    r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=REDIS_DB)

    high = r.lrange(QUEUE_HIGH, 0, -1)
    normal = r.lrange(QUEUE_NORMAL, 0, -1)

    # fronty nejsou prázdné -> OK
    if high or normal:
        return

    # obnovit z DB
    jobs = get_all_jobs()

    for job in jobs:
        if job["status"] == STATUS_QUEUED:
            if job["priority"] == PRIORITY_HIGH:
                r.rpush(QUEUE_HIGH, job["id"])
            else:
                r.rpush(QUEUE_NORMAL, job["id"])
