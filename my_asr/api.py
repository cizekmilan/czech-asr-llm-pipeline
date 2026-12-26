#!/usr/bin/env python3

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2026-04-11

from dotenv import load_dotenv
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, HTTPException, Query, Form, Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi import Depends
from datetime import datetime, UTC, timedelta

from db import (
    init_db, create_job, get_job, get_job_duration, update_job_status, get_all_jobs,
    get_last_completed_job_ts, get_processing_speed, get_fail_rate, get_cache_stats,
    cleanup_expired_jobs,
    find_cached_result,
    decode_speaker_turns,
    RETENTION_DAYS
)

from job_queue import (
    enqueue_job, get_job_position, get_ids_in_queue, get_total_duration_for_queue,
    remove_job_from_queues, get_eta, restore_queues_if_empty
)

from misc import is_redis_available, get_workers_status

# výčtové typy priority a stavu (text v API, čísla v DB)
from enums import (
    Priority,
    JobStatus,
    STATUS_QUEUED,
    STATUS_COMPLETED,
    STATUS_CANCELED,
)

import uvicorn
import uuid
import os
import subprocess
import json
import logging
import hashlib


load_dotenv()  # načtení proměnných z .env

# verze aplikace (samotné API neverzuji)
APP_VERSION = os.getenv("APP_VERSION", "unknown")

# API
APP_API_HOST = os.getenv("APP_API_HOST", "0.0.0.0")
APP_API_PORT = int(os.getenv("APP_API_PORT", "4001"))
APP_API_KEY = os.getenv("APP_API_KEY", "")

UPLOAD_DIR = os.getenv("UPLOAD_DIR", "uploads")
DEBUG_RELOAD = os.getenv("DEBUG_RELOAD", "False").lower() == "true"
USE_CACHE = os.getenv("USE_CACHE", "false").strip().lower() in {
    "1", "true", "yes", "on"
}

# Redis
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_DB   = int(os.getenv("REDIS_DB", "0"))
QUEUE_HIGH   = os.getenv("QUEUE_HIGH", "queue:high")
QUEUE_NORMAL = os.getenv("QUEUE_NORMAL", "queue:normal")

# úroveň logování
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

# povolené přípony souborů, které podporuje whisper
ALLOWED_EXTENSIONS = {
    ".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".webm", ".mp4"
}


# vyžívám existující logging infrastrukturu (FastAPI / Uvicorn), pouze si vezmu pojmenovaný logger pro aplikační logy
# žádnou novou konfiguraci loggeru zde netřeba vytvářet (je to nežádoucí)
logger = logging.getLogger("api")

# OpenAPI security scheme (HTTP Bearer) pro Swagger UI; samotná validace probíhá v require_api_key()
security = HTTPBearer(auto_error=False)


def require_api_key(credentials: HTTPAuthorizationCredentials | None = Depends(security)) -> None:
    """Autorizace přes Bearer token."""
    # pokud není API key nastavený, tak se auth nevyžaduje
    if not APP_API_KEY:
        return

    # chybějící i nesprávný token vrací standardní 401
    if credentials is None or credentials.credentials != APP_API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")


def is_allowed_extension(filename: str) -> bool:
    """Kontrola povolených přípon."""
    ext = os.path.splitext(filename)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def probe_audio_duration(path: str) -> float:
    """
    Zjištění délky audia v sekundách pomocí ffprobe.
    Pokud ffprobe selže nebo vrátí délku audia 0, pak funkce vrací -1 (nevalidní audio).
    """
    try:
        cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "json", path
        ]
        output = subprocess.check_output(cmd, stderr=subprocess.STDOUT)
        info = json.loads(output)
        duration = float(info["format"]["duration"])
        return duration if duration > 0 else -1
    except Exception as e:
        logger.warning(f"ffprobe failed: {e}")
        return -1


def compute_audio_sha256(path: str) -> str:
    """Spočítá SHA-256 obsahu audia po blocích, bez načtení celého souboru do RAM."""
    digest = hashlib.sha256()
    with open(path, "rb") as audio_file:
        for block in iter(lambda: audio_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # inicializace DB při startu API
    init_db()
    # obnova fronty z DB, pokud se např. Redis restartoval
    # pak se může stát, že fronty jsou prázdné, ale v DB mám záznamy ve stavu queued
    # Nedostupný Redis nesmí zabránit startu samotného API; /health jej následně ohlásí.
    try:
        if is_redis_available(host=REDIS_HOST, port=REDIS_PORT, db=REDIS_DB):
            restore_queues_if_empty()
        else:
            logger.warning("Redis není při startu dostupný; obnova fronty bude přeskočena.")
    except Exception:
        logger.exception("Obnova Redis front při startu selhala.")
    yield
    # (zde může být shutdown logika, pokud budu někdy potřebovat)


# OpenAPI metadata (tagy pro Swagger dokumentaci)
tags_metadata = [
    {
      "name": "Jobs",
      "description": "Operace nad transcription joby (vytvoření, stav, zrušení).",
    },
    {
      "name": "System",
      "description": "Zdraví systému, verze a statistiky.",
    },
]


app = FastAPI(
    title="my_asr API",
    description=f"""
API pro asynchronní přepis audia (ASR).

## Podporované formáty
{", ".join(f"`{ext}`" for ext in sorted(ALLOWED_EXTENSIONS))}

## Vlastnosti
- fronty s prioritou (high / normal)
- ETA odhady na základě historických dat
- polling endpoint pro stav jobu
- systém statistik a healthcheck

## Autorizace
Použij Bearer token v headeru: `Authorization: Bearer <API_KEY>`
""",
    version=APP_VERSION,
    lifespan=lifespan,
)


# získání seznamu jobů s možností filtru dle fronty a dle stavu (GET /jobs)
@app.get(
    "/jobs",
    tags=["Jobs"],
    summary="Získání seznamu jobů",
    description="""
Vrátí seznam jobů v systému, volitelně filtrovaný podle:

- **priority**: `normal` nebo `high`
- **status**: `queued`, `processing`, `completed`, `failed`, `canceled`

Pokud nejsou zadány žádné filtry, vrátí všechny joby včetně historie.

**Poznámka:** Redis obsahuje pouze joby odpovídající stavu `queued`. Ostatní stavy jsou uloženy pouze v DB.

### Časové metriky jobu

- `duration_seconds` – délka vstupního audio souboru.
- `processing_seconds` – doba vlastního zpracování workerem v sekundách (desetinné číslo, přesnost ms) po převzetí jobu z Redis fronty. Nezahrnuje čekání ve frontě a zahrnuje ASR pipeline i následné LLM zpřesnění přepisu.
- U nedokončených nebo neúspěšných jobů je `processing_seconds = null`.
""",
    responses={
        200: {"description": "Seznam jobů byl úspěšně vrácen."},
        401: {"description": "Neplatný nebo chybějící Bearer API klíč."}
    }
)
def list_jobs(
    #request: Request,
    priority: Priority | None = Query(
        None,
        description="Filtr podle priority jobu: `normal` nebo `high`."
    ),
    status: JobStatus | None = Query(
        None,
        description="Filtr podle stavu jobu: `queued`, `processing`, `completed`, `failed`, `canceled`."
    ),
    _: None = Depends(require_api_key)  # vyžádována autorizace
):
    rows = get_all_jobs(status=status, priority=priority)

    # převod INT → string
    for job in rows:
        job["priority"] = Priority.from_db(job["priority"])
        job["status"]   = JobStatus.from_db(job["status"])
        job["cache_hit"] = bool(job.get("cache_hit", 0))
        decode_speaker_turns(job)

    return rows


# dotaz na konkrétní job - pooling endpoint (GET /jobs/{job_id})
@app.get(
    "/jobs/{job_id}",
    tags=["Jobs"],
    summary="Získání detailu jobu",
    description="""
Vrátí detailní informace o konkrétním jobu.

Endpoint slouží pro:
- zjištění aktuálního stavu zpracování (polling)
- získání výsledného přepisu po dokončení jobu

### Chování podle stavu jobu

- `queued` – job čeká ve frontě (Redis)
  - atribut `eta_seconds` obsahuje **odhadovanou dobu do dokončení**
- `processing` – job se právě zpracovává (převzal jej worker)
- `completed` – job je dokončen a **výsledný přepis je součástí odpovědi**
- `failed` – zpracování selhalo
- `canceled` – job byl zrušen

### Výsledný přepis

Jakmile je stav jobu `status = completed`, je součástí odpovědi také výsledný přepis (v `transcription_text`).
V ostatních stavech je `transcription_text = null`.

V režimu diarizace obsahuje `transcription_text` řádky `[SPEAKER_xx] text` a pole
`speaker_turns` stejné promluvy strukturovaně: `speaker`, `start`, `end` (sekundy) a `text`.
Bez diarizace nebo před dokončením jobu je `speaker_turns = null`.

Není potřeba volat žádný další endpoint pro získání přepisu.

### Doba zpracování (`processing_seconds`)

Po dokončení jobu obsahuje odpověď dobu vlastního zpracování workerem.
Měření začíná až po převzetí jobu z Redis fronty, takže nezahrnuje čekání ve frontě.
U nedokončených nebo neúspěšných jobů je hodnota `null`.

### Odhad doby zpracování (`eta_seconds`)

Hodnota `eta_seconds` je orientační odhad doby do dokončení jobu, který se počítá na základě:
- celkové délky audio souborů, které jsou ve frontě před daným jobem
- historické rychlosti zpracování (sekundy audia za sekundu reálného času)

Odhad se průběžně mění v závislosti na vytížení systému a počtu workerů.

### Poznámky

- `eta_seconds` je vyplněno **pouze pokud je job ve stavu `queued`**
- pro ostatní stavy je `eta_seconds = null`
""",
    responses={
        200: {"description": "Detail jobu byl úspěšně vrácen."},
        401: {"description": "Neplatný nebo chybějící Bearer API klíč."},
        404: {"description": "Job s tímto ID nebyl nalezen."}
    }
)
def check_job_status(
    job_id: str,
    #request: Request,
    _: None = Depends(require_api_key)  # vyžádována autorizace
):
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found!")

    # převod int → string (priority, status)
    job["priority"] = Priority.from_db(job["priority"])
    job["status"]   = JobStatus.from_db(job["status"])
    job["cache_hit"] = bool(job.get("cache_hit", 0))
    decode_speaker_turns(job)

    # přidání ETA pouze pokud má smysl (queued)
    if job["status"] is JobStatus.QUEUED:
        job["eta_seconds"] = get_eta(job_id)
    else:
        job["eta_seconds"] = None

    return job


# vytvoření nového jobu (POST /jobs)
@app.post(
    "/jobs",
    tags=["Jobs"],
    summary="Vytvoření nového jobu",
    description="""
Nahraje audio soubor pro přepis. Parametr **file** musí být jeden z podporovaných formátů:
mp3, wav, flac, opus, ogg, webm, m4a, mp4.

Parametr **priority**: `normal` nebo `high`.

Parametr **diarization** určuje, zda se má provést diarizace řečníků.
Výchozí hodnota je `true`.

Parametr **num_speakers** udává počet mluvčích pro diarizaci (výchozí `2`,
`0` = odhadne se automaticky). Bez diarizace se ignoruje.

API po přijetí validního audia vždy spočítá jeho SHA-256 otisk a uloží ho
k jobu. Pokud je v prostředí nastaveno `USE_CACHE=true`, může navíc vrátit již
dokončený výsledek pro shodný obsah audia a shodné volby pipeline.
""",
    responses={
        200: {"description": "Job byl úspěšně vytvořen."},
        400: {"description": "Nevalidní soubor nebo nepodporovaný typ audia."},
        401: {"description": "Neplatný Bearer API klíč."}
    }
)
async def create_transcription_job(
#    request: Request,
    file: UploadFile,
    priority: Priority = Form(Priority.NORMAL),
    diarization: bool = Form(True),
    num_speakers: int = Form(2, ge=0, le=10),
    _: None = Depends(require_api_key)  # vyžádována autorizace
):
    # normalizace názvu: UploadFile může mít filename=None a klient může poslat cestové komponenty
    original_filename = os.path.basename(file.filename or "")
    if not original_filename or not is_allowed_extension(original_filename):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        )

    # 1) jedinečné jméno souboru
    filename = f"{uuid.uuid4()}_{original_filename}"
    filepath = os.path.join(UPLOAD_DIR, filename)

    # 2) uloží soubor do UPLOAD_DIR
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    with open(filepath, "wb") as f:
        f.write(await file.read())

    # ověřím, že jde opravdu o audio a získám délku
    duration_seconds = probe_audio_duration(filepath)
    if duration_seconds <= 0:
        try:
            os.remove(filepath)
        except:
            pass
        raise HTTPException(status_code=400, detail="Invalid or unreadable audio file")

    # převedu priority text → INT a volby serializuji deterministicky,
    # protože options_json je součástí klíče výsledkové cache.
    priority_int = priority.db
    options = {"diarization": diarization}
    if diarization:
        options["num_speakers"] = num_speakers
    options_json = json.dumps(
        options,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )

    # Úklid před hledáním cache odstraní případné expirované kandidáty.
    cleanup_expired_jobs()

    # Hash evidujeme u každého validního audia; USE_CACHE řídí pouze vyhledávání.
    audio_sha256 = compute_audio_sha256(filepath)
    cached_job = (
        find_cached_result(audio_sha256, options_json)
        if USE_CACHE
        else None
    )

    if cached_job:
        job_id = str(uuid.uuid4())
        create_job(
            job_id,
            filepath,
            priority_int,
            duration_seconds,
            options_json,
            audio_sha256=audio_sha256,
            cache_hit=True,
            status=STATUS_COMPLETED,
            transcription_text=cached_job["transcription_text"],
            speaker_turns_json=cached_job.get("speaker_turns_json"),
            processing_seconds=None,
        )
        try:
            os.remove(filepath)
        except OSError as exc:
            logger.warning("Nelze odstranit audio po zásahu cache %s: %s", filepath, exc)

        logger.info(
            "Job %s - cache hit, použit výsledek jobu %s",
            job_id,
            cached_job["id"],
        )
        return {
            "job_id": job_id,
            "status": JobStatus.COMPLETED,
            "priority": priority,
            "diarization": diarization,
            "num_speakers": num_speakers if diarization else None,
            "transcription_text": cached_job["transcription_text"],
            "speaker_turns": decode_speaker_turns(dict(cached_job))["speaker_turns"],
            "processing_seconds": None,
            "cache_hit": True,
            "queue_position": 0,
            "eta_seconds": None,
        }

    # 3) Vytvořím job v DB včetně hashe audia.
    job_id = str(uuid.uuid4())
    create_job(
        job_id,
        filepath,
        priority_int,
        duration_seconds,
        options_json,
        audio_sha256=audio_sha256,
    )

    # 4) zařadím do fronty podle priority (string verze)
    enqueue_job(job_id, priority)

    # 5) zjistím, kolik jobů je před + ETA
    position = get_job_position(job_id)
    eta = get_eta(job_id)

    return {
        "job_id": job_id,
        "status": JobStatus.QUEUED,
        "priority": priority,
        "diarization": diarization,
        "num_speakers": num_speakers if diarization else None,
        "cache_hit": False,
        "queue_position": position,
        "eta_seconds": eta
    }


# zrušení jobu (POST /jobs/{job_id}/cancel)
@app.post(
    "/jobs/{job_id}/cancel",
    tags=["Jobs"],
    summary="Zrušení jobu ve frontě",
    description="""
Zruší job, pokud je stále ve stavu **queued**.

Operace provede:
- odstranění jobu z Redis fronty (high/normal)
- změnu stavu v DB na `canceled`
- vrátí detail jobu ve stejném formátu jako **GET /jobs/{job_id}**

Pokud je job již:
- `processing` – zpracovává se a nelze jej zrušit
- `completed` – již je dokončený
- `failed` – job selhal

→ v těchto případech API vrátí chybu **409 Conflict**.
""",
    responses={
        200: {"description": "Job byl úspěšně zrušen."},
        401: {"description": "Neplatný Bearer API klíč."},
        404: {"description": "Job nebyl nalezen."},
        409: {"description": "Job nelze zrušit (není ve stavu queued)."}
    }
)
def cancel_job(
    job_id: str,
    #request: Request,
    _: None = Depends(require_api_key)  # vyžádována autorizace
):
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    # job lze zrušit pouze ve stavu 'queued'
    if job["status"] != STATUS_QUEUED:
        current_status = JobStatus.from_db(job["status"])
        raise HTTPException(
            status_code=409,
            detail=f"Job je ve stavu '{current_status}' a nelze jej zrušit"
        )

    # odstranění z Redis front
    remove_job_from_queues(job_id)

    # správné nastavení canceled
    update_job_status(job_id, STATUS_CANCELED)

    # vrátíme přesně to, co get_job()
    updated = get_job(job_id)

    # převedeme priority a status z INT → STR tak jako v GET
    updated["priority"] = Priority.from_db(updated["priority"])
    updated["status"]   = JobStatus.from_db(updated["status"])
    decode_speaker_turns(updated)

    return updated


# informace o stavu služby (GET /health)
@app.get(
    "/health",
    tags=["System"],
    summary="Kontrola provozuschopnosti služby",
    description="""
Vrátí stav základních infrastrukturních závislostí služby.

Kontroluje:
- dostupnost Redis serveru
- stav ASR workerů (běžící vs. registrované)

Služba je považována za neprovozuschopnou, pokud:
- Redis není dostupný
- neběží žádný ASR worker
""",
    responses={
        200: {"description": "Služba je v provozuschopném stavu."},
        500: {"description": "Služba není schopna zpracovávat požadavky."},
    }
)
def health():
    # Redis dostupnost
    if not is_redis_available(
        host=REDIS_HOST,
        port=REDIS_PORT,
        db=REDIS_DB,
    ):
        raise HTTPException(status_code=500, detail="Redis is not available")

    # Workeři
    running, total = get_workers_status("whisper-worker@*.service")

    if running == 0:
        raise HTTPException(status_code=500, detail="No ASR workers are running")

    last_completed = get_last_completed_job_ts()
    last_completed_iso = last_completed.isoformat() if last_completed else None

    return {
        "status": "ok",
        "redis_ok": True,
        "workers": {
            "running": running,
            "total": total
        },
        "last_completed_job_at": last_completed_iso,
    }


# základní systémová statistika (GET /stats)
@app.get(
    "/stats",
    tags=["System"],
    summary="Získání systémových statistik",
    description=f"""
Vrátí kompletní přehled stavu celého transkripčního systému.

**Obsah odpovědi**

### 1) Joby
- počty jobů v jednotlivých stavech (`queued`, `processing`, `completed`, `failed`, `canceled`)
- podíl selhání (`fail_rate`) na základě všech dokončených jobů

### 2) Fronty (Redis, dvě priority)
- `high` – prioritní fronta
- `normal` – běžná fronta
- pro každou frontu:
  - počet čekajících jobů
  - celková délka nahrávek ve frontě (`total_duration`)
  - odhad potřebného času k vyprázdnění (`eta_seconds`)
    - počítá se pomocí `processing_speed` z dokončených jobů

### 3) Ostatní metriky
- `processing_speed` – počet sekund audia, které workeři zpracují za 1 sekundu reálného času
  neboli inverzní real-time factor RTFx (odvozeno z historických jobů)
- `jobs_past_retention` – počet jobů, jejichž stáří překročilo aktuálně nastavenou retenční dobu ({RETENTION_DAYS} dní; proměnná `JOB_RETENTION_DAYS`) a které jsou kandidáty na automatické odstranění podle `updated_at`.
- `cache_hits` – počet dokončených jobů vyřešených z výsledkové cache
- `cache_hit_rate` – podíl zásahů cache mezi všemi dokončenými joby; při prázdné databázi je `0.0`

Statistiky cache se vracejí vždy. Při `USE_CACHE=false` budou nové zásahy nulové,
ale případné historické zásahy zůstanou započítané.

Tento endpoint je určen pro monitoring, dashboardy, alerting nebo autoscaling workerů.
""",
    responses={
        200: {"description": "Statistiky byly úspěšně vráceny."},
        401: {"description": "Neplatný nebo chybějící Bearer API klíč."}
    }
)
def get_stats(
    #request: Request,
    _: None = Depends(require_api_key)  # vyžádována autorizace
):
    # načíst joby z DB
    jobs = get_all_jobs()

    # statistiky stavů, předvyplním všechny statusy z enumů na 0
    status_counts = {status.value: 0 for status in JobStatus}

    threshold = datetime.now(UTC) - timedelta(days=RETENTION_DAYS)
    jobs_past_retention = 0

    # teď inkrementujeme podle skutečných jobů
    for job in jobs:
        status_counts[JobStatus.from_db(job["status"]).value] += 1

        updated = datetime.fromisoformat(job["updated_at"])
        if updated < threshold:
            jobs_past_retention += 1

    # FRONTY (Redis přes job_queue helpery)
    high_ids = get_ids_in_queue(Priority.HIGH)
    normal_ids = get_ids_in_queue(Priority.NORMAL)

    # součet durations
    high_total = get_total_duration_for_queue(Priority.HIGH)
    normal_total = get_total_duration_for_queue(Priority.NORMAL)

    # kolik sekund audia zpracují workers za 1 sekundu reálného času (DB)
    # neboli RTFx (inverzní real-time factor)
    speed = get_processing_speed()
    cache_stats = get_cache_stats()

    # odhady ETA pro každou frontu samostatně
    def eta(seconds: int):
        if speed and speed > 0:
            return int(seconds / speed)
        return seconds

    return {
        "queues": {
            "high": {
                "name": QUEUE_HIGH,
                "count": len(high_ids),
                "total_duration": high_total,
                "eta_seconds": eta(high_total)
            },
            "normal": {
                "name": QUEUE_NORMAL,
                "count": len(normal_ids),
                "total_duration": normal_total,
                "eta_seconds": eta(normal_total)
            }
        },
        "jobs": {
            **status_counts,
            "fail_rate": round(get_fail_rate(), 2)
        },
        "processing_speed": round(speed, 2) if speed is not None else None,
        "jobs_past_retention": jobs_past_retention,
        "cache_hits": cache_stats["cache_hits"],
        "cache_hit_rate": round(cache_stats["cache_hit_rate"], 4),
    }


# informace o verzi aplikace (GET /version)
@app.get(
    "/version",
    tags=["System"],
    summary="Informace o běžící verzi aplikace",
    description="""
Vrátí verzi aktuálně nasazené instance aplikace.

Endpoint slouží pro rychlou kontrolu, jaká verze backendu právě běží
(např. po deployi, při debugování nebo pro monitoring).
"""
)
def get_version():
    return {
        "version": APP_VERSION
    }



# pro debug ok, jinak čistší spouštět přes: uvicorn api:app --host 0.0.0.0 --port 4001
if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host=APP_API_HOST,
        port=APP_API_PORT,
        reload=DEBUG_RELOAD
    )
