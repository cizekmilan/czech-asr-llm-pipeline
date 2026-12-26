#!/usr/bin/env python3

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2026-11-17

# Výčtové typy pro prioritu a stav úlohy.
# Navenek (API, Redis, odpovědi JSON) se používají textové hodnoty, v SQLite čísla.
# StrEnum se chová jako řetězec, takže serializace do JSON ani porovnání s textem se nemění;
# neplatná hodnota ale vyvolá chybu hned při převodu (Priority("hihg") -> ValueError).

from enum import StrEnum


class Priority(StrEnum):
    NORMAL = "normal"
    HIGH = "high"

    @property
    def db(self) -> int:
        """Číselná hodnota ukládaná do SQLite."""
        return _PRIORITY_TO_DB[self]

    @classmethod
    def from_db(cls, value: int) -> "Priority":
        """Převod čísla z SQLite na výčtovou hodnotu."""
        return _PRIORITY_FROM_DB[int(value)]


class JobStatus(StrEnum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"

    @property
    def db(self) -> int:
        """Číselná hodnota ukládaná do SQLite."""
        return _STATUS_TO_DB[self]

    @classmethod
    def from_db(cls, value: int) -> "JobStatus":
        """Převod čísla z SQLite na výčtovou hodnotu."""
        return _STATUS_FROM_DB[int(value)]


# mapování na čísla v SQLite (hodnoty se nesmí měnit, jsou uložené v databázi)
_PRIORITY_TO_DB = {Priority.NORMAL: 0, Priority.HIGH: 1}
_STATUS_TO_DB = {
    JobStatus.QUEUED: 0,
    JobStatus.PROCESSING: 1,
    JobStatus.COMPLETED: 2,
    JobStatus.FAILED: 3,
    JobStatus.CANCELED: 4,
}
_PRIORITY_FROM_DB = {v: k for k, v in _PRIORITY_TO_DB.items()}
_STATUS_FROM_DB = {v: k for k, v in _STATUS_TO_DB.items()}

# číselné konstanty pro práci s databází (db.py, worker.py, job_queue.py)
PRIORITY_NORMAL = Priority.NORMAL.db
PRIORITY_HIGH = Priority.HIGH.db

STATUS_QUEUED = JobStatus.QUEUED.db
STATUS_PROCESSING = JobStatus.PROCESSING.db
STATUS_COMPLETED = JobStatus.COMPLETED.db
STATUS_FAILED = JobStatus.FAILED.db
STATUS_CANCELED = JobStatus.CANCELED.db
