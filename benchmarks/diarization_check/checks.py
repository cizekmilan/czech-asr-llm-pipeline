"""Kontroly výstupu diarizace bez referenčních mluvčích.

Každá kontrola vrací True/False (prošlo/neprošlo). Příznaky (flags) neznamenají
chybu, jen označují hovory vhodné k ručnímu poslechu.
"""

from __future__ import annotations

import difflib
import re
from typing import Any

LINE_RE = re.compile(r"^\[(SPEAKER_\d{2})\] (\S.*)$")
WORD_RE = re.compile(r"\w+", re.UNICODE)

# Výchozí prahy příznaků; lze přepsat parametry run_check.py.
DEFAULT_THRESHOLDS = {
    "minor_share": 0.05,        # podíl slov méně mluvícího účastníka
    "switches_per_min": 20.0,   # střídání mluvčích za minutu
    "long_turn_sec": 120.0,     # jedna promluva delší než tato hodnota
    "plain_similarity": 0.90,   # shoda slov s během bez diarizace
    "end_tolerance_sec": 1.0,   # konec promluvy smí přesáhnout délku audia
}


def words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def parse_lines(text: str) -> tuple[list[tuple[str, str]], list[str]]:
    """Rozdělí transcription_text na (mluvčí, text); vrátí i neplatné řádky."""
    parsed, invalid = [], []
    for line in (text or "").splitlines():
        if not line.strip():
            continue
        match = LINE_RE.match(line)
        if match:
            parsed.append((match.group(1), match.group(2).strip()))
        else:
            invalid.append(line)
    return parsed, invalid


def strip_labels(text: str) -> str:
    return " ".join(
        LINE_RE.sub(r"\2", line).strip() for line in (text or "").splitlines() if line.strip()
    )


def similarity(a: str, b: str) -> float:
    wa, wb = words(a), words(b)
    if not wa and not wb:
        return 1.0
    return difflib.SequenceMatcher(None, wa, wb, autojunk=False).ratio()


def evaluate(
    transcription_text: str,
    speaker_turns: list[dict[str, Any]] | None,
    duration_sec: float,
    num_speakers: int,
    plain_text: str | None = None,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Vyhodnotí jeden hovor. Vrací checks (bool), flags (seznam) a stats."""
    th = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    turns = speaker_turns or []
    parsed, invalid = parse_lines(transcription_text)

    speakers_in_order: list[str] = []
    for turn in turns:
        if turn.get("speaker") not in speakers_in_order:
            speakers_in_order.append(turn.get("speaker"))

    starts = [float(t.get("start", 0)) for t in turns]
    checks = {
        "has_speaker_turns": speaker_turns is not None,
        "format_lines": not invalid,
        "lines_match_turns": parsed == [(t.get("speaker"), str(t.get("text", "")).strip()) for t in turns],
        "speaker_count_ok": len(speakers_in_order) <= num_speakers if num_speakers else True,
        "labels_sequential": speakers_in_order == [f"SPEAKER_{i:02d}" for i in range(len(speakers_in_order))],
        "no_empty_turns": all(words(str(t.get("text", ""))) for t in turns),
        "adjacent_speakers_differ": all(a.get("speaker") != b.get("speaker") for a, b in zip(turns, turns[1:])),
        "times_valid": all(
            0.0 <= float(t["start"]) <= float(t["end"]) <= duration_sec + th["end_tolerance_sec"]
            for t in turns
        ) and starts == sorted(starts),
    }

    word_counts: dict[str, int] = {}
    for turn in turns:
        word_counts[turn.get("speaker")] = word_counts.get(turn.get("speaker"), 0) + len(words(str(turn.get("text", ""))))
    total_words = sum(word_counts.values())
    minor_share = (min(word_counts.values()) / total_words) if len(word_counts) >= 2 and total_words else 0.0
    switches = sum(1 for a, b in zip(turns, turns[1:]) if a.get("speaker") != b.get("speaker"))
    switches_per_min = switches / (duration_sec / 60.0) if duration_sec > 0 else 0.0
    longest_turn = max((float(t["end"]) - float(t["start"]) for t in turns), default=0.0)

    stats: dict[str, Any] = {
        "num_turns": len(turns),
        "num_speakers": len(speakers_in_order),
        "words": total_words,
        "words_by_speaker": word_counts,
        "minor_share": round(minor_share, 4),
        "switches_per_min": round(switches_per_min, 2),
        "longest_turn_sec": round(longest_turn, 2),
        "first_speaker": speakers_in_order[0] if speakers_in_order else None,
    }

    flags = []
    if total_words == 0:
        flags.append("empty_transcript")
    elif len(speakers_in_order) == 1:
        flags.append("single_speaker")
    elif minor_share < th["minor_share"]:
        flags.append("minor_speaker_share")
    if switches_per_min > th["switches_per_min"]:
        flags.append("high_switch_rate")
    if longest_turn > th["long_turn_sec"]:
        flags.append("long_turn")

    if plain_text is not None:
        sim = similarity(strip_labels(transcription_text), plain_text)
        stats["plain_similarity"] = round(sim, 4)
        if sim < th["plain_similarity"]:
            flags.append("plain_mismatch")

    return {"passed": all(checks.values()), "checks": checks, "flags": flags, "stats": stats}
