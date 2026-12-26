#!/usr/bin/env python3
"""Porovnání dvou běhů diarization_check (např. před a po změně pipeline).

    python compare.py output/<starý běh> output/<nový běh>

Vypíše souhrn obou běhů vedle sebe a hovory, kde se výsledek změnil: kontroly,
počet mluvčích, příznaky a shodu přiřazení mluvčích ke slovům mezi běhy.
Výstup se uloží i do <nový běh>/compare_<starý běh>.md.
"""

from __future__ import annotations

import difflib
import json
import sys
from pathlib import Path
from typing import Any

from checks import words
from summarize import load_results

AGREEMENT_WARN = 0.90


def labelled_words(row: dict[str, Any]) -> list[tuple[str, str]]:
    return [(w, str(t.get("speaker"))) for t in (row.get("speaker_turns") or []) for w in words(str(t.get("text", "")))]


def speaker_agreement(a: dict[str, Any], b: dict[str, Any]) -> tuple[float | None, float]:
    """Podíl shodně přiřazených slov (na slovech shodných v obou bězích) a shoda textu."""
    wa, wb = labelled_words(a), labelled_words(b)
    matcher = difflib.SequenceMatcher(None, [w for w, _ in wa], [w for w, _ in wb], autojunk=False)
    pairs = [(wa[block.a + k][1], wb[block.b + k][1]) for block in matcher.get_matching_blocks() for k in range(block.size)]
    if not pairs:
        return None, matcher.ratio()
    same = sum(1 for x, y in pairs if x == y)
    labels = {x for x, _ in pairs} | {y for _, y in pairs}
    if len(labels) == 2:  # připustit prohození označení dvou mluvčích
        same = max(same, len(pairs) - same)
    return same / len(pairs), matcher.ratio()


def compare(dir_a: Path, dir_b: Path) -> str:
    sa = json.loads((dir_a / "summary.json").read_text(encoding="utf-8"))
    sb = json.loads((dir_b / "summary.json").read_text(encoding="utf-8"))
    ra = {r["id"]: r for r in load_results(dir_a)}
    rb = {r["id"]: r for r in load_results(dir_b)}

    keys = ["api_version", "git_commit", "completed", "passed", "speaker_count_distribution", "flags",
            "median_minor_share", "median_switches_per_min", "median_plain_similarity", "rtfx"]
    out = [f"# Porovnání {dir_a.name} → {dir_b.name}", "", "| | A | B |", "|---|---|---|"]
    out += [f"| {k} | {sa.get(k)} | {sb.get(k)} |" for k in keys]

    changes, agreements = [], []
    for file_id in sorted(set(ra) & set(rb)):
        a, b = ra[file_id], rb[file_id]
        if a.get("status") != "completed" or b.get("status") != "completed":
            if a.get("status") != b.get("status"):
                changes.append(f"| {file_id} | stav {a.get('status')} → {b.get('status')} | | |")
            continue
        notes = []
        if a.get("passed") != b.get("passed"):
            notes.append(f"kontroly {'OK' if a.get('passed') else 'FAIL'} → {'OK' if b.get('passed') else 'FAIL'}")
        na, nb = a["stats"]["num_speakers"], b["stats"]["num_speakers"]
        if na != nb:
            notes.append(f"mluvčí {na} → {nb}")
        added = sorted(set(b.get("flags", [])) - set(a.get("flags", [])))
        removed = sorted(set(a.get("flags", [])) - set(b.get("flags", [])))
        if added:
            notes.append("+" + ",".join(added))
        if removed:
            notes.append("−" + ",".join(removed))
        agreement, text_ratio = speaker_agreement(a, b)
        if agreement is not None:
            agreements.append(agreement)
        if notes or (agreement is not None and agreement < AGREEMENT_WARN):
            agr = f"{agreement:.3f}" if agreement is not None else "–"
            changes.append(f"| {file_id} | {'; '.join(notes)} | {agr} | {text_ratio:.3f} |")

    out += ["", f"Společných hovorů: {len(set(ra) & set(rb))}; jen v A: {len(set(ra) - set(rb))}; jen v B: {len(set(rb) - set(ra))}"]
    if agreements:
        agreements.sort()
        out.append(f"Shoda přiřazení mluvčích ke slovům: medián {agreements[len(agreements) // 2]:.3f}, "
                   f"minimum {agreements[0]:.3f}, pod {AGREEMENT_WARN}: {sum(a < AGREEMENT_WARN for a in agreements)}")
    out += ["", "## Změněné hovory", "", "| hovor | změna | shoda mluvčích | shoda textu |", "|---|---|---|---|"]
    out += changes or ["| – | beze změn | | |"]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Použití: python compare.py output/<běh A> output/<běh B>", file=sys.stderr)
        sys.exit(2)
    a, b = Path(sys.argv[1]), Path(sys.argv[2])
    text = compare(a, b)
    (b / f"compare_{a.name}.md").write_text(text, encoding="utf-8")
    print(text)
