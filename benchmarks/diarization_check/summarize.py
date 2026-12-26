#!/usr/bin/env python3
"""Souhrn a poslechový report jednoho běhu diarization_check.

Vytvoří v adresáři běhu summary.json, summary.md a report.html. Lze spustit
i samostatně a report přegenerovat:  python summarize.py output/<běh>
"""

from __future__ import annotations

import html
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any


def load_results(run_dir: Path) -> list[dict[str, Any]]:
    with (run_dir / "results.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_summary(run_info: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    completed = [r for r in rows if r.get("status") == "completed"]
    check_names = sorted({name for r in completed for name in r.get("checks", {})})
    failed_checks = {
        name: [r["id"] for r in completed if not r["checks"].get(name, True)] for name in check_names
    }
    flags = Counter(flag for r in completed for flag in r.get("flags", []))
    stat = lambda key: [r["stats"][key] for r in completed if r.get("stats", {}).get(key) is not None]
    proc = sum(r.get("processing_sec") or 0 for r in completed)
    dur = sum(r.get("duration_sec") or 0 for r in completed)

    def med(values):
        return round(statistics.median(values), 4) if values else None

    return {
        "tag": run_info.get("tag"),
        "api_version": run_info.get("api_version"),
        "git_commit": run_info.get("git_commit"),
        "num_speakers": run_info.get("num_speakers"),
        "files": len(rows),
        "completed": len(completed),
        "errors": [r["id"] for r in rows if r.get("status") != "completed"],
        "passed": sum(1 for r in completed if r.get("passed")),
        "failed_checks": {k: v for k, v in failed_checks.items() if v},
        "check_pass_counts": {k: len(completed) - len(v) for k, v in failed_checks.items()},
        "flags": dict(flags),
        "speaker_count_distribution": dict(Counter(r["stats"]["num_speakers"] for r in completed)),
        "median_minor_share": med(stat("minor_share")),
        "median_switches_per_min": med(stat("switches_per_min")),
        "median_plain_similarity": med(stat("plain_similarity")),
        "audio_hours": round(dur / 3600, 3),
        "rtfx": round(dur / proc, 2) if proc else None,
    }


def summary_md(s: dict[str, Any]) -> str:
    lines = [
        f"# Diarization check: {s['tag']}",
        "",
        f"- API verze: {s['api_version']}, commit klienta: {s['git_commit']}, num_speakers: {s['num_speakers']}",
        f"- Soubory: {s['files']}, dokončeno: {s['completed']}, chyby API: {len(s['errors'])}",
        f"- Prošlo všemi kontrolami: {s['passed']} / {s['completed']}",
        f"- Audio: {s['audio_hours']} h, RTFx: {s['rtfx']}",
        f"- Počet mluvčích: {s['speaker_count_distribution']}",
        f"- Medián podílu menšinového mluvčího: {s['median_minor_share']}",
        f"- Medián střídání za minutu: {s['median_switches_per_min']}",
        f"- Medián shody s během bez diarizace: {s['median_plain_similarity']}",
        "",
        "## Kontroly",
        "",
        "| kontrola | prošlo |",
        "|---|---|",
    ]
    lines += [f"| {k} | {v} / {s['completed']} |" for k, v in sorted(s["check_pass_counts"].items())]
    lines += ["", "## Příznaky k poslechu", "", "| příznak | počet |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in sorted(s["flags"].items())] or ["| – | 0 |"]
    if s["failed_checks"]:
        lines += ["", "## Neprošlé kontroly", ""]
        lines += [f"- **{k}**: {', '.join(v)}" for k, v in sorted(s["failed_checks"].items())]
    if s["errors"]:
        lines += ["", "## Chyby API", "", *[f"- {e}" for e in s["errors"]]]
    return "\n".join(lines) + "\n"


def _fmt_time(sec: float) -> str:
    return f"{int(sec // 60)}:{sec % 60:04.1f}"


def report_html(run_info: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    audio_dir = run_info.get("audio_dir", "")
    rows = sorted(rows, key=lambda r: (r.get("passed", False), not r.get("flags"), r["id"]))
    parts = []
    for r in rows:
        badges = []
        if r.get("status") != "completed":
            badges.append(f'<span class="b fail">{html.escape(str(r.get("status")))}</span>')
        elif not r.get("passed"):
            failed = [k for k, v in r.get("checks", {}).items() if not v]
            badges.append(f'<span class="b fail">FAIL: {html.escape(", ".join(failed))}</span>')
        badges += [f'<span class="b flag">{html.escape(f)}</span>' for f in r.get("flags", [])]
        st = r.get("stats", {})
        meta = (f'{st.get("num_speakers", "?")} mluvčí · {st.get("num_turns", "?")} promluv · '
                f'menšinový {st.get("minor_share", "?")} · {st.get("switches_per_min", "?")} stř./min'
                + (f' · shoda {st["plain_similarity"]}' if "plain_similarity" in st else ""))
        turns = "".join(
            f'<tr data-t="{float(t["start"]):.2f}" class="{html.escape(str(t.get("speaker")))}">'
            f'<td class="tm">{_fmt_time(float(t["start"]))}</td>'
            f'<td class="sp">{html.escape(str(t.get("speaker")))}</td>'
            f'<td>{html.escape(str(t.get("text", "")))}</td></tr>'
            for t in (r.get("speaker_turns") or [])
        )
        src = html.escape(f"{audio_dir}/{r['file']}".replace("\\", "/"))
        flagged = "1" if (r.get("flags") or not r.get("passed")) else "0"
        parts.append(
            f'<section data-flagged="{flagged}"><h2>{html.escape(r["id"])}</h2>'
            f'<div>{"".join(badges)} <span class="meta">{html.escape(meta)}</span></div>'
            f'<audio controls preload="none" src="{src}"></audio>'
            f'<table>{turns}</table></section>'
        )
    title = html.escape(f"Diarization check – {run_info.get('tag')}")
    return f"""<!doctype html>
<html lang="cs"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
body{{font:14px/1.45 system-ui,sans-serif;margin:16px auto;max-width:1000px;padding:0 16px;background:#fff;color:#222}}
section{{border-top:1px solid #ddd;padding:12px 0}} h2{{font-size:15px;margin:0 0 4px}}
.b{{display:inline-block;border-radius:4px;padding:1px 6px;margin-right:4px;font-size:12px}}
.fail{{background:#fdd;color:#900}} .flag{{background:#fff3cd;color:#7a5b00}} .meta{{color:#666;font-size:12px}}
audio{{width:100%;margin:6px 0}} table{{border-collapse:collapse;width:100%}}
td{{padding:2px 6px;vertical-align:top}} tr{{cursor:pointer}} tr:hover{{background:#f3f3f3}}
.tm{{color:#888;white-space:nowrap;width:1%}} .sp{{white-space:nowrap;width:1%;font-weight:600}}
.SPEAKER_00 .sp{{color:#1f6feb}} .SPEAKER_01 .sp{{color:#c2410c}} .SPEAKER_02 .sp{{color:#15803d}}
body.only-flagged section[data-flagged="0"]{{display:none}}
</style></head><body>
<h1>{title}</h1>
<p>Klik na promluvu přehraje nahrávku od jejího začátku. Neprošlé a označené hovory jsou nahoře.
<label><input type="checkbox" id="of"> jen označené</label></p>
{"".join(parts)}
<script>
document.getElementById('of').onchange=e=>document.body.classList.toggle('only-flagged',e.target.checked);
document.querySelectorAll('tr[data-t]').forEach(tr=>tr.onclick=()=>{{
  const a=tr.closest('section').querySelector('audio');
  document.querySelectorAll('audio').forEach(x=>{{if(x!==a)x.pause()}});
  a.currentTime=parseFloat(tr.dataset.t);a.play();}});
</script></body></html>
"""


def write_summary(run_dir: Path) -> dict[str, Any]:
    run_info = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    rows = load_results(run_dir)
    summary = build_summary(run_info, rows)
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "summary.md").write_text(summary_md(summary), encoding="utf-8")
    (run_dir / "report.html").write_text(report_html(run_info, rows), encoding="utf-8")
    return summary


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Použití: python summarize.py output/<běh>", file=sys.stderr)
        sys.exit(2)
    write_summary(Path(sys.argv[1]))
