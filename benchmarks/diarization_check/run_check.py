#!/usr/bin/env python3
"""Ověření režimu diarizace my_asr na lokálních telefonních hovorech.

Každý WAV pošle přes API s diarization=true, uloží odpověď včetně speaker_turns,
vyhodnotí kontroly z checks.py a na konci vytvoří summary.md/json a report.html.
Výsledky jednotlivých běhů zůstávají v output/ pro opakované porovnání (compare.py).

Příklad (z adresáře benchmarks/diarization_check):
    export STARNET_ASR_API_KEY="..."
    python run_check.py --tag candidate-x \
        --plain-predictions ../asr_eval/output/<běh>_local_starnet_asr_api/predictions.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import requests

from checks import DEFAULT_THRESHOLDS, evaluate
from summarize import write_summary

HERE = Path(__file__).resolve().parent
DEFAULT_AUDIO_DIR = HERE.parent / "asr_eval" / "data" / "local" / "raw"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", required=True, help="označení běhu (např. tag/commit kandidáta); je součástí názvu adresáře")
    p.add_argument("--audio-dir", type=Path, default=DEFAULT_AUDIO_DIR)
    p.add_argument("--base-url", default="http://asr-server.example.com:4001")
    p.add_argument("--api-key-env", default="STARNET_ASR_API_KEY")
    p.add_argument("--num-speakers", type=int, default=2, help="0 = automatický odhad")
    p.add_argument("--plain-predictions", type=Path, help="predictions.jsonl z asr_eval běhu bez diarizace pro porovnání textu")
    p.add_argument("--max-files", type=int, help="zpracovat jen prvních N souborů (zkušební běh)")
    p.add_argument("--resume", type=Path, help="pokračovat v nedokončeném běhu (adresář v output/)")
    p.add_argument("--output-root", type=Path, default=HERE / "output")
    p.add_argument("--poll-interval", type=float, default=5.0)
    p.add_argument("--timeout", type=float, default=3600.0)
    for key, value in DEFAULT_THRESHOLDS.items():
        p.add_argument(f"--th-{key.replace('_', '-')}", dest=f"th_{key}", type=float, default=value)
    return p.parse_args()


def git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True, text=True, timeout=30, check=True
        ).stdout.strip()
    except Exception:
        return None


class Api:
    def __init__(self, base_url: str, api_key: str, poll_interval: float, timeout: float):
        self.base_url = base_url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self.poll_interval = poll_interval
        self.timeout = timeout

    def _request(self, method: str, path: str, retries: int = 3, **kwargs: Any) -> dict[str, Any]:
        for attempt in range(retries + 1):
            try:
                r = requests.request(method, self.base_url + path, headers={**self.headers, "Connection": "close"},
                                     timeout=self.timeout, **kwargs)
                r.raise_for_status()
                return r.json()
            except (requests.ConnectionError, requests.Timeout) as exc:
                if attempt >= retries:
                    raise
                print(f"  transport error {type(exc).__name__}, retry {attempt + 1}/{retries}", flush=True)
                time.sleep(2 ** attempt)
        raise RuntimeError("unreachable")

    def version(self) -> str | None:
        try:
            return self._request("GET", "/version").get("version")
        except Exception:
            return None

    def transcribe(self, path: Path, num_speakers: int) -> dict[str, Any]:
        with path.open("rb") as audio:
            created = self._request(
                "POST", "/jobs", retries=0,
                files={"file": (path.name, audio, "audio/wav")},
                data={"priority": "normal", "diarization": "true", "num_speakers": str(num_speakers)},
            )
        job_id = created["job_id"]
        if created.get("status") == "completed":
            return created
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            status = self._request("GET", f"/jobs/{job_id}")
            if status.get("status") in {"completed", "failed", "canceled"}:
                return status
            time.sleep(self.poll_interval)
        raise TimeoutError(f"job {job_id} nedokončen do {self.timeout} s")


def load_plain(path: Path | None) -> dict[str, str]:
    if not path:
        return {}
    plain = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                plain[row["id"]] = row.get("prediction") or ""
    return plain


def main() -> int:
    args = parse_args()
    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        print(f"Chybí proměnná prostředí {args.api_key_env}.", file=sys.stderr)
        return 2

    thresholds = {k: getattr(args, f"th_{k}") for k in DEFAULT_THRESHOLDS}
    files = sorted(args.audio_dir.glob("*.wav"))
    if args.max_files:
        files = files[: args.max_files]
    if not files:
        print(f"V {args.audio_dir} nejsou žádné WAV soubory.", file=sys.stderr)
        return 2

    api = Api(args.base_url, api_key, args.poll_interval, args.timeout)
    plain = load_plain(args.plain_predictions)

    if args.resume:
        run_dir = args.resume
        run_info = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    else:
        run_dir = args.output_root / f"{datetime.now():%Y%m%d_%H%M%S}_{args.tag}"
        run_dir.mkdir(parents=True)
        run_info = {
            "tag": args.tag,
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "base_url": args.base_url,
            "api_version": api.version(),
            "git_commit": git_commit(),
            "num_speakers": args.num_speakers,
            "audio_dir": os.path.relpath(args.audio_dir, run_dir),
            "plain_predictions": str(args.plain_predictions) if args.plain_predictions else None,
            "thresholds": thresholds,
            "num_files": len(files),
        }
        (run_dir / "run.json").write_text(json.dumps(run_info, ensure_ascii=False, indent=2), encoding="utf-8")

    results_path = run_dir / "results.jsonl"
    done = set()
    if results_path.exists():
        with results_path.open(encoding="utf-8") as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}

    print(f"Běh: {run_dir}  ({len(files)} souborů, hotovo {len(done)})", flush=True)
    for index, path in enumerate(files, 1):
        file_id = path.stem
        if file_id in done:
            continue
        row: dict[str, Any] = {"id": file_id, "file": path.name}
        try:
            resp = api.transcribe(path, args.num_speakers)
            row.update({
                "job_id": resp.get("job_id") or resp.get("id"),
                "status": resp.get("status"),
                "duration_sec": resp.get("duration_seconds"),
                "processing_sec": resp.get("processing_seconds"),
                "cache_hit": resp.get("cache_hit"),
                "transcription_text": resp.get("transcription_text"),
                "speaker_turns": resp.get("speaker_turns"),
            })
            if resp.get("status") == "completed":
                row.update(evaluate(
                    resp.get("transcription_text") or "",
                    resp.get("speaker_turns"),
                    float(resp.get("duration_seconds") or 0.0),
                    args.num_speakers,
                    plain_text=plain.get(file_id),
                    thresholds=thresholds,
                ))
            else:
                row["passed"] = False
        except Exception as exc:  # zaznamenat a pokračovat dalším hovorem
            row.update({"status": "error", "error": f"{type(exc).__name__}: {exc}", "passed": False})

        with results_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        verdict = "OK" if row.get("passed") else "FAIL"
        flags = ",".join(row.get("flags", []))
        print(f"[{index}/{len(files)}] {file_id} {row.get('status')} {verdict} {flags}", flush=True)

    run_info["finished_at"] = datetime.now().isoformat(timespec="seconds")
    (run_dir / "run.json").write_text(json.dumps(run_info, ensure_ascii=False, indent=2), encoding="utf-8")
    write_summary(run_dir)
    print(f"Hotovo: {run_dir / 'summary.md'}, {run_dir / 'report.html'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
