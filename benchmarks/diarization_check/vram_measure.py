#!/usr/bin/env python3
"""Měření spotřeby VRAM worker procesů my_asr během plného běhu nad lokálními hovory.

Během zátěže se každou sekundu zaznamenává paměť GPU obsazená jednotlivými procesy
(nvidia-smi), výsledkem je klidový stav po načtení modelů a maximum pro každý worker.
Benchmarkový framework (asr_eval) měří prostředky jen na straně klienta, proto
se měří přímo na serveru. Spouští se jako root na serveru s nasazeným my_asr
(kvůli restartu workerů přes systemctl), přes wrapper vram_measure.sh.

Režimy zátěže:
  diar  – plná kontrola diarizace (run_check.py, všech 183 hovorů, num_speakers=2),
  plain – běh asr_eval bez diarizace (configs/local_starnet_asr_api.yaml)
          s vlastním run.name a výstupem, aby se nedotkl výsledků benchmarku.
Rozdíl maxim obou běhů = nárůst VRAM způsobený diarizací.

Příklad (z adresáře benchmarks/diarization_check):
    ./vram_measure.sh --tag vram_full
    ./vram_measure.sh --mode plain --tag vram_plain
"""

from __future__ import annotations

import argparse
import csv
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ASR_EVAL = HERE.parent / "asr_eval"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["diar", "plain"], default="diar", help="zátěž s diarizací, nebo bez ní")
    p.add_argument("--tag", help="označení běhu (výchozí vram_full / vram_plain podle režimu)")
    p.add_argument("--no-restart", action="store_true", help="nerestartovat workery (měří se z aktuálního stavu)")
    p.add_argument("--warmup", type=int, default=180, help="čekání na načtení modelů po restartu [s]")
    p.add_argument("--idle", type=int, default=60, help="délka měření klidového stavu [s]")
    p.add_argument("--config", type=Path, default=ASR_EVAL / "configs" / "local_starnet_asr_api.yaml",
                   help="konfigurace asr_eval pro režim plain")
    p.add_argument("--output-root", type=Path, default=HERE / "output")
    p.add_argument("--max-files", type=int, help="jen pro zkušební běh režimu diar")
    return p.parse_args()


def worker_units() -> dict[str, str]:
    """PID -> systemd jednotka pro běžící whisper-worker@*."""
    out = subprocess.run(["systemctl", "list-units", "--plain", "--no-legend", "whisper-worker@*.service"],
                         capture_output=True, text=True, check=True).stdout
    units = [line.split()[0] for line in out.splitlines() if line.strip()]
    result = {}
    for unit in units:
        pid = subprocess.run(["systemctl", "show", "-p", "MainPID", "--value", unit],
                             capture_output=True, text=True, check=True).stdout.strip()
        result[pid] = unit
    return result


def plain_config(out: Path, config: Path) -> Path:
    """Kopie konfigurace asr_eval s vlastním run.name a výstupem v adresáři měření."""
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    cfg.setdefault("run", {})
    cfg["run"]["name"] = f"{cfg['run'].get('name', 'run')}_vram_plain"
    cfg["run"]["output_root"] = str(out / "asr_eval")
    path = out / "config_plain.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def run_workload(args: argparse.Namespace, out: Path) -> int:
    if args.mode == "plain":
        cmd = [sys.executable, "eval_asr.py", "--config", str(plain_config(out, args.config))]
        cwd = ASR_EVAL
    else:
        cmd = [sys.executable, "run_check.py", "--tag", args.tag, "--output-root", str(out)]
        if args.max_files:
            cmd += ["--max-files", str(args.max_files)]
        cwd = HERE
    print("Spouštím:", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=cwd).returncode


def ts(value: str) -> float:
    return datetime.strptime(value.strip().split(".")[0], "%Y/%m/%d %H:%M:%S").timestamp()


def summarize(out: Path, workers: dict[str, str], idle_end: float) -> str:
    idle: dict[str, list[int]] = {}
    peak: dict[str, list[int]] = {}
    with open(out / "gpu_apps.csv", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 4:
                continue
            pid, mem = row[1].strip(), row[2].strip()
            if pid not in workers or not mem.isdigit():
                continue
            (idle if ts(row[0]) <= idle_end else peak).setdefault(pid, []).append(int(mem))
    lines = []
    for pid, unit in workers.items():
        i = statistics.median(idle.get(pid, [0]))
        m = max(peak.get(pid, [0]))
        lines.append(f"{unit} (PID {pid}): po načtení modelů {i:.0f} MiB ({i / 1024:.2f} GiB), "
                     f"maximum během běhu {m} MiB ({m / 1024:.2f} GiB)")
    gmax: dict[str, tuple[int, str]] = {}
    with open(out / "gpu_total.csv", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 5 or not row[3].strip().isdigit():
                continue
            idx, used, total = row[1].strip(), int(row[3].strip()), row[4].strip()
            gmax[idx] = (max(gmax.get(idx, (0, total))[0], used), total)
    for idx, (used, total) in sorted(gmax.items()):
        lines.append(f"GPU {idx}: maximum obsazení celé karty {used} / {total} MiB")
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    args.tag = args.tag or f"vram_{'full' if args.mode == 'diar' else 'plain'}"
    out = args.output_root / f"{datetime.now():%Y%m%d_%H%M%S}_{args.tag}"
    out.mkdir(parents=True)

    if not worker_units():
        print("Žádný běžící whisper-worker@*", file=sys.stderr)
        return 1
    if not args.no_restart:
        units = list(worker_units().values())
        print("Restart workerů (čistý stav VRAM):", " ".join(units), flush=True)
        subprocess.run(["systemctl", "restart", *units], check=True)
        print(f"Čekám {args.warmup} s na načtení modelů...", flush=True)
        time.sleep(args.warmup)

    workers = worker_units()
    (out / "workers.txt").write_text("".join(f"{pid} {unit}\n" for pid, unit in workers.items()), encoding="utf-8")
    print(f"Workery: {workers}", flush=True)

    samplers = []
    try:
        for name, query in [("gpu_apps.csv", "--query-compute-apps=timestamp,pid,used_memory,gpu_uuid"),
                            ("gpu_total.csv", "--query-gpu=timestamp,index,uuid,memory.used,memory.total")]:
            samplers.append(subprocess.Popen(["nvidia-smi", query, "--format=csv,noheader,nounits", "-l", "1"],
                                             stdout=open(out / name, "w", encoding="utf-8")))
        print(f"Klidový stav {args.idle} s...", flush=True)
        time.sleep(args.idle)
        idle_end = time.time()
        (out / "idle_end.txt").write_text(f"{int(idle_end)}\n", encoding="utf-8")

        rc = run_workload(args, out)
        if rc:
            print(f"!!! zátěž skončila s návratovým kódem {rc} (měření se přesto vyhodnotí)", flush=True)
        time.sleep(5)
    finally:
        for s in samplers:
            s.terminate()
        for s in samplers:
            s.wait()

    summary = summarize(out, workers, idle_end)
    (out / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary + f"Hotovo: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
