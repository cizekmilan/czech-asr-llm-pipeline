#!/usr/bin/env python3
"""Dávka benchmarků vlivu předzpracování audia na výstup my_asr.

Pro každou kombinaci opakování × varianta filtru × dataset:
  1. zastaví worker a do nasazeného audio_preprocessing.py vloží FFmpeg filtr (-af),
  2. spustí worker a počká na jeho start,
  3. spustí asr_eval proti lokálnímu API (cache vypnutá),
  4. ověří úplnost výsledku a archivuje ho do output/<session>_r<N>_<varianta>_<dataset>/
     spolu s EXPERIMENT_COMPLETE.json a použitým audio_preprocessing.py.

Na konci (i při chybě nebo přerušení) vrátí původní audio_preprocessing.py a worker
uvede do stavu před spuštěním. Dokončené běhy se při opakovaném spuštění přeskočí.
V každém opakování se rotuje pořadí variant, aby časový drift serveru nedopadal
vždy na stejnou variantu.

Vyžaduje root (systemctl, zápis do nasazení). Bez --execute pouze vypíše plán.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
EVAL_DIR = HERE.parent / "asr_eval"

# Testované varianty: název → hodnota FFmpeg parametru -af (prázdná = jen převod).
FILTERS = {
    "none": "",
    "loudnorm": "loudnorm=I=-16:TP=-1.5:LRA=11",
    "afftdn_loudnorm": "afftdn,loudnorm=I=-16:TP=-1.5:LRA=11",
}
DATASETS = ("cv17", "local")

# Řádek příkazu FFmpeg v audio_preprocessing.py, před který se vkládá "-af <filtr>".
FFMPEG_MARKER = '        "-ac",'
BASE_FFMPEG = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-nostdin", "-i", "INPUT"]
OUTPUT_FFMPEG = ["-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "OUTPUT"]

WORKER_READY_LINE = "Worker started."
WORKER_START_TIMEOUT_SEC = 900


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--execute", action="store_true", help="dávku skutečně spustit (jinak jen plán)")
    p.add_argument("--session", default="preproc_3x", help="prefix názvů běhů (písmena, číslice, _)")
    p.add_argument("--repetitions", type=int, default=3)
    p.add_argument("--cv17-samples", type=int, default=1000, help="počet vzorků CV17 testu")
    p.add_argument("--output-dir", type=Path, default=HERE / "output", help="archiv dokončených běhů")
    p.add_argument("--work-dir", type=Path, default=HERE / "work", help="rozpracované běhy, záloha, zámek")
    p.add_argument("--deploy-dir", type=Path, default=Path("/opt/whisper"), help="nasazení my_asr")
    p.add_argument("--worker-unit", default="whisper-worker@1.service")
    p.add_argument("--worker-log", type=Path, default=Path("/var/log/whisper/worker-1.log"))
    p.add_argument("--base-url", default="http://127.0.0.1:4001")
    p.add_argument("--gpu", help="CUDA_VISIBLE_DEVICES pro asr_eval (SemDist); index nebo UUID")
    return p.parse_args()


# --- plán ---------------------------------------------------------------------

def build_plan(repetitions: int) -> list[tuple[int, str, str]]:
    """Seznam (opakování, varianta, dataset); pořadí variant se každé opakování posune."""
    variants = list(FILTERS)
    plan = []
    for repetition in range(1, repetitions + 1):
        shift = (repetition - 1) % len(variants)
        for variant in variants[shift:] + variants[:shift]:
            for dataset in DATASETS:
                plan.append((repetition, variant, dataset))
    return plan


def run_label(session: str, repetition: int, variant: str, dataset: str) -> str:
    return f"{session}_r{repetition}_{variant}_{dataset}"


# --- nasazení a worker --------------------------------------------------------

def systemctl(action: str, unit: str) -> None:
    subprocess.run(["systemctl", action, unit], check=True)


def is_active(unit: str) -> bool:
    return subprocess.run(["systemctl", "is-active", "--quiet", unit]).returncode == 0


def patch_preprocessing(original: str, filters: str) -> str:
    """Vrátí zdroj audio_preprocessing.py s vloženým FFmpeg filtrem."""
    if not filters:
        return original
    insert = f'        "-af",\n        {filters!r},\n'
    return original.replace(FFMPEG_MARKER, insert + FFMPEG_MARKER)


def check_original(original: str) -> None:
    if original.count(FFMPEG_MARKER) != 1 or '"-af"' in original:
        raise RuntimeError("Neočekávaná podoba audio_preprocessing.py (marker nenalezen nebo už obsahuje -af).")


def deployment_hashes(deploy_dir: Path, preprocessing: Path) -> dict[str, str]:
    """SHA-256 ostatních .py souborů nasazení; během dávky se nesmí změnit."""
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(deploy_dir.glob("*.py"))
        if path != preprocessing
    }


def install_preprocessing(path: Path, source: str) -> None:
    path.write_text(source, encoding="utf-8")
    subprocess.run([sys.executable, "-m", "py_compile", str(path)], check=True)


def restart_worker(unit: str, log: Path) -> None:
    """Spustí worker a počká na řádek o startu v jeho logu."""
    offset = log.stat().st_size if log.exists() else 0
    systemctl("start", unit)
    deadline = time.monotonic() + WORKER_START_TIMEOUT_SEC
    while time.monotonic() < deadline:
        if log.exists():
            with log.open(encoding="utf-8", errors="replace") as handle:
                handle.seek(offset)
                if WORKER_READY_LINE in handle.read():
                    return
        time.sleep(1)
    raise RuntimeError(f"Worker nenastartoval do {WORKER_START_TIMEOUT_SEC} s.")


def load_api_key(deploy_dir: Path) -> str:
    """API klíč z prostředí, jinak APP_API_KEY z .env nasazení (hodnota se nevypisuje)."""
    key = os.environ.get("STARNET_ASR_API_KEY")
    if not key:
        code = f"from dotenv import dotenv_values; print(dotenv_values({str(deploy_dir / '.env')!r}).get('APP_API_KEY') or '')"
        key = subprocess.check_output([str(deploy_dir / ".venv/bin/python"), "-c", code], text=True).strip()
    if not key:
        raise RuntimeError("Chybí API klíč pro benchmark.")
    return key


# --- benchmark ----------------------------------------------------------------

def expected_samples(config: dict[str, Any]) -> int:
    if config["dataset"].get("max_samples"):
        return int(config["dataset"]["max_samples"])
    data_dir = EVAL_DIR / config["dataset"]["path"]
    return len(list(data_dir.glob("*.wav")))


def make_config(template: Path, label: str, dataset: str, attempt: Path, args: argparse.Namespace) -> dict[str, Any]:
    config = yaml.safe_load(template.read_text(encoding="utf-8"))
    config["run"].update(name=label, output_root=str(attempt / "output"))
    config["model"].update(cache=False, base_url=args.base_url)
    if dataset == "cv17":
        config["dataset"]["max_samples"] = args.cv17_samples
    return config


def run_benchmark(config_path: Path, attempt: Path, env: dict[str, str]) -> Path:
    """Spustí asr_eval a vrátí adresář s jediným výsledkem."""
    with (attempt / "benchmark.log").open("w", encoding="utf-8") as log:
        subprocess.run(
            [sys.executable, "-u", "eval_asr.py", "--config", str(config_path)],
            cwd=EVAL_DIR, env=env, stdout=log, stderr=subprocess.STDOUT, check=True,
        )
    results = list((attempt / "output").glob("*/metrics.json"))
    if len(results) != 1:
        raise RuntimeError(f"Chybí jednoznačný výsledek v {attempt / 'output'}.")
    return results[0].parent


def validate(result_dir: Path, expected: int) -> None:
    metrics = json.loads((result_dir / "metrics.json").read_text(encoding="utf-8"))
    if metrics["failed_count"] or metrics["sample_count"] != expected:
        raise RuntimeError(
            f"Neúplný benchmark ({metrics['sample_count']}/{expected}, chyb {metrics['failed_count']}); "
            f"logy zachovány v {result_dir.parent.parent}."
        )


def archive(result_dir: Path, dest: Path, metadata: dict[str, Any], preprocessing: Path) -> None:
    (result_dir / "EXPERIMENT_COMPLETE.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    shutil.copy2(preprocessing, result_dir / "audio_preprocessing.py")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(result_dir), str(dest))


# --- hlavní běh ---------------------------------------------------------------

def main() -> int:
    args = parse_args()
    if not args.session.replace("_", "").isalnum():
        raise ValueError("Neplatný název session.")

    plan = build_plan(args.repetitions)
    for repetition, variant, dataset in plan:
        print(run_label(args.session, repetition, variant, dataset))
    if not args.execute:
        print("Pouze plán; spuštění pomocí --execute.")
        return 0
    if os.geteuid() != 0:
        raise PermissionError("Dávka vyžaduje root (systemctl, zápis do nasazení).")

    preprocessing = args.deploy_dir / "audio_preprocessing.py"
    work = args.work_dir / args.session
    work.mkdir(parents=True, exist_ok=True)
    lock = (work / "batch.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # jen jedna dávka najednou

    # Záloha originálu a šablon configů vzniká jen při prvním spuštění session.
    backup = work / "audio_preprocessing.original.py"
    if not backup.exists():
        shutil.copy2(preprocessing, backup)
        for dataset in DATASETS:
            shutil.copy2(EVAL_DIR / f"configs/{dataset}_starnet_asr_api.yaml", work / f"{dataset}.yaml")
    original = backup.read_text(encoding="utf-8")
    check_original(original)

    env = os.environ.copy()
    env["STARNET_ASR_API_KEY"] = load_api_key(args.deploy_dir)
    if args.gpu:
        env["CUDA_VISIBLE_DEVICES"] = args.gpu

    hashes = deployment_hashes(args.deploy_dir, preprocessing)
    frozen = work / "pipeline_hashes.json"
    if frozen.exists() and json.loads(frozen.read_text(encoding="utf-8")) != hashes:
        raise RuntimeError("Nasazení se od začátku dávky změnilo; nelze pokračovat.")
    frozen.write_text(json.dumps(hashes, indent=2), encoding="utf-8")

    def on_sigterm(signum, frame):
        raise KeyboardInterrupt("Dávka zastavena signálem.")
    signal.signal(signal.SIGTERM, on_sigterm)

    worker_was_active = is_active(args.worker_unit)
    try:
        for repetition, variant, dataset in plan:
            label = run_label(args.session, repetition, variant, dataset)
            dest = args.output_dir / label
            if (dest / "EXPERIMENT_COMPLETE.json").exists():
                print("SKIP", label, flush=True)
                continue
            if dest.exists():
                raise RuntimeError(f"Neúplný archiv: {dest}")

            filters = FILTERS[variant]
            patched = patch_preprocessing(original, filters)
            systemctl("stop", args.worker_unit)
            install_preprocessing(preprocessing, patched)
            restart_worker(args.worker_unit, args.worker_log)

            attempt = work / label / time.strftime("%Y%m%d_%H%M%S")
            attempt.mkdir(parents=True)
            config = make_config(work / f"{dataset}.yaml", label, dataset, attempt, args)
            config_path = attempt / "config.yaml"
            config_path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")

            print("RUN", label, flush=True)
            result_dir = run_benchmark(config_path, attempt, env)
            validate(result_dir, expected_samples(config))

            metadata = {
                "repetition": repetition,
                "variant": variant,
                "dataset": dataset,
                "pipeline_sha256": hashes,
                "filters": filters,
                "source_sha256": hashlib.sha256(patched.encode()).hexdigest(),
                "ffmpeg": BASE_FFMPEG + (["-af", filters] if filters else []) + OUTPUT_FFMPEG,
            }
            archive(result_dir, dest, metadata, preprocessing)
            print("ARCHIVED", dest, flush=True)
    finally:
        systemctl("stop", args.worker_unit)
        install_preprocessing(preprocessing, original)
        if worker_was_active:
            restart_worker(args.worker_unit, args.worker_log)
        state = "spuštěn" if worker_was_active else "zastaven (jako před dávkou)"
        print(f"Původní preprocessing obnoven; worker {state}.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
