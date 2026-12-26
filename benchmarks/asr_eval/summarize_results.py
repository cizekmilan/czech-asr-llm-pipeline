#!/usr/bin/env python3
"""Vytvoří souhrnnou tabulku z metrics.json v adresáři output/."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path
from typing import Any

from tabulate import tabulate

COLUMNS = [
    ("dataset", "Dataset"), ("runner", "Engine"), ("model", "Model"),
    ("run_name", "Run"), ("sample_count", "Samples"), ("failed_count", "Failed"),
    ("cer", "CER"), ("wer", "WER"), ("mer", "MER"),
    ("wil", "WIL"), ("wip", "WIP"),
    ("mean_semantic_similarity", "Semantic"), ("mean_semdist", "SemDist"),
    ("mean_segment_coverage", "Seg. coverage"), ("rtf", "RTF"),
    ("rtfx", "RTFx"), ("mean_rtfx", "Mean RTFx"),
    ("total_audio_duration_sec", "Audio [s]"),
    ("total_benchmark_elapsed_sec", "Benchmark [s]"),
    ("total_inference_elapsed_sec", "Inference [s]"),
    ("peak_cpu_percent", "Peak CPU [%]"), ("peak_rss_mb", "Peak RAM [GiB]"),
    ("peak_vram_mb", "Peak VRAM [GiB]"),
]

# zobrazovaný název modelu v souhrnu (runner starnet_asr_api volá REST API služby my_asr)
MODEL_DISPLAY = {"starnet-asr-api": "starnet-asr-api (my_asr)"}


def value(metrics: dict[str, Any], key: str) -> Any:
    if key == "dataset":
        dataset = metrics.get("dataset") or {}
        name = dataset.get("name") or dataset.get("dataset") or "?"
        return "local" if name == "local_starnet" else name
    if key == "runner":
        return (metrics.get("model") or {}).get("runner", "?")
    if key == "model":
        name = (metrics.get("model") or {}).get("name", "?")
        return MODEL_DISPLAY.get(name, name)
    return metrics.get(key)

def load_results(output_dir: Path) -> tuple[list[dict[str, Any]], list[str]]:
    warnings: list[str] = []
    grouped: dict[str, list[tuple[Path, dict[str, Any]]]] = {}
    for run_dir in sorted(p for p in output_dir.iterdir() if p.is_dir()):
        metrics_path = run_dir / "metrics.json"
        if not metrics_path.exists():
            warnings.append(f"{run_dir.name}: chybí metrics.json, přeskočeno")
            continue
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            warnings.append(f"{run_dir.name}: metrics.json nelze načíst ({exc})")
            continue
        run_name = str(metrics.get("run_name") or run_dir.name)
        grouped.setdefault(run_name, []).append((run_dir, metrics))
    selected: list[dict[str, Any]] = []
    for run_name, candidates in sorted(grouped.items()):
        if len(candidates) > 1:
            names = ", ".join(path.name for path, _ in candidates)
            warnings.append(f"{run_name}: nalezeno {len(candidates)} výsledků ({names}); použit nejnovější podle názvu adresáře")
        _, metrics = max(candidates, key=lambda item: item[0].name)
        selected.append(metrics)
    return selected, warnings

def format_cell(key: str, item: Any, decimal_separator: str = ".") -> str:
    if item is None:
        return "N/A"
    if key in {"peak_rss_mb", "peak_vram_mb"}:
        return f"{float(item) / 1024:.1f}".replace(".", decimal_separator)
    if key == "peak_cpu_percent":
        return f"{float(item):.1f}".replace(".", decimal_separator)
    if key in {"total_audio_duration_sec", "total_inference_elapsed_sec"}:
        return f"{float(item):.0f}"
    if key == "rtf":
        return f"{float(item):.3f}".replace(".", decimal_separator)
    if key in {"rtfx", "mean_rtfx"}:
        return f"{float(item):.1f}".replace(".", decimal_separator)
    if key == "mean_segment_coverage":
        return f"{float(item):.2f}".replace(".", decimal_separator)
    if isinstance(item, float):
        return f"{item:.3f}".replace(".", decimal_separator)
    return str(item)

def render(results: list[dict[str, Any]], tablefmt: str) -> str:
    headers = [header for _, header in COLUMNS]
    rows = [[format_cell(key, value(metrics, key)) for key, _ in COLUMNS] for metrics in results]
    return tabulate(rows, headers=headers, tablefmt=tablefmt, disable_numparse=True)

def render_tsv(results: list[dict[str, Any]]) -> str:
    headers = [header for _, header in COLUMNS]
    rows = [[format_cell(key, value(metrics, key), decimal_separator=",") for key, _ in COLUMNS] for metrics in results]
    stream = io.StringIO()
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(headers)
    for row in rows:
        row[14] = row[14].replace(".", ",")
        writer.writerow(
            item.replace(".", ",") if re.fullmatch(r"-?[0-9]+[.][0-9]+", item) else item
            for item in row
        )
    return stream.getvalue().rstrip("\n")

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "output")
    args = parser.parse_args()
    if not args.output_dir.is_dir():
        print(f"ERROR: adresář neexistuje: {args.output_dir}", file=sys.stderr)
        return 1
    results, warnings = load_results(args.output_dir)
    for warning in warnings:
        print(f"WARNING: {warning}", file=sys.stderr)
    results.sort(key=lambda metrics: (str(value(metrics, "dataset")), str(metrics.get("run_name", ""))))
    markdown = render(results, "github")
    tsv = render_tsv(results)
    print(markdown)
    summary_path = args.output_dir / "summary.md"
    summary_path.write_text("# Souhrn benchmarků\n\n" + markdown + "\n", encoding="utf-8")
    tsv_path = args.output_dir / "summary.tsv"
    tsv_path.write_text(tsv + "\n", encoding="utf-8")
    print(f"\nSouhrn uložen do: {summary_path}", file=sys.stderr)
    print(f"Tabulka pro import uložena do: {tsv_path}", file=sys.stderr)
    print(f"Zahrnuto benchmarků: {len(results)}", file=sys.stderr)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
