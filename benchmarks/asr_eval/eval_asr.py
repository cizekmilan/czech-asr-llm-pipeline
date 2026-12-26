#!/usr/bin/env python3
# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2026-06-05
"""Hlavní spouštěč benchmarku: načte konfiguraci a data, provede přepis a uloží metriky."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from data_sources.loaders import load_samples
from metrics.text_metrics import compute_semdist, compute_text_metrics
from monitoring.resource_monitor import ResourceMonitor
from runners import build_runner
from segmenters.audio_segments import TARGET_SR, build_segments


PROJECT_DIR = Path(__file__).resolve().parent


def load_config(path: Path) -> dict:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("Konfigurace YAML potřebuje balíček pyyaml.") from exc
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def slug(value: str) -> str:
    allowed = []
    for char in value.lower():
        if char.isalnum():
            allowed.append(char)
        elif char in "-_/ ":
            allowed.append("_")
    return "_".join("".join(allowed).split("_")).strip("_")


def make_run_dir(config: dict, config_path: Path) -> Path:
    run_cfg = config.get("run", {})
    output_root = PROJECT_DIR / run_cfg.get("output_root", "output")
    dataset_name = config["dataset"]["type"]
    model_name = config["model"].get("name", config["model"].get("runner", "model"))
    run_name = run_cfg.get("name") or f"{dataset_name}_{model_name}"
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = output_root / f"{timestamp}_{slug(run_name)}"
    run_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(config_path, run_dir / "config.yaml")
    return run_dir


def json_default(value):
    if hasattr(value, "__dict__"):
        return value.__dict__
    return str(value)


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=json_default) + "\n", encoding="utf-8")


def join_segment_predictions(predictions: list[str]) -> str:
    return " ".join(part.strip() for part in predictions if part.strip()).strip()


def format_elapsed_duration(seconds: float | None) -> str:
    if seconds is None:
        return "n/a"
    total_seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def format_progress(processed: int, total: int | None, started_at: float) -> str:
    elapsed = time.perf_counter() - started_at
    average = elapsed / processed if processed else None
    sample_label = f"sample {processed}/{total}" if total else f"sample {processed}/?"
    parts = [
        sample_label,
        f"elapsed {format_elapsed_duration(elapsed)}",
        f"avg {average:.1f}s" if average is not None else "avg n/a",
    ]
    if total is not None and processed < total and average is not None:
        parts.append(f"ETA {format_elapsed_duration(average * (total - processed))}")
    return " | ".join(parts)


def configured_total_samples(dataset_config: dict) -> int | None:
    # Při omezeném smoke testu nechceme ETA vztahovat k celému datasetu.
    if dataset_config.get("max_samples") is not None:
        return None

    value = dataset_config.get("total_samples")
    if value is not None:
        try:
            total = int(value)
        except (TypeError, ValueError):
            total = None
        if total and total > 0:
            return total

    # Aktuální Common Voice 17 CS test split má 9067 vzorků.
    if (
        dataset_config.get("type") == "common_voice"
        and dataset_config.get("dataset") == "fixie-ai/common_voice_17_0"
        and dataset_config.get("data_dir") == "cs"
        and dataset_config.get("split", "test") == "test"
    ):
        return 9067

    return None


def print_progress_if_needed(processed: int, total: int | None, started_at: float) -> None:
    if processed % 10 != 0 and not (total is not None and processed >= total):
        return
    print(f"[progress] {format_progress(processed, total, started_at)}", flush=True)


def detect_gpu_name(model_config: dict, runner) -> str:
    """Vrátí název GPU použité ASR modelem; SemDist se zde nezohledňuje."""
    runner_name = str(model_config.get("runner", ""))
    if runner_name.startswith("cloud_") or runner_name == "starnet_asr_api":
        return "N/A"

    def cuda_index(value) -> int | None:
        if isinstance(value, bool):
            return None
        if isinstance(value, int) or (isinstance(value, str) and value.isdigit()):
            return int(value)
        if isinstance(value, str):
            value = value.lower()
            if value == "cpu":
                return None
            if value.startswith("cuda:"):
                suffix = value.removeprefix("cuda:")
                return int(suffix) if suffix.isdigit() else 0
            if value == "cuda" or value == "auto":
                return 0
        if isinstance(value, dict):
            for item in value.values():
                index = cuda_index(item)
                if index is not None:
                    return index
        return None

    device_values = [
        getattr(getattr(runner, "model", None), "device", None),
        getattr(runner, "device_map", None),
        getattr(runner, "device", None),
        model_config.get("device"),
    ]
    if runner_name == "whisper_cpp" and not any(value is not None for value in device_values):
        # whisper.cpp je CUDA runner s externí binárkou bez Pythonového device atributu.
        device_values.append("cuda")

    gpu_index = None
    for value in device_values:
        gpu_index = cuda_index(value)
        if gpu_index is not None:
            break
    if gpu_index is None:
        return "N/A"

    try:
        import torch

        if not torch.cuda.is_available() or gpu_index >= torch.cuda.device_count():
            return "N/A"
        return str(torch.cuda.get_device_name(gpu_index))
    except (ImportError, RuntimeError, ValueError):
        return "N/A"


def evaluate(config: dict, config_path: Path) -> Path:
    benchmark_start = time.perf_counter()
    run_dir = make_run_dir(config, config_path)
    model_config = dict(config["model"])
    dataset_config = config.get("dataset", {})
    total_samples = configured_total_samples(dataset_config)
    processed_samples = 0
    dataset_type = dataset_config.get("type", "local")
    configured_dataset_name = dataset_config.get("name")
    model_config["_cache_dataset"] = configured_dataset_name or (
        "local" if dataset_type == "local_dir" else slug(str(dataset_config.get("dataset", dataset_type)))
    )
    runner = build_runner(model_config)
    gpu_name = detect_gpu_name(model_config, runner)
    metrics_cfg = config.get("metrics", {})
    normalize = bool(metrics_cfg.get("normalize_text", True))
    advanced_metrics = bool(metrics_cfg.get("advanced_metrics", False))
    semdist_cfg = metrics_cfg.get("semdist", {})
    monitoring_cfg = config.get("monitoring", {})

    predictions_path = run_dir / "predictions.jsonl"
    segments_path = run_dir / "segments.jsonl"
    failed_path = run_dir / "failed.jsonl"
    resources_path = run_dir / "resources.json"

    rows = []
    resource_rows = []
    failures = []

    with (
        predictions_path.open("w", encoding="utf-8") as predictions_file,
        segments_path.open("w", encoding="utf-8") as segments_file,
        failed_path.open("w", encoding="utf-8") as failed_file,
    ):
        for sample in load_samples(config["dataset"], PROJECT_DIR):
            processed_samples += 1
            try:
                if sample.load_error:
                    raise RuntimeError(sample.load_error)

                segments = build_segments(sample.audio_path, sample.sampling_rate, config.get("segmentation", {}), audio=sample.audio)
                segment_predictions = []
                segment_rows = []

                with ResourceMonitor(
                    enabled=bool(monitoring_cfg.get("enabled", True)),
                    interval_seconds=float(monitoring_cfg.get("interval_seconds", 0.5)),
                ) as monitor:
                    for segment in segments:
                        segment_start = time.perf_counter()
                        prediction = runner.transcribe(
                            segment.audio,
                            TARGET_SR,
                            sample_id=sample.id,
                            segment_index=segment.index,
                            segment_count=len(segments),
                            segment_start_sec=segment.start_sec,
                            segment_end_sec=segment.end_sec,
                            original_audio_path=sample.audio_path,
                            reference=sample.reference,
                        )
                        measured_elapsed = time.perf_counter() - segment_start
                        runner_info = dict(getattr(runner, "last_result_info", {}) or {})
                        runner_inference_elapsed = runner_info.get("inference_elapsed_sec")
                        if runner_info.get("runner_kind") == "cloud":
                            if runner_inference_elapsed is None:
                                raise RuntimeError("Cloud runner did not provide inference_elapsed_sec metadata.")
                            inference_elapsed = float(runner_inference_elapsed)
                        else:
                            inference_elapsed = measured_elapsed
                        segment_predictions.append(prediction)
                        segment_row = {
                            "sample_id": sample.id,
                            "segment_index": segment.index,
                            "start_sec": segment.start_sec,
                            "end_sec": segment.end_sec,
                            "duration_sec": segment.duration_sec,
                            "inference_elapsed_sec": inference_elapsed,
                            "rtf": inference_elapsed / segment.duration_sec if inference_elapsed is not None and segment.duration_sec else None,
                            "rtfx": segment.duration_sec / inference_elapsed if inference_elapsed is not None and inference_elapsed > 0 else None,
                            "prediction": prediction,
                        }
                        segment_rows.append(segment_row)
                        segments_file.write(json.dumps(segment_row, ensure_ascii=False) + "\n")
                        segments_file.flush()
                resource_summary = monitor.summary

                # Celkový čas vzorku je součet samotných transcribe() volání.
                # Preprocessing a segmentace proběhly před měřením prvního
                # segmentu a do RTF/RTFx se proto nezahrnují.
                inference_elapsed_total = sum(row["inference_elapsed_sec"] for row in segment_rows)
                audio_duration = len(sample.audio) / sample.sampling_rate if sample.sampling_rate else 0.0
                segment_audio_duration = sum(segment.duration_sec for segment in segments)
                prediction_joined = join_segment_predictions(segment_predictions)
                text_metrics = compute_text_metrics(
                    sample.reference,
                    prediction_joined,
                    normalize=normalize,
                    advanced_metrics=advanced_metrics,
                    semdist_config=None,
                )
                row = {
                    "id": sample.id,
                    "audio_path": sample.audio_path,
                    "audio_duration_sec": audio_duration,
                    "segment_audio_duration_sec": segment_audio_duration,
                    "segment_coverage": segment_audio_duration / audio_duration if audio_duration else None,
                    "inference_elapsed_sec": inference_elapsed_total,
                    "rtf": inference_elapsed_total / audio_duration if inference_elapsed_total is not None and audio_duration else None,
                    "rtfx": audio_duration / inference_elapsed_total if inference_elapsed_total is not None and inference_elapsed_total > 0 else None,
                    "segment_count": len(segment_rows),
                    "reference": sample.reference,
                    "prediction": prediction_joined,
                    **text_metrics,
                    "resources": {
                        "peak_rss_mb": resource_summary.peak_rss_mb,
                        "peak_cpu_percent": resource_summary.peak_cpu_percent,
                        "peak_vram_mb": resource_summary.peak_vram_mb,
                    },
                }
                rows.append(row)
                resource_rows.append({"id": sample.id, **row["resources"]})
                if row["rtfx"] and row["segment_coverage"] is not None:
                    metric_parts = [
                        f"WER={row['wer']:.4f}",
                        f"CER={row['cer']:.4f}",
                    ]
                    if row.get("mer") is not None:
                        metric_parts.append(f"MER={row['mer']:.4f}")
                    if row.get("semdist") is not None:
                        metric_parts.append(f"SemDist={row['semdist']:.4f}")
                    metric_parts.extend([
                        f"RTFx={row['rtfx']:.2f}",
                        f"coverage={row['segment_coverage']:.2f}",
                    ])
                    print(f"{sample.id}: " + ", ".join(metric_parts), flush=True)
                else:
                    print(f"{sample.id}: hotovo", flush=True)
                print_progress_if_needed(
                    processed_samples,
                    total_samples,
                    benchmark_start,
                )
            except Exception as exc:
                failure = {"id": sample.id, "error": str(exc)}
                failures.append(failure)
                failed_file.write(json.dumps(failure, ensure_ascii=False) + "\n")
                failed_file.flush()
                print(f"FAILED {sample.id}: {exc}", flush=True)
                print_progress_if_needed(
                    processed_samples,
                    total_samples,
                    benchmark_start,
                )

        # SemDist se načte až po dokončení celé inference, aby jeho GPU paměť
        # nebyla součástí monitoringu ASR modelu.
        if semdist_cfg and semdist_cfg.get("enabled", False):
            print("[metrics] Dopočítávám SemDist po dokončení inference.", flush=True)
            for row in rows:
                row.update(
                    compute_semdist(
                        row["reference_norm"],
                        row["prediction_norm"],
                        semdist_cfg,
                    )
                )

        for row in rows:
            predictions_file.write(json.dumps(row, ensure_ascii=False) + "\n")
        predictions_file.flush()

    benchmark_elapsed_sec = time.perf_counter() - benchmark_start
    summary = build_summary(
        config,
        rows,
        failures,
        gpu_name=gpu_name,
        benchmark_elapsed_sec=benchmark_elapsed_sec,
    )
    write_json(run_dir / "metrics.json", summary)
    write_json(resources_path, resource_rows)
    markdown_summary = render_markdown_summary(summary)
    (run_dir / "metrics.md").write_text(markdown_summary, encoding="utf-8")
    print()
    print(markdown_summary)
    print(f"Výstup uložen: {run_dir}")
    return run_dir


def mean(values: list[float]) -> float | None:
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def corpus_text_metrics(rows: list[dict]) -> dict:
    """Spočítá WER, MER, WIL, WIP a CER nad celým korpusem (corpus-level).

    Chyby i délky referencí se sčítají přes všechny úspěšné vzorky, takže každý
    vzorek přispívá úměrně počtu slov (u CER znaků) své reference. Nejde tedy
    o průměr metrik jednotlivých vzorků (macro-average); ty zůstávají
    v predictions.jsonl.
    """
    metrics = {"wer": None, "mer": None, "wil": None, "wip": None, "cer": None}
    if not rows:
        return metrics
    try:
        from jiwer import cer, process_words
    except ImportError as exc:
        raise RuntimeError("Pro textové metriky chybí balíček jiwer.") from exc

    empty_references = [row["id"] for row in rows if not row["reference_norm"].strip()]
    if empty_references:
        raise ValueError(
            "Corpus metriky nelze spočítat, vzorky mají prázdnou referenci: "
            + ", ".join(map(str, empty_references[:5]))
        )
    references = [row["reference_norm"] for row in rows]
    predictions = [row["prediction_norm"] for row in rows]
    words = process_words(references, predictions)
    metrics["wer"] = float(words.wer)
    # MER/WIL/WIP se ukládají jen při zapnutých advanced_metrics, stejně jako u vzorků.
    if any(row.get("mer") is not None for row in rows):
        metrics.update({"mer": float(words.mer), "wil": float(words.wil), "wip": float(words.wip)})
    metrics["cer"] = float(cer(references, predictions))
    return metrics


def build_summary(
    config: dict,
    rows: list[dict],
    failures: list[dict],
    gpu_name: str = "N/A",
    benchmark_elapsed_sec: float | None = None,
) -> dict:
    total_audio = sum(row["audio_duration_sec"] for row in rows)
    inference_elapsed_values = [row["inference_elapsed_sec"] for row in rows]
    total_inference_elapsed = sum(inference_elapsed_values) if all(value is not None for value in inference_elapsed_values) else None
    text_metrics = corpus_text_metrics(rows)
    return {
        "run_name": config.get("run", {}).get("name"),
        "dataset": config.get("dataset", {}),
        "model": config.get("model", {}),
        "gpu_name": gpu_name,
        "sample_count": len(rows),
        "failed_count": len(failures),
        "total_audio_duration_sec": total_audio,
        "total_inference_elapsed_sec": total_inference_elapsed,
        "mean_segment_coverage": mean([row["segment_coverage"] for row in rows]),
        "rtf": total_inference_elapsed / total_audio if total_inference_elapsed is not None and total_audio else None,
        "rtfx": total_audio / total_inference_elapsed if total_inference_elapsed is not None and total_inference_elapsed > 0 else None,
        "wer": text_metrics["wer"],
        "mer": text_metrics["mer"],
        "wil": text_metrics["wil"],
        "wip": text_metrics["wip"],
        "cer": text_metrics["cer"],
        "mean_semdist": mean([row.get("semdist") for row in rows]),
        "mean_semantic_similarity": mean([row.get("semantic_similarity") for row in rows]),
        "mean_rtfx": mean([row["rtfx"] for row in rows]),
        "peak_rss_mb": max([row["resources"]["peak_rss_mb"] for row in rows if row["resources"]["peak_rss_mb"] is not None], default=None),
        "peak_cpu_percent": max([row["resources"]["peak_cpu_percent"] for row in rows if row["resources"]["peak_cpu_percent"] is not None], default=None),
        "peak_vram_mb": max(
            [row["resources"]["peak_vram_mb"] for row in rows if row["resources"]["peak_vram_mb"] is not None],
            default=None,
        ),
        "total_benchmark_elapsed_sec": (
            int(round(benchmark_elapsed_sec))
            if benchmark_elapsed_sec is not None
            else None
        ),
    }


def fmt(value, digits: int = 4) -> str:
    if value is None:
        return "N/A"
    return f"{value:.{digits}f}"


def format_duration(seconds: int | None) -> str:
    if seconds is None:
        return "N/A"
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{seconds:02d}s"
    if minutes:
        return f"{minutes}m{seconds:02d}s"
    return f"{seconds}s"


def render_markdown_summary(summary: dict) -> str:
    lines = [
        "# ASR Eval Summary",
        "",
        f"- Run: `{summary.get('run_name')}`",
        f"- Model: `{summary.get('model', {}).get('name')}`",
        f"- GPU name: `{summary.get('gpu_name', 'N/A')}`",
        f"- Samples: {summary['sample_count']}",
        f"- Failed: {summary['failed_count']}",
        f"- WER: {fmt(summary['wer'])}",
        f"- MER: {fmt(summary['mer'])}",
        f"- WIL: {fmt(summary['wil'])}",
        f"- WIP: {fmt(summary['wip'])}",
        f"- CER: {fmt(summary['cer'])}",
        f"- Mean SemDist: {fmt(summary['mean_semdist'])}",
        f"- Mean semantic similarity: {fmt(summary['mean_semantic_similarity'])}",
        f"- Total RTF: {fmt(summary['rtf'])}",
        f"- Total RTFx: {fmt(summary['rtfx'])}",
        f"- Mean RTFx: {fmt(summary['mean_rtfx'])}",
        f"- Mean segment coverage: {fmt(summary['mean_segment_coverage'])}",
        f"- Peak RSS MiB: {fmt(summary['peak_rss_mb'], 1)}",
        f"- Peak CPU %: {fmt(summary['peak_cpu_percent'], 1)}",
        f"- Peak VRAM MiB: {fmt(summary['peak_vram_mb'], 1)}",
        f"- Total inference seconds: {summary['total_inference_elapsed_sec']:.3f}",
        f"- Total benchmark seconds: {summary['total_benchmark_elapsed_sec']} ({format_duration(summary['total_benchmark_elapsed_sec'])})",
        "",
    ]
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Jednotný ASR benchmark.")
    parser.add_argument("--config", required=True, help="Cesta ke YAML konfiguraci.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_DIR / config_path
    config = load_config(config_path)
    evaluate(config, config_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())












