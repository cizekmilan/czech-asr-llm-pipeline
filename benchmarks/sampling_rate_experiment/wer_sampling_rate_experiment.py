#!/usr/bin/env python3
# Saved/updated: 2026-06-01 01:16:05 +02:00
"""
Compare ASR accuracy on the same utterances after bandwidth degradation.

The experiment keeps the ASR model input format constant:

    original audio -> 16 kHz -> ASR baseline
    original audio -> 16 kHz -> selected degradation -> 16 kHz -> ASR

This isolates bandwidth loss from accidental errors such as feeding 8 kHz audio
to a model as if it were already 16 kHz.

Examples:

    python wer_sampling_rate_experiment.py ^
        --source hf ^
        --dataset fixie-ai/common_voice_17_0 ^
        --data-dir cs ^
        --split test ^
        --streaming ^
        --variants all ^
        --model openai/whisper-large-v3 ^
        --device 0

    python wer_sampling_rate_experiment.py ^
        --source commonvoice-tsv ^
        --commonvoice-root D:\\data\\cv-corpus-20.0-2024-12-06\\cs ^
        --tsv test.tsv ^
        --variants 8k_to_16k telephone_nb ^
        --max-samples 25 ^
        --model openai/whisper-small
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Iterator
from whisper.normalizers.basic import BasicTextNormalizer  # před výpočtem metrik

if TYPE_CHECKING:
    import numpy as np


TARGET_SR = 16_000
DEGRADED_SR = 8_000
VARIANT_NAMES = ("8k_to_16k", "lowpass_4k", "telephone_nb")
CONDITION_INFO = {
    "16k": (
        "Baseline 16k",
        "16 kHz",
        "original audio resampled to 16 kHz",
    ),
    "8k_to_16k": (
        "8k -> 16k",
        "16 kHz",
        "16 kHz -> 8 kHz -> 16 kHz",
    ),
    "lowpass_4k": (
        "Low-pass 4 kHz",
        "16 kHz",
        "16 kHz, frequencies above about 4 kHz removed",
    ),
    "telephone_nb": (
        "Telephone narrowband",
        "16 kHz",
        "16 kHz, band-pass about 300-3400 Hz",
    ),
}

# ASR batching changes only how many prepared audio arrays are sent to the
# model at once. Set to 1 for the most conservative/reproducible run; increase
# to 2, 4, or 8 on a large GPU if VRAM allows it.
ASR_BATCH_SIZE = 8

# Transformers pipeline warning suppression/cleanup. These settings do not
# change the requested task/language; they avoid warnings caused by duplicate
# Whisper generation defaults.
DISABLE_FORCED_DECODER_IDS = True


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


@dataclass
class Sample:
    sample_id: str
    audio: "np.ndarray"
    sampling_rate: int
    reference: str


#def normalize_text(text: str) -> str:
#    """Simple Unicode-friendly normalization for WER/CER comparison."""
#    text = unicodedata.normalize("NFKC", text).lower()
#    text = "".join(char if char.isalnum() or char.isspace() else " " for char in text)
#    text = re.sub(r"\s+", " ", text).strip()
#    return text

whisper_norm = BasicTextNormalizer()

def normalize_text(text: str) -> str:
    # používám raději BasicTextNormalizer z Whisperu
    # Whisper / OpenAI language-agnostic normalization
    return whisper_norm(text).strip()


def require_package(import_name: str, install_name: str | None = None) -> None:
    try:
        __import__(import_name)
    except ImportError:
        package = install_name or import_name
        raise SystemExit(
            f"Missing package '{package}'. Install it, for example with: pip install {package}"
        )


def require_numpy():
    require_package("numpy")
    import numpy as np

    return np


def to_mono_float32(audio: "np.ndarray") -> "np.ndarray":
    np = require_numpy()
    audio = np.asarray(audio)
    is_integer = np.issubdtype(audio.dtype, np.integer)
    max_value = np.iinfo(audio.dtype).max if is_integer else None

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if is_integer:
        audio = audio.astype(np.float32) / max_value
    else:
        audio = audio.astype(np.float32, copy=False)

    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1.0:
        audio = audio / peak
    return audio


def resample_audio(audio: "np.ndarray", source_sr: int, target_sr: int) -> "np.ndarray":
    np = require_numpy()
    if source_sr == target_sr:
        return audio.astype(np.float32, copy=False)

    require_package("scipy")
    from scipy import signal

    gcd = np.gcd(source_sr, target_sr)
    up = target_sr // gcd
    down = source_sr // gcd
    return signal.resample_poly(audio, up, down).astype(np.float32, copy=False)


def degrade_16k_to_8k_to_16k(audio_16k: "np.ndarray") -> "np.ndarray":
    audio_8k = resample_audio(audio_16k, TARGET_SR, DEGRADED_SR)
    return resample_audio(audio_8k, DEGRADED_SR, TARGET_SR)


def apply_filter(audio_16k: "np.ndarray", cutoff: float | tuple[float, float], btype: str) -> "np.ndarray":
    np = require_numpy()
    require_package("scipy")
    from scipy import signal

    sos = signal.butter(8, cutoff, btype=btype, fs=TARGET_SR, output="sos")
    if audio_16k.size < 64:
        filtered = signal.sosfilt(sos, audio_16k)
    else:
        filtered = signal.sosfiltfilt(sos, audio_16k)
    return np.asarray(filtered, dtype=np.float32)


def degrade_audio(audio_16k: "np.ndarray", variant: str) -> "np.ndarray":
    if variant == "8k_to_16k":
        return degrade_16k_to_8k_to_16k(audio_16k)
    if variant == "lowpass_4k":
        # 3900 Hz leaves a small transition band below the 4 kHz limit.
        return apply_filter(audio_16k, 3900.0, "lowpass")
    if variant == "telephone_nb":
        # Approximate classic narrowband telephony, not HD Voice.
        return apply_filter(audio_16k, (300.0, 3400.0), "bandpass")
    raise ValueError(f"Unknown degradation variant: {variant}")


def load_hf_samples(args: argparse.Namespace) -> Iterator[Sample]:
    require_package("datasets")
    from datasets import Audio, load_dataset

    load_kwargs = {}
    if args.data_dir:
        load_kwargs["data_dir"] = args.data_dir

    dataset = load_dataset(
        args.dataset,
        args.config if args.config else None,
        split=args.split,
        streaming=args.streaming,
        **load_kwargs,
    )
    if args.max_samples is not None:
        dataset = dataset.take(args.max_samples) if args.streaming else dataset.select(range(args.max_samples))

    dataset = dataset.cast_column(args.audio_column, Audio(sampling_rate=None))

    for index, row in enumerate(dataset):
        audio_obj = row[args.audio_column]
        reference = str(row[args.text_column])
        sample_id = str(row.get("path") or row.get("client_id") or index)
        yield Sample(
            sample_id=sample_id,
            audio=to_mono_float32(audio_obj["array"]),
            sampling_rate=int(audio_obj["sampling_rate"]),
            reference=reference,
        )


def load_commonvoice_tsv_samples(args: argparse.Namespace) -> Iterator[Sample]:
    require_package("soundfile")
    import soundfile as sf

    root = Path(args.commonvoice_root)
    tsv_path = root / args.tsv
    clips_dir = root / "clips"

    with tsv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for index, row in enumerate(reader):
            if args.max_samples is not None and index >= args.max_samples:
                break

            rel_path = row.get("path")
            reference = row.get(args.text_column) or row.get("sentence")
            if not rel_path or not reference:
                continue

            audio_path = clips_dir / rel_path
            audio, sr = sf.read(audio_path, always_2d=False)
            yield Sample(
                sample_id=rel_path,
                audio=to_mono_float32(audio),
                sampling_rate=int(sr),
                reference=str(reference),
            )


class TransformersWhisper:
    def __init__(self, model_name: str, language: str | None, device: str):
        log(f"Loading ASR model: {model_name}")
        require_package("torch")
        require_package("transformers")

        import torch
        from transformers import pipeline

        if device == "auto":
            device_id = 0 if torch.cuda.is_available() else -1
        elif device == "cpu":
            device_id = -1
        else:
            device_id = int(device)

        self.pipe = pipeline(
            task="automatic-speech-recognition",
            model=model_name,
            device=device_id,
        )
        if DISABLE_FORCED_DECODER_IDS and hasattr(self.pipe.model, "generation_config"):
            self.pipe.model.generation_config.forced_decoder_ids = None
        self.generate_kwargs = {}
        if language:
            self.generate_kwargs["language"] = language
            self.generate_kwargs["task"] = "transcribe"
        log("ASR model loaded")

    def transcribe(self, audio_16k: "np.ndarray") -> str:
        result = self.pipe(
            {"array": audio_16k, "sampling_rate": TARGET_SR},
            generate_kwargs=self.generate_kwargs,
        )
        return str(result["text"])

    def transcribe_many(self, audios_16k: list["np.ndarray"]) -> list[str]:
        if not audios_16k:
            return []
        inputs = [
            {"array": audio_16k, "sampling_rate": TARGET_SR}
            for audio_16k in audios_16k
        ]
        results = self.pipe(
            inputs,
            batch_size=ASR_BATCH_SIZE,
            generate_kwargs=self.generate_kwargs,
        )
        return [str(result["text"]) for result in results]


def iter_samples(args: argparse.Namespace) -> Iterable[Sample]:
    if args.source == "hf":
        return load_hf_samples(args)
    if args.source == "commonvoice-tsv":
        return load_commonvoice_tsv_samples(args)
    raise ValueError(f"Unknown source: {args.source}")


def corpus_wer_cer(references: list[str], predictions: list[str]) -> tuple[float, float]:
    """Vrátí WER a CER spočítané nad celým korpusem (corpus-level).

    Chyby i délky referencí se sčítají přes všechny vzorky, takže každý vzorek
    přispívá úměrně počtu slov (u CER znaků) své reference. Nejde o průměr
    metrik jednotlivých vzorků; ty zůstávají v sampling_rate_wer_results.jsonl.
    """
    from jiwer import cer, process_words

    return float(process_words(references, predictions).wer), float(cer(references, predictions))


def build_summary(
    args: argparse.Namespace,
    count: int,
    source_sampling_rates: set[int],
    texts: dict[str, list[str]],
) -> dict:
    summary = {
        "model": args.model,
        "source": args.source,
        "dataset": args.dataset if args.source == "hf" else None,
        "config": args.config if args.source == "hf" else None,
        "data_dir": args.data_dir if args.source == "hf" else None,
        "split": args.split,
        "count": count,
        "source_sampling_rates": sorted(source_sampling_rates),
        "variants": args.variants,
    }
    summary["wer_16k"], summary["cer_16k"] = corpus_wer_cer(texts["reference"], texts["16k"])
    for variant in args.variants:
        summary[f"wer_{variant}"], summary[f"cer_{variant}"] = corpus_wer_cer(
            texts["reference"], texts[variant]
        )
        summary[f"wer_delta_{variant}"] = summary[f"wer_{variant}"] - summary["wer_16k"]
        summary[f"cer_delta_{variant}"] = summary[f"cer_{variant}"] - summary["cer_16k"]
    return summary


def format_progress_summary(summary: dict, variants: list[str]) -> str:
    parts = [f"WER 16k={summary['wer_16k']:.4f}"]
    for variant in variants:
        parts.append(
            f"{variant}={summary[f'wer_{variant}']:.4f} "
            f"(delta {summary[f'wer_delta_{variant}']:+.4f})"
        )
    return " | ".join(parts)


def format_percent(value: float, signed: bool = False) -> str:
    sign = "+" if signed and value > 0 else ""
    return f"{sign}{value * 100:.2f} %"


def build_readable_rows(summary: dict) -> list[list[str]]:
    rows = []
    label, asr_sr, processing = CONDITION_INFO["16k"]
    rows.append(
        [
            label,
            asr_sr,
            processing,
            format_percent(summary["wer_16k"]),
            format_percent(summary["cer_16k"]),
            format_percent(0.0, signed=True),
            format_percent(0.0, signed=True),
        ]
    )
    for variant in summary["variants"]:
        label, asr_sr, processing = CONDITION_INFO[variant]
        rows.append(
            [
                label,
                asr_sr,
                processing,
                format_percent(summary[f"wer_{variant}"]),
                format_percent(summary[f"cer_{variant}"]),
                format_percent(summary[f"wer_delta_{variant}"], signed=True),
                format_percent(summary[f"cer_delta_{variant}"], signed=True),
            ]
        )
    return rows


def render_text_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [
        max(len(str(item)) for item in [header, *[row[index] for row in rows]])
        for index, header in enumerate(headers)
    ]
    header_line = " | ".join(header.ljust(widths[index]) for index, header in enumerate(headers))
    divider = "-+-".join("-" * width for width in widths)
    body = [
        " | ".join(str(cell).ljust(widths[index]) for index, cell in enumerate(row))
        for row in rows
    ]
    return "\n".join([header_line, divider, *body])


def render_markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def should_report_progress(
    idx: int,
    total: int | None,
    last_report_time: float,
    args: argparse.Namespace,
) -> bool:
    if idx == 1:
        return True
    if total is not None and idx == total:
        return True
    if args.progress_every and idx % args.progress_every == 0:
        return True
    return (time.time() - last_report_time) >= args.progress_seconds


def evaluate(args: argparse.Namespace) -> dict:
    require_package("jiwer")
    from jiwer import cer, wer

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "sampling_rate_wer_results.jsonl"
    summary_path = output_dir / "sampling_rate_wer_summary.json"
    progress_summary_path = output_dir / "sampling_rate_wer_summary_partial.json"

    recognizer = TransformersWhisper(args.model, args.language, args.device)
    # Normalizované reference a predikce pro corpus-level WER/CER v souhrnu.
    texts: dict[str, list[str]] = defaultdict(list)
    source_sampling_rates: set[int] = set()
    total = args.total_samples or args.max_samples
    last_report_time = 0.0

    log("Loading samples")
    with results_path.open("w", encoding="utf-8") as results_handle:
        for idx, sample in enumerate(iter_samples(args), start=1):
            source_sampling_rates.add(sample.sampling_rate)
            reference_norm = normalize_text(sample.reference)
            audio_16k = resample_audio(sample.audio, sample.sampling_rate, TARGET_SR)

            condition_names = ["16k", *args.variants]
            condition_audios = [
                audio_16k,
                *[degrade_audio(audio_16k, variant) for variant in args.variants],
            ]
            predictions = recognizer.transcribe_many(condition_audios)

            pred_16k = predictions[0]
            pred_16k_norm = normalize_text(pred_16k)

            result = {
                "sample_id": sample.sample_id,
                "source_sampling_rate": sample.sampling_rate,
                "reference": sample.reference,
                "prediction_16k": pred_16k,
                "wer_16k": wer(reference_norm, pred_16k_norm),
                "cer_16k": cer(reference_norm, pred_16k_norm),
            }
            texts["reference"].append(reference_norm)
            texts["16k"].append(pred_16k_norm)

            for variant, prediction in zip(condition_names[1:], predictions[1:]):
                prediction_norm = normalize_text(prediction)

                result[f"prediction_{variant}"] = prediction
                result[f"wer_{variant}"] = wer(reference_norm, prediction_norm)
                result[f"cer_{variant}"] = cer(reference_norm, prediction_norm)
                texts[variant].append(prediction_norm)

            results_handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            results_handle.flush()

            if should_report_progress(idx, total, last_report_time, args):
                last_report_time = time.time()
                summary = build_summary(args, idx, source_sampling_rates, texts)
                progress_summary_path.write_text(
                    json.dumps(summary, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                if total:
                    progress = f"{idx}/{total} ({idx / total * 100:.1f}%)"
                else:
                    progress = str(idx)
                log(
                    f"Progress {progress} | "
                    f"{format_progress_summary(summary, args.variants)}"
                )

    count = len(texts["reference"])
    if count == 0:
        raise SystemExit("No samples were loaded.")

    summary = build_summary(args, count, source_sampling_rates, texts)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    headers = [
        "Varianta",
        "SR pro ASR",
        "Úprava signálu",
        "WER",
        "CER",
        "Změna WER",
        "Změna CER",
    ]
    readable_rows = build_readable_rows(summary)

    table_path = output_dir / "sampling_rate_wer_summary.tsv"
    with table_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(headers)
        writer.writerows(readable_rows)

    markdown_path = output_dir / "sampling_rate_wer_summary.md"
    markdown_path.write_text(
        render_markdown_table(headers, readable_rows) + "\n",
        encoding="utf-8",
    )

    print("========================================")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("========================================")
    print(render_text_table(headers, readable_rows))
    print(f"Saved: {results_path}")
    print(f"Saved: {summary_path}")
    print(f"Saved: {table_path}")
    print(f"Saved: {markdown_path}")
    return summary


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="WER/CER experiment for 16 kHz audio vs. bandwidth-degraded audio.",
    )
    parser.add_argument("--source", choices=["hf", "commonvoice-tsv"], required=True)
    parser.add_argument("--model", default="openai/whisper-small")
    parser.add_argument("--language", default="czech")
    parser.add_argument("--device", default="auto", help="'auto', 'cpu', or CUDA device index such as '0'")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--total-samples", type=int, default=None)
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--progress-seconds", type=int, default=60)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["8k_to_16k"],
        help=f"Degradation variants: {', '.join(VARIANT_NAMES)}, or all.",
    )

    parser.add_argument("--dataset", default="fixie-ai/common_voice_17_0")
    parser.add_argument("--config", default=None)
    parser.add_argument("--data-dir", default="cs")
    parser.add_argument("--split", default="test")
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--audio-column", default="audio")
    parser.add_argument("--text-column", default="sentence")

    parser.add_argument("--commonvoice-root", default=None)
    parser.add_argument("--tsv", default="test.tsv")

    args = parser.parse_args(argv)
    if args.source == "commonvoice-tsv" and not args.commonvoice_root:
        parser.error("--commonvoice-root is required for --source commonvoice-tsv")
    if "all" in args.variants:
        args.variants = list(VARIANT_NAMES)
    invalid_variants = sorted(set(args.variants) - set(VARIANT_NAMES))
    if invalid_variants:
        parser.error(f"Unknown --variants value(s): {', '.join(invalid_variants)}")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    evaluate(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
