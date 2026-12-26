#!/usr/bin/env python3
# rel. 2026-06-20

"""
Statistiky Common Voice – jednotný skript:

- funguje pro HF dataset (load_dataset)
- funguje pro lokální Mozilla CV (TSV + clips)
- počítá počet záznamů a délku audia
- zvlášť train / validation (HF)
- zvlášť train.tsv / dev.tsv / test.tsv (lokální)

Autor: Milan
"""

from pathlib import Path
import argparse
import csv
from datasets import load_dataset, Audio
import soundfile as sf
from collections import Counter
from statistics import mean, median


# ============================================================
# SPOLEČNÉ
# ============================================================

def print_stats(name, count, seconds):
    print(f"\n=== {name} ===")
    print(f"Počet záznamů : {count}")
    print(f"Délka audia   : {seconds / 3600:.2f} hodin")


def print_counter(title, counter):
    total = sum(counter.values())

    print(f"\n{title}:")
    for key, value in sorted(counter.items(), key=lambda x: str(x[0])):
        pct = (value / total * 100) if total else 0
        print(f"  {str(key):<12} {value:>8} ({pct:6.2f} %)")


def print_duration_stats(lengths):
    if not lengths:
        return

    lengths_sorted = sorted(lengths)

    def percentile(p):
        idx = int((len(lengths_sorted) - 1) * p / 100)
        return lengths_sorted[idx]

    print("\nDélka nahrávek:")
    print(f"  min      : {min(lengths):.2f} s")
    print(f"  průměr   : {mean(lengths):.2f} s")
    print(f"  medián   : {median(lengths):.2f} s")
    print(f"  p95      : {percentile(95):.2f} s")
    print(f"  max      : {max(lengths):.2f} s")


# ============================================================
# HF DATASET
# ============================================================

def stats_hf(dataset_name: str, lang: str):
    print("Režim: Hugging Face dataset")
    print("Dataset:", dataset_name)
    print("Language:", lang)

    ds_dict = load_dataset(dataset_name, lang)
    print("Dostupné splity:", ", ".join(ds_dict.keys()))

    total_count = 0
    total_seconds = 0.0

    total_channel_counter = Counter()
    total_samplerate_counter = Counter()
    total_lengths = []
    total_speakers = set()

    for split in ["train", "validation", "test"]:
        if split not in ds_dict:
            continue

        ds = ds_dict[split]

        # důležité - zachovat původní sampling rate
        ds = ds.cast_column("audio", Audio(sampling_rate=None))

        count = 0
        seconds = 0.0

        channel_counter = Counter()
        samplerate_counter = Counter()
        lengths = []
        speakers = set()

        for row in ds:
            audio = row["audio"]

            array = audio["array"]
            sr = int(audio["sampling_rate"])

            duration = len(array) / sr

            count += 1
            seconds += duration

            lengths.append(duration)
            total_lengths.append(duration)

            samplerate_counter[sr] += 1
            total_samplerate_counter[sr] += 1

            if getattr(array, "ndim", 1) == 1:
                channel_counter["mono"] += 1
                total_channel_counter["mono"] += 1
            elif array.ndim == 2:
                if array.shape[1] == 1:
                    channel_counter["mono"] += 1
                    total_channel_counter["mono"] += 1
                elif array.shape[1] == 2:
                    channel_counter["stereo"] += 1
                    total_channel_counter["stereo"] += 1
                else:
                    key = f"{array.shape[1]} ch"
                    channel_counter[key] += 1
                    total_channel_counter[key] += 1

            client_id = row.get("client_id")
            if client_id:
                speakers.add(client_id)
                total_speakers.add(client_id)

        print_stats(split.upper(), count, seconds)

        if speakers:
            print(f"Počet řečníků : {len(speakers)}")

        print_counter("Kanály", channel_counter)
        print_counter("Sampling rate", samplerate_counter)
        print_duration_stats(lengths)

        total_count += count
        total_seconds += seconds

    print("\n========================================")
    print("SOUHRN DATASETU")
    print("========================================")

    print_stats("CELKEM", total_count, total_seconds)
    print(f"Počet řečníků : {len(total_speakers)}")

    print_counter("Kanály", total_channel_counter)
    print_counter("Sampling rate", total_samplerate_counter)
    print_duration_stats(total_lengths)


# ============================================================
# LOKÁLNÍ MOZILLA COMMON VOICE
# ============================================================

def stats_local(cv_path: Path):
    print("Režim: lokální Mozilla Common Voice")
    print("Cesta:", cv_path.resolve())

    clips_dir = cv_path / "clips"

    splits = {
        "TRAIN": "train.tsv",
        "DEV": "dev.tsv",
        "TEST": "test.tsv",
        # "VALIDATED": "validated.tsv",  # schválně vypnuto
    }

    total_count = 0
    total_seconds = 0.0
    total_channel_counter = Counter()
    total_samplerate_counter = Counter()
    total_lengths = []
    total_speakers = set()

    for name, tsv in splits.items():
        tsv_path = cv_path / tsv
        if not tsv_path.exists():
            continue

        count = 0
        seconds = 0.0
        channel_counter = Counter()
        samplerate_counter = Counter()
        lengths = []
        speakers = set()

        with tsv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                audio_path = clips_dir / row["path"]

                if not audio_path.exists():
                    continue

                info = sf.info(audio_path)
                duration = info.frames / info.samplerate

                seconds += duration
                count += 1

                lengths.append(duration)

                samplerate_counter[info.samplerate] += 1
                total_samplerate_counter[info.samplerate] += 1

                if info.channels == 1:
                    channel_counter["mono"] += 1
                    total_channel_counter["mono"] += 1
                elif info.channels == 2:
                    channel_counter["stereo"] += 1
                    total_channel_counter["stereo"] += 1
                else:
                    key = f"{info.channels} ch"
                    channel_counter[key] += 1
                    total_channel_counter[key] += 1

                client_id = row.get("client_id")
                if client_id:
                    speakers.add(client_id)
                    total_speakers.add(client_id)

                total_lengths.append(duration)


        print_stats(name, count, seconds)
        if speakers:
            print(f"Počet řečníků : {len(speakers)}")

        print_counter("Kanály", channel_counter)
        print_counter("Sampling rate", samplerate_counter)
        print_duration_stats(lengths)

        total_count += count
        total_seconds += seconds

    print("\n========================================")
    print("SOUHRN DATASETU")
    print("========================================")

    print_stats("CELKEM (TRAIN+DEV+TEST)", total_count, total_seconds)
    print(f"Počet řečníků : {len(total_speakers)}")
    print_counter("Kanály", total_channel_counter)
    print_counter("Sampling rate", total_samplerate_counter)
    print_duration_stats(total_lengths)


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Statistiky Common Voice (HF nebo lokální Mozilla dataset)"
    )
    parser.add_argument(
        "dataset",
        help="HF dataset name (např. fixie-ai/common_voice_17_0) "
             "nebo cesta k lokálnímu CV (např. ./cv-corpus-24.0/cs)"
    )
    parser.add_argument(
        "--lang",
        default="cs",
        help="Jazyk (pouze pro HF dataset, default: cs)"
    )

    args = parser.parse_args()

    dataset_arg = args.dataset
    lang = args.lang

    p = Path(dataset_arg)

    if p.exists() and p.is_dir():
        stats_local(p)
    else:
        stats_hf(dataset_arg, lang)


if __name__ == "__main__":
    main()
