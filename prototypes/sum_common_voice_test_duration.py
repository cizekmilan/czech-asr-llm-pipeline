#!/usr/bin/env python3
"""Spočítá počet ukázek a celkovou délku audio dat v test splitu Common Voice."""

# Saved/updated: 2026-06-01 01:35:00 +02:00

from datasets import Audio, load_dataset


DATASET = "fixie-ai/common_voice_17_0"
DATA_DIR = "cs"
SPLIT = "test"
AUDIO_COLUMN = "audio"


def main() -> None:
    dataset = load_dataset(
        DATASET,
        data_dir=DATA_DIR,
        split=SPLIT,
        streaming=True,
    )
    dataset = dataset.cast_column(AUDIO_COLUMN, Audio(sampling_rate=None))

    total_seconds = 0.0
    count = 0
    sampling_rates = set()

    for row in dataset:
        audio = row[AUDIO_COLUMN]
        array = audio["array"]
        sampling_rate = int(audio["sampling_rate"])
        total_seconds += len(array) / sampling_rate
        sampling_rates.add(sampling_rate)
        count += 1

    hours = int(total_seconds // 3600)
    minutes = int((total_seconds % 3600) // 60)
    seconds = total_seconds % 60

    print(f"dataset: {DATASET}")
    print(f"data_dir: {DATA_DIR}")
    print(f"split: {SPLIT}")
    print(f"count: {count}")
    print(f"sampling_rates: {sorted(sampling_rates)}")
    print(f"total_seconds: {total_seconds:.2f}")
    print(f"total_minutes: {total_seconds / 60:.2f}")
    print(f"total_hours: {total_seconds / 3600:.2f}")
    print(f"hh:mm:ss: {hours:02d}:{minutes:02d}:{seconds:05.2f}")


if __name__ == "__main__":
    main()
