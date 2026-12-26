#!/usr/bin/env python3
# rel. 2026-02-17 full-ft small

"""
Full fine-tuning Whisper small (cs)

- model: whisper-small
- dataset: parczech4speech
- enc + dec trénovány společně
- early stopping podle WER
"""

from dotenv import load_dotenv
from pathlib import Path
import os
import sys

import torch
from torch.utils.data import DataLoader

from datasets import load_dataset, concatenate_datasets, Audio
from transformers import WhisperProcessor, WhisperConfig, WhisperForConditionalGeneration
from whisper.normalizers.basic import BasicTextNormalizer

from tqdm import tqdm
from jiwer import wer
from jiwer.transforms import Compose, ReduceToListOfListOfWords


# ------------------------------------------------------------
# Environment
# ------------------------------------------------------------
load_dotenv()
MODELS_DIR = Path(os.getenv("MODELS_DIR"))

BASE_MODEL_NAME = "openai/whisper-small"
OUTPUT_DIR = MODELS_DIR / "whisper-small-full-fs"
BEST_DIR = OUTPUT_DIR / "best"

LANG = "cs"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------
# Training parameters
# ------------------------------------------------------------
EPOCHS = 3
BATCH_SIZE = 48
#LEARNING_RATE = 5e-6  # nižší než u LoRA
LEARNING_RATE = 1e-4  # vyšší pro tréning from scratch
#EARLY_STOP_PATIENCE = 2
EARLY_STOP_PATIENCE = 15
MIN_WER_IMPROVEMENT = 0.05


# ------------------------------------------------------------
# OpenAI normalization
# ------------------------------------------------------------
whisper_norm = BasicTextNormalizer()
JIWER_OPENAI = Compose([ReduceToListOfListOfWords()])

def normalize_openai(text: str) -> str:
    return whisper_norm(text).strip()


# ------------------------------------------------------------
# Dataset config (ponecháno)
# ------------------------------------------------------------
DATASETS = {
    "common_voice_17": {
        "enabled": True,
        "hf_name": "fixie-ai/common_voice_17_0",
        "hf_config": "cs",
        "audio_col": "audio",
        "text_path": ["sentence"],
        "splits": {
            "train": {
                "hf_split": "train",
                "limit": None,
            },
            "validation": {
                "hf_split": "validation",
                "limit": None,
            },
        },
    },
    "parczech4speech": {
        "enabled": True,
        "hf_name": "ufal/parczech4speech-unsegmented",
        "audio_col": "flac",
        "text_path": ["json", "true_text"],
        "splits": {
            "train": {
                "hf_split": "train",
                "limit": None,
            },
            # validation klidně vůbec nemusí být
            "validation": {
                "hf_split": "validation",
                "limit": None,
            },
        },
    },
}


# ------------------------------------------------------------
# Dataset helpers
# ------------------------------------------------------------
def extract_nested(example, path):
    value = example
    for key in path:
        value = value[key]
    return value


def standardize_example(example, cfg):
    example["audio"] = example[cfg["audio_col"]]
    example["sentence"] = extract_nested(example, cfg["text_path"])
    return example


def load_split(cfg, split_name):
    split_cfg = cfg["splits"][split_name]

    ds = load_dataset(
        cfg["hf_name"],
        cfg.get("hf_config"),
        split=split_cfg["hf_split"],
    )

    if split_cfg.get("limit"):
        ds = ds.select(range(min(split_cfg["limit"], len(ds))))

    keep_columns = [cfg["audio_col"], cfg["text_path"][0]]

    ds = ds.map(
        lambda ex: standardize_example(ex, cfg),
        remove_columns=[c for c in ds.column_names if c not in keep_columns],
    )

    ds = ds.cast_column("audio", Audio(sampling_rate=16000))
    return ds

def load_splitOLD(cfg, split_name):
    split_cfg = cfg["splits"][split_name]

    ds = load_dataset(
        cfg["hf_name"],
        cfg["hf_config"],   # <- jazyk
        split=split_cfg["hf_split"],
    )

    if split_cfg.get("limit"):
        ds = ds.select(range(min(split_cfg["limit"], len(ds))))

    keep_columns = [cfg["audio_col"], cfg["text_path"][0]]

    ds = ds.map(
        lambda ex: standardize_example(ex, cfg),
        remove_columns=[c for c in ds.column_names if c not in keep_columns],
    )

    ds = ds.cast_column("audio", Audio(sampling_rate=16000))
    return ds


def prepare_dataset(batch, processor):
    audio = batch["audio"]

    inputs = processor(
        audio["array"],
        sampling_rate=audio["sampling_rate"],
        return_tensors="pt",
    )

    labels = processor.tokenizer(
        batch["sentence"],
        return_tensors=None
    ).input_ids

    batch["input_features"] = inputs.input_features[0]
    batch["labels"] = labels
    return batch


def data_collator(features):
    input_features = [f["input_features"] for f in features]
    labels = [f["labels"] for f in features]

    input_features = torch.tensor(input_features, dtype=torch.float32)

    max_len = max(len(l) for l in labels)
    padded_labels = [
        l + [-100] * (max_len - len(l))
        for l in labels
    ]

    labels = torch.tensor(padded_labels, dtype=torch.long)

    return {
        "input_features": input_features,
        "labels": labels,
    }


def dataset_total_audio_info(ds):
    """
    Spočítá celkovou délku audia v datasetu.
    Returns: total_seconds (float), human_readable (str) ve formátu HhMMmSSs
    """
    def seconds_to_hms(seconds: float) -> str:
        seconds = int(seconds)
        h = seconds // 3600
        m = (seconds % 3600) // 60
        s = seconds % 60
        return f"{h}h{m:02d}m{s:02d}s"

    total = 0.0
    for sample in ds:
        audio = sample["audio"]
        total += len(audio["array"]) / audio["sampling_rate"]

    return total, seconds_to_hms(total)


# ------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------
def evaluate_vloss(model, dataset):
    model.eval()
    total_loss = 0.0
    n_batches = 0

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=data_collator,
    )

    with torch.no_grad():
        for batch in loader:
            input_features = batch["input_features"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            outputs = model(
                input_features=input_features,
                labels=labels,
            )

            total_loss += outputs.loss.item()
            n_batches += 1

    model.train()
    return total_loss / n_batches


def evaluate_wer(model, processor, dataset):
    model.eval()

    refs_norm = []
    hyps_norm = []

    with torch.no_grad():
        for sample in dataset:
            audio = sample["audio"]

            inputs = processor(
                audio["array"],
                sampling_rate=audio["sampling_rate"],
                return_tensors="pt"
            )

            forced_decoder_ids = processor.get_decoder_prompt_ids(
                language=LANG,
                task="transcribe"
            )

            pred_ids = model.generate(
                inputs.input_features.to(DEVICE),
                forced_decoder_ids=forced_decoder_ids,
                #language=LANG,
                #task="transcribe",
                temperature=0.0,
                do_sample=False,  # přidáno pro greedy decoding
            )

            hyp = processor.batch_decode(
                pred_ids, skip_special_tokens=True
            )[0]

            refs_norm.append(normalize_openai(sample["sentence"]))
            hyps_norm.append(normalize_openai(hyp))

    model.train()

    return wer(
        refs_norm,
        hyps_norm,
        reference_transform=JIWER_OPENAI,
        hypothesis_transform=JIWER_OPENAI
    ) * 100.0


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():

    print("Device:", DEVICE)
    print("Model:", BASE_MODEL_NAME)

    # training from scratch (váhy budou náhodné)
    config = WhisperConfig.from_pretrained(BASE_MODEL_NAME)  # jen architektura + hyperparametry
    model = WhisperForConditionalGeneration(config)          # random init vah
    model.generation_config.max_length = 448
    # full fine-tunning
    #processor = WhisperProcessor.from_pretrained(BASE_MODEL_NAME)
    #model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL_NAME)

    # processor klidně pretrained pro obě varianty (to nevadí)
    processor = WhisperProcessor.from_pretrained(BASE_MODEL_NAME)

    model.config.use_cache = False
    model.to(DEVICE)

    # ---------------- Dataset ----------------
    train_sets = []
    val_sets = []

    for name, cfg in DATASETS.items():
        if not cfg["enabled"]:
            continue

        print("Dataset:", name)
        train_sets.append(load_split(cfg, "train"))
        val_sets.append(load_split(cfg, "validation"))

    train_ds = concatenate_datasets(train_sets)
    print(f"Train samples: {len(train_ds)} ({dataset_total_audio_info(train_ds)[1]})")
    val_ds = concatenate_datasets(val_sets)
    print(f"Validation samples: {len(val_ds)} ({dataset_total_audio_info(val_ds)[1]})")

    train_ds = train_ds.map(
        lambda b: prepare_dataset(b, processor),
        remove_columns=train_ds.column_names,
    )

    val_loss_ds = val_ds.map(
        lambda b: prepare_dataset(b, processor),
        remove_columns=val_ds.column_names,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=data_collator,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_wer = float("inf")
    patience = 0

    # ---------------- Training loop ----------------
    for epoch in range(1, EPOCHS + 1):

        print(f"\n=== Epoch {epoch}/{EPOCHS} ===")
        model.train()
        total_loss = 0.0

        for batch in tqdm(train_loader, desc="Training"):
            input_features = batch["input_features"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            outputs = model(
                input_features=input_features,
                labels=labels,
            )

            loss = outputs.loss
            loss.backward()

            optimizer.step()
            optimizer.zero_grad()

            total_loss += loss.item()

        print("Train loss:", total_loss / len(train_loader))

        val_loss = evaluate_vloss(model, val_loss_ds)
        print("Val loss:", val_loss)

        val_wer = evaluate_wer(model, processor, val_ds)
        print("Val WER:", val_wer)

        if best_wer - val_wer >= MIN_WER_IMPROVEMENT:
            best_wer = val_wer
            patience = 0
            BEST_DIR.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(BEST_DIR)
            processor.save_pretrained(BEST_DIR)
            print("Saved BEST model.")
        else:
            patience += 1
            print(f"No improvement ({patience}/{EARLY_STOP_PATIENCE})")

        if patience >= EARLY_STOP_PATIENCE:
            print("Early stopping.")
            break

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)

    print("Training finished.")


if __name__ == "__main__":
    main()
