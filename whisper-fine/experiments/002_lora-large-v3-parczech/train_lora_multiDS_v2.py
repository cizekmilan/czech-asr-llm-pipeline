#!/usr/bin/env python3
# rel. 2026-02-01

"""
LoRA fine-tuning Whisper (cs) – custom training loop.

- vychází z referenčního notebooku sanchit-gandhi
- zachovává ruční loop, epochy, tqdm
- jednotná konfigurace jazyka (LANG)
- správná kolace + forced_decoder_ids
- OpenAI normalizace pro WER

Autor: Milan
"""

from dotenv import load_dotenv
from pathlib import Path
import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Union

import torch
from torch.utils.data import DataLoader

from datasets import load_dataset, concatenate_datasets, Audio
from transformers import WhisperProcessor, WhisperForConditionalGeneration

from peft import LoraConfig, get_peft_model
from peft.tuners.lora import LoraLayer

from tqdm import tqdm

from whisper.normalizers.basic import BasicTextNormalizer
from jiwer import wer
from jiwer.transforms import Compose, ReduceToListOfListOfWords


# ------------------------------------------------------------
# Konfigurace
# ------------------------------------------------------------
load_dotenv()

MODELS_DIR = Path(os.getenv("MODELS_DIR", "./models"))

BASE_MODEL_NAME = "openai/whisper-large-v3"
OUTPUT_DIR = MODELS_DIR / "whisper-large-v3-lora-cs"
BEST_DIR = OUTPUT_DIR / "best"

LANG = "cs"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EPOCHS = 5
BATCH_SIZE = 16
LEARNING_RATE = 5e-5

EARLY_STOP_PATIENCE = 2
MIN_WER_IMPROVEMENT = 0.1  # v procentech


# ------------------------------------------------------------
# Dataset konfigurace (ZACHOVÁNO)
# ------------------------------------------------------------
DATASETS = {
    "common_voice_17": {
        "enabled": True,
        "hf_name": "fixie-ai/common_voice_17_0",
        "hf_config": "cs",
        "audio_col": "audio",
        "text_col": "sentence",
        "splits": {
            "train": {
                "hf_split": "train",
                "limit": 50,
            },
            "validation": {
                "hf_split": "validation",
                "limit": 50,
            },
        },
    },
#    "parczech4speech": {
#        "enabled": True,
#        "hf_name": "ufal/parczech4speech-unsegmented",
#        "audio_col": "flac",
#        "text_path": ["json", "true_text"],
#        "splits": {
#            "train": {
#                "hf_split": "train",
#                "limit": 40,
#            },
#            "validation": {
#                "hf_split": "validation",
#                "limit": 10,
#            },
#        },
#    },
}


# ------------------------------------------------------------
# OpenAI normalizace pro WER
# ------------------------------------------------------------
whisper_norm = BasicTextNormalizer()

JIWER_OPENAI = Compose([
    ReduceToListOfListOfWords()
])


def normalize_openai(text: str) -> str:
    return whisper_norm(text).strip()


# ------------------------------------------------------------
# Dataset helpery
# ------------------------------------------------------------
def extract_nested(example, path):
    value = example
    for key in path:
        value = value[key]
    return value


def standardize_example(example, cfg):
    example["audio"] = example[cfg["audio_col"]]

    if "text_col" in cfg:
        example["sentence"] = example[cfg["text_col"]]
    else:
        example["sentence"] = extract_nested(example, cfg["text_path"])

    return example


def load_split(cfg, split_name):
    if split_name not in cfg["splits"]:
        return None

    split_cfg = cfg["splits"][split_name]

    ds = load_dataset(
        cfg["hf_name"],
        cfg.get("hf_config"),
        split=split_cfg["hf_split"],
    )

    if split_cfg.get("limit"):
        ds = ds.select(range(min(split_cfg["limit"], len(ds))))

    keep_columns = [cfg["audio_col"]]

    if "text_col" in cfg:
        keep_columns.append(cfg["text_col"])
    else:
        keep_columns.append(cfg["text_path"][0])

    ds = ds.map(
        lambda ex: standardize_example(ex, cfg),
        remove_columns=[c for c in ds.column_names if c not in keep_columns],
    )

    ds = ds.cast_column("audio", Audio(sampling_rate=16000))
    return ds


# ------------------------------------------------------------
# Feature extraction
# ------------------------------------------------------------
def prepare_dataset(batch, processor):
    audio = batch["audio"]

    # 30 sekund * 16 kHz = 480000 samplů
    inputs = processor.feature_extractor(
        audio["array"],
        sampling_rate=audio["sampling_rate"],
        return_tensors="pt",
        padding="max_length",
        max_length=480_000,
    )

    if "debug" not in prepare_dataset.__dict__:
        prepare_dataset.debug = True
        print("Mel shape:", inputs.input_features.shape)

    labels = processor.tokenizer(batch["sentence"]).input_ids

    batch["input_features"] = inputs.input_features[0]  # (128, 3000) pro large-v3
    batch["labels"] = labels
    return batch


# ------------------------------------------------------------
# Data collator (REFERENCE)
# ------------------------------------------------------------
@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features):
        # input_features: list -> tensor
        input_features = torch.stack(
            [torch.tensor(f["input_features"]) for f in features]
        )

        # labels padding
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(
            label_features,
            return_tensors="pt"
        )

        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        if (labels[:, 0] == self.decoder_start_token_id).all():
            labels = labels[:, 1:]

        return {
            "input_features": input_features,
            "labels": labels,
        }


# ------------------------------------------------------------
# Dump training setup
# ------------------------------------------------------------
def dump_training_setup(model):
    print("\n========== TRAINING SETUP ==========")
    print(f"Model: {BASE_MODEL_NAME}")
    print(f"Language: {LANG}")
    print(f"Epochs: {EPOCHS}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")

    print("\n-- LoRA config --")
    for adapter_name, cfg in model.peft_config.items():
        print(f"Adapter: {adapter_name}")
        for k, v in cfg.__dict__.items():
            print(f"  {k}: {v}")

    print("\n-- Trainable parameters --")
    model.print_trainable_parameters()

    print("====================================\n")


# ------------------------------------------------------------
# Evaluace
# ------------------------------------------------------------
def evaluate_loss(model, loader):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for batch in loader:
            input_features = batch["input_features"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            loss = model(
                input_features=input_features,
                labels=labels,
            ).loss

            total_loss += loss.item()

    model.train()
    return total_loss / len(loader)


def evaluate_wer(model, processor, dataset):
    model.eval()

    refs, hyps = [], []

    with torch.no_grad():
        for sample in tqdm(dataset, desc="WER", leave=False, file=sys.stderr):
            audio = sample["audio"]

            inputs = processor(
                audio["array"],
                sampling_rate=audio["sampling_rate"],
                return_tensors="pt",
                padding="max_length",
                max_length=480_000,
            )

            pred_ids = model.generate(
                inputs.input_features.to(DEVICE),
                temperature=0.0,
            )

            hyp = processor.batch_decode(pred_ids, skip_special_tokens=True)[0]

            refs.append(normalize_openai(sample["sentence"]))
            hyps.append(normalize_openai(hyp))

    model.train()

    return wer(
        refs,
        hyps,
        reference_transform=JIWER_OPENAI,
        hypothesis_transform=JIWER_OPENAI,
    ) * 100.0


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------
def main():
    print("Device:", DEVICE)

    processor = WhisperProcessor.from_pretrained(
        BASE_MODEL_NAME,
        language=LANG,
        task="transcribe",
    )

    model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL_NAME)
    model.config.use_cache = False
    model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(
        language=LANG,
        task="transcribe",
    )
    model.to(DEVICE)

    # LoRA
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
    )

    model = get_peft_model(model, lora_config)

    dump_training_setup(model)

    # Dataset
    train_sets, val_sets = [], []

    for name, cfg in DATASETS.items():
        if not cfg.get("enabled", False):
            continue

        print(f"Dataset: {name}")

        if (ds := load_split(cfg, "train")) is not None:
            train_sets.append(ds)

        if (ds := load_split(cfg, "validation")) is not None:
            val_sets.append(ds)

    train_ds = concatenate_datasets(train_sets)
    val_ds = concatenate_datasets(val_sets)

    train_ds = train_ds.map(
        lambda b: prepare_dataset(b, processor),
        remove_columns=train_ds.column_names,
    )

    val_loss_ds = val_ds.map(
        lambda b: prepare_dataset(b, processor),
        remove_columns=val_ds.column_names,
    )

    # Loadery
    collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collator,
        num_workers=4,
    )

    val_loss_loader = DataLoader(
        val_loss_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collator,
        num_workers=4,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------
    best_wer = float("inf")
    patience = 0

    for epoch in range(1, EPOCHS + 1):
        print(f"\n=== Epoch {epoch}/{EPOCHS} ===")

        total_loss = 0.0

        for batch in tqdm(train_loader, desc="Training", file=sys.stderr):
            input_features = batch["input_features"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            loss = model(
                input_features=input_features,
                labels=labels,
            ).loss

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            total_loss += loss.item()

        train_loss = total_loss / len(train_loader)
        val_loss = evaluate_loss(model, val_loss_loader)
        val_wer = evaluate_wer(model, processor, val_ds)

        print(f"Train loss: {train_loss:.4f}")
        print(f"Val loss:   {val_loss:.4f}")
        print(f"Val WER:    {val_wer:.2f} %")

        if best_wer - val_wer >= MIN_WER_IMPROVEMENT:
            print("WER improved, saving best model.")
            BEST_DIR.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(BEST_DIR)
            processor.save_pretrained(BEST_DIR)
            best_wer = val_wer
            patience = 0
        else:
            patience += 1
            print(f"No improvement (patience {patience}/{EARLY_STOP_PATIENCE})")

        if patience >= EARLY_STOP_PATIENCE:
            print("Early stopping triggered.")
            break

    # Final save
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)

    print(f"\nFinal model saved to: {OUTPUT_DIR}")
    print(f"Best model saved to:  {BEST_DIR}")


if __name__ == "__main__":
    main()
