#!/usr/bin/env python3
# rel. 2026-01-27

"""
Optuna hyperparameter search for Whisper + LoRA (cs)

- krátké tréninky
- malý subset dat
- cíl: najít dobré LoRA + LR hyperparametry
"""

from dotenv import load_dotenv
from pathlib import Path
import os
import sys

import optuna
import torch
from torch.utils.data import DataLoader

from datasets import load_dataset, concatenate_datasets, Audio
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from whisper.normalizers.basic import BasicTextNormalizer
from jiwer import wer
from jiwer.transforms import Compose, ReduceToListOfListOfWords

from peft import LoraConfig, get_peft_model
from tqdm import tqdm


# ------------------------------------------------------------
# Environment & config (sdílené s train.py)
# ------------------------------------------------------------
load_dotenv()
MODELS_DIR = Path(os.getenv("MODELS_DIR"))

BASE_MODEL_NAME = "openai/whisper-large-v3"
LANG = "cs"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MAX_EPOCHS = 2          # krátké!
BATCH_SIZE = 16


# ------------------------------------------------------------
# Dataset config – PŘEVZATO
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
                "limit": 50,  # pokud nechci, tak vyhodit nebo None
            },
            "validation": {
                "hf_split": "validation",
                "limit": 50,  #None,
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
#            # validation klidně vůbec nemusí být
#            "validation": {
#                "hf_split": "validation",
#                "limit": 10,
#            },
#        },
#    },
}


# ------------------------------------------------------------
# Normalizace & WER – PŘEVZATO
# ------------------------------------------------------------
whisper_norm = BasicTextNormalizer()
JIWER_OPENAI = Compose([ReduceToListOfListOfWords()])

def normalize_openai(text: str) -> str:
    return whisper_norm(text).strip()


# ------------------------------------------------------------
# Příprava datasetu pro Whisper
# ------------------------------------------------------------
def extract_nested(example, path):
    value = example
    for key in path:
        value = value[key]
    return value


def standardize_example(example, cfg):
    # audio
    example["audio"] = example[cfg["audio_col"]]

    # text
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

    keep_columns = []

    if "audio_col" in cfg:
        keep_columns.append(cfg["audio_col"])

    if "text_col" in cfg:
        keep_columns.append(cfg["text_col"])
    else:
        keep_columns.append(cfg["text_path"][0])  # např. "json"

    ds = ds.map(
        lambda ex: standardize_example(ex, cfg),
        remove_columns=[c for c in ds.column_names if c not in keep_columns],
    )

    ds = ds.cast_column("audio", Audio(sampling_rate=16000))

    return ds


def prepare_dataset(batch, processor):
    """
    Převod jednoho sample:
    - audio -> log-mel
    - text -> tokeny (labels)

    Whisper nepoužívá as_target_processor().
    """
    audio = batch["audio"]

    # audio -> log-mel spectrogram
    inputs = processor(
        audio["array"],
        sampling_rate=audio["sampling_rate"],
        return_tensors="pt",
        #padding=True
    )

    # text -> tokeny (labels)
    labels = processor.tokenizer(
        batch["sentence"],
        return_tensors=None
    ).input_ids

    batch["input_features"] = inputs.input_features[0]
    batch["labels"] = labels
    return batch


# ------------------------------------------------------------
# Collator (padding batchů)
# ------------------------------------------------------------
def make_data_collator(processor):
    def data_collator(features):
        # 1. Audio inputy (log-mel)
        input_features = [
            {"input_features": f["input_features"]}
            for f in features
        ]
        batch = processor.feature_extractor.pad(
            input_features,
            return_tensors="pt"
        )

        # 2. Textové labely
        label_features = [
            {"input_ids": f["labels"]}
            for f in features
        ]
        labels_batch = processor.tokenizer.pad(
            label_features,
            return_tensors="pt"
        )

        # 3. Maskování paddingu pro loss
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1),
            -100
        )

        # 4. Odstranění BOS (volitelné)
        if (labels[:, 0] == processor.tokenizer.bos_token_id).all():
            labels = labels[:, 1:]
            labels_batch.attention_mask = labels_batch.attention_mask[:, 1:]

        # 5. Přidání labelů a decoder masky
        batch["labels"] = labels
        batch["decoder_attention_mask"] = labels_batch.attention_mask

        return batch

    return data_collator


def data_collatorOLD(features):
    """
    Spojí jednotlivé vzorky do batch:
    - vytvoří torch.Tensor z log-mel features
    - provede padding labelů
    """
    input_features = [f["input_features"] for f in features]
    labels = [f["labels"] for f in features]

    # log-mel -> tensor
    input_features = torch.tensor(input_features, dtype=torch.float32)

    # padding labelů (Whisper používá -100 jako ignore_index)
    max_len = max(len(l) for l in labels)
    padded_labels = []

    for l in labels:
        padded = l + [-100] * (max_len - len(l))
        padded_labels.append(padded)

    labels = torch.tensor(padded_labels, dtype=torch.long)

    return {
        "input_features": input_features,
        "labels": labels,
    }


# ------------------------------------------------------------
# Evaluation – PŘEVZATO
# ------------------------------------------------------------
def evaluate_wer(model, processor, dataset):
    model.eval()
    refs, hyps = [], []

    with torch.no_grad():
        for sample in dataset:
            audio = sample["audio"]
            inputs = processor(
                audio["array"],
                sampling_rate=audio["sampling_rate"],
                return_tensors="pt"
            )

            pred_ids = model.generate(
                inputs.input_features.to(DEVICE),
                language=LANG,
                task="transcribe",
                temperature=0.0,
            )

            hyp = processor.batch_decode(
                pred_ids, skip_special_tokens=True
            )[0]

            refs.append(normalize_openai(sample["sentence"]))
            hyps.append(normalize_openai(hyp))

    model.train()
    return wer(refs, hyps, reference_transform=JIWER_OPENAI,
               hypothesis_transform=JIWER_OPENAI) * 100.0


# ------------------------------------------------------------
# Optuna objective
# ------------------------------------------------------------
def objective(trial):
    lr = trial.suggest_float("lr", 1e-5, 5e-4, log=True)  # spojitý interval min..nax
    r = trial.suggest_categorical("lora_r", [8, 16, 32, 64])  # jen diskrétní množina
    alpha = trial.suggest_categorical("lora_alpha", [16, 32, 64])
    dropout = trial.suggest_float("lora_dropout", 0.0, 0.1)

    processor = WhisperProcessor.from_pretrained(BASE_MODEL_NAME)
    model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL_NAME)

    model.config.use_cache = False

    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None

    model.to(DEVICE)

    lora_cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=["q_proj", "k_proj", "v_proj"],
        bias="none",
    )

    model = get_peft_model(model, lora_cfg)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    # krátký trénink
    for epoch in range(MAX_EPOCHS):

        if epoch == 1:
            print(
                "Batch mel shape:",
                batch["input_features"].shape,
                batch["input_features"].dtype,
            )

        for batch in train_loader:
            outputs = model(
                input_features=batch["input_features"].to(DEVICE),
                labels=batch["labels"].to(DEVICE),
            )
            outputs.loss.backward()
            optimizer.step()
            optimizer.zero_grad()

    val_wer = evaluate_wer(model, processor, val_ds)
    return val_wer


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
print("Preparing dataset...")

processor = WhisperProcessor.from_pretrained(BASE_MODEL_NAME)

train_sets, val_sets = [], []

for cfg in DATASETS.values():
    if not cfg.get("enabled"):
        continue
    train_sets.append(load_split(cfg, "train"))
    val_sets.append(load_split(cfg, "validation"))

train_ds = concatenate_datasets(train_sets)
print("Train samples before map:", len(train_ds))

train_ds = train_ds.map(
    lambda b: prepare_dataset(b, processor),
    remove_columns=train_ds.column_names,
)

print("Train samples after map:", len(train_ds))

val_ds = concatenate_datasets(val_sets)

data_collator = make_data_collator(processor)

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=data_collator,
)

print("Starting Optuna...")

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=20)

print("\nBest params:")
print(study.best_params)
print("Best WER:", study.best_value)
