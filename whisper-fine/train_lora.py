#!/usr/bin/env python3
# rel. 2026-02-17

"""
poznámky:
 - TENTO SKRIPT TRÉNUJE JEN ENKODÉR, DEKODÉR JE ZMRAŽENÝ


LoRA fine-tuning Whisper (cs) – sanity experiment.

- model: whisper-medium
- dataset: Common Voice (cs)
- cíl: ověřit, že LoRA skutečně zlepšuje WER
- zatím: 1 epocha, bez optimalizací

Autor: Milan
full-ft: https://colab.research.google.com/github/sanchit-gandhi/notebooks/blob/main/fine_tune_whisper.ipynb
"""

from dotenv import load_dotenv
from pathlib import Path
import os
#import re
#import time
import sys

import torch
from torch.utils.data import DataLoader

from datasets import load_dataset, concatenate_datasets, Audio
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from whisper.normalizers.basic import BasicTextNormalizer  # před výpočtem metrik

from peft import LoraConfig, get_peft_model
from peft.tuners.lora import LoraLayer  # pro dump
from tqdm import tqdm
from jiwer import wer
from jiwer.transforms import Compose, ReduceToListOfListOfWords


# ------------------------------------------------------------
# Konfigurace prostředí
# ------------------------------------------------------------
load_dotenv()
MODELS_DIR = Path(os.getenv("MODELS_DIR"))

#BASE_MODEL_NAME = "openai/whisper-medium"
#OUTPUT_DIR = MODELS_DIR / "whisper-medium-lora"
BASE_MODEL_NAME = "openai/whisper-large-v3"
OUTPUT_DIR = MODELS_DIR / "whisper-large-v3-lora"
BEST_DIR = OUTPUT_DIR / "best"

DATASETS = {
#    "common_voice_17": {
#        "enabled": True,
#        "hf_name": "fixie-ai/common_voice_17_0",
#        "hf_config": "cs",
#        "audio_col": "audio",
#        "text_col": "sentence",
#        "splits": {
#            "train": {
#                "hf_split": "train",
#                "limit": 50,  # pokud nechci, tak vyhodit nebo None
#            },
#            "validation": {
#                "hf_split": "validation",
#                "limit": 50,
#            },
#        },
#    },
    "parczech4speech": {
        "enabled": True,
        "hf_name": "ufal/parczech4speech-unsegmented",
        "audio_col": "flac",
        "text_path": ["json", "true_text"],
        "splits": {
            "train": {
                "hf_split": "train",
                "limit": 20000,
            },
            # validation klidně vůbec nemusí být
            "validation": {
                "hf_split": "validation",
                "limit": 4000,
            },
        },
    },
}

LANG = "cs"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------
# Tréninkové parametry (zatím schválně jednoduché)
# ------------------------------------------------------------
EPOCHS = 10                 # horní limit, ne nutný cíl (protože early stopping)
BATCH_SIZE = 16             # na RTX6000 24 je OK pro medium model, pokud je moc, pak spadne na CUDA out-of-memory
#LEARNING_RATE = 1e-4
LEARNING_RATE = 1e-5

EARLY_STOP_PATIENCE = 2     # kolikrát po sobě se smí WER nezlepšit, než trénink ukončím
MIN_WER_IMPROVEMENT = 0.05  # minimální zlepšení WER (v procentech), které ještě považuji za skutečné


# ------------------------------------------------------------
# OpenAI-style normalizace pro WER
# ------------------------------------------------------------
whisper_norm = BasicTextNormalizer()

JIWER_OPENAI = Compose([
    ReduceToListOfListOfWords()
])

def normalize_openai(text: str) -> str:
    return whisper_norm(text).strip()


# ------------------------------------------------------------
# Pomocný výpis parametrů fine tunningu a hyperparametrů LoRa
# ------------------------------------------------------------
def dump_training_setup(model):
    print("\n========== TRAINING SETUP ==========")

    print("-- Training hyperparameters --")
    print(f"Epochs (max): {EPOCHS}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Early stop patience: {EARLY_STOP_PATIENCE}")
    print(f"Min WER improvement: {MIN_WER_IMPROVEMENT}")

    # ---- LoRA config z PEFT ----
    print("\n-- LoRA config (from model.peft_config) --")
    for adapter_name, cfg in model.peft_config.items():
        print(f"Adapter: {adapter_name}")
        for k, v in cfg.__dict__.items():
            print(f"  {k}: {v}")

    # ---- LoRA vrstvy ----
    #print("\n-- LoRA-injected modules --")
    #for name, module in model.named_modules():
    #    if isinstance(module, LoraLayer):
    #        print(f"  {name}")

    # ---- trainable params ----
    print()
    model.print_trainable_parameters()

    print("====================================\n")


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
# Collator (padding batchů)
# ------------------------------------------------------------
def data_collator(features):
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
# Ohodnocení metrikou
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
        num_workers=4,
    )

    with torch.no_grad():
        for batch in tqdm(loader, desc="Validation loss", leave=False, file=sys.stderr):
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

    refs_raw = []
    hyps_raw = []
    refs_norm = []
    hyps_norm = []

    with torch.no_grad():
        for sample in tqdm(dataset, desc="Evaluating WER", leave=False, file=sys.stderr):
            audio = sample["audio"]

            inputs = processor(
                audio["array"],
                sampling_rate=audio["sampling_rate"],
                return_tensors="pt"
            )

            pred_ids = model.generate(
                inputs.input_features.to(DEVICE),
                #attention_mask=inputs.attention_mask.to(DEVICE),
                language=LANG,
                task="transcribe",
                temperature=0.0,
            )

            hyp = processor.batch_decode(
                pred_ids, skip_special_tokens=True
            )[0]

            ref_raw = sample["sentence"].strip()
            hyp_raw = hyp.strip()

            ref_norm = normalize_openai(ref_raw)
            hyp_norm = normalize_openai(hyp_raw)

            refs_raw.append(ref_raw)
            hyps_raw.append(hyp_raw)
            refs_norm.append(ref_norm)
            hyps_norm.append(hyp_norm)

    model.train()

    wer_norm = wer(
        refs_norm,
        hyps_norm,
        reference_transform=JIWER_OPENAI,
        hypothesis_transform=JIWER_OPENAI
    )

    return wer_norm * 100.0


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    print("Device:", DEVICE)
    print("Base model:", BASE_MODEL_NAME)

    # --------------------------------------------------------
    # 1) Načtení processoru a modelu
    # --------------------------------------------------------
    processor = WhisperProcessor.from_pretrained(BASE_MODEL_NAME)

    model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL_NAME)

    # řeší: Passing a tuple of `past_key_values` is deprecated
    model.config.use_cache = False
    # důležité: zamrazíme base model
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.generation_config.suppress_tokens = []

    # pokus, zmrazím dekodér a budu trénovat jen enkodér
    for name, param in model.named_parameters():
        if name.startswith("decoder"):
            param.requires_grad = False

    model.to(DEVICE)

    # --------------------------------------------------------
    # 2) Přidání LoRA adaptérů
    # --------------------------------------------------------
    lora_config = LoraConfig(
        r=16, #8,
        lora_alpha=32, #16,
        target_modules=["q_proj", "v_proj"],  # jen attention
        #target_modules = ["q_proj", "k_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none"
    )

    model = get_peft_model(model, lora_config)
    dump_training_setup(model)  # výpis konfigurace tréninku (pro replikovatelnost)

    # --------------------------------------------------------
    # 3) Dataset
    # --------------------------------------------------------
    print("Loading training dataset...")

    train_sets = []
    val_sets = []

    for name, cfg in DATASETS.items():
        if not cfg.get("enabled", False):
            continue

        print(f"Dataset: {name}")

        ds_train = load_split(cfg, "train")
        if ds_train is None:
            print("  train: NONE")
        else:
            #print(f"  train: {len(ds_train)} samples")
            train_sets.append(ds_train)

        ds_val = load_split(cfg, "validation")
        if ds_val is None:
            print("  validation: NONE")
        else:
            #print(f"  validation: {len(ds_val)} samples")
            val_sets.append(ds_val)

    if not train_sets:
        raise RuntimeError("No training datasets enabled!")

    train_ds = concatenate_datasets(train_sets)
    print(f"Train samples: {len(train_ds)} ({dataset_total_audio_info(train_ds)[1]})")
    train_ds = train_ds.map(
        lambda b: prepare_dataset(b, processor),
        remove_columns=train_ds.column_names,
    )

    if val_sets:
        val_ds = concatenate_datasets(val_sets)
        print(f"Validation samples: {len(val_ds)} ({dataset_total_audio_info(val_ds)[1]})")
        if val_ds is not None:
            val_loss_ds = val_ds.map(
                lambda b: prepare_dataset(b, processor),
                remove_columns=val_ds.column_names,
            )
        else:
            val_loss_ds = None
    else:
        val_ds = None

    # jen výpis velikostí
    print(f"Train samples: {len(train_ds)}")
    print(f"Validation samples: {len(val_ds)}")

    # --------------------------------------------------------
    # 4) DataLoader
    # --------------------------------------------------------
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=data_collator,
        num_workers=8,
        pin_memory=True,
    )

    # --------------------------------------------------------
    # 5) Optimizer
    # --------------------------------------------------------
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # --------------------------------------------------------
    # 6) Tréninková smyčka
    # --------------------------------------------------------
    best_wer = float("inf")
    patience = 0

    for epoch in range(1, EPOCHS + 1):
        print(f"\n=== Epoch {epoch}/{EPOCHS} ===")

        total_loss = 0.0
        model.train()

        for step, batch in enumerate(tqdm(train_loader, desc="Training", file=sys.stderr)):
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

            if step % 50 == 0:
                print(f"Step {step}, loss: {loss.item():.4f}")

        avg_loss = total_loss / len(train_loader)
        print(f"Training loss (avg.): {avg_loss:.4f}")

        # ---- EVAL ----
        if val_loss_ds is not None:
            val_loss = evaluate_vloss(model, val_loss_ds)
            print(f"Validation loss: {val_loss:.4f}")

        val_wer = evaluate_wer(model, processor, val_ds)
        print(f"Validation WER: {val_wer:.2f} %")

        # ---- SAVE BEST / EARLY STOPPING ----
        if best_wer - val_wer >= MIN_WER_IMPROVEMENT:
            print("WER improved, saving checkpoint.")
            best_wer = val_wer
            patience = 0
            BEST_DIR.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(BEST_DIR)
            processor.save_pretrained(BEST_DIR)
        else:
            patience += 1
            print(f"No improvement (patience {patience}/{EARLY_STOP_PATIENCE})")

        if patience >= EARLY_STOP_PATIENCE:
            print("Early stopping triggered.")
            break


    # --------------------------------------------------------
    # 7) Uložení LoRA modelu
    # --------------------------------------------------------
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)

    print(f"\nLoRA FINAL model (last epoch) saved to: {OUTPUT_DIR}")
    print(f"LoRA BEST model (lowest WER) saved to: {BEST_DIR}")


if __name__ == "__main__":
    main()
