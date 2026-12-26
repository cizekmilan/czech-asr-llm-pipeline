#!/usr/bin/env python3
# rel. 2026-01-22

"""
Evaluace Whisper modelů na Common Voice (cs).
https://huggingface.co/learn/audio-course/chapter5/evaluation

- porovnání base vs fine-tuned modelů
- raw + normalizovaný WER / CER
- žádný trénink, pouze inference

Autor: Milan
"""

from dotenv import load_dotenv
from pathlib import Path
import os

from datasets import load_dataset, Audio
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from whisper.normalizers.basic import BasicTextNormalizer  # před výpočtem metrik
from jiwer import wer, cer
from tqdm import tqdm
import torch
import re
import json  # pro debug do souboru


load_dotenv()
MODELS_DIR = os.getenv("MODELS_DIR")

# ------------------------------------------------------------
# Konfigurace
# ------------------------------------------------------------
DATASET_NAME = "fixie-ai/common_voice_17_0"
#LANG = "cs"
LANG = "en"

MODELS = [
#    "openai/whisper-medium",          # baseline
#    "whisper-medium-lora-merged",     # finetuned (později)
    "openai/whisper-large-v3",          # baseline
    "whisper-large-v3-lora-merged",     # finetuned (později)
]

MAX_SAMPLES = 250  # omezení pro debug, None pro celý


# ------------------------------------------------------------
# Normalizace
# ------------------------------------------------------------

def normalize_text(text: str) -> str:
    text = text.strip()
    text = text.replace("„", "\"").replace("“", "\"")
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)

    normalizer = BasicTextNormalizer()
    text = normalizer(text)

    return text

#def normalize_text(text: str) -> str:
#    text = text.strip()
#    text = text.replace("„", "\"").replace("“", "\"")
#    return text

#def normalize_for_wer(text: str) -> str:
#    text = text.lower()
#    text = re.sub(r"[^\w\s]", "", text)
#    text = re.sub(r"\s+", " ", text)
#    return text.strip()


# ------------------------------------------------------------
# Evaluace jednoho modelu
# ------------------------------------------------------------
def evaluate_model(model_name, dataset, device):
    print(f"\n=== Evaluating model: {model_name} ===")

    processor = WhisperProcessor.from_pretrained(model_name)
    model = WhisperForConditionalGeneration.from_pretrained(model_name)
    model.to(device)
    model.eval()

    refs, hyps = [], []
    refs_norm, hyps_norm = [], []

    records = []  # NEW – ukládání per-sample dat

    if MAX_SAMPLES is None:
        subset = dataset
    else:
        subset = dataset.select(range(min(MAX_SAMPLES, len(dataset))))

    print(f"Evaluating on {len(subset)} samples")

    for idx, sample in enumerate(tqdm(subset, desc="Inference")):
        audio = sample["audio"]

        inputs = processor(
            audio["array"],
            sampling_rate=audio["sampling_rate"],
            return_tensors="pt"
        )

        with torch.no_grad():
            pred_ids = model.generate(
                inputs.input_features.to(device),
                language=LANG,
                task="transcribe",
                temperature=0.0,
            )

        hyp = processor.batch_decode(pred_ids, skip_special_tokens=True)[0]
        ref = sample["sentence"]

        # raw + norm
        ref_norm = normalize_text(ref)
        hyp_norm = normalize_text(hyp)

        refs.append(ref)
        hyps.append(hyp)
        refs_norm.append(ref_norm)
        hyps_norm.append(hyp_norm)

        # ukládám jen chybné sample
        wer_raw_val = wer(ref, hyp)
        cer_raw_val = cer(ref, hyp)
        wer_norm_val = wer(ref_norm, hyp_norm)
        cer_norm_val = cer(ref_norm, hyp_norm)
        if wer_norm_val > 0 or cer_norm_val > 0:
            record = {
                "idx": idx,
                "ref": ref,
                "hyp": hyp,
                "ref_norm": ref_norm,
                "hyp_norm": hyp_norm,
                "wer_raw": wer_raw_val,
                "cer_raw": cer_raw_val,
                "wer_norm": wer_norm_val,
                "cer_norm": cer_norm_val,
            }

            records.append(record)

    # agregované metriky (beze změny)
    results = {
        "wer_raw": wer(refs, hyps),
        "cer_raw": cer(refs, hyps),
        "wer_norm": wer(refs_norm, hyps_norm),
        "cer_norm": cer(refs_norm, hyps_norm),
    }

    # NEW – uložení JSON
    model_safe = str(model_name).replace("/", "_")
    out_path = f"eval_samples_{model_safe}.json"

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"Sample-level results saved to: {out_path}")

    return results


def evaluate_modelOLD(model_name, dataset, device):
    print(f"\n=== Evaluating model: {model_name} ===")

    processor = WhisperProcessor.from_pretrained(model_name)
    model = WhisperForConditionalGeneration.from_pretrained(model_name)
    model.to(device)
    model.eval()

    refs, hyps = [], []
    refs_norm, hyps_norm = [], []

    if MAX_SAMPLES is None:
        subset = dataset
    else:
        subset = dataset.select(range(min(MAX_SAMPLES, len(dataset))))

    print(f"Evaluating on {len(subset)} samples")

    for sample in tqdm(subset, desc="Inference"):
        audio = sample["audio"]

        inputs = processor(
            audio["array"],
            sampling_rate=audio["sampling_rate"],
            return_tensors="pt"
        )

        with torch.no_grad():
            pred_ids = model.generate(
                inputs.input_features.to(device),
                language=LANG,
                task="transcribe",
                temperature=0.0,
            )

        hyp = processor.batch_decode(pred_ids, skip_special_tokens=True)[0]
        ref = sample["sentence"]

        refs.append(ref)
        hyps.append(hyp)

        refs_norm.append(normalize_for_wer(ref))
        hyps_norm.append(normalize_for_wer(hyp))

    results = {
        "wer_raw": wer(refs, hyps),
        "cer_raw": cer(refs, hyps),
        "wer_norm": wer(refs_norm, hyps_norm),
        "cer_norm": cer(refs_norm, hyps_norm),
    }

    return results


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    print("Loading dataset...")
    val_ds = load_dataset(DATASET_NAME, LANG, split="validation")  # validation/test
    val_ds = val_ds.cast_column("audio", Audio(sampling_rate=16000))
    val_ds = val_ds.map(
        lambda b: {"sentence": normalize_text(b["sentence"])},
        remove_columns=[c for c in val_ds.column_names if c not in ("audio", "sentence")]
    )

    for model_name in MODELS:
        model_path = Path(MODELS_DIR) / model_name
        results = evaluate_model(model_path, val_ds, device)

        print(f"\nResults:")
        print(f"WER raw:  {results['wer_raw'] * 100:.2f} %")
        print(f"CER raw:  {results['cer_raw'] * 100:.2f} %")
        print(f"WER norm: {results['wer_norm'] * 100:.2f} %")
        print(f"CER norm: {results['cer_norm'] * 100:.2f} %")


if __name__ == "__main__":
    main()
