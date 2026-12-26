#!/usr/bin/env python3
# rel. 2026-01-24b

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

#import datasets
from datasets import load_dataset, Audio
#from packaging.version import Version
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from whisper.normalizers.basic import BasicTextNormalizer  # před výpočtem metrik
from jiwer import wer, cer
from jiwer.transforms import Compose, ReduceToListOfListOfWords
from tqdm import tqdm
import torch
import re
import json  # pro debug do souboru


load_dotenv()
MODELS_DIR = os.getenv("MODELS_DIR")

# ------------------------------------------------------------
# Konfigurace
# ------------------------------------------------------------
#DATASET_NAME = "macabdul9/common_voice_15_0" <-- nemá češtinu
DATASET_NAME = "fixie-ai/common_voice_17_0"
LANG = "cs"
#LANG = "en"

MODELS = [
#    "openai/whisper-medium",          # baseline
#    "whisper-medium-lora-merged",     # finetuned
    "openai/whisper-large-v3",          # baseline
    "whisper-large-v3-lora-merged",     # finetuned
]

MAX_SAMPLES = None #250  # omezení pro debug, None pro celý


# ------------------------------------------------------------
# Normalizace
# ------------------------------------------------------------
whisper_norm = BasicTextNormalizer()
JIWER_OPENAI = Compose([ReduceToListOfListOfWords()])

def normalize_openai(text: str) -> str:
    # Whisper / OpenAI language-agnostic normalization
    return whisper_norm(text).strip()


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

        # RAW – jen strip je OK, nemění obsah
        ref_raw = ref.strip()
        hyp_raw = hyp.strip()

        # raw + norm
        ref_norm = normalize_openai(ref_raw)
        hyp_norm = normalize_openai(hyp_raw)

        refs.append(ref_raw)
        hyps.append(hyp_raw)
        refs_norm.append(ref_norm)
        hyps_norm.append(hyp_norm)

        # ukládám jen chybné sample
        wer_raw_val = wer(ref_raw, hyp_raw)
        cer_raw_val = cer(ref_raw, hyp_raw)

        wer_norm_val = wer(ref_norm, hyp_norm, reference_transform=JIWER_OPENAI, hypothesis_transform=JIWER_OPENAI)
        cer_norm_val = cer(ref_norm, hyp_norm, reference_transform=JIWER_OPENAI, hypothesis_transform=JIWER_OPENAI)
        if wer_norm_val > 0 or cer_norm_val > 0:
            record = {
                "idx": idx,
                "ref_raw": ref_raw,
                "ref_hyp": hyp_raw,
                "ref_norm": ref_norm,
                "hyp_norm": hyp_norm,
                "wer_raw": wer_raw_val,
                "cer_raw": cer_raw_val,
                "wer_norm": wer_norm_val,
                "cer_norm": cer_norm_val,
            }

            records.append(record)

    # agregované metriky pro celý model
    results = {
        "wer_raw": wer(refs, hyps),
        "cer_raw": cer(refs, hyps),
        "wer_norm": wer(
            refs_norm,
            hyps_norm,
            reference_transform=JIWER_OPENAI,
            hypothesis_transform=JIWER_OPENAI
        ),
        "cer_norm": cer(
            refs_norm,
            hyps_norm,
            reference_transform=JIWER_OPENAI,
            hypothesis_transform=JIWER_OPENAI
        ),
    }

    # NEW – uložení JSON
    model_safe = str(model_name).replace("/", "_")
    out_path = f"eval_samples_{model_safe}.json"

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"Sample-level results saved to: {out_path}")

    return results


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    print("Loading validation dataset...")

    #DATASETS_VERSION = Version(datasets.__version__)

    #if DATASETS_VERSION < Version("2.18.0"):
    #    # pro starší knihovnu datasets - legacy loader (CV13 / CV15), zbytečné, protože v15 stejně nemá splits, takže nevím, co bylo test/validation případně kolik
    #    val_ds = load_dataset(DATASET_NAME)
    #    # trochu zbytečné, protože CV15 stejně nemá definované splits, takže nevím, co bylo v případě large-v3 v test/validation
    #    # můžu si jí zkusit random vygenerovat
    #    val_ds = val_ds["test"]
    #    # teď filtr jazyka
    #    val_ds = val_ds.filter(lambda x: x["locale"] == LANG)
    #else:

    # loader pro nový formát datasetů (CV17+)
    val_ds = load_dataset(DATASET_NAME, LANG, split="test")  # openai využívá test, ne validation
    val_ds = val_ds.cast_column("audio", Audio(sampling_rate=16000))
    # z datasetu odstraním nepotřebné sloupečky
    val_ds = val_ds.map(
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
