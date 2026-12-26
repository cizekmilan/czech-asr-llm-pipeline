#!/usr/bin/env python3
# rel. 2026-01-27

"""
Sloučení LoRA vah s base Whisper modelem (HF).
Výstup je čistý HF model vhodný pro CT2 / faster-whisper.
"""

import argparse
from pathlib import Path
import torch

from transformers import WhisperForConditionalGeneration, WhisperProcessor
from peft import PeftModel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def parse_args():
    parser = argparse.ArgumentParser(
        description="Merge LoRA weights into base Whisper model"
    )

    parser.add_argument(
        "--base-model",
        required=True,
        help="Base Whisper model (HF repo ID or local path)",
    )

    parser.add_argument(
        "--lora-model",
        required=True,
        type=Path,
        help="Path to LoRA model directory",
    )

    parser.add_argument(
        "--output-model",
        required=True,
        type=Path,
        help="Output directory for merged model",
    )

    return parser.parse_args()


def print_base_model_dtypes(model):
    dtypes = set()
    for name, param in model.named_parameters():
        dtypes.add(param.dtype)
    print("Base model dtypes:", dtypes)


def print_lora_dtypes(model):
    lora_params = []
    for name, param in model.named_parameters():
        if "lora_" in name:
            lora_params.append(param.dtype)

    print("LoRA dtypes:", set(lora_params))


def main():
    args = parse_args()

    base_model_id = args.base_model
    lora_model_path = args.lora_model
    output_model_path = args.output_model

    print("Loading base model:", base_model_id)

    base_model = WhisperForConditionalGeneration.from_pretrained(
        base_model_id,
        torch_dtype=torch.float16,  # base je v fp16 a LoRa v dp32, slu4uje se do fp16
    ).to(DEVICE)

    print_base_model_dtypes(base_model)

    print("Loading LoRA:", lora_model_path)
    model = PeftModel.from_pretrained(base_model, lora_model_path)

    print_lora_dtypes(model)
    print_base_model_dtypes(model)

    print("Merging LoRA weights...")
    model = model.merge_and_unload()
    model.eval()

    print("Saving merged model to:", output_model_path)
    output_model_path.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(output_model_path)

    processor = WhisperProcessor.from_pretrained(base_model_id)
    processor.save_pretrained(output_model_path)

    print("Done.")


if __name__ == "__main__":
    main()
