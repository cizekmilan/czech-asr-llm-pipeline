#!/usr/bin/env python3

import torch
import torchaudio
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq

AUDIO_FILE = "./record01_16k.wav"
MODEL_ID = "mistralai/Voxtral-Mini-4B-Realtime-2602"

device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Using device: {device}")

# =========================
# LOAD MODEL
# =========================

processor = AutoProcessor.from_pretrained(MODEL_ID)

model = AutoModelForSpeechSeq2Seq.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32
).to(device)

model.eval()

# =========================
# LOAD AUDIO
# =========================

waveform, sr = torchaudio.load(AUDIO_FILE)

# pokud není 16kHz, resample
if sr != 16000:
    waveform = torchaudio.functional.resample(waveform, sr, 16000)

waveform = waveform.squeeze()

# =========================
# PREPROCESS
# =========================

inputs = processor(
    audio=waveform,
    sampling_rate=16000,
    return_tensors="pt"
)

inputs = {k: v.to(device) for k, v in inputs.items()}

# =========================
# GENERATE (best effort)
# =========================

with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=512)

# =========================
# DECODE
# =========================

text = processor.batch_decode(outputs, skip_special_tokens=True)

print("\n=== TRANSCRIPTION ===")
print("=" * 80)
for t in text:
    print(t)
    print("=" * 80)
