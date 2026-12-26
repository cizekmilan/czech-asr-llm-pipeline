#!/usr/bin/env python3

import torch
import soundfile as sf
import librosa
from qwen_asr import Qwen3ASRModel

# změníš podle potřeby
#MODEL_NAME = "Qwen/Qwen3-ASR-0.6B"
MODEL_NAME = "Qwen/Qwen3-ASR-1.7B"
#AUDIO_FILE = "tests/data/record01.wav"   # <- sem dej svoje audio
AUDIO_FILE = "./record01_16k.wav"   # <- sem dej svoje audio

# --- load raw ---
info = sf.info(AUDIO_FILE)
print("=== SOUND FILE INFO ===")
print(info)

# --- load as Qwen sees it ---
audio, sr = librosa.load(AUDIO_FILE, sr=None, mono=False)

print("\n=== BASIC CHECK ===")
print(f"Sample rate: {sr}")
print(f"Channels: {1 if audio.ndim == 1 else audio.shape[0]}")
print(f"Duration: {audio.shape[-1] / sr:.2f} s")

# --- mono check ---
if audio.ndim > 1:
    print("âš ď¸Ź Stereo detected â€“ should be mono")


# vytvoř model
model = Qwen3ASRModel.from_pretrained(
    MODEL_NAME,
    dtype=torch.bfloat16,
    device_map="cuda:0",
    # attn_implementation="flash_attention_2",
    max_inference_batch_size=32, # Batch size limit for inference. -1 means unlimited. Smaller values can help avoid OOM.
    #max_new_tokens=256, # Maximum number of tokens to generate. Set a larger value for long audio input.
    #forced_aligner="Qwen/Qwen3-ForcedAligner-0.6B",
    #forced_aligner_kwargs=dict(
    #    dtype=torch.bfloat16,
    #    device_map="cuda:0",
        # attn_implementation="flash_attention_2",
    #),
)

results = model.transcribe(
    audio=AUDIO_FILE,
    #language=["Czech", "English"], # can also be set to None for automatic language detection
    language=["Czech"], # can also be set to None for automatic language detection
    #return_time_stamps=True,
)

#for r in results:
#    print(r.language, r.text, r.time_stamps[0])

print("=== PŘEPIS ===")
print(results[0].language)
print(results[0].text)
