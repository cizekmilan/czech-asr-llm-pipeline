#!/usr/bin/env python3

import nemo.collections.asr as nemo_asr
import librosa
import numpy as np
import torch
import soundfile as sf
import gc

# ----- konfigurace -----
MODEL_NAME = "nvidia/parakeet-tdt-0.6b-v3" #v2 taky ok
#MODEL_NAME = "nvidia/parakeet-rnnt-1.1b"
#MODEL_NAME = "nvidia/parakeet-ctc-1.1b" -- neumí cz?

#AUDIO_FILE = "tests/data/record01.wav"   # <- sem dej svoje audio
AUDIO_FILE = "./record01_16k.wav"   # <- sem dej svoje audio


# ----- načti a ořízni audio -----
MAX_SECONDS = 30

audio, sr = librosa.load(AUDIO_FILE, sr=16000, mono=True)

max_samples = MAX_SECONDS * sr
audio = audio[:max_samples]

# (volitelné) normalizace
audio = audio - np.mean(audio)
audio = librosa.util.normalize(audio)

# uložíme dočasný soubor
TRIMMED_FILE = "tmp_2min.wav"
sf.write(TRIMMED_FILE, audio, sr)


# ----- načti model -----
#model = nemo_asr.models.EncDecCTCModelBPE.from_pretrained(  -- jen pro CTC
model = nemo_asr.models.EncDecRNNTModel.from_pretrained(  #-- pro RNNT/TDT
    MODEL_NAME,
    map_location="cuda"
)

for name, param in model.named_parameters():  # ověření, model má váhy uložené v torch.float32
    print(param.dtype)
    break

#model = model.half()  # fp16, původní je fp32
model.eval()

# ----- inference -----
with torch.no_grad():
    results = model.transcribe(
        TRIMMED_FILE,
        batch_size=1
    )

print("=== PŘEPIS 1 ===")
#print(results[0])
print(results[0].text)




print("Uvolňuji první model...")
del model
gc.collect()
torch.cuda.empty_cache()


MODEL_NAME = "nvidia/parakeet-tdt-1.1b"

# ---- LOAD MODEL ----
#model = nemo_asr.models.EncDecCTCModelBPE.from_pretrained(  -- jen pro CTC
model = nemo_asr.models.EncDecRNNTModel.from_pretrained(  #-- pro RNNT/TDT
    MODEL_NAME,
    map_location="cuda"
)

model = model.half()  # fp16, původní je fp32
model.eval()

# ---- INFERENCE ----
with torch.no_grad():
    results = model.transcribe(
        TRIMMED_FILE,
        batch_size=1
    )

print("=== PŘEPIS 2 ===")
#print(results[0])
print(results[0].text)
