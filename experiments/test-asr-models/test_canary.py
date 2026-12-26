#!/usr/bin/env python3

import nemo.collections.asr as nemo_asr
import librosa
import numpy as np
import torch
import soundfile as sf
import gc

#https://huggingface.co/nvidia/canary-1b-v2

# ----- konfigurace -----
#MODEL_NAME = "nvidia/canary-1b" #v1 neumí česky, jen 4 languages (English, German, French, Spanish)
MODEL_NAME = "nvidia/canary-1b-v2" #v2 taky ok
#AUDIO_FILE = "tests/data/record01.wav"   # <- sem dej svoje audio
AUDIO_FILE = "./record01_16k.wav"   # <- sem dej svoje audio


from nemo.collections.asr.models import ASRModel
asr_ast_model = ASRModel.from_pretrained(model_name=MODEL_NAME)


output = asr_ast_model.transcribe(
    AUDIO_FILE,
    source_lang='cs',
    target_lang='cs',
    timestamps=True  # doplněno
)
# by default, timestamps are enabled for word and segment level

word_timestamps = output[0].timestamp['word'] # word level timestamps for first sample
segment_timestamps = output[0].timestamp['segment'] # segment level timestamps

# s časovými značkami
for stamp in segment_timestamps:
    print(f"{stamp['start']}s - {stamp['end']}s : {stamp['segment']}")

# jen přepis bez timestamps
#print(output[0].text)

