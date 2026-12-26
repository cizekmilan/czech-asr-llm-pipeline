#!/usr/bin/env python3

from transformers import VoxtralForConditionalGeneration, AutoProcessor
import torch

AUDIO_FILE = "./record01_16k.wav"

device = "cuda"

# Varianta většího modelu z polaris:
#repo_id = "mistralai/Voxtral-Small-24B-2507"

# Výchozí lehčí varianta:
repo_id = "mistralai/Voxtral-Mini-3B-2507"

processor = AutoProcessor.from_pretrained(repo_id)
model = VoxtralForConditionalGeneration.from_pretrained(
    repo_id,
    torch_dtype=torch.bfloat16,
    device_map=device
)

model.eval()

# =========================
# 1) INSTRUCTION PROMPT
# =========================

prompt = "What is the speaker talking about? Answer in Czech language"

inputs = processor.apply_chat_template(
    conversation=[
        {
            "role": "user",
            "content": [
                {"type": "audio", "path": AUDIO_FILE},
                {"type": "text", "text": prompt},
            ],
        }
    ],
    return_tensors="pt"
)

inputs = inputs.to(device, dtype=torch.bfloat16)

outputs = model.generate(**inputs, max_new_tokens=500)

decoded_outputs = processor.batch_decode(
    outputs[:, inputs.input_ids.shape[1]:],
    skip_special_tokens=True
)

print("\n=== INSTRUCTION OUTPUT ===")
print("=" * 80)
for o in decoded_outputs:
    print(o)
    print("=" * 80)


# =========================
# 2) ČISTÝ PŘEPIS (ASR)
# =========================

inputs = processor.apply_transcription_request(
    audio=AUDIO_FILE,
    language="cs",   # důležité!
    model_id=repo_id
)

inputs = inputs.to(device, dtype=torch.bfloat16)

outputs = model.generate(**inputs, max_new_tokens=1500)

decoded_outputs = processor.batch_decode(
    outputs,
    skip_special_tokens=True
)

print("\n=== TRANSCRIPTION (CS) ===")
print("=" * 80)
for o in decoded_outputs:
    print(o)
    print("=" * 80)
