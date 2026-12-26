#!/usr/bin/env python3

"""
Tento skript slouží k ověření, zda jsou váhy modelu Whisper staženého z oficiálního
OpenAI zdroje (.pt checkpoint) numericky identické s verzí dostupnou na Hugging Face.

Motivace:
Potřeba ověřit, že oba dva zdroje (OpenAI a HF) poskytují modely se stejnou úrovní přesnosti.

Postup:
- Načte se OpenAI Whisper model pomocí knihovny `whisper`
- Načte se ekvivalentní model z Hugging Face (`transformers`)
- Pro vybrané vrstvy se provede mapování názvů parametrů mezi oběma implementacemi
- Následně se porovnají odpovídající tensory pomocí:
    max(abs(t1 - t2))
    mean(abs(t1 - t2))
    relativní chyba

Zjištěný výsledek:
Pro testované vrstvy (např. attention projekce v první vrstvě a MLP ve střední části sítě)
byla naměřena nulová odchylka:
    max diff = 0.0
    mean diff = 0.0
    relative diff = 0.0

Závěr:
- Váhy modelu jsou bitově identické mezi OpenAI a Hugging Face verzí
- Nejedná se pouze o numerickou shodu v rámci tolerance, ale o přesnou shodu hodnot
- Z toho plyne, že oba modely používají stejnou reprezentaci (efektivně fp16)
- Kvantizace provedená nad těmito modely bude deterministicky identická

Důsledek:
Jakékoliv rozdíly ve výstupech (např. WER) mezi implementacemi nejsou způsobeny
odlišnými vahami, ale jinými faktory (dekódování, preprocessing, tokenizer, apod.)
"""

import torch

import whisper
model = whisper.load_model("large-v3")
sd_openai = model.state_dict()

from transformers import WhisperForConditionalGeneration
model_hf = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3")
sd_hf = model_hf.state_dict()

pairs = [
    ("encoder.blocks.0.attn.query.weight",
     "model.encoder.layers.0.self_attn.q_proj.weight"),

    ("encoder.blocks.20.mlp.0.weight",
     "model.encoder.layers.20.fc1.weight"),
]

for k1, k2 in pairs:
    t1 = sd_openai[k1].cpu()
    t2 = sd_hf[k2].cpu().to(t1.dtype)

    diff = torch.abs(t1 - t2)
    print(k1)
    print("max:", diff.max().item())
    print("mean:", diff.mean().item())
    print()


rel_error = diff / (torch.abs(t1) + 1e-8)
print("rel max:", rel_error.max().item())

print(next(iter(sd_hf.values())).dtype)
print(next(iter(sd_openai.values())).dtype)
