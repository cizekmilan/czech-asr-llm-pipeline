# Simulace rozšířené textové normalizace

Vygenerováno skriptem `normalization_simulation.py` z uložených běhů asr_eval. Korpusová WER v %; úpravy se aplikují na referenci i přepis po BasicTextNormalizer.

## CV17

| Přepis | základní | čísla slovy | bez výplňových slov | obojí | změna (obojí) |
|---|---:|---:|---:|---:|---:|
| Navržená pipeline | 4,43 | 4,41 | 4,42 | 4,41 | -0,01 |
| Parakeet TDT 0.6B v3 | 6,27 | 6,27 | 6,27 | 6,27 | 0,00 |
| Whisper large-v3 (Faster Whisper) | 9,39 | 9,18 | 9,38 | 9,18 | -0,21 |

Reference: 65736 slov, 2 výplňových slov, 0 tokenů s číslicí. Navržená pipeline: 1 výplňových slov, 15 tokenů s číslicí.

## vlastní dataset

| Přepis | základní | čísla slovy | bez výplňových slov | obojí | změna (obojí) |
|---|---:|---:|---:|---:|---:|
| Navržená pipeline | 25,92 | 25,52 | 24,68 | 24,29 | -1,63 |
| Parakeet TDT 0.6B v3 | 40,88 | 40,60 | 39,85 | 39,57 | -1,31 |
| Whisper large-v3 (Faster Whisper) | 32,16 | 31,79 | 30,98 | 30,61 | -1,54 |
| Google Cloud Speech-to-Text (Chirp 3) | 22,52 | 22,23 | 21,40 | 21,11 | -1,42 |
| ElevenLabs Scribe v2 | 26,65 | 25,38 | 26,24 | 24,94 | -1,71 |
| OpenAI Speech-to-Text (gpt-transcribe) | 29,74 | 28,98 | 28,62 | 27,84 | -1,90 |

Reference: 74215 slov, 1328 výplňových slov, 1169 tokenů s číslicí. Navržená pipeline: 98 výplňových slov, 664 tokenů s číslicí.

