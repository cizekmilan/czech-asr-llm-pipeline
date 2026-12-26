# Analýza pipeline na CV17 (test, 9 067 vzorků)

Vygenerováno skriptem `analyze_cv17.py` z uložených běhů asr_eval:

- Navržená pipeline: `benchmarks/asr_eval/output/20261026_025411_cv17_starnet_asr_api`
- Parakeet TDT 0.6B v3: `benchmarks/asr_eval/output/20260830_075620_cv17_parakeet_tdt_0_6b_v3`
- Whisper large-v3 (Faster Whisper): `benchmarks/asr_eval/output/20260829_224513_cv17_faster_whisper_large_v3`

Korpusová WER a CER v % po normalizaci (BasicTextNormalizer), nižší = lepší.

## WER podle části testovacího splitu

| Část splitu | Vzorků | Navržená pipeline | Parakeet TDT 0.6B v3 | Whisper large-v3 (Faster Whisper) | Ideální výběr (oracle) |
|---|---|---|---|---|---|
| celý split | 9 067 | 4,43 | 6,27 | 9,39 | 4,08 |
| prvních 500 (ladění promptu) | 500 | 5,47 | 7,67 | 11,81 | 4,71 |
| zbylých 8 567 (bez ladění) | 8 567 | 4,37 | 6,20 | 9,26 | 4,05 |

## CER podle části testovacího splitu

| Část splitu | Navržená pipeline | Parakeet TDT 0.6B v3 | Whisper large-v3 (Faster Whisper) | Ideální výběr (oracle) |
|---|---|---|---|---|
| celý split | 1,23 | 1,66 | 2,54 | 0,95 |
| prvních 500 (ladění promptu) | 1,67 | 2,21 | 3,47 | 1,26 |
| zbylých 8 567 (bez ladění) | 1,20 | 1,63 | 2,49 | 0,94 |

## Párový bootstrap: pipeline − model (10 000 výběrů, seed 42)

Záporný rozdíl = pipeline má nižší chybovost. p = dvoustranná bootstrapová hodnota.

| Část splitu | Srovnání | Δ WER [p. b.] (95% CI) | p | Δ CER [p. b.] (95% CI) | p |
|---|---|---|---|---|---|
| celý split | pipeline − Parakeet TDT 0.6B v3 | −1,85 (−2,06 až −1,64) | < 0,001 | −0,43 (−0,54 až −0,34) | < 0,001 |
| celý split | pipeline − Whisper large-v3 (Faster Whisper) | −4,96 (−5,20 až −4,72) | < 0,001 | −1,31 (−1,42 až −1,21) | < 0,001 |
| zbylých 8 567 (bez ladění) | pipeline − Parakeet TDT 0.6B v3 | −1,83 (−2,05 až −1,61) | < 0,001 | −0,43 (−0,53 až −0,33) | < 0,001 |
| zbylých 8 567 (bez ladění) | pipeline − Whisper large-v3 (Faster Whisper) | −4,89 (−5,14 až −4,66) | < 0,001 | −1,29 (−1,40 až −1,19) | < 0,001 |

## WER podle délky věty (počet slov normalizované reference)

| Délka věty | Počet vět | Navržená pipeline | Parakeet TDT 0.6B v3 | Whisper large-v3 (Faster Whisper) |
|---|---|---|---|---|
| 1 slovo | 87 | 26,44 | 33,33 | 36,78 |
| 2–3 slova | 664 | 9,21 | 12,09 | 17,51 |
| 4–6 slov | 3 017 | 4,99 | 7,21 | 10,77 |
| 7–10 slov | 4 159 | 3,97 | 5,71 | 8,48 |
| 11 a více slov | 1 140 | 4,19 | 5,72 | 8,90 |
| celkem | 9 067 | 4,43 | 6,27 | 9,39 |

Ukázky: `examples_cv17.md` (kategorie A 479, B 365, C 438, D 46 vzorků do 14 slov).
