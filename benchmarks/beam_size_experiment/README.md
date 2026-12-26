# Experiment: šířka paprsku (beam_size) Whisperu v pipeline my_asr

Ověřuje, zda má šířka paprsku při dekódování modelu Whisper large-v3 (Faster Whisper) v pipeline
my_asr vliv na kvalitu výsledného přepisu. Pipeline používá `beam_size=9` (`my_asr/asr_pipeline.py`),
výchozí hodnota knihovny je 5. Srovnání slouží k doplnění věty o šířce paprsku v kap. 7 diplomové práce.

| běh | beam_size | čas spuštění |
|---|---|---|
| `20261110_011001_local_starnet_asr_api_beam9` | 9 (stav nasazení) | 10. 11. 2026 01:10 |
| `20261110_032408_local_starnet_asr_api_beam5` | 5 | 10. 11. 2026 03:24 |

Dataset: vlastní dataset telefonních hovorů (183 hovorů, `data/local/raw`), základní režim služby bez
diarizace, jeden worker proces, cache vypnutá. Ostatní nastavení pipeline (segmentace, Parakeet,
LLM post-processing) se mezi běhy neměnilo.

## Průběh

Oba běhy proběhly na serveru po sobě jedním příkazem (root):

1. v nasazeném `/opt/whisper/asr_pipeline.py` se nastavila hodnota `beam_size`,
2. restartoval se worker `whisper-worker@1`,
3. spustil se `benchmarks/asr_eval/eval_asr.py` s configem běhu (kopie je v `output/<běh>/config.yaml`,
   liší se jen názvem běhu; API lokálně na `http://127.0.0.1:8001`, klíč z `STARNET_ASR_API_KEY`),
4. po skončení (i při přerušení) se původní `asr_pipeline.py` vrátil a worker restartoval.

## Vyhodnocení

    python compare.py > results.md

`compare.py` přepočítá korpusové WER a CER z `predictions.jsonl` (jiwer nad `reference_norm` /
`prediction_norm`), SemDist jako průměr přes hovory, RTFx z `metrics.json` a rozdíl WER/CER ověří
párovým bootstrapem přes celé hovory (10 000 výběrů, seed 42). Výsledky jsou ve `results.md`.

## Interpretace

Rozdíl mezi beam_size 9 a 5 je zanedbatelný (WER 26,03 % vs. 26,08 %, rozdíl +0,05 p. b., 95% CI
−0,50 až +0,60, p ≈ 0,85) a je menší než kolísání výsledku mezi opakovanými běhy se stejným nastavením
(nedeterminismus LLM; tři běhy „none“ v `../preprocessing_experiment`: 25,85 ± 0,11 %). Ani rychlost se
průkazně nelišila (RTFx 4,22 vs. 4,08) – celkovou dobu zpracování určují hlavně volání LLM a fronta
úloh, nikoli dekódování Whisperu.

Omezení: `predictions.jsonl` obsahuje jen výsledný přepis pipeline, varianty jednotlivých ASR modelů
(a tedy WER samotného Whisperu bez vlivu LLM) se v běhu neukládají. Každá hodnota beam_size má jen
jeden běh.

## Výstupy

`output/<běh>/` obsahuje běžné výstupy asr_eval (`config.yaml`, `metrics.json`, `metrics.md`,
`predictions.jsonl`, `segments.jsonl`, `resources.json`, `failed.jsonl`).
