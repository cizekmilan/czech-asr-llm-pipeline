# Pipeline a cloudové služby na vlastním datasetu telefonních hovorů

Vygenerováno skriptem `analyze_cloud.py`; běh pipeline `20261026_000224_local_starnet_asr_api`, 183 nahrávek. Korpusová WER a CER v % po normalizaci (BasicTextNormalizer), nižší = lepší.

| Řešení | WER | CER |
|---|---:|---:|
| Pipeline | 25,93 | 16,00 |
| Google Chirp 3 | 22,52 | 13,96 |
| ElevenLabs Scribe v2 | 26,65 | 15,63 |
| OpenAI gpt-transcribe | 29,74 | 19,55 |
| UWebASR | 31,72 | 19,57 |

## Párový bootstrap po nahrávkách (10000 opakování, seed 42)

Rozdíl pipeline − služba v procentních bodech (záporný = pipeline má nižší chybovost).

| Služba | ΔWER | 95% IS | p | ΔCER | 95% IS |
|---|---:|---:|---:|---:|---:|
| Google Chirp 3 | +3,41 | −0,24 až +5,52 | 0,065 | +2,04 | +0,48 až +3,16 |
| ElevenLabs Scribe v2 | −0,72 | −2,25 až +0,72 | 0,352 | +0,37 | −0,62 až +1,34 |
| OpenAI gpt-transcribe | −3,81 | −4,73 až −2,94 | < 0,001 | −3,55 | −4,37 až −2,75 |
| UWebASR | −5,78 | −6,73 až −4,85 | < 0,001 | −3,57 | −4,43 až −2,69 |
