# Analýza pipeline na vlastním datasetu telefonních hovorů

Vygenerováno skriptem `analyze_local.py`; běh pipeline `20261113_001807_local_starnet_asr_api`, 183 nahrávek, 1250 společných úseků řeči. Varianty přepisu pocházejí z JSON souborů ASR_ANALYSIS_DIR téhož běhu (nejsou v repozitáři, obsahují osobní údaje).

Korpusová WER a CER v % po normalizaci (BasicTextNormalizer), nižší = lepší.

| Přepis | WER | CER |
|---|---:|---:|
| Pipeline – výstup běhu benchmarku | 25,92 | 15,92 |
| Pipeline (výsledný přepis) | 25,92 | 15,92 |
| Varianta Whisper v pipeline | 25,29 | 14,76 |
| Varianta Parakeet v pipeline | 32,37 | 18,48 |
| Whisper large-v3 (Faster Whisper) – benchmark | 32,16 | 22,55 |
| Parakeet TDT 0.6B v3 – benchmark | 40,88 | 26,23 |

„Výsledný přepis“ je text složený z JSON souborů (výsledek jazykového modelu po úsecích); měl by odpovídat výstupu běhu benchmarku.

## Párový bootstrap po nahrávkách (10000 opakování, seed 42)

Rozdíl korpusové WER/CER v procentních bodech (záporné = první přepis je lepší).

| Srovnání | ΔWER | 95% IS | p | ΔCER | 95% IS |
|---|---:|---:|---:|---:|---:|
| přínos LLM vůči variantě Whisper | +0,63 | +0,02 až +1,21 | 0,042 | +1,16 | +0,52 až +1,73 |
| přínos LLM vůči variantě Parakeet | −6,45 | −7,19 až −5,75 | < 0,001 | −2,57 | −3,11 až −2,01 |
| segmentace: Whisper v pipeline vs. benchmark | −6,86 | −8,35 až −5,46 | < 0,001 | −7,79 | −9,39 až −6,30 |
| segmentace: Parakeet v pipeline vs. benchmark | −8,51 | −10,59 až −7,02 | < 0,001 | −7,75 | −10,32 až −5,95 |
| pipeline vs. Whisper z benchmarku | −6,24 | −7,79 až −4,78 | < 0,001 | −6,64 | −8,28 až −5,08 |
| pipeline vs. Parakeet z benchmarku | −14,96 | −17,14 až −13,21 | < 0,001 | −10,32 | −12,96 až −8,32 |

## Shoda výsledného textu úseku s variantami (po normalizaci)

| Výsledný text úseku | úseků | % úseků | % slov |
|---|---:|---:|---:|
| shodný s variantou Parakeet | 106 | 8,5 | 7,7 |
| shodný s variantou Whisper | 529 | 42,3 | 40,3 |
| shodný s oběma (varianty stejné) | 11 | 0,9 | 0,3 |
| kombinace / úprava jazykovým modelem | 604 | 48,3 | 51,7 |

## Úpravy výsledného textu oproti variantě Whisper

Výsledný text úseku je blíže (menší počet slovních změn) variantě Whisper u 83 % úseků, variantě Parakeet u 16 %. Oproti variantě Whisper (67349 slov) obsahuje výsledný text:

| Úprava | slov | % slov varianty Whisper | podíl odpovídající variantě Parakeet |
|---|---:|---:|---:|
| záměna slova | 2689 | 4,0 | 63 % (nové slovo je ve variantě Parakeet) |
| vložení slova | 488 | 0,7 | 89 % (vložené slovo je ve variantě Parakeet) |
| vypuštění slova | 1800 | 2,7 | 49 % (vypuštěné slovo chybí i ve variantě Parakeet) |

Z vypuštěných slov tvoří 26 % krátká výplňová a hovorová slova (např. jo, no, to, jako, tak, mhm).
