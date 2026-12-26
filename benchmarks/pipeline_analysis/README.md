# Analýza výsledků navržené pipeline

Skripty nad uloženými běhy `benchmarks/asr_eval/output` (bez nové inference), které dokládají čísla v kap. 8 DP.

## CV17 – `analyze_cv17.py`

    python analyze_cv17.py > results_cv17.md

Porovnává výsledný přepis pipeline (`20261026_025411_cv17_starnet_asr_api`) se samostatnými běhy modelů
Parakeet TDT 0.6B v3 a Whisper large-v3 (Faster Whisper) na stejných 9 067 vzorcích:

- korpusová WER/CER na celém splitu, na prvních 500 vzorcích (ladění promptu LLM, kap. 7.5.6) a na zbylých 8 567,
- „ideální výběr“ (oracle) – pro každý vzorek varianta s menším počtem chyb (4,08 % v DP),
- párový bootstrap rozdílu pipeline − model (10 000 výběrů, seed 42),
- WER podle délky věty (graf v kap. 8),
- `examples_cv17.md` – příklady, kdy výsledek vyšel lépe / hůře než samostatné modely (kategorie A–D).

Omezení: varianty jednotlivých modelů uvnitř pipeline se v běhu neukládají. Jako varianty se proto berou
samostatné běhy modelů z benchmarku (Whisper v benchmarku dekóduje s beam_size 5, v pipeline s 9) – oracle
i zařazení ukázek do kategorií jsou tedy přibližné.

## Hlavní výsledky (podrobně `results_cv17.md`)

| Část splitu | Pipeline | Parakeet | Whisper | Oracle |
|---|---|---|---|---|
| celý split (9 067) | 4,43 % | 6,27 % | 9,39 % | 4,08 % |
| prvních 500 (ladění promptu) | 5,47 % | 7,67 % | 11,81 % | 4,71 % |
| zbylých 8 567 (bez ladění) | 4,37 % | 6,20 % | 9,26 % | 4,05 % |

Rozdíl pipeline − Parakeet: −1,85 p. b. (95% CI −2,06 až −1,64, p < 0,001); na 8 567 vzorcích bez ladění
−1,83 p. b. (−2,05 až −1,61, p < 0,001).

## Vlastní dataset hovorů – `analyze_local.py`

    python analyze_local.py --analysis-dir /cesta/asr_analysis \
        --run output/20261113_001807_local_starnet_asr_api > results_local.md

Vstupem je běh pipeline nad 183 hovory (`output/20261113_001807_local_starnet_asr_api`, stejná konfigurace jako
v kap. 8: beam_size 9, bez diarizace, cache vypnutá) a JSON soubory, které služba během něj uložila do
`ASR_ANALYSIS_DIR` (`my_asr/llm_refiner.py`, `write_asr_analysis`). Ty obsahují pro každý společný úsek řeči
varianty přepisu modelů Parakeet a Whisper a výsledný text jazykového modelu. **Obsahují přepisy hovorů
s osobními údaji, proto nejsou součástí repozitáře** (archiv je uložen mimo repozitář); skript vypisuje
pouze souhrnné hodnoty. JSON soubory se k nahrávkám přiřazují podle délky audia a nejnižší WER vůči referenci;
text složený z JSON souborů odpovídá výstupu služby v běhu (WER 25,92 % v obou případech).

Skript počítá korpusovou WER/CER výsledku a obou variant, párový bootstrap po nahrávkách (10 000 výběrů,
seed 42) pro přínos segmentace (varianta v pipeline − samostatný model z benchmarku) a přínos jazykového
modelu (výsledek − varianta) a rozbor, nakolik výsledný text přebírá jednotlivé varianty.

## Hlavní výsledky (podrobně `results_local.md`)

| Přepis | WER | CER |
|---|---|---|
| Pipeline (výsledný přepis) | 25,92 % | 15,92 % |
| Varianta Whisper v pipeline | 25,29 % | 14,76 % |
| Varianta Parakeet v pipeline | 32,37 % | 18,48 % |
| Whisper large-v3 (Faster Whisper) – benchmark | 32,16 % | 22,55 % |
| Parakeet TDT 0.6B v3 – benchmark | 40,88 % | 26,23 % |

- Segmentace (společné úseky ≤ 29 s): Whisper −6,86 p. b. (95% CI −8,35 až −5,46), Parakeet −8,51 p. b.
  (−10,59 až −7,02) oproti samostatným modelům z benchmarku.
- Jazykový model: vůči variantě Parakeet −6,45 p. b. (−7,19 až −5,75), vůči variantě Whisper +0,63 p. b.
  (+0,02 až +1,21, p = 0,042) – na hovorech výsledek oproti lepší variantě mírně zhoršuje.
- Výsledný text je bližší variantě Whisper u 83 % úseků; v místech odlišností přebírá převážně slova varianty
  Parakeet (63 % záměn, 89 % vložení).

## Srovnání s cloudovými službami – `analyze_cloud.py`

    python analyze_cloud.py > results_cloud.md

Párový bootstrap po nahrávkách (10 000 výběrů, seed 42) rozdílu pipeline − cloudová služba na vlastním datasetu;
běh pipeline `20261026_000224_local_starnet_asr_api` (WER 25,93 %, kap. 8.2 DP).

| Služba | ΔWER [p. b.] | 95% CI | p |
|---|---:|---:|---:|
| Google Chirp 3 | +3,41 | −0,24 až +5,52 | 0,065 |
| ElevenLabs Scribe v2 | −0,72 | −2,25 až +0,72 | 0,352 |
| OpenAI gpt-transcribe | −3,81 | −4,73 až −2,94 | < 0,001 |
| UWebASR | −5,78 | −6,73 až −4,85 | < 0,001 |

## Simulace rozšířené textové normalizace – `normalization_simulation.py`

    python normalization_simulation.py > results_normalization.md

Ověřuje, jak by se změnila korpusová WER, kdyby se reference i přepis po `BasicTextNormalizer` navíc
standardizovaly: převod čísel zapsaných číslicemi na slova (`num2words`, čeština, bez skloňování), odstranění
výplňových slov (eh, ehm, hm, hmm, mhm, mm, uh…) a obojí. Počítá se pro pipeline, Parakeet a Whisper na CV17
a navíc pro cloudové služby na vlastním datasetu. Skript vypisuje pouze souhrnné hodnoty.

| WER [%] | základní | obojí | změna |
|---|---|---|---|
| CV17 – pipeline | 4,43 | 4,41 | −0,01 |
| CV17 – Whisper large-v3 | 9,39 | 9,18 | −0,21 |
| vlastní dataset – pipeline | 25,92 | 24,29 | −1,63 |
| vlastní dataset – Google Chirp 3 | 22,52 | 21,11 | −1,42 |
| vlastní dataset – OpenAI gpt-transcribe | 29,74 | 27,84 | −1,90 |

Na CV17 jsou výplňová slova i číslice v referencích prakticky nulové, na vlastním datasetu (1 328 výplňových
slov a 1 169 tokenů s číslicí ve 74 215 slovech referencí) WER klesá u všech systémů o 1,3–1,9 p. b. bez změny
jejich pořadí. Proto byla ve vyhodnocení ponechána jednotná normalizace `BasicTextNormalizer`.

