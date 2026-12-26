# DP Whisper – praktická část

Repozitář obsahuje kód, konfigurace, experimentální skripty a vybrané výsledky praktické části diplomové práce zaměřené na ASR. Opakovatelná měření patří do `benchmarks/`, jednorázové pokusy a diagnostika do `experiments/` nebo `prototypes/`.

## Hlavní části

- `benchmarks/` – reprodukovatelné benchmarky a jejich výstupy. `asr_eval/` obsahuje obecný rámec pro hodnocení lokálních i cloudových ASR modelů.
- `whisper-fine/` – fine-tuning Whisperu (LoRA i full fine-tuning), evaluace, logy a převody modelů.
- `my_asr/` – vlastní ASR API, pipeline, worker, deployment a testy.
- `experiments/` – experimenty a ověřování modelů či knihoven.
- `prototypes/` – starší nebo pomocné prototypy, například testy vlivu vzorkovací frekvence a cloudových služeb.
- `docs/` – doplňkové podklady: úplné výsledky benchmarku (`vysledky_benchmarku.xlsx`) a pravidla pro tvorbu referenčních přepisů vlastního datasetu (`pravidla_prepisu.pdf`). Diplomové práci odpovídá první list `benchmarks (final-FILTERED)`; list `benchmarks (final)` obsahuje i modely přidané až po jejím uzavření.

Podrobnější informace jsou v [my_asr/README.md](my_asr/README.md) a [benchmarks/asr_eval/README.md](benchmarks/asr_eval/README.md).

## Přístupové údaje (`api_keys.sh`)

API klíče a tokeny nejsou v repozitáři ani v konfiguracích. Shellové spouštěče (`benchmarks/asr_eval/run.sh`,
`benchmarks/diarization_check/*.sh` a skripty `whisper-fine/_*.sh`) načítají volitelný soubor `api_keys.sh`
uložený o úroveň výše než kořen repozitáře, tedy mimo Git (na pracovním stroji `DP2026/api_keys.sh`):

```text
DP2026/
├── api_keys.sh                  ← přístupové údaje (mimo Git)
└── diplomka-prakticka-cast/     ← kořen repozitáře
```

Pokud soubor neexistuje, skripty pokračují a použijí proměnné prostředí, které si nastavíš sám (např. `export HF_TOKEN=...`).
Stačí nastavit jen klíče ke službám, které skutečně spouštíš. Skripty ve `whisper-fine/` vyžadují `HF_TOKEN`
a bez něj skončí chybou. Ukázka obsahu souboru:

```bash
# API klíče pro benchmarky a trénink (soubor mimo Git)

# cloudové ASR služby (jen pro benchmark cloudových služeb v asr_eval)
export OPENAI_API_KEY="..."
export ELEVENLABS_API_KEY="..."
export MISTRAL_API_KEY="..."
export GOOGLE_APPLICATION_CREDENTIALS="../../../service-account.json"

# Hugging Face – stahování modelů (pyannote speaker-diarization, whisper-large-v3 aj.)
export HF_TOKEN="hf_..."

# vlastní služba my_asr (benchmark a kontrola diarizace přes REST API)
export STARNET_ASR_API_KEY="..."
```

Relativní cesta ke klíči služby Google se vyhodnocuje vůči `benchmarks/asr_eval/` (`run.sh` se do ní přepne),
takže `../../../` ukazuje na soubor uložený vedle `api_keys.sh`. Soubor chraň právy `chmod 600 api_keys.sh`. Konfigurace služby `my_asr`
(např. klíč k jazykovému modelu) se nastavuje zvlášť v `my_asr/.env`, viz [my_asr/README.md](my_asr/README.md).

## Společné modely a prostředí

Modely nejsou součástí repozitáře. Na pracovním stroji jsou uloženy ve společném adresáři:

```text
DP2026/models/
```

Tento adresář je společný pro benchmarkované modely, fine-tuning i `my_asr`. Lokálně se nepřidává do gitu; při použití jiné pracovní cesty je třeba nastavit odpovídající cestu v konfiguraci nebo runneru.

Každá hlavní část má vlastní `_venv.sh`, který vytváří a kontroluje společné prostředí `.venv/`:

- `benchmarks/.venv/`
- `experiments/.venv/`
- `whisper-fine/.venv/`
- `my_asr/.venv/`

Podadresáře používají nejbližší nadřazené prostředí přes `source` příslušného `_venv.sh`. Produkční deployment v `my_asr/deploy/` vytváří prostředí v cílové instalační cestě.

## Benchmarky a archivované výsledky

Konkrétní benchmark obvykle obsahuje runner, hlavní skript, konfiguraci a adresář `output/` s výsledky. Experiment vlivu vzorkovací frekvence je v `benchmarks/sampling_rate_experiment/`.

Diagnostický projekt `normalizer_comparison/` v tomto benchmarku dokumentuje porovnání Whisperova `BasicTextNormalizer` s vlastním normalizérem. Archiv `normalizer_comparison/wer_experiment_archive/` obsahuje oba kompletní běhy na 9 067 českých vzorcích Common Voice 17 a jejich souhrny. Výsledky byly shodné; rozdíl WER byl následně vysvětlen rozdílnými verzemi knihovny `transformers`.

Modely, virtuální prostředí, lokální tajné údaje a dočasná data patří mimo repozitář. Před sdílením je nutné ověřit, že v historii ani v pracovním stromu nejsou API klíče, tokeny nebo jiné citlivé údaje.
