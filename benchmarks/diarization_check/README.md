# Diarization check

Ověření, že režim diarizace služby my_asr funguje podle očekávání. Nejde o měření
kvality (diarizované reference nemáme), ale o kontroly konzistence výstupu
a výběr hovorů k ručnímu poslechu. Testuje se na lokálním datasetu telefonních
hovorů (`../asr_eval/data/local/raw`), výchozí `num_speakers=2`.

## Spuštění

Z adresáře `benchmarks/diarization_check` přes wrapper, který stejně jako
`asr_eval/run.sh` načte `api_keys.sh`, připraví sdílené venv benchmarků
a všechny parametry předá do `run_check.py`:

    ./run_check.sh --tag <označení> \
        --plain-predictions ../asr_eval/output/<běh>_local_starnet_asr_api/predictions.jsonl

Přímé spuštění (stačí `requests` a `STARNET_ASR_API_KEY` v prostředí):

    python run_check.py --tag <označení>

- `--tag` – označení běhu (tag/commit kandidáta), je součástí názvu adresáře,
- `--plain-predictions` – volitelné; výstup asr_eval bez diarizace pro porovnání textu,
- `--num-speakers 0` – automatický odhad počtu mluvčích,
- `--max-files N` – zkušební běh,
- `--resume output/<běh>` – pokračování přerušeného běhu.

Výsledky jsou v `output/<datum>_<tag>/`:

- `run.json` – parametry běhu, verze API, commit klienta, prahy,
- `results.jsonl` – odpověď API (text, speaker_turns) a výsledek kontrol pro každý hovor,
- `summary.md`, `summary.json` – souhrn,
- `report.html` – poslechový náhled; klik na promluvu přehraje nahrávku od jejího začátku.
  Audio se načítá relativní cestou z `../asr_eval/data/local/raw`, report se proto
  otevírá z checkoutu repozitáře s daty.

Porovnání dvou běhů (uloží i `compare_<A>.md` do adresáře B):

    python compare.py output/<běh A> output/<běh B>

Report lze přegenerovat: `python summarize.py output/<běh>`.

## Kontroly (musí projít)

| kontrola | význam |
|---|---|
| has_speaker_turns | API vrátilo `speaker_turns` |
| format_lines | každý řádek `transcription_text` má tvar `[SPEAKER_xx] text` |
| lines_match_turns | řádky textu odpovídají `speaker_turns` (mluvčí i text) |
| speaker_count_ok | nejvýše `num_speakers` mluvčích |
| labels_sequential | označení SPEAKER_00, 01… podle prvního výskytu |
| no_empty_turns | žádná promluva bez slov |
| adjacent_speakers_differ | sousední promluvy mají různé mluvčí (sloučení funguje) |
| times_valid | časy jsou neklesající a v rozsahu délky nahrávky |

## Příznaky k poslechu (nejsou chybou)

| příznak | výchozí práh |
|---|---|
| single_speaker | v hovoru jen jeden mluvčí |
| minor_speaker_share | méně mluvící účastník má < 5 % slov |
| high_switch_rate | > 20 střídání mluvčích za minutu |
| long_turn | promluva delší než 120 s |
| plain_mismatch | shoda slov s během bez diarizace < 0,90 |
| empty_transcript | prázdný přepis |

Prahy lze změnit parametry `--th-*` (např. `--th-minor-share 0.1`).

Při ručním poslechu projít označené hovory a několik náhodných: kdo mluví
na začátku, krátké reakce („mhm“, „ano“) a slova na hranicích promluv.

## Testy

    python -m unittest tests.test_checks

## Měření spotřeby VRAM

`vram_measure.py` měří paměť GPU obsazenou worker procesy my_asr během plného
běhu nad lokálními hovory. asr_eval měří prostředky jen na straně klienta, proto
se měří přímo na serveru (nvidia-smi po 1 s pro každý proces). Spouští se jako
root na serveru s nasazeným my_asr přes wrapper (restart workerů přes systemctl):

    ./vram_measure.sh --tag vram_full                  # s diarizací (zátěž = run_check.py)
    ./vram_measure.sh --mode plain --tag vram_plain    # bez diarizace (zátěž = asr_eval)

Postup: restart workerů, 180 s na načtení modelů, 60 s klidového stavu, zátěž,
vyhodnocení. Režim `plain` spouští `asr_eval` s kopií
`configs/local_starnet_asr_api.yaml` (vlastní `run.name` a výstup v adresáři
měření), aby se nedotkl výsledků benchmarku. Parametry `--no-restart`,
`--warmup`, `--idle`, `--config`, `--max-files`.

Výsledky jsou v `output/<datum>_<tag>/`:

- `summary.txt` – klidový stav po načtení modelů (medián) a maximum pro každý worker, maximum obsazení každé GPU,
- `workers.txt` – PID -> systemd jednotka,
- `gpu_apps.csv`, `gpu_total.csv` – průběh obsazení paměti procesů a celých GPU,
- `idle_end.txt` – konec klidového stavu (unix čas), `run.log` – výpis běhu,
- režim `plain`: `config_plain.yaml` a výstup asr_eval v `asr_eval/`; v režimu `diar` zapisuje kontrola diarizace
  do vlastního adresáře `output/<datum>_<tag>/` vedle adresáře měření (kvůli relativním cestám v report.html).

Naměřené hodnoty (jeden worker na GPU 16 GB, 183 hovorů):

| běh | po načtení modelů | maximum |
|---|---|---|
| `20261101_141456_vram_full` (s diarizací; kontrola v `20261101_141858_vram_full`) | 8 628 MiB | 10 932 MiB |
| `20261102_035625_vram_plain3` (bez diarizace) | 8 628 MiB | 8 866 MiB |

Diarizace (pyannote) tedy zvyšuje maximum přibližně o 2 GiB. Oba běhy proběhly
starší verzí skriptu (bash), postup měření byl stejný. U běhu bez diarizace je uložen
jen výstup měření; dílčí výstup asr_eval není součástí (dopočet SemDist po inferenci
selhal na nedostatku paměti na GPU s LLM, měření to neovlivnilo).
