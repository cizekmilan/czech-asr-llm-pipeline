# Experiment: vliv předzpracování audia

Ověřuje, zda doplnění FFmpeg filtrů do předzpracování my_asr zlepší přepis.
Základní převod (mono, 16 kHz, PCM 16 bit) zůstává ve všech variantách stejný.
Výsledky jsou popsány v kap. 7.6 diplomové práce.

| varianta | FFmpeg `-af` |
|---|---|
| none | – (jen převod) |
| loudnorm | `loudnorm=I=-16:TP=-1.5:LRA=11` |
| afftdn_loudnorm | `afftdn,loudnorm=I=-16:TP=-1.5:LRA=11` |

Datasety: CV17 test (prvních 1 000 vět) a local (183 hovorů), 3 opakování,
celkem 18 běhů asr_eval proti lokálnímu API my_asr s vypnutou cache.

## Průběh dávky

Pro každý běh skript `preproc_batch.py`:

1. zastaví worker a do nasazeného `audio_preprocessing.py` vloží filtr `-af`,
2. spustí worker a počká na `Worker started.` v jeho logu,
3. spustí asr_eval s configem `*_starnet_asr_api.yaml` (cache vypnutá, `base_url` lokální API),
4. ověří počet vzorků a nulový počet chyb a výsledek archivuje do `output/`.

Pořadí variant se v každém opakování posouvá (r1: none → loudnorm → afftdn_loudnorm,
r2: loudnorm → …), aby časový drift serveru nedopadal vždy na stejnou variantu.
Otisky ostatních souborů nasazení se ukládají na začátku a dávka skončí, pokud se
mezi spuštěními změní. Na konci se vrátí původní `audio_preprocessing.py` a worker
se uvede do stavu před dávkou. Přerušenou dávku lze spustit znovu, dokončené běhy
se přeskočí.

## Spuštění

Na serveru jako root (systemctl, zápis do `/opt/whisper`):

    ./preproc_batch.sh                                        # pouze plán
    ./preproc_batch.sh --execute --session preproc_3x_v3 --gpu 0

API klíč se bere z `STARNET_ASR_API_KEY`, jinak z `APP_API_KEY` v `/opt/whisper/.env`.
Další parametry (`--repetitions`, `--cv17-samples`, `--deploy-dir`, `--worker-unit`,
`--worker-log`, `--base-url`) viz `python preproc_batch.py --help`.

## Vyhodnocení

    python analyze.py > results.md

`analyze.py` z běhů v `output/` spočítá tabulku 13 (průměr ± výběrová SD korpusových WER, CER a
průměrného SemDist ze tří opakování) a tabulku 14 (párové srovnání každé varianty se samotnou
konverzí: pro každý vzorek průměrný počet chyb ze tří opakování, rozdíl korpusové WER/CER, 95% interval
a dvoustranná p hodnota z párového bootstrapu přes vzorky, 10 000 výběrů, seed 42). Výsledky jsou ve
`results.md`. Tabulka 13 odpovídá DP přesně; u tabulky 14 se meze intervalů a p mohou od DP lišit
v řádu setin (jiný náhodný výběr), závěry jsou shodné.

## Výstupy

`output/<session>_r<opakování>_<varianta>_<dataset>/` obsahuje běžné výstupy asr_eval
(`metrics.json`, `predictions.jsonl`, …) a navíc:

- `EXPERIMENT_COMPLETE.json` – varianta, filtr, přesný příkaz FFmpeg, SHA-256 použitého
  `audio_preprocessing.py` a ostatních souborů nasazení,
- `audio_preprocessing.py` – kopie upraveného preprocessingu, se kterým běh proběhl.

Výsledky v práci pocházejí ze session `preproc_3x_v2`. Rozpracované běhy, záloha
originálu a zámek jsou ve `work/` (mimo git).
