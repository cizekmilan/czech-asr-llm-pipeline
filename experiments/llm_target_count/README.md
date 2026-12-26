# Počet cílových segmentů na jedno volání LLM

Experiment z 24. 10. 2026 ověřuje, zda snížení počtu cílových segmentů v jednom
volání LLM refineru (20 → 15 → 10) zlepší úplnost odpovědí. Postup, výsledky
a závěr jsou v `llm-target-count-20261024.md`.

## Soubory

- `llm_target_count_experiment.py` – reprodukční skript (verze, se kterou experiment proběhl),
- `llm_target_count_experiment.sh` – wrapper ve sdíleném venv složky `experiments`,
- `llm_target_count_20261024.jsonl` – jednotlivá volání (počty tokenů, doba, chybějící ID);
  neobsahuje texty přepisů,
- `llm_target_count_20261024_invalid_config.jsonl` – první neplatné spuštění
  (chybný název modelu), do vyhodnocení nezahrnuto.

## Spuštění

Na serveru s nasazeným my_asr, z této složky:

    ./llm_target_count_experiment.sh

Skript čte model a endpoint LLM z `/opt/whisper/.env` a importuje funkce
z `my_asr/llm_refiner.py` (wrapper nastaví `PYTHONPATH`). Vstupní JSON okna
bere ze zálohy worker logu `runtime_logs_before_llm_retry_deploy_20261024/worker-1.log`,
která obsahuje přepisy hovorů, a proto není součástí repozitáře. Výstupní
soubor se nepřepisuje (otevírá se v režimu `x`).

Experiment proběhl s verzí refineru z 24. 10. 2026 a s `temperature=0.1`;
pozdější verze my_asr používá `temperature=0` a rozhraní funkcí refineru
se mohlo změnit.
