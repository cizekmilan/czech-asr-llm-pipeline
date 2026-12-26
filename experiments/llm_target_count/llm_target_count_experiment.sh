#!/bin/bash

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2026-11-02

# Experiment s počtem cílových segmentů na jedno volání LLM refineru (20 / 15 / 10).
# Spouští se na serveru s nasazeným my_asr: model a endpoint LLM se čtou
# z /opt/whisper/.env, funkce refineru se importují z ../../my_asr/llm_refiner.py.
# Vstupem jsou JSON vstupy prvních LLM oken ze zálohy worker logu
# (runtime_logs_before_llm_retry_deploy_20261024/worker-1.log v této složce),
# která obsahuje přepisy hovorů, a proto není součástí repozitáře.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1
source "$SCRIPT_DIR/../_venv.sh"
ensure_venv

# aktivace prostředí
source "$PY_ENV_NAME/bin/activate"

  start=$(date +%s)

    pip install --upgrade pip
    # refiner potřebuje pouze klienta OpenAI API a načítání .env
    pip install openai python-dotenv

    # uložím si aktuální verze balíčků
    pip list > "$PY_ENV_NAME/packages_$(date +'%Y%m%d_%H%M%S').txt"

    export PYTHONPATH="$SCRIPT_DIR/../../my_asr${PYTHONPATH:+:$PYTHONPATH}"
    python3 llm_target_count_experiment.py

  end=$(date +%s)
  elapsed=$((end - start))
  echo "Doba běhu: $elapsed sekund"

# deaktivace prostředí
deactivate
