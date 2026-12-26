#!/bin/bash

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2026-10-29

# Spuštění kontroly diarizace ve sdíleném venv benchmarků.
# Všechny parametry se předají do run_check.py, např.:
#   ./run_check.sh --tag zkouska --max-files 5
#   ./run_check.sh --tag candidate-x --plain-predictions ../asr_eval/output/<běh>/predictions.jsonl

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

API_KEYS_FILE="$SCRIPT_DIR/../../../api_keys.sh"
# soubor s klici je volitelny; bez nej se pouziji promenne prostredi (viz README.md v koreni repa)
if [ -f "$API_KEYS_FILE" ]; then
  source "$API_KEYS_FILE"
else
  echo "Soubor s API klici nenalezen ($API_KEYS_FILE), pouziji promenne prostredi." >&2
fi

source "$SCRIPT_DIR/../_venv.sh"
ensure_venv

# aktivace prostředí
source "$PY_ENV_NAME/bin/activate"

  start=$(date +%s)

    pip install --upgrade pip
    pip install requests

    # uložím si aktuální verze balíčků
    pip list > "$PY_ENV_NAME/packages_$(date +'%Y%m%d_%H%M%S').txt"

    python3 run_check.py "$@"

  end=$(date +%s)
  elapsed=$((end - start))
  echo "Doba běhu: $elapsed sekund"

# deaktivace prostředí
deactivate
