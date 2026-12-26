#!/bin/bash

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2026-11-02

# Měření spotřeby VRAM worker procesů my_asr ve sdíleném venv benchmarků.
# Spouští se jako root na serveru s nasazeným my_asr (restart workerů přes systemctl).
# Všechny parametry se předají do vram_measure.py, např.:
#   ./vram_measure.sh --tag vram_full                  # s diarizací (run_check.py)
#   ./vram_measure.sh --mode plain --tag vram_plain    # bez diarizace (asr_eval)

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
    # zátěž spouští asr_eval (režim plain) nebo run_check.py (režim diar)
    pip install -r "$SCRIPT_DIR/../asr_eval/requirements.txt"
    pip install requests

    # uložím si aktuální verze balíčků
    pip list > "$PY_ENV_NAME/packages_$(date +'%Y%m%d_%H%M%S').txt"

    python3 vram_measure.py "$@"

  end=$(date +%s)
  elapsed=$((end - start))
  echo "Doba běhu: $elapsed sekund"

# deaktivace prostředí
deactivate
