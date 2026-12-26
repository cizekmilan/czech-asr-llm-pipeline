#!/bin/bash

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2026-10-29

# Spuštění dávky experimentu předzpracování audia ve sdíleném venv benchmarků.
# Spouští se jako root na serveru s nasazeným my_asr. Parametry se předají
# do preproc_batch.py, např.:
#   ./preproc_batch.sh                      # pouze plán
#   ./preproc_batch.sh --execute --session preproc_3x_v3 --gpu 0

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1
source "$SCRIPT_DIR/../_venv.sh"
ensure_venv

# aktivace prostředí
source "$PY_ENV_NAME/bin/activate"

  start=$(date +%s)

    pip install --upgrade pip
    # dávka spouští asr_eval, proto jeho závislosti
    pip install -r "$SCRIPT_DIR/../asr_eval/requirements.txt"

    # uložím si aktuální verze balíčků
    pip list > "$PY_ENV_NAME/packages_$(date +'%Y%m%d_%H%M%S').txt"

    python3 preproc_batch.py "$@"

  end=$(date +%s)
  elapsed=$((end - start))
  echo "Doba běhu: $elapsed sekund"

# deaktivace prostředí
deactivate
