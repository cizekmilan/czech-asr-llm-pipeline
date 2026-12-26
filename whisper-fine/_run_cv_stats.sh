#!/bin/bash

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2026-11-14

# Statistiky datasetu Common Voice 17 pro češtinu (ds_cv_stats.py).

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

API_KEYS_FILE="$SCRIPT_DIR/../../api_keys.sh"
# soubor s klici je volitelny; bez nej se pouziji promenne prostredi (viz README.md v koreni repa)
if [ -f "$API_KEYS_FILE" ]; then
  source "$API_KEYS_FILE"
else
  echo "Soubor s API klici nenalezen ($API_KEYS_FILE), pouziji promenne prostredi." >&2
fi

if [ -z "${HF_TOKEN:-}" ]; then
  echo "Chybi HF_TOKEN (nastav ho v $API_KEYS_FILE nebo v promennych prostredi)" >&2
  exit 1
fi
export HF_TOKEN

source "$SCRIPT_DIR/_venv.sh"
ensure_venv

# aktivace prostředí
source "$PY_ENV_NAME/bin/activate"

  # kvůli CUDA/CT2 použije cuDNN z venv místo nekompatibilních systémových knihoven
  set_libcudnn_path


  # selektivní GPU výběr
  # na whisperu 0: RTX 4000 Ada 20GB, 1: RTX 5060 Ti 16GB
  #export CUDA_VISIBLE_DEVICES=0

  #pip install --upgrade pip

    python3 ds_cv_stats.py fixie-ai/common_voice_17_0 --lang cs

# deaktivace prostředí
deactivate
