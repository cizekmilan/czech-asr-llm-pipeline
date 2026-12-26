#!/bin/bash

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2026-11-14

# Trénink modelu Whisper; trénovací skript se volí proměnnou TRAIN_SCRIPT.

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


  LOG_DIR="logs"
  mkdir -p "$LOG_DIR"
  LOGFILE="$LOG_DIR/train_$(date +%Y%m%d_%H%M%S).log"
  start=$(date +%s)

    # selektivní GPU výběr
    # na whisperu 0: RTX 4000 Ada 20GB, 1: RTX 5060 Ti 16GB
    # Rucne nastav GPU; hodnota muze byt index nebo UUID.
    export CUDA_VISIBLE_DEVICES=1

    #pip install --upgrade pip

    # zlepší práci s pamětí
    export PYTORCH_ALLOC_CONF=expandable_segments:True

    # polaris varianta používala doinstalování dataclasses
    #pip install dataclasses

    # Volba trénovacího skriptu:
    # - whisper varianta: train_lora.py
    # - polaris varianta: train_full2.py
    TRAIN_SCRIPT="train_lora.py"
    #TRAIN_SCRIPT="train_full2.py"

    # výstup logovat současně do konzole i do souboru
    python3 "$TRAIN_SCRIPT" 1> >(tee "$LOGFILE") 2> /dev/tty

  end=$(date +%s)
  elapsed=$((end - start))
  echo "Doba běhu: $elapsed sekund" 2>&1 | tee -a "$LOGFILE"

# deaktivace prostředí
deactivate
