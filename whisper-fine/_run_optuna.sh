#!/bin/bash

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2026-11-14

# Hledání hyperparametrů LoRA pomocí knihovny Optuna (experiments/009_optuna-large-v3-lora/tune_optuna.py).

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

  # skript experimentu 009 (hledání hyperparametrů LoRA)
  OPTUNA_SCRIPT="experiments/009_optuna-large-v3-lora/tune_optuna.py"
  if [ ! -f "$OPTUNA_SCRIPT" ]; then
    echo "Chybi skript $OPTUNA_SCRIPT" >&2
    exit 1
  fi

  LOG_DIR="logs"
  mkdir -p "$LOG_DIR"
  LOGFILE="$LOG_DIR/optuna_$(date +%Y%m%d_%H%M%S).log"

  start=$(date +%s)

    # selektivní GPU výběr
    # na whisperu 0: RTX 4000 Ada 20GB, 1: RTX 5060 Ti 16GB
    # Rucne nastav GPU; hodnota muze byt index nebo UUID.
    export CUDA_VISIBLE_DEVICES=1

    #pip install --upgrade pip

    # zlepší práci s pamětí
    export PYTORCH_ALLOC_CONF=expandable_segments:True

    # výstup logovat současně do konzole i do souboru
    python3 "$OPTUNA_SCRIPT" 1> >(tee "$LOGFILE") 2> /dev/tty

  end=$(date +%s)
  elapsed=$((end - start))
  echo "Doba běhu: $elapsed sekund" 2>&1 | tee -a "$LOGFILE"

# deaktivace prostředí
deactivate
