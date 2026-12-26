#!/bin/bash

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2026-06-04

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1
source "$SCRIPT_DIR/../_venv.sh"
ensure_venv

# aktivace prostředí
source "$PY_ENV_NAME/bin/activate"

  # kvůli CUDA/CT2 použije cuDNN z venv místo nekompatibilních systémových knihoven
  set_libcudnn_path

  start=$(date +%s)

    # selektivní GPU výběr
    # na whisperu 0: RTX 4000 Ada 20GB, 1: RTX 5060 Ti 16GB
    # Rucne nastav GPU; hodnota muze byt index nebo UUID.
    export CUDA_VISIBLE_DEVICES=1

    pip install --upgrade pip
    pip install datasets librosa soundfile jiwer transformers
    # torch instaluj cíleně podle CUDA na daném stroji, pokud ještě není v prostředí
    #pip install torch

    # uložím si aktuální verze balíčků
    pip list > "$PY_ENV_NAME/packages_$(date +'%Y%m%d_%H%M%S').txt"

    MODEL_PATH="${MODEL_PATH:-openai/whisper-large-v3}"
    OUTPUT_DIR="output"

    python3 wer_sampling_rate_experiment.py \
      --source hf \
      --streaming \
      --variants all \
      --model "$MODEL_PATH" \
      --device 0 \
      --output-dir "$OUTPUT_DIR"

  end=$(date +%s)
  elapsed=$((end - start))
  echo "Doba běhu: $elapsed sekund"

# deaktivace prostředí
deactivate
