#!/bin/bash

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2025-11-27

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1
source "$SCRIPT_DIR/../_venv.sh"
ensure_venv


# aktivace prostředí
source "$PY_ENV_NAME/bin/activate"

# kvůli CUDA/CT2 použije cuDNN z venv místo nekompatibilních systémových knihoven
  set_libcudnn_path

  pip install --upgrade pip
  pip install openai elevenlabs google-cloud-speech mistralai

  # pro evaluaci
  pip install openai jiwer numpy openai-whisper scikit-learn sentence-transformers

  start=$(date +%s)

    # selektivní GPU výběr
    # na whisperu 0: RTX 5060 Ti 16GB, 1: RTX 4000 Ada 20GB
    # Rucne nastav GPU; hodnota muze byt index nebo UUID.
    export CUDA_VISIBLE_DEVICES=1

    python3 cloud_transcript_test.py

    #python3 cloud_evaluate.py

  end=$(date +%s)
  elapsed=$((end - start))
  echo "Doba běhu: $elapsed sekund"

# deaktivace prostředí
deactivate
