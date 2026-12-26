#!/bin/bash

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2025-11-26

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
    pip install --upgrade transformers
    pip install librosa mistral-common

    # Výchozí varianta:
    python3 test_voxtral.py

    # Starší/alternativní varianta:
    #python3 test_voxtralr.py

  end=$(date +%s)
  elapsed=$((end - start))
  echo "Doba běhu: $elapsed sekund"

# deaktivace prostředí
deactivate
