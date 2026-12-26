#!/bin/bash

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2025-11-26

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1
source "$SCRIPT_DIR/_venv.sh"
ensure_venv

# aktivace prostředí
source "$PY_ENV_NAME/bin/activate"

  # kvůli CUDA/CT2 použije cuDNN z venv místo nekompatibilních systémových knihoven
  set_libcudnn_path


  start=$(date +%s)

    # Výchozí GPU je 0; hodnotu lze přepsat proměnnou CUDA_VISIBLE_DEVICES.
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

    #pip install --upgrade pip


    #HTTP_PROXY= HTTPS_PROXY= ALL_PROXY= NO_PROXY=asr-server.example.com \
    python3 worker.py

  end=$(date +%s)
  elapsed=$((end - start))
  echo "Doba běhu: $elapsed sekund"

# deaktivace prostředí
deactivate
