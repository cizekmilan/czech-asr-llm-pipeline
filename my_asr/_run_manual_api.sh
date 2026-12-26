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

  # selektivní GPU výběr
  # na whisperu 0: RTX 4000 Ada 20GB, 1: RTX 5060 Ti 16GB
  #export CUDA_VISIBLE_DEVICES=0

  # případná aktualizace
  pip install --upgrade pip

  # instalace potřebných balíčků a závislostí
  pip install -r requirements.txt

  # uložím si aktuální verze balíčků
  pip list > "$PY_ENV_NAME/packages_$(date +'%Y%m%d_%H%M%S').txt"

  python3 api.py

  #HTTP_PROXY= HTTPS_PROXY= ALL_PROXY= NO_PROXY=asr-server.example.com \
  #python3 worker.py

# deaktivace prostředí
deactivate
