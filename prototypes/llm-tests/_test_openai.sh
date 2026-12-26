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

  # selektivní GPU výběr
  # na whisperu 0: RTX 4000 Ada 20GB, 1: RTX 5060 Ti 16GB
  #export CUDA_VISIBLE_DEVICES=0

  #pip install --upgrade pip


  python3 llm_test_openai_determinism.py
  #python3 llm_test_large_customer.py

# deaktivace prostředí
deactivate
