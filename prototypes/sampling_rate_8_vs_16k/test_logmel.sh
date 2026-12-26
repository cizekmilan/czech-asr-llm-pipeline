#!/bin/bash

#
# Uloženo/upraveno: 2026-06-13 00:49:31 +02:00
#
# Účel:
#   Spouštěcí skript pro test_logmel.py. Nad souborem sample_sr16k_20s.wav
#   provede řízené porovnání log-mel reprezentací: původní 16 kHz,
#   převzorkování na 8 kHz a následné převzorkování zpět na 16 kHz.
#
# Rozdíl oproti test_logmel2.sh:
#   Tento launcher spouští simulační/porovnávací workflow. test_logmel2.sh
#   spouští log-mel analýzu již existujících WAV souborů beze změny signálu.
#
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

    #pip install --upgrade pip

    python3 test_logmel.py sample_sr16k_20s.wav
    #../data/record01.wav

  end=$(date +%s)
  elapsed=$((end - start))
  echo "Doba běhu: $elapsed sekund"

# deaktivace prostředí
deactivate
