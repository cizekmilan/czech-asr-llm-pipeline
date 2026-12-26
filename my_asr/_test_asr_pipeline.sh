#!/bin/bash

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2026-11-16

# Rychlý test ASR pipeline nad demo nahrávkou (asr_pipeline.py), bez API a workeru.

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

    # selektivní GPU výběr
    # na whisperu 0: RTX 4000 Ada 20GB, 1: RTX 5060 Ti 16GB
    # Rucne nastav GPU; hodnota muze byt index nebo UUID.
    export CUDA_VISIBLE_DEVICES=0

    #pip install --upgrade pip
    #pip install -r requirements.txt


    # demo nahrávka převedená na 16 kHz mono do dočasného souboru
    AUDIO_FILE="scripts/demo_data/record01.wav"
    AUDIO_FILE_16KHZ="$(mktemp --suffix=_16khz.wav)"
    trap 'rm -f "$AUDIO_FILE_16KHZ"' EXIT

    ffmpeg -hide_banner -loglevel error -y       -i "$AUDIO_FILE"       -ar 16000 -ac 1 -c:a pcm_s16le       "$AUDIO_FILE_16KHZ" || exit 1

    echo "Audio converted to 16 kHz: $AUDIO_FILE_16KHZ"
    python3 asr_pipeline.py "$AUDIO_FILE_16KHZ"

  end=$(date +%s)
  elapsed=$((end - start))
  echo "Doba běhu: $elapsed sekund"

# deaktivace prostředí
deactivate
