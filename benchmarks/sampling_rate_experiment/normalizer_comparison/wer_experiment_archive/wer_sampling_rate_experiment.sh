#!/bin/bash

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2025-11-26

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1
source "$SCRIPT_DIR/../../../_venv.sh"
ensure_venv

# aktivace prostředí
source "$PY_ENV_NAME/bin/activate"

  # kvůli CUDA/CT2 použije cuDNN z venv místo nekompatibilních systémových knihoven
  set_libcudnn_path

  start=$(date +%s)

    # selektivní GPU výběr
    #export CUDA_VISIBLE_DEVICES=0
    export CUDA_VISIBLE_DEVICES=1

    pip install --upgrade pip

    pip install datasets transformers openai-whisper jiwer torchcodec librosa soundfile
    pip install "transformers==4.48.3"

    # uložím si aktuální verze balíčků
    pip list > "$PY_ENV_NAME/packages_$(date +'%Y%m%d_%H%M%S').txt"

    python3 wer_sampling_rate_experiment.py \
      --source hf \
      --streaming \
      --variants all \
      --model openai/whisper-large-v3 \
      --device 0 \
      --output-dir "wer_experiment_$(date +%y%m%d_%H%M)"

#      --max-samples 50
#      --model ./models/openai/whisper-large-v3 \

  end=$(date +%s)
  elapsed=$((end - start))
  echo "Doba běhu: $elapsed sekund"

# deaktivace prostředí
deactivate
