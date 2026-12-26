#!/bin/bash

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2026-11-14
#
# Pipeline:
#   BASE HF model + LoRA adapter -> MERGED HF model (plnohodnotný Whisper) -> CT2 model (pro faster-whisper)
#
# Kritické invarianty:
# - tokenizer.json a generation_config.json MUSÍ pocházet z BASE modelu
# - LoRA checkpoint tokenizer.json nikdy neobsahuje
# - CT2 bez správného tokenizeru tiše rozbije decoding (translate → EN)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

source "$SCRIPT_DIR/.env"  # lokální konfigurace (MODELS_DIR)

MODEL_DIR_BASE="$MODELS_DIR/openai/whisper-large-v3"          # oficiální HF base model (jediný zdroj tokenizer.json a generation_config.json)
MODEL_DIR_LORA="$MODELS_DIR/whisper-large-v3-lora/best"       # nejlepší LoRA checkpoint (adapter_model.safetensors, adapter_config.json)
MODEL_DIR_MERGED="$MODELS_DIR/whisper-large-v3-lora-merged"   # plnohodnotný sloučený HF model (váhy + config)
MODEL_DIR_CT2="$MODELS_DIR/whisper-large-v3-lora-merged_ct2"  # finální CT2 model pro faster-whisper


# execute function on_die() receiving signals
trap 'on_die' TERM QUIT INT

GREEN="$(tput setaf 2 2>/dev/null)"
RED="$(tput setaf 1 2>/dev/null)"
YELLOW="$(tput setaf 3 2>/dev/null)"
MAGENTA="$(tput setaf 5 2>/dev/null)"
CRESET="$(tput sgr0 2>/dev/null)"


on_die() {
  echo -e "${RED}Script aborted!${CRESET}" >&2
  exit 1
}


# safety checks (protože rm -rf)
for var in MODEL_DIR_BASE MODEL_DIR_LORA MODEL_DIR_MERGED MODEL_DIR_CT2; do
  if [ -z "${!var}" ]; then
    echo "ERROR: $var is empty"
    exit 1
  fi
done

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
    export CUDA_VISIBLE_DEVICES=1

    #pip install --upgrade pip


    # 1) Merge base s LoRA -> HF model
    echo -e "${YELLOW}Merging LoRA into base model...${CRESET}" >&2

    rm -rf "$MODEL_DIR_MERGED"/*
    python3 merge_lora.py \
      --base-model "$MODEL_DIR_BASE" \
      --lora-model "$MODEL_DIR_LORA" \
      --output-model "$MODEL_DIR_MERGED"

    # 2) DOPLNĚNÍ tokenizeru a generation configu z BASE modelu
    echo -e "${YELLOW}Copying tokenizer & generation config from BASE model...${CRESET}" >&2

    cp "$MODEL_DIR_BASE/tokenizer.json" "$MODEL_DIR_MERGED/"
    cp "$MODEL_DIR_BASE/generation_config.json" "$MODEL_DIR_MERGED/"

    # bez tohohle CT2 nikdy nebude správně fungovat
    for f in tokenizer.json generation_config.json; do
      if [ ! -f "$MODEL_DIR_MERGED/$f" ]; then
        echo "ERROR: $f missing in merged model"
        exit 1
      fi
    done

    # 3) konverze do CT2 pro faster-whisper
    echo -e "${YELLOW}Converting merged HF model to CT2...${CRESET}" >&2

    rm -rf "$MODEL_DIR_CT2"
    mkdir -p "$MODEL_DIR_CT2"

    ct2-transformers-converter --force \
      --model "$MODEL_DIR_MERGED" \
      --output_dir "$MODEL_DIR_CT2" \
      --copy_files \
        tokenizer.json \
        generation_config.json \
        preprocessor_config.json \
        normalizer.json

  end=$(date +%s)
  elapsed=$((end - start))

  echo "CT2 build finished in ${elapsed}s"
  echo "Output: $MODEL_DIR_CT2"

deactivate

echo -e "${GREEN}DONE!${CRESET}" >&2
