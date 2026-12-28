#!/bin/bash

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2025-11-27

set -e

source .env  # využiji proměnné

MODELS_DIR_HF="$MODELS_DIR/hf"
MODELS_DIR_CT2="$MODELS_DIR/ct2"


# execute function on_die() receiving signals
trap 'on_die' TERM QUIT INT

GREEN="$(tput setaf 2 2>/dev/null)"
RED="$(tput setaf 1 2>/dev/null)"
YELLOW="$(tput setaf 3 2>/dev/null)"
MAGENTA="$(tput setaf 5 2>/dev/null)"
CRESET="$(tput sgr0 2>/dev/null)"


on_die() {
  echo -e "${RED}Install script aborted!${CRESET}" >&2
  exit 1
}


check_env() {
  # kontrola proměnných prostředí (import .env)
  REQUIRED_ENV_VARS=("UPLOAD_DIR" "MODELS_DIR" "HF_TOKEN")

  for VAR_NAME in "${REQUIRED_ENV_VARS[@]}"; do
    if [ -z "${!VAR_NAME}" ]; then
      echo -e "${RED}[ERR] $VAR_NAME v .env nenalezen!${CRESET}" >&2
      exit 1
    fi
  done
}

install_system() {
  # vytvoří adresáře (pokud neexistují)
  mkdir -p "$MODELS_DIR_HF" "$MODELS_DIR_CT2" "$UPLOAD_DIR"

  apt -y install redis
  systemctl enable redis-server
  systemctl start redis-server

  apt -y install ffmpeg

  # není úplně potřeba, používám jen v testech jako cli
  apt -y install sqlite3

  # instalace Python 3.12 (pokud není v systému přítomen)
  if ! command -v python3.12 >/dev/null 2>&1; then
    echo "[INFO] Python 3.12 nebyl nalezen. Instaluji přes deadsnakes PPA..."

    add-apt-repository -y ppa:deadsnakes/ppa
    apt update
    apt -y install python3.12 python3.12-venv python3.12-dev

    echo -e "${YELLOW}[INFO] Instalace Python 3.12 dokončena.${CRESET}" >&2
  else
    echo -e "${YELLOW}[INFO] Python 3.12 je již nainstalován.${CRESET}" >&2
  fi

  # systémový Python (např. Ubuntu 24.04) nemusí mít modul venv, bez něj by vytvoření prostředí selhalo
  if ! python3.12 -c "import ensurepip" >/dev/null 2>&1; then
    apt -y install python3.12-venv
  fi
}


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

# systémové balíčky musí být nainstalované dřív, než se vytvoří venv (potřebuje python3.12)
check_env
install_system

source "$SCRIPT_DIR/_venv.sh"
ensure_venv

# aktivace prostředí
source "$PY_ENV_NAME/bin/activate"

  # případná aktualizace
  pip install --upgrade pip

  # instalace potřebných balíčků a závislostí (mj. huggingface-cli a ct2-transformers-converter použité níže)
  pip install -r requirements.txt

  # kvůli CUDA/CT2 použije cuDNN z venv místo nekompatibilních systémových knihoven
  set_libcudnn_path

  # selektivní GPU výběr
  # na whisperu 0: RTX 4000 Ada 20GB, 1: RTX 5060 Ti 16GB
  #export CUDA_VISIBLE_DEVICES=0

  # modely, které nejsou v CT2 formátu a je třeba je převést
  MODELS_HF=(
    "openai/whisper-large-v3"
    "mikr/whisper-large-v3-czech-cv13"
    "twobe3/whisper-large-v3-czech-cz-max"
  )

  # --- download HF (PyTorch) modelů ---
  for MODEL in "${MODELS_HF[@]}"; do
    HF_TARGET="$MODELS_DIR_HF/$MODEL"

    if [ -d "$HF_TARGET" ]; then
      echo -e "${YELLOW}[OK] HF model již existuje: $MODEL${CRESET}" >&2
    else
      echo -e "${YELLOW}[...] Stahuji HF model: $MODEL${CRESET}" >&2
      huggingface-cli download \
        "$MODEL" \
        --local-dir "$HF_TARGET" \
        --token "$HF_TOKEN" \
        --exclude "*.bin"  # optional
    fi
  done

  CONVERTER_DEPS_DIR="$MODELS_DIR/ct2_converter_transformers5"
  if [ ! -f "$CONVERTER_DEPS_DIR/.ready" ]; then
    echo -e "${YELLOW}[...] Připravuji izolované závislosti konvertoru (Transformers 5.17.0).${CRESET}" >&2
    mkdir -p "$CONVERTER_DEPS_DIR"
    python -m pip install --target "$CONVERTER_DEPS_DIR" "transformers==5.17.0"
    touch "$CONVERTER_DEPS_DIR/.ready"
  fi

  # --- konverze HF -> CT2 (pokud CT2 ještě neexistuje)
  for MODEL in "${MODELS_HF[@]}"; do
    HF_SOURCE="$MODELS_DIR_HF/$MODEL"
    CT2_TARGET="$MODELS_DIR_CT2/$MODEL"

    if [ -d "$CT2_TARGET" ]; then
      echo -e "${YELLOW}[OK] CT2 model již existuje: $MODEL${CRESET}" >&2
    else
      echo -e "${YELLOW}[...] Převádím do CT2: $MODEL${CRESET}" >&2
      if [ ! -f "$HF_SOURCE/preprocessor_config.json" ] && [ -f "$HF_SOURCE/processor_config.json" ]; then
        # Novější Transformers ukládá WhisperFeatureExtractor do vnořené sekce processor_config.json.
        python -c 'import json, sys; from pathlib import Path; source, destination = map(Path, sys.argv[1:]); config = json.loads(source.read_text()); feature = config["feature_extractor"]; destination.write_text(json.dumps(feature, indent=2) + "\n")' \
          "$HF_SOURCE/processor_config.json" "$HF_SOURCE/preprocessor_config.json"
      fi
      PYTHONPATH="$CONVERTER_DEPS_DIR${PYTHONPATH:+:$PYTHONPATH}" ct2-transformers-converter \
        --model "$HF_SOURCE" \
        --output_dir "$CT2_TARGET" \
        --copy_files tokenizer.json preprocessor_config.json \
        --quantization float16
    fi
  done


  # --- modely, které jsou již CT2 formátu, stačí jen stáhnout
  MODELS_CT2=(
    #"Cem13/whisper-large-v3-czech-ct2"
  )

  for MODEL in "${MODELS_CT2[@]}"; do
    CT2_DEST="$MODELS_DIR_CT2/$MODEL"

    if [ -d "$CT2_DEST" ]; then
      echo -e "${YELLOW}[OK] CT2 model již existuje: $MODEL${CRESET}" >&2
    else
      echo -e "${YELLOW}[...] Stahuji CT2 model: $MODEL${CRESET}" >&2
      huggingface-cli download \
        "$MODEL" \
        --local-dir "$CT2_DEST" \
        --token "$HF_TOKEN"
    fi
  done


# deaktivace prostředí
deactivate

echo -e "${GREEN}DONE!${CRESET}" >&2
