#!/bin/bash

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2026-06-04

_VENV_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY_ENV_NAME="${PY_ENV_NAME:-$_VENV_SCRIPT_DIR/.venv}"

ensure_venv() {
  # Zabraňuje pokusům o hardlinkování při práci s nástrojem uv (např. při instalaci balíčků),
  # které často selhávají, pokud cache a virtuální prostředí leží na různých filesystémech.
  # Nastaví režim kopírování jako výchozí a potlačí tím warningy o "Failed to hardlink files".
  export UV_LINK_MODE=copy

  # kontrola, jestli venv prostředí existuje a jestli je platné (nebylo přesunuto do jiného umístění)
  if [ -d "$PY_ENV_NAME" ]; then
      if [ -f "$PY_ENV_NAME/bin/activate" ]; then

          # testuje, zda activate funguje tím, že ho spustí v subshellu (abych si nepřepsal proměnné - PATH aj.)
          # funguje univerzálně ('python -m venv', 'uv venv' a 'uv python install')
          EXPECTED_VENV_PATH=$(realpath "$PY_ENV_NAME")

          VENV_PATH=$( bash -c "source '$PY_ENV_NAME/bin/activate' >/dev/null 2>&1 && echo \"\$VIRTUAL_ENV\"" )
          CURRENT_VENV_PATH=$(realpath "$VENV_PATH" 2>/dev/null || true)

          if [ -z "$VENV_PATH" ] || [ ! -d "$VENV_PATH" ] || [ "$CURRENT_VENV_PATH" != "$EXPECTED_VENV_PATH" ]; then
              echo "Prostředí je neplatné (špatné cesty v activate nebo přesunuté). Mažu..."
              # odstraním a později se vytvoří znovu
              rm -rf "$PY_ENV_NAME"
          else
              # prostředí je konzistentní, žádná akce
              :
          fi
      else
          echo "Soubor activate nenalezen, prostředí není konzistentní. Vytvářím znovu..."
          rm -rf "$PY_ENV_NAME"
      fi
  fi

  # pokud virtuální prostředí neexistuje, vytvoř ho
  if [ ! -d "$PY_ENV_NAME" ]; then
      # POZOR: uv venv zde nepoužívat!
      # uv nevytváří klasické Python venv - používá vlastní interní runtime v ~/.local/share/uv/python/..., který má prioritu v PATH i sys.path.
      # Dochází pak k míchání modulů mezi uv Pythonem a skutečným venv:
      #  - torch se načítá z uv runtime a ztrácí CUDA podporu
      #  - faster-whisper se importuje v jiné verzi než je nainstalovaná
      #  - WhisperX pak padá na nekompatibilitě API
      # Pro ML projekty (torch, CTranslate2, CUDA, WhisperX) je nutné použít klasické venv přes: python3.12 -m venv <dir>.

      #uv venv --python 3.12 "$PY_ENV_NAME" --seed
      python3.12 -m venv "$PY_ENV_NAME"
  else
      echo "Virtuální prostředí $PY_ENV_NAME již existuje, přeskočeno vytvoření."
  fi
}

set_libcudnn_path() {
  # CTranslate2 je velmi citlivý na správné/odpovídající verze knihoven libcudnn;
  # často nastává konflikt se systémovými knihovnami (instalované s CUDA nebo přes apt), což často vede
  # k pádům na seg. fault; proto využívám cudnn z mého .venv, instalované jako závislost PyTorch/CT2

  # najdu adresář, který obsahuje libcudnn*.so (typicky lib/python3.12/site-packages/nvidia/cudnn/lib)
  CUDNN_PATH=$(find "$VIRTUAL_ENV" -type f -name "libcudnn.so*" -printf '%h\n' | head -n 1)

  if [ -z "$CUDNN_PATH" ]; then
    echo "cuDNN not found in $PY_ENV_NAME!"
  else
    echo "cuDNN libraries loaded from: $CUDNN_PATH"
    export LD_LIBRARY_PATH="$CUDNN_PATH:$LD_LIBRARY_PATH"
  fi
}
