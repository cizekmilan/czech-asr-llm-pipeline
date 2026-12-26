#!/bin/bash

# author: Milan Cizek <cizek.milan@seznam.cz>
# rel. 2026-01-28

# Tento skript provádí kompletní nasazení devel verze projektu na produkci.
# Skript musí být spuštěn jako root (kvůli useradd, /etc/systemd, logrotate).
# Zahrnuje zejména:
# - vytvoření systémového uživatele a adresářové struktury
# - nahrání aplikačních souborů, konfigurace a ML modelů
# - vytvoření a správu Python virtuálního prostředí (klasické venv, nikoli uv)
# - instalaci závislostí dle requirements.txt
# - nastavení oprávnění a vlastnictví souborů
# - vyčištění a rotaci logů
# - instalaci, povolení a restart systemd služeb (API + worker)

set -e

PROJECT_NAME="whisper"
BASE_DIR="/opt/$PROJECT_NAME"
PY_ENV_NAME=".venv"
LOG_DIR="/var/log/whisper"
USER="whisper"
GROUP="whisper"
API_SERVICE="$PROJECT_NAME-api.service"
WORKER_TEMPLATE="$PROJECT_NAME-worker@.service"
WORKER_GLOB="$PROJECT_NAME-worker@*.service"
WORKER_COUNT=1


# execute function on_die() receiving signals
trap 'on_die' TERM QUIT INT

GREEN="$(tput setaf 2 2>/dev/null)"
RED="$(tput setaf 1 2>/dev/null)"
YELLOW="$(tput setaf 3 2>/dev/null)"
MAGENTA="$(tput setaf 5 2>/dev/null)"
CRESET="$(tput sgr0 2>/dev/null)"


on_die() {
  echo -e "${RED}Deploy script aborted!${CRESET}" >&2
  exit 1
}


create_user() {
  echo -e "${YELLOW}[DEPLOY] Creating user $USER...${CRESET}" >&2
  if id "$USER" >/dev/null 2>&1; then
    echo "[INFO] User $USER already exists, skipping creation."
  else
    useradd \
      --system \
      --home "$BASE_DIR" \
      --create-home \
      --shell "/usr/sbin/nologin" \
      --skel /dev/null \
      "$USER"
  fi
}

create_dirs() {
  echo -e "${YELLOW}[DEPLOY] Preparing directories...${CRESET}" >&2
  mkdir -p "$BASE_DIR"
  mkdir -p "$BASE_DIR/uploads"
  mkdir -p "$LOG_DIR"
  ln -sfn "$LOG_DIR" "$BASE_DIR/log"
}

copy_files() {
  echo -e "${YELLOW}[DEPLOY] Copying project files...${CRESET}" >&2
  cp -f .env-prod "$BASE_DIR/.env"
  cp ../*.py "$BASE_DIR/"
  cp ../requirements.txt "$BASE_DIR/"
}

copy_models() {
  echo -e "${YELLOW}[DEPLOY] Copying models...${CRESET}" >&2
  MODELS_DIR="$BASE_DIR/models"

  # cp -r ../models/ "$MODELS_DIR/"
  # kopíruje jen změny a maže soubory, které už ve zdroji nejsou
  rsync -a --delete --info=progress2 ../models/ "$MODELS_DIR/"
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

create_venv() {
  echo -e "${YELLOW}[DEPLOY] Creating venv (if missing)...${CRESET}" >&2

  # mc-safe (syntax highlighting), i když trochu delší
  SCRIPT_DIR=$(dirname "$0")
  SCRIPT_DIR=$(cd "$SCRIPT_DIR" && pwd)
  cd "$BASE_DIR"

  # Zabraňuje pokusům o hardlinkování při práci s nástrojem uv (např. při instalaci balíčků),
  # které často selhávají, pokud cache a virtuální prostředí leží na různých filesystémech.
  # Nastaví režim kopírování jako výchozí a potlačí tím warningy o "Failed to hardlink files".
  export UV_LINK_MODE=copy

  # kontrola, jestli venv prostředí existuje a jestli je platné (nebylo přesunuto do jiného umístění)
  if [ -d "$PY_ENV_NAME" ]; then
      if [ -f "$PY_ENV_NAME/bin/activate" ]; then

          # testuje, zda activate funguje tím, že ho spustí v subshellu (abych si nepřepsal proměnné - PATH aj.)
          # funguje univerzálně ('python -m venv', 'uv venv' a 'uv python install')
          VENV_PATH=$( bash -c "source '$PY_ENV_NAME/bin/activate' >/dev/null 2>&1 && echo \"\$VIRTUAL_ENV\"" )

          if [ -z "$VENV_PATH" ] || [ ! -d "$VENV_PATH" ]; then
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
      # uv nevytváří klasické Python venv – používá vlastní interní runtime v ~/.local/share/uv/python/..., který má prioritu v PATH i sys.path.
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

  # aktivace prostředí
  source "./$PY_ENV_NAME/bin/activate"

    # případná aktualizace
    pip install --upgrade pip

    # instalace potřebných balíčků a závislostí
    pip install -r requirements.txt

    # po aktivaci prostředí upřednostní cuDNN z venv před systémovými knihovnami
    #set_libcudnn_path

  # deaktivace prostředí
  deactivate

  cd "$SCRIPT_DIR"
}

set_owner() {
  echo -e "${YELLOW}[DEPLOY] Set owner $USER:$GROUP for files...${CRESET}" >&2
  chown -R $USER:$GROUP "$BASE_DIR"
  chown -R $USER:$GROUP "$LOG_DIR"
}

clean_logs() {
  echo -e "${YELLOW}[DEPLOY] Cleaning logs in $LOG_DIR...${CRESET}" >&2
  if [ -n "$LOG_DIR" ] && [ -d "$LOG_DIR" ]; then
    find "$LOG_DIR" -mindepth 1 -delete
  else
    echo "LOG_DIR is not a directory or not set: '$LOG_DIR'"
    exit 1
  fi
}

rotate_logs() {
  echo -e "${YELLOW}[DEPLOY] Setting up log rotation...${CRESET}" >&2
  cp -f "./logrotate.d/$PROJECT_NAME" /etc/logrotate.d/
}

remove_systemd_services() {
  echo -e "${YELLOW}[DEPLOY] Removing systemd services...${CRESET}" >&2

  # API
  systemctl stop "$API_SERVICE" 2>/dev/null || true
  systemctl disable "$API_SERVICE" 2>/dev/null || true
  rm -f "/etc/systemd/system/$API_SERVICE"

  # všechny existující workery pryč
  systemctl stop "$WORKER_GLOB" 2>/dev/null || true

  systemctl list-unit-files "$WORKER_GLOB" --no-legend 2>/dev/null | \
    awk '{print $1}' | \
    xargs -r systemctl disable

  rm -f "/etc/systemd/system/$WORKER_GLOB"
  rm -f "/etc/systemd/system/$PROJECT_NAME-worker.service"

  systemctl daemon-reload
}

create_systemd_services() {
  echo -e "${YELLOW}[DEPLOY] Installing systemd services (clean)...${CRESET}" >&2

  # odebrat všechny unit (včetně worker šablony a API)
  remove_systemd_services

  # nové unit soubory
  cp -f "./$API_SERVICE" /etc/systemd/system/
  cp -f "./$WORKER_TEMPLATE" /etc/systemd/system/

  systemctl daemon-reload

  # enable API & workers
  systemctl enable "$API_SERVICE"
  for i in $(seq 1 "$WORKER_COUNT"); do
    systemctl enable "whisper-worker@$i"
  done

  # start API & workers
  systemctl restart "$API_SERVICE" || systemctl start "$API_SERVICE"
  for i in $(seq 1 "$WORKER_COUNT"); do
    systemctl restart "whisper-worker@$i" || systemctl start "whisper-worker@$i"
  done
}

check_service_active() {
  local service="$1"
  local timeout=10

  # group check (whisper-worker@*)
  if [[ "$service" == *"@"*"*"* ]]; then
    for ((i=1; i<=timeout; i++)); do
      running=$(systemctl list-units "$service" --state=running --no-legend --no-pager | wc -l)

      if (( running > 0 )); then
        echo -e "${GREEN}$running services matching '$service' are running.${CRESET}\n" >&2
        return 0
      fi
      sleep 1
    done

    systemctl list-units "$service" --no-pager
    echo -e "${RED}No services matching '$service' are running!${CRESET}\n" >&2
    exit 1
  fi

  # single service check
  systemctl --no-pager --full status "$service"

  for ((i=1; i<=timeout; i++)); do
    if systemctl is-active --quiet "$service"; then
      echo -e "${GREEN}$service service is running.${CRESET}\n" >&2
      return 0
    fi
    sleep 1
  done

  systemctl --no-pager --full status "$service"
  echo -e "${RED}$service service failed to start!${CRESET}\n" >&2
  exit 1
}


create_user
create_dirs
copy_files
copy_models
create_venv
set_owner
clean_logs
rotate_logs
create_systemd_services

check_service_active "$API_SERVICE"
check_service_active "$WORKER_GLOB"

echo -e "${GREEN}[DEPLOY] DONE!${CRESET}" >&2
