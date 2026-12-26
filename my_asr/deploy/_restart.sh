#!/bin/bash

# author: Milan Cizek <cizek.milan@seznam.cz>
# rel. 2026-01-28

# Tento skript provádí restart Whisper služeb na produkci.
# Slouží pro rychlé nasazení aktualizovaných souborů (ne plný deploy s .venv, modely apod.).

set -e

PROJECT_NAME="whisper"
BASE_DIR="/opt/$PROJECT_NAME"
LOG_DIR="/var/log/$PROJECT_NAME"
USER="$PROJECT_NAME"
GROUP="$PROJECT_NAME"
API_SERVICE="$PROJECT_NAME-api.service"
WORKER_GLOB="$PROJECT_NAME-worker@*.service"


GREEN="$(tput setaf 2 2>/dev/null)"
RED="$(tput setaf 1 2>/dev/null)"
YELLOW="$(tput setaf 3 2>/dev/null)"
MAGENTA="$(tput setaf 5 2>/dev/null)"
CRESET="$(tput sgr0 2>/dev/null)"


set_owner() {
  echo -e "${YELLOW}[DEPLOY] Setting owner $USER:$GROUP...${CRESET}" >&2
  chown -R "$USER:$GROUP" "$BASE_DIR"
}


restart_systemd_services() {
  echo -e "${YELLOW}[DEPLOY] Restarting systemd services...${CRESET}" >&2

  # API
  systemctl restart "$API_SERVICE" || systemctl start "$API_SERVICE"

  # všechny existující workery
  systemctl restart "$WORKER_GLOB" 2>/dev/null || true

  # fallback – pokud žádný worker neběží (např. po rebootu)
  if ! systemctl list-units "$WORKER_GLOB" --state=running --no-legend --no-pager | grep -q .; then
    echo -e "${YELLOW}[DEPLOY] No running workers detected, starting enabled workers...${CRESET}" >&2
    systemctl start "$WORKER_GLOB" 2>/dev/null || true
  fi
}


set_owner
restart_systemd_services

echo -e "${GREEN}[DEPLOY] DONE!${CRESET}" >&2
