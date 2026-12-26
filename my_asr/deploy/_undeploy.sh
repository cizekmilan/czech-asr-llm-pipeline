#!/bin/bash

# author: Milan Cizek <cizek.milan@seznam.cz>
# rel. 2026-07-30

# Tento skript odstraní produkční instalaci projektu whisper.
# Skript musí být spuštěn jako root.
# Zahrnuje zejména:
# - zastavení a zakázání API a všech worker systemd služeb
# - odstranění systemd unit souborů a konfigurace logrotate
# - odstranění aplikačních souborů, virtuálního prostředí a logů
# - odstranění systémového uživatele a skupiny whisper

set -e

PROJECT_NAME="whisper"
BASE_DIR="/opt/$PROJECT_NAME"
LOG_DIR="/var/log/$PROJECT_NAME"
USER="whisper"
GROUP="whisper"
API_SERVICE="$PROJECT_NAME-api.service"
WORKER_TEMPLATE="$PROJECT_NAME-worker@.service"
WORKER_PATTERN="$PROJECT_NAME-worker@*.service"
LEGACY_WORKER_SERVICE="$PROJECT_NAME-worker.service"
LOGROTATE_FILE="/etc/logrotate.d/$PROJECT_NAME"


# execute function on_die() receiving signals
trap 'on_die' TERM QUIT INT

GREEN="$(tput setaf 2 2>/dev/null)"
RED="$(tput setaf 1 2>/dev/null)"
YELLOW="$(tput setaf 3 2>/dev/null)"
CRESET="$(tput sgr0 2>/dev/null)"


on_die() {
  echo -e "${RED}Undeploy script aborted!${CRESET}" >&2
  exit 1
}


check_root() {
  if [ "$(id -u)" -ne 0 ]; then
    echo -e "${RED}This script must be run as root.${CRESET}" >&2
    exit 1
  fi
}


remove_systemd_services() {
  echo -e "${YELLOW}[UNDEPLOY] Removing systemd services...${CRESET}" >&2

  # API
  systemctl stop "$API_SERVICE" 2>/dev/null || true
  systemctl disable "$API_SERVICE" 2>/dev/null || true

  # Všechny existující worker instance i worker template
  systemctl stop "$WORKER_PATTERN" 2>/dev/null || true
  systemctl disable "$WORKER_PATTERN" 2>/dev/null || true
  systemctl stop "$WORKER_TEMPLATE" 2>/dev/null || true
  systemctl disable "$WORKER_TEMPLATE" 2>/dev/null || true
  systemctl stop "$LEGACY_WORKER_SERVICE" 2>/dev/null || true
  systemctl disable "$LEGACY_WORKER_SERVICE" 2>/dev/null || true

  rm -f \
    "/etc/systemd/system/$API_SERVICE" \
    "/etc/systemd/system/$WORKER_TEMPLATE" \
    "/etc/systemd/system/$LEGACY_WORKER_SERVICE"

  # Shell glob musí zůstat nequotovaný, aby odstranil konkrétní instance.
  rm -f /etc/systemd/system/$WORKER_PATTERN

  systemctl daemon-reload
  systemctl reset-failed "$API_SERVICE" "$WORKER_PATTERN" "$LEGACY_WORKER_SERVICE" 2>/dev/null || true
}


remove_logrotate() {
  echo -e "${YELLOW}[UNDEPLOY] Removing logrotate configuration...${CRESET}" >&2
  rm -f "$LOGROTATE_FILE"
}


remove_logs() {
  echo -e "${YELLOW}[UNDEPLOY] Removing logs in $LOG_DIR...${CRESET}" >&2
  if [ -n "$LOG_DIR" ] && [ "$LOG_DIR" = "/var/log/$PROJECT_NAME" ]; then
    rm -rf -- "$LOG_DIR"
  else
    echo -e "${RED}Refusing to remove unexpected LOG_DIR: '$LOG_DIR'${CRESET}" >&2
    exit 1
  fi
}


remove_installation() {
  echo -e "${YELLOW}[UNDEPLOY] Removing installation in $BASE_DIR...${CRESET}" >&2
  if [ -n "$BASE_DIR" ] && [ "$BASE_DIR" = "/opt/$PROJECT_NAME" ]; then
    rm -rf -- "$BASE_DIR"
  else
    echo -e "${RED}Refusing to remove unexpected BASE_DIR: '$BASE_DIR'${CRESET}" >&2
    exit 1
  fi
}


remove_user() {
  echo -e "${YELLOW}[UNDEPLOY] Removing user and group $USER:$GROUP...${CRESET}" >&2
  if id "$USER" >/dev/null 2>&1; then
    userdel "$USER"
  fi

  if getent group "$GROUP" >/dev/null 2>&1; then
    groupdel "$GROUP"
  fi
}


check_root
remove_systemd_services
remove_logrotate
remove_logs
remove_installation
remove_user

echo -e "${GREEN}[UNDEPLOY] DONE!${CRESET}" >&2
