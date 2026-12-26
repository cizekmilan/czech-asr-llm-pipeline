#!/bin/bash

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2026-01-18

set -e

load_api_env() {
  local env_file="${1:-../.env}"

  # fail-fast: chyba, nedefinovaná proměnná nebo selhání pipeline ukončí skript
  set -euo pipefail

  if [[ ! -f "$env_file" ]]; then
    echo "Chyba: soubor $env_file nenalezen" >&2
    return 1
  fi

  source "$env_file"

  for var in REDIS_HOST REDIS_PORT REDIS_DB QUEUE_HIGH QUEUE_NORMAL DB_PATH; do
    : "${!var:?$var není nastavena}"
  done
}

# funkce pro připojení k redis
RC() {
  redis-cli -h "$REDIS_HOST" -p "$REDIS_PORT" -n "$REDIS_DB" "$@"
}


# převzetí parametrů pro připojení k API z konfiguračního souboru
load_api_env "../.env"


# vymazání obou front (odkomentuj podle potřeby)
RC DEL "$QUEUE_HIGH" "$QUEUE_NORMAL"

# odstranění databáze
rm -f "../$DB_PATH"
