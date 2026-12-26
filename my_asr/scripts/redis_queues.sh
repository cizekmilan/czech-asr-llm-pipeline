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

  for var in REDIS_HOST REDIS_PORT REDIS_DB QUEUE_HIGH QUEUE_NORMAL; do
    : "${!var:?$var není nastavena}"
  done
}

# funkce pro připojení k redis
RC() {
  redis-cli -h "$REDIS_HOST" -p "$REDIS_PORT" -n "$REDIS_DB" "$@"
}


# převzetí parametrů pro připojení k Redis
load_api_env "../.env"


echo "Používám Redis: host=$REDIS_HOST port=$REDIS_PORT db=$REDIS_DB"
echo

echo "HIGH QUEUE: $QUEUE_HIGH"
  echo "Count: $(RC LLEN "$QUEUE_HIGH")"
  RC LRANGE "$QUEUE_HIGH" 0 -1 | nl
echo

echo "NORMAL QUEUE: $QUEUE_NORMAL"
  echo "Count: $(RC LLEN "$QUEUE_NORMAL")"
  RC LRANGE "$QUEUE_NORMAL" 0 -1 | nl
echo
