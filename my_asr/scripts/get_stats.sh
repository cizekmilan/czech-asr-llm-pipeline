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

  for var in APP_API_HOST APP_API_PORT APP_API_KEY; do
    : "${!var:?$var není nastavena}"
  done
}


# převzetí parametrů pro připojení k API z konfiguračního souboru
load_api_env "../.env"

curl -s -X  GET "http://${APP_API_HOST}:${APP_API_PORT}/stats" \
  -H "Authorization: Bearer ${APP_API_KEY}" \
  | jq .
