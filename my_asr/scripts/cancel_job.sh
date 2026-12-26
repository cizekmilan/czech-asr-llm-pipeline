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

JOB_ID="${1:-}"


if [[ -z "$JOB_ID" ]]; then
    echo "Chyba: Nebylo zadáno JOB_ID."
    echo "Použití: $0 <job_id>"
    exit 1
fi

curl -s -X POST "http://${APP_API_HOST}:${APP_API_PORT}/jobs/$JOB_ID/cancel" \
  -H "Authorization: Bearer ${APP_API_KEY}" \
  | jq .


echo
echo "Ověřuji job:"
curl -s -X GET "http://${APP_API_HOST}:${APP_API_PORT}/jobs/$JOB_ID" \
  -H "Authorization: Bearer ${APP_API_KEY}" \
  | jq .
