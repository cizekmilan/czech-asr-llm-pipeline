#!/bin/bash

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2026-01-18

set -e

POLL_INTERVAL=60  # interval zjišťování stavu tasku (polling)

# audio soubor, který chci odeslat (náhodný výběr zadresáře)
DATA_DIR="./demo_data"
FILE="$DATA_DIR/$(ls "$DATA_DIR" | shuf -n 1)"
#FILE="$1"
#FILE="$DATA_DIR/record01.wav"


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


if [ -z "$FILE" ]; then
  echo "Použití: $0 cesta_k_audio_souboru"
  exit 1
fi

if [ ! -f "$FILE" ]; then
  echo "Soubor '$FILE' neexistuje."
  exit 1
fi


# převzetí parametrů pro připojení k API z konfiguračního souboru
load_api_env "../.env"


# vytvoření nového jobu
echo "Odesílám nový job..."

RESPONSE=$(curl -s -X POST "http://${APP_API_HOST}:${APP_API_PORT}/jobs" \
  -H "Authorization: Bearer ${APP_API_KEY}" \
  -F "file=@$FILE" \
  -F "priority=normal")  # normal|high

echo "Odezva API:"
echo "$RESPONSE" | jq .

# získám job_id z JSONu pro následný polling
JOB_ID=$(echo "$RESPONSE" | jq -r '.job_id')

if [ "$JOB_ID" == "null" ] || [ -z "$JOB_ID" ]; then
  echo "Nepodařilo se získat job_id."
  exit 1
fi

echo "Job ID: $JOB_ID"
echo


# loop: zjišťování stavu
echo "Zahajuji pooling (každých ${POLL_INTERVAL}s)..."
echo

while true; do
  STATUS_RESPONSE=$(curl -s -X GET "http://${APP_API_HOST}:${APP_API_PORT}/jobs/$JOB_ID" \
    -H "Authorization: Bearer ${APP_API_KEY}")

  STATUS=$(echo "$STATUS_RESPONSE" | jq -r '.status')
  ETA=$(echo "$STATUS_RESPONSE" | jq -r '.eta_seconds')

  # vypíšu aktuální stav, v případě 'queued' také ETA
  if [ "$STATUS" == "queued" ] && [ "$ETA" != "null" ]; then
    echo "$(date '+%H:%M:%S') -> queued (ETA: ${ETA}s)"
  else
    echo "$(date '+%H:%M:%S') -> $STATUS"
  fi

  if [ "$STATUS" == "processing" ]; then
    echo
    echo "Job se právě zrpacovává:"
    echo "$STATUS_RESPONSE" | jq .
  fi

  if [ "$STATUS" == "completed" ]; then
    echo
    echo "Job je hotový! Celá odpověď:"
    echo "$STATUS_RESPONSE" | jq .
    break
  fi

  if [ "$STATUS" == "failed" ]; then
    echo
    echo "Job selhal:"
    echo "$STATUS_RESPONSE" | jq .
    break
  fi

  if [ "$STATUS" == "canceled" ]; then
    echo
    echo "Job byl zrušen:"
    echo "$STATUS_RESPONSE" | jq .
    break
  fi

  sleep $POLL_INTERVAL
done
