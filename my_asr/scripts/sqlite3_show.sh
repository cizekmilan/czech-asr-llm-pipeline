#!/bin/bash

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2026-07-02

set -e

TABLE="jobs"
TRANSCRIPTION_MAXLEN=80  # max. povolená délka transcription_text (ořízne se)


load_api_env() {
  local env_file="${1:-../.env}"

  # fail-fast: chyba, nedefinovaná proměnná nebo selhání pipeline ukončí skript
  set -euo pipefail

  if [[ ! -f "$env_file" ]]; then
    echo "Chyba: soubor $env_file nenalezen" >&2
    return 1
  fi

  source "$env_file"

  for var in DB_PATH; do
    : "${!var:?$var není nastavena}"
  done

  DB_PATH="../$DB_PATH"
}


# převzetí parametru s názvem databáze
load_api_env "../.env"


if [ ! -f "$DB_PATH" ]; then
    echo "Databáze '$DB_PATH' neexistuje!"
    exit 1
fi

echo "Vypisuji tabulku '$TABLE' z $DB_PATH ..."
echo ""

#sqlite3 -header -column "$DB_PATH" "SELECT * FROM $TABLE;"

sqlite3 -header -column "$DB_PATH" "
SELECT
    id,
    filepath,
    priority,
    duration_seconds,
    status,
    CASE status
        WHEN 0 THEN 'queued'
        WHEN 1 THEN 'processing'
        WHEN 2 THEN 'completed'
        WHEN 3 THEN 'failed'
        WHEN 4 THEN 'canceled'
        ELSE 'unknown'
    END AS status_str,
    CASE
        WHEN length(transcription_text) > $TRANSCRIPTION_MAXLEN
        THEN
            substr(
                replace(
                    replace(transcription_text, char(13), ' '),
                    char(10), ' '
                ),
                1,
                $((TRANSCRIPTION_MAXLEN-3))
            ) || '...'
        ELSE
            replace(
                replace(transcription_text, char(13), ' '),
                char(10), ' '
            )
    END AS transcription_text,
    processing_seconds,
    created_at,
    updated_at
FROM $TABLE;
"

echo ""
echo "> Celkem záznamů: $(sqlite3 "$DB_PATH" "SELECT COUNT(*) FROM $TABLE;")"
echo ""
