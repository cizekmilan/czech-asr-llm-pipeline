#!/bin/bash

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2026-11-14

# Vygeneruje dokumentaci služby do adresáře docs/:
#   openapi.json, index.html - dokumentace REST API (specifikace OpenAPI a její HTML podoba ReDoc);
#                              služba musí běžet, adresa se převezme z APP_API_HOST a APP_API_PORT v .env
#   deps_api.svg/.png,       - diagramy závislostí hlavních modulů služby (pydeps, Graphviz)
#   deps_worker.svg/.png
# Interaktivně je dokumentace API dostupná také na endpointech /docs (Swagger UI) a /redoc.
#
# Použití:
#   ./_gen_docs.sh          vše
#   ./_gen_docs.sh --api    jen dokumentace API
#   ./_gen_docs.sh --deps   jen diagramy závislostí

set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

DOCS_DIR="docs"
DO_API=1
DO_DEPS=1

case "${1:-}" in
  --api)  DO_DEPS=0 ;;
  --deps) DO_API=0 ;;
  "")     ;;
  *)      echo "Pouziti: $0 [--api | --deps]" >&2; exit 1 ;;
esac

mkdir -p "$DOCS_DIR"


# dokumentace REST API ze specifikace OpenAPI běžící služby
gen_api_docs() {
  local env_file=".env"

  if [[ ! -f "$env_file" ]]; then
    echo "Chyba: soubor $env_file nenalezen" >&2
    return 1
  fi
  source "$env_file"
  : "${APP_API_HOST:?APP_API_HOST není nastavena}"
  : "${APP_API_PORT:?APP_API_PORT není nastavena}"

  local api_url="http://${APP_API_HOST}:${APP_API_PORT}"

  curl -fsS "$api_url/openapi.json" -o "$DOCS_DIR/openapi.json"
  echo "Specifikace uložena: $DOCS_DIR/openapi.json"

  # převod do samostatného HTML souboru (vyžaduje Node.js s npx)
  if ! command -v npx >/dev/null 2>&1; then
    echo "Chybí npx (Node.js), HTML dokumentace nebyla vytvořena." >&2
    return 1
  fi
  npx --yes @redocly/cli build-docs "$DOCS_DIR/openapi.json" -o "$DOCS_DIR/index.html"
  echo "HTML dokumentace uložena: $DOCS_DIR/index.html"
}


# diagramy závislostí modulů api.py a worker.py
gen_deps_docs() {
  source "$SCRIPT_DIR/_venv.sh"
  ensure_venv

  # aktivace prostředí
  source "$PY_ENV_NAME/bin/activate"

    pip install --quiet --upgrade pip
    pip install --quiet pydeps

    # Graphviz pro vykreslení grafů
    command -v dot >/dev/null 2>&1 || apt -y install graphviz

    # pydeps při hledání importů překládá i nainstalované balíčky (např. nemo, pydub)
    # a vypisuje jejich SyntaxWarning, které s generováním diagramů nesouvisí
    export PYTHONWARNINGS="ignore::SyntaxWarning"

    for module in api worker; do
      for fmt in svg png; do
        pydeps "$module.py" \
          --no-show \
          --max-bacon 1 \
          --exclude dotenv \
          -T "$fmt" \
          -o "$DOCS_DIR/deps_$module.$fmt"
      done
      echo "Diagramy závislostí uloženy: $DOCS_DIR/deps_$module.svg, .png"
    done

  # deaktivace prostředí
  deactivate
}


[ "$DO_API" -eq 1 ] && gen_api_docs
[ "$DO_DEPS" -eq 1 ] && gen_deps_docs

echo "Hotovo."
