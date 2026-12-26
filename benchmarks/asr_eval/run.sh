#!/bin/bash

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2026-06-05

set -e

MODE="help"
CONFIG_PATTERNS=()
SKIP_CLOUD=0


print_help() {
  echo "Pouziti:"
  echo "  ./run.sh --run [config.yaml | wildcard ...] [--no-cloud]"
  echo "  ./run.sh --dry-run [config.yaml | wildcard ...] [--no-cloud]"
  echo "  ./run.sh --help"
  echo
  echo "Bez configu se zpracuje davka chybejicich benchmarku."
  echo "Wildcard bez prefixu configs/ se hleda v adresari configs/."
  echo "Priklad: ./run.sh --dry-run \"cv17_*.yaml\""
}

# Pomocné funkce pro výběr a spuštění benchmarků.
# Rozhodne, zda se má konfigurace při --no-cloud vynechat.
should_skip_cloud() {
  local config="$1"
  local run_id="${config##*/}"
  run_id="${run_id%.yaml}"

  [ "$SKIP_CLOUD" -eq 1 ] && {
    [[ "$run_id" == *cloud_* ]] ||
    [[ "$run_id" == *starnet_asr_api* ]]
  }
}

# Spustí jeden config, nebo při dry-run pouze vypíše plán.
run_config() {
  local config="$1"
  local dry_run="${2:-0}"

  if should_skip_cloud "$config"; then
    echo "[SKIP cloud] $config"
    return 0
  fi

  if [ "$dry_run" -eq 1 ]; then
    echo "[DRY RUN] $config"
  else
    echo "[RUN] $config"
    python3 eval_asr.py --config "$config"
  fi
}

# Rozbalí zadané configy a wildcardy do pole vybraných konfigurací.
expand_config_patterns() {
  local pattern
  local glob_pattern
  local match
  local matches=()

  SELECTED_CONFIGS=()
  shopt -s nullglob

  for pattern in "${CONFIG_PATTERNS[@]}"; do
    if [[ "$pattern" == configs/* || "$pattern" == /* ]]; then
      glob_pattern="$pattern"
    else
      glob_pattern="configs/$pattern"
    fi

    matches=( $glob_pattern )
    if [ "${#matches[@]}" -eq 0 ]; then
      echo "Config nebo pattern nic nenalezl: $pattern" >&2
      shopt -u nullglob
      return 1
    fi

    for match in "${matches[@]}"; do
      [ -f "$match" ] || continue
      SELECTED_CONFIGS+=("$match")
    done
  done

  shopt -u nullglob
}

# Načte kanonický identifikátor benchmarku z run.name v configu.
config_run_id() {
  awk '
    /^run:/ { in_run=1; next }
    in_run && /^[^[:space:]]/ { exit }
    in_run && /^[[:space:]]+name:/ {
      sub(/^[^:]*:[[:space:]]*/, "")
      print
      exit
    }
  ' "$1"
}

# Ověří, zda konkrétní výstup patří danému benchmarku.
# Hodnota run.name rozliší například large_v3 od large_v3_turbo;
# suffix adresáře přitom zůstává podporovaný.
output_matches_benchmark() {
  local output_dir="$1"
  local benchmark="$2"
  local output_run_id=""

  if [ -f "$output_dir/config.yaml" ]; then
    output_run_id="$(awk '
      /^run:/ { in_run=1; next }
      in_run && /^[^[:space:]]/ { exit }
      in_run && /^[[:space:]]+name:/ {
        sub(/^[^:]*:[[:space:]]*/, "")
        print
        exit
      }
    ' "$output_dir/config.yaml")"
    [ "$output_run_id" = "$benchmark" ]
    return
  fi

  case "$output_dir" in
    output/*_"$benchmark") return 0 ;;
    *) return 1 ;;
  esac
}

# Ověří, zda už pro konfiguraci existuje výsledný adresář.
config_has_output() {
  local config="$1"
  local run_id
  local output_dir

  run_id="$(config_run_id "$config")"
  shopt -s nullglob

  for output_dir in output/*; do
    [ -d "$output_dir" ] || continue
    if output_matches_benchmark "$output_dir" "$run_id"; then
      shopt -u nullglob
      return 0
    fi
  done

  shopt -u nullglob
  return 1
}

# Zpracuje explicitně vybrané konfigurace a přeskočí hotové benchmarky.
run_selected_configs() {
  local dry_run="${1:-0}"
  local config

  for config in "${SELECTED_CONFIGS[@]}"; do
    if should_skip_cloud "$config"; then
      echo "[SKIP cloud] $config"
    elif config_has_output "$config"; then
      echo "[SKIP] $config"
    else
      run_config "$config" "$dry_run"
    fi
  done
}

# Projde všechny configy a spustí pouze ty bez existujícího výstupu.
run_missing_configs() {
  local dry_run=0
  local config

  if [ "${1:-}" = "--dry-run" ]; then
    dry_run=1
  fi

  shopt -s nullglob

  for config in configs/*.yaml; do
    if config_has_output "$config"; then
      echo "[SKIP] $config"
    else
      run_config "$config" "$dry_run"
    fi
  done

  shopt -u nullglob
}

# Zachová pouze nejnovější dokončený výstup daného benchmarku.
# Identita benchmarku je název configu bez přípony .yaml; časové razítko i suffix se ignorují.
# Nedokončené výstupy bez metrics.json nebo metrics.md se ponechávají.
# Odstraní starší dokončené výstupy stejného benchmarku.
clean_duplicate_outputs() {
  local config
  local benchmark
  local output_dir
  local newest_dir

  shopt -s nullglob

  for config in configs/*.yaml; do
    benchmark="$(config_run_id "$config")"
    newest_dir=""

    # Názvy začínají časovým razítkem YYYYMMDD_HHMMSS, proto je glob
    # zároveň seřadí od nejstaršího po nejnovější výstup.
    for output_dir in $(
      for candidate in output/*; do
        [ -d "$candidate" ] || continue
        output_matches_benchmark "$candidate" "$benchmark" && printf "%s\n" "$candidate"
      done | sort
    ); do

      [ -d "$output_dir" ] || continue
      [ -f "$output_dir/metrics.json" ] || continue
      [ -f "$output_dir/metrics.md" ] || continue

      if [ -n "$newest_dir" ]; then
        echo "[CLEAN] Mazu starsi dokonceny vystup: $output_dir"
        rm -rf -- "$output_dir"
      fi
      newest_dir="$output_dir"
    done
  done

  shopt -u nullglob
}


while [ "$#" -gt 0 ]; do
  case "$1" in
    -h|--help)
      print_help
      exit 0
      ;;
    --run)
      MODE="run"
      shift
      while [ "$#" -gt 0 ] && [[ "$1" != -* ]]; do
        CONFIG_PATTERNS+=("$1")
        shift
      done
      ;;
    --dry-run)
      MODE="dry-run"
      shift
      while [ "$#" -gt 0 ] && [[ "$1" != -* ]]; do
        CONFIG_PATTERNS+=("$1")
        shift
      done
      ;;
    --no-cloud)
      SKIP_CLOUD=1
      shift
      ;;
    *)
      echo "Neznamy parametr: $1" >&2
      echo "Pouzij --help." >&2
      exit 2
      ;;
  esac
done

if [ "$MODE" = "help" ]; then
  print_help
  exit 0
fi


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

# ručně nastav GPU; hodnota může být index nebo UUID
export CUDA_VISIBLE_DEVICES=0

API_KEYS_FILE="$SCRIPT_DIR/../../../api_keys.sh"
# soubor s klici je volitelny; bez nej se pouziji promenne prostredi (viz README.md v koreni repa)
if [ -f "$API_KEYS_FILE" ]; then
  source "$API_KEYS_FILE"
else
  echo "Soubor s API klici nenalezen ($API_KEYS_FILE), pouziji promenne prostredi." >&2
fi

source "$SCRIPT_DIR/../_venv.sh"
ensure_venv

# aktivace prostředí
source "$PY_ENV_NAME/bin/activate"

  # případná aktualizace
  pip install --upgrade pip

  # instalace potřebných závislostí
  pip install -r "$SCRIPT_DIR/requirements.txt"

  # uložím si aktuální verze balíčků
  pip list > "$PY_ENV_NAME/packages_$(date +'%Y%m%d_%H%M%S').txt"

  # po aktivaci prostředí upřednostní cuDNN z venv před systémovými knihovnami
  set_libcudnn_path

  case "$MODE" in
    dry-run)
      if [ "${#CONFIG_PATTERNS[@]}" -gt 0 ]; then
        expand_config_patterns || exit 1
        run_selected_configs 1
      else
        run_missing_configs --dry-run
      fi
      ;;
    run)
      if [ "${#CONFIG_PATTERNS[@]}" -gt 0 ]; then
        expand_config_patterns || exit 1
        clean_duplicate_outputs
        run_selected_configs
        clean_duplicate_outputs
      else
        clean_duplicate_outputs
        run_missing_configs
        clean_duplicate_outputs
      fi
      python3 summarize_results.py
      ;;
  esac

deactivate
