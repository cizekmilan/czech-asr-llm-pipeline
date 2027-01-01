#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
TINYASR_ROOT=${TINYASR_ROOT:-"$REPO_ROOT/../tinyasr"}
BUILD_ROOT="$TINYASR_ROOT/.tinyasr-benchmark"
UPSTREAM_URL="https://github.com/dkaraush/tinyasr.git"

for command_name in git gcc ffmpeg gzip jq; do
  if ! command -v "$command_name" >/dev/null 2>&1; then
    echo "Chybí $command_name." >&2
    exit 1
  fi
done

if [[ -f "$HOME/.cargo/env" ]]; then
  source "$HOME/.cargo/env"
fi

if [[ ! -d "$TINYASR_ROOT/.git" ]]; then
  if [[ -e "$TINYASR_ROOT" ]]; then
    echo "Cílový adresář existuje, ale není Git repozitář: $TINYASR_ROOT" >&2
    exit 1
  fi
  echo "Stahuji TinyASR do $TINYASR_ROOT"
  git clone "$UPSTREAM_URL" "$TINYASR_ROOT"
fi

if ! command -v rustup >/dev/null 2>&1; then
  if ! command -v curl >/dev/null 2>&1; then
    echo "Chybí rustup i curl; Rust nelze automaticky nainstalovat." >&2
    exit 1
  fi
  echo "Instaluji uživatelský Rust přes rustup"
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain stable
fi

source "$HOME/.cargo/env"

echo "Kompiluji upstream TinyASR"
(cd "$TINYASR_ROOT" && cargo build --release --features c-api)

mkdir -p "$BUILD_ROOT"
gzip -cd "$TINYASR_ROOT/models/pl-cs-sk.tzf.gz" > "$BUILD_ROOT/pl-cs-sk.tzf"
gzip -cd "$TINYASR_ROOT/models/silero_vad.onnx.gz" > "$BUILD_ROOT/silero_vad.onnx"

echo "Kompiluji tinyasr_probe"
gcc -O3 \
  -I "$TINYASR_ROOT/include" \
  "$SCRIPT_DIR/tinyasr_probe.c" \
  "$TINYASR_ROOT/target/release/libtinyasr.a" \
  -lpthread -ldl -lm \
  -o "$BUILD_ROOT/tinyasr_probe"

echo "Kompiluji tinyasr_server"
gcc -O3 \
  -I "$TINYASR_ROOT/include" \
  "$SCRIPT_DIR/tinyasr_server.c" \
  "$TINYASR_ROOT/target/release/libtinyasr.a" \
  -lpthread -ldl -lm \
  -o "$BUILD_ROOT/tinyasr_server"

cp "$SCRIPT_DIR/transcribe.sh" "$BUILD_ROOT/transcribe.sh"
chmod +x "$BUILD_ROOT/tinyasr_probe" "$BUILD_ROOT/tinyasr_server" "$BUILD_ROOT/transcribe.sh"

echo
echo "TinyASR je připraven."
echo "Probe:      $BUILD_ROOT/tinyasr_probe"
echo "Server:     $BUILD_ROOT/tinyasr_server"
echo "Přepisovač: $BUILD_ROOT/transcribe.sh"
echo "Model:      $BUILD_ROOT/pl-cs-sk.tzf"
echo "VAD:        $BUILD_ROOT/silero_vad.onnx"
