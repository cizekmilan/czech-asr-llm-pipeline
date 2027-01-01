#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 3 ]]; then
  echo "Usage: $0 AUDIO.wav [LANGUAGE] [BEAM]" >&2
  exit 2
fi

audio_path=$1
language=${2:-cs}
beam=${3:-4}
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
output_path="${audio_path%.*}.txt"

"$script_dir/tinyasr_probe" \
  "$script_dir/pl-cs-sk.tzf" \
  "$script_dir/silero_vad.onnx" \
  "$audio_path" \
  "$language" \
  "$beam" \
  | jq -r '.[] | .text' \
  | paste -sd ' ' - \
  > "$output_path"

printf 'Transcript saved: %s\n' "$output_path"
