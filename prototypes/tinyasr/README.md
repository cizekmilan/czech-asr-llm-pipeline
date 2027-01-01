# TinyASR

Standalone prototype for bringing up TinyASR outside the `asr_eval` benchmark.

TinyASR is not a Transformers model. It uses its own Rust/C runtime and `.tzf`
models. The upstream repository and model files therefore stay outside this
Git repository.

## Installation

The default upstream repository location is next to this repository:

```text
DP2026/tinyasr
DP2026/diplomka-prakticka-cast.git
```

Install it with one command:

```bash
bash prototypes/tinyasr/install.sh
```

The script downloads upstream TinyASR, installs a user-local Rust toolchain via
`rustup` when needed, compiles the C API, extracts the Czech model and VAD, and
builds the probe and persistent server. The upstream directory, models and
compiled files are not added to Git.

Use `TINYASR_ROOT` to select a different upstream location.

## Manual test

Po instalaci:

```bash
DP2026/tinyasr/.tinyasr-benchmark/transcribe.sh audio.wav
```

The script creates or overwrites `audio.txt` next to the input WAV. The default
language is `cs` and the beam search width is `4`.

For diagnostics, run `tinyasr_probe` directly. It prints JSON with word-level
timestamps. The input is converted with `ffmpeg` to mono, 16 kHz `float32`.

## Benchmark integration

The installation script also builds the persistent `tinyasr_server`. It loads
the model once and accepts WAV paths on standard input; this is used by the
`runners/tinyasr.py` adapter.

The prepared configurations are:

```bash
configs/cv17_telegram_tinyasr_pl_cs_sk.yaml
configs/local_telegram_tinyasr_pl_cs_sk.yaml
```

Both configurations pass complete 16 kHz recordings without benchmark-side
segmentation. The language is set to `cs`; the supplied `pl-cs-sk.tzf` model
supports Czech, Slovak and Polish. TinyASR performs its own VAD and internal
splitting.
