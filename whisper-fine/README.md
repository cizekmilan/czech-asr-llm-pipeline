# Fine-tuning Whisper

This folder contains the scripts for training and evaluating Whisper models on Czech data. The experiments are in `experiments/`.

## Configuration and credentials

The `.env` file contains local configuration, for example `MODELS_DIR`. The `HF_TOKEN` value belongs in the shared `api_keys.sh` file one level above the root of the repository (`DP2026/api_keys.sh` on the original machine), see [API keys and models](../README.md#api-keys-and-models).

The installation scripts and the launchers for training, evaluation, Optuna and Common Voice statistics load this file in the same way as the benchmarks. If it does not exist, they use environment variables. Before continuing, they check that `HF_TOKEN` is set and export the token for Python and the Hugging Face CLI. Installation and conversion to CT2 still use `MODELS_DIR` from `.env`, and the Python scripts load the local configuration with `load_dotenv()`.

If you run a Python script directly, without the prepared shell launcher, load `api_keys.sh` and export `HF_TOKEN` to the environment first.
