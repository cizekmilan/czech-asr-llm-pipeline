# Number of target segments per LLM call

This experiment from 24 October 2026 checks whether reducing the number of target segments in one call of the LLM refiner (20 → 15 → 10) makes the responses more complete. The procedure, results and conclusion are in `llm-target-count-20261024.md` (in Czech).

## Files

- `llm_target_count_experiment.py` – reproduction script (the version used in the experiment),
- `llm_target_count_experiment.sh` – wrapper that uses the shared venv of the `experiments` folder,
- `llm_target_count_20261024.jsonl` – individual calls (token counts, duration, missing IDs); it does not contain transcript texts,
- `llm_target_count_20261024_invalid_config.jsonl` – the first, invalid run (wrong model name), not included in the evaluation.

## Running it

Run the script from this folder on the server with my_asr deployed:

    ./llm_target_count_experiment.sh

The script reads the LLM model and endpoint from `/opt/whisper/.env` and imports functions from `my_asr/llm_refiner.py` (the wrapper sets `PYTHONPATH`). It takes the input JSON windows from a backup of the worker log, `runtime_logs_before_llm_retry_deploy_20261024/worker-1.log`, which contains call transcripts and is therefore not part of the repository. The output file is not overwritten (it is opened in `x` mode).

The experiment used the version of the refiner from 24 October 2026 and `temperature=0.1`. Later versions of my_asr use `temperature=0`, and the interface of the refiner functions may have changed.
