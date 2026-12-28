# Experiment: effect of audio preprocessing

The experiment checks whether adding FFmpeg filters to the my_asr preprocessing improves the transcript. The basic conversion (mono, 16 kHz, 16-bit PCM) is the same in all variants. The results are described in chapter 8.4 of the thesis.

| variant | FFmpeg `-af` |
|---|---|
| none | – (conversion only) |
| loudnorm | `loudnorm=I=-16:TP=-1.5:LRA=11` |
| afftdn_loudnorm | `afftdn,loudnorm=I=-16:TP=-1.5:LRA=11` |

Datasets: CV17 test (first 1,000 sentences) and local (183 calls), 3 repetitions, 18 asr_eval runs in total against a local my_asr API with the cache turned off.

## How the batch works

For each run, the `preproc_batch.py` script:

1. stops the worker and inserts the `-af` filter into the deployed `audio_preprocessing.py`,
2. starts the worker and waits for `Worker started.` in its log,
3. runs asr_eval with the `*_starnet_asr_api.yaml` configuration (cache turned off, `base_url` of the local API),
4. checks the number of samples and that there are no errors, and archives the result to `output/`.

The order of the variants shifts in every repetition (r1: none → loudnorm → afftdn_loudnorm, r2: loudnorm → …), so that the drift of the server over time does not always affect the same variant. Hashes of the other deployed files are stored at the beginning, and the batch stops if they change between starts. At the end, the original `audio_preprocessing.py` is restored and the worker returns to its state before the batch. An interrupted batch can be started again, and finished runs are skipped.

## Running it

Run the batch on the server as root (systemctl, writing to `/opt/whisper`):

    ./preproc_batch.sh                                        # plan only
    ./preproc_batch.sh --execute --session preproc_3x_v3 --gpu 0

The API key is taken from `STARNET_ASR_API_KEY`, otherwise from `APP_API_KEY` in `/opt/whisper/.env`. For other parameters (`--repetitions`, `--cv17-samples`, `--deploy-dir`, `--worker-unit`, `--worker-log`, `--base-url`), see `python preproc_batch.py --help`.

## Evaluation

The evaluation works with the archived runs:

    python analyze.py > results.md

From the runs in `output/`, `analyze.py` computes table 15 (mean ± sample SD of corpus-level WER, CER and mean SemDist from three repetitions) and table 16 (paired comparison of each variant with the conversion alone: the mean number of errors per sample from three repetitions, the difference in corpus-level WER/CER, a 95% interval and a two-sided p-value from a paired bootstrap over samples, 10,000 resamples, seed 42). The results are in `results.md` (in Czech). Table 15 matches the thesis exactly. In table 16, the interval limits and p may differ from the thesis by hundredths (a different random sample), but the conclusions are the same.

## Outputs

The `output/<session>_r<repetition>_<variant>_<dataset>/` folder contains the usual asr_eval outputs (`metrics.json`, `predictions.jsonl`, …) and also:

- `EXPERIMENT_COMPLETE.json` – variant, filter, exact FFmpeg command, SHA-256 of the `audio_preprocessing.py` used and of the other deployed files,
- `audio_preprocessing.py` – a copy of the modified preprocessing used in the run.

The results in the thesis come from the `preproc_3x_v2` session. Runs in progress, a backup of the original and the lock are in `work/` (outside Git).
