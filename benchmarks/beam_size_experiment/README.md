# Experiment: Whisper beam size in the my_asr pipeline

The experiment checks whether the beam size used when decoding with Whisper large-v3 (Faster Whisper) in the my_asr pipeline affects the quality of the final transcript. The pipeline uses `beam_size=9` (`my_asr/asr_pipeline.py`), the default value of the library is 5. The comparison supports the sentence about beam size in chapter 7 of the thesis.

| run | beam_size | started |
|---|---|---|
| `20261110_011001_local_starnet_asr_api_beam9` | 9 (as deployed) | 2026-11-10 01:10 |
| `20261110_032408_local_starnet_asr_api_beam5` | 5 | 2026-11-10 03:24 |

Dataset: own dataset of phone calls (183 calls, `data/local/raw`), basic mode of the service without diarization, one worker process, cache turned off. The other settings of the pipeline (segmentation, Parakeet, LLM post-processing) did not change between the runs.

## Procedure

Both runs were performed on the server one after the other with a single command (root):

1. the `beam_size` value was set in the deployed `/opt/whisper/asr_pipeline.py`,
2. the worker `whisper-worker@1` was restarted,
3. `benchmarks/asr_eval/eval_asr.py` was started with the configuration of the run (a copy is in `output/<run>/config.yaml`, only the run name differs; local API at `http://127.0.0.1:8001`, key from `STARNET_ASR_API_KEY`),
4. at the end (even after an interruption), the original `asr_pipeline.py` was restored and the worker restarted.

## Evaluation

The evaluation works with the stored outputs:

    python compare.py > results.md

The `compare.py` script recalculates corpus-level WER and CER from `predictions.jsonl` (jiwer over `reference_norm` / `prediction_norm`), SemDist as the mean over calls and RTFx from `metrics.json`, and tests the difference in WER/CER with a paired bootstrap over whole calls (10,000 resamples, seed 42). The results are in `results.md` (in Czech).

## Interpretation

The difference between beam_size 9 and 5 is negligible (WER 26.03% vs. 26.08%, difference +0.05 percentage points, 95% CI −0.50 to +0.60, p ≈ 0.85). It is smaller than the variation between repeated runs with the same settings (nondeterminism of the LLM; three "none" runs in `../preprocessing_experiment`: 25.85 ± 0.11%). The speed did not differ significantly either (RTFx 4.22 vs. 4.08). The total processing time is determined mainly by the LLM calls and the job queue, not by Whisper decoding.

Limitations: `predictions.jsonl` contains only the final transcript of the pipeline. The variants of the individual ASR models (and therefore the WER of Whisper alone, without the effect of the LLM) are not stored during the run. There is only one run for each beam_size value.

## Outputs

The `output/<run>/` folder contains the usual asr_eval outputs (`config.yaml`, `metrics.json`, `metrics.md`, `predictions.jsonl`, `segments.jsonl`, `resources.json`, `failed.jsonl`).
