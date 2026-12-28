# Comparison of normalizers

This diagnostic project was created while looking for the cause of different WER results. I compared Whisper's `BasicTextNormalizer` with a custom normalizer, `custom_normalize_text`, based on Unicode NFKC normalization, conversion to lower case and removal of punctuation.

## Procedure and result

First, the whole experiment was run with `BasicTextNormalizer`. This part of the experimental script was then commented out and the same experiment was run with the custom normalizer. Both runs used Whisper large-v3, Czech Common Voice 17, the test split and 9,067 samples. The conditions tested were 16 kHz, resampling 8 -> 16 kHz, a 4 kHz low-pass filter and the telephone band 300-3400 Hz.

The resulting JSONL files and summaries were identical. On this Czech dataset, both normalizers therefore led to the same WER and CER values, and normalization was not the cause of the different results.

The cause was later found in the version of the `transformers` library: versions 4.x and 5.x gave different results in the same experiment.

## Archive

The `wer_experiment_archive/` folder contains the script, the runner and the results of both runs:

- `wer_experiment_260620_2312_BasicTextNormalizer/`
- `wer_experiment_260621_0113_custom_normalize_text/`

## Quick check

The `compare_normalizers.py` script compares both normalizers on a small set of data:

```bash
python3 compare_normalizers.py
```
