# E000 – baseline of the models without tuning

These are the shared reference evaluations of the original Whisper models without fine-tuning. The results serve as the baseline for experiments 001–008.

## Summary table

All values come from full splits:

| ID | Dataset | Split | Samples | Model | WER | CER | WER norm. | CER norm. | Run time |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| E000-1 | Common Voice 17 | `test` | 9,067 | `openai/whisper-large-v3` | 12.19% | 3.24% | 9.61% | 2.74% | 10,735 s** |
| E000-2 | Common Voice 17 | `test` | 9,067 | `openai/whisper-small` | 42.48% | 12.50% | 39.70% | 11.80% | 10,735 s |
| E000-3 | Common Voice 17 | `test` | 9,067 | `openai/whisper-medium` | 24.23% | 6.84% | 21.35% | 6.24% | 10,735 s** |
| E000-6 | Common Voice 17 | `validation` | 9,009 | `openai/whisper-small` | 40.09% | 11.01% | 37.16% | 10.23% | 1,518 s |
| E000-7 | Common Voice 17 | `validation` | 9,009 | `openai/whisper-medium` | 22.85% | 6.27% | 20.05% | 5.65% | 7,950 s |
| E000-8 | Common Voice 17 | `validation` | 9,009 | `openai/whisper-large-v3` | 11.76% | 3.06% | 9.21% | 2.55% | 9,415 s |
| E000-4 | ParCzech4Speech | `validation` | 20,428 | `openai/whisper-large-v3` | 16.48% | 5.83% | 8.75% | 4.44% | 27,545 s** |
| E000-5 | ParCzech4Speech | `validation` | 20,428 | `openai/whisper-small` | 59.93% | 31.01% | 51.99% | 28.84% | 27,545 s** |

\*\* This is the total run time of all three models, the log does not list the times of the individual models. The run took 10,735 s for CV17 and 27,545 s for ParCzech.

## Interpretation

- The CV17 baseline is evaluated on the whole test split of 9,067 samples.
- To compare the course of training, a CV17 baseline on the whole validation split of 9,009 samples is included for all three models as well.
- The ParCzech baseline is evaluated on the whole validation split of 20,428 samples.
- The `large-v3` model is much better than `small` on both datasets.
- These results are suitable as a starting point for comparing the benefit of tuning on the same dataset and split.
- For comparisons, use mainly the normalized WER. The raw WER and CER complete the picture of how normalization affects the results.

## Agreed evaluation procedure

The main validation baseline for comparing the course of fine-tuning covers the whole CV17 validation split (9,009 samples) for Whisper-small, Whisper-medium and Whisper-large-v3. It is compared with the validation WER after each epoch. For older experiments with a limited validation subset, the size of the subset is given with the result, and separate baselines for these subsets are not computed.

The CV17 test split (9,067 samples) remains a separate, independent final evaluation. ParCzech uses the validation split as its main evaluation split, because there is no corresponding separate test result for it.

## Source files

- CV17 test: `cv17_test_baseline_small.*`, `cv17_test_baseline_medium.*`, `cv17_test_baseline_large-v3.*`
- CV17 validation: `cv17_validation_baseline_small.*`, `cv17_validation_baseline_medium.*`, `cv17_validation_baseline_large-v3.*`
- ParCzech per-sample reports:
  - `parczech_validation_baseline_large-v3.*`
  - `parczech_validation_baseline_small.*`

The models are not part of Git. They are stored in an external model storage.
