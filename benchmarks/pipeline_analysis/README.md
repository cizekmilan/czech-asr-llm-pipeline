# Analysis of the pipeline results

These scripts work with the stored runs in `benchmarks/asr_eval/output` (without new inference) and support the numbers in chapter 8 of the thesis. The generated reports are in Czech.

## CV17 – `analyze_cv17.py`

The script compares the final pipeline transcript (`20261026_025411_cv17_starnet_asr_api`) with standalone runs of Parakeet TDT 0.6B v3 and Whisper large-v3 (Faster Whisper) on the same 9,067 samples:

    python analyze_cv17.py > results_cv17.md

It computes:

- corpus-level WER/CER on the whole split, on the first 500 samples (used for tuning the LLM prompt, chapter 7.5.6) and on the remaining 8,567,
- the "ideal choice" (oracle), which takes the variant with fewer errors for each sample (4.08% in the thesis),
- a paired bootstrap of the difference pipeline − model (10,000 resamples, seed 42),
- WER by sentence length (chart in chapter 8),
- `examples_cv17.md` – examples where the result was better or worse than the standalone models (categories A–D).

Limitation: the variants of the individual models inside the pipeline are not stored during the run. The standalone benchmark runs of the models are used instead (Whisper decodes with beam_size 5 in the benchmark and with 9 in the pipeline), so the oracle and the assignment of examples to categories are approximate.

## Main results (details in `results_cv17.md`)

The table shows WER on the whole split and on its two parts:

| Part of the split | Pipeline | Parakeet | Whisper | Oracle |
|---|---|---|---|---|
| whole split (9,067) | 4.43% | 6.27% | 9.39% | 4.08% |
| first 500 (prompt tuning) | 5.47% | 7.67% | 11.81% | 4.71% |
| remaining 8,567 (no tuning) | 4.37% | 6.20% | 9.26% | 4.05% |

Difference pipeline − Parakeet: −1.85 percentage points (95% CI −2.06 to −1.64, p < 0.001). On the 8,567 samples not used for tuning it is −1.83 points (−2.05 to −1.61, p < 0.001).

## Own dataset of phone calls – `analyze_local.py`

The script analyzes a pipeline run on 183 calls:

    python analyze_local.py --analysis-dir /path/to/asr_analysis \
        --run output/20261113_001807_local_starnet_asr_api > results_local.md

The input is the run (`output/20261113_001807_local_starnet_asr_api`, the same configuration as in chapter 8: beam_size 9, no diarization, cache turned off) and the JSON files that the service stored in `ASR_ANALYSIS_DIR` during the run (`my_asr/llm_refiner.py`, `write_asr_analysis`). For each shared speech chunk they contain the transcript variants of Parakeet and Whisper and the final text of the language model. **They contain transcripts of calls with personal data and are therefore not part of the repository** (the archive is stored outside of it). The script prints only aggregate values. The JSON files are matched to recordings by audio length and the lowest WER against the reference. The text assembled from the JSON files matches the output of the service in the run (WER 25.92% in both cases).

The script computes the corpus-level WER/CER of the result and of both variants, a paired bootstrap over recordings (10,000 resamples, seed 42) for the contribution of segmentation (variant in the pipeline − standalone model from the benchmark) and of the language model (result − variant), and an analysis of how much the final text takes over from each variant.

## Main results (details in `results_local.md`)

The table compares the pipeline, its two variants and the standalone models:

| Transcript | WER | CER |
|---|---|---|
| Pipeline (final transcript) | 25.92% | 15.92% |
| Whisper variant in the pipeline | 25.29% | 14.76% |
| Parakeet variant in the pipeline | 32.37% | 18.48% |
| Whisper large-v3 (Faster Whisper) – benchmark | 32.16% | 22.55% |
| Parakeet TDT 0.6B v3 – benchmark | 40.88% | 26.23% |

- Segmentation (shared chunks ≤ 29 s): Whisper −6.86 points (95% CI −8.35 to −5.46), Parakeet −8.51 points (−10.59 to −7.02) compared with the standalone models from the benchmark.
- Language model: −6.45 points against the Parakeet variant (−7.19 to −5.75), +0.63 points against the Whisper variant (+0.02 to +1.21, p = 0.042). On phone calls the result is slightly worse than the better variant.
- The final text is closer to the Whisper variant in 83% of the chunks. Where the variants differ, it mostly takes over words from the Parakeet variant (63% of substitutions, 89% of insertions).

## Comparison with cloud services – `analyze_cloud.py`

The script runs a paired bootstrap over recordings (10,000 resamples, seed 42) of the difference pipeline − cloud service on the own dataset. It uses the pipeline run `20261026_000224_local_starnet_asr_api` (WER 25.93%, chapter 8.2 of the thesis):

    python analyze_cloud.py > results_cloud.md

| Service | ΔWER [points] | 95% CI | p |
|---|---:|---:|---:|
| Google Chirp 3 | +3.41 | −0.24 to +5.52 | 0.065 |
| ElevenLabs Scribe v2 | −0.72 | −2.25 to +0.72 | 0.352 |
| OpenAI gpt-transcribe | −3.81 | −4.73 to −2.94 | < 0.001 |
| UWebASR | −5.78 | −6.73 to −4.85 | < 0.001 |

## Simulation of extended text normalization – `normalization_simulation.py`

The script checks how corpus-level WER would change if both the reference and the transcript were standardized further after `BasicTextNormalizer`:

    python normalization_simulation.py > results_normalization.md

It simulates converting numbers written as digits to words (`num2words`, Czech, without inflection), removing filler words (eh, ehm, hm, hmm, mhm, mm, uh…) and both together. This is computed for the pipeline, Parakeet and Whisper on CV17, and also for the cloud services on the own dataset. The script prints only aggregate values.

| WER [%] | basic | both | change |
|---|---|---|---|
| CV17 – pipeline | 4.43 | 4.41 | −0.01 |
| CV17 – Whisper large-v3 | 9.39 | 9.18 | −0.21 |
| own dataset – pipeline | 25.92 | 24.29 | −1.63 |
| own dataset – Google Chirp 3 | 22.52 | 21.11 | −1.42 |
| own dataset – OpenAI gpt-transcribe | 29.74 | 27.84 | −1.90 |

On CV17, filler words and digits are practically absent from the references. On the own dataset (1,328 filler words and 1,169 tokens with a digit in 74,215 reference words), WER drops for all systems by 1.3–1.9 points without changing their order. The evaluation therefore kept the uniform `BasicTextNormalizer` normalization.
