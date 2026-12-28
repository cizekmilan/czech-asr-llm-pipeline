# Diarization check

This project verifies that the diarization mode of the my_asr service works as expected. It does not measure quality (there are no diarized references). It checks the consistency of the output and selects calls for manual listening. The test uses the local dataset of phone calls (`../asr_eval/data/local/raw`) with the default `num_speakers=2`.

## Running it

Run the check from the `benchmarks/diarization_check` folder through the wrapper. Like `asr_eval/run.sh`, it loads `api_keys.sh`, prepares the shared venv of the benchmarks and passes all parameters to `run_check.py`:

    ./run_check.sh --tag <label> \
        --plain-predictions ../asr_eval/output/<run>_local_starnet_asr_api/predictions.jsonl

You can also run it directly (`requests` and `STARNET_ASR_API_KEY` in the environment are enough):

    python run_check.py --tag <label>

- `--tag` – label of the run (tag/commit of the candidate), it becomes part of the folder name,
- `--plain-predictions` – optional; asr_eval output without diarization for comparing the text,
- `--num-speakers 0` – automatic estimate of the number of speakers,
- `--max-files N` – trial run,
- `--resume output/<run>` – continue an interrupted run.

The results are in `output/<date>_<tag>/`:

- `run.json` – run parameters, API version, client commit, thresholds,
- `results.jsonl` – API response (text, speaker_turns) and the result of the checks for each call,
- `summary.md`, `summary.json` – summary,
- `report.html` – listening view; clicking a turn plays the recording from its start. The audio is loaded by a relative path from `../asr_eval/data/local/raw`, so open the report from a checkout of the repository that contains the data.

To compare two runs (this also saves `compare_<A>.md` to the folder of run B):

    python compare.py output/<run A> output/<run B>

The report can be generated again with `python summarize.py output/<run>`.

## Checks (must pass)

All of these checks have to pass for every call:

| check | meaning |
|---|---|
| has_speaker_turns | the API returned `speaker_turns` |
| format_lines | every line of `transcription_text` has the form `[SPEAKER_xx] text` |
| lines_match_turns | the lines of text match `speaker_turns` (speaker and text) |
| speaker_count_ok | at most `num_speakers` speakers |
| labels_sequential | labels SPEAKER_00, 01… follow the order of first appearance |
| no_empty_turns | no turn without words |
| adjacent_speakers_differ | neighboring turns have different speakers (merging works) |
| times_valid | times do not decrease and stay within the length of the recording |

## Flags for listening (not errors)

The flags mark calls that are worth listening to:

| flag | default threshold |
|---|---|
| single_speaker | only one speaker in the call |
| minor_speaker_share | the participant who speaks less has < 5% of the words |
| high_switch_rate | > 20 speaker changes per minute |
| long_turn | a turn longer than 120 s |
| plain_mismatch | word agreement with the run without diarization < 0.90 |
| empty_transcript | empty transcript |

The thresholds can be changed with the `--th-*` parameters (e.g. `--th-minor-share 0.1`).

When listening manually, go through the flagged calls and a few random ones and focus on who speaks at the beginning, short reactions ("mhm", "ano") and words at the boundaries of turns.

## Tests

The checks have their own unit tests:

    python -m unittest tests.test_checks

## Measuring VRAM usage

The `vram_measure.py` script measures the GPU memory used by the my_asr worker processes during a full run over the local calls. The asr_eval benchmark measures resources only on the client side, so this measurement runs directly on the server (nvidia-smi every 1 s for each process). Run it as root on the server with my_asr deployed, through the wrapper (workers are restarted with systemctl):

    ./vram_measure.sh --tag vram_full                  # with diarization (load = run_check.py)
    ./vram_measure.sh --mode plain --tag vram_plain    # without diarization (load = asr_eval)

The procedure is: restart the workers, 180 s for loading the models, 60 s of idle state, load, evaluation. The `plain` mode runs `asr_eval` with a copy of `configs/local_starnet_asr_api.yaml` (its own `run.name` and output in the measurement folder), so that it does not touch the benchmark results. Available parameters: `--no-restart`, `--warmup`, `--idle`, `--config`, `--max-files`.

The results are in `output/<date>_<tag>/`:

- `summary.txt` – idle state after loading the models (median) and the maximum for each worker, maximum usage of each GPU,
- `workers.txt` – PID -> systemd unit,
- `gpu_apps.csv`, `gpu_total.csv` – memory usage of the processes and of the whole GPUs over time,
- `idle_end.txt` – end of the idle state (unix time), `run.log` – output of the run,
- `plain` mode: `config_plain.yaml` and the asr_eval output in `asr_eval/`; in `diar` mode the diarization check writes to its own folder `output/<date>_<tag>/` next to the measurement folder (because of the relative paths in report.html).

Measured values (one worker on a 16 GB GPU, 183 calls):

| run | after loading the models | maximum |
|---|---|---|
| `20261101_141456_vram_full` (with diarization; check in `20261101_141858_vram_full`) | 8,628 MiB | 10,932 MiB |
| `20261102_035625_vram_plain3` (without diarization) | 8,628 MiB | 8,866 MiB |

Diarization (pyannote) therefore raises the maximum by about 2 GiB. Both runs used an older version of the script (bash), but the measurement procedure was the same. For the run without diarization, only the output of the measurement is stored. The partial asr_eval output is not included (the SemDist calculation after inference failed because the GPU with the LLM ran out of memory, which did not affect the measurement).
