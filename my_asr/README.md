# my_asr

The `my_asr` project is a prototype of an ASR API with long-running workers. It accepts audio through a REST API, stores jobs in an SQLite/Redis queue and returns the transcript once a worker has processed it.

## Main parts

- `api.py` – the HTTP API: creating, querying and canceling jobs.
- `worker.py` – loads the models and processes jobs from the queue.
- `asr_pipeline.py` – the ASR models, their cache and the assembly of transcript variants.
- `llm_refiner.py` – optional post-processing of candidate transcripts with an LLM.
- `db.py`, `job_queue.py`, `enums.py` – the database, the queue and shared constants.
- `deploy/` – systemd units and deployment scripts.
- `tests/` – unit tests; run them from the `my_asr` folder with `python -m unittest discover -s tests`.
- `scripts/` – helper scripts for the API, Redis and SQLite, and the demo client `submit_and_wait.sh` (run them from the `scripts` folder, they use `../.env`); demo recordings are in `scripts/demo_data/`.

## Diarization and request options

A request may contain the `diarization` option. The default value is `true`. With `diarization=false`, no diarization is performed at all and the output contains no speakers. This mode is also used for the ASR benchmarks.

The `num_speakers` option gives the number of speakers for diarization (default `2`, `0` = pyannote estimates the number).

Diarization runs separately through pyannote (`DIARIZATION_MODEL`, by default `pyannote/speaker-diarization-community-1`, which requires pyannote.audio 4.x; it is a gated repository on Hugging Face and needs `HF_TOKEN`) and does not interfere with ASR or the LLM. Pyannote telemetry is turned off in the service (`PYANNOTE_METRICS_ENABLED=false`). The LLM refines the text in the same way as without diarization, and speakers are assigned only to the result (`diarization.py`): Parakeet's words get a speaker according to their time overlap with the pyannote segments, the final LLM text is aligned to them word by word and split where the speaker changes. The output has one line per speaker turn in the form `[SPEAKER_00] text`. Speakers are numbered in the order in which they first speak.

Other optional parameters are stored in a single database field, `options_json`, so that a new option does not require a new column.

## Result cache

The result cache is controlled by the `USE_CACHE` environment variable and the default value is `false`. After receiving any valid audio, the API always computes and stores its SHA-256 hash. With `USE_CACHE=true`, the hash is used to look up a finished result with the same content and the same options in `options_json`. On a cache hit, a new job is created directly in the `completed` state with the flag `cache_hit=true`, and neither the worker nor the LLM runs again.

The `/stats` endpoint always returns `cache_hits` and `cache_hit_rate` as well. The number of hits is kept even if the cache is turned off later. In that case, no new hits are added.

For benchmarks and for comparing changes in the pipeline, the cache should stay turned off:

```dotenv
USE_CACHE=false
```

The cache does not handle identical uploads received at the same time. If they arrive at the same moment, both may be queued before the first result is finished.

## Models and VRAM

The worker loads the models at startup and shares a loaded model between jobs. The current experimental configuration uses Parakeet TDT and Faster-Whisper large-v3, optionally with a third variant, Faster-Whisper in `translate` mode. The VRAM in use also includes the `BAAI/bge-m3` model if the SemDist metric is active.

In the current setup, Parakeet TDT v3 does not accept an explicit language parameter and relies on automatic detection. Faster-Whisper is given the language explicitly according to the configuration.

## Shared VAD chunks (experimental)

The audio is first split by Silero VAD into speech regions (each at most 60 s long) and both models transcribe the same regions. Neighboring regions are merged into chunks of at most `SHARED_CHUNK_MAX_SEC` (29 s, one Whisper window), but not across a pause longer than `SHARED_CHUNK_MAX_GAP_SEC` (2 s). Chunks shorter than `SHARED_CHUNK_MIN_SEC` (5 s) are attached to the closer neighbor if the pause is at most `SHARED_CHUNK_SHORT_MAX_GAP_SEC` (5 s). Short standalone regions led to wrong automatic language detection in Parakeet and to hallucinations in Whisper.

- Parakeet TDT receives individual chunks, never the whole recording, so VRAM does not grow with the length of the audio. Chunks are passed in groups in one `transcribe()` call, but the model processes them `PARAKEET_BATCH_SIZE` at a time.
- Faster-Whisper receives the whole audio and a list of chunks in `clip_timestamps`. It decodes only these chunks, does not use its own VAD, and the context (`condition_on_previous_text`) carries over chunk boundaries.
- The LLM refiner pairs the variants by the chunk they come from, not by word times. The target segment for the LLM is a chunk, and chunks without a transcript are left out.

The mode can be turned off for an A/B comparison with the original pairing by word times:

```dotenv
ASR_SHARED_CHUNKS=true          # false = original behavior
PARAKEET_CHUNKS_PER_CALL=32     # chunks in one transcribe() call
PARAKEET_BATCH_SIZE=1           # chunks processed by the model at once
SHARED_CHUNK_MAX_SEC=29         # max. length of a merged chunk
SHARED_CHUNK_MAX_GAP_SEC=2.0    # max. pause across which regions are merged
SHARED_CHUNK_MIN_SEC=5          # a shorter chunk is attached to a neighbor
SHARED_CHUNK_SHORT_MAX_GAP_SEC=5.0  # max. pause for attaching a short chunk
```

## LLM refiner

In the mode without diarization, the refiner receives candidate transcripts from the individual ASR models and the resulting text must stay in the target language. The prompt is conservative: it prefers an existing variant, takes it over unchanged when the variants agree, adds no content and keeps colloquial expressions. The English variant created by translation serves only as a hint about the meaning.

A longer transcript is sent to the LLM step by step in time windows. By default, one window corrects at most 180 seconds of text and adds 60 seconds of context before and after the target part. If needed, each time window is further divided into batches of at most 20 target segments, and each batch has its own context of ±60 seconds. The values can be changed in `.env` (for a deployed service in `deploy/.env-prod`):

```dotenv
LLM_WINDOW_SECONDS=180
LLM_CONTEXT_SECONDS=60
LLM_MAX_TARGET_SEGMENTS=20
```

Each segment is a target in exactly one window. Neighboring segments serve only as context, and the LLM must not return or change them. The outputs are put together by global segment IDs, and the refiner checks that no target segment is missing. If all ASR variants in the target window match exactly in the mode without diarization, the LLM call is skipped. If the LLM returns an incomplete list, the refiner keeps the valid answers and repeats the call once, only for the missing targets and with the same context. Invalid JSON or an invalid response structure triggers one repetition of the whole request. If the correction fails, the job ends with an error. The transcript is never silently replaced by the output of an ASR model.

## Deployment and systemd

Installation with the scripts in `deploy/` is described in the [main README](../README.md#installing-as-a-system-service).

The worker is started by the unit `deploy/whisper-worker@.service`. After installation, the unit is typically in `/etc/systemd/system/whisper-worker@.service` on the server and a worker instance is started, for example, as `whisper-worker@1.service`.

The default graphics card has the index `0`. For a deployed service, you can override `CUDA_VISIBLE_DEVICES` in `deploy/.env-prod`. During deployment, this file is copied to `/opt/whisper/.env`, which is loaded by the systemd unit. The `_test_worker.sh` script also uses the default index `0`, and you can override it, for example, with `CUDA_VISIBLE_DEVICES=1 ./_test_worker.sh`.

### Proxy

If your network requires an HTTP proxy, set it directly in the systemd template with `HTTP_PROXY`, `HTTPS_PROXY` and, if needed, `FTP_PROXY` and `NO_PROXY`. If the proxy is not needed or stops working, remove these lines or comment them out. Otherwise the worker may fail at startup with a `ProxyError` when loading a model from Hugging Face.

After changing the unit, run:

```bash
sudo systemctl daemon-reload
sudo systemctl restart whisper-worker@1.service
```

With more workers, restart all the instances concerned and check their state with `systemctl status` and the logs in `/var/log/whisper/worker-*.log`.
