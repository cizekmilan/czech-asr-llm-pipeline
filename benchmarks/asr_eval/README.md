# ASR Eval Benchmark

The benchmark compares local ASR models, inference engines and cloud services on the same data. It stores transcripts, text metrics and processing times. For local runs it can also track RAM, CPU and GPU VRAM. For remote services it measures the time of the API call.

## Running it

Run the commands from the `benchmarks/asr_eval` folder:

```bash
./run.sh --run configs/local_openai_whisper_large_v3.yaml
```

Basic options:

```bash
./run.sh --help
./run.sh --dry-run --no-cloud
./run.sh --run --no-cloud
./run.sh --run "cv17_openai_whisper_*.yaml" --no-cloud
python eval_asr.py --config configs/local_openai_whisper_large_v3.yaml
```

Without a configuration name, `run.sh` goes through all YAML files in `configs/` and runs those that have no output yet. When you pass a configuration or a pattern, existing outputs are skipped as well. To run the same configuration again, delete its output folder in `output/`. During a normal run the script keeps the latest finished output of each configuration and removes older finished copies.

The `--dry-run` option prints the plan, but even in this mode `run.sh` prepares the virtual environment and installs the required packages, so it is not free of side effects. The `--no-cloud` option leaves out the cloud configurations and also `starnet_asr_api`. The script sets `CUDA_VISIBLE_DEVICES=0`. For another card, change the value in `run.sh`.

The configurations are in `configs/`. Regular configurations process the whole dataset. The commented-out `max_samples` field shortens a trial run.

## Input data and folders

Local WAV files and reference transcripts are stored in `data/local/raw/`:

```text
data/local/raw/
  record01.wav
  record01_ref.txt
  record02.wav
  record02_ref.txt
```

Every WAV file needs a text file with the same name and the suffix `_ref.txt`. No manifest is used. You can extend the dataset with more pairs of a WAV file and its reference.

The `data/local/converted/` folder holds derived mono files sampled at 16 kHz. It is a cache that can be created again, not source data. The outputs of individual runs are stored in `output/`. Cloud transcripts and their metadata are in `data/cloud/<dataset>/<service>/<model>/`.

```text
output/
  YYYYMMDD_HHMMSS_<name>/
    config.yaml
    predictions.jsonl
    segments.jsonl
    metrics.json
    metrics.md
    resources.json
    failed.jsonl
```

The cloud runner creates WAV segments only temporarily and removes them after the request. Raw responses of the services are not normally stored.

## Datasets and audio preparation

The benchmark accepts a local dataset (`local_dir`) and Common Voice from Hugging Face. Both pass mono audio sampled at 16 kHz to the runners, with the `float32` data type.

The local loader goes through `data/local/raw/`, finds the WAV files and loads the matching `*_ref.txt`. If a WAV file has a different sampling rate or more channels, a mono 16 kHz version is prepared in `data/local/converted/`. An outdated derived file is created again when the source WAV changes. Local models do not cache the ASR result, though: every run performs a new inference.

Example configuration for Common Voice 17:

```yaml
dataset:
  type: common_voice
  name: cv17
  dataset: fixie-ai/common_voice_17_0
  data_dir: cs
  split: test
  streaming: true
  # max_samples: 20
```

The dataset is loaded with `datasets.load_dataset`. With `streaming: true`, samples are loaded one by one. The audio may be available only as an array in memory, without a path to a WAV file. The benchmark therefore resamples it in memory with `scipy.signal.resample_poly` and writes nothing to `data/local/converted/`. The reference text is read from the column given in `text_column`, which is usually `sentence` for Common Voice. The short `dataset.name`, for example `cv17`, is used in the names of outputs and in the cache.

The dataset determines where the audio and the reference come from. The runner determines which model or inference engine transcribes the audio. One combination is one configuration in `configs/`, for example Common Voice with `openai_whisper` or local data with `faster_whisper`.

## Runners

The available adapters include:

- `openai_whisper` – the OpenAI Whisper reference library,
- `faster_whisper` – Whisper through CTranslate2,
- `whisper_hf` – Transformers and Hugging Face,
- `whisper_cpp` – the external whisper.cpp binary,
- `voxtral_local` – local Mistral Voxtral through Transformers,
- `parakeet_tdt` and `parakeet_rnnt` – NVIDIA NeMo Parakeet,
- `canary` – NVIDIA Canary,
- `nemotron_transcribe` – local NVIDIA Nemotron-3.5-Transcribe through Transformers,
- `qwen3_asr` – Qwen3-ASR through Transformers,
- `qwen3_asr_transformers` – Qwen3-ASR-CS through the native multimodal API of Transformers,
- `starnet_asr_api` – this project's own ASR service through its REST API,
- `telegram_tinyasr` – Telegram TinyASR through its persistent C wrapper,
- `cloud_*` – Google, OpenAI, Mistral, ElevenLabs and UWebASR; ElevenLabs covers Scribe v2 and v3.

The `nemotron_transcribe` runner requires `transformers>=5.22`. The shared environment installed by `run.sh` limits Transformers to versions below 5, so run Nemotron in a separate environment with the required version.

The `qwen3_asr_transformers` runner requires `transformers>=5.13`. Since `run.sh` restores the shared dependencies with a version below 5 on every start, run the Qwen configurations in a separate environment.

## Segmentation

The `fixed` method splits the audio into parts of equal length given by `max_segment_seconds`. A value of 30, for example, creates the parts 0–30 s, 30–60 s and so on, and the last one may be shorter. The method does not look for silence, so a boundary may fall in the middle of a word.

The `silero_vad` method finds speech regions with the pretrained Silero VAD model. The parameters `threshold`, `min_speech_duration_ms`, `min_silence_duration_ms` and `speech_pad_ms` control the sensitivity, the minimum length of speech and silence, and the padding around a segment. Regions that are too long are limited by `max_segment_seconds`. This method needs the `silero-vad` and `torch` packages.

Cloud configurations mostly use Silero VAD, and fixed splitting remains available as a control variant. The `faster_whisper` runner and the cloud runners receive segments prepared by the benchmark. For `openai_whisper` the benchmark segmentation is turned off: the library receives the whole standardized audio and processes long recordings with its own windows.

The predictions of individual segments are joined into one text and compared with the whole reference. The `segment_coverage` value is the share of the signal passed on in segments. For fixed splitting a value close to 1 is expected.

## Metrics and times

WER, CER, SemDist, RTF, RTFx and segment coverage are stored for each sample and for the whole run. `RTF` is the processing time divided by the audio length, `RTFx` is the audio length divided by the processing time.

The `total_inference_elapsed_sec` value adds up the times of inference or API calls and is used for RTF/RTFx. The `total_benchmark_elapsed_sec` value measures the real duration of the run including dataset loading, preparation, writing outputs and waiting between samples. The time needed to load a local file does not count towards RTFx.

For `starnet_asr_api`, the processing time is the `processing_seconds` value returned by the server, which does not include the time the client waits in the queue. For the other cloud services, the time covers the whole API call, including network communication and waiting for the response. When a valid cloud cache is used, the original API time stored in the metadata is taken over.

## Cloud cache and repeated runs

The cache is separated by dataset, service and model:

```text
data/cloud/<dataset>/<service>/<model>/
  transcripts/   TXT transcripts
  metadata/      JSON metadata for each transcript
```

Among other things, the metadata contain the service, model, language, sample identifier, segment boundaries, hash of the WAV file, hash of the reference and the time of the API request. For every sample, the benchmark checks whether the transcript and metadata match the current input and configuration.

If the WAV file, reference, service, model, language or segment boundaries change, the cache is no longer valid and the runner calls the API again. When the WAV file changes, old transcripts and metadata of segments that no longer match the new audio are removed as well. A change of the reference alone does not require a new audio conversion, but it does trigger new cloud processing. With a valid cache the API is not called and the benchmark recalculates the metrics from the stored transcript.

Every run creates a new folder in `output/`. Local models compute the transcript again on every start. For a new report from a cloud run, just delete the outputs concerned, the cache stays in place. If you want to call the cloud API again, delete the cache folder of that particular combination of dataset, service and model. Deleting the whole `data/cloud/` folder forces new requests for all services and may cause additional costs.

Examples of deleting in PowerShell, run from the `benchmarks/asr_eval` folder:

```powershell
Remove-Item .\output\* -Recurse -Force
Remove-Item .\data\cloud\local_starnet\elevenlabs\scribe_v2 -Recurse -Force
```

You can delete the folder of any other model in the same way, for example `google/chirp_3` or `mistral/voxtral-mini-2602`.

## Outputs and how to read them

The `config.yaml` file is a copy of the configuration used. The `predictions.jsonl` file contains one record per successfully processed sample: identifier, audio path, length, reference, prediction, normalized texts, metrics, times and a resource summary. Records are written continuously. The `segments.jsonl` file contains the boundaries, length, prediction and time of each segment.

The `metrics.json` and `metrics.md` files summarize the run. WER, CER, MER, WIL and WIP are computed over all successful samples together (corpus-level), not as an average of the values for individual samples. Each sample therefore contributes in proportion to the number of words in its reference, or characters in the case of CER. Individual results are in `predictions.jsonl`. In contrast, `mean_semdist` and `mean_semantic_similarity` are averages over samples. When the run finishes, `metrics.md` is also printed to the console.

The `resources.json` file contains resource measurements per sample. For local models it can include peak RAM, CPU and GPU VRAM. The monitor watches the benchmark process and its children, so the measured VRAM may include other models loaded in the process. If SemDist is computed, the `BAAI/bge-m3` model stays in memory. With `device: auto` it uses CUDA when available. The resulting VRAM therefore may not correspond to the ASR model alone.

For `starnet_asr_api`, the local monitor watches only the benchmark client. It does not measure the resources of the remote worker. Those have to be checked on the server, for example with `nvidia-smi`. Keep the same SemDist setting when comparing local models.

The `failed.jsonl` file contains samples that could not be processed, together with the error text. An ordinary runner exception is recorded and the benchmark continues. Failed samples have no prediction and no text metrics, and `sample_count` and the metrics include only samples that finished successfully. When comparing runs, always check `failed_count` too. The total audio length and RTF/RTFx are also computed only from successful samples, while the total run time covers the whole benchmark.

A process crash, for example when the GPU runs out of memory, the system kills the process or you interrupt it manually, may not show up in `failed.jsonl`. In that case `predictions.jsonl` may contain only the records finished before the crash, and the summary files may be missing or incomplete.

## Starnet API and the LLM refiner

The `starnet_asr_api` runner returns the result of the server pipeline, not necessarily the output of a single ASR model. The pipeline can create several variants, typically from Parakeet and Faster-Whisper, and pass them to the LLM refiner. The text in `predictions.jsonl` and in the `transcription_text` field may therefore also include consolidation by the LLM.

For long recordings the refiner receives a lot of text and many segments. It may repeat or leave out parts, change their order or add content. A higher WER therefore does not have to come from acoustic recognition alone. To evaluate pure ASR quality, compare the variants before the refiner, or state that the measurement covers the combination of ASR and the consolidation that follows.

When Parakeet processes a long recording in one piece, it can hit the GPU memory limit. Splitting it into shorter parts can reduce peak usage, but it changes the number of requests and may affect the transcript at segment boundaries.

## Decoding

The basic decoding parameters are set in the individual runners and are added to YAML only when an override is needed. Where the library supports it, transcription is deterministic: temperature 0, the transcribe task, Czech, and random sampling turned off.

The `openai_whisper` runner also uses `condition_on_previous_text=False`, `without_timestamps=True` and `beam_size=5`. The `faster_whisper` runner is set to `temperature=0`, `beam_size=5`, `condition_on_previous_text=False` and `vad_filter=False`, because the benchmark takes care of segmentation.

The same parameter values may not have the same effect in different engines, so parameters are not unified at the cost of changing how a library behaves. When interpreting the results, state the runner, the model and the versions of the libraries used. The parameters are not tuned on the test split.

## NVIDIA Nemotron-3.5-Transcribe

The configurations `configs/cv17_nemotron_transcribe_30b_a4b.yaml` and `configs/local_nemotron_transcribe_30b_a4b.yaml` run the local NVIDIA Nemotron-3.5-Transcribe model. The run on Common Voice 17 processed 9,067 samples (WER 0.066, CER 0.022), the run on the project's own dataset 183 samples (WER 0.759, CER 0.529). Summary results are in `output/summary.md` and `output/summary.tsv`.

The model needs a large GPU. Peak VRAM usage, including the SemDist model, was 62.6 GiB on Common Voice 17 and 69.4 GiB on the project's own dataset.

The configurations expect a local copy of the model in `models/hf/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`. Remove `model_path` to load it from Hugging Face instead.

Do not start it with `run.sh`, which installs Transformers below version 5 again on every start. Prepare a separate environment and run the benchmark directly from the `benchmarks/asr_eval` folder:

```bash
python3.12 -m venv ~/venv-nemotron
source ~/venv-nemotron/bin/activate
pip install -r requirements.txt
pip install "transformers>=5.22"
CUDA_VISIBLE_DEVICES=0 python eval_asr.py --config configs/cv17_nemotron_transcribe_30b_a4b.yaml
```

## ElevenLabs Scribe v3

The configuration `configs/local_cloud_elevenlabs_scribe_v3.yaml` uses the ElevenLabs cloud runner on the project's own dataset. It processed 183 samples without a failure (WER 0.221, CER 0.139). The outputs of the run are in `output/20261122_235332_local_cloud_elevenlabs_scribe_v3/`, with transcripts redacted for the public version.

## Voxtral on Common Voice 17

The configurations `configs/cv17_voxtral_mini.yaml` and `configs/cv17_voxtral_small.yaml` are ready for local Voxtral. The runner loads the model from `model_path` with `AutoProcessor` and `VoxtralForConditionalGeneration`. The language is set to Czech and generation is deterministic.

Voxtral Mini 3B is suitable for a first test on a single GPU. Voxtral Small 24B is much more demanding and needs about 48 GB of VRAM plus overhead in full precision. Depending on the hardware available, it may require quantization, CPU offload or a larger GPU.

## whisper.cpp

The whisper.cpp engine is built as a separate binary. On a machine with CUDA you can use, for example:

```bash
git clone https://github.com/ggml-org/whisper.cpp.git
cd whisper.cpp
cmake -B build -DGGML_CUDA=1 -DCMAKE_CUDA_ARCHITECTURES="86"
cmake --build build -j --config Release
```

The runner configuration points to the folder with the binary and to the folder with the models. Adjust the paths to your installation:

```yaml
model:
  runner: whisper_cpp
  name: whisper.cpp-large-v3
  model: large-v3
  binary_path: /path/to/whisper.cpp/build/bin
  model_path: /path/to/whisper.cpp/models
  language: cs
```

If the model `ggml-<model>.bin` is missing, the runner calls the `models/download-ggml-model.sh` script. The benchmark does not need any export steps, such as generating a CoreML model. Czech requires multilingual models such as `base`, `small`, `medium`, `large-v3` or `large-v3-turbo`, not the variants with the `.en` suffix. The GPU is selected with the `CUDA_VISIBLE_DEVICES` environment variable. Do not add `gpu_device` to the configuration.

## Telegram TinyASR

Telegram TinyASR is not a Transformers model. It uses its own Rust/C runtime
and the multilingual `pl-cs-sk.tzf` model. The repository contains a helper
under `prototypes/tinyasr/` that downloads the upstream project, installs the
user-local Rust toolchain, compiles the persistent server and prepares the
Czech model and VAD files.

The benchmark runner loads the model once and sends complete 16 kHz recordings
to the server. TinyASR performs its own VAD and internal splitting, so the
benchmark segmentation is disabled. Run `prototypes/tinyasr/install.sh` first,
then use `configs/cv17_telegram_tinyasr_pl_cs_sk.yaml` or
`configs/local_telegram_tinyasr_pl_cs_sk.yaml`.

## API keys

API keys do not belong in configurations or in the repository. The `run.sh` script loads the optional `api_keys.sh` file from the folder above the repository. If the file is not available, environment variables are used. You can set `STARNET_ASR_API_KEY`, `OPENAI_API_KEY`, `MISTRAL_API_KEY`, `ELEVENLABS_API_KEY` and `GOOGLE_APPLICATION_CREDENTIALS` in `api_keys.sh`. Details are in the [main README](../../README.md#api-keys-and-models).

Restrict access to the file to its owner. From the root folder of the repository, you can set the permissions like this:

```bash
cd ..
chmod 600 api_keys.sh
```
