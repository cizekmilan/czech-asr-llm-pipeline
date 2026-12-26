#!/usr/bin/env python3
# Spouští historický test cloudových ASR služeb.

import json
import os
import time
from pathlib import Path
import subprocess


DATASET_DIR = Path("dataset")
CONVERTED_AUDIO = Path(DATASET_DIR / f"converted")
TRANSCRIPTS_DIR = Path(DATASET_DIR / f"transcripts")

DATASET_DIR.mkdir(exist_ok=True)
CONVERTED_AUDIO.mkdir(exist_ok=True)
TRANSCRIPTS_DIR.mkdir(exist_ok=True)



def convert_to_16k(input_file: Path, output_file: Path):
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(input_file),
            "-ac",
            "1",
            "-ar",
            "16000",
            str(output_file),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def test_openai(audio_file: Path, transcript_file: Path):
    print("=========================================")
    print("OPENAI")
    print("=========================================")
    try:
        if Path(transcript_file).exists():
            start = time.perf_counter()
            transcript = Path(transcript_file).read_text(encoding="utf-8")
            elapsed = time.perf_counter() - start

            print()
            print("Elapsed:")
            print(f"{elapsed:.2f} (API skipped; loaded from {transcript_file})")
            print()
            print("Transcript:")
            print(transcript)
            print()
            print("Full response:")
            print(f"API skipped; transcript file already exists: {transcript_file}")
            print()
            return

        from openai import OpenAI

        start = time.perf_counter()
        client = OpenAI(api_key=OPENAI_API_KEY)
        with open(audio_file, "rb") as audio:
            response = client.audio.transcriptions.create(
                model="gpt-4o-transcribe",
                file=audio,
                response_format="json",
            )
        elapsed = time.perf_counter() - start

        transcript = getattr(response, "text", "")
        Path(transcript_file).write_text(transcript, encoding="utf-8")
        response_json = response.model_dump() if hasattr(response, "model_dump") else response

        print()
        print("Elapsed:")
        print(elapsed)
        print()
        print("Transcript:")
        print(transcript)
        print()
        print("Full response:")
        print(json.dumps(response_json, ensure_ascii=False, indent=2, default=str))
    except Exception as e:
        print()
        print("ERROR:")
        print()
        print(e)
    print()


def test_elevenlabs(audio_file: Path, transcript_file: Path):
    print("=========================================")
    print("ELEVENLABS")
    print("=========================================")
    try:
        if Path(transcript_file).exists():
            start = time.perf_counter()
            transcript = Path(transcript_file).read_text(encoding="utf-8")
            elapsed = time.perf_counter() - start

            print()
            print("Elapsed:")
            print(f"{elapsed:.2f} (API skipped; loaded from {transcript_file})")
            print()
            print("Transcript:")
            print(transcript)
            print()
            print("Full response:")
            print(f"API skipped; transcript file already exists: {transcript_file}")
            print()
            return

        from elevenlabs.client import ElevenLabs

        start = time.perf_counter()
        client = ElevenLabs(api_key=ELEVENLABS_API_KEY)
        with open(audio_file, "rb") as audio:
            response = client.speech_to_text.convert(
                file=audio,
                model_id="scribe_v2",
            )
        elapsed = time.perf_counter() - start

        transcript = getattr(response, "text", "")
        Path(transcript_file).write_text(transcript, encoding="utf-8")
        response_json = response.model_dump() if hasattr(response, "model_dump") else response

        print()
        print("Elapsed:")
        print(elapsed)
        print()
        print("Transcript:")
        print(transcript)
        print()
        print("Full response:")
        print(json.dumps(response_json, ensure_ascii=False, indent=2, default=str))
    except Exception as e:
        print()
        print("ERROR:")
        print()
        print(e)
    print()


def test_google(audio_file: Path, transcript_file: Path):
    print("=========================================")
    print("GOOGLE")
    print("=========================================")

    try:
        if Path(transcript_file).exists():
            start = time.perf_counter()
            transcript = Path(transcript_file).read_text(encoding="utf-8")
            elapsed = time.perf_counter() - start

            print()
            print("Elapsed:")
            print(f"{elapsed:.2f} (API skipped; loaded from {transcript_file})")
            print()
            print("Transcript:")
            print(transcript)
            print()
            print("Full response:")
            print(f"API skipped; transcript file already exists: {transcript_file}")
            print()
            return

        from google.api_core.client_options import ClientOptions
        from google.cloud.speech_v2 import SpeechClient
        from google.cloud.speech_v2.types import cloud_speech
        from google.oauth2 import service_account
        from google.protobuf.json_format import MessageToDict

        LOCATION = "eu"

        credentials = service_account.Credentials.from_service_account_file(
            GOOGLE_APPLICATION_CREDENTIALS
        )

        project_id = credentials.project_id

        if not project_id:
            raise RuntimeError("Unable to determine Google Cloud project_id.")

        client = SpeechClient(
            credentials=credentials,
            client_options=ClientOptions(
                api_endpoint=f"{LOCATION}-speech.googleapis.com"
            ),
        )

        with open(audio_file, "rb") as f:
            audio_content = f.read()

        request = cloud_speech.RecognizeRequest(
            recognizer=f"projects/{project_id}/locations/{LOCATION}/recognizers/_",
            config=cloud_speech.RecognitionConfig(
                auto_decoding_config=cloud_speech.AutoDetectDecodingConfig(),
                language_codes=["cs-CZ"],
                model="chirp_3",
            ),
            content=audio_content,
        )

        start = time.perf_counter()
        response = client.recognize(request=request)
        elapsed = time.perf_counter() - start

        transcript = ""

        if response.results:
            transcript = "\n".join(
                r.alternatives[0].transcript
                for r in response.results
                if r.alternatives
            )

        Path(transcript_file).write_text(
            transcript,
            encoding="utf-8",
        )

        response_json = MessageToDict(
            response._pb,
            preserving_proto_field_name=True,
        )

        print()
        print("Elapsed:")
        print(elapsed)
        print()
        print("Transcript:")
        print(transcript)
        print()
        print("Full response:")
        print(json.dumps(response_json, ensure_ascii=False, indent=2))

    except Exception as e:
        print()
        print("ERROR:")
        print()
        print(type(e).__name__)
        print(e)

        if hasattr(e, "errors"):
            print()
            print("Errors:")
            print(e.errors)

    print()


def test_mistral(audio_file: Path, transcript_file: Path):
    print("=========================================")
    print("MISTRAL")
    print("=========================================")
    try:
        if Path(transcript_file).exists():
            start = time.perf_counter()
            transcript = Path(transcript_file).read_text(encoding="utf-8")
            elapsed = time.perf_counter() - start

            print()
            print("Elapsed:")
            print(f"{elapsed} (API skipped; loaded from {transcript_file})")
            print()
            print("Transcript:")
            print(transcript)
            print()
            print("Full response:")
            print(f"API skipped; transcript file already exists: {transcript_file}")
            print()
            return

        try:
            from mistralai.client import Mistral
        except ImportError:
            from mistralai import Mistral

        start = time.perf_counter()
        client = Mistral(api_key=MISTRAL_API_KEY)
        # model Transcribe v2: https://docs.mistral.ai/models/model-cards/voxtral-mini-transcribe-26-02
        with open(audio_file, "rb") as audio:
            response = client.audio.transcriptions.complete(
                model="voxtral-mini-2602",
                file={
                    "file_name": Path(audio_file).name,
                    "content": audio,
                },
            )
        elapsed = time.perf_counter() - start

        transcript = getattr(response, "text", "")
        Path(transcript_file).write_text(transcript, encoding="utf-8")
        response_json = response.model_dump() if hasattr(response, "model_dump") else response

        print()
        print("Elapsed:")
        print(elapsed)
        print()
        print("Transcript:")
        print(transcript)
        print()
        print("Full response:")
        print(json.dumps(response_json, ensure_ascii=False, indent=2, default=str))
    except Exception as e:
        print()
        print("ERROR:")
        print()
        print(e)
    print()


def test_uwebasr(audio_file: Path, transcript_file: Path):
    import requests

    UWEBASR_URL = "https://uwebasr.zcu.cz/api/v2/lindat/malach/cs"

    print("=========================================")
    print("UWebASR / Adapted ZipFormer (2026+)")
    print("=========================================")

    try:
        if Path(transcript_file).exists():
            transcript = Path(transcript_file).read_text(encoding="utf-8")

            print("\n(API skipped, transcript loaded from cache)\n")
            print(transcript)
            return

        with open(audio_file, "rb") as f:

            files = {
                "audio": (
                    Path(audio_file).name,
                    f,
                    "audio/wav",
                )
            }

            start = time.perf_counter()

            response = requests.post(
                UWEBASR_URL,
                files=files,
                timeout=300,
            )

            elapsed = time.perf_counter() - start

        print(f"\nElapsed: {elapsed:.2f} s\n")

        response.raise_for_status()
        transcript = " ".join(
            line.strip()
            for line in response.text.splitlines()
            if line.strip()
        )

        print("\nTranscript:\n")
        print(transcript)

        if transcript:
            Path(transcript_file).write_text(
                transcript,
                encoding="utf-8",
            )

    except Exception as e:
        print("\nERROR\n")
        print(type(e).__name__)
        print(e)

    print()


if __name__ == "__main__":
    AUDIO_FILES = sorted(DATASET_DIR.glob("*.wav"))

    for audio_file in AUDIO_FILES:
        stem = audio_file.stem

        # ffmpegem převedené audio na sampling_rate = 16 kHz (mono), s tím dál pracuji, ne s originálem
        audio_file_16k = CONVERTED_AUDIO / f"{stem}_16k.wav"
        convert_to_16k(audio_file, audio_file_16k)

#        test_openai(
#            audio_file_16k,
#            TRANSCRIPTS_DIR / f"{stem}_openai.txt",
#        )

        test_elevenlabs(
            audio_file_16k,
            TRANSCRIPTS_DIR / f"{stem}_elevenlabs.txt",
        )

#        test_google(
#            audio_file_16k,
#            TRANSCRIPTS_DIR / f"{stem}_google.txt",
#        )

#        test_mistral(
#            audio_file_16k,
#            TRANSCRIPTS_DIR / f"{stem}_mistral.txt",
#        )

#        test_uwebasr(
#            audio_file_16k,
#            TRANSCRIPTS_DIR / f"{stem}_uwebasr.txt",
#        )
