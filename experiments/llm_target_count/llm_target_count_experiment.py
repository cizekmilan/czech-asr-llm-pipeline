"""Porovná úplnost odpovědí LLM při 20, 15 a 10 cílových segmentech."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time

from dotenv import dotenv_values

# Benchmark musí používat stejný model a endpoint jako nasazený worker.
deployed_config = dotenv_values("/opt/whisper/.env")
for setting in ("LLM_API_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "LLM_TIMEOUT"):
    value = deployed_config.get(setting)
    if value is not None:
        os.environ[setting] = value

from llm_refiner import (
    LLM_MODEL,
    SYSTEM_PROMPT_ASR_ONLY,
    _collect_window_result,
    create_client,
)


LOG_PATH = Path(__file__).parent / "runtime_logs_before_llm_retry_deploy_20261024" / "worker-1.log"
OUTPUT_PATH = Path(__file__).parent / "llm_target_count_20261024.jsonl"
JOBS = {
    "audio_223s": "10f21bfb-bbfe-4e4b-bc6a-a0caf9799469",
    "audio_359s": "1040fd13-6a14-4108-b244-fba469da6f61",
}
REPETITIONS = 5
ORDERS = (
    (20, 15, 10),
    (15, 10, 20),
    (10, 20, 15),
    (20, 10, 15),
    (15, 20, 10),
)


def _original_llm_input(log_text: str, job_id: str) -> dict:
    job_marker = f"Job {job_id} - sending "
    job_start = log_text.index(job_marker)
    input_marker = "LLM input JSON (user message):\n"
    input_start = log_text.index(input_marker, job_start) + len(input_marker)
    payload, _ = json.JSONDecoder().raw_decode(log_text[input_start:])
    targets = [segment for segment in payload["segments"] if segment["scope"] == "target"]
    if len(targets) != 20:
        raise ValueError(f"Job {job_id} má v prvním okně {len(targets)} cílů místo 20")
    return payload


def _batches(payload: dict, limit: int):
    targets = [segment for segment in payload["segments"] if segment["scope"] == "target"]
    for offset in range(0, len(targets), limit):
        batch = targets[offset:offset + limit]
        target_ids = {segment["id"] for segment in batch}
        request_payload = {
            **payload,
            "segments": [
                {**segment, "scope": "target" if segment["id"] in target_ids else "context"}
                for segment in payload["segments"]
            ],
        }
        yield batch, request_payload


def _run_call(client, label: str, payload: dict, limit: int, repetition: int,
              batch_index: int, targets: list[dict], request_payload: dict) -> dict:
    serialized = json.dumps(request_payload, ensure_ascii=False, indent=2)
    record = {
        "sample": label,
        "repeat": repetition,
        "limit": limit,
        "batch": batch_index,
        "target_ids": [segment["id"] for segment in targets],
        "source_sha256": hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "model": LLM_MODEL,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT_ASR_ONLY.encode("utf-8")).hexdigest(),
        "temperature": 0.1,
    }
    start = time.monotonic()
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_ASR_ONLY},
                {"role": "user", "content": serialized},
            ],
            temperature=0.1,
        )
    except Exception as exc:
        record["elapsed_sec"] = round(time.monotonic() - start, 3)
        record["valid"] = False
        record["api_error"] = True
        record["error_type"] = type(exc).__name__
        return record

    try:
        record["elapsed_sec"] = round(time.monotonic() - start, 3)
        record["finish_reason"] = response.choices[0].finish_reason
        if response.usage is not None:
            record["prompt_tokens"] = response.usage.prompt_tokens
            record["completion_tokens"] = response.usage.completion_tokens
            details = response.usage.completion_tokens_details
            if details is not None:
                record["reasoning_tokens"] = details.reasoning_tokens

        content = response.choices[0].message.content
        llm_output = json.loads(content)
        returned, missing = _collect_window_result(llm_output, targets, False)
        record["returned_count"] = len(returned)
        record["missing_ids"] = missing
        record["valid"] = not missing
    except Exception as exc:
        record["elapsed_sec"] = round(time.monotonic() - start, 3)
        record["valid"] = False
        record["error_type"] = type(exc).__name__
    return record


def main() -> None:
    log_text = LOG_PATH.read_text(encoding="utf-8")
    sources = {
        label: _original_llm_input(log_text, job_id)
        for label, job_id in JOBS.items()
    }
    client = create_client()
    with OUTPUT_PATH.open("x", encoding="utf-8") as output:
        for repetition in range(1, REPETITIONS + 1):
            for label, payload in sources.items():
                for limit in ORDERS[repetition - 1]:
                    for batch_index, (targets, request_payload) in enumerate(
                        _batches(payload, limit), start=1
                    ):
                        record = _run_call(
                            client, label, payload, limit, repetition,
                            batch_index, targets, request_payload,
                        )
                        output.write(json.dumps(record, ensure_ascii=False) + "\n")
                        output.flush()
                        print(
                            f"{label} rep={repetition} limit={limit} batch={batch_index} "
                            f"targets={len(targets)} missing={record.get('missing_ids', '?')} "
                            f"error={record.get('error_type', '-')} "
                            f"time={record['elapsed_sec']:.1f}s",
                            flush=True,
                        )
                        if record.get("api_error"):
                            raise RuntimeError(
                                f"LLM API call failed: {record['error_type']}"
                            )
    client.close()


if __name__ == "__main__":
    main()
