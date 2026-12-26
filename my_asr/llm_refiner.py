#!/usr/bin/env python3

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2026-01-11

import os
import json
import logging
import math
from typing import Any, Dict
from dotenv import load_dotenv
from openai import OpenAI
from datetime import datetime, UTC


load_dotenv()  # načtení proměnných z .env

# openai kompatibilní API
LLM_API_BASE_URL = os.getenv("LLM_API_BASE_URL")
LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL")
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "60"))


def _duration_from_env(name: str, default: int, *, allow_zero: bool = False) -> float:
    """Načte délku okna v sekundách a odmítne neplatné hodnoty."""
    raw_value = os.getenv(name, str(default))
    try:
        value = float(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} musí být číslo v sekundách: {raw_value!r}") from exc
    if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        expected = "nezáporné" if allow_zero else "kladné"
        raise ValueError(f"{name} musí být {expected} konečné číslo")
    return value


def _positive_int_from_env(name: str, default: int) -> int:
    """Načte kladný celočíselný limit z prostředí."""
    raw_value = os.getenv(name, str(default))
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} musí být kladné celé číslo: {raw_value!r}") from exc
    if value < 1:
        raise ValueError(f"{name} musí být kladné celé číslo")
    return value


LLM_WINDOW_SECONDS = _duration_from_env("LLM_WINDOW_SECONDS", 180)
LLM_CONTEXT_SECONDS = _duration_from_env("LLM_CONTEXT_SECONDS", 60, allow_zero=True)
LLM_MAX_TARGET_SEGMENTS = _positive_int_from_env("LLM_MAX_TARGET_SEGMENTS", 20)
LLM_RESPONSE_ATTEMPTS = 2

logger = logging.getLogger("backend.llm_refiner")


if not LLM_API_BASE_URL or not LLM_API_KEY or not LLM_MODEL:
    raise RuntimeError("Missing LLM configuration in .env")


def _segment_overlap(left: dict[str, Any], right: dict[str, Any]) -> float:
    """Return the duration of the temporal overlap in seconds."""
    try:
        start = max(float(left.get("start", 0.0)), float(right.get("start", 0.0)))
        end = min(float(left.get("end", 0.0)), float(right.get("end", 0.0)))
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, end - start)


def _align_segments_by_time(
    reference_segments: list[dict[str, Any]],
    candidate_segments: list[dict[str, Any]],
) -> list[list[tuple[int, dict[str, Any], float]]]:
    """Assign candidates to the reference timeline by temporal overlap.

    Each candidate is assigned exactly once to the reference segment with
    the largest overlap. Multiple candidates may belong to one reference
    segment and are later joined in chronological order.
    """
    aligned: list[list[tuple[int, dict[str, Any], float]]] = [
        [] for _ in reference_segments
    ]

    for candidate_index, candidate in enumerate(candidate_segments):
        overlaps = [
            _segment_overlap(reference, candidate)
            for reference in reference_segments
        ]
        if not overlaps:
            continue
        reference_index = max(range(len(overlaps)), key=overlaps.__getitem__)
        overlap = overlaps[reference_index]
        if overlap > 0.0:
            aligned[reference_index].append(
                (candidate_index, candidate, overlap)
            )

    for matches in aligned:
        matches.sort(key=lambda item: (float(item[1].get("start", 0.0)), item[0]))
    return aligned


def _join_words(words: list[dict[str, Any]]) -> str:
    """Join timestamped words while keeping common punctuation attached."""
    text = ""
    for item in words:
        word = str(item.get("word", "")).strip()
        if not word:
            continue
        if not text:
            text = word
        elif word[0] in ".,!?;:%)]}" or text[-1] in "([{":
            text += word
        else:
            text += " " + word
    return text


def _align_segments_by_word_time(
    reference_segments: list[dict[str, Any]],
    candidate_segments: list[dict[str, Any]],
) -> list[list[tuple[int, dict[str, Any], float]]]:
    """Align candidate words to reference segments by word midpoints."""
    word_items: list[tuple[int, int, dict[str, Any]]] = []
    for segment_index, segment in enumerate(candidate_segments):
        for word_index, word in enumerate(segment.get("words") or []):
            try:
                start = float(word["start"])
                end = float(word["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if end > start:
                word_items.append((segment_index, word_index, {
                    "word": word.get("word", ""),
                    "start": start,
                    "end": end,
                }))

    if not word_items:
        return _align_segments_by_time(reference_segments, candidate_segments)

    grouped: list[list[tuple[int, int, dict[str, Any]]]] = [
        [] for _ in reference_segments
    ]
    for segment_index, word_index, word in word_items:
        midpoint = (word["start"] + word["end"]) / 2.0
        matches = [
            index for index, reference in enumerate(reference_segments)
            if float(reference.get("start", 0.0)) <= midpoint < float(reference.get("end", 0.0))
        ]
        if not matches and reference_segments:
            tiny_word = {"start": word["start"], "end": word["end"]}
            overlaps = [
                _segment_overlap(reference, tiny_word)
                for reference in reference_segments
            ]
            best = max(range(len(overlaps)), key=overlaps.__getitem__)
            if overlaps[best] > 0.0:
                matches = [best]
        if matches:
            grouped[matches[0]].append((segment_index, word_index, word))

    aligned: list[list[tuple[int, dict[str, Any], float]]] = [
        [] for _ in reference_segments
    ]
    for reference_index, words in enumerate(grouped):
        if not words:
            continue
        words.sort(key=lambda item: (item[2]["start"], item[0], item[1]))
        synthetic = {
            "start": words[0][2]["start"],
            "end": words[-1][2]["end"],
            "text": _join_words([item[2] for item in words]),
            "_segment_indices": sorted({item[0] for item in words}),
            "_word_indices": [item[1] for item in words],
        }
        duration = sum(item[2]["end"] - item[2]["start"] for item in words)
        aligned[reference_index].append(
            (words[0][0], synthetic, duration)
        )
    return aligned


def _align_segments_by_chunk(
    chunks: list[dict[str, Any]],
    candidate_segments: list[dict[str, Any]],
) -> list[list[tuple[int, dict[str, Any], float]]]:
    """Seskupí segmenty varianty podle VAD úseku, ze kterého vznikly.

    Používá se, pokud všechny ASR varianty přepisovaly stejné VAD úseky
    (ASR výstup obsahuje "chunks" a segmenty nesou "chunk_index").
    """
    aligned: list[list[tuple[int, dict[str, Any], float]]] = [[] for _ in chunks]
    for segment_index, segment in enumerate(candidate_segments):
        chunk_index = int(segment["chunk_index"])
        duration = max(0.0, float(segment.get("end", 0.0)) - float(segment.get("start", 0.0)))
        aligned[chunk_index].append((segment_index, segment, duration))
    for matches in aligned:
        matches.sort(key=lambda item: (float(item[1].get("start", 0.0)), item[0]))
    return aligned


def _uses_shared_chunks(asr_result: dict[str, Any]) -> bool:
    """Zjistí, zda všechny varianty nesou index společného VAD úseku."""
    if not asr_result.get("chunks"):
        return False
    return all(
        "chunk_index" in segment
        for transcription in asr_result.get("transcriptions", [])
        for segment in transcription.get("segments") or []
    )


def _pair_variants(
    asr_result: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[list[list[tuple[int, dict[str, Any], float]]]], str, Any]:
    """Určí časovou osu cílových segmentů a přiřadí k ní segmenty všech variant.

    Vrací (referenční segmenty, přiřazení pro každou variantu, název párování,
    zdroj časové osy).
    """
    transcriptions = asr_result.get("transcriptions", [])
    if _uses_shared_chunks(asr_result):
        # [EXPERIMENTÁLNÍ] Varianty přepisovaly stejné VAD úseky; cílovým
        # segmentem je úsek a párování nezávisí na přesnosti časů slov.
        reference_segments = [
            {"start": float(chunk["start"]), "end": float(chunk["end"])}
            for chunk in asr_result["chunks"]
        ]
        aligned = [
            _align_segments_by_chunk(reference_segments, transcription.get("segments") or [])
            for transcription in transcriptions
        ]
        # Úseky, ve kterých žádná varianta nic nepřepsala, do LLM neposíláme.
        keep = [
            index for index in range(len(reference_segments))
            if any(
                str(segment.get("text", "")).strip()
                for variant in aligned
                for _, segment, _ in variant[index]
            )
        ]
        reference_segments = [reference_segments[index] for index in keep]
        aligned = [[variant[index] for index in keep] for variant in aligned]
        return reference_segments, aligned, "vad-chunk", "shared_vad_chunks"

    # Casovou kostru tvori transkripce s nejvetsim poctem segmentu.
    # Kandidaty ostatnich modelu se k ni priradi podle casoveho prekryvu,
    # nikoli podle poradi segmentu.
    reference_transcription = max(
        transcriptions,
        key=lambda transcription: len(transcription.get("segments") or []),
    )
    reference_segments = reference_transcription.get("segments") or []
    aligned = [
        _align_segments_by_word_time(
            reference_segments,
            transcription.get("segments") or [],
        )
        for transcription in transcriptions
    ]
    return reference_segments, aligned, "word-time", reference_transcription.get("source", "unknown")


def _source_id(source: Any) -> str:
    if not isinstance(source, dict):
        return str(source)
    return (
        f"{source.get('engine', 'asr')}|"
        f"{source.get('model', 'unknown')}|"
        f"task={source.get('task', 'transcribe')}|"
        f"temp={source.get('temperature', '?')}"
    )



# inicializace OpenAI klienta
def create_client() -> OpenAI:
    """
    Vytvoří a vrátí OpenAI klienta podle konfigurace v .env
    """
    return OpenAI(
        base_url=LLM_API_BASE_URL,
        api_key=LLM_API_KEY,
        timeout=LLM_TIMEOUT,
    )


# prompt pro LLM
SYSTEM_PROMPT_DIARIZATION = (
    "You are a language-level transcript refiner and arbiter.\n\n"
    "You receive canonical transcript segments with multiple ASR variants.\n"
    "Variants may differ slightly in wording and speaker labels.\n"
    "Each input segment has scope=target or scope=context. Context segments before and after the targets are read-only clues.\n"
    "Refine only target segments. Return exactly one result for each target, preserving its global id and order. Never return context segments.\n\n"
    "Your task:\n"
    "- Select or merge the best textual variant for each target segment\n"
    "- Fix ASR and grammatical errors\n"
    "- Correct speaker labels if possible (e.g. UNKNOWN -> SPEAKER_XX)\n\n"
    "You must NOT:\n"
    "- Change timing information\n"
    "- Merge or split segments\n"
    "- Reorder segments\n"
    "- Invent new content\n\n"
    "Return ONLY valid JSON in the following format:\n\n"
    "{\n"
    '  "segments": [\n'
    "    {\n"
    '      "id": <segment id>,\n'
    '      "speaker": "<SPEAKER_XX>",\n'
    '      "text": "<final refined text>"\n'
    "    }\n"
    "  ]\n"
    "}"
)

SYSTEM_PROMPT_ASR_ONLY = (
    "You are a language-level transcript refiner and arbiter.\n\n"
    "You receive canonical transcript segments with multiple ASR text variants.\n"
    "There are no speaker labels in this task.\n"
    "The output must always be in the language specified by the language field.\n"
    "The variant with task=translate and role=english_translation_hint is only a weak semantic hint and has the lowest priority. Never copy or translate its English wording into the final transcript.\n"
    "Each input segment has scope=target or scope=context. Context segments before and after the targets are read-only clues.\n"
    "Refine only target segments. Return exactly one result for each target, preserving its global id and order. Never return context segments.\n\n"
    "Your task:\n"
    "- Select the best existing ASR variant for each target segment\n"
    "- Make only minimal, clearly justified ASR corrections\n\n"
    "Decision rules:\n"
    "- If the Parakeet and Whisper variants contain the same words and differ only in punctuation, capitalization, or whitespace, copy the shared text exactly.\n"
    "- If one of the first two variants is clearly not in the target language, nonsensical, or unrelated, prefer the plausible target-language variant.\n"
    "- Use the English hint only as a last-resort clue when the Parakeet and Whisper variants differ and both are plausible texts in the target language.\n"
    "- When uncertain, prefer one of the existing non-empty ASR variants, with a default preference for Parakeet.\n\n"
    "You must NOT:\n"
    "- Add speaker labels or speaker metadata\n"
    "- Change timing information\n"
    "- Merge or split segments\n"
    "- Reorder segments\n"
    "- Invent new content\n"
    "- Merge candidates into a new sentence or paraphrase them\n"
    "- Fix grammar or improve style when the ASR text is understandable\n"
    "- Normalize colloquial, non-standard, or dialectal expressions\n\n"
    "Return ONLY valid JSON in the following format:\n\n"
    "{\n"
    '  "segments": [\n'
    "    {\n"
    '      "id": <segment id>,\n'
    '      "text": "<final refined text>"\n'
    "    }\n"
    "  ]\n"
    "}"
)



def build_input_for_llm(asr_result: dict[str, Any]) -> dict[str, Any]:
    """Převede ASR varianty na JSON kontrakt pro LLM refiner."""
    language = asr_result.get("language", "unknown")
    diarization = bool(asr_result.get("diarization", True))
    transcriptions = asr_result.get("transcriptions", [])

    if not transcriptions:
        raise ValueError("ASR result contains no transcriptions")

    reference_segments, aligned_by_transcription, _, _ = _pair_variants(asr_result)
    llm_segments = []

    for idx, ref_seg in enumerate(reference_segments, start=1):
        variants = []
        for transcription, aligned in zip(transcriptions, aligned_by_transcription):
            source = transcription.get("source", {})
            matches = aligned[idx - 1]
            text = " ".join(
                str(segment.get("text", "")).strip()
                for _, segment, _ in matches
                if str(segment.get("text", "")).strip()
            )
            variant = {
                "source": _source_id(source),
                "task": source.get("task", "transcribe"),
                "role": source.get("role", "asr_transcription"),
                "text": text,
            }
            if diarization:
                variant["speaker"] = (
                    matches[0][1].get("speaker", "UNKNOWN")
                    if matches else "UNKNOWN"
                )
            variants.append(variant)

        llm_segments.append({
            "id": idx,
            "start": ref_seg["start"],
            "end": ref_seg["end"],
            "variants": variants,
        })

    return {
        "language": language,
        "diarization": diarization,
        "task": "merge_and_refine_transcript" if diarization else "refine_transcript",
        "segments": llm_segments,
    }



def build_llm_windows(llm_input: dict[str, Any]) -> list[dict[str, Any]]:
    """Rozdělí časová okna na dávky s omezeným počtem cílových segmentů."""
    segments = llm_input.get("segments") or []
    groups: dict[int, list[dict[str, Any]]] = {}
    for segment in segments:
        midpoint = (float(segment["start"]) + float(segment["end"])) / 2
        window_index = max(0, int(midpoint // LLM_WINDOW_SECONDS))
        groups.setdefault(window_index, []).append(segment)

    windows = []
    for _, targets in sorted(groups.items()):
        for offset in range(0, len(targets), LLM_MAX_TARGET_SEGMENTS):
            target_batch = targets[offset:offset + LLM_MAX_TARGET_SEGMENTS]
            target_ids = {segment["id"] for segment in target_batch}
            context_start = max(
                0.0,
                min(float(segment["start"]) for segment in target_batch)
                - LLM_CONTEXT_SECONDS,
            )
            context_end = (
                max(float(segment["end"]) for segment in target_batch)
                + LLM_CONTEXT_SECONDS
            )
            scoped_segments = []
            for segment in segments:
                is_target = segment["id"] in target_ids
                in_context = LLM_CONTEXT_SECONDS > 0 and (
                    float(segment["end"]) > context_start
                    and float(segment["start"]) < context_end
                )
                if is_target or in_context:
                    scoped_segments.append({
                        **segment,
                        "scope": "target" if is_target else "context",
                    })
            windows.append({**llm_input, "segments": scoped_segments})

    return windows


def _collect_window_result(
    llm_output: dict[str, Any], target_segments: list[dict[str, Any]], diarization: bool
) -> tuple[list[dict[str, Any]], list[int]]:
    """Ponechá platné cíle a vrátí ID chybějících segmentů pro případný retry."""
    if not isinstance(llm_output, dict) or not isinstance(
        llm_output.get("segments"), list
    ):
        raise RuntimeError("LLM must return a JSON object with a segments array")

    targets = {segment["id"]: segment for segment in target_segments}
    results = {}
    for item in llm_output["segments"]:
        if not isinstance(item, dict):
            raise RuntimeError("LLM returned a non-object segment")
        raw_id = item.get("id")
        if isinstance(raw_id, bool) or not (
            isinstance(raw_id, int) or (isinstance(raw_id, str) and raw_id.isdecimal())
        ):
            raise RuntimeError(f"LLM returned an invalid segment id: {raw_id!r}")
        segment_id = int(raw_id)
        if segment_id not in targets:
            logger.warning("Ignoring non-target segment id=%s returned by LLM", segment_id)
            continue
        if segment_id in results:
            raise RuntimeError(f"LLM returned duplicate target segment id={segment_id}")
        if not isinstance(item.get("text"), str):
            raise RuntimeError(f"LLM returned no text for target segment id={segment_id}")
        target = targets[segment_id]
        result = {
            "id": segment_id,
            "start": target["start"],
            "end": target["end"],
            "text": item["text"],
        }
        if diarization and isinstance(item.get("speaker"), str):
            result["speaker"] = item["speaker"]
        results[segment_id] = result

    missing = [segment["id"] for segment in target_segments if segment["id"] not in results]
    returned = [results[segment["id"]] for segment in target_segments if segment["id"] in results]
    return returned, missing


def _window_for_missing_targets(
    window: dict[str, Any], missing_ids: set[int]
) -> dict[str, Any]:
    """Ponechá původní kontext, ale k opravě označí jen chybějící cíle."""
    return {
        **window,
        "segments": [
            {
                **segment,
                "scope": "target" if segment["id"] in missing_ids else "context",
            }
            for segment in window["segments"]
        ],
    }


def call_llm(llm_input: dict[str, Any]) -> str:
    """
    Odešle připravený LLM vstup do jazykového modelu.

    Funkce:
    - sestaví message payload (system + user)
    - provede samotné API volání

    Záměrně: NEVALIDUJE JSON výstup, NEINTERPRETUJE odpověď

    Vrací: surový textový obsah odpovědi z LLM (string), který je dále zpracován samostatně.
    """

    client = create_client()

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_DIARIZATION if llm_input.get("diarization", True) else SYSTEM_PROMPT_ASR_ONLY},
        {
            "role": "user",
            "content": json.dumps(llm_input, ensure_ascii=False, indent=2)
        }
    ]

    # Temporary diagnostic log: prints the exact JSON sent to the LLM.
    logger.info(
        "LLM input JSON (user message):\n%s",
        json.dumps(llm_input, ensure_ascii=False, indent=2),
    )

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        # Greedy dekódování (vždy nejpravděpodobnější token) kvůli opakovatelnosti výsledků.
        # Míru zásahů do přepisu řídí prompt, nikoli teplota.
        temperature=0.0,
    )

    content = response.choices[0].message.content
    return content


def parse_llm_output(raw_output: str) -> dict[str, Any]:
    """
    Zpracuje surový textový výstup z LLM a převede jej na JSON.

    Chování: očekává POUZE validní JSON odpověď, při jakékoli chybě parsování vyhodí výjimku

    Poznámka:
    - žádné pokusy o opravu nebo heuristické "zachraňování" výstupu
    - případné opakování neúplné odpovědi řeší refine_transcript()
    """
    try:
        return json.loads(raw_output)
    except Exception as e:
        raise RuntimeError(
            f"Failed to parse LLM response as JSON: {e}\nRaw output:\n{raw_output}"
        )


def write_asr_analysis(*, audio_file: str | None, asr_result: dict, final_segments: list[dict], output_dir: str | None = None) -> None:
    """
    Uloží analytický JSON pro porovnání ASR variant a finálního výstupu.

    Soubor je určen pro lidskou analýzu kvality přepisu
    (ladění ASR modelů a LLM konsolidace).
    """

    if output_dir is None:
        output_dir = os.getenv("ASR_ANALYSIS_DIR", "/opt/whisper/log/asr_analysis")

    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%f")

    if audio_file:
        audio_name = os.path.splitext(os.path.basename(audio_file))[0]
    else:
        audio_name = "unknown"

    filename = f"{timestamp}_{os.getpid()}_{audio_name}.json"
    path = os.path.join(output_dir, filename)


    transcriptions = asr_result.get("transcriptions", [])
    language = asr_result.get("language", "unknown")
    diarization = bool(asr_result.get("diarization", True))

    # Stejna casova osa a parovani jako v build_input_for_llm().
    ref_segments, aligned_by_transcription, pairing, reference_source = _pair_variants(asr_result)

    segments_out = []

    for idx, ref in enumerate(ref_segments, start=1):
        variants = []

        for t, aligned in zip(transcriptions, aligned_by_transcription):
            source = t.get("source", "unknown")
            matches = aligned[idx - 1]
            text = " ".join(
                str(seg.get("text", "")).strip()
                for _, seg, _ in matches
                if str(seg.get("text", "")).strip()
            )
            variant = {
                "segment_indices": sorted({index for candidate_index, segment, _ in matches for index in segment.get("_segment_indices", [candidate_index])}),
                "start": matches[0][1].get("start") if matches else None,
                "end": matches[-1][1].get("end") if matches else None,
                "source": source,
                "task": t.get("source", {}).get("task", "transcribe") if isinstance(t.get("source"), dict) else "transcribe",
                "role": t.get("source", {}).get("role", "asr_transcription") if isinstance(t.get("source"), dict) else "asr_transcription",
                "text": text,
            }
            if diarization:
                variant["speaker"] = (
                    matches[0][1].get("speaker", "UNKNOWN")
                    if matches else "UNKNOWN"
                )
            variants.append(variant)

        final = next(
            (s for s in final_segments if s.get("id") == idx),
            None
        )

        final_out = {"text": final.get("text") if final else ""}
        if diarization:
            final_out["speaker"] = final.get("speaker") if final else "UNKNOWN"

        segments_out.append({
            "id": idx,
            "start": ref["start"],
            "end": ref["end"],
            "asr_variants": variants,
            "final": final_out,
        })

    analysis = {
        "meta": {
            "timestamp": datetime.now(UTC).isoformat(),
            "audio_file": audio_file,
            "language": language,
            "reference_source": reference_source,
            "pairing": pairing,
            "pairing_note": (
                "Varianty prepisovaly stejne VAD useky; segmenty jsou sparovany podle useku."
                if pairing == "vad-chunk" else
                "Slova jsou prirazena podle stredu casoveho intervalu do referencniho segmentu; pri absenci slovnich timestampu se pouzije casovy prekryv segmentu."
            ),
        },
        "segments": segments_out
    }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(analysis, f, ensure_ascii=False, indent=2)


def refine_transcript(asr_result: dict[str, Any], *, audio_file: str | None = None)  -> dict[str, Any]:
    """
    Hlavní veřejné volální llm_refineru.

    Orchestrace kroků:
    1) převod ASR výstupu do LLM-specifického vstupu
    2) volání LLM
    3) validace a parsování JSON odpovědi

    Funkce provede nejvýše jeden opravný pokus při neúplné nebo nevalidní
    odpovědi LLM. Síťová selhání a perzistenci výsledku řeší volající worker.
    """

    llm_input = build_input_for_llm(asr_result)
    windows = build_llm_windows(llm_input)
    final_segments = []
    for window_number, window in enumerate(windows, start=1):
        targets = [
            segment for segment in window["segments"]
            if segment["scope"] == "target"
        ]
        logger.info(
            "LLM window %d/%d: %d target segments, %d context segments",
            window_number, len(windows), len(targets),
            len(window["segments"]) - len(targets),
        )

        # Při přesné shodě všech variant v cílovém okně není potřeba LLM.
        identical = not llm_input["diarization"] and all(
            len(segment["variants"]) >= 2
            and len({variant.get("text", "") for variant in segment["variants"]}) == 1
            for segment in targets
        )
        if identical:
            logger.info(
                "ASR variants are identical in LLM window %d; skipping refinement",
                window_number,
            )
            final_segments.extend(
                {
                    "id": segment["id"],
                    "start": segment["start"],
                    "end": segment["end"],
                    "text": segment["variants"][0].get("text", ""),
                }
                for segment in targets
            )
            continue

        pending_targets = targets
        collected: dict[int, dict[str, Any]] = {}
        request_window = window
        for attempt in range(1, LLM_RESPONSE_ATTEMPTS + 1):
            try:
                llm_output = parse_llm_output(call_llm(request_window))
                returned, missing = _collect_window_result(
                    llm_output, pending_targets, llm_input["diarization"]
                )
            except RuntimeError as exc:
                if attempt == LLM_RESPONSE_ATTEMPTS:
                    raise
                logger.warning(
                    "Invalid LLM response in window %d/%d (attempt %d/%d): %s; retrying",
                    window_number, len(windows), attempt, LLM_RESPONSE_ATTEMPTS, exc,
                )
                continue

            collected.update((segment["id"], segment) for segment in returned)
            if not missing:
                break
            if attempt == LLM_RESPONSE_ATTEMPTS:
                raise RuntimeError(
                    f"LLM omitted target segment ids after {attempt} attempts: {missing}"
                )
            logger.warning(
                "LLM omitted target segment ids in window %d/%d (attempt %d/%d): %s; retrying only missing targets",
                window_number, len(windows), attempt, LLM_RESPONSE_ATTEMPTS, missing,
            )
            missing_ids = set(missing)
            pending_targets = [
                segment for segment in targets if segment["id"] in missing_ids
            ]
            request_window = _window_for_missing_targets(window, missing_ids)

        final_segments.extend(collected[segment["id"]] for segment in targets)

    final_segments.sort(key=lambda segment: segment["id"])

    # slouží pro uložení do souboru pro pozdější analýzu/debug
    write_asr_analysis(
        audio_file=audio_file,
        asr_result=asr_result,
        final_segments=final_segments,
    )

    return {"segments": final_segments}
