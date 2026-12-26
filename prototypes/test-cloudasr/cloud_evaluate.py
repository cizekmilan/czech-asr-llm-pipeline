#!/usr/bin/env python3
# Vyhodnocuje cloudové přepisy pomocí textových a sémantických metrik.

from pathlib import Path

import numpy as np
from jiwer import cer, wer
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from whisper.normalizers.basic import BasicTextNormalizer

# --------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------

DATASET_DIR = Path("dataset")
TRANSCRIPTS_DIR = Path(DATASET_DIR / f"transcripts")

SERVICES = [
    "openai",
    "google",
    "mistral",
    "elevenlabs",
    "uwebasr",
]

EMBEDDING_MODEL = "BAAI/bge-m3"

# --------------------------------------------------------------------
# Normalization
# --------------------------------------------------------------------

whisper_norm = BasicTextNormalizer()


def normalize_text(text: str) -> str:
    return whisper_norm(text).strip()


# --------------------------------------------------------------------
# Embedding model
# --------------------------------------------------------------------

print("Loading embedding model...")
embedding_model = SentenceTransformer(EMBEDDING_MODEL)
print("Done.\n")


def compute_semdist(reference: str, hypothesis: str) -> float:
    emb = embedding_model.encode([reference, hypothesis])

    similarity = cosine_similarity(
        emb[0].reshape(1, -1),
        emb[1].reshape(1, -1),
    )[0][0]

    return 1.0 - similarity


# --------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------

reference_files = sorted(DATASET_DIR.glob("*_ref.txt"))

if not reference_files:
    raise RuntimeError("No reference files found.")


for service in SERVICES:

    wer_values = []
    cer_values = []
    semdist_values = []

    for reference_file in reference_files:

        stem = reference_file.stem.replace("_ref", "")

        transcript_file = TRANSCRIPTS_DIR / f"{stem}_{service}.txt"

        if not transcript_file.exists():
            print(f"[{service}] Missing: {transcript_file.name}")
            continue

        reference = reference_file.read_text(encoding="utf-8")
        transcript = transcript_file.read_text(encoding="utf-8")

        reference = normalize_text(reference)
        transcript = normalize_text(transcript)

        wer_values.append(wer(reference, transcript))
        cer_values.append(cer(reference, transcript))
        semdist_values.append(compute_semdist(reference, transcript))

    print("=" * 60)
    print(service.upper())
    print("=" * 60)

    if not wer_values:
        print("No evaluated files.\n")
        continue

    print(f"Files          : {len(wer_values)}")
    print(f"Average WER    : {np.mean(wer_values) * 100:.2f} %")
    print(f"Average CER    : {np.mean(cer_values) * 100:.2f} %")
    print(f"Average SemDist: {np.mean(semdist_values):.4f}")
    print()
