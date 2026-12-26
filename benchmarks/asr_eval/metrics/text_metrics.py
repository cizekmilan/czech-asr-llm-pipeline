#!/usr/bin/env python3
"""Počítá textové metriky ASR včetně WER, CER a SemDist."""

from __future__ import annotations

from functools import lru_cache
from whisper.normalizers.basic import BasicTextNormalizer
import re
import unicodedata


whisper_norm = BasicTextNormalizer()


#def normalize_text(text: str) -> str:
#    text = unicodedata.normalize("NFKC", text).lower()
#    text = "".join(char if char.isalnum() or char.isspace() else " " for char in text)
#    return re.sub(r"\s+", " ", text).strip()

def normalize_text(text: str) -> str:
    return whisper_norm(text).strip()


# Načtení SentenceTransformeru je nákladné, proto si několik naposledy použitých modelů
# ponecháme v paměti a při opakovaném běhu je nemusíme načítat znovu.
@lru_cache(maxsize=4)
def load_semantic_model(model_name: str, device: str | None):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "SemDist potrebuje balicek sentence-transformers. "
            "Nainstaluj ho, nebo vypni metrics.semdist.enabled."
        ) from exc

    kwargs = {"device": device} if device else {}
    return SentenceTransformer(model_name, **kwargs)


def resolve_semantic_device(device: str | None) -> str | None:
    """Určí zařízení pro SemDist; ``auto`` zvolí CUDA, pokud je dostupná."""
    if not device or device != "auto":
        return device
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def compute_semdist(reference: str, prediction: str, config: dict) -> dict:
    model_name = config.get("model_name", "BAAI/bge-m3")
    device = resolve_semantic_device(config.get("device"))
    model = load_semantic_model(model_name, device)
    embeddings = model.encode([reference, prediction], normalize_embeddings=True)
    similarity = float(embeddings[0] @ embeddings[1])
    return {
        "semdist": 1.0 - similarity,
        "semantic_similarity": similarity,
        "semdist_model": model_name,
    }


def compute_text_metrics(
    reference: str,
    prediction: str,
    normalize: bool = True,
    advanced_metrics: bool = False,
    semdist_config: dict | None = None,
) -> dict:
    try:
        from jiwer import cer, wer
    except ImportError as exc:
        raise RuntimeError("Pro textove metriky chybi balicek jiwer.") from exc

    ref_eval = normalize_text(reference) if normalize else reference
    pred_eval = normalize_text(prediction) if normalize else prediction
    metrics = {
        "wer": float(wer(ref_eval, pred_eval)),
        "cer": float(cer(ref_eval, pred_eval)),
        "reference_norm": ref_eval,
        "prediction_norm": pred_eval,
    }

    if advanced_metrics:
        from jiwer import mer, wil, wip

        metrics.update(
            {
                "mer": float(mer(ref_eval, pred_eval)),
                "wil": float(wil(ref_eval, pred_eval)),
                "wip": float(wip(ref_eval, pred_eval)),
            }
        )

    if semdist_config and semdist_config.get("enabled", False):
        metrics.update(compute_semdist(ref_eval, pred_eval, semdist_config))
    return metrics
