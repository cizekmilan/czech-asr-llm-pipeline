"""Simulace rozšířené textové normalizace (standardizace) nad uloženými běhy asr_eval (bez nové inference).

Výchozí vyhodnocení používá pouze BasicTextNormalizer (malá písmena, bez interpunkce). Skript ověřuje,
jak by se hodnoty WER změnily, kdyby se reference i přepis navíc standardizovaly:

1. převod čísel zapsaných číslicemi na slova (num2words, čeština; bez skloňování),
2. odstranění výplňových slov (eh, ehm, hm, hmm, mhm, mm, uh apod.; citoslovce aha, ach zůstávají),
3. kombinace obou úprav.

Úpravy se aplikují na `reference_norm` i `prediction_norm` z `predictions.jsonl`. Skript vypisuje
pouze souhrnné hodnoty.

Použití (z adresáře benchmarks/pipeline_analysis, vyžaduje jiwer a num2words):
    python normalization_simulation.py > results_normalization.md
"""
import json, os, re
import jiwer
from num2words import num2words

OUT = "../asr_eval/output"
RUNS = {
    "CV17": [("Navržená pipeline", f"{OUT}/20261026_025411_cv17_starnet_asr_api"),
             ("Parakeet TDT 0.6B v3", f"{OUT}/20260830_075620_cv17_parakeet_tdt_0_6b_v3"),
             ("Whisper large-v3 (Faster Whisper)", f"{OUT}/20260829_224513_cv17_faster_whisper_large_v3")],
    "vlastní dataset": [("Navržená pipeline", "output/20261113_001807_local_starnet_asr_api"),
                        ("Parakeet TDT 0.6B v3", f"{OUT}/20260901_012414_local_parakeet_tdt_0_6b_v3"),
                        ("Whisper large-v3 (Faster Whisper)", f"{OUT}/20260831_230218_local_faster_whisper_large_v3"),
                        ("Google Cloud Speech-to-Text (Chirp 3)", f"{OUT}/20260829_035950_local_cloud_google_chirp3"),
                        ("ElevenLabs Scribe v2", f"{OUT}/20260829_031239_local_cloud_elevenlabs_scribe_v2"),
                        ("OpenAI Speech-to-Text (gpt-transcribe)", f"{OUT}/20260829_053419_local_cloud_openai_gpt_transcribe")]}
FILLER = re.compile(r"^(e{2,}h*|e+hm*|e+m|h+m+|m+h+m+|m{2,}|uh+)$")
VARIANTS = [("základní", False, False), ("čísla slovy", True, False), ("bez výplňových slov", False, True), ("obojí", True, True)]


def numbers(text):
    return " ".join(num2words(int(t), lang="cs") if t.isdigit() and len(t) < 16 else t for t in text.split())


def fillers(text):
    return " ".join(t for t in text.split() if not FILLER.match(t))


def prep(text, num, fil):
    if num:
        text = numbers(text)
    if fil:
        text = fillers(text)
    return text


def wer(rows, num, fil):
    e = n = 0
    for ref, hyp in rows:
        ref, hyp = prep(ref, num, fil), prep(hyp, num, fil)
        if not ref:
            continue
        o = jiwer.process_words(ref, hyp if hyp else "∅")
        e += o.substitutions + o.deletions + o.insertions
        n += len(ref.split())
    return 100 * e / n


def fmt(v):
    return f"{v:.2f}".replace(".", ",")


def main():
    print("# Simulace rozšířené textové normalizace\n")
    print("Vygenerováno skriptem `normalization_simulation.py` z uložených běhů asr_eval. Korpusová WER v %; "
          "úpravy se aplikují na referenci i přepis po BasicTextNormalizer.\n")
    for ds, runs in RUNS.items():
        print(f"## {ds}\n")
        print("| Přepis | " + " | ".join(v[0] for v in VARIANTS) + " | změna (obojí) |")
        print("|---|" + "---:|" * (len(VARIANTS) + 1))
        stats = None
        for name, path in runs:
            rows = []
            with open(os.path.join(path, "predictions.jsonl"), encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    rows.append((r["reference_norm"], r["prediction_norm"]))
            w = [wer(rows, num, fil) for _, num, fil in VARIANTS]
            print(f"| {name} | " + " | ".join(fmt(v) for v in w) + f" | {fmt(w[-1] - w[0])} |")
            if stats is None:
                ref_f = sum(1 for r, _ in rows for t in r.split() if FILLER.match(t))
                hyp_f = sum(1 for _, h in rows for t in h.split() if FILLER.match(t))
                ref_d = sum(1 for r, _ in rows for t in r.split() if any(c.isdigit() for c in t))
                hyp_d = sum(1 for _, h in rows for t in h.split() if any(c.isdigit() for c in t))
                nw = sum(len(r.split()) for r, _ in rows)
                stats = (nw, ref_f, hyp_f, ref_d, hyp_d, name)
        nw, ref_f, hyp_f, ref_d, hyp_d, name = stats
        print(f"\nReference: {nw} slov, {ref_f} výplňových slov, {ref_d} tokenů s číslicí. "
              f"{name}: {hyp_f} výplňových slov, {hyp_d} tokenů s číslicí.\n")


if __name__ == "__main__":
    main()
