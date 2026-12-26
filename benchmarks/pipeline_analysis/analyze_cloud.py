"""Porovnání pipeline (my_asr) s komerčními cloudovými službami na vlastním datasetu telefonních hovorů.

Skript nad uloženými běhy benchmarks/asr_eval/output (bez nové inference) spočítá korpusovou WER/CER
pipeline a cloudových služeb a párovým bootstrapem po nahrávkách (Bisani & Ney 2004) odhadne 95% intervaly
spolehlivosti rozdílů pipeline − služba. Postup je shodný s analyze_local.py. Uložené běhy obsahují přepisy
hovorů s osobními údaji, skript proto vypisuje pouze souhrnné hodnoty.

Použití (z adresáře benchmarks/pipeline_analysis):
    python analyze_cloud.py > results_cloud.md
"""
import argparse
import numpy as np
from analyze_local import errs, fmt, load_run, sg

PIPELINE = "20261026_000224_local_starnet_asr_api"
CLOUD = [("Google Chirp 3", "20260829_035950_local_cloud_google_chirp3"),
         ("ElevenLabs Scribe v2", "20260829_031239_local_cloud_elevenlabs_scribe_v2"),
         ("OpenAI gpt-transcribe", "20260829_053419_local_cloud_openai_gpt_transcribe"),
         ("UWebASR", "20260829_060634_local_cloud_uwebasr")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=PIPELINE, help="běh pipeline (název v ../asr_eval/output nebo cesta)")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    runs = {"Pipeline": load_run(a.run), **{name: load_run(r) for name, r in CLOUD}}
    base = runs["Pipeline"]
    ids = sorted(base)
    ref = [base[i]["reference_norm"] for i in ids]
    E = {}
    for name, rows in runs.items():
        assert set(rows) == set(ids), f"{name}: jiná sada nahrávek"
        assert all(rows[i]["reference_norm"] == r for i, r in zip(ids, ref)), f"{name}: jiné reference"
        E[name] = np.array([errs(r, rows[i]["prediction_norm"]) for i, r in zip(ids, ref)], float)
    N = np.array([(len(r.split()), len(r)) for r in ref], float)

    print("# Pipeline a cloudové služby na vlastním datasetu telefonních hovorů\n")
    print(f"Vygenerováno skriptem `analyze_cloud.py`; běh pipeline `{a.run}`, {len(ids)} nahrávek. "
          "Korpusová WER a CER v % po normalizaci (BasicTextNormalizer), nižší = lepší.\n")
    print("| Řešení | WER | CER |\n|---|---:|---:|")
    for name in runs:
        w, c = 100 * E[name].sum(0) / N.sum(0)
        print(f"| {name} | {fmt(w)} | {fmt(c)} |")

    B = np.random.default_rng(a.seed).integers(0, len(ids), size=(a.n, len(ids)))
    print(f"\n## Párový bootstrap po nahrávkách ({a.n} opakování, seed {a.seed})\n")
    print("Rozdíl pipeline − služba v procentních bodech (záporný = pipeline má nižší chybovost).\n")
    print("| Služba | ΔWER | 95% IS | p | ΔCER | 95% IS |\n|---|---:|---:|---:|---:|---:|")
    for name, _ in CLOUD:
        d = E["Pipeline"] - E[name]
        obs = 100 * d.sum(0) / N.sum(0)
        b = 100 * d[B].sum(1) / N[B].sum(1)
        p = min(1.0, 2 * min((b[:, 0] >= 0).mean(), (b[:, 0] <= 0).mean()))
        ci = [f"{sg(np.percentile(b[:, k], 2.5))} až {sg(np.percentile(b[:, k], 97.5))}" for k in (0, 1)]
        print(f"| {name} | {sg(obs[0])} | {ci[0]} | {'< 0,001' if p < 0.001 else fmt(p, 3)} | {sg(obs[1])} | {ci[1]} |")


if __name__ == "__main__":
    main()
