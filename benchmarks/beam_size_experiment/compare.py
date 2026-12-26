"""Párové srovnání dvou běhů asr_eval na stejném datasetu (experiment beam_size 9 vs 5).

Korpusové WER a CER se přepočítají z `reference_norm` / `prediction_norm` v predictions.jsonl (jiwer),
SemDist je průměr přes nahrávky, RTFx z metrics.json. Rozdíl WER/CER (B − A) se vyhodnotí párovým
bootstrapem přes nahrávky (výběr celých hovorů s opakováním, Bisani & Ney 2004).

Použití (z adresáře benchmarks/beam_size_experiment):
    python compare.py [--a output/*_beam9] [--b output/*_beam5] [--n 10000] [--seed 42] > results.md
Potřebuje jiwer a numpy (prostředí benchmarks/asr_eval)."""
import argparse, glob, json, os
import numpy as np
import jiwer


def load(d):
    res = {}
    with open(os.path.join(d, "predictions.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ref, hyp = r["reference_norm"], r["prediction_norm"]
            w, c = jiwer.process_words(ref, hyp), jiwer.process_characters(ref, hyp)
            res[r["id"]] = (w.substitutions + w.deletions + w.insertions, len(ref.split()),
                            c.substitutions + c.deletions + c.insertions, len(ref), r.get("semdist"))
    with open(os.path.join(d, "metrics.json"), encoding="utf-8") as f:
        return res, json.load(f)


def fmt(v, d):
    return f"{v:.{d}f}".replace(".", ",")


def sg(v, d=2):
    return ("+" if v >= 0 else "−") + fmt(abs(v), d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default=None, help="běh A (výchozí output/*_beam9)")
    ap.add_argument("--b", default=None, help="běh B (výchozí output/*_beam5)")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    A = a.a or sorted(glob.glob("output/*_beam9"))[-1]
    B = a.b or sorted(glob.glob("output/*_beam5"))[-1]
    ra, ma = load(A); rb, mb = load(B)
    ids = sorted(set(ra) & set(rb))
    print("# Výsledky experimentu beam_size (Whisper v pipeline my_asr, vlastní dataset)\n")
    print(f"Vygenerováno skriptem `compare.py`. A = `{os.path.basename(A)}`, B = `{os.path.basename(B)}`, "
          f"společných nahrávek: {len(ids)}. Korpusové WER a CER v %, nižší = lepší.\n")
    print("| Běh | WER [%] | CER [%] | SemDist | RTFx | Doba inference [s] |\n|---|---|---|---|---|---|")
    for nm, r, m in (("A " + m_name(ma), ra, ma), ("B " + m_name(mb), rb, mb)):
        wer = 100 * sum(r[i][0] for i in ids) / sum(r[i][1] for i in ids)
        cer = 100 * sum(r[i][2] for i in ids) / sum(r[i][3] for i in ids)
        sd = np.mean([r[i][4] for i in ids])
        print(f"| {nm} | {fmt(wer,2)} | {fmt(cer,2)} | {fmt(sd,4)} | {fmt(m['rtfx'],2)} | {fmt(m['total_inference_elapsed_sec'],0)} |")
    rng = np.random.default_rng(a.seed)
    idx = rng.integers(0, len(ids), size=(a.n, len(ids)))
    print(f"\n## Párový bootstrap (B − A, {a.n:_} výběrů, seed {a.seed})\n".replace("_", " "))
    print("| Metrika | Rozdíl [p. b.] | 95% CI | p |\n|---|---|---|---|")
    for k, n, nm in ((0, 1, "WER"), (2, 3, "CER")):
        ea = np.array([ra[i][k] for i in ids], float); eb = np.array([rb[i][k] for i in ids], float)
        nn = np.array([ra[i][n] for i in ids], float)
        d0 = 100 * (eb.sum() - ea.sum()) / nn.sum()
        dd = 100 * (eb - ea)[idx].sum(1) / nn[idx].sum(1)
        lo, hi = np.percentile(dd, [2.5, 97.5])
        p = min(1.0, 2 * min((dd <= 0).mean(), (dd >= 0).mean()))
        print(f"| {nm} | {sg(d0)} | {sg(lo)} až {sg(hi)} | {'< 0,001' if p < 0.001 else fmt(p,3)} |")


def m_name(m):
    return f"`{m['run_name'].rsplit('_', 1)[-1]}`"


if __name__ == "__main__":
    main()
