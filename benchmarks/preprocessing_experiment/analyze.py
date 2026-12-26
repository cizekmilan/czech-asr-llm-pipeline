"""Vyhodnocení experimentu s předzpracováním audia (kap. 7.6 DP, tab. 13 a 14).

Tab. 13: průměr a směrodatná odchylka (výběrová, n−1) korpusových metrik ze tří opakování každé varianty.
Tab. 14: párové srovnání každé varianty se samotnou konverzí (none). Pro každý vzorek se spočte průměrný
počet chyb ze tří opakování; rozdíl korpusové WER/CER se vyhodnotí párovým bootstrapem přes vzorky
(10 000 výběrů s opakováním, Bisani & Ney 2004). p = dvoustranná bootstrapová hodnota.

Použití (z adresáře benchmarks/preprocessing_experiment):
    python analyze.py [--session preproc_3x_v2] [--n 10000] [--seed 42] > results.md
Potřebuje jiwer a numpy (prostředí benchmarks/asr_eval)."""
import argparse, glob, json, os, statistics
import numpy as np
import jiwer

VARIANTS = [("none", "Pouze konverze"), ("loudnorm", "loudnorm"), ("afftdn_loudnorm", "afftdn + loudnorm")]
DATASETS = [("cv17", "CV17"), ("local", "Vlastní")]


def run_dir(out, session, rep, var, ds):
    return os.path.join(out, f"{session}_r{rep}_{var}_{ds}")


def load(path):
    """id → (chyby slov, slova reference, chyby znaků, znaky reference, semdist)"""
    res = {}
    with open(os.path.join(path, "predictions.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ref, hyp = r["reference_norm"], r["prediction_norm"]
            w = jiwer.process_words(ref, hyp)
            c = jiwer.process_characters(ref, hyp)
            res[r["id"]] = (w.substitutions + w.deletions + w.insertions, len(ref.split()),
                            c.substitutions + c.deletions + c.insertions, len(ref), r.get("semdist"))
    return res


def fmt(v, d):
    return f"{v:.{d}f}".replace(".", ",")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="output")
    ap.add_argument("--session", default="preproc_3x_v2")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    print(f"# Výsledky experimentu s předzpracováním audia (session `{a.session}`)\n")
    print("Vygenerováno skriptem `analyze.py` z `output/`. Korpusové WER a CER v %, nižší = lepší.\n")
    print("## Tabulka 13 – průměr ± SD tří opakování\n")
    print("| Dataset (n) | Varianta | Běhů | WER [%] | CER [%] | SemDist |\n|---|---|---|---|---|---|")
    data = {}
    for ds, dsn in DATASETS:
        for var, vn in VARIANTS:
            runs = [load(run_dir(a.output, a.session, r, var, ds)) for r in range(1, a.reps + 1)]
            data[(ds, var)] = runs
            ids = sorted(runs[0])
            wers = [100 * sum(R[i][0] for i in ids) / sum(R[i][1] for i in ids) for R in runs]
            cers = [100 * sum(R[i][2] for i in ids) / sum(R[i][3] for i in ids) for R in runs]
            sds = [statistics.mean(R[i][4] for i in ids) for R in runs]
            n = len(ids)
            print(f"| {dsn} ({n:,}) | {vn} | {len(runs)} | {fmt(statistics.mean(wers),3)} ± {fmt(statistics.stdev(wers),3)} "
                  f"| {fmt(statistics.mean(cers),3)} ± {fmt(statistics.stdev(cers),3)} "
                  f"| {fmt(statistics.mean(sds),5)} ± {fmt(statistics.stdev(sds),5)} |".replace(f"({n:,})", f"({n:,})".replace(",", " ")))
    print(f"\n## Tabulka 14 – párové srovnání se samotnou konverzí (bootstrap {a.n:,} výběrů, seed {a.seed})\n".replace(",", " ", 1))
    print("Kladný rozdíl = zhoršení oproti samotné konverzi.\n")
    print("| Dataset (n) | Varianta | p(WER) | Δ WER [p. b.] (95% CI) | p(CER) | Δ CER [p. b.] (95% CI) |\n|---|---|---|---|---|---|")
    rng = np.random.default_rng(a.seed)
    for ds, dsn in DATASETS:
        base = data[(ds, "none")]
        ids = sorted(set.intersection(*(set(R) for R in base)))
        def mean_err(runs, k):
            return np.array([np.mean([R[i][k] for R in runs]) for i in ids])
        nw = np.array([base[0][i][1] for i in ids], float); nc = np.array([base[0][i][3] for i in ids], float)
        bw, bc = mean_err(base, 0), mean_err(base, 2)
        idx = rng.integers(0, len(ids), size=(a.n, len(ids)))
        for var, vn in VARIANTS[1:]:
            runs = data[(ds, var)]
            out = []
            for e0, e1, nn in ((bw, mean_err(runs, 0), nw), (bc, mean_err(runs, 2), nc)):
                d0 = 100 * (e1.sum() - e0.sum()) / nn.sum()
                dd = 100 * ((e1 - e0)[idx].sum(1)) / nn[idx].sum(1)
                lo, hi = np.percentile(dd, [2.5, 97.5])
                p = min(1.0, 2 * min((dd <= 0).mean(), (dd >= 0).mean()))
                out.append((d0, lo, hi, p))
            (dw, lw, hw, pw), (dc, lc, hc, pc) = out
            sg = lambda v: ("+" if v >= 0 else "−") + fmt(abs(v), 2)
            fp = lambda p: "< 0,001" if p < 0.001 else fmt(p, 3)
            print(f"| {dsn} ({len(ids):,}) ".replace(",", " ") + f"| {vn} | {fp(pw)} | {sg(dw)} ({sg(lw)} až {sg(hw)}) "
                  f"| {fp(pc)} | {sg(dc)} ({sg(lc)} až {sg(hc)}) |")
    print("\nHodnoty v DP (tab. 14) vznikly dřívějším během bootstrapu s jiným náhodným výběrem; meze intervalů "
          "a p se proto mohou lišit v řádu setin, závěry jsou shodné.")


if __name__ == "__main__":
    main()
