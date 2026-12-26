"""Analýza výsledků navržené pipeline (my_asr) na CV17 nad uloženými běhy asr_eval (bez nové inference).

Porovnává výsledný přepis pipeline se samostatnými modely Parakeet TDT 0.6B v3 a Whisper large-v3
(Faster Whisper) z benchmarku na stejných 9 067 vzorcích českého testovacího splitu Common Voice 17:

1. korpusová WER a CER na celém splitu, na prvních 500 vzorcích (na nich byl laděn prompt LLM)
   a na zbylých 8 567 vzorcích, které do ladění nevstoupily,
2. „ideální výběr“ (oracle): pro každý vzorek varianta s menším počtem chyb – horní mez výběru,
3. párový bootstrap rozdílu WER/CER pipeline − model (výběr vzorků s opakováním, Bisani & Ney 2004),
4. WER podle délky věty (počet slov normalizované reference),
5. soubor `examples_cv17.md` s příklady, kde výsledný přepis vyšel lépe / hůře než samostatné modely.

Pozor: varianty uvnitř pipeline nejsou v běhu uloženy; jako varianty se berou samostatné běhy modelů
z benchmarku (Whisper v benchmarku dekóduje s beam_size 5, v pipeline s 9), oracle je proto přibližný.

Použití (z adresáře benchmarks/pipeline_analysis, prostředí benchmarks/asr_eval):
    python analyze_cv17.py > results_cv17.md
"""
import argparse, json, os
import numpy as np
import jiwer

OUT = "../asr_eval/output"
RUNS = {"pipeline": "20261026_025411_cv17_starnet_asr_api",
        "parakeet": "20260830_075620_cv17_parakeet_tdt_0_6b_v3",
        "whisper": "20260829_224513_cv17_faster_whisper_large_v3"}
NAMES = {"pipeline": "Navržená pipeline", "parakeet": "Parakeet TDT 0.6B v3", "whisper": "Whisper large-v3 (Faster Whisper)"}
TUNE_N = 500
GROUPS = [("1 slovo", 1, 1), ("2–3 slova", 2, 3), ("4–6 slov", 4, 6), ("7–10 slov", 7, 10), ("11 a více slov", 11, 10 ** 9)]


def load(run):
    rows = []
    with open(os.path.join(OUT, run, "predictions.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ref, hyp = r["reference_norm"], r["prediction_norm"]
            w, c = jiwer.process_words(ref, hyp), jiwer.process_characters(ref, hyp)
            rows.append(dict(id=r["id"], ref=ref, hyp=hyp, we=w.substitutions + w.deletions + w.insertions,
                             wn=len(ref.split()), ce=c.substitutions + c.deletions + c.insertions, cn=len(ref)))
    return rows


def fmt(v, d=2):
    return f"{v:.{d}f}".replace(".", ",")


def sg(v, d=2):
    return ("+" if v >= 0 else "−") + fmt(abs(v), d)


def thous(n):
    return f"{n:,}".replace(",", " ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--examples", default="examples_cv17.md")
    a = ap.parse_args()
    D = {k: load(v) for k, v in RUNS.items()}
    ids = [r["id"] for r in D["pipeline"]]
    for k in D:
        assert [r["id"] for r in D[k]] == ids, f"jiné pořadí vzorků v běhu {k}"
    n = len(ids)
    E = {k: {m: np.array([r[m] for r in D[k]], float) for m in ("we", "wn", "ce", "cn")} for k in D}
    oracle_we = np.minimum(E["parakeet"]["we"], E["whisper"]["we"])
    oracle_ce = np.minimum(E["parakeet"]["ce"], E["whisper"]["ce"])
    sets = [("celý split", np.arange(n)), (f"prvních {TUNE_N} (ladění promptu)", np.arange(TUNE_N)),
            (f"zbylých {thous(n - TUNE_N)} (bez ladění)", np.arange(TUNE_N, n))]
    wer = lambda k, s: 100 * E[k]["we"][s].sum() / E[k]["wn"][s].sum()
    cer = lambda k, s: 100 * E[k]["ce"][s].sum() / E[k]["cn"][s].sum()

    print("# Analýza pipeline na CV17 (test, 9 067 vzorků)\n")
    print("Vygenerováno skriptem `analyze_cv17.py` z uložených běhů asr_eval:\n")
    for k, v in RUNS.items():
        print(f"- {NAMES[k]}: `benchmarks/asr_eval/output/{v}`")
    print("\nKorpusová WER a CER v % po normalizaci (BasicTextNormalizer), nižší = lepší.\n")
    print("## WER podle části testovacího splitu\n")
    print("| Část splitu | Vzorků | " + " | ".join(NAMES[k] for k in RUNS) + " | Ideální výběr (oracle) |")
    print("|---|---|" + "---|" * (len(RUNS) + 1))
    for nm, s in sets:
        orc = 100 * oracle_we[s].sum() / E["pipeline"]["wn"][s].sum()
        print(f"| {nm} | {thous(len(s))} | " + " | ".join(fmt(wer(k, s)) for k in RUNS) + f" | {fmt(orc)} |")
    print("\n## CER podle části testovacího splitu\n")
    print("| Část splitu | " + " | ".join(NAMES[k] for k in RUNS) + " | Ideální výběr (oracle) |")
    print("|---|" + "---|" * (len(RUNS) + 1))
    for nm, s in sets:
        orc = 100 * oracle_ce[s].sum() / E["pipeline"]["cn"][s].sum()
        print(f"| {nm} | " + " | ".join(fmt(cer(k, s)) for k in RUNS) + f" | {fmt(orc)} |")

    rng = np.random.default_rng(a.seed)
    print(f"\n## Párový bootstrap: pipeline − model ({thous(a.n)} výběrů, seed {a.seed})\n")
    print("Záporný rozdíl = pipeline má nižší chybovost. p = dvoustranná bootstrapová hodnota.\n")
    print("| Část splitu | Srovnání | Δ WER [p. b.] (95% CI) | p | Δ CER [p. b.] (95% CI) | p |\n|---|---|---|---|---|---|")
    for nm, s in (sets[0], sets[2]):
        idx = rng.integers(0, len(s), size=(a.n, len(s)))
        for k in ("parakeet", "whisper"):
            cells = []
            for e, nn in (("we", "wn"), ("ce", "cn")):
                d = (E["pipeline"][e][s] - E[k][e][s]); N = E["pipeline"][nn][s]
                d0 = 100 * d.sum() / N.sum()
                dd = 100 * d[idx].sum(1) / N[idx].sum(1)
                lo, hi = np.percentile(dd, [2.5, 97.5])
                p = min(1.0, 2 * min((dd <= 0).mean(), (dd >= 0).mean()))
                cells += [f"{sg(d0)} ({sg(lo)} až {sg(hi)})", "< 0,001" if p < 0.001 else fmt(p, 3)]
            print(f"| {nm} | pipeline − {NAMES[k]} | " + " | ".join(cells) + " |")

    print("\n## WER podle délky věty (počet slov normalizované reference)\n")
    print("| Délka věty | Počet vět | " + " | ".join(NAMES[k] for k in RUNS) + " |\n|---|---|" + "---|" * len(RUNS))
    wn = E["pipeline"]["wn"]
    for nm, lo, hi in GROUPS + [("celkem", 0, 10 ** 9)]:
        s = np.where((wn >= lo) & (wn <= hi))[0]
        print(f"| {nm} | {thous(len(s))} | " + " | ".join(fmt(wer(k, s)) for k in RUNS) + " |")

    # ukázky
    P, Pk, W = D["pipeline"], D["parakeet"], D["whisper"]
    cats = {"A": [], "B": [], "C": [], "D": []}
    for i in range(n):
        p, q, w = P[i], Pk[i], W[i]
        if p["wn"] > 14:
            continue
        if p["we"] == 0 and q["we"] > 0 and w["we"] == 0:
            cats["A"].append(i)          # LLM zvolil správnou variantu Whisperu místo chybného Parakeetu
        elif p["we"] == 0 and q["we"] > 0 and w["we"] > 0:
            cats["B"].append(i)          # obě varianty chybné, výsledek správně (oprava / sloučení)
        elif p["we"] > 0 and min(q["we"], w["we"]) == 0:
            cats["C"].append(i)          # jedna varianta byla správně, výsledek chybný (horší volba)
        elif p["we"] > max(q["we"], w["we"]):
            cats["D"].append(i)          # výsledek horší než obě varianty
    titles = {"A": "LLM převzal správnou variantu Whispera místo chybné varianty Parakeetu",
              "B": "obě varianty chybné, výsledný přepis bez chyby",
              "C": "jedna varianta bez chyby, výsledný přepis chybný (horší volba)",
              "D": "výsledný přepis horší než obě varianty"}
    with open(a.examples, "w", encoding="utf-8") as f:
        f.write("# Ukázky výběru LLM na CV17 (normalizovaný text)\n\nVygenerováno skriptem `analyze_cv17.py`. "
                "Varianty = samostatné běhy modelů z benchmarku (viz poznámka ve skriptu). Věty do 14 slov.\n\n")
        f.write("| Kategorie | Počet vzorků |\n|---|---|\n")
        for c in cats:
            f.write(f"| {c} – {titles[c]} | {len(cats[c])} |\n")
        for c in cats:
            f.write(f"\n## {c} – {titles[c]}\n")
            for i in cats[c][:8]:
                f.write(f"\n`{ids[i]}`\n\n| | text | chyb |\n|---|---|---|\n")
                for lab, r, key in (("Reference", P[i], "ref"), ("Parakeet", Pk[i], "hyp"), ("Whisper", W[i], "hyp"), ("Pipeline", P[i], "hyp")):
                    f.write(f"| {lab} | {r[key]} | {'' if lab == 'Reference' else r['we']} |\n")
    print(f"\nUkázky: `{a.examples}` (kategorie A {len(cats['A'])}, B {len(cats['B'])}, C {len(cats['C'])}, D {len(cats['D'])} vzorků do 14 slov).")


if __name__ == "__main__":
    main()
