"""Analýza pipeline (my_asr) na vlastním datasetu telefonních hovorů z uložených variant přepisu.

Vstupem jsou JSON soubory, které služba ukládá do ASR_ANALYSIS_DIR (my_asr/llm_refiner.py,
write_asr_analysis): pro každý společný úsek řeči obsahují varianty přepisu modelů Parakeet a Whisper
a výsledný text po zpracování jazykovým modelem. Soubory obsahují přepisy hovorů s osobními údaji,
proto nejsou součástí repozitáře a skript vypisuje pouze souhrnné hodnoty.

Skript:
1. přiřadí JSON soubory k nahrávkám datasetu (podle délky audia a nejnižší WER vůči referenci),
2. spočítá korpusovou WER/CER výsledného přepisu a obou variant (tj. přepisů modelů nad
   společnými úseky řeči v pipeline) a samostatných modelů z benchmarku,
3. párovým bootstrapem po nahrávkách (Bisani & Ney 2004) odhadne 95% intervaly spolehlivosti
   rozdílů: přínos segmentace (varianta v pipeline − samostatný model z benchmarku)
   a přínos jazykového modelu (výsledek − varianta),
4. vypíše, jak často výsledný text úseku odpovídá jedné z variant,
5. rozebere úpravy výsledného textu oproti variantě Whisper (zda nová slova pocházejí z varianty
   Parakeet a jaká slova jazykový model vypouští).

Použití (z adresáře benchmarks/pipeline_analysis):
    python analyze_local.py --analysis-dir /cesta/asr_analysis --run <běh pipeline> > results_local.md
"""
import argparse, glob, json, os, re, unicodedata
import numpy as np
import jiwer

OUT = "../asr_eval/output"
STANDALONE = {"whisper_bm": "20260831_230218_local_faster_whisper_large_v3",
              "parakeet_bm": "20260901_012414_local_parakeet_tdt_0_6b_v3"}
NAMES = {"final": "Pipeline (výsledný přepis)", "whisper": "Varianta Whisper v pipeline",
         "parakeet": "Varianta Parakeet v pipeline", "run": "Pipeline – výstup běhu benchmarku",
         "whisper_bm": "Whisper large-v3 (Faster Whisper) – benchmark", "parakeet_bm": "Parakeet TDT 0.6B v3 – benchmark"}


def normalize(s):
    """Kopie whisper.normalizers.BasicTextNormalizer (stejná normalizace jako asr_eval)."""
    s = s.lower()
    s = re.sub(r"[<\[][^>\]]*[>\]]", "", s)
    s = re.sub(r"\(([^)]+?)\)", "", s)
    s = "".join(" " if unicodedata.category(c)[0] in "MSP" else c for c in unicodedata.normalize("NFKC", s)).lower()
    return re.sub(r"\s+", " ", s).strip()


def load_run(run):
    rows = {}
    path = run if os.path.isdir(run) else os.path.join(OUT, run)
    with open(os.path.join(path, "predictions.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows[r["id"]] = r
    return rows


def errs(ref, hyp):
    w, c = jiwer.process_words(ref, hyp), jiwer.process_characters(ref, hyp)
    return w.substitutions + w.deletions + w.insertions, c.substitutions + c.deletions + c.insertions


def fmt(v, d=2):
    return f"{v:.{d}f}".replace(".", ",")


def sg(v, d=2):
    return ("+" if v >= 0 else "−") + fmt(abs(v), d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis-dir", required=True)
    ap.add_argument("--run", required=True, help="běh pipeline (název v ../asr_eval/output nebo cesta) – reference a výstup služby")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    run = load_run(a.run)
    for r in run.values():
        assert normalize(r["prediction"]) == r["prediction_norm"], "normalizace neodpovídá asr_eval"
    jobs = []
    for f in sorted(glob.glob(os.path.join(a.analysis_dir, "*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        segs = sorted(d["segments"], key=lambda s: s["start"])
        txt = {"final": " ".join(s["final"]["text"] for s in segs)}
        for key, model in (("whisper", "whisper"), ("parakeet", "parakeet")):
            txt[key] = " ".join(" ".join(v["text"] for v in s["asr_variants"] if model in v["source"]["model"]) for s in segs)
        jobs.append(dict(end=max(s["end"] for s in segs) if segs else 0.0, segs=segs,
                         norm={k: normalize(v) for k, v in txt.items()}))

    # přiřazení k nahrávkám: kandidáti podle délky audia, pak nejnižší WER výsledného přepisu
    ids, used = [], set()
    for j in jobs:
        cand = [i for i, r in run.items() if r["audio_duration_sec"] + 0.5 >= j["end"]]
        best = sorted((jiwer.wer(run[i]["reference_norm"], j["norm"]["final"] or "x"), i) for i in cand)
        assert best and best[0][0] < 0.8 and (len(best) == 1 or best[1][0] - best[0][0] > 0.2), "nejednoznačné přiřazení"
        assert best[0][1] not in used
        used.add(best[0][1]); ids.append(best[0][1])
    assert len(ids) == len(run), f"přiřazeno {len(ids)} z {len(run)} nahrávek"

    st = {k: load_run(v) for k, v in STANDALONE.items()}
    E = {}
    for k in ("final", "whisper", "parakeet", "run", "whisper_bm", "parakeet_bm"):
        we, ce = [], []
        for i, j in zip(ids, jobs):
            ref = run[i]["reference_norm"]
            hyp = {"run": run[i]["prediction_norm"]}.get(k) if k == "run" else \
                  st[k][i]["prediction_norm"] if k in st else j["norm"][k]
            if k in st:
                assert st[k][i]["reference_norm"] == ref
            e = errs(ref, hyp); we.append(e[0]); ce.append(e[1])
        E[k] = dict(we=np.array(we, float), ce=np.array(ce, float))
    wn = np.array([len(run[i]["reference_norm"].split()) for i in ids], float)
    cn = np.array([len(run[i]["reference_norm"]) for i in ids], float)
    W = lambda k, s=slice(None): 100 * E[k]["we"][s].sum() / wn[s].sum()
    C = lambda k, s=slice(None): 100 * E[k]["ce"][s].sum() / cn[s].sum()

    print("# Analýza pipeline na vlastním datasetu telefonních hovorů\n")
    print(f"Vygenerováno skriptem `analyze_local.py`; běh pipeline `{os.path.basename(a.run.rstrip('/'))}`, {len(ids)} nahrávek, "
          f"{sum(len(j['segs']) for j in jobs)} společných úseků řeči. Varianty přepisu pocházejí z JSON souborů "
          "ASR_ANALYSIS_DIR téhož běhu (nejsou v repozitáři, obsahují osobní údaje).\n")
    print("Korpusová WER a CER v % po normalizaci (BasicTextNormalizer), nižší = lepší.\n")
    print("| Přepis | WER | CER |\n|---|---:|---:|")
    for k in ("run", "final", "whisper", "parakeet", "whisper_bm", "parakeet_bm"):
        print(f"| {NAMES[k]} | {fmt(W(k))} | {fmt(C(k))} |")
    print("\n„Výsledný přepis“ je text složený z JSON souborů (výsledek jazykového modelu po úsecích); "
          "měl by odpovídat výstupu běhu benchmarku.\n")

    rng = np.random.default_rng(a.seed)
    n = len(ids)
    B = rng.integers(0, n, size=(a.n, n))
    print(f"## Párový bootstrap po nahrávkách ({a.n} opakování, seed {a.seed})\n")
    print("Rozdíl korpusové WER/CER v procentních bodech (záporné = první přepis je lepší).\n")
    print("| Srovnání | ΔWER | 95% IS | p | ΔCER | 95% IS |\n|---|---:|---:|---:|---:|---:|")
    pairs = [("final", "whisper", "přínos LLM vůči variantě Whisper"),
             ("final", "parakeet", "přínos LLM vůči variantě Parakeet"),
             ("whisper", "whisper_bm", "segmentace: Whisper v pipeline vs. benchmark"),
             ("parakeet", "parakeet_bm", "segmentace: Parakeet v pipeline vs. benchmark"),
             ("final", "whisper_bm", "pipeline vs. Whisper z benchmarku"),
             ("final", "parakeet_bm", "pipeline vs. Parakeet z benchmarku")]
    for x, y, lab in pairs:
        dw = E[x]["we"] - E[y]["we"]; dc = E[x]["ce"] - E[y]["ce"]
        bw = 100 * dw[B].sum(1) / wn[B].sum(1); bc = 100 * dc[B].sum(1) / cn[B].sum(1)
        obs = 100 * dw.sum() / wn.sum(); obc = 100 * dc.sum() / cn.sum()
        p = min(1.0, 2 * min((bw >= 0).mean(), (bw <= 0).mean()))
        ps = "< 0,001" if p < 0.001 else fmt(p, 3)
        print(f"| {lab} | {sg(obs)} | {sg(np.percentile(bw, 2.5))} až {sg(np.percentile(bw, 97.5))} | {ps} "
              f"| {sg(obc)} | {sg(np.percentile(bc, 2.5))} až {sg(np.percentile(bc, 97.5))} |")

    # shoda výsledného textu úseku s variantami
    cnt = {"parakeet": 0, "whisper": 0, "obě": 0, "jiný": 0}; words = dict(cnt)
    for j in jobs:
        for s in j["segs"]:
            f = normalize(s["final"]["text"])
            v = {m: normalize(" ".join(x["text"] for x in s["asr_variants"] if m in x["source"]["model"])) for m in ("parakeet", "whisper")}
            k = "obě" if f == v["parakeet"] == v["whisper"] else "parakeet" if f == v["parakeet"] else "whisper" if f == v["whisper"] else "jiný"
            cnt[k] += 1; words[k] += len(f.split())
    ns, nw = sum(cnt.values()), sum(words.values())
    print("\n## Shoda výsledného textu úseku s variantami (po normalizaci)\n")
    print("| Výsledný text úseku | úseků | % úseků | % slov |\n|---|---:|---:|---:|")
    lab = {"parakeet": "shodný s variantou Parakeet", "whisper": "shodný s variantou Whisper",
           "obě": "shodný s oběma (varianty stejné)", "jiný": "kombinace / úprava jazykovým modelem"}
    for k in ("parakeet", "whisper", "obě", "jiný"):
        print(f"| {lab[k]} | {cnt[k]} | {fmt(100 * cnt[k] / ns, 1)} | {fmt(100 * words[k] / nw, 1)} |")


    # úpravy výsledného textu oproti variantě Whisper
    fill = {"eee", "ee", "eh", "ehm", "hm", "hmm", "mhm", "mm", "no", "jo", "jj", "aha", "ehe", "ano", "tak", "jako", "to", "že", "a"}
    c = dict.fromkeys(("n", "S", "S_p", "D", "D_p", "D_f", "I", "I_p", "closer_w", "closer_p", "seg"), 0)
    for j in jobs:
        for s in j["segs"]:
            f = normalize(s["final"]["text"])
            v = {m: normalize(" ".join(x["text"] for x in s["asr_variants"] if m in x["source"]["model"])) for m in ("parakeet", "whisper")}
            if not v["whisper"] or not f:
                continue
            ow, op = jiwer.process_words(v["whisper"], f), jiwer.process_words(v["parakeet"] or "x", f)
            ew, ep = (o.substitutions + o.deletions + o.insertions for o in (ow, op))
            c["seg"] += 1; c["closer_w"] += ew < ep; c["closer_p"] += ep < ew
            pset = set(v["parakeet"].split()); r, h = ow.references[0], ow.hypotheses[0]; c["n"] += len(r)
            for al in ow.alignments[0]:
                if al.type == "delete":
                    for w in r[al.ref_start_idx:al.ref_end_idx]:
                        c["D"] += 1; c["D_p"] += w not in pset; c["D_f"] += w in fill
                elif al.type in ("insert", "substitute"):
                    k = "I" if al.type == "insert" else "S"
                    for w in h[al.hyp_start_idx:al.hyp_end_idx]:
                        c[k] += 1; c[k + "_p"] += w in pset
    pc = lambda x, y: fmt(100 * x / y, 0) if y else "–"
    print("\n## Úpravy výsledného textu oproti variantě Whisper\n")
    print(f"Výsledný text úseku je blíže (menší počet slovních změn) variantě Whisper u {pc(c['closer_w'], c['seg'])} % úseků, "
          f"variantě Parakeet u {pc(c['closer_p'], c['seg'])} %. Oproti variantě Whisper ({c['n']} slov) obsahuje výsledný text:\n")
    print("| Úprava | slov | % slov varianty Whisper | podíl odpovídající variantě Parakeet |\n|---|---:|---:|---:|")
    print(f"| záměna slova | {c['S']} | {fmt(100 * c['S'] / c['n'], 1)} | {pc(c['S_p'], c['S'])} % (nové slovo je ve variantě Parakeet) |")
    print(f"| vložení slova | {c['I']} | {fmt(100 * c['I'] / c['n'], 1)} | {pc(c['I_p'], c['I'])} % (vložené slovo je ve variantě Parakeet) |")
    print(f"| vypuštění slova | {c['D']} | {fmt(100 * c['D'] / c['n'], 1)} | {pc(c['D_p'], c['D'])} % (vypuštěné slovo chybí i ve variantě Parakeet) |")
    print(f"\nZ vypuštěných slov tvoří {pc(c['D_f'], c['D'])} % krátká výplňová a hovorová slova (např. jo, no, to, jako, tak, mhm).")


if __name__ == "__main__":
    main()
