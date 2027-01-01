#!/usr/bin/env python3
"""Generate the README charts (light and dark SVG) from archived benchmark runs.

Values are read from the archived results in benchmarks/, so the charts always match
the published numbers. Only the Python standard library is needed:

    python docs/figures/generate_charts.py [--repo PATH] [--out PATH]

Every chart is written twice, as NAME.svg and NAME_dark.svg, with a transparent
background. The README switches between them with <picture>.
"""

from __future__ import annotations

import argparse
import json
import math
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
FONT = "'Liberation Sans', Arial, Helvetica, sans-serif"

THEMES = {
    "": dict(ink="#1f2328", muted="#59636e", grid="#d1d9e0", band="#eaf2ff", surface="#ffffff",
             own="#2a6fdb", own_text="#1f5fc4", local="#a9b1c2", cloud="#d9a653",
             local_pt="#7a8194", cloud_pt="#b7791f", s1="#7a8194", s2="#c3c9d6"),
    "_dark": dict(ink="#e6edf3", muted="#9198a1", grid="#30363d", band="#14233d", surface="#0d1117",
                  own="#4c8dff", own_text="#79aeff", local="#545d6b", cloud="#a87416",
                  local_pt="#8b949e", cloud_pt="#d29922", s1="#8b949e", s2="#4a525e"),
}

OWN, LOCAL, CLOUD = "own", "local", "cloud"
FW, OW, WC = "Faster Whisper", "OpenAI Whisper", "whisper.cpp"

# run name without the dataset prefix -> (label, inference engine, kind)
SYSTEMS = {
    "starnet_asr_api": ("my_asr pipeline (this project)", "", OWN),
    "parakeet_tdt_0_6b_v3": ("NVIDIA Parakeet TDT 0.6B v3", "", LOCAL),
    "parakeet_rnnt_1_1b": ("NVIDIA Parakeet RNN-T 1.1B (EN only)", "", LOCAL),
    "canary_1b_v2": ("NVIDIA Canary 1B v2", "", LOCAL),
    "voxtral_small": ("Mistral Voxtral Small 24B", "", LOCAL),
    "voxtral_mini": ("Mistral Voxtral Mini 3B", "", LOCAL),
    "qwen3_asr_1_7b": ("Qwen3-ASR 1.7B", "", LOCAL),
    "qwen3_asr_0_6b": ("Qwen3-ASR 0.6B", "", LOCAL),
    "telegram_tinyasr_pl_cs_sk": ("Telegram TinyASR*", "", LOCAL),
    "cloud_google_chirp3": ("Google Chirp 3", "", CLOUD),
    "cloud_elevenlabs_scribe_v2": ("ElevenLabs Scribe v2", "", CLOUD),
    "cloud_openai_gpt_transcribe": ("OpenAI GPT Transcribe", "", CLOUD),
    "cloud_uwebasr": ("UWebASR (Univ. of West Bohemia)", "", CLOUD),
    "cloud_mistral_voxtral_mini": ("Mistral Voxtral Transcribe 2", "", CLOUD),
    # tested after the thesis benchmark was closed, marked with an asterisk
    "nemotron_transcribe_30b_a4b": ("NVIDIA Nemotron-3.5-Transcribe 30B*", "", LOCAL),
    "qwen3_asr_cs_1_7b": ("Qwen3-ASR-CS 1.7B*", "", LOCAL),
    "cloud_elevenlabs_scribe_v3": ("ElevenLabs Scribe v3*", "", CLOUD),
}
for _size in ("large_v3", "large_v3_turbo", "medium", "small", "base", "tiny"):
    for _key, _engine in (("faster_whisper", FW), ("openai_whisper", OW), ("whisper_cpp", WC)):
        SYSTEMS[f"{_key}_{_size}"] = ("Whisper " + _size.replace("_", "-"), _engine, LOCAL)

# Archived runs that are intentionally left out of the charts.
NOT_IN_CHARTS = {"cloud_openai_gpt4o_transcribe"}
NOTE = "* tested after the thesis"

# WER [%] on Common Voice 17 by reference length; benchmarks/pipeline_analysis/results_cv17.md
BY_LENGTH = [("1 word", 87, 33.33, 36.78, 26.44), ("2–3 words", 664, 12.09, 17.51, 9.21),
             ("4–6 words", 3017, 7.21, 10.77, 4.99), ("7–10 words", 4159, 5.71, 8.48, 3.97),
             ("11+ words", 1140, 5.72, 8.90, 4.19), ("all", 9067, 6.27, 9.39, 4.43)]


def load(repo: Path, dataset: str) -> list[dict]:
    rows = []
    for path in sorted((repo / "benchmarks/asr_eval/output").glob(f"*_{dataset}_*/metrics.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        key = m["run_name"].removeprefix(dataset + "_")
        if key in NOT_IN_CHARTS:
            continue
        if key not in SYSTEMS:
            print(f"skipping unknown run {m['run_name']}")
            continue
        label, engine, kind = SYSTEMS[key]
        rows.append(dict(key=key, label=label, engine=engine, kind=kind, wer=m["wer"] * 100, rtfx=m["rtfx"]))
    return sorted(rows, key=lambda r: r["wer"])


def text(x, y, s, fill, size=13, anchor="start", weight="normal", style="normal"):
    extra = (f' font-weight="{weight}"' if weight != "normal" else "") + \
            (f' font-style="{style}"' if style != "normal" else "")
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{fill}"{extra}>{s}</text>'


def svg(w, h, title, desc, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="{FONT}" role="img"><title>{escape(title)}</title><desc>{escape(desc)}</desc>'
            + "".join(body) + "</svg>\n")


def bar(x, y, w, h, fill, r=3):
    """Bar anchored to the baseline, rounded only at the data end."""
    r = min(r, w / 2, h / 2)
    return (f'<path d="M{x:.1f},{y:.1f} h{w - r:.1f} a{r:.1f},{r:.1f} 0 0 1 {r:.1f},{r:.1f} v{h - 2 * r:.1f} '
            f'a{r:.1f},{r:.1f} 0 0 1 -{r:.1f},{r:.1f} h-{w - r:.1f} z" fill="{fill}"/>')


def legend(items, cx, y, t):
    widths = [22 + len(label) * 6.7 for label, _ in items]
    x = cx - (sum(widths) + 20 * (len(items) - 1)) / 2
    out = []
    for (label, color), w in zip(items, widths):
        out.append(f'<rect x="{x:.1f}" y="{y - 10}" width="12" height="12" rx="2" fill="{color}"/>')
        out.append(text(x + 18, y, label, t["ink"]))
        x += w + 20
    return out


def wer_bars(rows, title, subtitle, t):
    w, left, right, top, step = 800, 312, 706, 92, 21
    h = top + step * len(rows) + 26
    scale = (right - left) / 100
    bottom = top + step * len(rows)
    kinds = {r["kind"] for r in rows}
    out = [text(w / 2, 22, title, t["ink"], 17, "middle", "bold"), text(w / 2, 43, subtitle, t["muted"], 13, "middle")]
    items = [("my_asr pipeline", t["own"]), ("self-hosted model", t["local"])]
    out += legend(items + ([("cloud service", t["cloud"])] if CLOUD in kinds else []), w / 2, 70, t)
    for v in range(0, 101, 20):
        x = left + v * scale
        out.append(f'<line x1="{x:.1f}" y1="{top - 4}" x2="{x:.1f}" y2="{bottom}" stroke="{t["grid"]}"/>')
        out.append(text(x, bottom + 17, f"{v}%", t["muted"], 12, "middle"))
    for i, r in enumerate(rows):
        y, own = top + i * step, r["kind"] == OWN
        if own:
            out.append(f'<rect x="0" y="{y - 1.5}" width="{w}" height="{step}" rx="4" fill="{t["band"]}"/>')
        name = escape(r["label"])
        if r["engine"]:
            name += f'  <tspan fill="{t["muted"]}" font-style="italic">{r["engine"]}</tspan>'
        out.append(text(left - 10, y + 13.5, name, t["own_text"] if own else t["ink"], 13, "end", "bold" if own else "normal"))
        length = min(r["wer"], 104) * scale
        out.append(bar(left, y + 2, length, 14, t[r["kind"]]))
        if r["wer"] > 104:  # broken bar: the value does not fit the axis
            bx = left + 92 * scale
            out.append(f'<path d="M{bx:.1f},{y + 17} l6,-16 h5 l-6,16 z" fill="{t["surface"]}"/>')
        out.append(text(left + length + 7, y + 13.5, f'{r["wer"]:.2f}%', t["own_text"] if own else t["ink"], 12.5, weight="bold" if own else "normal"))
    return svg(w, h, title, f"{subtitle}. " + "; ".join(f'{r["label"]} {r["engine"]} {r["wer"]:.2f}%'.replace("  ", " ") for r in rows), out)


# label placement in the scatter plot: key -> (anchor, dx, dy)
PLACE = {"starnet_asr_api": ("end", -13, 5), "cloud_elevenlabs_scribe_v2": ("start", 11, -3),
         "cloud_google_chirp3": ("start", 11, 1), "cloud_elevenlabs_scribe_v3": ("end", -11, 9), "faster_whisper_large_v3": ("start", 9, 15),
         "whisper_cpp_large_v3": ("end", -9, 5), "faster_whisper_medium": ("end", -9, 5), "parakeet_tdt_0_6b_v3": ("end", 9, 20),
         "canary_1b_v2": ("start", 9, 5), "openai_whisper_large_v3_turbo": ("start", 9, 9),
         "whisper_cpp_large_v3_turbo": ("start", 9, -1), "faster_whisper_large_v3_turbo": ("start", 9, 13)}


def scatter(rows, t):
    rows = [r for r in rows if r["wer"] <= 55 and not r["key"].endswith("small")]
    w, h, left, right, top, bottom = 800, 470, 62, 776, 84, 418
    lx = lambda v: left + (right - left) * math.log10(v) / 3
    ly = lambda v: bottom - (bottom - top) * (v - 20) / 36
    title = "Accuracy vs. speed on real phone calls"
    out = [text(w / 2, 22, title, t["ink"], 17, "middle", "bold"),
           text(w / 2, 43, "183 customer-support calls · selected systems with WER up to 55% · " + NOTE, t["muted"], 13, "middle")]
    for v in range(20, 56, 5):
        out.append(f'<line x1="{left}" y1="{ly(v):.1f}" x2="{right}" y2="{ly(v):.1f}" stroke="{t["grid"]}"/>')
        out.append(text(left - 8, ly(v) + 4, f"{v}%", t["muted"], 12, "end"))
    for v in (1, 10, 100, 1000):
        out.append(f'<line x1="{lx(v):.1f}" y1="{top}" x2="{lx(v):.1f}" y2="{bottom}" stroke="{t["grid"]}"/>')
        out.append(text(lx(v), bottom + 18, f"{v}×", t["muted"], 12, "middle"))
    out.append(text((left + right) / 2, bottom + 42, "RTFx: times faster than real time, log scale (right = faster)", t["ink"], 13, "middle"))
    out.append(f'<text transform="translate(14 {(top + bottom) / 2}) rotate(-90)" font-size="13" text-anchor="middle" fill="{t["ink"]}">WER (down = more accurate)</text>')

    def mark(kind, x, y):
        if kind == OWN:
            pts = [(x + (10 if k % 2 == 0 else 4.3) * math.sin(k * math.pi / 5), y - (10 if k % 2 == 0 else 4.3) * math.cos(k * math.pi / 5)) for k in range(10)]
            return f'<polygon points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}" fill="{t["own"]}"/>'
        if kind == CLOUD:
            return f'<path d="M{x:.1f},{y - 6.5:.1f} l6.5,6.5 l-6.5,6.5 l-6.5,-6.5 z" fill="{t["cloud_pt"]}"/>'
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{t["local_pt"]}"/>'

    x = w / 2 - 205
    for label, kind, adv in (("my_asr pipeline", OWN, 140), ("self-hosted model", LOCAL, 150), ("cloud service", CLOUD, 0)):
        out += [mark(kind, x, 65), text(x + 14, 69.5, label, t["ink"])]
        x += adv
    for r in sorted(rows, key=lambda r: r["kind"] == OWN):
        x, y = lx(r["rtfx"]), ly(r["wer"])
        anchor, dx, dy = PLACE.get(r["key"], ("start", 9, 5))
        own = r["kind"] == OWN
        name = "my_asr pipeline" if own else r["label"].replace(" (Univ. of West Bohemia)", "").replace("NVIDIA ", "")
        if r["engine"]:
            name += f' <tspan fill="{t["muted"]}" font-style="italic">{r["engine"]}</tspan>'
        out += [mark(r["kind"], x, y), text(x + dx, y + dy, name, t["own_text"] if own else t["ink"], 12, anchor, "bold" if own else "normal")]
    return svg(w, h, title, "; ".join(f'{r["label"]} {r["engine"]}: WER {r["wer"]:.2f}%, RTFx {r["rtfx"]:.1f}' for r in rows), out)


def by_length(t):
    w, h, left, right, top, bottom = 800, 340, 46, 790, 88, 286
    scale = (bottom - top) / 40
    title = "Short utterances are the hardest for every system"
    out = [text(w / 2, 22, title, t["ink"], 17, "middle", "bold"),
           text(w / 2, 43, "WER on the Czech Common Voice 17 test split by number of reference words (lower is better)", t["muted"], 13, "middle")]
    out += legend([("Parakeet TDT 0.6B v3", t["s1"]), ("Whisper large-v3", t["s2"]), ("my_asr pipeline", t["own"])], w / 2, 70, t)
    for v in range(0, 41, 10):
        y = bottom - v * scale
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" stroke="{t["grid"]}"/>')
        out.append(text(left - 7, y + 4, f"{v}%", t["muted"], 12, "end"))
    group, bw = (right - left) / len(BY_LENGTH), 32
    for i, (label, n, *values) in enumerate(BY_LENGTH):
        cx = left + group * (i + 0.5)
        for k, (v, c) in enumerate(zip(values, ("s1", "s2", "own"))):
            x, bh = cx + (k - 1.5) * (bw + 2) + 1, v * scale
            out.append(f'<path d="M{x:.1f},{bottom} v-{bh - 3:.1f} a3,3 0 0 1 3,-3 h{bw - 6} a3,3 0 0 1 3,3 v{bh - 3:.1f} z" fill="{t[c]}"/>')
            out.append(text(x + bw / 2, bottom - bh - 5, f"{v:.1f}", t["own_text"] if c == "own" else t["muted"], 11.5, "middle", "bold" if c == "own" else "normal"))
        out.append(text(cx, bottom + 19, label, t["ink"], 13, "middle", "bold" if label == "all" else "normal"))
        out.append(text(cx, bottom + 36, f"n = {n:,}", t["muted"], 11.5, "middle"))
    return svg(w, h, title, "; ".join(f"{l}: Parakeet {a}%, Whisper {b}%, pipeline {c}%" for l, _, a, b, c in BY_LENGTH), out)


BANDWIDTH = [("16k", "Original audio, 16 kHz", "baseline"), ("8k_to_16k", "Downsampled to 8 kHz and back", "16 → 8 → 16 kHz"),
             ("lowpass_4k", "Low-pass filter", "above 4 kHz removed"), ("telephone_nb", "Telephone band", "300–3400 Hz")]


def bandwidth(repo, t):
    """Cost of limited audio bandwidth, Whisper large-v3 on Common Voice 17 (archived run used in the thesis)."""
    path = repo / ("benchmarks/sampling_rate_experiment/normalizer_comparison/wer_experiment_archive/"
                   "wer_experiment_260620_2312_BasicTextNormalizer/sampling_rate_wer_summary.json")
    m = json.loads(path.read_text(encoding="utf-8"))
    w, left, top, step = 800, 270, 66, 44
    scale, bottom = 400 / 15, top + step * len(BANDWIDTH)
    title = "What a phone line does to speech recognition"
    out = [text(w / 2, 22, title, t["ink"], 17, "middle", "bold"),
           text(w / 2, 43, "WER of Whisper large-v3 on the same 9,067 recordings of Common Voice 17 (lower is better)", t["muted"], 13, "middle")]
    for v in range(0, 16, 5):
        x = left + v * scale
        out.append(f'<line x1="{x:.1f}" y1="{top - 4}" x2="{x:.1f}" y2="{bottom}" stroke="{t["grid"]}"/>')
        out.append(text(x, bottom + 17, f"{v}%", t["muted"], 12, "middle"))
    base, desc = m["wer_16k"] * 100, []
    for i, (key, label, note) in enumerate(BANDWIDTH):
        y, v = top + i * step, m[f"wer_{key}"] * 100
        out.append(text(left - 12, y + 16, label, t["ink"], 13, "end"))
        out.append(text(left - 12, y + 32, note, t["muted"], 12, "end"))
        out.append(bar(left, y + 9, v * scale, 20, t["local"]))
        delta = f'  <tspan fill="{t["muted"]}" font-weight="normal">+{v - base:.2f} points</tspan>' if i else ""
        out.append(text(left + v * scale + 8, y + 23.5, f"{v:.2f}%{delta}", t["ink"], 13, weight="bold"))
        desc.append(f"{label} ({note}): {v:.2f}%")
    return svg(w, bottom + 28, title, "; ".join(desc), out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", type=Path, default=HERE.parents[1])
    p.add_argument("--out", type=Path, default=HERE)
    a = p.parse_args()
    cv17, calls = load(a.repo, "cv17"), load(a.repo, "local")
    for suffix, t in THEMES.items():
        charts = {
            "cv17_wer": wer_bars(cv17, "Word error rate on Common Voice 17", "Czech test split · 9,067 recordings of read speech · lower is better · " + NOTE, t),
            "calls_wer": wer_bars(calls, "Word error rate on real phone calls", "183 Czech customer-support calls · 8 kHz audio · lower is better · " + NOTE, t),
            "calls_wer_speed": scatter(calls, t),
            "cv17_wer_by_length": by_length(t),
            "phone_bandwidth": bandwidth(a.repo, t),
        }
        for name, content in charts.items():
            (a.out / f"{name}{suffix}.svg").write_text(content, encoding="utf-8")
    print(f"{len(cv17)} systems on cv17, {len(calls)} on calls")


if __name__ == "__main__":
    main()
