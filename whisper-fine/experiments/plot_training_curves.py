#!/usr/bin/env python3
"""Překreslení historických tréninkových logů; neprovádí trénink ani evaluaci.

Kanonické umístění: whisper-fine/experiments/plot_training_curves.py v praktickém repozitáři.
Vyžaduje pouze Python >= 3.10 a Matplotlib (na whisperu dostupný v python3).

    python3 whisper-fine/experiments/plot_training_curves.py
    python3 whisper-fine/experiments/plot_training_curves.py --experiments 002 003 005 008

Původní training_curves.svg zůstává nedotčený. Nové soubory mají příponu
_matplotlib.svg a _matplotlib.png (300 dpi). Existující výstupy skript bez
--overwrite nepřepíše. Hodnoty jsou souhrny po epochách, nikoli step loss.
WER pochází výhradně z tréninkového logu; pozdější evaluace se nepřimíchávají.
Osy loss a WER mají nezávislé lineární rozsahy, které se mezi běhy mohou lišit.

Typografie vychází z prototypes/sampling_rate_8_vs_16k/
compare_16k_vs_8k_pipeline.py: písmo 14, nadpis 22, osy 16, legenda 14 bodů.
Vybrané grafy do přílohy (E002, E003, E008) mají legendu uvnitř a nižší plátno.
Při exportu mají navíc 60 px nahoře a 10 px dole (při 300 dpi), bez přidání
bočních okrajů; SVG používá fyzicky odpovídající rozměry.
Červená svislice a číslo epochy v těchto grafech označují poslední checkpoint
uložený jako BEST podle logu, nikoli nutně absolutní minimum validačního WER.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.transforms import Bbox


@dataclass(frozen=True)
class Run:
    id: str
    directory: str
    log: str
    epochs: int
    metrics: tuple[str, ...] = ("train", "validation", "wer")
    variant: bool = False

    @property
    def output_stem(self) -> str:
        variant = "_variant" if self.variant else ""
        return f"training_curves{variant}_matplotlib"


RUNS = (
    Run("001", "001_lora-large-v3-cv13", "train_20260127_031843.log", 5),
    Run("001", "001_lora-large-v3-cv13", "train large-v3_2.txt", 4,
        ("validation", "wer"), variant=True),
    Run("002", "002_lora-large-v3-parczech", "train_20260202_022618.log", 9),
    Run("003", "003_full-small-parczech-50k", "train_20260211_194527.log", 7),
    Run("004", "004_debug-small-parczech-100", "train_20260219_010731.log", 15),
    Run("005", "005_full-small-parczech-100k", "train_20260219_014432.log", 15),
    Run("007", "007_full-small-parczech-1m", "train_20260227_104504.log", 2),
    Run("008", "008_full-small-cv-parczech", "train_20260322_224437.log", 3),
    Run("010", "010_lora-medium-cv17", "train medium.txt", 7, ("wer",)),
)

NUMBER = r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
EPOCH = re.compile(r"===\s*Epoch\s+(\d+)\s*/\s*(\d+)\s*===")
BEST_SAVED = re.compile(r"(?:WER improved, saving checkpoint\.|Saved BEST model\.)")
METRICS = {
    "train": re.compile(rf"\b(?:Training loss \(avg\.\)|Train loss)\s*:\s*({NUMBER})"),
    "validation": re.compile(rf"\b(?:Validation|Val) loss\s*:\s*({NUMBER})"),
    "wer": re.compile(rf"\b(?:Validation|Val) WER\s*:\s*({NUMBER})"),
}
SERIES = {
    "train": ("Trénovací loss", "#0072B2", "o", "-"),
    "validation": ("Validační loss", "#D55E00", "s", "-"),
    "wer": ("Validační WER", "#009E73", "D", "--"),
}
INSIDE_LEGEND_EXPERIMENTS = {"002", "003", "008"}
BEST_COLOR = "#c62828"
EXPORT_DPI = 300
BASE_PADDING_INCHES = 0.02
TOP_PADDING_PX = 60
BOTTOM_PADDING_PX = 10
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 14,
    "axes.titlesize": 22,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "figure.titlesize": 18,
    "axes.axisbelow": True,
    "axes.unicode_minus": True,
    # Obrysy písma zachovají vzhled SVG i bez instalovaného fontu ve Wordu.
    "svg.fonttype": "path",
    "svg.hashsalt": "whisper-training-curves",
}


def parse_epochs(text: str) -> list[dict[str, float | int]]:
    """Čti jen explicitní epochové souhrny, i z konzolových logů s CR/tqdm."""
    headers = list(EPOCH.finditer(text))
    if not headers:
        raise ValueError("Log neobsahuje žádné hlavičky epoch.")
    rows = []
    planned = {int(match[2]) for match in headers}
    if len(planned) != 1:
        raise ValueError("Log obsahuje více různých plánů epoch; odděl jednotlivé běhy.")
    for index, header in enumerate(headers):
        epoch = int(header[1])
        if epoch != index + 1 or epoch > int(header[2]):
            raise ValueError(f"Duplicitní, vynechaná nebo neplatná epocha {epoch}.")
        stop = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        block = text[header.end():stop]
        row = {"epoch": epoch, "best_saved": bool(BEST_SAVED.search(block))}
        for name, pattern in METRICS.items():
            values = pattern.findall(block)
            if len(values) > 1:
                raise ValueError(f"Epocha {epoch}: nejednoznačná metrika {name}.")
            if values:
                value = float(values[0])
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"Epocha {epoch}: neplatná hodnota {name}.")
                row[name] = value
        rows.append(row)
    return rows


def load_run(root: Path, run: Run) -> tuple[Path, list[dict], str]:
    source = root / run.directory / run.log
    raw = source.read_bytes()
    rows = parse_epochs(raw.decode("utf-8-sig", errors="replace"))
    if len(rows) != run.epochs:
        raise ValueError(f"{source}: očekáváno {run.epochs} epoch, nalezeno {len(rows)}.")
    for row in rows:
        found = set(row) - {"epoch", "best_saved"}
        if found != set(run.metrics):
            raise ValueError(f"{source}, epocha {row['epoch']}: metriky {found}, "
                             f"očekáváno {set(run.metrics)}.")
    if run.id in INSIDE_LEGEND_EXPERIMENTS and not any(row["best_saved"] for row in rows):
        raise ValueError(f"{source}: chybí záznam o uložení BEST checkpointu.")
    return source, rows, hashlib.sha256(raw).hexdigest()


def decimal_comma(value: float, _position: int) -> str:
    """Česká desetinná čárka, bez nadbytečných nul a záporné nuly."""
    return ("0" if abs(value) < 1e-12 else f"{value:g}").replace(".", ",")


def make_figure(run: Run, rows: list[dict]):
    with plt.rc_context(STYLE):
        legend_inside = run.id in INSIDE_LEGEND_EXPERIMENTS
        # Odstraněných 0,7 palce odpovídá původnímu pásu pro legendu;
        # vlastní vykreslovací plocha tak zůstává přibližně stejně vysoká.
        fig, loss_ax = plt.subplots(figsize=(12, 4.3 if legend_inside else 5))
        has_loss = any(name != "wer" for name in run.metrics)
        wer_ax = loss_ax.twinx() if has_loss else loss_ax
        axes = (loss_ax, wer_ax) if has_loss else (wer_ax,)
        for axis in axes:
            axis.spines["top"].set_visible(False)
            axis.tick_params(axis="both", pad=6)
            axis.yaxis.set_major_formatter(FuncFormatter(decimal_comma))
            axis.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=4))

        loss_ax.set_title(f"E{run.id} – průběh trénování"
                          + (" (další běh)" if run.variant else ""), pad=12)
        loss_ax.set_xlabel("Epocha", labelpad=8)
        epochs = [row["epoch"] for row in rows]
        loss_ax.set_xticks(epochs)
        loss_ax.set_xlim(epochs[0] - 0.2, epochs[-1] + 0.2)
        loss_ax.grid(True, color="#d5d5d5", linewidth=0.8, alpha=0.8)
        if legend_inside:
            best_epoch = next(row["epoch"] for row in reversed(rows) if row["best_saved"])
            for epoch, tick in zip(epochs, loss_ax.xaxis.get_major_ticks()):
                if epoch == best_epoch:
                    # Použij existující čáru rastru, nikoli další překryvnou čáru.
                    # Axisbelow ji zachová za datovými křivkami a jejich body.
                    tick.gridline.set_color(BEST_COLOR)
                    tick.gridline.set_linewidth(1.2)
                    tick.gridline.set_linestyle((0, (5, 4)))
                    tick.gridline.set_alpha(1)
                    tick.label1.set_color(BEST_COLOR)
                    tick.label1.set_fontweight("bold")
        if has_loss:
            loss_ax.set_ylabel("Ztráta (loss)", labelpad=10)
            max_loss = max(row[name] for row in rows for name in run.metrics if name != "wer")
            loss_ax.set_ylim(0, max_loss * 1.1 if max_loss else 1)
            wer_ax.grid(False)
        wer_ax.set_ylabel("Normalizovaný WER [%]", labelpad=12)
        wer_values = [row["wer"] for row in rows]
        padding = max((max(wer_values) - min(wer_values)) * 0.12, 0.15)
        wer_ax.set_ylim(max(0, min(wer_values) - padding), max(wer_values) + padding)

        lines = []
        for name in run.metrics:
            label, color, marker, linestyle = SERIES[name]
            axis = wer_ax if name == "wer" else loss_ax
            line, = axis.plot(epochs, [row[name] for row in rows], label=label,
                              color=color, marker=marker, linestyle=linestyle,
                              linewidth=2.2, markersize=6, markeredgewidth=0.8,
                              markeredgecolor="white")
            lines.append(line)
        if legend_inside:
            # Legenda patří na vrchní osu, aby její bílé pozadí fungovalo
            # správně i při kombinaci loss a WER přes twinx().
            wer_ax.legend(lines, [line.get_label() for line in lines],
                          loc="upper right", ncol=1, frameon=True,
                          fancybox=False, facecolor="white", framealpha=1,
                          edgecolor="#cccccc", handlelength=2.5,
                          borderaxespad=0.6, borderpad=0.6, labelspacing=0.4)
            fig.tight_layout()
        else:
            fig.legend(lines, [line.get_label() for line in lines],
                       loc="lower center", bbox_to_anchor=(0.5, 0.05),
                       ncol=len(lines), frameon=True, fancybox=False,
                       edgecolor="#cccccc", handlelength=2.5, columnspacing=1.6)
            fig.tight_layout(rect=(0, 0.14, 1, 1))
        return fig


def export_bbox(fig, run: Run):
    """Rastrový export: svislé okraje bez změny měřítka nebo bočních okrajů."""
    if run.id not in INSIDE_LEGEND_EXPERIMENTS:
        return "tight"
    # Rozměry počítej stejným rastrovým rendererem jako dosavadní PNG.
    fig.set_dpi(EXPORT_DPI)
    fig.canvas.draw()
    bounds = fig.get_tightbbox(fig.canvas.get_renderer()).padded(BASE_PADDING_INCHES)
    return Bbox.from_extents(bounds.x0, bounds.y0 - BOTTOM_PADDING_PX / EXPORT_DPI,
                             bounds.x1, bounds.y1 + TOP_PADDING_PX / EXPORT_DPI)


def pad_svg(data: bytes) -> bytes:
    """Rozšiř pouze výšku SVG; zachovej původní šířku a celý vektorový obsah."""
    text = data.decode("utf-8")
    match = re.search(r"<svg\b[^>]*>", text)
    if match is None:
        raise ValueError("Export neobsahuje kořenový element SVG.")
    tag = match[0]
    viewbox = re.search(r'\bviewBox="([^"]+)"', tag)
    height = re.search(r'\bheight="([0-9.]+)pt"', tag)
    if viewbox is None or height is None:
        raise ValueError("Neočekávané rozměry SVG z Matplotlib.")
    x, y, width, old_height = map(float, viewbox[1].split())
    top = TOP_PADDING_PX * 72 / EXPORT_DPI
    bottom = BOTTOM_PADDING_PX * 72 / EXPORT_DPI
    new_height = old_height + top + bottom
    # Posun viewBox přidá prostor nad obsahem bez změny cest nebo měřítka.
    new_tag = tag.replace(height[0], f'height="{float(height[1]) + top + bottom:.6f}pt"')
    new_tag = new_tag.replace(viewbox[0],
                              f'viewBox="{x:.6f} {y - top:.6f} {width:.6f} {new_height:.6f}"')
    background = (f'\n <rect x="{x:.6f}" y="{y - top:.6f}" '
                  f'width="{width:.6f}" height="{new_height:.6f}" fill="white"/>')
    return (text[:match.start()] + new_tag + background + text[match.end():]).encode("utf-8")


def render_run(root: Path, run: Run, source: Path, rows: list[dict], digest: str) -> None:
    description = (f"Zdroj: {run.directory}/{run.log}; SHA-256: {digest}. "
                   f"Epochy: {len(rows)}; metriky: {', '.join(run.metrics)}. "
                   "Souhrny po epochách; nezávislé lineární osy loss a WER; bez vyhlazování.")
    if run.id in INSIDE_LEGEND_EXPERIMENTS:
        best_epoch = next(row["epoch"] for row in reversed(rows) if row["best_saved"])
        description += (f" Červená svislice: uložený BEST checkpoint, epocha {best_epoch}; "
                        "nejde nutně o absolutní minimum validačního WER.")
    fig = make_figure(run, rows)
    try:
        bounds = export_bbox(fig, run)
        for extension in ("svg", "png"):
            output = root / run.directory / f"{run.output_stem}.{extension}"
            metadata = {"Title": f"E{run.id} – průběh trénování", "Description": description}
            if extension == "svg":
                metadata["Date"] = None
            svg_buffer = (BytesIO() if extension == "svg"
                          and run.id in INSIDE_LEGEND_EXPERIMENTS else None)
            # rc_context platí i při exportu kvůli přenositelnosti písma v SVG.
            with plt.rc_context(STYLE):
                fig.savefig(svg_buffer if svg_buffer is not None else output,
                            format=extension, dpi=EXPORT_DPI,
                            bbox_inches=bounds if extension == "png" else "tight",
                            pad_inches=BASE_PADDING_INCHES,
                            facecolor="white", metadata=metadata)
            if svg_buffer is not None:
                output.write_bytes(pad_svg(svg_buffer.getvalue()))
                svg_buffer.close()
            print(f"{output.relative_to(root)} ({len(rows)} epoch)")
    finally:
        plt.close(fig)
    missing = set(METRICS) - set(run.metrics)
    if missing:
        print(f"  Poznámka: {source.name} neobsahuje souhrny {', '.join(sorted(missing))}; "
              "chybějící křivky nejsou doplněny ani odhadnuty.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent,
                        help="Adresář experiments; standardně adresář tohoto skriptu.")
    parser.add_argument("--experiments", nargs="+", choices=sorted({run.id for run in RUNS}),
                        help="Volitelný výběr ID bez E; standardně všechny zachované běhy.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Přepsat pouze výstupy *_matplotlib.svg/png, nikoli původní SVG.")
    args = parser.parse_args()
    root = args.root.resolve()
    selected = [run for run in RUNS if not args.experiments or run.id in args.experiments]
    # Ověř všechny zdroje i kolize dřív, než zapíšeš první výstup.
    prepared = [(run, *load_run(root, run)) for run in selected]
    if not args.overwrite:
        for run in selected:
            for extension in ("svg", "png"):
                output = root / run.directory / f"{run.output_stem}.{extension}"
                if output.exists():
                    parser.error(f"Výstup již existuje: {output}; použij --overwrite.")
    for run, source, rows, digest in prepared:
        render_run(root, run, source, rows, digest)


if __name__ == "__main__":
    main()
