#!/usr/bin/env python3
#
# Uloženo/upraveno: 2026-06-21 03:39:18 +02:00
#
# Účel:
#   Jednotný skript pro vizuální porovnání původního 16kHz audia a varianty,
#   která je degradovaná na 8 kHz a následně převzorkovaná zpět na 16 kHz.
#   Vstupem je jeden WAV soubor se sampling rate 16 kHz.
#
#   Skript vytvoří:
#     1. 2x log-mel reprezentaci,
#     2. 2x klasický spektrogram,
#     3. 2x peak spektrum, tj. maximum energie přes celý čas pro každou
#        frekvenci.
#
# Důležité:
#   Normalizace probíhá pouze jednou podle původního 16kHz signálu. Odvozená
#   varianta 16 kHz → 8 kHz → 16 kHz už se znovu nenormalizuje. Díky tomu
#   jsou oba grafy lépe srovnatelné a nevzniká umělý posun úrovní způsobený
#   samostatnou normalizací každého souboru.
#
# Výstupy:
#   PNG a SVG soubory ve složce sampling_rate_comparison_output/<název_wavu>/.

import sys
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.io import wavfile


# ============================================================
# VZHLED GRAFŮ / VELIKOST PÍSMA PRO LEPŠÍ ČITELNOST
# ============================================================

plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 22,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "figure.titlesize": 18,
})


# ============================================================
# KONFIGURACE
# ============================================================

TARGET_SR = 16000
DEGRADED_SR = 8000

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "sampling_rate_comparison_output"

DISPLAY_MAX_FREQ = 8000
MIN_DB = -100
MAX_DB = 0

MEL_BINS = 128
MEL_FMAX = 8000
LOGMEL_DYNAMIC_RANGE_DB = 80

WINDOW_MS = 25
HOP_MS = 10

EPS = 1e-10


# ============================================================
# ARGUMENTY
# ============================================================

if len(sys.argv) < 2:
    print(f"Použití: {sys.argv[0]} vstup_16k.wav")
    sys.exit(1)

input_wav = Path(sys.argv[1])
output_dir = OUTPUT_DIR / input_wav.stem
output_dir.mkdir(parents=True, exist_ok=True)


# ============================================================
# POMOCNÉ FUNKCE
# ============================================================

def normalize_once(audio):
    """Normalizuje pouze původní signál, odvozené varianty už ne."""
    peak = np.max(np.abs(audio))
    if peak > 0:
        return audio / peak
    return audio


def match_length(audio, target_length):
    """Srovná délku po převzorkování kvůli drobnému zaokrouhlení filtrů."""
    if len(audio) > target_length:
        return audio[:target_length]
    if len(audio) < target_length:
        return np.pad(audio, (0, target_length - len(audio)))
    return audio


def compute_spectrogram_db(audio, sr):
    nperseg = int((WINDOW_MS / 1000) * sr)
    noverlap = int((15 / 1000) * sr)

    frequencies, times, spectrum = signal.spectrogram(
        audio,
        fs=sr,
        nperseg=nperseg,
        noverlap=noverlap,
        scaling="spectrum",
        mode="magnitude",
    )

    spectrum_db = 20 * np.log10(spectrum + EPS)
    return frequencies, times, spectrum_db


def compute_logmel_db(audio, sr):
    n_fft = int((WINDOW_MS / 1000) * sr)
    hop = int((HOP_MS / 1000) * sr)

    _, _, stft = signal.stft(
        audio,
        fs=sr,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
        nfft=n_fft,
    )

    power_spectrum = np.abs(stft) ** 2

    # Slaneyova mel filtrbanka počítá váhy přímo pro frekvenční body FFT.
    # Na rozdíl od původního zaokrouhlení hranic filtrů na celá čísla tak
    # nevytváří prázdné řádky při kombinaci n_fft=400 a 128 mel pásem.
    mel_filter = librosa.filters.mel(
        sr=sr,
        n_fft=n_fft,
        n_mels=MEL_BINS,
        fmin=0,
        fmax=min(MEL_FMAX, sr / 2),
        htk=False,
        norm="slaney",
    )

    empty_filters = np.flatnonzero(np.max(mel_filter, axis=1) == 0)
    if len(empty_filters):
        raise RuntimeError(
            "Mel filtrbanka obsahuje prázdné filtry s indexy: "
            f"{empty_filters.tolist()}"
        )

    mel_spectrum = mel_filter @ power_spectrum
    return 10 * np.log10(np.maximum(mel_spectrum, EPS))


def save_current_figure(path_without_suffix, save_svg=True):
    """Stejný graf ukládáme jako rastrový PNG, případně i vektorový SVG."""
    png_path = path_without_suffix.with_suffix(".png")

    plt.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.02,  # okraje
    )

    if save_svg:
        svg_path = path_without_suffix.with_suffix(".svg")
        plt.savefig(
            svg_path,
            bbox_inches="tight",
            pad_inches=0.02,  # okraje
        )
        print(f"Uloženo: {svg_path}")

    plt.close()
    print(f"Uloženo: {png_path}")


def save_spectrogram_image(frequencies, times, spectrum_db, title, filename):
    fig, ax = plt.subplots(figsize=(12, 6))
    mesh = ax.pcolormesh(
        times,
        frequencies,
        spectrum_db,
        shading="gouraud",
        vmin=MIN_DB,
        vmax=MAX_DB,
    )

    ax.set_title(title, pad=12)
    ax.set_xlabel("Čas (s)", labelpad=4)
    ax.set_ylabel("Frekvence (Hz)", labelpad=4)
    ax.set_ylim(0, DISPLAY_MAX_FREQ)

    fig.colorbar(
        mesh,
        ax=ax,
        label="Úroveň (dB)",
        pad=0.01,
    )

    fig.tight_layout(pad=0.3)
    save_current_figure(output_dir / filename, save_svg=False)


def save_peak_spectrum_image(frequencies, spectrum_db, title, filename):
    peak_spectrum_db = np.max(spectrum_db, axis=1)
    average_spectrum_db = np.mean(spectrum_db, axis=1)

    plt.figure(figsize=(12, 5))
    plt.fill_between(
        frequencies,
        average_spectrum_db,
        MIN_DB,
        alpha=0.35,
        label="Průměr v čase",
    )
    plt.plot(
        frequencies,
        peak_spectrum_db,
        linewidth=1.5,
        label="Maximum v čase",
    )
    plt.title(title, pad=12)
    plt.xlabel("Frekvence (Hz)", labelpad=8)
    plt.ylabel("Úroveň (dB)")
    plt.xlim(0, DISPLAY_MAX_FREQ)
    plt.ylim(MIN_DB, MAX_DB)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    save_current_figure(output_dir / filename, save_svg=True)


def save_logmel_image(logmel_db, title, filename, vmin, vmax):
    fig, ax = plt.subplots(figsize=(12, 6))
    img = ax.imshow(
        logmel_db,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        vmin=vmin,
        vmax=vmax,
    )

    ax.set_title(title, pad=12)
    ax.set_xlabel("Časové rámce", labelpad=4)
    ax.set_ylabel("Mel filtry")

    fig.colorbar(
        img,
        ax=ax,
        label="Log-mel energie (dB)",
        pad=0.01,
    )

    fig.tight_layout(pad=0.3)
    save_current_figure(output_dir / filename, save_svg=False)


# ============================================================
# NAČTENÍ A PŘÍPRAVA AUDIA
# ============================================================

sr, audio = wavfile.read(input_wav)

if sr != TARGET_SR:
    print(f"Chyba: vstup musí mít sampling rate {TARGET_SR} Hz, ale má {sr} Hz.")
    sys.exit(2)

if audio.ndim > 1:
    audio = audio.mean(axis=1)

audio_16k = normalize_once(audio.astype(np.float32))

# Odvozená varianta simuluje ztrátu informace při 8kHz záznamu a následný
# technický převod zpět na 16 kHz, který typicky vyžaduje ASR model.
audio_8k = signal.resample_poly(audio_16k, DEGRADED_SR, TARGET_SR)
audio_8k_to_16k = signal.resample_poly(audio_8k, TARGET_SR, DEGRADED_SR)
audio_8k_to_16k = match_length(audio_8k_to_16k, len(audio_16k))

print("========================================")
print(f"Načteno                      : {input_wav}")
print(f"Sampling rate vstupu          : {sr} Hz")
print(f"Délka vstupu                  : {len(audio_16k) / sr:.2f} s")
print(f"Odvozená varianta             : {TARGET_SR} Hz → {DEGRADED_SR} Hz → {TARGET_SR} Hz")
print(f"Výstupní složka               : {output_dir}")
print("========================================")


# ============================================================
# VÝPOČET GRAFŮ
# ============================================================

f_16k, t_16k, spectrogram_16k_db = compute_spectrogram_db(audio_16k, TARGET_SR)
f_8to16, t_8to16, spectrogram_8to16_db = compute_spectrogram_db(
    audio_8k_to_16k,
    TARGET_SR,
)

logmel_16k_db = compute_logmel_db(audio_16k, TARGET_SR)
logmel_8to16_db = compute_logmel_db(audio_8k_to_16k, TARGET_SR)

# Oba log-mel obrázky používají společnou barevnou škálu. Horní mez je
# společné maximum, dolní mez je pevný dynamický rozsah pod tímto maximem.
logmel_vmax = max(np.max(logmel_16k_db), np.max(logmel_8to16_db))
logmel_vmin = logmel_vmax - LOGMEL_DYNAMIC_RANGE_DB


# ============================================================
# EXPORT
# ============================================================

save_logmel_image(
    logmel_16k_db,
    "Log-mel reprezentace – původní 16 kHz",
    "01_logmel_original_16k",
    logmel_vmin,
    logmel_vmax,
)

save_logmel_image(
    logmel_8to16_db,
    "Log-mel reprezentace – 16 kHz → 8 kHz → 16 kHz",
    "02_logmel_8k_then_16k",
    logmel_vmin,
    logmel_vmax,
)

save_spectrogram_image(
    f_16k,
    t_16k,
    spectrogram_16k_db,
    "Spektrogram – původní 16 kHz",
    "03_spectrogram_original_16k",
)

save_spectrogram_image(
    f_8to16,
    t_8to16,
    spectrogram_8to16_db,
    "Spektrogram – 16 kHz → 8 kHz → 16 kHz",
    "04_spectrogram_8k_then_16k",
)

save_peak_spectrum_image(
    f_16k,
    spectrogram_16k_db,
    "Spektrum energie – původní 16 kHz",
    "05_peak_spectrum_original_16k",
)

save_peak_spectrum_image(
    f_8to16,
    spectrogram_8to16_db,
    "Spektrum energie – 16 kHz → 8 kHz → 16 kHz",
    "06_peak_spectrum_8k_then_16k",
)

print("========================================")
print("Hotovo.")
print("========================================")
