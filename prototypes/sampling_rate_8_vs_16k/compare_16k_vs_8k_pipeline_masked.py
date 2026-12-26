#!/usr/bin/env python3
#
# Uloženo/upraveno: 2026-06-14 22:34:44 +02:00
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
#   varianta 16 kHz -> 8 kHz -> 16 kHz už se znovu nenormalizuje. Díky tomu
#   jsou oba grafy lépe srovnatelné a nevzniká umělý posun úrovní způsobený
#   samostatnou normalizací každého souboru.
#
#   U degradované varianty se při vykreslení maskuje pásmo nad 4 kHz, protože
#   po průchodu přes 8kHz sampling rate už toto pásmo neobsahuje reálnou
#   informaci. Slabé zbytky nad 4 kHz mohou vznikat konečnou strmostí filtrů
#   při převzorkování, únikem energie při STFT nebo numerickým šumem. Pro
#   interpretační grafy je proto férovější zobrazit toto pásmo jako nedostupné.
#
# Výstupy:
#   PNG a SVG soubory ve složce sampling_rate_comparison_output/<název_wavu>/.

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.io import wavfile


# ============================================================
# KONFIGURACE
# ============================================================

TARGET_SR = 16000
DEGRADED_SR = 8000
DEGRADED_NYQUIST_HZ = DEGRADED_SR / 2
MASK_UNAVAILABLE_BAND_IN_PLOTS = True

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


def hz_to_mel(hz):
    return 2595 * np.log10(1 + hz / 700)


def mel_to_hz(mel):
    return 700 * (10 ** (mel / 2595) - 1)


def create_mel_filterbank(sr, n_fft, n_mels, fmax):
    fmin = 0
    fmax = min(fmax, sr / 2)

    mel_min = hz_to_mel(fmin)
    mel_max = hz_to_mel(fmax)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bin_points = np.floor((n_fft + 1) * hz_points / sr).astype(int)

    max_bin = n_fft // 2
    bin_points = np.clip(bin_points, 0, max_bin)

    filterbank = np.zeros((n_mels, max_bin + 1))

    for m in range(1, n_mels + 1):
        left = bin_points[m - 1]
        center = bin_points[m]
        right = bin_points[m + 1]

        if left == center or center == right:
            continue

        for k in range(left, center):
            filterbank[m - 1, k] = (k - left) / (center - left)

        for k in range(center, right):
            filterbank[m - 1, k] = (right - k) / (right - center)

    return filterbank


def mel_bin_centers_hz(sr, n_mels, fmax):
    fmax = min(fmax, sr / 2)
    mel_min = hz_to_mel(0)
    mel_max = hz_to_mel(fmax)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    return mel_to_hz(mel_points[1:-1])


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
        nperseg=n_fft,
        noverlap=n_fft - hop,
    )

    power_spectrum = np.abs(stft) ** 2
    mel_filter = create_mel_filterbank(sr, n_fft, MEL_BINS, MEL_FMAX)
    mel_spectrum = np.dot(mel_filter, power_spectrum)

    return 10 * np.log10(mel_spectrum + EPS)


def save_current_figure(path_without_suffix):
    """Stejný graf ukládáme jako rastrový PNG i vektorový SVG."""
    png_path = path_without_suffix.with_suffix(".png")
    svg_path = path_without_suffix.with_suffix(".svg")
    plt.savefig(png_path, dpi=200)
    plt.savefig(svg_path)
    plt.close()
    print(f"Uloženo: {png_path}")
    print(f"Uloženo: {svg_path}")


def mask_unavailable_frequency_band(values, frequencies, bandlimit_hz, floor_value):
    if bandlimit_hz is None:
        return values

    masked = np.array(values, copy=True)
    masked[frequencies > bandlimit_hz, ...] = floor_value
    return masked


def save_spectrogram_image(
    frequencies,
    times,
    spectrum_db,
    title,
    filename,
    bandlimit_hz=None,
):
    spectrum_db = mask_unavailable_frequency_band(
        spectrum_db,
        frequencies,
        bandlimit_hz,
        MIN_DB,
    )

    plt.figure(figsize=(12, 6))
    plt.pcolormesh(
        times,
        frequencies,
        spectrum_db,
        shading="gouraud",
        vmin=MIN_DB,
        vmax=MAX_DB,
    )
    plt.title(title)
    plt.xlabel("Čas (s)")
    plt.ylabel("Frekvence (Hz)")
    plt.ylim(0, DISPLAY_MAX_FREQ)
    plt.colorbar(label="Úroveň (dB)")
    plt.tight_layout()
    save_current_figure(output_dir / filename)


def save_peak_spectrum_image(frequencies, spectrum_db, title, filename, bandlimit_hz=None):
    spectrum_db = mask_unavailable_frequency_band(
        spectrum_db,
        frequencies,
        bandlimit_hz,
        MIN_DB,
    )

    peak_spectrum_db = np.max(spectrum_db, axis=1)
    average_spectrum_db = np.mean(spectrum_db, axis=1)

    plt.figure(figsize=(12, 5))
    plt.fill_between(
        frequencies,
        average_spectrum_db,
        MIN_DB,
        alpha=0.35,
        label="Průměr přes čas",
    )
    plt.plot(
        frequencies,
        peak_spectrum_db,
        linewidth=1.5,
        label="Maximum přes čas",
    )
    plt.title(title)
    plt.xlabel("Frekvence (Hz)")
    plt.ylabel("Úroveň (dB)")
    plt.xlim(0, DISPLAY_MAX_FREQ)
    plt.ylim(MIN_DB, MAX_DB)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    save_current_figure(output_dir / filename)


def save_logmel_image(
    logmel_db,
    title,
    filename,
    vmin,
    vmax,
    mel_centers_hz,
    bandlimit_hz=None,
):
    logmel_db = mask_unavailable_frequency_band(
        logmel_db,
        mel_centers_hz,
        bandlimit_hz,
        vmin,
    )

    plt.figure(figsize=(12, 6))
    plt.imshow(
        logmel_db,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        vmin=vmin,
        vmax=vmax,
    )
    plt.title(title)
    plt.xlabel("Časové rámce")
    plt.ylabel("Mel filtry")
    plt.colorbar(label="Log-mel energie (dB)")
    plt.tight_layout()
    save_current_figure(output_dir / filename)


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
print(f"Odvozená varianta             : {TARGET_SR} Hz -> {DEGRADED_SR} Hz -> {TARGET_SR} Hz")
if MASK_UNAVAILABLE_BAND_IN_PLOTS:
    print(f"Maskování v grafech           : degradovaná varianta nad {DEGRADED_NYQUIST_HZ:.0f} Hz")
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
mel_centers_hz = mel_bin_centers_hz(TARGET_SR, MEL_BINS, MEL_FMAX)

degraded_plot_bandlimit_hz = None
if MASK_UNAVAILABLE_BAND_IN_PLOTS:
    degraded_plot_bandlimit_hz = DEGRADED_NYQUIST_HZ

# Oba log-mel obrázky používají společnou barevnou škálu. Horní mez je
# společné maximum, dolní mez je pevný dynamický rozsah pod tímto maximem.
logmel_vmax = max(np.max(logmel_16k_db), np.max(logmel_8to16_db))
logmel_vmin = logmel_vmax - LOGMEL_DYNAMIC_RANGE_DB


# ============================================================
# EXPORT
# ============================================================

save_logmel_image(
    logmel_16k_db,
    "Log-mel reprezentace - původní 16 kHz",
    "01_logmel_original_16k",
    logmel_vmin,
    logmel_vmax,
    mel_centers_hz,
)

save_logmel_image(
    logmel_8to16_db,
    "Log-mel reprezentace - 16 kHz -> 8 kHz -> 16 kHz",
    "02_logmel_8k_then_16k",
    logmel_vmin,
    logmel_vmax,
    mel_centers_hz,
    degraded_plot_bandlimit_hz,
)

save_spectrogram_image(
    f_16k,
    t_16k,
    spectrogram_16k_db,
    "Spektrogram - původní 16 kHz",
    "03_spectrogram_original_16k",
)

save_spectrogram_image(
    f_8to16,
    t_8to16,
    spectrogram_8to16_db,
    "Spektrogram - 16 kHz -> 8 kHz -> 16 kHz",
    "04_spectrogram_8k_then_16k",
    degraded_plot_bandlimit_hz,
)

save_peak_spectrum_image(
    f_16k,
    spectrogram_16k_db,
    "Peak spektrum - původní 16 kHz",
    "05_peak_spectrum_original_16k",
)

save_peak_spectrum_image(
    f_8to16,
    spectrogram_8to16_db,
    "Peak spektrum - 16 kHz -> 8 kHz -> 16 kHz",
    "06_peak_spectrum_8k_then_16k",
    degraded_plot_bandlimit_hz,
)

print("========================================")
print("Hotovo.")
print("========================================")
