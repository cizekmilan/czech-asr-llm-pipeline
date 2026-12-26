#!/usr/bin/env python3

#
# Uloženo/upraveno: 2026-06-13 00:49:31 +02:00
#
# Účel:
#   Analyzovat jeden existující WAV soubor přesně v podobě, v jaké je uložen,
#   a exportovat jeho log-mel reprezentaci. Hodí se pro reálné nahrávky
#   z ústředny, včetně nativního 8kHz telefonního audia.
#
# Rozdíl oproti test_logmel.py:
#   Tento skript nevytváří degradované varianty a neprovádí simulaci
#   "16 kHz -> 8 kHz -> 16 kHz". Pro řízené porovnání použijte
#   test_logmel.py.
#
# Výstupy:
#   PNG a SVG soubory ve složce logmel_output/.

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.io import wavfile


# ============================================================
# CONFIG
# ============================================================

OUTPUT_DIR = Path("logmel_output")

MEL_BINS = 128
FMAX = 8000

# STFT parametry
WINDOW_MS = 25
HOP_MS = 10


# ============================================================
# ARGUMENTS
# ============================================================

if len(sys.argv) < 2:
    print(f"Použití: {sys.argv[0]} vstup.wav")
    sys.exit(1)

INPUT_WAV = sys.argv[1]

OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================
# LOAD AUDIO
# ============================================================

sr, audio = wavfile.read(INPUT_WAV)

# stereo -> mono
if audio.ndim > 1:
    audio = audio.mean(axis=1)

# převod na float32
audio = audio.astype(np.float32)

# bezpečná normalizace
peak = np.max(np.abs(audio))
if peak > 0:
    audio /= peak

# suffix pro názvy souborů
# např. 8000 -> "8k", 16000 -> "16k"
sr_suffix = f"{sr // 1000}k"

print("========================================")
print(f"Načteno      : {INPUT_WAV}")
print(f"Sample rate  : {sr} Hz")
print(f"Počet vzorků : {len(audio)}")
print(f"Délka        : {len(audio) / sr:.2f} s")
print("========================================")

if sr != 16000:
    print("⚠️  Upozornění: Audio nemá sample rate 16000 Hz")


# ============================================================
# MEL SCALE HELPERS
# ============================================================

def hz_to_mel(hz):
    return 2595 * np.log10(1 + hz / 700)


def mel_to_hz(mel):
    return 700 * (10 ** (mel / 2595) - 1)


# ============================================================
# CREATE MEL FILTERBANK
# ============================================================

def create_mel_filterbank(sr, n_fft, n_mels, fmax):

    fmin = 0
    fmax = min(fmax, sr / 2)

    mel_min = hz_to_mel(fmin)
    mel_max = hz_to_mel(fmax)

    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)

    hz_points = mel_to_hz(mel_points)

    bin_points = np.floor(
        (n_fft + 1) * hz_points / sr
    ).astype(int)

    max_bin = n_fft // 2

    bin_points = np.clip(bin_points, 0, max_bin)

    filterbank = np.zeros((n_mels, max_bin + 1))

    # vytvoření trojúhelníkových mel filtrů
    for m in range(1, n_mels + 1):

        f_m_minus = bin_points[m - 1]
        f_m = bin_points[m]
        f_m_plus = bin_points[m + 1]

        # ochrana proti degenerovaným filtrům
        if f_m_minus == f_m or f_m == f_m_plus:
            continue

        # levá hrana
        for k in range(f_m_minus, f_m):
            filterbank[m - 1, k] = (
                (k - f_m_minus) / (f_m - f_m_minus)
            )

        # pravá hrana
        for k in range(f_m, f_m_plus):
            filterbank[m - 1, k] = (
                (f_m_plus - k) / (f_m_plus - f_m)
            )

    return filterbank


# ============================================================
# COMPUTE LOG-MEL
# ============================================================

def compute_logmel(audio, sr):

    # převod ms -> samples
    n_fft = int((WINDOW_MS / 1000) * sr)
    hop = int((HOP_MS / 1000) * sr)

    # STFT
    f, t, Zxx = signal.stft(
        audio,
        fs=sr,
        nperseg=n_fft,
        noverlap=n_fft - hop
    )

    # power spectrogram
    Sxx = np.abs(Zxx) ** 2

    # mel filterbank
    mel_filter = create_mel_filterbank(
        sr,
        n_fft,
        MEL_BINS,
        FMAX
    )

    # mel spectrogram
    mel_spec = np.dot(mel_filter, Sxx)

    # log-mel
    log_mel = np.log(mel_spec + 1e-9)

    return log_mel


# ============================================================
# SAVE IMAGE
# ============================================================

def save_logmel_image(log_mel, sr, output_path):

    plt.figure(figsize=(10, 6))

    plt.imshow(
        log_mel,
        aspect="auto",
        origin="lower",
        interpolation="nearest"
    )

    plt.title(f"Log-Mel Spectrogram ({sr} Hz)")
    plt.xlabel("Time frames")
    plt.ylabel("Mel bins")

    plt.colorbar(label="Log energy")

    plt.tight_layout()

    # Stejný graf ukládáme jako rastrový PNG i vektorový SVG.
    plt.savefig(output_path, dpi=200)
    plt.savefig(output_path.with_suffix(".svg"))

    plt.close()


# ============================================================
# VYGENEROVÁNÍ LOG-MEL REPREZENTACE
# ============================================================

log_mel = compute_logmel(audio, sr)

output_path = (
    OUTPUT_DIR / f"01_logmel_{sr_suffix}.png"
)

save_logmel_image(
    log_mel,
    sr,
    output_path
)

print(f"Uloženo: {output_path}")
print(f"Uloženo: {output_path.with_suffix('.svg')}")

print("========================================")
print("Hotovo.")
print("========================================")
