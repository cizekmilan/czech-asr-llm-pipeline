#!/usr/bin/env python3

#
# Uloženo/upraveno: 2026-06-13 00:49:31 +02:00
#
# Účel:
#   Analyzovat jeden existující WAV soubor přesně v podobě, v jaké je uložen.
#   Skript pro tento jeden vstup exportuje spektrogram a graf peak/average
#   spektra. Hodí se pro reálné nahrávky z ústředny, včetně nativního 8kHz
#   telefonního audia.
#
# Rozdíl oproti test_spectro.py:
#   Tento skript nevytváří degradované varianty a neprovádí simulaci
#   "16 kHz -> 8 kHz -> 16 kHz". Pro řízené porovnání použijte
#   test_spectro.py.
#
# Výstupy:
#   PNG a SVG soubory ve složce spectrogram_output/.

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.io import wavfile


# ============================================================
# CONFIG
# ============================================================

OUTPUT_DIR = Path("spectrogram_output")

# maximální zobrazovaná frekvence v grafech
DISPLAY_MAX_FREQ = 8000

# rozsah dB pro vykreslení
MIN_DB = -100
MAX_DB = 0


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
# COMPUTE SPECTROGRAM
# ============================================================

# 25 ms okno
nperseg = int(0.025 * sr)

# 15 ms overlap
noverlap = int(0.015 * sr)

f, t, Sxx = signal.spectrogram(
    audio,
    fs=sr,
    nperseg=nperseg,
    noverlap=noverlap,
    scaling="spectrum",
    mode="magnitude"
)

# převod na dB
Sxx_db = 20 * np.log10(Sxx + 1e-10)


# ============================================================
# SAVE SPECTROGRAM
# ============================================================

plt.figure(figsize=(12, 6))

plt.pcolormesh(
    t,
    f,
    Sxx_db,
    shading="gouraud",
    vmin=MIN_DB,
    vmax=MAX_DB
)

plt.ylabel("Frequency (Hz)")
plt.xlabel("Time (s)")
plt.title(f"Spectrogram ({sr} Hz)")
plt.colorbar(label="dB")

plt.ylim(0, DISPLAY_MAX_FREQ)

plt.tight_layout()

spectrogram_path = (
    OUTPUT_DIR / f"01_spectrogram_{sr_suffix}.png"
)

# Stejný graf ukládáme jako rastrový PNG i vektorový SVG.
plt.savefig(spectrogram_path, dpi=200)
plt.savefig(spectrogram_path.with_suffix(".svg"))
plt.close()

print(f"Uloženo: {spectrogram_path}")
print(f"Uloženo: {spectrogram_path.with_suffix('.svg')}")


# ============================================================
# COMPUTE SPECTRUM STATISTICS
# ============================================================

# maximum přes všechny časové rámce
peak_spectrum_db = np.max(Sxx_db, axis=1)

# průměr přes všechny časové rámce
average_spectrum_db = np.mean(Sxx_db, axis=1)


# ============================================================
# SAVE PEAK + AVERAGE SPECTRUM
# ============================================================

plt.figure(figsize=(12, 5))

plt.fill_between(
    f,
    average_spectrum_db,
    MIN_DB,
    alpha=0.35,
    label="Average"
)

plt.plot(
    f,
    peak_spectrum_db,
    linewidth=1.5,
    label="Peak"
)

plt.xlabel("Frequency (Hz)")
plt.ylabel("Level (dB)")
plt.title(f"Spectrum Analysis ({sr} Hz)")

plt.xlim(0, DISPLAY_MAX_FREQ)
plt.ylim(MIN_DB, MAX_DB)

plt.grid(True)
plt.legend()

plt.tight_layout()

peak_path = (
    OUTPUT_DIR / f"02_peak_spectrum_{sr_suffix}.png"
)

# Stejný graf ukládáme jako rastrový PNG i vektorový SVG.
plt.savefig(peak_path, dpi=200)
plt.savefig(peak_path.with_suffix(".svg"))
plt.close()

print(f"Uloženo: {peak_path}")
print(f"Uloženo: {peak_path.with_suffix('.svg')}")

print("========================================")
print("Hotovo.")
print("========================================")
