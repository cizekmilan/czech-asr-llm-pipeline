#!/usr/bin/env python3

#
# Uloženo/upraveno: 2026-06-13 00:49:31 +02:00
#
# Účel:
#   Porovnat spektrogramy v řízeném experimentu degradace sampling rate.
#   Skript očekává jeden původní 16kHz WAV soubor, vytvoří jeho 8kHz
#   variantu a tu následně převzorkuje zpět na 16 kHz. Exportuje tři
#   srovnatelné spektrogramy:
#     1. původní 16kHz signál,
#     2. signál převzorkovaný na 8 kHz,
#     3. 8kHz signál převzorkovaný zpět na 16 kHz.
#
# Rozdíl oproti test_spectro2.py:
#   Tento skript slouží pro simulaci "16 kHz -> 8 kHz -> 16 kHz".
#   test_spectro2.py analyzuje jeden existující WAV beze změn a navíc
#   exportuje peak/average spektrum.
#
# Výstupy:
#   PNG a SVG soubory ve složce spectrogram_compare_output/.

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy import signal
from pathlib import Path
import sys

if len(sys.argv) < 2:
    print("Použití: python spectro_compare.py vstup_16k.wav")
    sys.exit(1)

INPUT_WAV = sys.argv[1]
OUTPUT_DIR = Path("spectrogram_compare_output")
OUTPUT_DIR.mkdir(exist_ok=True)

# ===== NAČTENÍ PŮVODNÍHO AUDIA (očekává se 16 kHz) =====
sr_orig, audio_orig = wavfile.read(INPUT_WAV)

if audio_orig.ndim > 1:
    audio_orig = audio_orig.mean(axis=1)

audio_orig = audio_orig.astype(np.float32)
audio_orig /= np.max(np.abs(audio_orig))

print(f"Načteno: {INPUT_WAV}")
print(f"Sample rate: {sr_orig} Hz")

if sr_orig != 16000:
    print("⚠️ Upozornění: Vstup není 16 kHz.")

# ===== DEGRADACE NA 8 kHz =====
audio_8k = signal.resample_poly(audio_orig, 8000, sr_orig)

# ===== PŘEVZORKOVÁNÍ ZPĚT NA 16 kHz =====
audio_8k_up = signal.resample_poly(audio_8k, 16000, 8000)

# ===== FUNKCE PRO ULOŽENÍ SPEKTROGRAMU =====
def save_spectrogram(audio, sr, filename):
    f, t, Sxx = signal.spectrogram(
        audio,
        fs=sr,
        nperseg=int(0.025 * sr),
        noverlap=int(0.015 * sr),
        scaling="spectrum",
        mode="magnitude"
    )

    Sxx_db = 20 * np.log10(Sxx + 1e-10)

    plt.figure(figsize=(10, 6))
    plt.pcolormesh(t, f, Sxx_db, shading='gouraud')
    plt.ylabel("Frequency (Hz)")
    plt.xlabel("Time (s)")
    plt.title(filename)
    plt.colorbar(label="dB")

    # 👇 všechny grafy omezíme na 8 kHz
    plt.ylim(0, 8000)

    plt.tight_layout()
    # Stejný graf ukládáme jako rastrový PNG i vektorový SVG.
    output_path = OUTPUT_DIR / filename
    plt.savefig(output_path, dpi=200)
    plt.savefig(output_path.with_suffix(".svg"))
    plt.close()


# ===== VYGENEROVÁNÍ TŘÍ POROVNÁVACÍCH GRAFŮ =====
save_spectrogram(audio_orig, sr_orig, "01_original_16k.png")
save_spectrogram(audio_8k, 8000, "02_downsampled_8k.png")
save_spectrogram(audio_8k_up, 16000, "03_8k_then_upsampled_to_16k.png")

print("Hotovo.")
print("Uloženo do:", OUTPUT_DIR)
