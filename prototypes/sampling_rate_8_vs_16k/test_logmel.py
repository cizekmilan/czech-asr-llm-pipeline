#!/usr/bin/env python3

#
# Uloženo/upraveno: 2026-06-13 00:49:31 +02:00
#
# Účel:
#   Porovnat log-mel reprezentace v řízeném experimentu degradace sampling
#   rate. Skript očekává jeden původní 16kHz WAV soubor, vytvoří jeho 8kHz
#   variantu a tu následně převzorkuje zpět na 16 kHz. Exportuje tři
#   srovnatelné log-mel obrázky:
#     1. původní 16kHz signál,
#     2. signál převzorkovaný na 8 kHz,
#     3. 8kHz signál převzorkovaný zpět na 16 kHz.
#
# Rozdíl oproti test_logmel2.py:
#   Tento skript slouží pro simulaci "16 kHz -> 8 kHz -> 16 kHz".
#   test_logmel2.py analyzuje jeden existující WAV beze změn.
#
# Výstupy:
#   PNG a SVG soubory ve složce logmel_compare_output/.

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy import signal
from pathlib import Path
import sys

if len(sys.argv) < 2:
    print("Použití: python logmel_compare.py vstup_16k.wav")
    sys.exit(1)

INPUT_WAV = sys.argv[1]
OUTPUT_DIR = Path("logmel_compare_output")
OUTPUT_DIR.mkdir(exist_ok=True)

MEL_BINS = 128
FMAX = 8000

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


# ===== POMOCNÉ FUNKCE PRO MEL ŠKÁLU =====
def hz_to_mel(hz):
    return 2595 * np.log10(1 + hz / 700)

def mel_to_hz(mel):
    return 700 * (10**(mel / 2595) - 1)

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
        f_m_minus = bin_points[m - 1]
        f_m = bin_points[m]
        f_m_plus = bin_points[m + 1]

        if f_m_minus == f_m or f_m == f_m_plus:
            continue

        for k in range(f_m_minus, f_m):
            filterbank[m - 1, k] = (k - f_m_minus) / (f_m - f_m_minus)

        for k in range(f_m, f_m_plus):
            filterbank[m - 1, k] = (f_m_plus - k) / (f_m_plus - f_m)

    return filterbank


# ===== FUNKCE PRO ULOŽENÍ LOG-MEL OBRÁZKU =====
def save_logmel(audio, sr, filename):

    n_fft = int(0.025 * sr)
    hop = int(0.01 * sr)

    f, t, Zxx = signal.stft(
        audio,
        fs=sr,
        nperseg=n_fft,
        noverlap=n_fft - hop
    )

    Sxx = np.abs(Zxx) ** 2

    mel_filter = create_mel_filterbank(sr, n_fft, MEL_BINS, FMAX)
    mel_spec = np.dot(mel_filter, Sxx)
    log_mel = np.log(mel_spec + 1e-9)

    plt.figure(figsize=(10, 6))
    plt.imshow(
        log_mel,
        aspect='auto',
        origin='lower',
        interpolation='nearest'
    )

    plt.title(filename)
    plt.xlabel("Time frames")
    plt.ylabel("Mel bins")
    plt.colorbar(label="Log energy")

    plt.tight_layout()
    # Stejný graf ukládáme jako rastrový PNG i vektorový SVG.
    output_path = OUTPUT_DIR / filename
    plt.savefig(output_path, dpi=200)
    plt.savefig(output_path.with_suffix(".svg"))
    plt.close()


# ===== VYGENEROVÁNÍ TŘÍ POROVNÁVACÍCH GRAFŮ =====
save_logmel(audio_orig, sr_orig, "01_original_16k.png")
save_logmel(audio_8k, 8000, "02_downsampled_8k.png")
save_logmel(audio_8k_up, 16000, "03_8k_then_upsampled_to_16k.png")

print("Hotovo.")
print("Uloženo do:", OUTPUT_DIR)
