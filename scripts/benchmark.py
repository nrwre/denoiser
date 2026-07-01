"""Benchmark spectral subtraction and Wiener filtering against a do-nothing
baseline, across a few input SNR levels, on the synthetic speech-like signal.

This is what I use to back up the "X dB improvement" claim with numbers
instead of just showing a nice-looking spectrogram.

Run:
    python scripts/benchmark.py
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from denoiser import metrics, spectral_subtract, wiener_filter
from scripts.generate_demo_audio import (
    LEADING_SILENCE_S,
    SR,
    add_noise_at_snr,
    synthesize_speech_like,
)

SNR_LEVELS_DB = [0, 5, 10, 15]


def main():
    rng = np.random.default_rng(42)
    leading_silence = np.zeros(int(SR * LEADING_SILENCE_S))
    speech = synthesize_speech_like(SR, 4.0, rng)
    clean = np.concatenate([leading_silence, speech])

    rows = []
    for snr in SNR_LEVELS_DB:
        noisy, noise = add_noise_at_snr(clean, snr, rng)
        noisy[: len(leading_silence)] = noise[: len(leading_silence)]

        for method_name, fn in [
            ("spectral_subtraction", spectral_subtract),
            ("wiener", wiener_filter),
        ]:
            denoised = fn(noisy, SR)
            result = metrics.snr_improvement_db(clean, noisy, denoised, SR)
            rows.append({"input_snr_db": snr, "method": method_name, **result})

    out_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "benchmark.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    header = f"{'SNR in':>8} {'method':>22} {'seg-SNR before':>16} {'seg-SNR after':>16} {'improvement':>13}"
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['input_snr_db']:>7}dB {r['method']:>22} "
            f"{r['segmental_snr_before_db']:>15.2f}dB {r['segmental_snr_after_db']:>15.2f}dB "
            f"{r['improvement_db']:>+12.2f}dB"
        )
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
