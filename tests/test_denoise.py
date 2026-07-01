import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from denoiser import metrics, spectral_subtract, wiener_filter


def _make_noisy_tone(sr=16000, duration_s=2.0, snr_db=5.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(sr * duration_s)) / sr
    # A couple of harmonics plus a slow amplitude envelope, so it's not
    # a single pure tone (which spectral subtraction would trivially "solve").
    clean = 0.6 * np.sin(2 * np.pi * 220 * t) + 0.3 * np.sin(2 * np.pi * 440 * t)
    clean *= 0.5 - 0.5 * np.cos(2 * np.pi * 0.5 * t)

    leading_silence = np.zeros(int(sr * 0.3))
    clean = np.concatenate([leading_silence, clean])

    signal_power = np.mean(clean ** 2)
    noise = rng.normal(0, 1, size=clean.shape)
    noise *= np.sqrt((signal_power / (10 ** (snr_db / 10))) / np.mean(noise ** 2))
    noisy = clean + noise
    noisy[: len(leading_silence)] = noise[: len(leading_silence)]
    return clean, noisy, sr


def test_spectral_subtraction_improves_snr():
    clean, noisy, sr = _make_noisy_tone()
    denoised = spectral_subtract(noisy, sr)
    result = metrics.snr_improvement_db(clean, noisy, denoised, sr)
    assert result["improvement_db"] > 0


def test_wiener_improves_snr():
    clean, noisy, sr = _make_noisy_tone()
    denoised = wiener_filter(noisy, sr)
    result = metrics.snr_improvement_db(clean, noisy, denoised, sr)
    assert result["improvement_db"] > 0


def test_denoised_output_length_matches_input():
    clean, noisy, sr = _make_noisy_tone()
    denoised = wiener_filter(noisy, sr)
    assert len(denoised) == len(noisy)
