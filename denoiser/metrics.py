"""Quantitative metrics for comparing denoised audio to a clean reference."""
from __future__ import annotations

import numpy as np


def _match_length(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = min(len(a), len(b))
    return a[:n], b[:n]


def rmse(clean: np.ndarray, estimate: np.ndarray) -> float:
    clean, estimate = _match_length(clean, estimate)
    return float(np.sqrt(np.mean((clean - estimate) ** 2)))


def snr_db(clean: np.ndarray, estimate: np.ndarray) -> float:
    """Overall SNR in dB, treating (estimate - clean) as the residual noise."""
    clean, estimate = _match_length(clean, estimate)
    noise = estimate - clean
    signal_power = np.sum(clean ** 2)
    noise_power = np.sum(noise ** 2)
    if noise_power < 1e-12:
        return float("inf")
    return float(10 * np.log10(signal_power / noise_power))


def segmental_snr_db(
    clean: np.ndarray,
    estimate: np.ndarray,
    sr: int,
    frame_ms: float = 30.0,
    floor_db: float = -10.0,
    ceil_db: float = 35.0,
) -> float:
    """Average SNR over short frames, clipped to avoid silent-frame blowups.

    Segmental SNR is a better proxy for perceived quality than overall
    SNR because it doesn't let a handful of loud frames dominate the
    average.
    """
    clean, estimate = _match_length(clean, estimate)
    frame_len = max(1, int(sr * frame_ms / 1000))
    n_frames = len(clean) // frame_len
    if n_frames == 0:
        return snr_db(clean, estimate)

    frame_snrs = []
    for i in range(n_frames):
        start = i * frame_len
        end = start + frame_len
        c = clean[start:end]
        e = estimate[start:end]
        signal_power = np.sum(c ** 2)
        noise_power = np.sum((e - c) ** 2)
        if signal_power < 1e-12:
            continue
        if noise_power < 1e-12:
            frame_snr = ceil_db
        else:
            frame_snr = 10 * np.log10(signal_power / noise_power)
        frame_snrs.append(np.clip(frame_snr, floor_db, ceil_db))

    if not frame_snrs:
        return 0.0
    return float(np.mean(frame_snrs))


def snr_improvement_db(
    clean: np.ndarray,
    noisy: np.ndarray,
    denoised: np.ndarray,
    sr: int,
) -> dict:
    """Convenience wrapper reporting before/after SNR and the delta."""
    snr_before = segmental_snr_db(clean, noisy, sr)
    snr_after = segmental_snr_db(clean, denoised, sr)
    return {
        "segmental_snr_before_db": snr_before,
        "segmental_snr_after_db": snr_after,
        "improvement_db": snr_after - snr_before,
        "rmse_before": rmse(clean, noisy),
        "rmse_after": rmse(clean, denoised),
    }
