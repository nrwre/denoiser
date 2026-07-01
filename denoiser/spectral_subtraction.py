"""Spectral subtraction denoiser.

This is the classic Boll (1979) approach: estimate the noise
magnitude spectrum from frames that don't contain speech, then
subtract that estimate (scaled by an over-subtraction factor) from
every frame's magnitude, clipping to a spectral floor so we don't
dip into negative magnitudes or introduce too much musical-noise
artifacting.
"""
from __future__ import annotations

import numpy as np

from .stft import istft, stft


def estimate_noise_profile(
    magnitude: np.ndarray,
    n_noise_frames: int = 10,
) -> np.ndarray:
    """Average magnitude over the first `n_noise_frames` frames.

    Assumes the clip starts with a short stretch of noise-only audio,
    which is the usual convention for this kind of demo/benchmark.
    """
    n_noise_frames = min(n_noise_frames, magnitude.shape[1])
    return magnitude[:, :n_noise_frames].mean(axis=1, keepdims=True)


def spectral_subtract(
    x: np.ndarray,
    sr: int,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_noise_frames: int = 10,
    oversubtraction: float = 2.0,
    spectral_floor: float = 0.05,
    noise_profile: np.ndarray | None = None,
) -> np.ndarray:
    """Denoise `x` with magnitude spectral subtraction.

    Parameters
    ----------
    oversubtraction: how aggressively to subtract the noise estimate
        (alpha in the classic formulation). Higher values remove more
        noise but risk eating into the signal / musical noise.
    spectral_floor: fraction of the noisy magnitude kept as a floor
        so subtracted bins don't go to zero (beta).
    noise_profile: optional precomputed noise magnitude spectrum,
        e.g. estimated from a separate noise-only recording. If not
        given, it's estimated from the first `n_noise_frames` frames
        of `x` itself.
    """
    spectrum = stft(x, n_fft=n_fft, hop_length=hop_length)
    magnitude = np.abs(spectrum)
    phase = np.angle(spectrum)

    if noise_profile is None:
        noise_profile = estimate_noise_profile(magnitude, n_noise_frames)

    subtracted = magnitude - oversubtraction * noise_profile
    floor = spectral_floor * magnitude
    clean_magnitude = np.maximum(subtracted, floor)

    clean_spectrum = clean_magnitude * np.exp(1j * phase)
    return istft(clean_spectrum, hop_length=hop_length, length=len(x))
