"""Decision-directed Wiener filter denoiser.

This is a simplified version of the Ephraim-Malah approach: instead
of subtracting noise directly, I estimate an a priori SNR per
bin/frame (blended between the previous frame's estimate and the
current a posteriori SNR) and turn that into a soft Wiener gain
in [0, 1]. It tends to sound less "musical"/gritty than plain
spectral subtraction because the gain moves smoothly instead of
hard-flooring bins.
"""
from __future__ import annotations

import numpy as np

from .spectral_subtraction import estimate_noise_profile
from .stft import istft, stft


def wiener_filter(
    x: np.ndarray,
    sr: int,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_noise_frames: int = 10,
    dd_alpha: float = 0.98,
    noise_profile: np.ndarray | None = None,
) -> np.ndarray:
    """Denoise `x` with a decision-directed a priori SNR Wiener gain.

    Parameters
    ----------
    dd_alpha: smoothing factor for the decision-directed a priori SNR
        estimate (Ephraim-Malah's classic value is ~0.98).
    noise_profile: optional precomputed noise *power* spectrum. If
        not given, it's estimated from the first `n_noise_frames`
        frames of `x`.
    """
    spectrum = stft(x, n_fft=n_fft, hop_length=hop_length)
    magnitude = np.abs(spectrum)
    phase = np.angle(spectrum)
    power = magnitude ** 2

    if noise_profile is None:
        noise_magnitude = estimate_noise_profile(magnitude, n_noise_frames)
        noise_power = noise_magnitude ** 2
    else:
        noise_power = noise_profile

    n_bins, n_frames = power.shape
    gain = np.zeros((n_bins, n_frames))
    prior_snr = np.zeros(n_bins)
    prev_clean_power = np.zeros(n_bins)

    for t in range(n_frames):
        posterior_snr = power[:, t] / np.maximum(noise_power[:, 0], 1e-12)
        posterior_snr = np.maximum(posterior_snr, 1e-12)

        prior_snr = (
            dd_alpha * (prev_clean_power / np.maximum(noise_power[:, 0], 1e-12))
            + (1 - dd_alpha) * np.maximum(posterior_snr - 1, 0)
        )

        g = prior_snr / (prior_snr + 1)
        gain[:, t] = g

        prev_clean_power = (g * magnitude[:, t]) ** 2

    clean_magnitude = gain * magnitude
    clean_spectrum = clean_magnitude * np.exp(1j * phase)
    return istft(clean_spectrum, hop_length=hop_length, length=len(x))
