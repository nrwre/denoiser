"""Short-Time Fourier Transform utilities.

I wrote this from scratch instead of pulling in librosa so the whole
pipeline only depends on numpy/scipy and I fully understand every
step of the transform (framing, windowing, overlap-add, COLA
normalization on the way back).
"""
from __future__ import annotations

import numpy as np


def hann_window(n_fft: int) -> np.ndarray:
    """Periodic Hann window (matches scipy's sym=False convention)."""
    n = np.arange(n_fft)
    return 0.5 - 0.5 * np.cos(2 * np.pi * n / n_fft)


def stft(
    x: np.ndarray,
    n_fft: int = 1024,
    hop_length: int = 256,
    window: np.ndarray | None = None,
    center: bool = True,
) -> np.ndarray:
    """Compute the STFT of a real 1-D signal.

    Returns a complex array of shape (n_fft // 2 + 1, n_frames).
    """
    if window is None:
        window = hann_window(n_fft)

    if center:
        pad = n_fft // 2
        x = np.pad(x, (pad, pad), mode="reflect")

    n_frames = 1 + (len(x) - n_fft) // hop_length
    if n_frames < 1:
        raise ValueError("Signal is shorter than one FFT frame.")

    frames = np.empty((n_frames, n_fft), dtype=np.float64)
    for i in range(n_frames):
        start = i * hop_length
        frames[i] = x[start:start + n_fft] * window

    spectrum = np.fft.rfft(frames, n=n_fft, axis=1)
    return spectrum.T  # (freq_bins, n_frames)


def istft(
    spectrum: np.ndarray,
    hop_length: int = 256,
    window: np.ndarray | None = None,
    center: bool = True,
    length: int | None = None,
) -> np.ndarray:
    """Invert an STFT produced by `stft` via overlap-add.

    Uses the standard COLA (constant overlap-add) normalization: each
    synthesis frame is windowed again and divided by the running sum
    of squared window values so the Hann overlap doesn't color the
    reconstructed signal.
    """
    n_fft = 2 * (spectrum.shape[0] - 1)
    n_frames = spectrum.shape[1]
    if window is None:
        window = hann_window(n_fft)

    frames = np.fft.irfft(spectrum.T, n=n_fft, axis=1)

    out_len = n_fft + hop_length * (n_frames - 1)
    y = np.zeros(out_len, dtype=np.float64)
    win_sum = np.zeros(out_len, dtype=np.float64)

    for i in range(n_frames):
        start = i * hop_length
        y[start:start + n_fft] += frames[i] * window
        win_sum[start:start + n_fft] += window ** 2

    nonzero = win_sum > 1e-8
    y[nonzero] /= win_sum[nonzero]

    if center:
        pad = n_fft // 2
        y = y[pad:-pad] if pad > 0 else y

    if length is not None:
        if len(y) < length:
            y = np.pad(y, (0, length - len(y)))
        else:
            y = y[:length]

    return y
