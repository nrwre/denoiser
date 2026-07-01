"""Plots I use to sanity-check and showcase the denoiser's output."""
from __future__ import annotations

import numpy as np

from .stft import stft


def plot_spectrogram_comparison(
    noisy: np.ndarray,
    denoised: np.ndarray,
    sr: int,
    out_path: str,
    clean: np.ndarray | None = None,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> None:
    """Save a before/after (optionally three-way with clean) spectrogram figure."""
    import matplotlib.pyplot as plt

    signals = [("Noisy", noisy), ("Denoised", denoised)]
    if clean is not None:
        signals.insert(0, ("Clean", clean))

    fig, axes = plt.subplots(1, len(signals), figsize=(6 * len(signals), 4), sharey=True)
    if len(signals) == 1:
        axes = [axes]

    freqs = np.fft.rfftfreq(n_fft, d=1 / sr)

    for ax, (title, sig) in zip(axes, signals):
        spec = stft(sig, n_fft=n_fft, hop_length=hop_length)
        mag_db = 20 * np.log10(np.abs(spec) + 1e-8)
        n_frames = mag_db.shape[1]
        times = np.arange(n_frames) * hop_length / sr
        im = ax.pcolormesh(times, freqs, mag_db, shading="auto", cmap="magma", vmin=-80, vmax=20)
        ax.set_title(title)
        ax.set_xlabel("Time (s)")
    axes[0].set_ylabel("Frequency (Hz)")
    fig.colorbar(im, ax=axes, label="Magnitude (dB)")
    fig.suptitle("Spectrogram comparison")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_average_spectrum(
    noisy: np.ndarray,
    denoised: np.ndarray,
    sr: int,
    out_path: str,
    clean: np.ndarray | None = None,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> None:
    """Save a plot of the time-averaged magnitude spectrum, noisy vs denoised."""
    import matplotlib.pyplot as plt

    freqs = np.fft.rfftfreq(n_fft, d=1 / sr)
    fig, ax = plt.subplots(figsize=(8, 5))

    if clean is not None:
        clean_avg = np.abs(stft(clean, n_fft=n_fft, hop_length=hop_length)).mean(axis=1)
        ax.plot(freqs, 20 * np.log10(clean_avg + 1e-8), label="Clean", alpha=0.8)

    noisy_avg = np.abs(stft(noisy, n_fft=n_fft, hop_length=hop_length)).mean(axis=1)
    denoised_avg = np.abs(stft(denoised, n_fft=n_fft, hop_length=hop_length)).mean(axis=1)

    ax.plot(freqs, 20 * np.log10(noisy_avg + 1e-8), label="Noisy", alpha=0.8)
    ax.plot(freqs, 20 * np.log10(denoised_avg + 1e-8), label="Denoised", alpha=0.8)

    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Average magnitude (dB)")
    ax.set_title("Averaged magnitude spectrum")
    ax.legend()
    ax.set_xlim(0, sr / 2)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
