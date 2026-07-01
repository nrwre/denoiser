"""Synthesize a demo clean/noisy pair since I don't have a recorded dataset checked in.

The "clean" signal is a synthetic speech-like waveform: a pulse train
following a wandering pitch contour, shaped by a couple of resonant
formant filters and a syllable-like amplitude envelope. It's not real
speech, but it has the same broad structure (harmonic content,
formant peaks, pauses) that makes spectral subtraction / Wiener
filtering meaningful to demonstrate, and it gives me a ground-truth
clean reference so I can actually measure SNR improvement instead of
just eyeballing spectrograms.

Run:
    python scripts/generate_demo_audio.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import soundfile as sf
from scipy.signal import lfilter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

SR = 16000
DURATION_S = 4.0
LEADING_SILENCE_S = 0.5  # noise-only lead-in, used to estimate the noise profile
TARGET_SNR_DB = 5.0


def formant_filter(x: np.ndarray, sr: int, formants_hz, bandwidths_hz) -> np.ndarray:
    """Cascade of simple resonant (2-pole) bandpass filters to fake formants."""
    y = x.copy()
    for f, bw in zip(formants_hz, bandwidths_hz):
        r = np.exp(-np.pi * bw / sr)
        theta = 2 * np.pi * f / sr
        a1 = -2 * r * np.cos(theta)
        a2 = r ** 2
        b0 = 1 - r
        y = lfilter([b0], [1, a1, a2], y)
    return y


def synthesize_speech_like(sr: int, duration_s: float, rng: np.random.Generator) -> np.ndarray:
    n_samples = int(sr * duration_s)
    t = np.arange(n_samples) / sr

    # Wandering pitch contour around 130 Hz (roughly a low male voice).
    f0 = 130 + 15 * np.sin(2 * np.pi * 0.7 * t) + 5 * np.sin(2 * np.pi * 2.3 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr

    # A few harmonics of a glottal-pulse-like waveform (not a pure sine).
    pulse = (
        np.sin(phase)
        + 0.5 * np.sin(2 * phase)
        + 0.25 * np.sin(3 * phase)
        + 0.15 * np.sin(4 * phase)
    )

    # Two formant resonances, roughly in vowel territory.
    voiced = formant_filter(pulse, sr, formants_hz=[700, 1600], bandwidths_hz=[80, 120])
    voiced = voiced / (np.max(np.abs(voiced)) + 1e-8)

    # Syllable-like amplitude envelope: a handful of overlapping raised-cosine
    # bumps with gaps, so the signal isn't just one continuous tone.
    envelope = np.zeros(n_samples)
    n_syllables = max(1, int(duration_s * 2.5))
    syllable_len = n_samples // n_syllables
    for i in range(n_syllables):
        start = i * syllable_len
        length = int(syllable_len * rng.uniform(0.5, 0.9))
        if start + length > n_samples:
            length = n_samples - start
        window = 0.5 - 0.5 * np.cos(np.linspace(0, 2 * np.pi, length))
        envelope[start:start + length] += window

    envelope = np.clip(envelope, 0, 1)
    signal = voiced * envelope
    signal = signal / (np.max(np.abs(signal)) + 1e-8) * 0.9
    return signal


def add_noise_at_snr(clean: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    signal_power = np.mean(clean ** 2)
    noise = rng.normal(0, 1, size=clean.shape)
    noise_power = np.mean(noise ** 2)
    target_noise_power = signal_power / (10 ** (snr_db / 10))
    noise *= np.sqrt(target_noise_power / (noise_power + 1e-12))
    return clean + noise, noise


def main():
    rng = np.random.default_rng(42)

    leading_silence = np.zeros(int(SR * LEADING_SILENCE_S))
    speech = synthesize_speech_like(SR, DURATION_S, rng)
    clean = np.concatenate([leading_silence, speech])

    noisy, noise = add_noise_at_snr(clean, TARGET_SNR_DB, rng)
    # The leading silence should stay noise-only in the noisy signal too,
    # since that's what the denoiser uses to build its noise profile.
    noisy[: len(leading_silence)] = noise[: len(leading_silence)]

    out_dir = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
    os.makedirs(out_dir, exist_ok=True)

    sf.write(os.path.join(out_dir, "clean.wav"), clean.astype(np.float32), SR)
    sf.write(os.path.join(out_dir, "noisy.wav"), noisy.astype(np.float32), SR)

    print(f"Wrote {DURATION_S + LEADING_SILENCE_S:.1f}s clean/noisy pair at {SR} Hz, "
          f"target input SNR {TARGET_SNR_DB} dB, to {out_dir}")


if __name__ == "__main__":
    main()
