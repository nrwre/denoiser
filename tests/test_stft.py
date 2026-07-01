import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from denoiser.stft import istft, stft


def test_perfect_reconstruction():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, size=16000)

    spectrum = stft(x, n_fft=1024, hop_length=256)
    y = istft(spectrum, hop_length=256, length=len(x))

    assert y.shape == x.shape
    # Overlap-add with a Hann window at 75% overlap should be near-exact
    # away from any edge effects.
    err = np.max(np.abs(x[512:-512] - y[512:-512]))
    assert err < 1e-6


def test_stft_shape():
    x = np.zeros(4000)
    n_fft = 512
    spectrum = stft(x, n_fft=n_fft, hop_length=128)
    assert spectrum.shape[0] == n_fft // 2 + 1


def test_reconstruction_various_hop_sizes():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, size=8000)
    for hop in [128, 256, 512]:
        spectrum = stft(x, n_fft=1024, hop_length=hop)
        y = istft(spectrum, hop_length=hop, length=len(x))
        err = np.max(np.abs(x[1024:-1024] - y[1024:-1024]))
        assert err < 1e-6, f"hop_length={hop} failed with err={err}"
