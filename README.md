# denoiser

I built this to properly understand classical spectral-domain audio denoising instead of just calling `noisereduce` and moving on. It's a from-scratch (numpy/scipy only) implementation of two denoising methods — spectral subtraction and a decision-directed Wiener filter — built on top of an STFT/ISTFT pair I also wrote myself so I'd understand every step: framing, windowing, overlap-add, and the COLA normalization that makes reconstruction lossless.

Since I didn't have a labeled noisy-speech dataset lying around, I also wrote a small synthesizer that generates a speech-like clean signal (wandering pitch, formant resonances, syllable envelope) and mixes in white noise at a controllable SNR. That gives me a ground-truth clean reference, so the "before/after" numbers below are actually measured, not eyeballed off a spectrogram.

## Methods

**STFT/ISTFT** (`denoiser/stft.py`) — Hann-windowed short-time Fourier transform with configurable `n_fft`/`hop_length`, reflect-padding at the edges, and an overlap-add inverse that normalizes by the running sum of squared window values (COLA). I verify perfect reconstruction in `tests/test_stft.py`.

**Spectral subtraction** (`denoiser/spectral_subtraction.py`) — the classic Boll (1979) approach. Estimate a noise magnitude profile from a noise-only lead-in, subtract it (scaled by an over-subtraction factor) from every frame's magnitude, and floor the result so bins don't go negative or get fully zeroed out (which is what causes the "musical noise" artifacts this method is known for).

**Wiener filter** (`denoiser/wiener.py`) — a simplified Ephraim-Malah-style decision-directed estimator. Instead of hard-subtracting, it estimates an a priori SNR per bin (blended between the previous frame's clean-power estimate and the current a posteriori SNR) and converts that into a smooth gain in `[0, 1]`. In my tests this consistently beats plain spectral subtraction and sounds less gritty, since the gain moves continuously instead of hitting a hard floor.

**Metrics** (`denoiser/metrics.py`) — segmental SNR (averaged per-frame SNR, clipped to avoid silent frames dominating the average), overall SNR, and RMSE, all computed against the clean reference.

## Results

Benchmarked both methods on the synthetic speech-like signal at a few input SNR levels (`scripts/benchmark.py`):

| Input SNR | Method | Seg-SNR before | Seg-SNR after | Improvement |
|---|---|---|---|---|
| 0 dB  | spectral subtraction | -2.04 dB | 7.33 dB  | +9.37 dB  |
| 0 dB  | Wiener               | -2.04 dB | 9.45 dB  | **+11.50 dB** |
| 5 dB  | spectral subtraction | 1.55 dB  | 10.93 dB | +9.38 dB  |
| 5 dB  | Wiener               | 1.55 dB  | 13.21 dB | **+11.66 dB** |
| 10 dB | spectral subtraction | 5.55 dB  | 15.39 dB | +9.84 dB  |
| 10 dB | Wiener               | 5.55 dB  | 17.76 dB | **+12.21 dB** |
| 15 dB | spectral subtraction | 9.74 dB  | 19.55 dB | +9.82 dB  |
| 15 dB | Wiener               | 9.74 dB  | 22.02 dB | **+12.29 dB** |

Wiener consistently comes out ~2-3 dB ahead of spectral subtraction across the board, which matches what I'd expect from the literature — soft gain estimation generalizes better than hard subtraction, especially at low input SNR.

Spectrogram and averaged-spectrum comparison at 5 dB input SNR, Wiener method:

![Spectrogram comparison](assets/spectrogram_comparison.png)
![Averaged magnitude spectrum](assets/avg_spectrum_comparison.png)

Raw numbers are in `outputs/benchmark.csv` after running the benchmark script.

## Project layout

```
denoiser/
  stft.py                  STFT/ISTFT
  spectral_subtraction.py  noise profile estimation + magnitude subtraction
  wiener.py                decision-directed Wiener gain
  metrics.py               SNR / segmental SNR / RMSE
  visualize.py             spectrogram + spectrum plots
scripts/
  generate_demo_audio.py   synthesizes clean/noisy demo pair
  denoise.py               CLI: run a method on a wav, save output + plots + metrics
  benchmark.py             sweeps input SNR, compares both methods
tests/
  test_stft.py             perfect-reconstruction checks
  test_denoise.py          checks both methods actually improve SNR
```

## Running it

```bash
pip install -r requirements.txt

# generate the synthetic clean/noisy demo pair
python scripts/generate_demo_audio.py

# denoise it and get metrics + plots
python scripts/denoise.py --input data/raw/noisy.wav --clean data/raw/clean.wav --method wiener

# reproduce the SNR-sweep table above
python scripts/benchmark.py

# run the tests
pytest tests/ -v
```

To run on your own audio, just point `--input` (and optionally `--clean`, if you have a reference) at any wav file — the noise profile is estimated from the first ~10 frames, so it works best if there's a short noise-only lead-in.

## What I'd add next

- A learned mask (small CNN/RNN on the spectrogram) as a third method, to compare classical DSP against a data-driven baseline
- Real recorded noisy-speech data instead of the synthetic signal, once I have something to record with
- Per-bin noise tracking (e.g. MCRA) instead of a static noise profile from the lead-in, so it can handle non-stationary noise
