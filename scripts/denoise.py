"""CLI I use to run either denoising method on a wav file and inspect the result.

Examples:
    python scripts/denoise.py --input data/raw/noisy.wav --method wiener
    python scripts/denoise.py --input data/raw/noisy.wav --method spectral_subtraction \
        --clean data/raw/clean.wav
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from denoiser import metrics, spectral_subtract, visualize, wiener_filter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Path to the noisy wav file")
    parser.add_argument(
        "--method", choices=["spectral_subtraction", "wiener"], default="wiener"
    )
    parser.add_argument("--clean", help="Optional clean reference wav, for metrics/plots")
    parser.add_argument("--output", default=None, help="Where to write the denoised wav")
    parser.add_argument("--plots-dir", default="outputs/plots")
    parser.add_argument("--n-fft", type=int, default=1024)
    parser.add_argument("--hop-length", type=int, default=256)
    parser.add_argument("--n-noise-frames", type=int, default=10)
    args = parser.parse_args()

    noisy, sr = sf.read(args.input)
    if noisy.ndim > 1:
        noisy = noisy.mean(axis=1)

    if args.method == "spectral_subtraction":
        denoised = spectral_subtract(
            noisy, sr, n_fft=args.n_fft, hop_length=args.hop_length,
            n_noise_frames=args.n_noise_frames,
        )
    else:
        denoised = wiener_filter(
            noisy, sr, n_fft=args.n_fft, hop_length=args.hop_length,
            n_noise_frames=args.n_noise_frames,
        )

    output_path = args.output or os.path.join(
        "outputs", "audio", f"denoised_{args.method}.wav"
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    sf.write(output_path, denoised.astype(np.float32), sr)
    print(f"Wrote denoised audio to {output_path}")

    clean = None
    if args.clean:
        clean, clean_sr = sf.read(args.clean)
        if clean.ndim > 1:
            clean = clean.mean(axis=1)
        assert clean_sr == sr, "clean and noisy sample rates must match"
        result = metrics.snr_improvement_db(clean, noisy, denoised, sr)
        print("Metrics vs clean reference:")
        for k, v in result.items():
            print(f"  {k}: {v:.2f}")

    os.makedirs(args.plots_dir, exist_ok=True)
    spec_path = os.path.join(args.plots_dir, f"spectrogram_{args.method}.png")
    spectrum_path = os.path.join(args.plots_dir, f"avg_spectrum_{args.method}.png")
    visualize.plot_spectrogram_comparison(noisy, denoised, sr, spec_path, clean=clean)
    visualize.plot_average_spectrum(noisy, denoised, sr, spectrum_path, clean=clean)
    print(f"Wrote plots to {spec_path} and {spectrum_path}")


if __name__ == "__main__":
    main()
