"""Compare generated outputs: video PSNR with ffmpeg, audio SNR and correlation on decoded PCM.

usage: python compare_outputs.py <reference.mp4> <candidate.mp4>
"""

import subprocess
import sys

import numpy as np


def psnr(a: str, b: str) -> str:
    out = subprocess.run(
        ["ffmpeg", "-nostats", "-i", a, "-i", b, "-lavfi", "[0:v][1:v]psnr", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    ).stderr
    return out.split("average:")[1].split()[0]


def pcm(path: str) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", path, "-vn", "-ac", "1", "-ar", "32000", "-f", "f32le", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.float32)


def main() -> None:
    a, b = sys.argv[1:3]
    print(f"video PSNR (dB): {psnr(a, b)}")
    x, y = pcm(a), pcm(b)
    if len(x) and len(y):
        n = min(len(x), len(y))
        x, y = x[:n], y[:n]
        snr = 10 * np.log10((x**2).sum() / max(((x - y) ** 2).sum(), 1e-30))
        print(f"audio SNR (dB): {snr:.1f}, correlation: {np.corrcoef(x, y)[0, 1]:.4f}, samples: {n}")


if __name__ == "__main__":
    main()
