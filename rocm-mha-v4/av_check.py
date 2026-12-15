#!/usr/bin/env python3
"""Stream facts and pairwise comparison of MiniMax-H3 audio-video outputs.

Usage: av_check.py NAME=FILE.mp4 [NAME=FILE.mp4 ...]

For every file: the video and audio stream facts from ffprobe and the difference between the
audio and video durations. For every pair (the first file against each other file):

- video: PSNR of every decoded RGB frame (mean, minimum and frames 0, 40, 80 and 120);
- audio: the decoded waveforms at their native sample rate and channel count, which must match
  in rate, channels and length; then SNR, relative L2 error, cosine similarity, and the lag
  (within +-100 ms) at which the mono mixes correlate best.

Needs ffmpeg, ffprobe and numpy.
"""

import json
import subprocess
import sys

import numpy as np


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,codec_name,width,height,sample_rate,channels,duration,nb_frames,avg_frame_rate,start_time",
         "-of", "json", path],
        capture_output=True, check=True, text=True,
    ).stdout
    return {s["codec_type"]: s for s in json.loads(out)["streams"]}


def frames(path, width, height):
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", path, "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE,
    )
    size = width * height * 3
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        yield np.frombuffer(buf, dtype=np.uint8)
    proc.wait()


def audio(path, channels):
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-map", "0:a:0", "-f", "f32le", "-acodec", "pcm_f32le", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, channels).astype(np.float64)


def psnr(x, y):
    mse = np.mean((x.astype(np.float64) - y.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)


def best_lag(x, y, max_lag):
    a, b = x.mean(1), y.mean(1)
    n = min(len(a), len(b)) - 2 * max_lag
    scores = [
        (np.corrcoef(a[max_lag : max_lag + n], b[max_lag + lag : max_lag + lag + n])[0, 1], lag)
        for lag in range(-max_lag, max_lag + 1)
    ]
    corr, lag = max(scores)
    return lag, corr


def main():
    paths = dict(arg.split("=", 1) for arg in sys.argv[1:])
    facts = {}
    for name, path in paths.items():
        s = probe(path)
        v, a = s["video"], s["audio"]
        facts[name] = s
        num, den = (int(x) for x in v["avg_frame_rate"].split("/"))
        video_len = int(v["nb_frames"]) * den / num
        print(
            f"{name}: video {v['codec_name']} {v['width']}x{v['height']}, {v['nb_frames']} frames at {num / den:g} fps "
            f"= {video_len:.3f} s, start {float(v['start_time']):.3f} s; audio {a['codec_name']} {a['sample_rate']} Hz, "
            f"{a['channels']} channels, {float(a['duration']):.3f} s, start {float(a['start_time']):.3f} s; "
            f"audio minus video duration {1000 * (float(a['duration']) - video_len):+.1f} ms"
        )
    names = list(paths)
    ref = names[0]
    rv, ra = facts[ref]["video"], facts[ref]["audio"]
    ref_audio = audio(paths[ref], int(ra["channels"]))
    rate = int(ra["sample_rate"])
    for name in names[1:]:
        v, a = facts[name]["video"], facts[name]["audio"]
        assert (v["width"], v["height"], v["nb_frames"]) == (rv["width"], rv["height"], rv["nb_frames"]), name
        values = [
            psnr(x, y)
            for x, y in zip(frames(paths[ref], int(rv["width"]), int(rv["height"])),
                            frames(paths[name], int(v["width"]), int(v["height"])))
        ]
        finite = [p for p in values if np.isfinite(p)]
        worst = int(np.argmin(values))
        picked = ", ".join(f"{values[i]:.1f}" for i in (0, 40, 80, 120) if i < len(values))
        mean = f"{np.mean(finite):.1f} dB over the {len(finite)} frames that differ" if finite else "inf (all frames identical)"
        print(
            f"{ref} vs {name}, video: {len(values)} frames, PSNR mean {mean}, minimum {values[worst]:.1f} dB "
            f"(frame {worst}); frames 0/40/80/120: {picked} dB"
        )
        assert (a["sample_rate"], a["channels"]) == (ra["sample_rate"], ra["channels"]), name
        y = audio(paths[name], int(a["channels"]))
        assert y.shape == ref_audio.shape, (name, y.shape, ref_audio.shape)
        diff = ref_audio - y
        if not diff.any():
            print(f"{ref} vs {name}, audio: {y.shape[0]} samples x {y.shape[1]} channels, identical")
            continue
        snr = 10 * np.log10((ref_audio**2).sum() / (diff**2).sum())
        rel_l2 = np.linalg.norm(diff) / np.linalg.norm(ref_audio)
        cos = (ref_audio * y).sum() / (np.linalg.norm(ref_audio) * np.linalg.norm(y))
        lag, corr = best_lag(ref_audio, y, rate // 10)
        print(
            f"{ref} vs {name}, audio: {y.shape[0]} samples x {y.shape[1]} channels at {rate} Hz, SNR {snr:.2f} dB, "
            f"relative L2 {rel_l2:.3f}, cosine {cos:.4f}, best lag {lag} samples ({1000 * lag / rate:.1f} ms, "
            f"correlation {corr:.4f})"
        )


if __name__ == "__main__":
    main()
