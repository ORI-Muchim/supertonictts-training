"""Measure artifacts locked to the decoder frame grid (GitHub issue #2).

Takes |second difference| of the waveform, normalizes it per frame, folds it at
`--period` samples and reports the std across positions in the frame. Audio with
no frame-locked artifact scores about the same at the hop size (512) as at an
unrelated control period.

Files must start on the frame grid (untrimmed decoder output does).

  python analysis/frame_periodicity.py "docs/samples/*.wav"
"""
from __future__ import annotations
import argparse
import glob

import numpy as np
import soundfile as sf


def periodicity(wav: np.ndarray, period: int) -> float:
    d = np.abs(np.diff(wav, n=2))
    n = len(d) // period
    if n == 0:
        return float("nan")
    d = d[: n * period].reshape(n, period)
    d = d / (d.mean(axis=1, keepdims=True) + 1e-5)
    return float(d.mean(axis=0).std())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("wavs", nargs="+", help="wav paths or glob patterns")
    ap.add_argument("--period", type=int, default=512, help="decoder hop length")
    ap.add_argument("--control", type=int, default=500, help="unrelated period for comparison")
    args = ap.parse_args()

    paths = sorted({p for pat in args.wavs for p in (glob.glob(pat) or [pat])})
    print(f"{'file':<44} {'hop=' + str(args.period):>10} {'ctrl=' + str(args.control):>10}")
    for p in paths:
        wav, _ = sf.read(p, dtype="float64")
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        print(f"{p[-44:]:<44} {periodicity(wav, args.period):>10.3f} {periodicity(wav, args.control):>10.3f}")


if __name__ == "__main__":
    main()
