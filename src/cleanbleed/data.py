"""Training-pair helpers: simulate bleed from clean multitracks, read paired folders."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .audio import load_audio, validate_audio


def simulate_bleed(clean, sample_rate=None, *, level_db=(-30.0, -6.0), max_delay_ms=0.0,
                   matrix=None, rirs=None, seed=None):
    """Mix clean close-mic sources into bleeding microphones.

    Returns ``(mixture, matrix)``: mixture[i] = clean[i] + sum_j matrix[i, j] * leak_j,
    with a zero diagonal in ``matrix`` (amplitude, receiver i <- source j).

    level_db : off-diagonal bleed levels drawn uniformly from this dB range
        (ignored if ``matrix`` is given).
    max_delay_ms : random integer-sample propagation delay per pair (needs sample_rate).
    rirs : optional (C, C, L) impulse responses; leak_j at mic i is clean[j]
        convolved with rirs[i, j] (diagonal entries are ignored) and then scaled.
    """
    s = validate_audio(clean).astype(np.float64)
    c, n = s.shape
    rng = np.random.default_rng(seed)
    if matrix is None:
        lo, hi = level_db
        matrix = 10 ** (rng.uniform(lo, hi, (c, c)) / 20)
    matrix = np.array(matrix, dtype=np.float64)
    if matrix.shape != (c, c):
        raise ValueError(f"matrix must be ({c}, {c})")
    np.fill_diagonal(matrix, 0.0)
    if max_delay_ms and sample_rate is None:
        raise ValueError("sample_rate is required for max_delay_ms")
    max_d = int(round(max_delay_ms * 1e-3 * sample_rate)) if max_delay_ms else 0
    x = s.copy()
    for i in range(c):
        for j in range(c):
            if i == j or matrix[i, j] == 0:
                continue
            leak = s[j]
            if rirs is not None:
                from scipy.signal import fftconvolve
                leak = fftconvolve(leak, np.asarray(rirs)[i, j])[:n]
            if max_d:
                d = int(rng.integers(0, max_d + 1))
                leak = np.concatenate([np.zeros(d), leak[:n - d]])
            x[i] += matrix[i, j] * leak
    return x.astype(np.float32), matrix.astype(np.float32)


def load_pairs(root, *, mixture="mixture.wav", target="target.wav"):
    """Read ``root/<item>/{mixture,target}.wav`` pairs (multichannel WAVs, same order).

    ``mixture``/``target`` may also be lists of ordered mono file names, e.g.
    ``mixture=["vocals_mic.wav", "bass_mic.wav"]``. Returns (mixtures, targets, sample_rate).
    """
    mixtures, targets, rate = [], [], None
    for item in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        def paths(spec):
            return [item / f for f in spec] if isinstance(spec, (list, tuple)) else item / spec
        x, sr = load_audio(paths(mixture))
        y, sr2 = load_audio(paths(target))
        if sr != sr2 or x.shape != y.shape or (rate is not None and sr != rate):
            raise ValueError(f"{item}: mixture/target rate or shape mismatch")
        rate = sr
        mixtures.append(x)
        targets.append(y)
    if not mixtures:
        raise FileNotFoundError(f"No item folders with {mixture} and {target} in {root}")
    return mixtures, targets, rate
