"""Training-free baseline and optional spectral residual postprocessing."""
import numpy as np
from scipy.signal import stft, istft

EPS = 1e-10


def _stft(x, n_fft, hop):
    if n_fft < 4 or not 0 < hop <= n_fft // 2:
        raise ValueError("Require n_fft >= 4 and 0 < hop <= n_fft/2")
    n = x.shape[-1]
    padded = np.pad(x, ((0, 0), (0, max(0, n_fft - n)))) if n < n_fft else x
    return stft(padded, window="hann", nperseg=n_fft, noverlap=n_fft-hop,
                nfft=n_fft, boundary="zeros", padded=True, axis=-1)[2]


def _istft(z, n, n_fft, hop):
    _, x = istft(z, window="hann", nperseg=n_fft, noverlap=n_fft-hop,
                 nfft=n_fft, input_onesided=True, boundary=True)
    return x[..., :n].astype(np.float32)


def kamir(audio, *, n_fft=8192, hop=None, iterations=5, min_leakage=0.05):
    """KAMIR-style port of the repository's backfitting baseline.

    Frequency-dependent nonnegative mixing with Wiener masks, beta=0 update.
    Corrected to use gain-compensated power consistently and dynamic track count.
    Not a bitwise reproduction of the archived script or reported paper results.
    """
    if not 0 < min_leakage < 1 or iterations < 1:
        raise ValueError("Invalid leakage floor or iteration count")
    hop = max(1, n_fft // 10) if hop is None else hop
    z = _stft(audio, n_fft, hop).astype(np.complex64)  # C,F,T
    c, f, _ = z.shape
    # Avoid treating silent frequency bins as enormous inverse gains.
    gain = np.maximum(np.sqrt(np.quantile(np.abs(z)**2, .05, axis=-1)), 1e-5)
    z = z / gain[..., None]
    v = np.abs(z)**2
    p = np.maximum(v.copy(), EPS)  # source power estimates, C,F,T
    L = np.broadcast_to(np.maximum(np.eye(c), .8)[..., None], (c, c, f)).copy()
    for _ in range(iterations):
        for j in range(c):
            total = np.maximum(np.einsum("ijf,jft->ift", L, p), EPS)
            mask = L[j, j, :, None] * p[j] / total[j]
            p[j] = np.maximum(np.abs(mask * z[j])**2 / L[j, j, :, None], EPS)
        total = np.maximum(np.einsum("ijf,jft->ift", L, p), EPS)
        num = np.einsum("ift,jft->ijf", v / total**2, p)
        den = np.einsum("ift,jft->ijf", 1 / total, p)
        L *= np.maximum(num, EPS) / np.maximum(den, EPS)
        L = np.maximum(L / np.maximum(L.sum(axis=1, keepdims=True), EPS), min_leakage)
    total = np.maximum(np.einsum("ijf,jft->ift", L, p), EPS)
    own = L[np.arange(c), np.arange(c), :, None] * p
    return _istft(np.clip(own / total, 0, 1) * z * gain[..., None], audio.shape[-1], n_fft, hop)


def residual_mask(mixture, estimate, *, strength=0.5, floor=0.15, n_fft=2048, hop=None):
    """Experimental attenuation of estimated bins dominated by model residual.
    Strength 0 is identity; does not guarantee target preservation.
    """
    if not 0 <= strength <= 1 or not 0 <= floor <= 1:
        raise ValueError("strength and floor must lie in [0, 1]")
    if strength == 0:
        return estimate.copy()
    hop = n_fft // 4 if hop is None else hop
    e = _stft(estimate, n_fft, hop)
    r = _stft(mixture - estimate, n_fft, hop)
    pe, pr = np.abs(e)**2, np.abs(r)**2
    mask = np.maximum(floor, pe / np.maximum(pe + pr, EPS))
    return _istft(e * ((1 - strength) + strength * mask), estimate.shape[-1], n_fft, hop)
