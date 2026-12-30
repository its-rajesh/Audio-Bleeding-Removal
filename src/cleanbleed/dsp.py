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


def kamir(audio, *, n_fft=8192, hop=None, iterations=5, min_leakage=0.05, return_leakage=False):
    """KAMIR-style port of the repository's backfitting baseline.

    Frequency-dependent nonnegative mixing with Wiener masks, beta=0 update.
    Corrected to use gain-compensated power consistently and dynamic track count.
    Not a bitwise reproduction of the archived script or reported paper results.

    With ``return_leakage=True`` also returns the fitted interference model:
    ``energy[i, j]`` = modelled energy of source j's image at microphone i,
    ``leakage[i, j, f]`` = amplitude of source j at mic i relative to its own mic j
    (frequency bin f; diagonal 1). Derived from the fitted model only, no references.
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
    y = _istft(np.clip(own / total, 0, 1) * z * gain[..., None], audio.shape[-1], n_fft, hop)
    if not return_leakage:
        return y
    # Undo the per-mic gain compensation: image power of source j at mic i is
    # gain[i]^2 L[i, j] p[j]; at its own mic, gain[j]^2 L[j, j] p[j].
    g2 = (gain.astype(np.float64)) ** 2                      # C,F
    img = g2[:, None, :] * L                                # i,j,F
    energy = np.einsum("ijf,jf->ij", img, p.sum(axis=-1))
    own_img = img[np.arange(c), np.arange(c)]               # j,F
    leakage = np.sqrt(img / np.maximum(own_img[None], EPS))
    return y, {"energy": energy, "leakage": leakage}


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


def spectral_subtraction(audio, sr, *, noise_interval, n_fft=2048, hop=None,
                         strength=1.0, floor=0.05):
    """Power spectral subtraction from an interference-only interval in seconds."""
    if len(audio) != 1 or not 0 <= floor <= 1 or strength < 0:
        raise ValueError("Expected one track, nonnegative strength and floor in [0,1]")
    start, end = noise_interval
    a, b = round(start*sr), round(end*sr)
    if not 0 <= a < b <= audio.shape[-1] or b-a < n_fft:
        raise ValueError("noise_interval must be inside input and at least n_fft samples")
    hop = n_fft//4 if hop is None else hop
    z = _stft(audio, n_fft, hop)
    noise = _stft(audio[:, a:b], n_fft, hop)
    power = np.abs(z)**2
    profile = np.mean(np.abs(noise)**2, axis=-1, keepdims=True)
    gain = np.sqrt(np.maximum(floor**2, 1-strength*profile/np.maximum(power, EPS)))
    return _istft(gain*z, audio.shape[-1], n_fft, hop)


def ratio_mask(audio, *, n_fft=2048, hop=None, leakage=0.1, floor=0.05):
    """Heuristic Wiener-like gain; other mic power is a proxy for interference."""
    if len(audio) < 2 or leakage < 0 or not 0 <= floor <= 1:
        raise ValueError("Expected multiple tracks, nonnegative leakage and floor in [0,1]")
    hop = n_fft//4 if hop is None else hop
    z = _stft(audio, n_fft, hop)
    p = np.abs(z)**2
    other = np.maximum(p.sum(axis=0, keepdims=True)-p, 0)
    gain = np.maximum(floor, p/np.maximum(p+leakage*other, EPS))
    return _istft(z*gain, audio.shape[-1], n_fft, hop)


def linear_unmix(audio, *, mixing_matrix, regularization=0.0):
    """Solve x=M s with a supplied instantaneous amplitude mixing matrix."""
    M = np.asarray(mixing_matrix, dtype=np.float64)
    c = len(audio)
    if c < 2 or M.shape != (c,c) or not np.isfinite(M).all() or regularization < 0:
        raise ValueError("Expected finite square mixing_matrix matching multiple tracks")
    if regularization == 0:
        if np.linalg.matrix_rank(M) < c:
            raise ValueError("Mixing matrix is singular")
        return np.linalg.solve(M, audio).astype(np.float32)
    return np.linalg.solve(M.T@M+regularization*np.eye(c), M.T@audio).astype(np.float32)
