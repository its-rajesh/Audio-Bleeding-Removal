"""Ordered-reference metrics. No permutation or silent alignment by default."""
from dataclasses import dataclass
import warnings
import numpy as np
from scipy.signal import correlate, correlation_lags
from scipy.fft import rfft, irfft, next_fast_len
from scipy.sparse.linalg import LinearOperator, lsmr
from .audio import validate_audio

EPS = 1e-12


def _db(num, den):
    if num <= EPS and den <= EPS:
        return float("nan")
    return float(10 * np.log10(np.clip(num / max(den, EPS), 1e-12, 1e12)))


def si_sdr(target, estimate):
    """Zero-mean scale-invariant SDR in dB, undefined for silent target/estimate."""
    t, y = np.asarray(target, dtype=np.float64), np.asarray(estimate, dtype=np.float64)
    if t.ndim != 1 or t.shape != y.shape or not np.all(np.isfinite(t)) or not np.all(np.isfinite(y)):
        raise ValueError("Expected equal-length finite 1-D signals")
    t, y = t-t.mean(), y-y.mean()
    energy = np.dot(t, t)
    if energy <= EPS or np.dot(y, y) <= EPS:
        return float("nan")
    projection = np.dot(t, y) / energy * t
    return _db(np.dot(projection, projection), np.sum((y-projection)**2))


def sdr(target, estimate):
    """Scale-dependent, unfiltered waveform SDR in dB (not BSS Eval SDR)."""
    t, y = np.asarray(target, dtype=np.float64), np.asarray(estimate, dtype=np.float64)
    if t.ndim != 1 or t.shape != y.shape or not np.isfinite(t).all() or not np.isfinite(y).all():
        raise ValueError("Expected equal-length finite 1-D signals")
    if np.dot(t,t) <= EPS:
        return float("nan")
    return _db(np.dot(t,t), np.sum((t-y)**2))


def sir_sar(sources, estimate, target_index):
    """Instantaneous least-squares component SIR/SAR, as in GIRNet evaluation.
    sources: (sources, samples), ideally true receiver-specific contributions.
    """
    s = np.asarray(sources, dtype=np.float64)
    y = np.asarray(estimate, dtype=np.float64)
    if s.ndim != 2 or y.shape != (s.shape[1],) or not 0 <= target_index < s.shape[0]:
        raise ValueError("Invalid source/reference shape or target index")
    if not np.all(np.isfinite(s)) or not np.all(np.isfinite(y)):
        raise ValueError("Nonfinite reference or estimate")
    if np.sum(s[target_index]**2) <= EPS or np.sum(y**2) <= EPS:
        return float("nan"), float("nan")
    coeff, _, rank, _ = np.linalg.lstsq(s.T, y, rcond=None)
    if rank < s.shape[0]:
        # Exact silence/linear dependence makes individual allocations ambiguous.
        active = np.sum(s*s, axis=-1) > EPS
        if np.count_nonzero(active) != rank:
            return float("nan"), float("nan")
    comp = coeff[:, None]*s
    target = comp[target_index]
    other = comp.sum(axis=0)-target
    fit = comp.sum(axis=0)
    return _db(np.sum(target**2), np.sum(other**2)), _db(np.sum(fit**2), np.sum((y-fit)**2))


def sir(sources, estimate, target_index=0):
    """Ordered instantaneous projection SIR in dB."""
    return sir_sar(sources, estimate, target_index)[0]


def sar(sources, estimate, target_index=0):
    """Ordered instantaneous projection SAR in dB."""
    return sir_sar(sources, estimate, target_index)[1]


@dataclass
class BleedMatrix:
    energy: np.ndarray
    B: np.ndarray
    sir_db: np.ndarray
    explained_percent: np.ndarray
    delays: np.ndarray
    converged: np.ndarray


def _delay(s, y, max_delay, use_envelope):
    if max_delay == 0:
        return 0
    a, b = (np.abs(s), np.abs(y)) if use_envelope else (s, y)
    corr = correlate(b, a, method="fft")
    lags = correlation_lags(len(b), len(a))
    mask = np.abs(lags) <= max_delay
    return int(lags[mask][np.argmax(corr[mask])]) if np.any(a) and np.any(b) else 0


def _shift(s, delay):
    out = np.zeros_like(s)
    if delay > 0:
        out[delay:] = s[:-delay]
    elif delay < 0:
        out[:delay] = s[-delay:]
    else:
        out[:] = s
    return out


def _fit_fir(s, y, k, regularization, max_iter):
    """Matrix-free full linear-convolution ridge fit with zero-extended receiver."""
    c, n = s.shape
    full = n+k-1
    fft_n = next_fast_len(full)
    sf = rfft(s, n=fft_n, axis=-1)
    def matvec(v):
        h = v.reshape(c, k)
        return irfft(np.sum(sf*rfft(h, n=fft_n, axis=-1), axis=0), n=fft_n)[:full]
    def rmatvec(v):
        return irfft(np.conj(sf)*rfft(v, n=fft_n)[None, :], n=fft_n, axis=-1)[:, :k].ravel()
    op = LinearOperator((full, c*k), matvec=matvec, rmatvec=rmatvec, dtype=np.float64)
    target = np.pad(y, (0, k-1))
    result = lsmr(op, target, damp=np.sqrt(regularization), atol=1e-7, btol=1e-7, maxiter=max_iter)
    h = result[0].reshape(c, k)
    parts = irfft(sf*rfft(h, n=fft_n, axis=-1), n=fft_n, axis=-1)[:, :full]
    return parts, result[1] in (0, 1, 2, 4, 5)


def sir_b(reference, estimate, *, filter_length=512, regularization=1e-3,
          max_delay=0, use_envelope=True, max_iter=150):
    """MIMO reference-based effective bleed matrix (FIR energy ratio).

    Uses per-pair optional delay search, a joint ridge convolution fit per
    receiver, and E[m,s] = ||h[m,s]*reference[s]||². SIR(B) = 10 log10
    (E[m,m] / sum_{s!=m} E[m,s]). CPU implementation; not bitwise equivalent
    to the original TF GPU solver. max_delay is in samples, default zero.
    """
    ref = validate_audio(reference).astype(np.float64)
    est = validate_audio(estimate).astype(np.float64)
    if ref.shape != est.shape or not 1 <= filter_length <= ref.shape[-1] or regularization < 0 or max_delay < 0 or max_iter < 1:
        raise ValueError("Invalid dimensions or FIR fit parameters")
    c, n = ref.shape
    if c < 2:
        raise ValueError("SIR(B) requires at least two ordered clean source references")
    d = np.zeros((c, c), dtype=int)
    E = np.zeros((c, c))
    explained = np.full(c, np.nan)
    conv = np.zeros(c, dtype=bool)
    for m in range(c):
        d[m] = [_delay(s, est[m], min(max_delay, n-1), use_envelope) for s in ref]
        aligned = np.stack([_shift(s, lag) for s, lag in zip(ref, d[m])])
        parts, conv[m] = _fit_fir(aligned, est[m], filter_length, regularization, max_iter)
        E[m] = np.sum(parts**2, axis=1)
        centered = est[m]-est[m].mean()
        sst = np.sum(centered**2)
        if sst > EPS:
            explained[m] = 100*(1-np.sum((est[m]-parts.sum(axis=0)[:n])**2)/sst)
    if not np.all(conv):
        warnings.warn("SIR(B) FIR fit reached a convergence limit; inspect converged and explained_percent", RuntimeWarning)
    B = np.divide(E, E.sum(axis=1, keepdims=True), out=np.zeros_like(E), where=E.sum(axis=1, keepdims=True)>EPS)
    vals = np.array([_db(E[m,m], np.sum(np.delete(E[m], m))) for m in range(c)])
    vals[np.sum(ref**2, axis=-1)<=EPS] = np.nan
    return BleedMatrix(E, B, vals, explained, d, conv)


def evaluate(reference, estimate, *, mixture=None, contributions=None, bleed_options=None):
    """Per-track SI-SDR, SIR, SAR, and SIR(B); optionally before/after improvements.

    contributions, if available, is (receiver, source, sample) with actual
    receiver-specific waveforms. Otherwise ordered reference channels are
    proxy bases for SIR/SAR; do not interpret them as exact convolutive components.
    SIR(B) always needs a true synchronized reference set.
    """
    ref = validate_audio(reference)
    sources = None if contributions is None else np.asarray(contributions)
    if sources is not None and (sources.ndim != 3 or sources.shape[0]!=len(ref)
                                or sources.shape[1]<max(2,len(ref)) or sources.shape[2]!=ref.shape[1]):
        raise ValueError("contributions must be (receiver, source, sample), target on diagonal")
    def one(audio):
        y = validate_audio(audio)
        if ref.shape != y.shape:
            raise ValueError("Reference and estimate must have equal ordered shape")
        out = {"si_sdr": np.array([si_sdr(t,e) for t,e in zip(ref,y)]),
               "sdr": np.array([sdr(t,e) for t,e in zip(ref,y)])}
        if len(ref)>1 or sources is not None:
            sir, sar = zip(*(sir_sar(ref if sources is None else sources[i], y[i], i)
                             for i in range(len(ref))))
            out.update(sir=np.array(sir), sar=np.array(sar))
        if len(ref)>1:
            b = sir_b(ref,y,**(bleed_options or {}))
            out.update(sir_b=b.sir_db, bleed_matrix=b.B, explained_percent=b.explained_percent,
                       fir_converged=b.converged, delays_samples=b.delays)
        return out
    after = one(estimate)
    result = {"after": after, "sir_sar_reference": "receiver_contributions" if sources is not None else ("ordered_tracks_proxy" if len(ref)>1 else "unavailable")}
    if mixture is not None:
        before = one(mixture)
        result["before"] = before
        result["improvement"] = {key: after[key]-before[key] for key in ("si_sdr", "sdr", "sir", "sar", "sir_b") if key in after}
    return result
