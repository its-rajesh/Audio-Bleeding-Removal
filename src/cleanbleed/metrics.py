"""Ordered-reference metrics. No permutation or silent alignment by default."""
from dataclasses import dataclass
import warnings
import numpy as np
from scipy.signal import correlate, correlation_lags, fftconvolve
from scipy.linalg import toeplitz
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


# --------------------------------------------------------------------------- BSS Eval
def _bss_project(refs, est, flen):
    """Least-squares projection of est onto all refs filtered by flen-tap FIR filters."""
    nsrc, n = refs.shape
    refs = np.hstack((refs, np.zeros((nsrc, flen - 1))))
    est = np.hstack((est, np.zeros(flen - 1)))
    n_fft = int(2 ** np.ceil(np.log2(n + flen - 1.0)))
    sf = np.fft.fft(refs, n=n_fft, axis=1)
    sef = np.fft.fft(est, n=n_fft)
    G = np.zeros((nsrc * flen, nsrc * flen))
    for i in range(nsrc):
        for j in range(i, nsrc):
            ssf = np.real(np.fft.ifft(sf[i] * np.conj(sf[j])))
            ss = toeplitz(np.hstack((ssf[0], ssf[-1:-flen:-1])), r=ssf[:flen])
            G[i * flen:(i + 1) * flen, j * flen:(j + 1) * flen] = ss
            G[j * flen:(j + 1) * flen, i * flen:(i + 1) * flen] = ss.T
    D = np.zeros(nsrc * flen)
    for i in range(nsrc):
        ssef = np.real(np.fft.ifft(sf[i] * np.conj(sef)))
        D[i * flen:(i + 1) * flen] = np.hstack((ssef[0], ssef[-1:-flen:-1]))
    try:
        C = np.linalg.solve(G, D)
    except np.linalg.LinAlgError:
        C = np.linalg.lstsq(G, D, rcond=None)[0]
    C = C.reshape(flen, nsrc, order="F")
    proj = np.zeros(n + flen - 1)
    for i in range(nsrc):
        proj += fftconvolve(C[:, i], refs[i])[:n + flen - 1]
    return proj


def _bss_one(refs, est, j, flen):
    n = refs.shape[1]
    s_true = np.hstack((refs[j], np.zeros(flen - 1)))
    e_spat = _bss_project(refs[j:j + 1], est, flen) - s_true
    e_interf = _bss_project(refs, est, flen) - s_true - e_spat
    e_artif = -s_true - e_spat - e_interf
    e_artif[:n] += est
    s_filt = s_true + e_spat
    return (_db(np.sum(s_filt ** 2), np.sum((e_interf + e_artif) ** 2)),
            _db(np.sum(s_filt ** 2), np.sum(e_interf ** 2)) if len(refs) > 1 else np.inf,
            _db(np.sum((s_filt + e_interf) ** 2), np.sum(e_artif ** 2)))


def bss_eval(reference, estimate, *, filter_length=512, window=None, hop=None):
    """BSS Eval source metrics (SDR, SIR, SAR in dB) per ordered track.

    Implements the time-invariant 512-tap distortion-filter decomposition of
    Vincent, Gribonval & Fevotte (2006), with the definitions of
    ``mir_eval.separation.bss_eval_sources`` (no permutation search: track i is
    scored against reference i; the other references define interference).
    With ``window``/``hop`` in samples, metrics are computed on independent frames
    and the median over frames with an active reference is returned (as in
    ``bss_eval_sources_framewise``/museval-style reporting). This is the
    "traditional" SDR; ``sdr`` in this module is the plain waveform SDR.
    """
    ref = validate_audio(reference).astype(np.float64)
    est = validate_audio(estimate).astype(np.float64)
    if ref.shape != est.shape:
        raise ValueError("Reference and estimate must have equal ordered shape")
    if filter_length < 1 or filter_length > ref.shape[-1]:
        raise ValueError("filter_length must be in [1, samples]")
    c, n = ref.shape
    if window is None:
        frames = [(0, n)]
    else:
        hop = window if hop is None else hop
        if not 0 < hop <= window <= n:
            raise ValueError("Require 0 < hop <= window <= samples")
        frames = [(a, a + window) for a in range(0, n - window + 1, hop)]
    out = np.full((3, c, len(frames)), np.nan)
    for f, (a, b) in enumerate(frames):
        r, e = ref[:, a:b], est[:, a:b]
        for j in range(c):
            if np.sum(r[j] ** 2) <= EPS:
                continue
            out[:, j, f] = _bss_one(r, e[j], j, min(filter_length, b - a))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        agg = np.nanmedian(out, axis=-1)
    return {"sdr": agg[0], "sir": agg[1], "sar": agg[2]}


def evaluate(reference, estimate, *, mixture=None, contributions=None, bleed_options=None,
             bss=True, bss_options=None):
    """Per-track metrics; optionally before/after improvements (pass ``mixture``).

    Keys: si_sdr, sdr (plain waveform), sir/sar (instantaneous projection),
    bss_sdr/bss_sir/bss_sar (BSS Eval, 512-tap filters; ``bss=False`` to skip),
    sir_b + bleed_matrix (FIR effective bleed matrix, >= 2 tracks).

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
        if bss:
            m = bss_eval(ref, y, **(bss_options or {}))
            out.update(bss_sdr=m["sdr"], bss_sar=m["sar"])
            if len(ref) > 1:
                out["bss_sir"] = m["sir"]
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
        result["improvement"] = {key: after[key]-before[key] for key in ("si_sdr", "sdr", "sir", "sar", "bss_sdr", "bss_sir", "bss_sar", "sir_b") if key in after}
    return result
