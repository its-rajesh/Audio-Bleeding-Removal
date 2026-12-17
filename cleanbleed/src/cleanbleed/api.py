"""Public array API. Signals use shape (channels, samples)."""
from numbers import Integral
import numpy as np
from scipy.signal import stft, istft
from ._core import _enhance_block
from ._refine import refine

PRESETS = {"spatial": (2., 2.), "extra": (5., 4.), "maximum": (10., 6.)}

def _audio(x, name):
    a = np.asarray(x)
    if a.ndim != 2 or min(a.shape) == 0 or np.iscomplexobj(a):
        raise ValueError(f"{name} must be real (channels, samples), not empty")
    if a.dtype.kind != "f":
        raise ValueError(f"{name} must contain floating point audio")
    a = a.astype(np.float64, copy=False)
    if not np.isfinite(a).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return a

def _check_fft(n_fft, hop):
    if not isinstance(n_fft, Integral) or n_fft < 16 or n_fft % 2:
        raise ValueError("n_fft must be an even integer >= 16")
    if not isinstance(hop, Integral) or not 0 < hop < n_fft:
        raise ValueError("hop_length must be an integer in (0, n_fft)")

def estimates_from_masks(mixture, masks, *, sample_rate, n_fft, hop_length):
    """Apply K masks to K corresponding microphone STFTs (not a single stereo mix).

    Masks use scipy.signal.stft Hann window, zero boundary, padded=True,
    shape (K, n_fft//2+1, frames). Real nonnegative gains or complex masks.
    """
    x = _audio(mixture, "mixture")
    _check_fft(n_fft, hop_length)
    if not isinstance(sample_rate, Integral) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if x.shape[-1] < n_fft:
        raise ValueError("mask conversion requires at least n_fft samples")
    m = np.asarray(masks)
    if not np.issubdtype(m.dtype, np.number) or not np.isfinite(m).all():
        raise ValueError("masks must be finite numeric values")
    if not np.iscomplexobj(m) and np.any(m < 0):
        raise ValueError("real masks must be nonnegative")
    X = stft(x, fs=sample_rate, nperseg=n_fft,
             noverlap=n_fft-hop_length, axis=-1)[2]
    if X.shape != m.shape:
        raise ValueError(f"mask shape {m.shape} does not match STFT shape {X.shape}")
    y = istft(X*m, fs=sample_rate, nperseg=n_fft,
              noverlap=n_fft-hop_length)[1][..., :x.shape[-1]]
    if not np.isfinite(y).all():
        raise ValueError("mask synthesis produced nonfinite output")
    return y

def clean(mixture, estimates=None, *, masks=None, sample_rate,
          mask_n_fft=None, mask_hop_length=None,
          preset="extra", alpha=None, beta=None, min_gain=.05,
          n_fft=8192, block_seconds=10., overlap_seconds=1.,
          refine_targets=(), refine_mode="hybrid"):
    """Return cleaned waveforms (channels, samples), preserving sample rate/length.

    Inputs must be synchronized floating-point close-mic tracks, with one estimate
    per mic and corresponding channel order. Exactly one of estimates/masks.
    Longer recordings use independent blocks with overlap crossfades. No
    automatic gain normalization. Target-specific refinement is opt-in.
    """
    x = _audio(mixture, "mixture")
    if not isinstance(sample_rate, Integral) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if (estimates is None) == (masks is None):
        raise ValueError("provide exactly one of estimates or masks")
    if masks is not None:
        if mask_n_fft is None or mask_hop_length is None:
            raise ValueError("mask_n_fft and mask_hop_length are required with masks")
        estimates = estimates_from_masks(x, masks, sample_rate=sample_rate,
                                          n_fft=mask_n_fft, hop_length=mask_hop_length)
    y = _audio(estimates, "estimates")
    if x.shape != y.shape or x.shape[0] < 2:
        raise ValueError("need >=2 aligned channels with matching 1:1 estimates")
    if not isinstance(n_fft, Integral) or n_fft % 4:
        raise ValueError("n_fft must be an integer divisible by four")
    _check_fft(n_fft, n_fft//4)
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}")
    a,b = PRESETS[preset]
    a = a if alpha is None else float(alpha)
    b = b if beta is None else float(beta)
    if not np.isfinite([a,b,min_gain]).all() or min(a,b) < 0 or not 0 < min_gain <= 1:
        raise ValueError("alpha and beta must be finite and nonnegative; min_gain in (0,1]")
    if not np.isfinite([block_seconds,overlap_seconds]).all() or not 0 <= overlap_seconds < block_seconds:
        raise ValueError("require 0 <= overlap_seconds < block_seconds")
    block = round(block_seconds*sample_rate)
    overlap = round(overlap_seconds*sample_rate)
    if block < n_fft or overlap >= block or overlap > block//2:
        raise ValueError("block must be >= n_fft; overlap must be <= half a block")
    targets=tuple(refine_targets)
    if len(set(targets)) != len(targets) or any(not isinstance(i,Integral) or not 0 <= i < len(x) for i in targets):
        raise ValueError("refine_targets must be distinct valid channel indices")
    if refine_mode not in ("mask","cancel","hybrid","aggressive"):
        raise ValueError("invalid refine_mode")
    def process(xb,yb):
        length=xb.shape[-1]
        # Pad isolated short tails; crop back without changing sample count.
        pad=max(0,n_fft-length)
        xb=np.pad(xb,((0,0),(0,pad))); yb=np.pad(yb,((0,0),(0,pad)))
        z=_enhance_block(xb,yb,sample_rate,n_fft,a,b,min_gain)[...,:length]
        if targets and length >= max(4096, round(.7*sample_rate)):
            # match the original two-stage float32 profile convention
            baseline=z.astype(np.float32).astype(np.float64)
            for i in targets:
                # preserve the V3 baseline of other channels even with multiple selected targets
                variants,_,_=refine(baseline[i], np.delete(baseline,i,axis=0), fs=sample_rate)
                z[i]=variants[refine_mode]
        return z
    L=x.shape[-1]
    if L <= block:
        result=process(x,y)
    else:
        result=np.zeros_like(x); weights=np.zeros(L)
        start=0
        while start < L:
            end=min(start+block,L)
            z=process(x[:,start:end],y[:,start:end])
            w=np.ones(end-start)
            if start and overlap: w[:overlap]=np.linspace(0,1,overlap,endpoint=False)
            if end<L and overlap: w[-overlap:]=np.linspace(1,0,overlap,endpoint=False)
            result[:,start:end]+=z*w; weights[start:end]+=w
            if end==L: break
            start=end-overlap
        result/=weights
    if not np.isfinite(result).all():
        raise RuntimeError("post-filter produced nonfinite audio")
    return result
